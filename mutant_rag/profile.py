"""Project profiles: everything that ties the pipeline to one codebase.

Mining, retrieval, generation and validation are project-neutral. What differs between,
say, Bitcoin Core, libsecp256k1 and libbitcoin-system is collected in a `ProjectProfile`:
the source layout (what counts as production code, what is vendored), the subsystem map,
macros the function extractor must know about, prompt wording, which calls are logging,
how tests are laid out, and default build/test commands.

Profiles are TOML files. Built-in ones live in `mutant_rag/profiles/<name>.toml`; any other
file can be passed by path (`--project path/to/profile.toml`). Every field is optional
except `name`; see `profiles/bitcoin-core.toml` for a fully specified example.

Functions that take `profile=None` use `default_profile()` (Bitcoin Core), so existing
callers keep their behavior.
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .functions import BACKENDS, ExtractorConfig

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

DEFAULT_PROJECT = "bitcoin-core"
PROFILES_DIR = Path(__file__).parent / "profiles"


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class ScoreRule:
    """A commit-message rule for mining (see `mining.score_message`)."""
    pattern: str
    weight: float
    reason: str

    def as_tuple(self) -> tuple[str, float, str]:
        return (self.pattern, self.weight, self.reason)


@dataclass(frozen=True)
class ProjectProfile:
    name: str
    display_name: str = ""
    language: str = "C++"  # as written in prompts: "valid C++", "for X (C++)"
    code_fence: str = "cpp"  # markdown fence language for code in prompts

    # ---- source layout
    source_extensions: tuple[str, ...] = (".cpp", ".cc", ".cxx", ".h", ".hpp")
    # Production code lives under these (also the `git log` pathspec when mining).
    source_roots: tuple[str, ...] = ("src/",)
    # Third-party subtrees: never mined, never mutated (not even with --include-tests).
    vendored_prefixes: tuple[str, ...] = ()
    # First-party but not production: tests, benchmarks. Mutated only with --include-tests.
    non_production_prefixes: tuple[str, ...] = ()
    non_production_patterns: tuple[str, ...] = ()  # regexes searched in the repo-relative path

    # ---- subsystems: ordered (prefix, name) rules, first match wins
    subsystem_rules: tuple[tuple[str, str], ...] = ()
    default_subsystem: str = "other"
    # Fallback when no rule matches: strip the first matching root (longest first) and use the
    # next directory, e.g. include/bitcoin/system/impl/hash/sha/x.ipp -> "hash". Aliases merge
    # directories renamed over the project's history (("message", "messages"), ...).
    subsystem_dir_roots: tuple[str, ...] = ()
    subsystem_aliases: tuple[tuple[str, str], ...] = ()

    # ---- function extractor: the C/C++ heuristic, or a tree-sitter grammar
    extractor: ExtractorConfig = field(default_factory=ExtractorConfig)

    # ---- mining: rules added to the built-in commit-message heuristics, and size limits
    extra_score_rules: tuple[ScoreRule, ...] = ()
    # Defaults for `mine --max-files/--max-changed-lines`, and the per-commit function cap. Projects
    # that repeat one fix across several implementations of the same thing need higher limits.
    mining_max_files: int = 3
    mining_max_changed_lines: int = 60
    mining_max_functions_per_commit: int = 3

    # ---- generation
    # Prompt text (indented continuation of requirement 2) naming code that must not be mutated.
    do_not_mutate: str = ""
    # Calls whose statements only log; changes confined to them are rejected as `logging_only`.
    logging_call_pattern: str = r"(?<![\w.>:])(?:std::)?(?:printf|fprintf|puts)\s*\("
    # What ends a logging statement written without parentheses (`Logger.debug "x"`): ";" or "\n".
    statement_terminator: str = ";"
    # Examples of realistic faults, as listed in the generation prompt's requirement 6.
    fault_examples: str = ("boundary conditions, missing checks, wrong operator, wrong variable, "
                           "missing lock, incorrect state update, integer overflow")

    # ---- test discovery
    test_path_pattern: str = r"(?:^|/)(?:tests?|fuzz)(?:/|$)|_tests?\.|test_[^/]+\.(?:cpp|cc|h|py)$"
    test_extensions: tuple[str, ...] = (".cpp", ".cc", ".cxx", ".h", ".hpp", ".py")
    # Ordered (kind, regex on the lower-cased path); first match wins, else "other".
    test_kinds: tuple[tuple[str, str], ...] = (("unit", r"/tests?/|^tests?/"),)
    # Bullet lines telling the discovery agent where tests live.
    test_locations: tuple[str, ...] = ()
    assertion_examples: str = ""
    test_cmd_examples: str = ""

    # ---- validation defaults (used when --build-cmd / --test-cmd are not given)
    build_cmd: str | None = None
    test_cmds: tuple[str, ...] = ()

    # ---- provenance
    source: str = ""  # file the profile was loaded from
    sha256: str = ""  # of that file's bytes

    def __post_init__(self):
        if not self.display_name:
            object.__setattr__(self, "display_name", self.name)

    # ---- paths

    def is_source(self, path: str) -> bool:
        return path.endswith(self.source_extensions)

    def is_vendored(self, path: str) -> bool:
        return path.startswith(self.vendored_prefixes) if self.vendored_prefixes else False

    def is_production(self, path: str) -> bool:
        """First-party production source: the only code mined as a bug location by default."""
        return (path.startswith(self.source_roots) and self.is_source(path)
                and not path.startswith(self.vendored_prefixes + self.non_production_prefixes)
                and not any(re.search(p, path) for p in self.non_production_patterns))

    def subsystem_for_path(self, path: str) -> str:
        p = path.replace("\\", "/")
        # Absolute or foreign-rooted paths (/home/u/bitcoin/src/x.cpp): rebase onto the source root.
        # Longest roots first: /home/u/rust-bitcoin/units/src/x.rs is under units/src/, not src/.
        if not p.startswith(self.source_roots):
            for root in sorted(self.source_roots, key=len, reverse=True):
                if root and "/" + root in p:
                    p = root + p.rsplit("/" + root, 1)[1]
                    break
        for prefix, name in self.subsystem_rules:
            if p.startswith(prefix):
                return name
        root = next((r for r in sorted(self.subsystem_dir_roots, key=len, reverse=True) if p.startswith(r)), None)
        if root is not None and "/" in p[len(root):]:  # a file directly under the root has no subsystem
            first = p[len(root):].split("/", 1)[0]
            return dict(self.subsystem_aliases).get(first, first)
        return self.default_subsystem

    # ---- tests

    def is_test_path(self, relpath: str) -> bool:
        return (Path(relpath).suffix.lower() in self.test_extensions
                and re.search(self.test_path_pattern, relpath, re.I) is not None)

    def test_kind(self, relpath: str) -> str:
        p = relpath.lower()
        for kind, pat in self.test_kinds:
            if re.search(pat, p):
                return kind
        return "other"

    def provenance(self) -> dict:
        return {"name": self.name, "source": self.source, "sha256": self.sha256}


# ---- loading ----------------------------------------------------------------

def _string(v) -> str:
    if not isinstance(v, str):
        raise ProfileError(f"must be a string, not {v!r}")
    return v


def _strings(v) -> tuple[str, ...]:
    # A plain string would otherwise be split into characters.
    if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) for x in v):
        raise ProfileError(f"must be a list of strings, not {v!r}")
    return tuple(v)


def _pairs(v) -> tuple[tuple[str, str], ...]:
    if not isinstance(v, (list, tuple)) or not all(
            isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(y, str) for y in x) for x in v):
        raise ProfileError(f"must be a list of [string, string] pairs, not {v!r}")
    return tuple((a, b) for a, b in v)


def profile_from_dict(d: dict, *, source: str = "", sha256: str = "") -> ProjectProfile:
    """Build a profile from parsed TOML. Unknown keys are an error, so typos don't pass silently."""
    d = dict(d)
    sections = {k: dict(d.pop(k, {}) or {}) for k in
                ("sources", "subsystems", "extractor", "mining", "generation", "tests", "validation")}
    kw: dict = {}

    def convert(name: str, value, conv):
        try:
            return conv(value)
        except ProfileError as e:
            raise ProfileError(f"{name} in {source or 'profile'} {e}") from None

    def take(section: str, key: str, dest: str, conv=_string):
        if key in sections[section]:
            kw[dest] = convert(f"{section}.{key}", sections[section].pop(key), conv)

    for key in ("name", "display_name", "language", "code_fence"):
        if key in d:
            kw[key] = convert(key, d.pop(key), _string)
    take("sources", "extensions", "source_extensions", _strings)
    take("sources", "roots", "source_roots", _strings)
    take("sources", "vendored", "vendored_prefixes", _strings)
    take("sources", "non_production", "non_production_prefixes", _strings)
    take("sources", "non_production_patterns", "non_production_patterns", _strings)
    take("subsystems", "rules", "subsystem_rules", _pairs)
    take("subsystems", "default", "default_subsystem")
    take("subsystems", "dir_roots", "subsystem_dir_roots", _strings)
    take("subsystems", "aliases", "subsystem_aliases", lambda a: tuple(sorted((a or {}).items())))
    ex = sections["extractor"]
    kw["extractor"] = ExtractorConfig(
        annotation_macros=frozenset(convert("extractor.annotation_macros", ex.pop("annotation_macros", ()), _strings)),
        body_macros=tuple(sorted((ex.pop("body_macros", None) or {}).items())),
        backend=ex.pop("backend", "heuristic"),
        grammar=ex.pop("grammar", ""),
    )
    if kw["extractor"].backend not in BACKENDS:
        raise ProfileError(f"unknown extractor backend {kw['extractor'].backend!r} in {source or 'profile'} "
                           f"(one of: {', '.join(BACKENDS)})")
    if kw["extractor"].backend == "tree-sitter":
        from .treesitter import SPECS

        if kw["extractor"].grammar not in SPECS:
            raise ProfileError(f"tree-sitter grammar {kw['extractor'].grammar!r} in {source or 'profile'} has no "
                               f"extractor (supported: {', '.join(sorted(SPECS))})")
    take("mining", "extra_rules", "extra_score_rules",
         lambda rs: tuple(ScoreRule(r["pattern"], float(r["weight"]), r["reason"]) for r in rs))
    take("mining", "max_files", "mining_max_files", int)
    take("mining", "max_changed_lines", "mining_max_changed_lines", int)
    take("mining", "max_functions_per_commit", "mining_max_functions_per_commit", int)
    take("generation", "do_not_mutate", "do_not_mutate")
    take("generation", "logging_call_pattern", "logging_call_pattern")
    take("generation", "statement_terminator", "statement_terminator")
    take("generation", "fault_examples", "fault_examples")
    take("tests", "path_pattern", "test_path_pattern")
    take("tests", "extensions", "test_extensions", _strings)
    take("tests", "kinds", "test_kinds", _pairs)
    take("tests", "locations", "test_locations", _strings)
    take("tests", "assertion_examples", "assertion_examples")
    take("tests", "cmd_examples", "test_cmd_examples")
    take("validation", "build_cmd", "build_cmd")
    take("validation", "test_cmds", "test_cmds", _strings)

    leftovers = [k for k in d] + [f"{s}.{k}" for s, sec in sections.items() for k in sec]
    if leftovers:
        raise ProfileError(f"unknown profile key(s) in {source or 'profile'}: {', '.join(sorted(leftovers))}")
    if not kw.get("name"):
        raise ProfileError(f"profile {source or ''} has no name")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", kw["name"]):
        raise ProfileError(f"profile name {kw['name']!r} must be lower-case letters, digits, '.', '_' or '-' "
                           "(it is used in record ids and data directory names)")
    if kw.get("statement_terminator", ";") not in (";", "\n"):
        raise ProfileError(f"statement_terminator in {source or 'profile'} must be \";\" or \"\\n\"")
    for pat in [kw.get("logging_call_pattern"), kw.get("test_path_pattern"),
                *kw.get("non_production_patterns", ()), *(p for _, p in kw.get("test_kinds", ())),
                *(r.pattern for r in kw.get("extra_score_rules", ()))]:
        if pat is not None:
            try:
                re.compile(pat)
            except re.error as e:
                raise ProfileError(f"invalid regex {pat!r} in {source or 'profile'}: {e}") from None
    return ProjectProfile(**kw, source=source, sha256=sha256)


def available_profiles() -> list[str]:
    return sorted(p.stem for p in PROFILES_DIR.glob("*.toml"))


@lru_cache(maxsize=None)
def load_profile(name_or_path: str | None = None) -> ProjectProfile:
    """Load a built-in profile by name, or any profile file by path."""
    name_or_path = name_or_path or DEFAULT_PROJECT
    path = Path(name_or_path)
    if not (name_or_path.endswith(".toml") or path.is_file()):
        path = PROFILES_DIR / f"{name_or_path}.toml"
        if not path.is_file():
            raise ProfileError(f"unknown project {name_or_path!r}; built-in profiles: "
                               f"{', '.join(available_profiles())} (or pass a .toml path)")
    if not path.is_file():
        raise ProfileError(f"project profile file not found: {path}")
    data = path.read_bytes()
    try:
        parsed = tomllib.loads(data.decode("utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ProfileError(f"{path}: {e}") from None
    return profile_from_dict(parsed, source=str(path.resolve()), sha256=hashlib.sha256(data).hexdigest())


def default_profile() -> ProjectProfile:
    return load_profile(DEFAULT_PROJECT)
