"""Finding function definitions in source files, for any language a profile supports.

Two backends, chosen by the project profile's `[extractor] backend`:

* `heuristic` (default): the dependency-free C/C++ brace matcher in `cpp.py`. It needs no
  build flags, so it also works on historical file snapshots from `git show`.
* `tree-sitter`: a real parser for the profile's `grammar` (see `treesitter.py`), for
  languages the brace matcher cannot handle. It needs the `tree-sitter` package and the
  grammar's package (`tree-sitter-rust`, ...).

Both return `SourceFunction`s: outermost definitions only, in source order, with character
offsets and 1-based lines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

BACKENDS = ("heuristic", "tree-sitter")


@dataclass(frozen=True)
class ExtractorConfig:
    """How to find functions in a project's sources (see the project profile)."""
    # heuristic backend: macros taking arguments that never name a function: attributes such as
    # `GUARDED_BY(cs)`, or brace-bodied definition macros that generate data, such as
    # `DEFINE_ERROR_T_MESSAGE_MAP(x) {...}`.
    annotation_macros: frozenset[str] = field(default_factory=frozenset)
    # heuristic backend: brace-bodied macros with no parameter list, mapped to the function they
    # define: (("MAIN_FUNCTION", "main"),).
    body_macros: tuple[tuple[str, str], ...] = ()
    backend: str = "heuristic"
    grammar: str = ""  # tree-sitter backend: "rust", "elixir", ... (a key of treesitter.SPECS)


@dataclass(frozen=True)
class SourceFunction:
    name: str  # possibly qualified: "CTxMemPool::check", "<Foo as Display>::fmt", "Ex.Peer.handle/2"
    start: int  # char offset of the header start (inclusive)
    end: int  # char offset just past the end of the body
    start_line: int  # 1-based
    end_line: int  # 1-based, inclusive
    # Test code inside a production file (Rust's #[test] / #[cfg(test)]): never mined, and only
    # mutated by `pr` with --include-tests.
    test: bool = False

    def text(self, source: str) -> str:
        return source[self.start:self.end]


def _default_config() -> ExtractorConfig:
    from .profile import default_profile  # profile imports this module

    return default_profile().extractor


def find_functions(src: str, cfg: ExtractorConfig | None = None) -> list[SourceFunction]:
    """Return function definitions (outermost function-like blocks) in source order."""
    cfg = cfg if cfg is not None else _default_config()
    if cfg.backend == "tree-sitter":
        from . import treesitter

        return treesitter.find_functions(src, cfg.grammar)
    from . import cpp

    return cpp.find_functions(src, cfg)


_PARSED_SUFFIXES = {
    "heuristic": (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".ipp"),
    "rust": (".rs",),
    "elixir": (".ex", ".exs"),
}


def can_parse(path: str, cfg: ExtractorConfig) -> bool:
    """Whether `path` is in the extractor's language, going by its suffix."""
    return path.endswith(_PARSED_SUFFIXES.get(cfg.grammar if cfg.backend == "tree-sitter" else cfg.backend, ()))


def lex(src: str, cfg: ExtractorConfig | None = None) -> list[tuple[int, int, bool]]:
    """Comments and string/char literals of `src`, in order, as (start, end, is_comment) offsets."""
    cfg = cfg if cfg is not None else _default_config()
    if cfg.backend == "tree-sitter":
        from . import treesitter

        return treesitter.lex(src, cfg.grammar)
    from . import cpp

    return cpp.lex(src)


def function_at_line(src: str, line: int, cfg: ExtractorConfig | None = None) -> SourceFunction | None:
    for f in find_functions(src, cfg):
        if f.start_line <= line <= f.end_line:
            return f
    return None


def short_name(name: str) -> str:
    """The unqualified name: `CTxMemPool::check` -> `check`, `Ex.Peer.handle/2` -> `handle/2`."""
    name = name.rsplit("::", 1)[-1]
    m = re.fullmatch(r"(.*?)(/\d+)?", name, re.S)  # Elixir arity; leaves C++'s `operator/` alone
    return m.group(1).rsplit(".", 1)[-1] + (m.group(2) or "")


def function_by_name(src: str, name: str, cfg: ExtractorConfig | None = None) -> SourceFunction | None:
    """Match a full name, else an unqualified one (`check`, `handle/2`), else one without arity
    (`handle`); the first definition wins."""
    funcs = find_functions(src, cfg)
    for key in (lambda n: n, short_name, lambda n: re.sub(r"/\d+$", "", short_name(n))):
        for f in funcs:
            if key(f.name) == name:
                return f
    return None
