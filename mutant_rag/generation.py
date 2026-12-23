"""Mutant generation: retrieval -> prompt -> Claude Code -> validated patches.

Claude is asked for (original_snippet, mutated_snippet) pairs rather than raw
diffs. The patch is then computed locally with difflib against the exact file
contents, which guarantees a syntactically valid unified diff, lets us check
that the edit lies inside the target function, and lets us measure locality.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import re
from dataclasses import asdict, dataclass, field

from .functions import ExtractorConfig, lex
from .llm import CLIClient
from .profile import ProfileError, ProjectProfile, default_profile, load_profile
from .records import resolve_id
from .retrieval import RetrievedBug
from .target import Target
from .test_context import DEFAULT_MAX_PROMPT_CHARS, format_test_context_prompt

PROMPT_VERSION = 7  # 5: optional changed-lines (PR/diff) section; 6: project-namespaced bug ids;
# 7: fixes retrieved from other projects are labeled as such (same-project prompts are unchanged)
MAX_EXAMPLE_DIFF_CHARS = 3000
MAX_TEST_CONTEXT_CHARS = DEFAULT_MAX_PROMPT_CHARS

_SYSTEM_PROMPT = """\
You are a mutation-testing assistant for {project} ({language}). You generate realistic \
mutants: small, plausible faults of the kind real developers introduced and later fixed. \
You never have tool access and must answer only with the requested JSON object."""


def system_prompt(profile: ProjectProfile | None = None) -> str:
    profile = profile or default_profile()
    return _SYSTEM_PROMPT.format(project=profile.display_name, language=profile.language)

MUTANT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mutants"],
    "properties": {
        "mutants": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["original_snippet", "mutated_snippet", "explanation",
                             "historical_bug_ids", "bug_pattern", "expected_behavior_change"],
                "properties": {
                    "original_snippet": {"type": "string", "description": "Exact contiguous text copied verbatim from the target function (one or a few full lines)."},
                    "mutated_snippet": {"type": "string", "description": "Replacement text for original_snippet."},
                    "explanation": {"type": "string"},
                    "historical_bug_ids": {"type": "array", "items": {"type": "string"},
                                           "description": "Full IDs (project:commit:path:function, copied exactly) of the historical bugs that inspired this mutant."},
                    "bug_pattern": {"type": "string", "description": "Short name of the fault pattern, e.g. off-by-one, missing lock, wrong comparison."},
                    "expected_behavior_change": {"type": "string", "description": "Concrete observable behavior that differs from the original."},
                },
            },
        }
    },
}


def mutant_schema(with_test_context: bool = False) -> dict:
    """Return the JSON Schema for mutant generation, adding gap justification when test context is used."""
    if not with_test_context:
        return MUTANT_SCHEMA
    schema = copy.deepcopy(MUTANT_SCHEMA)
    item = schema["properties"]["mutants"]["items"]
    item["required"] = list(item["required"]) + ["why_existing_tests_may_miss"]
    item["properties"]["why_existing_tests_may_miss"] = {
        "type": "string",
        "description": (
            "Briefly explain why the summarized existing tests may not catch this fault, "
            "and name a concrete reachable input and assertion that WOULD kill it."
        ),
    }
    return schema


def _changed_lines_section(target: Target, changed_lines: list[int], context_lines: int) -> str:
    """Verbatim listing of the changed lines, numbered relative to the function's first line."""
    func_lines = target.code.splitlines()
    shown = []
    for ln in sorted(changed_lines):
        rel = ln - target.start_line
        if 0 <= rel < len(func_lines):
            shown.append(f"{rel + 1:4} | {func_lines[rel]}")
    near = f" or within {context_lines} line(s) of them" if context_lines else ""
    return (
        "# Lines changed by the pull request\n\n"
        "This function was added or modified by a code change under review. The goal is to check "
        "whether the change's tests detect faults in the NEW code, so every mutant MUST modify at least "
        f"one of the lines below{near}. Mutants elsewhere in the function will be discarded. "
        "Line numbers are relative to the first line of the target function and are NOT part of the code; "
        "never copy them into `original_snippet`.\n\n"
        "```\n" + "\n".join(shown) + "\n```\n"
    )


def _display_name(project: str) -> str:
    """A built-in profile's display name, else the project name as recorded."""
    try:
        return load_profile(project).display_name
    except ProfileError:
        return project


def build_prompt(target: Target, examples: list[RetrievedBug], n_mutants: int, max_changed_lines: int,
                 test_context: dict | None = None, changed_lines: list[int] | None = None,
                 context_lines: int = 0, profile: ProjectProfile | None = None) -> str:
    profile = profile or default_profile()
    req7 = (
        "7. Test-gap focus: an EXISTING TEST COVERAGE summary is provided below. Prefer "
        "historical-bug-analogous faults targeting untested edge cases, unchecked invariants, "
        "or weakly asserted paths rather than faults trivially caught by an explicit existing assertion. "
        "Do NOT evade tests with equivalent, unreachable, or unobservable edits — in "
        "`why_existing_tests_may_miss`, explain both why current tests may miss the fault and what "
        "concrete reachable input and assertion WOULD catch it.\n"
        if test_context is not None else ""
    )
    parts = [
        f"# Task\n\nGenerate up to {n_mutants} distinct mutants of the TARGET FUNCTION below, "
        "each inspired by one or more of the HISTORICAL BUG FIXES. Each historical fix shows the "
        "correct code (+) replacing buggy code (-); a good mutant re-introduces an analogous fault "
        "into the target function.\n",
        "# Requirements\n\n"
        f"1. Localized: each mutant changes at most {max_changed_lines} contiguous lines, inside the target function only.\n"
        "2. Behavior-changing: the mutant must change runtime behavior for some reachable input. "
        "Do NOT produce refactorings, renamings, comment/whitespace-only changes, or edits "
        "you believe are semantically equivalent.\n"
        + profile.do_not_mutate
        + f"3. Must still compile: keep types, names and syntax valid {profile.language}.\n"
        "4. `original_snippet` must be copied VERBATIM from the target function (including indentation) "
        "and must occur exactly once in it. Prefer whole lines.\n"
        "5. Cite the historical bug IDs that inspired each mutant, copying each full ID exactly as written "
        "after `Historical bug ID:` (project:commit:path:function, not just the commit hash); explain the analogy in "
        "`explanation`.\n"
        f"6. Prefer realistic faults ({profile.fault_examples}) over arbitrary changes. Do not output "
        "duplicate mutants.\n"
        + req7,
        "# Historical bug fixes\n",
    ]
    foreign = sorted({ex.record.project for ex in examples if ex.record.project != profile.name})
    if foreign:
        parts.append(
            f"Some fixes below come from other codebases ({', '.join(_display_name(p) for p in foreign)}), "
            f"not from {profile.display_name}. Their names, types, macros and APIs do not exist in the target: "
            "carry over the fault pattern only, expressed with the target function's own code.\n"
        )
    for ex in examples:
        r = ex.record
        diff = r.diff if len(r.diff) <= MAX_EXAMPLE_DIFF_CHARS else r.diff[:MAX_EXAMPLE_DIFF_CHARS] + "\n... (truncated)"
        project = f"- project: {_display_name(r.project)} (another codebase)\n" if r.project != profile.name else ""
        parts.append(
            f"## Historical bug ID: {r.id}\n"
            f"{project}"
            f"- commit: {r.commit_sha}\n- file: {r.file_path}\n- function: {r.function_name}\n"
            f"- subsystem: {r.subsystem}\n- commit message: {r.subject}\n\n"
            f"```diff\n{diff.rstrip()}\n```\n"
        )
    if test_context is not None:
        parts.append(format_test_context_prompt(test_context, max_chars=MAX_TEST_CONTEXT_CHARS,
                                                fence=profile.code_fence))
    parts.append(
        f"# Target function\n\nFile: {target.repo_relpath} (subsystem: {target.subsystem})\n\n"
        f"```{profile.code_fence}\n{target.code}\n```\n"
    )
    if changed_lines:
        parts.append(_changed_lines_section(target, changed_lines, context_lines))
    return "\n".join(parts)


@dataclass
class Mutant:
    id: str
    status: str  # "candidate" | "rejected"
    reject_reason: str = ""
    patch: str = ""
    file: str = ""
    function: str = ""
    original_snippet: str = ""
    mutated_snippet: str = ""
    explanation: str = ""
    bug_pattern: str = ""
    expected_behavior_change: str = ""
    why_existing_tests_may_miss: str = ""
    historical_bug_ids: list[str] = field(default_factory=list)
    historical_commits: list[str] = field(default_factory=list)
    unknown_bug_ids: list[str] = field(default_factory=list)
    changed_lines: int = 0
    match_mode: str = ""  # "exact" | "whitespace-insensitive"

    def to_dict(self) -> dict:
        return asdict(self)


def make_unified_diff(old: str, new: str, path: str, context: int = 3) -> str:
    """Unified diff that `git apply` accepts, including missing-final-newline markers."""
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    out = []
    for line in difflib.unified_diff(a, b, f"a/{path}", f"b/{path}", n=context):
        out.append(line)
        if not line.endswith("\n"):
            out.append("\n\\ No newline at end of file\n")
    if not out:
        return ""
    return f"diff --git a/{path} b/{path}\n" + "".join(out)


def _locate(func: str, snippet: str) -> tuple[int, int, str] | tuple[None, str, str]:
    """Find snippet in func. Returns (start, end, mode) or (None, reason, "")."""
    if not snippet.strip():
        return None, "empty_snippet", ""
    count = func.count(snippet)
    if count == 1:
        i = func.index(snippet)
        return i, i + len(snippet), "exact"
    if count > 1:
        return None, "snippet_ambiguous", ""
    # Fallback: match whole lines ignoring leading/trailing whitespace.
    want = [l.strip() for l in snippet.strip("\n").splitlines()]
    lines = func.splitlines(keepends=True)
    offsets = [0]
    for l in lines:
        offsets.append(offsets[-1] + len(l))
    hits = [i for i in range(len(lines) - len(want) + 1)
            if [l.strip() for l in lines[i:i + len(want)]] == want]
    if len(hits) == 1:
        i = hits[0]
        end = offsets[i + len(want)]
        if lines[i + len(want) - 1].endswith("\n"):
            end -= 1  # keep the trailing newline outside the replaced region
        return offsets[i], end, "whitespace-insensitive"
    return None, ("snippet_ambiguous" if hits else "snippet_not_found"), ""


def _reindent(original_region: str, mutated: str) -> str:
    """When matching was whitespace-insensitive, re-apply the region's indentation."""
    indent = re.match(r"[ \t]*", original_region).group()
    m_lines = mutated.strip("\n").splitlines()
    base = min((len(l) - len(l.lstrip()) for l in m_lines if l.strip()), default=0)
    return "\n".join(indent + l[base:] if l.strip() else "" for l in m_lines)


def _changed_lines(old: str, new: str) -> int:
    sm = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")


def resolve_bug_id(cited: str, known: dict[str, str]) -> str:
    """Map a cited ID to a retrieved record ID (see `records.resolve_id`)."""
    return resolve_id(cited, known)


def _touches(region_lines: range, allowed: set[int], context_lines: int) -> bool:
    return any(abs(r - a) <= context_lines for r in region_lines for a in allowed)


def postprocess(raw_mutants: list[dict], target: Target, examples: list[RetrievedBug],
                max_changed_lines: int, changed_lines: list[int] | None = None,
                context_lines: int = 0, profile: ProjectProfile | None = None) -> list[Mutant]:
    """Turn Claude's snippet pairs into patches; reject invalid ones with a reason.

    With `changed_lines` (file line numbers), a mutant whose replaced region is farther than
    `context_lines` from every changed line is rejected as `outside_pr_diff`.
    """
    profile = profile or default_profile()

    def norm(code: str) -> str:
        return _normalize_ws(code, profile.extractor)

    def strip(code: str) -> str:
        return strip_logging(code, profile.logging_call_pattern, extractor=profile.extractor,
                             terminator=profile.statement_terminator)

    allowed = set(changed_lines or ())
    known = {ex.record.id: ex.record.commit_sha for ex in examples}
    seen_patches: set[str] = set()
    func = target.code
    out: list[Mutant] = []
    for i, rm in enumerate(raw_mutants):
        m = Mutant(
            id="", status="candidate", file=target.repo_relpath, function=target.function_name,
            original_snippet=rm.get("original_snippet", ""), mutated_snippet=rm.get("mutated_snippet", ""),
            explanation=rm.get("explanation", ""), bug_pattern=rm.get("bug_pattern", ""),
            expected_behavior_change=rm.get("expected_behavior_change", ""),
            why_existing_tests_may_miss=str(rm.get("why_existing_tests_may_miss", "")),
            historical_bug_ids=[resolve_bug_id(str(b), known) for b in rm.get("historical_bug_ids", [])],
        )
        m.historical_commits = [known[b] for b in m.historical_bug_ids if b in known]
        m.unknown_bug_ids = [b for b in m.historical_bug_ids if b not in known]

        loc = _locate(func, m.original_snippet)
        if loc[0] is None:
            m.status, m.reject_reason = "rejected", loc[1]
        else:
            s, e, mode = loc
            replacement = m.mutated_snippet if mode == "exact" else _reindent(func[s:e], m.mutated_snippet)
            new_func = func[:s] + replacement + func[e:]
            m.match_mode = mode
            m.changed_lines = _changed_lines(func, new_func)
            new_file = target.file_text[:target.start] + new_func + target.file_text[target.end:]
            m.patch = make_unified_diff(target.file_text, new_file, target.repo_relpath)
            if not m.patch or new_func == func:
                m.status, m.reject_reason = "rejected", "no_change"
            elif norm(new_func) == norm(func):
                m.status, m.reject_reason = "rejected", "whitespace_only"
            elif norm(strip(new_func)) == norm(strip(func)):
                m.status, m.reject_reason = "rejected", "logging_only"
            elif m.changed_lines > max_changed_lines:
                m.status, m.reject_reason = "rejected", f"not_localized ({m.changed_lines} lines changed)"
            elif allowed and not _touches(range(target.start_line + func.count("\n", 0, s),
                                                target.start_line + func.count("\n", 0, max(s, e - 1)) + 1),
                                          allowed, context_lines):
                m.status, m.reject_reason = "rejected", "outside_pr_diff"
            elif m.patch in seen_patches:
                m.status, m.reject_reason = "rejected", "duplicate"
            elif not m.historical_commits:
                m.status, m.reject_reason = "rejected", "no_valid_historical_reference"
        if m.patch:
            seen_patches.add(m.patch)
        digest = hashlib.sha256((m.patch or f"{i}:{m.original_snippet}->{m.mutated_snippet}").encode()).hexdigest()
        m.id = f"m-{digest[:12]}"
        if any(o.id == m.id for o in out):
            m.id += f"-{i}"  # duplicate patch: keep ids unique within one generation
        out.append(m)
    return out


# Statements whose only effect is log/console output (the call pattern comes from the project
# profile). Tests rarely assert on these, so mutants confined to them survive without telling us
# anything about test quality.
_STREAM_RE = re.compile(r"\bstd::(?:cout|cerr|clog)\b")
_MASKED = "\0"


def _strip_comments(code: str, extractor: ExtractorConfig | None = None) -> tuple[str, str]:
    """`code` without comments, and a copy of that with every literal masked out (same offsets)."""
    text, mask, pos = [], [], 0
    for start, end, is_comment in lex(code, extractor):
        text.append(code[pos:start])
        mask.append(code[pos:start])
        if not is_comment:
            text.append(code[start:end])
            mask.append(_MASKED * (end - start))
        pos = end
    return "".join(text + [code[pos:]]), "".join(mask + [code[pos:]])


def _close_bracket(mask: str, i: int) -> int | None:
    """Index of the first unbalanced closing bracket at or after i."""
    depth = 0
    for j in range(i, len(mask)):
        if mask[j] in "([{":
            depth += 1
        elif mask[j] in ")]}":
            if depth == 0:
                return j
            depth -= 1
    return None


def _statement_end(mask: str, i: int, terminator: str) -> int:
    """End of the statement that continues at i, for log output that is not a parenthesized call
    (`std::cout << x;`, Elixir's `Logger.debug "x"`).

    It ends at a `;` (included), at a newline if that is the terminator (not included), or where
    the enclosing bracket closes; none of them counts inside nested brackets.
    """
    depth = 0
    for j in range(i, len(mask)):
        c = mask[j]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                return j
            depth -= 1
        elif depth == 0 and c == ";":
            return j + 1
        elif depth == 0 and c == terminator:
            return j
    return len(mask)


_CALL_OPEN = re.compile(r"[ \t]*\(")
_CALL_TERMINATOR = re.compile(r"\s*;")


def strip_logging(code: str, log_call_pattern: str | None = None, *,
                  extractor: ExtractorConfig | None = None, terminator: str = ";") -> str:
    """Remove logging/printing statements so changes confined to them compare equal.

    Of a call with parentheses only the call itself (and a `;` right after it) is removed: what
    follows may be real code, such as the next `match` arm or an `else:` on the same line.
    """
    if log_call_pattern is None:
        log_call_pattern = default_profile().logging_call_pattern
    log_call_re = re.compile(log_call_pattern or r"(?!)")  # an empty pattern: the project logs nothing
    code, mask = _strip_comments(code, extractor)
    calls = [(m.start(), m.end(), r is log_call_re) for r in (log_call_re, _STREAM_RE) for m in r.finditer(code)
             if mask[m.start():m.start() + 1] != _MASKED]
    out, pos = [], 0
    for start, end, is_call in sorted(calls):
        if start < pos:
            continue  # inside the statement just removed
        opened = is_call and mask[end - 1] == "("
        if is_call and not opened and (m := _CALL_OPEN.match(mask, end)):
            opened, end = True, m.end()
        if opened:
            close = _close_bracket(mask, end)
            if close is None or mask[close] != ")":
                continue  # unbalanced: keep it rather than eat the code after it
            m = _CALL_TERMINATOR.match(mask, close + 1)
            stop = m.end() if m else close + 1
        else:
            stop = _statement_end(mask, end, terminator)
        out.append(code[pos:start])
        pos = stop
    out.append(code[pos:])
    return "".join(out)


def _normalize_ws(s: str, extractor: ExtractorConfig | None = None) -> str:
    # Remove comments and collapse whitespace: catches comment/whitespace-only "mutants".
    return re.sub(r"\s+", "", _strip_comments(s, extractor)[0])


@dataclass
class GenerationResult:
    prompt: str
    mutants: list[Mutant]
    response: dict  # LLMResponse.to_dict()


def generate(target: Target, examples: list[RetrievedBug], client: CLIClient,
             n_mutants: int = 5, max_changed_lines: int = 3,
             test_context: dict | None = None, changed_lines: list[int] | None = None,
             context_lines: int = 0, profile: ProjectProfile | None = None) -> GenerationResult:
    profile = profile or default_profile()
    prompt = build_prompt(target, examples, n_mutants, max_changed_lines, test_context=test_context,
                          changed_lines=changed_lines, context_lines=context_lines, profile=profile)
    schema = mutant_schema(with_test_context=test_context is not None)
    resp = client.run_json(prompt, schema, system_prompt=system_prompt(profile))
    raw = resp.structured.get("mutants", []) if isinstance(resp.structured, dict) else []
    mutants = postprocess(raw, target, examples, max_changed_lines, changed_lines, context_lines, profile)
    return GenerationResult(prompt, mutants, resp.to_dict())
