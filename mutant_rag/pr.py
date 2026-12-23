"""Incremental (PR / diff-based) mutation testing: find the functions a change touches.

Given a base and a head revision, the diff `merge-base(base, head)..head` is mapped to the
functions it touches in the *head* version of each file. Each touched function becomes a
mutation target, together with the set of file lines the change added or modified, so that
generation can focus on (and post-processing can enforce) mutants on changed code.

Everything here is read-only: sources are read with `git show <head>:<path>`, so the PR does
not need to be checked out and the working tree is never consulted.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .functions import SourceFunction, can_parse, find_functions
from .profile import ProjectProfile, default_profile
from .target import Target

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)
_NEW_PATH = re.compile(r"^\+\+\+ (?:b/(.*)|/dev/null)$", re.M)


class DiffError(RuntimeError):
    pass


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, errors="replace")
    if out.returncode != 0:
        raise DiffError(f"git {' '.join(args[:3])} failed: {out.stderr.strip()}")
    return out.stdout


@dataclass
class DiffRange:
    repo: Path
    base_ref: str
    head_ref: str
    base_commit: str  # resolved base ref
    merge_base: str  # the diff is taken from here
    head_commit: str  # mutants are computed against (and validated at) this commit
    commits: list[str] = field(default_factory=list)  # merge_base..head, newest first

    def to_dict(self) -> dict:
        return {"repo": str(self.repo), "base_ref": self.base_ref, "head_ref": self.head_ref,
                "base_commit": self.base_commit, "merge_base": self.merge_base,
                "head_commit": self.head_commit, "commits": self.commits}


def resolve_range(repo: str | Path, base: str, head: str = "HEAD") -> DiffRange:
    repo_path = Path(_git(Path(repo), "rev-parse", "--show-toplevel").strip()).resolve()

    def sha(rev: str) -> str:
        return _git(repo_path, "rev-parse", "--verify", f"{rev}^{{commit}}").strip()

    base_sha, head_sha = sha(base), sha(head)
    mb = _git(repo_path, "merge-base", base_sha, head_sha).strip()
    if not mb:
        raise DiffError(f"{base} and {head} have no common ancestor")
    commits = _git(repo_path, "rev-list", f"{mb}..{head_sha}").split()
    return DiffRange(repo_path, base, head, base_sha, mb, head_sha, commits)


def parse_changed_lines(diff_text: str) -> dict[str, set[int]]:
    """Map each new-side path in a `-U0` diff to the new-side lines it adds or modifies.

    A pure deletion has no new-side lines; the lines on either side of the gap are recorded
    instead, so deleted code still makes its surroundings a mutation target. Deleted files
    are skipped.
    """
    out: dict[str, set[int]] = {}
    for section in re.split(r"^(?=diff --git )", diff_text, flags=re.M):
        m = _NEW_PATH.search(section)
        if not m or m.group(1) is None:
            continue
        lines = out.setdefault(m.group(1), set())
        for _os, _ol, ns, nl in _HUNK.findall(section):
            start, count = int(ns), int(nl) if nl != "" else 1
            if count:
                lines.update(range(start, start + count))
            else:  # pure deletion: git reports the line *before* the gap
                lines.update(x for x in (start, start + 1) if x >= 1)
    return {p: ls for p, ls in out.items() if ls}


@dataclass
class ChangedFunction:
    path: str  # repo-relative
    function: SourceFunction
    changed_lines: list[int]  # file line numbers (head side) inside the function
    source: str  # full head-side file text
    subsystem: str = "other"

    def target(self, repo: Path) -> Target:
        f = self.function
        return Target(repo / self.path, self.source, f.start, f.end, f.name, f.start_line, f.end_line,
                      repo, self.path, self.subsystem)


def path_selected(path: str, patterns: list[str] | None, include_tests: bool,
                  profile: ProjectProfile | None = None) -> bool:
    profile = profile or default_profile()
    if patterns and not any(fnmatch.fnmatch(path, p) for p in patterns):
        return False
    if profile.is_production(path):
        return True
    # Tests/benches/fuzz targets only when asked for; vendored subtrees never. Test files may have
    # their own suffix (Elixir's .exs), or be in a language the extractor does not read (.py).
    return (include_tests and not profile.is_vendored(path)
            and (profile.is_source(path) or (profile.is_test_path(path) and can_parse(path, profile.extractor))))


@dataclass
class ChangeSet:
    functions: list[ChangedFunction]
    skipped_files: dict[str, str]  # path -> reason
    unmapped_lines: dict[str, list[int]]  # changed lines outside any function (globals, decls, ...)


def changed_functions(rng: DiffRange, paths: list[str] | None = None,
                      include_tests: bool = False, profile: ProjectProfile | None = None) -> ChangeSet:
    profile = profile or default_profile()
    diff = _git(rng.repo, "diff", "-U0", "--no-color", "--no-ext-diff", "-M", rng.merge_base, rng.head_commit)
    funcs: list[ChangedFunction] = []
    skipped: dict[str, str] = {}
    unmapped: dict[str, list[int]] = {}
    for path, lines in parse_changed_lines(diff).items():
        if not path_selected(path, paths, include_tests, profile):
            skipped[path] = "not selected (non-production source or --path filter)"
            continue
        src = _git(rng.repo, "show", f"{rng.head_commit}:{path}")
        remaining = set(lines)
        for f in find_functions(src, profile.extractor):
            if f.test and not include_tests:
                continue  # inline test code (Rust #[cfg(test)]): its lines are reported unmapped
            inside = sorted(l for l in lines if f.start_line <= l <= f.end_line)
            if inside:
                funcs.append(ChangedFunction(path, f, inside, src, profile.subsystem_for_path(path)))
                remaining -= set(inside)
        if remaining:
            unmapped[path] = sorted(remaining)
    return ChangeSet(funcs, skipped, unmapped)
