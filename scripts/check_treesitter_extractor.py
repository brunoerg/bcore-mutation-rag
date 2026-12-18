#!/usr/bin/env python3
"""Sanity-check a tree-sitter extractor on a checkout, against a lexical scan for definitions.

tree-sitter is a real parser, so unlike the C/C++ heuristic (see check_cpp_extractor.py) the
question is not whether it finds the braces but whether the grammar parses the code and whether
the extractor's spec covers the language's definition forms. For every production source file of
the profile this reports:

* parse errors: files where tree-sitter needed error recovery (their functions may be cut short)
* lexical definitions (a line starting with `fn`/`def`/...) that no extracted function covers,
  apart from those without a body and those in code templates (`macro_rules!`, `quote`), which
  the extractor skips on purpose
* extracted functions that do not start on a lexical definition line

    python scripts/check_treesitter_extractor.py --repo ~/src/rust-bitcoin --project rust-bitcoin
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mutant_rag.functions import find_functions  # noqa: E402
from mutant_rag.profile import load_profile  # noqa: E402
from mutant_rag.treesitter import _parser  # noqa: E402

# A line that starts a definition, per grammar. Matches trait/extern signatures too (no body).
LEXICAL = {
    "rust": re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?"
                       r"(?:extern\s+\"[^\"]*\"\s+)?fn\s+\w+"),
    "elixir": re.compile(r"^\s*(?:def|defp|defmacro|defmacrop|defn|defnp)\s+[\w?!]+"),
}
# Lexical definitions that are expected to have no extracted function.
BODYLESS = {
    "rust": re.compile(r"\)\s*(?:->[^{;]*)?(?:where[^{;]*)?;\s*$"),  # `fn f(&self) -> u8;`
    "elixir": re.compile(r"^\s*def\w*\s+[\w?!]+(?:\([^)]*\))?\s*$"),  # `def f(a, b \\ 1)` (head only)
}


def _rust_declaration(grammar: str, lines: list[str], n: int) -> bool:
    """A multi-line `fn` signature ending in `;` (a trait method or extern declaration)."""
    if grammar != "rust":
        return False
    text = re.sub(r"\[[^\]]*\]", "", "\n".join(lines[n - 1:n + 20]))  # `[u8; 32]` is not the end
    ends = [i for i in (text.find("{"), text.find(";")) if i >= 0]
    return bool(ends) and text[min(ends)] == ";"


def _template_lines(root) -> set[int]:
    """1-based lines inside code templates, which are not definitions: Rust `macro_rules!` bodies,
    Elixir `quote do ... end` blocks."""
    out: set[int] = set()
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type == "macro_definition" or (n.type == "call" and n.child_by_field_name("target") is not None
                                            and n.child_by_field_name("target").text == b"quote"):
            out.update(range(n.start_point[0] + 1, n.end_point[0] + 2))
        else:
            stack.extend(n.children)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--examples", type=int, default=10)
    args = ap.parse_args()
    profile = load_profile(args.project)
    cfg = profile.extractor
    if cfg.backend != "tree-sitter":
        sys.exit(f"{args.project} does not use the tree-sitter extractor; see check_cpp_extractor.py")
    lexical, bodyless = LEXICAL[cfg.grammar], BODYLESS[cfg.grammar]
    files = subprocess.run(["git", "-C", args.repo, "ls-files"], capture_output=True, text=True,
                           check=True).stdout.split()
    files = [f for f in files if profile.is_production(f)]
    st: Counter = Counter()
    ex: dict[str, list[str]] = {"parse_error": [], "uncovered": [], "not_lexical": []}
    for rel in files:
        src = (Path(args.repo) / rel).read_text(encoding="utf-8", errors="replace")
        st["files"] += 1
        tree = _parser(cfg.grammar).parse(src.encode())
        templates = _template_lines(tree.root_node)
        if tree.root_node.has_error:
            st["parse_error_files"] += 1
            ex["parse_error"].append(rel)
        funcs = find_functions(src, cfg)
        st["functions"] += len(funcs)
        st["test_functions"] += sum(f.test for f in funcs)
        lines = src.splitlines()
        lex = [i + 1 for i, line in enumerate(lines) if lexical.match(line)]
        for n in lex:
            st["lexical_defs"] += 1
            if any(f.start_line <= n <= f.end_line for f in funcs):
                st["covered"] += 1
            elif bodyless.search(lines[n - 1]) or _rust_declaration(cfg.grammar, lines, n):
                st["bodyless"] += 1
            elif n in templates:
                st["in_template"] += 1
            else:
                st["uncovered"] += 1
                ex["uncovered"].append(f"{rel}:{n}: {lines[n - 1].strip()[:90]}")
        for f in funcs:
            if f.start_line not in lex:
                st["not_lexical"] += 1
                ex["not_lexical"].append(f"{rel}:{f.start_line}: {f.name}: {lines[f.start_line - 1].strip()[:70]}")
    print(f"{args.project} ({cfg.grammar}): {st['files']} production files, {st['functions']} functions "
          f"({st['test_functions']} in test code)")
    print(f"  files with parse errors: {st['parse_error_files']}")
    print(f"  lexical definitions: {st['lexical_defs']}: covered {st['covered']}, without a body "
          f"{st['bodyless']}, in macro templates {st['in_template']}, uncovered {st['uncovered']}")
    print(f"  functions not starting on a lexical definition line: {st['not_lexical']}")
    for k, v in ex.items():
        if v:
            print(f"\n  -- {k} ({len(v)})")
            for line in v[:args.examples]:
                print(f"     {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
