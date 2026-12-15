"""Incremental (PR / diff-based) mutation testing."""

import json

import pytest

from mutant_rag.cli import main
from mutant_rag.generation import build_prompt, postprocess
from mutant_rag.pr import changed_functions, parse_changed_lines, resolve_range
from mutant_rag.records import write_jsonl
from mutant_rag.retrieval import RetrievedBug
from mutant_rag.synthetic import synthetic_records

from .conftest import HAS_CXX, git

BASE = """#include <cstddef>
#include <vector>

struct Pool {
    std::vector<int> mapTx;
    size_t DynamicMemoryUsage() const { return mapTx.size() * 100; }
    void RemoveWorst() { mapTx.pop_back(); }
    size_t LimitSize(size_t limit);
    size_t Count() const;
};

int Untouched(int x)
{
    return x + 1;
}

size_t Pool::LimitSize(size_t limit)
{
    size_t removed = 0;
    while (DynamicMemoryUsage() > limit && !mapTx.empty()) {
        RemoveWorst();
        ++removed;
    }
    return removed;
}
"""
# The PR reorders the loop condition and adds an out-of-line Count().
HEAD = BASE.replace("while (DynamicMemoryUsage() > limit && !mapTx.empty()) {",
                    "while (!mapTx.empty() && DynamicMemoryUsage() > limit) {") + """
size_t Pool::Count() const
{
    return mapTx.size();
}
"""
TEST = """#include "../txmempool.cpp"
int main() { Pool p{{1, 2, 3}}; return p.LimitSize(200) == 1 ? 0 : 1; }
"""


@pytest.fixture
def pr_repo(make_repo):
    """main: BASE; branch `pr`: HEAD plus a test-file change. Left checked out on main."""
    repo = make_repo({"src/txmempool.cpp": BASE, "src/test/pool_test.cpp": TEST}, name="bitcoin")
    git(repo, "checkout", "-q", "-b", "pr")
    (repo / "src/txmempool.cpp").write_text(HEAD)
    (repo / "src/test/pool_test.cpp").write_text(TEST + "// more tests\n")
    git(repo, "commit", "-qam", "mempool: reorder trim loop, add Count")
    git(repo, "checkout", "-q", "main")
    return repo


def test_parse_changed_lines():
    diff = """diff --git a/src/a.cpp b/src/a.cpp
--- a/src/a.cpp
+++ b/src/a.cpp
@@ -3 +3 @@ x
-old
+new
@@ -10,2 +10,0 @@ x
-gone
-gone
@@ -20,0 +19,2 @@ x
+add
+add
diff --git a/src/b.cpp b/src/b.cpp
deleted file mode 100644
--- a/src/b.cpp
+++ /dev/null
@@ -1,2 +0,0 @@
-x
-y
diff --git a/src/c.h b/src/c.h
new file mode 100644
--- /dev/null
+++ b/src/c.h
@@ -0,0 +1,3 @@
+a
+b
+c
"""
    assert parse_changed_lines(diff) == {"src/a.cpp": {3, 10, 11, 19, 20}, "src/c.h": {1, 2, 3}}


def test_changed_functions_uses_head_and_skips_tests(pr_repo):
    rng = resolve_range(pr_repo, "main", "pr")
    assert rng.merge_base == git(pr_repo, "rev-parse", "main").strip()
    assert rng.head_commit == git(pr_repo, "rev-parse", "pr").strip() and len(rng.commits) == 1
    cs = changed_functions(rng)
    got = {(f.path, f.function.name): f.changed_lines for f in cs.functions}
    loop_line = HEAD.splitlines().index("    while (!mapTx.empty() && DynamicMemoryUsage() > limit) {") + 1
    assert got[("src/txmempool.cpp", "Pool::LimitSize")] == [loop_line]
    assert ("src/txmempool.cpp", "Pool::Count") in got
    assert all(name != "Untouched" for _, name in got)
    assert "src/test/pool_test.cpp" in cs.skipped_files
    assert "src/test/pool_test.cpp" in {f.path for f in changed_functions(rng, include_tests=True).functions} | set(
        changed_functions(rng, include_tests=True).unmapped_lines)
    assert changed_functions(rng, paths=["src/wallet/*"]).functions == []
    assert git(pr_repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"  # nothing checked out


def test_postprocess_rejects_mutants_outside_the_diff(pr_repo):
    rng = resolve_range(pr_repo, "main", "pr")
    cf = next(f for f in changed_functions(rng).functions if f.function.name == "Pool::LimitSize")
    target = cf.target(rng.repo)
    rec = synthetic_records()[0]
    ex = [RetrievedBug(rec, 1.0, {"dense": 1.0}, 1)]
    raw = [
        {"original_snippet": "DynamicMemoryUsage() > limit", "mutated_snippet": "DynamicMemoryUsage() >= limit",
         "historical_bug_ids": [rec.id]},
        {"original_snippet": "        RemoveWorst();", "mutated_snippet": "", "historical_bug_ids": [rec.id]},
        {"original_snippet": "    size_t removed = 0;", "mutated_snippet": "    size_t removed = 1;",
         "historical_bug_ids": [rec.id]},
    ]
    strict = postprocess(raw, target, ex, 3, cf.changed_lines, 0)
    assert [m.status for m in strict] == ["candidate", "rejected", "rejected"]
    assert {m.reject_reason for m in strict[1:]} == {"outside_pr_diff"}
    assert strict[0].function == "Pool::LimitSize"
    near = postprocess(raw, target, ex, 3, cf.changed_lines, 1)  # RemoveWorst() and `removed = 0` are adjacent
    assert [m.status for m in near] == ["candidate", "candidate", "candidate"]
    assert [m.status for m in postprocess(raw, target, ex, 3)] == ["candidate"] * 3  # no diff: no filter

    prompt = build_prompt(target, ex, 3, 3, changed_lines=cf.changed_lines, context_lines=0)
    assert "# Lines changed by the pull request" in prompt
    assert "   4 |     while (!mapTx.empty() && DynamicMemoryUsage() > limit) {" in prompt
    assert "Lines changed by the pull request" not in build_prompt(target, ex, 3, 3)


@pytest.mark.skipif(not HAS_CXX, reason="needs a C++ compiler")
def test_pr_end_to_end(tmp_path, pr_repo, fake_claude, capsys):
    data = tmp_path / "bugs.jsonl"
    records = synthetic_records()
    write_jsonl(data, records)
    idx, runs = str(tmp_path / "index"), str(tmp_path / "runs")
    assert main(["index", "--dataset", str(data), "--index-dir", idx, "--embedder", "hashing-256",
                 "--runs-dir", runs]) == 0
    trim = next(r for r in records if r.function_name == "CTxMemPool::TrimToSize").id

    # One canned response serves every function; snippets that don't exist in a function are rejected.
    fake_claude.respond({"mutants": [
        {"original_snippet": "DynamicMemoryUsage() > limit", "mutated_snippet": "DynamicMemoryUsage() >= limit",
         "explanation": "off-by-one on the changed line", "historical_bug_ids": [trim],
         "bug_pattern": "off-by-one", "expected_behavior_change": "evicts at equality"},
        {"original_snippet": "        ++removed;", "mutated_snippet": "        removed += 2;",
         "explanation": "unchanged line", "historical_bug_ids": [trim],
         "bug_pattern": "wrong counter", "expected_behavior_change": "wrong count"},
        {"original_snippet": "    return mapTx.size();", "mutated_snippet": "    return mapTx.size() - 1;",
         "explanation": "new function, untested", "historical_bug_ids": [trim],
         "bug_pattern": "off-by-one", "expected_behavior_change": "count is one short"},
    ]})
    out = tmp_path / "pr_mutants.json"
    assert main(["pr", "--repo", str(pr_repo), "--base", "main", "--head", "pr", "--top-k", "8",
                 "--index-dir", idx, "--runs-dir", runs, "--claude-bin", fake_claude.binary,
                 "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    head = git(pr_repo, "rev-parse", "pr").strip()
    assert doc["kind"] == "pr" and doc["pr"]["head_commit"] == head
    assert {t["target"]["function_name"] for t in doc["targets"]} == {"Pool::LimitSize", "Pool::Count"}
    by_fn = {}
    for m in doc["mutants"]:
        by_fn.setdefault(m["function"], []).append((m["status"], m["reject_reason"]))
    assert by_fn["Pool::LimitSize"] == [("candidate", ""), ("rejected", "outside_pr_diff"),
                                        ("rejected", "snippet_not_found")]
    assert by_fn["Pool::Count"] == [("rejected", "snippet_not_found"), ("rejected", "snippet_not_found"),
                                    ("candidate", "")]
    pr_run = next(p for p in (tmp_path / "runs").iterdir() if "_pr_" in p.name)
    prompts = sorted(pr_run.glob("functions/*/prompt.txt"))
    assert len(prompts) == 2 and all("Lines changed by the pull request" in p.read_text() for p in prompts)
    assert git(pr_repo, "status", "--porcelain") == ""

    # Validate once for the whole PR, at the PR head, while main stays checked out.
    val_out = tmp_path / "validation.json"
    assert main(["validate", "--input", str(out), "--runs-dir", runs, "--out", str(val_out),
                 "--build-cmd", "c++ -std=c++17 -o pool_test src/test/pool_test.cpp",
                 "--test-cmd", "./pool_test"]) == 0
    val = json.loads(val_out.read_text())
    assert val["base_commit"] == head
    assert val["baseline"]["status"] == "survived"
    assert sorted(r["status"] for r in val["results"]) == ["killed", "survived"]  # Count() has no test
    assert git(pr_repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"


def test_pr_dry_run_and_empty_diff(tmp_path, pr_repo, capsys):
    data = tmp_path / "bugs.jsonl"
    write_jsonl(data, synthetic_records())
    idx, runs = str(tmp_path / "index"), str(tmp_path / "runs")
    assert main(["index", "--dataset", str(data), "--index-dir", idx, "--embedder", "hashing-256",
                 "--runs-dir", runs]) == 0
    assert main(["pr", "--repo", str(pr_repo), "--base", "main", "--head", "pr", "--dry-run",
                 "--index-dir", idx, "--runs-dir", runs, "--claude-bin", "/nonexistent/claude"]) == 0
    assert "prompt saved" in capsys.readouterr().out
    assert main(["pr", "--repo", str(pr_repo), "--base", "main", "--head", "main",
                 "--index-dir", idx, "--runs-dir", runs]) == 0
    assert "nothing to mutate" in capsys.readouterr().out
