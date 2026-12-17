"""Retrieving historical fixes from other projects: --from-project, several indexes, prompt labels."""

import dataclasses
import json
from pathlib import Path

import pytest

from mutant_rag.cli import main
from mutant_rag.embedding import make_embedder
from mutant_rag.index import BugIndex
from mutant_rag.records import make_record_id, write_jsonl
from mutant_rag.retrieval import MultiRetriever, Query, RetrievalFilter, Retriever
from mutant_rag.synthetic import synthetic_records

from .test_e2e import POOL

EMB = ["--embedder", "hashing-256"]


def as_project(records, project):
    return [dataclasses.replace(r, project=project,
                                id=make_record_id(project, r.commit_sha, r.file_path, r.function_name))
            for r in records]


@pytest.fixture
def workspace(tmp_path, monkeypatch, make_repo):
    """data/bitcoin-core and data/secp256k1 datasets and indexes, and a Bitcoin Core-like target."""
    monkeypatch.chdir(tmp_path)
    btc = synthetic_records()
    for project, recs in (("bitcoin-core", btc), ("secp256k1", as_project(btc, "secp256k1"))):
        write_jsonl(Path("data", project, "bugs.jsonl"), recs)
        assert main(["index", "--project", project, "--runs-dir", "runs", *EMB]) == 0
    repo = make_repo({"src/txmempool.cpp": POOL}, name="bitcoin")
    return str(repo / "src/txmempool.cpp")


def search(target, *extra, capsys):
    capsys.readouterr()
    assert main(["search", "--file", target, "--function", "LimitSize", "--top-k", "4", "--json",
                 "--runs-dir", "runs", *extra]) == 0
    return json.loads(capsys.readouterr().out)


def last_run(kind="search"):
    # Run ids start with a timestamp in seconds, so order runs of the same second by creation.
    return max(Path("runs").glob(f"*_{kind}_*"), key=lambda d: d.stat().st_mtime_ns)


def test_default_retrieves_only_from_the_targets_project(workspace, capsys):
    hits = search(workspace, capsys=capsys)
    assert hits and {h["project"] for h in hits} == {"bitcoin-core"}
    ret = json.loads((last_run() / "retrieval.json").read_text())
    assert ret["filter"]["projects"] == ["bitcoin-core"]
    assert ret["index_dir"].endswith("data/bitcoin-core/index")  # one index: the original keys


def test_from_project_selects_other_and_several_projects(workspace, capsys):
    hits = search(workspace, "--from-project", "secp256k1", capsys=capsys)
    assert {h["project"] for h in hits} == {"secp256k1"}

    both = search(workspace, "--from-project", "bitcoin-core", "--from-project", "secp256k1", capsys=capsys)
    # The two datasets hold the same fixes, so each top fix comes back once per project, side by side.
    assert {h["project"] for h in both} == {"bitcoin-core", "secp256k1"}
    assert [h["score"] for h in both] == sorted((h["score"] for h in both), reverse=True)
    assert [h["rank"] for h in both] == [1, 2, 3, 4]
    assert both[0]["function_name"] == both[1]["function_name"]
    ret = json.loads((last_run() / "retrieval.json").read_text())
    assert [Path(i["index_dir"]).parent.name for i in ret["indexes"]] == ["bitcoin-core", "secp256k1"]

    assert search(workspace, "--from-project", "all", capsys=capsys) == both


def test_missing_project_index_and_bad_combinations(workspace, capsys):
    with pytest.raises(SystemExit, match="index --project libbitcoin-system"):
        search(workspace, "--from-project", "libbitcoin-system", capsys=capsys)
    with pytest.raises(SystemExit, match="cannot be combined"):
        search(workspace, "--from-project", "all", "--from-project", "secp256k1", capsys=capsys)


def test_combined_index_is_filtered_by_project(workspace, capsys):
    assert main(["index", "--dataset", "data/bitcoin-core/bugs.jsonl", "--dataset", "data/secp256k1/bugs.jsonl",
                 "--index-dir", "combined", "--runs-dir", "runs", *EMB]) == 0
    own = search(workspace, "--index-dir", "combined", capsys=capsys)
    assert {h["project"] for h in own} == {"bitcoin-core"}
    other = search(workspace, "--index-dir", "combined", "--from-project", "secp256k1", capsys=capsys)
    assert {h["project"] for h in other} == {"secp256k1"}


def test_prompt_labels_fixes_from_other_projects(workspace, capsys):
    def prompt(*extra):
        assert main(["generate", "--file", workspace, "--function", "LimitSize", "--top-k", "2", "--dry-run",
                     "--runs-dir", "runs", *extra]) == 0
        return (last_run("generate") / "prompt.txt").read_text()

    own = prompt()
    assert "another codebase" not in own and "other codebases" not in own
    other = prompt("--from-project", "secp256k1")
    assert other.count("- project: libsecp256k1 (another codebase)\n") == 2
    assert "Some fixes below come from other codebases (libsecp256k1), not from Bitcoin Core." in other
    assert "## Historical bug ID: secp256k1:" in other


def test_multi_retriever_requires_one_embedder(tmp_path):
    recs = synthetic_records()
    retrievers = []
    for dim in (128, 256):
        emb = make_embedder(f"hashing-{dim}")
        idx = BugIndex(emb.name, emb.dim)
        idx.upsert(recs, emb)
        retrievers.append(Retriever(idx, emb))
    with pytest.raises(ValueError, match="different embedders"):
        MultiRetriever(retrievers)
    # One retriever behaves exactly like the plain Retriever.
    q = Query(recs[0].buggy_code, recs[0].function_name)
    flt = RetrievalFilter(projects=("bitcoin-core",))
    assert ([(c.record.id, c.score) for c in MultiRetriever(retrievers[:1]).search(q, 3, flt)]
            == [(c.record.id, c.score) for c in retrievers[0].search(q, 3, flt)])


def noise(tag):
    """A long function of tokens no other record or target uses, so it scores low against anything."""
    return "void %s() {\n%s}\n" % (tag, "".join(f"    {tag}_{j}();\n" for j in range(200)))


def test_balanced_mix_interleaves_projects(workspace, capsys):
    # A third project whose fixes look nothing like the target: a plain score merge never reaches them.
    unlike = as_project([dataclasses.replace(r, function_name=f"g{i}", file_path="src/g.cpp", subsystem="g", commit_message="Fix g.",
                                             buggy_code=noise(f"q{i}"), fixed_code=noise(f"w{i}"),
                                             diff=f"-    q{i}_0();\n+    w{i}_0();\n")
                         for i, r in enumerate(synthetic_records()[:3])], "libbitcoin-system")
    write_jsonl(Path("data/libbitcoin-system/bugs.jsonl"), unlike)
    assert main(["index", "--project", "libbitcoin-system", "--runs-dir", "runs", *EMB]) == 0
    two = ["--from-project", "libbitcoin-system", "--from-project", "bitcoin-core"]

    scored = search(workspace, *two, "--mix", "score", capsys=capsys)
    assert {h["project"] for h in scored} == {"bitcoin-core"}
    balanced = search(workspace, *two, capsys=capsys)
    # The target's project comes first, whatever the order of --from-project.
    assert [h["project"] for h in balanced] == ["bitcoin-core", "libbitcoin-system"] * 2
    assert [h["rank"] for h in balanced] == [1, 2, 3, 4]
    assert json.loads((last_run() / "retrieval.json").read_text())["balance"] == ["bitcoin-core", "libbitcoin-system"]
    # An empty/partial index dir does not break --from-project all.
    Path("data/empty-proj/index").mkdir(parents=True)
    assert [h["project"] for h in search(workspace, "--from-project", "all", capsys=capsys)] == [
        "bitcoin-core", "libbitcoin-system", "secp256k1", "bitcoin-core"]


def test_multi_retriever_encodes_query_once_across_balanced_projects():
    from mutant_rag.embedding import HashingEmbedder

    class CountingEmbedder(HashingEmbedder):
        def __init__(self):
            super().__init__(64)
            self.calls = 0

        def encode(self, texts):
            self.calls += 1
            return super().encode(texts)

    emb = CountingEmbedder()
    recs = synthetic_records()[:2]
    retrievers = []
    for proj in ("bitcoin-core", "secp256k1", "libbitcoin-system"):
        idx = BugIndex.create(emb)
        idx.upsert(as_project(recs, proj), emb)
        retrievers.append(Retriever(idx, emb))
    emb.calls = 0
    hits = MultiRetriever(retrievers).search(
        Query(recs[0].buggy_code), top_k=3, balance=("bitcoin-core", "secp256k1", "libbitcoin-system"),
    )
    assert [h.record.project for h in hits] == ["bitcoin-core", "secp256k1", "libbitcoin-system"]
    assert emb.calls == 1
