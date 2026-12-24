"""Records belong to a project: namespaced ids, legacy upgrade, per-project data paths."""

import copy
import json

import pytest

from mutant_rag import cli
from mutant_rag.generation import resolve_bug_id
from mutant_rag.index import BugIndex
from mutant_rag.labeling import set_label
from mutant_rag.mining import MiningConfig, mine
from mutant_rag.profile import ProfileError, profile_from_dict
from mutant_rag.records import (LEGACY_PROJECT, BugRecord, find_by_id, load_records, make_record_id,
                                merge_records, write_jsonl)


def legacy_dict(r: BugRecord) -> dict:
    """The record as written before project profiles: no `project`, id without namespace."""
    d = r.to_dict()
    del d["project"]
    d["id"] = r.local_id
    return d


def test_ids_are_namespaced_by_project(records):
    assert make_record_id("libbitcoin-system", "a" * 40, "src/x.cpp", "f") == f"libbitcoin-system:{'a' * 12}:src/x.cpp:f"
    r = records[0]
    assert r.project == "bitcoin-core" and r.id.startswith("bitcoin-core:5e5e")
    assert r.local_id == r.id.split(":", 1)[1] and not r.local_id.startswith("bitcoin-core")


def test_legacy_records_are_upgraded_on_read(tmp_path, records):
    path = tmp_path / "bugs.jsonl"
    path.write_text("".join(json.dumps(legacy_dict(r)) + "\n" for r in records))
    loaded = load_records(path)
    assert [r.id for r in loaded] == [r.id for r in records]
    assert {r.project for r in loaded} == {LEGACY_PROJECT}
    # Writing stores the new format; reading it again does not namespace twice.
    write_jsonl(path, loaded)
    first = json.loads(path.read_text().splitlines()[0])
    assert first["project"] == LEGACY_PROJECT and first["id"] == records[0].id
    assert [r.id for r in load_records(path)] == [r.id for r in records]


def test_record_id_must_match_its_project(records):
    d = records[0].to_dict()
    d["project"] = "secp256k1"
    with pytest.raises(ValueError, match="not namespaced by its project"):
        BugRecord.from_dict(d)


def test_remining_over_a_legacy_dataset_adds_no_duplicates(history, tmp_path):
    repo, _ = history
    mined = list(mine(repo, MiningConfig()))
    assert mined and all(r.id.startswith("bitcoin-core:") for r in mined)
    legacy = [BugRecord.from_dict(legacy_dict(r)) for r in mined]  # read back from an old file
    assert len(merge_records(legacy, mine(repo, MiningConfig()))) == len(mined)


def test_mining_with_another_profile_namespaces_records(history):
    repo, fix_sha = history
    prof = profile_from_dict({"name": "other-proj", "sources": {"roots": ["src/"], "non_production": ["src/test/"]}})
    (r,) = mine(repo, MiningConfig(), profile=prof)
    assert r.project == "other-proj" and r.id == f"other-proj:{fix_sha[:12]}:src/txmempool.cpp:CTxMemPool::LimitSize"
    assert r.subsystem == "other"  # no subsystem rules in this profile


def test_lookup_by_prefix_with_or_without_project(tmp_path, records):
    r = records[0]
    sha = r.commit_sha[:10]
    assert find_by_id(records, r.id) == [r]
    assert find_by_id(records, sha) == [r]
    assert find_by_id(records, f"bitcoin-core:{sha}") == [r]
    path = tmp_path / "bugs.jsonl"
    write_jsonl(path, records)
    assert set_label(path, sha, "rejected").id == r.id
    # An exact project-less id is not shadowed by another record that starts with it.
    r1 = BugRecord.from_dict(dict(r.to_dict(), id=f"{r.project}:{'a' * 12}:src/x.cpp:foo", function_name="foo"))
    r2 = BugRecord.from_dict(dict(r.to_dict(), id=f"{r.project}:{'a' * 12}:src/x.cpp:foo_bar", function_name="foo_bar"))
    assert find_by_id([r1, r2], r1.local_id) == [r1]


def test_triage_apply_results_accepts_project_less_ids(records):
    from mutant_rag.triage import apply_results

    batch = records[:2]
    applied, missing = apply_results(
        batch,
        [{"id": batch[0].local_id, "verdict": "bug_fix", "confidence": 0.9,
          "fix_in_this_function": True, "bug_pattern": "op", "reason": "ok"}],
        model="m", run_id="run1",
    )
    assert applied == [batch[0].id] and missing == [batch[1].id]
    assert batch[0].triage_verdict == "bug_fix"


def test_cited_ids_resolve_with_or_without_project(records):
    known = {r.id: r.commit_sha for r in records[:3]}
    r = records[1]
    assert resolve_bug_id(r.id, known) == r.id
    assert resolve_bug_id(r.local_id, known) == r.id  # model dropped the project
    assert resolve_bug_id(r.commit_sha[:10], known) == r.id
    assert resolve_bug_id(r.function_name, known) == r.id
    assert resolve_bug_id("deadbeef00", known) == "deadbeef00"


def test_legacy_index_metadata_is_upgraded_without_reembedding(tmp_path, records, embedder):
    idx = BugIndex.create(embedder)
    idx.upsert(records, embedder)
    idx.save(tmp_path / "ix")
    meta = tmp_path / "ix" / "metadata.jsonl"
    lines = [json.loads(l) for l in meta.read_text().splitlines()]
    for m in lines:
        m["record"] = legacy_dict(BugRecord.from_dict(m["record"]))
    meta.write_text("".join(json.dumps(m) + "\n" for m in lines))

    idx = BugIndex.load(tmp_path / "ix")
    assert sorted(e.record.id for e in idx.entries.values()) == sorted(r.id for r in records)
    stats = idx.upsert(records, embedder)
    assert (stats.added, stats.updated, stats.unchanged) == (0, 0, len(records))
    assert idx.manifest()["projects"] == {"bitcoin-core": len(records)}


@pytest.mark.parametrize("name", ["Bitcoin Core", "a:b", "-x", "UPPER"])
def test_profile_names_must_be_id_and_path_safe(name):
    with pytest.raises(ProfileError, match="must be lower-case"):
        profile_from_dict({"name": name})


# ---- default data paths -----------------------------------------------------

def parse(argv):
    args = cli.build_parser().parse_args(argv)
    cli._fill_default_paths(args)
    return args


def test_default_paths_are_per_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prof = tmp_path / "p.toml"
    prof.write_text('name = "secp256k1"\n')
    assert parse(["mine", "--repo", ".", "--project", str(prof)]).out == "data/secp256k1/bugs.jsonl"
    assert parse(["label", "--project", str(prof)]).dataset == "data/secp256k1/bugs.jsonl"
    assert parse(["triage"]).dataset == "data/bitcoin-core/bugs.jsonl"
    a = parse(["index", "--project", str(prof)])
    assert a.dataset == ["data/secp256k1/bugs.jsonl"] and a.index_dir == "data/secp256k1/index"
    # Retrieval commands resolve their indexes from --from-project when they run (see test_cross_project.py).
    assert parse(["search", "--file", "x.cpp"]).index_dir is None
    # Explicit paths always win.
    assert parse(["index", "--dataset", "d.jsonl", "--index-dir", "ix"]).index_dir == "ix"


def test_bitcoin_core_falls_back_to_the_legacy_layout(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "index").mkdir(parents=True)
    (tmp_path / "data" / "bugs.jsonl").write_text("")
    a = parse(["index"])
    assert a.dataset == ["data/bugs.jsonl"] and a.index_dir == "data/index"
    assert "note: using legacy data/bugs.jsonl" in capsys.readouterr().err
    # Other projects never use the legacy files; once the new layout exists it wins.
    prof = tmp_path / "p.toml"
    prof.write_text('name = "secp256k1"\n')
    assert parse(["index", "--project", str(prof)]).index_dir == "data/secp256k1/index"
    (tmp_path / "data" / "bitcoin-core").mkdir()
    (tmp_path / "data" / "bitcoin-core" / "bugs.jsonl").write_text("")
    assert parse(["triage"]).dataset == "data/bitcoin-core/bugs.jsonl"


def test_exact_project_less_id_beats_a_longer_prefix(records):
    a, b = copy.deepcopy(records[0]), copy.deepcopy(records[0])
    a.function_name, b.function_name = "Check", "CheckBlock"
    a.id = f"bitcoin-core:{a.commit_sha[:12]}:{a.file_path}:Check"
    b.id = f"bitcoin-core:{b.commit_sha[:12]}:{b.file_path}:CheckBlock"
    assert find_by_id([a, b], a.local_id) == [a]
    assert find_by_id([a, b], a.local_id[:10]) == [a, b]  # a bare prefix is still ambiguous
    known = {a.id: a.commit_sha, b.id: b.commit_sha}
    assert resolve_bug_id(a.local_id, known) == a.id
    assert resolve_bug_id(b.local_id, known) == b.id
