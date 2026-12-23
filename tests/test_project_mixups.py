"""Records of one project must not end up in another's index or prompt."""

import dataclasses
import json
from pathlib import Path

import pytest

from mutant_rag.cli import main
from mutant_rag.index import BugIndex
from mutant_rag.records import UNREVIEWED, load_records, make_record_id, write_jsonl
from mutant_rag.synthetic import synthetic_records

INDEX = ["index", "--embedder", "hashing-64", "--runs-dir", "runs"]
SECP = "data/secp256k1/bugs.jsonl"


def as_project(records, project):
    return [dataclasses.replace(r, project=project, label=UNREVIEWED,
                                id=make_record_id(project, r.commit_sha, r.file_path, r.function_name))
            for r in records]


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    btc = synthetic_records()
    write_jsonl("data/bitcoin-core/bugs.jsonl", btc)
    write_jsonl(SECP, as_project(btc[:3], "secp256k1"))
    write_jsonl("mixed.jsonl", as_project(btc[:3], "secp256k1") + as_project(btc[3:5], "bitcoin-core"))
    write_jsonl("empty.jsonl", [])
    assert main(INDEX) == 0
    return btc


def indexed(project):
    return {e.record.id for e in BugIndex.load(f"data/{project}/index").entries.values()}


def index_run():
    run = max(Path("runs").glob("*_index_*"), key=lambda d: d.stat().st_mtime_ns)
    return json.loads((run / "run.json").read_text())


# ---- index ------------------------------------------------------------------

def test_index_writes_to_the_index_of_the_datasets_project(data):
    before = indexed("bitcoin-core")
    assert main([*INDEX, "--dataset", SECP, "--include-unreviewed"]) == 0
    assert indexed("bitcoin-core") == before == {r.id for r in data}
    assert indexed("secp256k1") == {r.id for r in load_records(SECP)}
    assert index_run()["project"]["name"] == "secp256k1"


@pytest.mark.parametrize("argv, message", [
    (["--dataset", "mixed.jsonl"], "records from bitcoin-core, secp256k1"),
    (["--dataset", SECP, "--dataset", "data/bitcoin-core/bugs.jsonl"], "records from bitcoin-core, secp256k1"),
    (["--dataset", SECP, "--project", "bitcoin-core"], "not only from --project bitcoin-core"),
    (["--dataset", "empty.jsonl"], "no records"),
])
def test_index_refuses_to_guess_an_index(data, capsys, argv, message):
    before = indexed("bitcoin-core")
    assert main([*INDEX, *argv, "--include-unreviewed", "--rebuild"]) == 1
    err = capsys.readouterr().err
    assert message in err and "--index-dir" in err
    assert indexed("bitcoin-core") == before
    assert not Path("data/secp256k1/index").exists()


def test_index_dir_still_allows_any_mix_and_missing_datasets_are_reported(data, capsys):
    assert main([*INDEX, "--dataset", "mixed.jsonl", "--index-dir", "ix", "--include-unreviewed"]) == 0
    assert len(BugIndex.load("ix")) == 5
    assert "project" not in index_run()
    assert main([*INDEX, "--dataset", "nope.jsonl"]) == 1
    assert "dataset not found: nope.jsonl" in capsys.readouterr().err


# ---- triage -----------------------------------------------------------------

def triage_meta():
    run = max(Path("runs").glob("*_triage_*"), key=lambda d: d.stat().st_mtime_ns)
    return json.loads((run / "triage_meta.json").read_text())


def test_triage_uses_the_profile_of_the_records(data):
    assert main(["triage", "--dataset", SECP, "--dry-run", "--runs-dir", "runs"]) == 0
    assert "expert libsecp256k1 reviewer" in triage_meta()["system_prompt"]


def test_triage_never_judges_another_projects_records(data, capsys):
    base = ["triage", "--dry-run", "--runs-dir", "runs", "--dataset"]
    assert main([*base, SECP, "--project", "bitcoin-core"]) == 1
    assert "no records to triage from project bitcoin-core" in capsys.readouterr().err
    assert main([*base, "mixed.jsonl"]) == 1
    assert "several projects: bitcoin-core (2), secp256k1 (3)" in capsys.readouterr().err
    assert main([*base, "mixed.jsonl", "--project", "secp256k1"]) == 0
    ids = triage_meta()["record_ids"]
    assert len(ids) == 3 and all(i.startswith("secp256k1:") for i in ids)


def test_triage_needs_the_profile_file_of_a_custom_project(data, capsys):
    write_jsonl("c.jsonl", as_project(data[:1], "mylib"))
    base = ["triage", "--dry-run", "--runs-dir", "runs", "--dataset", "c.jsonl"]
    assert main(base) == 1
    assert "--project path/to/profile.toml" in capsys.readouterr().err
    Path("p.toml").write_text('name = "mylib"\ndisplay_name = "MyLib"\n')
    assert main([*base, "--project", "p.toml"]) == 0
    assert "expert MyLib reviewer" in triage_meta()["system_prompt"]


def test_triage_hint_names_the_project_and_dataset(data, fake_claude, capsys):
    fake_claude.respond({"results": []})
    main(["triage", "--dataset", SECP, "--claude-bin", fake_claude.binary, "--runs-dir", "runs"])
    assert f"index --project secp256k1 --dataset {SECP} --triage-min-confidence 0.8" in capsys.readouterr().out
