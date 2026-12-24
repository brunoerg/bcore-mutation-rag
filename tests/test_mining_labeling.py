import io

import pytest

from mutant_rag.labeling import interactive_review, label_stats, set_label
from mutant_rag.mining import MiningConfig, MiningStats, is_production_source, mine, score_message
from mutant_rag.profile import load_profile
from mutant_rag.records import CONFIRMED, REJECTED, UNREVIEWED, load_records, write_jsonl

from .conftest import git


def test_score_message():
    s_bug, reasons = score_message("validation: fix integer overflow in CheckBlock")
    s_typo, _ = score_message("doc: fix typo")
    s_scripted, _ = score_message("scripted-diff: fix naming")
    assert s_bug >= 2 and any("overflow" in r for r in reasons)
    assert s_typo < 2 and s_scripted < 2


def test_is_production_source():
    assert is_production_source("src/wallet/spend.cpp")
    assert not is_production_source("src/test/util_tests.cpp")
    assert not is_production_source("src/wallet/test/spend_tests.cpp")
    assert not is_production_source("src/leveldb/db/db_impl.cc")
    assert not is_production_source("doc/release-notes.md")


def test_mine_extracts_only_real_candidate(history):
    repo, fix_sha = history
    stats = MiningStats()
    recs = list(mine(repo, MiningConfig(), stats))
    assert [r.commit_sha for r in recs] == [fix_sha]
    r = recs[0]
    assert r.function_name == "CTxMemPool::LimitSize"
    assert r.file_path == "src/txmempool.cpp" and r.subsystem == "mempool"
    assert ">= limit" in r.buggy_code and "> limit" in r.fixed_code and ">= limit" not in r.fixed_code
    assert "-    while (!mapTx.empty() && DynamicMemoryUsage() >= limit) {" in r.diff
    assert r.label == UNREVIEWED and r.source == "mined"
    assert any("tests" in x for x in r.candidate_reasons)
    assert stats.size_filtered == 1  # the 80-function commit
    # Mining is read-only.
    assert git(repo, "status", "--porcelain") == ""


def test_labeling_roundtrip(tmp_path, records):
    p = tmp_path / "d.jsonl"
    for r in records:
        r.label = UNREVIEWED
    write_jsonl(p, records)
    set_label(p, records[0].id[:20], REJECTED, notes="refactor", reviewer="alice")
    assert load_records(p)[0].label == REJECTED and load_records(p)[0].reviewer == "alice"
    answers = iter(["?", "y off-by-one", "s", "n", "q"])
    done = interactive_review(p, reviewer="bob", input_fn=lambda _: next(answers), out=io.StringIO())
    assert done == {CONFIRMED: 1, "skipped": 1, REJECTED: 1}
    stats = label_stats(p)
    assert stats["labels"][CONFIRMED] == 1 and stats["labels"][REJECTED] == 2
    confirmed = [r for r in load_records(p) if r.label == CONFIRMED][0]
    assert confirmed.label_notes == "off-by-one" and confirmed.reviewer == "bob"


def test_set_label_errors(tmp_path, records):
    p = tmp_path / "d.jsonl"
    write_jsonl(p, records)
    with pytest.raises(KeyError):
        set_label(p, "nope", CONFIRMED)
    with pytest.raises(ValueError, match="ambiguous"):
        set_label(p, "5e5e", CONFIRMED)


# ---- pairing old and new functions ----

def mined(make_repo, path, old, new, project):
    repo = make_repo({path: old})
    (repo / path).write_text(new)
    git(repo, "commit", "-qam", "Fix crash bug")
    return [(r.function_name, r.buggy_code, r.fixed_code)
            for r in mine(repo, MiningConfig(), profile=load_profile(project))]


def test_added_trait_method_is_not_paired_with_another_types(make_repo):
    b = "impl Display for B {\n    fn fmt(&self) -> u8 { 2 }\n}\n"
    a = "impl Display for A {\n    fn fmt(&self) -> u8 { 9 }\n}\n"
    assert mined(make_repo, "units/src/a.rs", b, b + "\n" + a, "rust-bitcoin") == []


def test_added_elixir_arity_is_not_paired_with_the_other(make_repo):
    old = "defmodule M do\n  def go(a) do\n    a\n  end\nend\n"
    new = "defmodule M do\n  def go(a) do\n    a\n  end\n\n  def go(a, b) do\n    a + b\n  end\nend\n"
    assert mined(make_repo, "lib/m.ex", old, new, "exnode") == []


F_INT = "int F(int a)\n{\n    return a;\n}\n"
F_STR = "int F(std::string s)\n{\n    return s.size();\n}\n"


@pytest.mark.parametrize("new", [F_INT + F_STR, F_INT + "\n" + F_STR, F_STR + "\n" + F_INT])
def test_added_cpp_overload_is_not_paired_with_the_old_one(make_repo, new):
    assert mined(make_repo, "src/a.cpp", F_INT, new, "bitcoin-core") == []


def test_fixed_overload_is_paired_with_its_own_old_version(make_repo):
    fixed = F_STR.replace("s.size()", "s.size() - 1")
    assert (mined(make_repo, "src/a.cpp", F_INT + "\n" + F_STR, F_INT + "\n" + fixed, "bitcoin-core")
            == [("F", F_STR.rstrip(), fixed.rstrip())])
