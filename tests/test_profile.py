"""Project profiles: loading, validation, and the Bitcoin Core profile's backward compatibility.

`fixtures/bitcoin_core_golden.json` was captured from the code *before* project profiles
existed, when every Bitcoin Core assumption was hardcoded. The bitcoin-core profile must
reproduce it exactly: same path classification, subsystems, mining scores, extracted
functions, logging detection and prompts. Intended differences since then:
  * the test-discovery system prompts (TEST_CONTEXT_PROMPT_VERSION 2) used to say "a C++
    codebase (such as Bitcoin Core)" and now name the profile's project;
  * record ids are namespaced by project (`bitcoin-core:sha:path:function`), which shows up in
    the generation and triage prompts (PROMPT_VERSION 6).
"""

import json
from pathlib import Path

import pytest

from mutant_rag import cpp, generation, mining, pr, test_context, triage
from mutant_rag.cli import _validation_profile, build_parser, main
from mutant_rag.profile import (DEFAULT_PROJECT, ProfileError, available_profiles, default_profile,
                                load_profile, profile_from_dict)
from mutant_rag.retrieval import RetrievedBug
from mutant_rag.synthetic import synthetic_records
from mutant_rag.target import load_target

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = Path(__file__).parent / "fixtures" / "bitcoin_core_golden.json"

PATHS = [
    "src/wallet/spend.cpp", "src/net_processing.cpp", "src/txmempool.cpp", "src/validation.cpp",
    "/abs/bitcoin/src/script/interpreter.cpp", "README.md", "src/test/util_tests.cpp",
    "src/wallet/test/spend_tests.cpp", "src/leveldb/db/db_impl.cc", "doc/release-notes.md",
    "src/secp256k1/src/secp256k1.c", "src/bench/foo.cpp", "src/qt/test/x.cpp", "src/qt/main.cpp",
    "src/crypto/ctaes/ctaes.c", "src/crypto/sha256.cpp", "src/ipc/libmultiprocess/a.cpp", "src/ipc/x.cpp",
    "src/univalue/lib/univalue.cpp", "src/minisketch/src/a.cpp", "src/crc32c/src/a.cc", "src/foo_fuzz.cpp",
    "src/foo_test.h", "src/test/fuzz/addrman.cpp", "test/functional/feature_x.py", "src/addrman.h",
    "src/rpc/blockchain.cpp", "src/pow.cpp", "src/http.cpp", "src/bitcoin-cli.cpp", "src/key.cpp",
    "src/streams.h", "src/common/args.cpp", "src/init.cpp", "src/zmq/z.cpp", "src/x.hpp", "src/x.cxx",
    "src/x.c", "src/kernel/chain.cpp", "src/node/miner.cpp", "lib/src/wallet/a.cpp",
]
MESSAGES = ["validation: fix integer overflow in CheckBlock", "doc: fix typo", "scripted-diff: fix naming",
            "net: fix crash on disconnect\n\nThis fixes a data race.", "build: fix -Wunused", "guix: bump"]
SOURCES = {
    "target_mempool": (ROOT / "examples" / "target_mempool.cpp").read_text(),
    "annotated": "class A {\n  int m_x GUARDED_BY(cs){0};\n  void f() EXCLUSIVE_LOCKS_REQUIRED(cs) { g(); }\n};\n"
                 "MAIN_FUNCTION\n{\n  return 0;\n}\nint h() LIFETIMEBOUND { return 1; }\n",
}
LOGGING = ('LogPrintf("x %d", a);\nWalletLogPrintf("y");\nb = 1; LogDebug(BCLog::NET, "z");\n'
           'std::cout << 1;\nprintf("%d", q);\nc();')


def snapshot(profile) -> dict:
    out = {
        "subsystem": {p: profile.subsystem_for_path(p) for p in PATHS},
        "is_production": {p: mining.is_production_source(p, profile) for p in PATHS},
        "pr_selected": {p: [pr.path_selected(p, None, False, profile), pr.path_selected(p, None, True, profile)]
                        for p in PATHS},
        "test_kind": {p: profile.test_kind(p) for p in PATHS},
        "is_test_path": {p: profile.is_test_path(p) for p in PATHS},
        "score": {m: list(mining.score_message(m, profile)) for m in MESSAGES},
        "functions": {k: [[f.name, f.start_line, f.end_line] for f in cpp.find_functions(s, profile.extractor)]
                      for k, s in SOURCES.items()},
        "strip_logging": generation.strip_logging(LOGGING, profile.logging_call_pattern),
    }
    recs = synthetic_records()
    examples = [RetrievedBug(r, 1.0 - i / 10, rank=i + 1) for i, r in enumerate(recs[:3])]
    target = load_target(ROOT / "examples" / "target_mempool.cpp", repo=ROOT, profile=profile)
    tc = {"tests": [{"path": "src/test/mempool_tests.cpp", "kind": "unit", "covered_behaviors": ["x"],
                     "key_assertions": ["BOOST_CHECK"]}], "observed_gaps": ["g"], "suggested_test_cmds": ["c"]}
    out["target"] = {k: v for k, v in target.to_dict().items() if k not in ("file", "repo")}
    out["gen_system"] = generation.system_prompt(profile)
    out["prompt_plain"] = generation.build_prompt(target, examples, 5, 3, profile=profile)
    out["prompt_tc_pr"] = generation.build_prompt(target, examples, 3, 3, test_context=tc,
                                                  changed_lines=[target.start_line + 2], context_lines=1,
                                                  profile=profile)
    out["triage_system"] = triage.triage_system_prompt(profile)
    out["triage_prompt"] = triage.build_triage_prompt(recs[:2])
    out["tc_agent_system"] = test_context.discovery_system_prompt("agent", profile)
    out["tc_static_system"] = test_context.discovery_system_prompt("static", profile)
    out["tc_agent_prompt"] = test_context.build_discovery_prompt(target, "agent", profile=profile)
    out["tc_static_prompt"] = test_context.build_discovery_prompt(target, "static", static_snippets=[],
                                                                  profile=profile)
    out["tc_schema_cmds"] = test_context.test_context_llm_schema(profile)["properties"]["suggested_test_cmds"]
    return out


def test_bitcoin_core_profile_reproduces_pre_profile_behavior():
    golden = json.loads(GOLDEN.read_text())
    got = snapshot(load_profile("bitcoin-core"))
    assert got.keys() == golden.keys()
    for key in golden:
        assert got[key] == golden[key], key


def test_default_profile_is_bitcoin_core_and_defaults_match_explicit():
    assert DEFAULT_PROJECT == "bitcoin-core" and default_profile() is load_profile("bitcoin-core")
    assert "bitcoin-core" in available_profiles()
    # Calls without a profile behave exactly like calls with the bitcoin-core profile.
    assert generation.system_prompt() == generation.system_prompt(default_profile())
    assert generation.strip_logging(LOGGING) == generation.strip_logging(LOGGING, default_profile().logging_call_pattern)
    assert cpp.find_functions(SOURCES["annotated"]) == cpp.find_functions(SOURCES["annotated"], default_profile().extractor)
    assert mining.is_production_source("src/wallet/spend.cpp")
    assert not pr.path_selected("src/leveldb/db/db_impl.cc", None, True)


MINIMAL_C = """\
name = "tiny-c"
display_name = "TinyC"
language = "C"
code_fence = "c"

[sources]
extensions = [".c", ".h"]
roots = ["src/", "include/"]
vendored = ["src/third_party/"]
non_production = ["src/bench"]
non_production_patterns = ['(^|/)tests?(_[a-z_]+)?\\.(c|h)$']

[subsystems]
rules = [["src/field", "field"], ["include/", "api"]]
default = "core"

[extractor]
annotation_macros = ["MY_ATTR"]
body_macros = { MY_MAIN = "main" }

[mining]
extra_rules = [{ pattern = '\\bconstant[- ]time\\b', weight = 2.0, reason = "constant time" }]

[generation]
do_not_mutate = "   Do NOT mutate VERIFY_CHECK(...).\\n"
logging_call_pattern = '\\bmy_log\\s*\\('

[tests]
kinds = [["unit", 'tests']]
locations = ["Unit tests in `src/tests.c`"]
assertion_examples = "`CHECK(...)`"
cmd_examples = "./tests 16"

[validation]
build_cmd = "make"
test_cmds = ["./tests 1"]
"""


@pytest.fixture
def tiny(tmp_path):
    p = tmp_path / "tiny.toml"
    p.write_text(MINIMAL_C)
    return load_profile(str(p))


def test_custom_profile_drives_every_project_specific_decision(tiny):
    assert tiny.name == "tiny-c" and tiny.sha256 and tiny.source.endswith("tiny.toml")
    assert tiny.is_production("src/field_impl.h") and tiny.is_production("include/secp.h")
    assert not tiny.is_production("src/tests.c") and not tiny.is_production("src/tests_exhaustive.c")
    assert not tiny.is_production("src/bench_ecmult.c") and not tiny.is_production("src/x.cpp")
    assert not tiny.is_production("src/third_party/x.c")
    assert pr.path_selected("src/tests.c", None, True, tiny)
    assert not pr.path_selected("src/third_party/x.c", None, True, tiny)
    assert tiny.subsystem_for_path("src/field_5x52_impl.h") == "field"
    assert tiny.subsystem_for_path("/home/u/tiny/include/x.h") == "api"
    assert tiny.subsystem_for_path("src/group.h") == "core"
    score, reasons = mining.score_message("field: make normalize constant-time", tiny)
    assert score == 2.0 and reasons == ["constant time (+2)"]

    funcs = cpp.find_functions("MY_MAIN\n{\n  return 0;\n}\nstatic int f(void) MY_ATTR(x) { return 1; }\n",
                               tiny.extractor)
    assert [f.name for f in funcs] == ["main", "f"]
    # Bitcoin Core's macros are not known to this profile.
    assert [f.name for f in cpp.find_functions("MAIN_FUNCTION\n{\n  return 0;\n}\n", tiny.extractor)] == []

    assert generation.strip_logging("my_log(1);\nLogPrintf(2);", tiny.logging_call_pattern) == "\nLogPrintf(2);"
    assert generation.system_prompt(tiny).startswith("You are a mutation-testing assistant for TinyC (C).")
    assert triage.triage_system_prompt(tiny).startswith("You are an expert TinyC reviewer")
    assert "TinyC, a C codebase" in test_context.discovery_system_prompt("static", tiny)
    assert "(e.g. ./tests 16)" in test_context.test_context_llm_schema(tiny)["properties"]["suggested_test_cmds"]["description"]


def test_custom_profile_prompts(tiny, tmp_path):
    f = tmp_path / "field.c"
    f.write_text("static int add(int a, int b) {\n    return a + b;\n}\n")
    target = load_target(f, repo=tmp_path, profile=tiny)
    assert target.subsystem == "core" and target.function_name == "add"
    rec = synthetic_records()[0]
    prompt = generation.build_prompt(target, [RetrievedBug(rec, 1.0, rank=1)], 2, 3, profile=tiny)
    assert "```c\nstatic int add" in prompt
    assert "   Do NOT mutate VERIFY_CHECK(...).\n3. Must still compile: keep types, names and syntax valid C.\n" in prompt
    assert "LogPrintf" not in prompt.split("# Historical bug fixes")[0]
    agent = test_context.build_discovery_prompt(target, "agent", profile=tiny)
    assert "   - Unit tests in `src/tests.c`\n2. Trace" in agent and "assertions (`CHECK(...)`) rather" in agent


def test_profile_without_test_hints_reads_naturally():
    p = profile_from_dict({"name": "bare"})
    assert p.display_name == "bare" and p.test_kind("src/x/test/a.cpp") == "unit" and p.test_kind("a.py") == "other"
    target = load_target(ROOT / "examples" / "target_mempool.cpp", repo=ROOT, profile=p)
    agent = test_context.build_discovery_prompt(target, "agent", profile=p)
    assert "covering this function.\n2. Trace" in agent and "list the exact assertions rather than" in agent
    assert test_context.test_context_llm_schema(p) is test_context.TEST_CONTEXT_LLM_SCHEMA


@pytest.mark.parametrize("bad, msg", [
    ({"name": "x", "sources": {"rootz": ["src/"]}}, "sources.rootz"),
    ({"name": "x", "colour": "red"}, "colour"),
    ({"display_name": "x"}, "no name"),
    ({"name": "x", "generation": {"logging_call_pattern": "("}}, "invalid regex"),
])
def test_profile_validation(bad, msg):
    with pytest.raises(ProfileError, match=msg):
        profile_from_dict(bad)


def test_unknown_project_is_a_clear_cli_error(capsys):
    assert main(["search", "--project", "no-such-project", "--file", "x.cpp"]) == 1
    assert "unknown project 'no-such-project'" in capsys.readouterr().err


def test_validate_uses_the_generation_profile(tiny, tmp_path):
    args = build_parser().parse_args(["validate", "--input", "x.json"])
    assert _validation_profile(args, {}).name == "bitcoin-core"
    doc = {"generation": {"project": tiny.provenance()}}
    prof = _validation_profile(args, doc)
    assert prof.name == "tiny-c" and prof.build_cmd == "make" and prof.test_cmds == ("./tests 1",)
    # A built-in profile is found by name even if the recorded file moved.
    assert _validation_profile(args, {"generation": {"project": {"name": "bitcoin-core", "source": "/gone.toml"}}}
                               ).name == "bitcoin-core"
    explicit = build_parser().parse_args(["validate", "--input", "x.json", "--project", "bitcoin-core"])
    assert _validation_profile(explicit, doc).name == "bitcoin-core"


def test_missing_profile_file(capsys):
    assert main(["search", "--project", "/nonexistent/p.toml", "--file", "x.cpp"]) == 1
    assert "project profile file not found" in capsys.readouterr().err


# ---- built-in profiles --------------------------------------------------------

def test_every_builtin_profile_loads():
    for name in available_profiles():
        p = load_profile(name)
        assert p.name == name and p.sha256 and p.display_name


def test_secp256k1_profile():
    p = load_profile("secp256k1")
    assert (p.display_name, p.language, p.code_fence) == ("libsecp256k1", "C", "c")
    production = ["src/secp256k1.c", "src/field_5x52_impl.h", "src/modules/musig/session_impl.h",
                  "include/secp256k1.h", "src/impl/field_10x26.h", "src/num_gmp_impl.h"]
    not_production = ["src/tests.c", "src/tests_exhaustive.c", "src/modules/ecdh/tests_impl.h",
                      "src/modules/schnorrsig/tests_exhaustive_impl.h", "src/tests_common.h",
                      "src/bench_internal.c", "src/modules/recovery/bench_impl.h", "src/modules/musig/vectors.h",
                      "src/precomputed_ecmult.c", "src/ecmult_static_pre_g.h", "src/gen_context.c",
                      "src/ctime_tests.c", "src/valgrind_ctime_test.c", "src/testrand_impl.h",
                      "src/unit_test.c", "src/java/org_bitcoin_NativeSecp256k1.c",
                      "src/wycheproof/ecdh_secp256k1_test.h", "src/field.cpp", "contrib/lax_der_parsing.c"]
    assert [x for x in production if not p.is_production(x)] == []
    assert [x for x in not_production if p.is_production(x)] == []
    assert p.is_vendored("src/wycheproof/x.h") and not p.is_vendored("src/tests.c")
    assert pr.path_selected("src/tests.c", None, True, p)  # --include-tests
    assert {x: p.subsystem_for_path(x) for x in production} == {
        "src/secp256k1.c": "api", "src/field_5x52_impl.h": "field", "src/modules/musig/session_impl.h": "musig",
        "include/secp256k1.h": "api", "src/impl/field_10x26.h": "field", "src/num_gmp_impl.h": "num"}
    assert p.subsystem_for_path("src/modules/schnorrsig/main_impl.h") == "schnorrsig"
    assert p.subsystem_for_path("src/modules/schnorr/main_impl.h") == "schnorr"
    assert p.test_kind("src/tests_exhaustive.c") == "unit" and p.test_kind("src/ctime_tests.c") == "other"

    assert mining.score_message("Fix integer overflow in ecmult_multi_var when n is large", p)[0] == 3.0
    assert mining.score_message("tests: fix crash in test_ecmult", p)[0] < 2.0
    assert mining.score_message("Make secp256k1_fe_sqrt constant time", p) == (0.0, ["constant time (+0)"])
    assert (p.mining_max_files, p.mining_max_functions_per_commit) == (6, 6)

    assert "valid C.\n" in generation.build_prompt(
        load_target(ROOT / "examples" / "target_mempool.cpp", repo=ROOT, profile=p), [], 1, 3, profile=p)
    assert "VERIFY_CHECK" in p.do_not_mutate and p.do_not_mutate.startswith("   Do NOT")
    assert "RECOVERY=ON" in p.build_cmd and p.test_cmds == ("build/bin/tests -j=8", "build/bin/exhaustive_tests")


def test_mining_limits_default_to_the_profile(history, monkeypatch):
    repo, _ = history
    seen = {}

    def fake_mine(repo, cfg, stats, profile):
        seen.update(max_files=cfg.max_files, max_changed_lines=cfg.max_changed_lines,
                    max_functions=cfg.max_functions_per_commit, paths=cfg.paths)
        return iter(())

    monkeypatch.setattr(mining, "mine", fake_mine)
    assert main(["mine", "--project", "secp256k1", "--repo", str(repo), "--out", str(repo / "b.jsonl"),
                 "--runs-dir", str(repo / "runs")]) == 0
    assert seen == {"max_files": 6, "max_changed_lines": 60, "max_functions": 6, "paths": ["src/", "include/"]}
    assert main(["mine", "--repo", str(repo), "--out", str(repo / "b.jsonl"), "--runs-dir", str(repo / "runs"),
                 "--max-files", "2"]) == 0
    assert seen["max_files"] == 2 and seen["max_functions"] == 3 and seen["paths"] == ["src/"]


def test_libbitcoin_system_profile():
    p = load_profile("libbitcoin-system")
    assert p.is_production("include/bitcoin/system/impl/hash/sha/algorithm.ipp")
    assert p.is_production("src/chain/script.cpp") and p.is_production("include/bitcoin/bitcoin/utility/x.hpp")
    for x in ("test/chain/script.cpp", "src/wallet/addresses/qrencode/qrencode.c",
              "include/bitcoin/system/words/catalogs/electrum.hpp", "examples/main.cpp", "src/x.c"):
        assert not p.is_production(x), x
    assert p.is_vendored("src/wallet/addresses/qrencode/split.h")
    assert {x: p.subsystem_for_path(x) for x in (
        "include/bitcoin/system/impl/hash/sha/algorithm.ipp", "include/bitcoin/system/chain/script.hpp",
        "include/bitcoin/bitcoin/message/ping.hpp", "src/util/logger.cpp", "src/net/channel.cpp",
        "src/chain/script.cpp", "src/arena.cpp", "include/bitcoin/system.hpp")} == {
        "include/bitcoin/system/impl/hash/sha/algorithm.ipp": "hash", "include/bitcoin/system/chain/script.hpp": "chain",
        "include/bitcoin/bitcoin/message/ping.hpp": "messages", "src/util/logger.cpp": "utility",
        "src/net/channel.cpp": "network", "src/chain/script.cpp": "chain", "src/arena.cpp": "core",
        "include/bitcoin/system.hpp": "core"}
    assert p.is_test_path("test/hash/sha/sha256.cpp") and p.test_kind("test/chain/script.cpp") == "unit"

    def score(m):
        return mining.score_message(m, p)[0]
    assert score("Fix inverted strict_from_chunk return.") >= 2
    assert score("Fix off-by-one error in coinbase maturity calculation.") >= 2
    for noise in ("Fix comment.", "Comments.", "Style.", "Fix include.", "Fix mismatched sign warning.",
                  "Fix VS project files (regenerate).", "Fix up test from error code enumeration changes."):
        assert score(noise) < 2, noise
    assert "BC_ASSERT" in p.do_not_mutate and p.do_not_mutate.startswith("   Do NOT")
    assert p.test_cmds == ("build/libbitcoin-system-test",)


def test_subsystem_dir_roots_and_aliases():
    p = profile_from_dict({"name": "x", "subsystems": {
        "rules": [["src/special/", "sp"]], "dir_roots": ["src/", "src/lib/"], "aliases": {"net": "network"}}})
    assert p.subsystem_for_path("src/special/a.cpp") == "sp"      # rules first
    assert p.subsystem_for_path("src/lib/net/a.cpp") == "network"  # longest root, then alias
    assert p.subsystem_for_path("src/net/a.cpp") == "network"
    assert p.subsystem_for_path("src/a.cpp") == "other"           # file directly under a root
    # Absolute paths under ~/src/<repo>/src/... rebase on the last matching root, not ~/src/.
    assert p.subsystem_for_path("/home/u/src/repo/src/net/a.cpp") == "network"
    assert load_profile("bitcoin-core").subsystem_for_path("/home/u/src/bitcoin/src/wallet/spend.cpp") == "wallet"


def test_empty_logging_pattern_and_index_run_provenance(tmp_path, monkeypatch):
    from mutant_rag.cli import main

    assert generation.strip_logging("int x = 1;\nreturn x;\n", "") == "int x = 1;\nreturn x;\n"
    monkeypatch.chdir(tmp_path)
    rec = synthetic_records()[0].to_dict()
    rec["project"] = "secp256k1"
    rec["id"] = "secp256k1:" + rec["id"].split(":", 1)[1]
    ds = tmp_path / "data" / "secp256k1" / "bugs.jsonl"
    ds.parent.mkdir(parents=True)
    ds.write_text(json.dumps(rec) + "\n")
    assert main(["index", "--project", "secp256k1", "--embedder", "hashing-64", "--runs-dir", "runs"]) == 0
    run = json.loads(next((tmp_path / "runs").glob("*_index_*/run.json")).read_text())
    assert run["project"]["name"] == "secp256k1"


def test_mining_detects_tests_outside_source_roots(make_repo):
    from .conftest import commit

    prof = load_profile("libbitcoin-system")
    repo = make_repo({"src/chain/script.cpp": "int f(int x) { return x + 1; }\n",
                      "test/chain/script.cpp": "void t() {}\n"}, name="lbs")
    commit(repo, {"src/chain/script.cpp": "int f(int x) { return x - 1; }\n",
                  "test/chain/script.cpp": "void t() { f(1); }\n"},
           "Fix bug in f")
    (rec,) = mining.mine(repo, mining.MiningConfig(), profile=prof)
    assert any("tests" in r for r in rec.candidate_reasons)




@pytest.mark.parametrize("section, key, value, msg", [
    ("validation", "test_cmds", "mix test", "must be a list of strings, not 'mix test'"),
    ("validation", "build_cmd", ["make"], "must be a string"),
    ("sources", "extensions", ".rs", "must be a list of strings"),
    ("sources", "roots", ["src/", 1], "must be a list of strings"),
    ("extractor", "annotation_macros", "GUARDED_BY", "must be a list of strings"),
    ("subsystems", "rules", ["ab"], "must be a list of \\[string, string\\] pairs"),
    ("tests", "kinds", [["unit"]], "must be a list of \\[string, string\\] pairs"),
])
def test_values_of_the_wrong_type_are_rejected(section, key, value, msg):
    with pytest.raises(ProfileError, match=f"{section}.{key} in profile {msg}"):
        profile_from_dict({"name": "x", section: {key: value}})


def test_validate_without_the_generation_profile(tmp_path, capsys):
    doc = {"generation": {"project": {"name": "mylib", "source": str(tmp_path / "gone.toml")}}}
    base = ["validate", "--input", "x.json", "--test-cmd", "true"]
    assert _validation_profile(build_parser().parse_args([*base, "--build-cmd", "true"]), doc) is None
    assert "warning: cannot load the profile" in capsys.readouterr().err
    with pytest.raises(ProfileError, match="pass --project, or both --build-cmd and --test-cmd"):
        _validation_profile(build_parser().parse_args(base), doc)
    # The same when the file is still there but no longer loads.
    (tmp_path / "gone.toml").write_text('name = "mylib"\ncolour = "red"\n')
    assert _validation_profile(build_parser().parse_args([*base, "--build-cmd", "true"]), doc) is None
