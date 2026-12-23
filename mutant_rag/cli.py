"""Command line interface: `python -m mutant_rag <command> ...`."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
import subprocess
import sys
import time
from pathlib import Path

from . import provenance as prov
from .llm import BACKENDS
from .profile import DEFAULT_PROJECT, ProfileError, ProjectProfile, available_profiles, load_profile
from .records import CONFIRMED, LABELS, LEGACY_PROJECT, is_indexable, load_records, merge_records, write_jsonl

DATA_DIR = "data"  # per project: data/<project>/bugs.jsonl and data/<project>/index
LEGACY_DATASET = "data/bugs.jsonl"  # layout before project profiles (Bitcoin Core only)
LEGACY_INDEX = "data/index"
DATASET_HELP = "JSONL dataset (default data/<project>/bugs.jsonl)"
INDEX_HELP = "index directory (default data/<project>/index)"
SEARCH_INDEX_HELP = ("index directory to retrieve from (repeatable; default: data/<project>/index of each "
                     "--from-project)")
FROM_PROJECT_HELP = ("retrieve historical fixes from this project (repeatable; 'all' for every project with an "
                     "index under data/; default: the target's own project)")
MIX_HELP = ("how to rank fixes from several projects: balanced (default) alternates between each project's own "
            "ranking, target project first; score merges them by similarity, which favors the target's project")
DEFAULT_RUNS = "runs"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default_path(project: str, name: str, legacy: str) -> str:
    """data/<project>/<name>; Bitcoin Core falls back to the pre-profile layout if only that exists."""
    new = Path(DATA_DIR) / project / name
    if project == LEGACY_PROJECT and not new.exists() and Path(legacy).exists():
        _eprint(f"note: using legacy {legacy} (move it to {new} to use the per-project layout)")
        return legacy
    return str(new)


def default_dataset(project: str) -> str:
    return _default_path(project, "bugs.jsonl", LEGACY_DATASET)


def default_index(project: str) -> str:
    return _default_path(project, "index", LEGACY_INDEX)


def _fill_default_paths(args: argparse.Namespace) -> None:
    """Dataset/index arguments left unset default to the selected project's data directory."""
    needs = ((args.command == "mine" and args.out is None) or getattr(args, "dataset", "") is None
             or (args.command == "index" and args.index_dir is None))
    if not needs:
        return
    if args.command == "index" and args.dataset is not None:  # so index_dir is what is missing
        args.index_dir = default_index(_dataset_project(args))
        return
    project = _profile(args).name
    if args.command == "mine" and args.out is None:
        args.out = default_dataset(project)
    if getattr(args, "dataset", "") is None:
        args.dataset = [default_dataset(project)] if args.command == "index" else default_dataset(project)
    if getattr(args, "index_dir", "") is None and args.command == "index":
        args.index_dir = default_index(project)


def _dataset_project(args: argparse.Namespace) -> str:
    """The project whose default index `index --dataset ...` may write.

    `index` prunes every record that is not in its datasets, so writing one project's records to
    another's index would destroy it. Anything ambiguous needs an explicit --index-dir.
    """
    selected = _profile(args).name if args.project else None
    found = sorted({r.project for ds in args.dataset if Path(ds).exists() for r in load_records(ds)})
    if not found and not all(Path(ds).exists() for ds in args.dataset):
        return selected or DEFAULT_PROJECT  # cmd_index reports the missing dataset
    if selected is None and len(found) == 1:
        return found[0]
    if selected is not None and set(found) <= {selected}:
        return selected
    what = f"records from {', '.join(found)}" if found else "no records"
    wanted = f", not only from --project {selected}" if selected else ""
    raise ValueError(f"{', '.join(args.dataset)} has {what}{wanted}; pass --index-dir to say which index to write"
                     + ("" if found else ", or --project"))


def indexed_projects() -> list[str]:
    """Projects with an index under data/ (the legacy data/index counts as Bitcoin Core's)."""
    found = {d.parent.name for d in Path(DATA_DIR).glob("*/index") if (d / "manifest.json").is_file()}
    if (Path(LEGACY_INDEX) / "manifest.json").is_file():
        found.add(LEGACY_PROJECT)
    return sorted(found)


@dataclass
class RetrievalSetup:
    retriever: object  # MultiRetriever
    embedder: object
    indexes: list  # [(index_dir, BugIndex)]
    projects: tuple[str, ...]  # retrieval is restricted to these; empty: any
    balance: tuple[str, ...] = ()  # projects whose rankings are interleaved, target first (see MultiRetriever)

    def search(self, query, top_k, flt):
        return self.retriever.search(query, top_k, flt, self.balance)

    def provenance(self) -> dict:
        """Where retrieval looked. One index keeps the original `index_dir`/`index_manifest` keys."""
        if len(self.indexes) == 1:
            d, idx = self.indexes[0]
            out = {"index_dir": str(Path(d).resolve()), "index_manifest": idx.manifest()}
        else:
            out = {"indexes": [{"index_dir": str(Path(d).resolve()), "index_manifest": idx.manifest()}
                               for d, idx in self.indexes]}
        if self.balance:
            out["balance"] = list(self.balance)
        return out


def _retrieval_setup(args, profile: ProjectProfile) -> RetrievalSetup:
    """Load the indexes to search: --index-dir if given, else each --from-project's default index."""
    from .embedding import make_embedder
    from .index import BugIndex, IndexMismatchError
    from .retrieval import MultiRetriever, Retriever

    wanted = list(dict.fromkeys(args.from_project or [profile.name]))
    if "all" in wanted:
        if len(wanted) > 1:
            raise SystemExit("error: --from-project all cannot be combined with project names")
        wanted = indexed_projects()
        if not wanted and not args.index_dir:
            raise SystemExit(f"error: no index under {DATA_DIR}/; build one with `index --project NAME`")
        projects: tuple[str, ...] = ()
    else:
        projects = tuple(wanted)
    dirs = list(dict.fromkeys(args.index_dir or [default_index(p) for p in wanted]))
    for d in dirs:
        if not Path(d).is_dir():
            hint = ""
            if not args.index_dir:
                p = next(p for p in wanted if default_index(p) == d)
                hint = f"; build it with `python -m mutant_rag index --project {p}`"
            raise SystemExit(f"error: no index at {d}{hint}")
    indexes = [(d, BugIndex.load(d)) for d in dirs]
    if projects:
        have = {p for _, idx in indexes for p in idx.manifest().get("projects", {})}
        missing = [p for p in projects if have and p not in have]
        if missing:
            _eprint(f"warning: no indexed records from {', '.join(missing)} in {', '.join(dirs)}")
    embedder = make_embedder(args.embedder or indexes[0][1].embedder_name)
    try:
        retriever = MultiRetriever([Retriever(idx, embedder) for _, idx in indexes])
    except (ValueError, IndexMismatchError) as e:
        raise SystemExit(f"error: {e}")
    balance: tuple[str, ...] = ()
    if args.mix == "balanced":
        selected = list(projects) or sorted({p for _, idx in indexes for p in idx.manifest().get("projects", {})})
        if len(selected) > 1:
            balance = tuple(sorted(selected, key=lambda p: p != profile.name))  # target's project first
    return RetrievalSetup(retriever, embedder, indexes, projects, balance)


def _profile(args: argparse.Namespace) -> ProjectProfile:
    return load_profile(getattr(args, "project", None) or DEFAULT_PROJECT)


def _validation_profile(args: argparse.Namespace, doc: dict) -> ProjectProfile | None:
    """--project, else the profile the mutants were generated with (its file if still there), else the default.

    Validation only takes default commands from it, so a recorded profile that can no longer be
    loaded is no obstacle (None) when both commands are given.
    """
    if getattr(args, "project", None):
        return load_profile(args.project)
    proj = (doc.get("generation") or {}).get("project") or {}
    try:
        if proj.get("source") and Path(proj["source"]).is_file():
            return load_profile(proj["source"])
        return load_profile(proj.get("name") or DEFAULT_PROJECT)
    except ProfileError as e:
        problem = f"cannot load the profile the mutants were generated with ({proj.get('source') or proj['name']}): {e}"
        if args.build_cmd is None or args.test_cmd is None:
            raise ProfileError(f"{problem}; pass --project, or both --build-cmd and --test-cmd") from None
        _eprint(f"warning: {problem}")
        return None


def _start_run(args: argparse.Namespace, command: str, profile: ProjectProfile | None = None) -> prov.RunRecorder:
    prov.set_seeds(args.seed)
    rec = prov.RunRecorder(args.runs_dir, command)
    run = {
        "run_id": rec.run_id, "command": command, "argv": sys.argv, "started_at": _now(),
        "args": {k: v for k, v in vars(args).items() if k != "func"}, "seed": args.seed,
        "environment": prov.environment_snapshot(),
    }
    if profile is not None:
        run["project"] = profile.provenance()
    rec.save_json("run.json", run)
    return rec


def _finish_run(rec: prov.RunRecorder, **extra) -> None:
    run = json.loads(rec.path("run.json").read_text())
    run.update(finished_at=_now(), **extra)
    rec.save_json("run.json", run)


def _eprint(*a) -> None:
    print(*a, file=sys.stderr)


# ---- mine -------------------------------------------------------------------

def cmd_mine(args) -> int:
    from .mining import MiningConfig, MiningStats, mine

    profile = _profile(args)
    cfg = MiningConfig(rev=args.rev, since=args.since, until=args.until, max_commits=args.max_commits,
                       max_candidates=args.max_candidates, min_score=args.min_score,
                       max_files=args.max_files if args.max_files is not None else profile.mining_max_files,
                       max_changed_lines=(args.max_changed_lines if args.max_changed_lines is not None
                                          else profile.mining_max_changed_lines),
                       max_functions_per_commit=profile.mining_max_functions_per_commit,
                       paths=list(profile.source_roots))
    rec = _start_run(args, "mine", profile)
    stats = MiningStats()
    mined = list(mine(args.repo, cfg, stats, profile))
    out = Path(args.out)
    existing = load_records(out) if out.exists() else []
    merged = merge_records(existing, mined)
    write_jsonl(out, merged)
    new_ids = {r.id for r in existing}
    added = [r.id for r in mined if r.id not in new_ids]
    rec.save_json("mining.json", {"config": cfg.__dict__, "stats": stats.as_dict(),
                                  "repo": str(Path(args.repo).resolve()), "repo_head": prov.git_head(args.repo),
                                  "added_record_ids": added})
    _finish_run(rec)
    print(json.dumps(stats.as_dict()))
    print(f"{len(added)} new candidate records (all 'unreviewed') -> {out}; "
          f"review with: python -m mutant_rag label --dataset {out}")
    return 0


# ---- label ------------------------------------------------------------------

def cmd_label(args) -> int:
    from .labeling import interactive_review, label_stats, set_label

    if args.stats:
        print(json.dumps(label_stats(args.dataset), indent=2))
        return 0
    if args.id:
        if not args.set:
            _eprint("--id requires --set")
            return 2
        r = set_label(args.dataset, args.id, args.set, args.notes or "", args.reviewer)
        print(f"{r.id}: {r.label}")
        return 0
    done = interactive_review(args.dataset, args.reviewer, args.min_score, args.subsystem,
                              queue=args.triage_queue, min_confidence=args.min_confidence,
                              sample=args.sample, seed=args.seed, show_triage=args.show_triage)
    print(json.dumps(dict(done)))
    return 0


# ---- index ------------------------------------------------------------------

def cmd_index(args) -> int:
    import shutil

    from .embedding import make_embedder
    from .index import BugIndex

    missing = [ds for ds in args.dataset if not Path(ds).exists()]
    if missing:
        _eprint(f"dataset not found: {', '.join(missing)} (run `mine` first, or pass --dataset)")
        return 1
    labels = set(args.labels or [CONFIRMED])
    if args.include_unreviewed:
        labels |= set(LABELS) - {"rejected"}
    tmc = args.triage_min_confidence
    loaded = [r for ds in args.dataset for r in load_records(ds)]
    records = [r for r in loaded if is_indexable(r, labels, tmc)]
    via_triage = sorted(r.id for r in records if r.label not in labels)
    if args.rebuild and Path(args.index_dir).exists():
        shutil.rmtree(args.index_dir)
    # Without --project the run belongs to the records' project, like the default index directory.
    found = {r.project for r in loaded}
    if args.project or not found:
        profile = _profile(args)
    else:  # none to record for a mix, or for a project whose profile is a file we were not given
        name = found.pop()
        profile = load_profile(name) if not found and name in available_profiles() else None
    rec = _start_run(args, "index", profile)
    embedder = make_embedder(args.embedder)
    idx = BugIndex.load_or_create(args.index_dir, embedder)
    stats = idx.upsert(records, embedder)
    # Records relabeled/re-triaged out of eligibility leave the index.
    pruned = [] if args.no_prune else idx.retain({r.id for r in records})
    idx.save(args.index_dir)
    rec.save_json("index.json", {"labels": sorted(labels), "triage_min_confidence": tmc,
                                 "stats": dict(stats.as_dict(), pruned=len(pruned)), "pruned_ids": pruned,
                                 "manifest": idx.manifest(), "record_ids": sorted(r.id for r in records),
                                 "admitted_via_triage": via_triage})
    _finish_run(rec)
    print(f"index {args.index_dir}: {len(idx)} records ({json.dumps(dict(stats.as_dict(), pruned=len(pruned)))}"
          f"{f', {len(via_triage)} admitted via Claude triage' if tmc is not None else ''}), "
          f"embedder {idx.embedder_name}")
    return 0


def _triage_profile(args, todo: list) -> tuple[ProjectProfile, list]:
    """The profile to judge `todo` with, and the records of that project.

    The prompt names one project, so without --project all records must come from the same one;
    with it, only that project's records are triaged.
    """
    counts = Counter(r.project for r in todo)
    listing = ", ".join(f"{p} ({n})" for p, n in sorted(counts.items()))
    if args.project:
        profile = load_profile(args.project)
        if profile.name not in counts:
            raise ValueError(f"no records to triage from project {profile.name} in {args.dataset}; found: {listing}")
        if len(counts) > 1:
            _eprint(f"note: triaging only the {profile.name} records of {args.dataset}; found: {listing}")
        return profile, [r for r in todo if r.project == profile.name]
    if len(counts) > 1:
        raise ValueError(f"{args.dataset} has records from several projects: {listing}; "
                         "pass --project to triage one of them")
    name = next(iter(counts))
    if name not in available_profiles():
        raise ValueError(f"{args.dataset} has records from {name!r}, which is not a built-in project; "
                         "pass its profile with --project path/to/profile.toml")
    return load_profile(name), todo


def _llm_config(args):
    from .llm import LLMConfig
    return LLMConfig(backend=args.backend, binary=args.llm_bin, model=args.model, timeout_s=args.timeout,
                     effort=args.effort)


# ---- triage -----------------------------------------------------------------

def cmd_triage(args) -> int:
    from .llm import make_client
    from .labeling import label_stats
    from .records import UNREVIEWED
    from .triage import TRIAGE_PROMPT_VERSION, TRIAGE_SCHEMA, build_triage_prompt, triage, triage_system_prompt

    records = load_records(args.dataset)
    todo = [r for r in records if r.label == UNREVIEWED and (args.redo or not r.triage_verdict)
            and (args.min_score is None or r.candidate_score >= args.min_score)
            and (args.subsystem is None or r.subsystem == args.subsystem)]
    if not todo:
        print("nothing to triage (all unreviewed records already triaged; use --redo to re-run)")
        return 0
    profile, todo = _triage_profile(args, todo)
    todo.sort(key=lambda r: -r.candidate_score)
    if args.limit:
        todo = todo[:args.limit]
    rec = _start_run(args, "triage", profile)
    cfg = _llm_config(args)
    client = make_client(cfg)
    rec.save_json("triage_meta.json", {
        "prompt_version": TRIAGE_PROMPT_VERSION, "batch_size": args.batch_size, "llm_config": cfg.to_dict(),
        "llm_cli_version": client.version(), "system_prompt": triage_system_prompt(profile), "json_schema": TRIAGE_SCHEMA,
        "record_ids": [r.id for r in todo],
    })
    if args.dry_run:
        rec.save_text("prompt_000.txt", build_triage_prompt(todo[:args.batch_size]))
        _finish_run(rec, dry_run=True)
        print(f"dry run: {len(todo)} records would be triaged; first prompt saved to {rec.path('prompt_000.txt')}")
        return 0
    (rec.dir / "batches").mkdir()
    n_batches = (len(todo) + args.batch_size - 1) // args.batch_size
    counter = {"i": 0}

    def persist(out) -> None:
        i = counter["i"]
        counter["i"] += 1
        rec.save_text(f"batches/{i:03d}_prompt.txt", out.prompt)
        rec.save_json(f"batches/{i:03d}_result.json", out.to_dict())
        write_jsonl(args.dataset, records)  # atomic; Ctrl-C keeps finished batches
        status = f"error: {out.error[:120]}" if out.error else f"{len(out.applied)} triaged"
        if out.missing and not out.error:
            status += f", {len(out.missing)} missing from response"
        print(f"[{i + 1}/{n_batches}] {status}", flush=True)

    outcomes = triage(todo, client, rec.run_id, args.batch_size, on_batch=persist, profile=profile)
    summary = {
        "triaged": sum(len(o.applied) for o in outcomes),
        "missing": sum(len(o.missing) for o in outcomes),
        "failed_batches": sum(bool(o.error) for o in outcomes),
        "verdicts": dict(Counter(r.triage_verdict for r in todo if r.triage_run_id == rec.run_id)),
    }
    rec.save_json("triage_summary.json", summary)
    _finish_run(rec, summary=summary)
    print(json.dumps(summary))
    print(json.dumps(label_stats(args.dataset)["triage"]))
    print(f"next: python -m mutant_rag label --dataset {args.dataset} --triage-queue uncertain   "
          f"| python -m mutant_rag index --project {args.project or profile.name} --dataset {args.dataset} "
          f"--triage-min-confidence 0.8")
    return 1 if summary["failed_batches"] == len(outcomes) else 0


# ---- discover-tests / search / generate ------------------------------------

def _target_metadata(target) -> dict:
    base_commit = prov.git_head(target.repo) if target.repo else None
    dirty = False
    if target.repo:
        st = subprocess.run(["git", "-C", str(target.repo), "status", "--porcelain", "--", target.repo_relpath],
                            capture_output=True, text=True)
        dirty = bool(st.stdout.strip())
    if dirty:
        _eprint(f"warning: {target.repo_relpath} has uncommitted changes; patches are computed against the "
                f"working file and may not apply to base commit {base_commit[:12] if base_commit else '?'}")
    return dict(target.to_dict(), base_commit=base_commit, file_dirty=dirty)


def cmd_discover_tests(args) -> int:
    from .llm import LLMError, make_client
    from .target import load_target
    from .test_context import (
        TEST_CONTEXT_PROMPT_VERSION,
        TEST_CONTEXT_SCHEMA_VERSION,
        build_discovery_prompt,
        discover_tests,
        discovery_system_prompt,
        empty_line_coverage,
        gather_static_test_snippets,
        parse_lcov,
        test_context_llm_schema,
    )

    profile = _profile(args)
    target = load_target(args.file, args.function, args.line, args.repo, profile=profile)
    if args.method == "agent" and target.repo is None:
        _eprint("agent test discovery requires the target file to be inside a git repository "
                "(pass --repo or use --method static)")
        return 2
    rec = _start_run(args, "discover_tests", profile)
    tdict = _target_metadata(target)
    rec.save_json("target.json", tdict)

    cfg = _llm_config(args)
    client = make_client(cfg)
    sys_prompt = discovery_system_prompt(args.method, profile)
    meta = {
        "prompt_version": TEST_CONTEXT_PROMPT_VERSION,
        "method": args.method,
        "coverage": args.coverage,
        "max_static_chars": args.max_static_chars,
        "llm_config": cfg.to_dict(),
        "llm_cli_version": client.version(),
        "system_prompt": sys_prompt,
        "json_schema": test_context_llm_schema(profile),
        "seed": args.seed,
    }
    if args.dry_run:
        cov = parse_lcov(args.coverage, target) if args.coverage else empty_line_coverage()
        snippets = (gather_static_test_snippets(target, max_chars=args.max_static_chars, profile=profile)
                    if args.method == "static" else [])
        prompt = build_discovery_prompt(target, args.method, line_coverage=cov, static_snippets=snippets,
                                        profile=profile)
        rec.save_text("prompt.txt", prompt)
        if args.method == "static":
            rec.save_json("static_snippets.json", snippets)
        rec.save_json("discover_tests_meta.json", meta)
        _finish_run(rec, dry_run=True)
        print(f"dry run: prompt saved to {rec.path('prompt.txt')}")
        return 0

    try:
        res = discover_tests(target, client, method=args.method, coverage_path=args.coverage,
                             max_static_chars=args.max_static_chars, profile=profile)
    except LLMError as e:
        rec.save_json("llm_error.json", {"error": str(e), "type": type(e).__name__, "returncode": e.returncode,
                                         "stdout": e.stdout[-20000:], "stderr": e.stderr[-20000:]})
        _finish_run(rec, error=str(e))
        _eprint(f"test discovery failed: {e} (details in {rec.dir})")
        return 1

    rec.save_text("prompt.txt", res.prompt)
    rec.save_json("llm_response.json", res.response)
    if args.method == "static":
        rec.save_json("static_snippets.json", res.static_snippets)
    meta.update(
        prompt_sha256=prov.sha256_text(res.prompt),
        models_used=res.response["models_used"],
        duration_s=res.response["duration_s"],
        argv=res.response["argv"],
        repo_unchanged=res.repo_unchanged,
    )
    rec.save_json("discover_tests_meta.json", meta)

    doc = {
        "schema_version": TEST_CONTEXT_SCHEMA_VERSION,
        "run_id": rec.run_id,
        "created_at": _now(),
        "method": res.method,
        "target": {k: tdict[k] for k in ("repo", "repo_relpath", "function_name", "start_line",
                                         "end_line", "subsystem", "code_sha256", "base_commit") if k in tdict},
        "tests": res.tests,
        "line_coverage": res.line_coverage,
        "observed_gaps": res.observed_gaps,
        "suggested_test_cmds": res.suggested_test_cmds,
    }
    rec.save_json("test_context.json", doc)
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    _finish_run(rec, repo_unchanged=res.repo_unchanged)
    if res.repo_unchanged is False:
        _eprint("WARNING: repository checkout changed during agent test discovery")
    print(f"discovered {len(res.tests)} tests, {len(res.observed_gaps)} gaps -> "
          f"{args.out or rec.path('test_context.json')}")
    for t in res.tests:
        print(f"  [{t['kind']}] {t['path']}" + (f" :: {t['test_name']}" if t.get("test_name") else ""))
    if res.suggested_test_cmds:
        print("suggested test cmds:")
        for cmd in res.suggested_test_cmds:
            print(f"  {cmd}")
    return 0


def _retrieve(args, rec: prov.RunRecorder, profile: ProjectProfile):
    from .retrieval import Query, RetrievalFilter
    from .target import load_target

    target = load_target(args.file, args.function, args.line, args.repo, profile=profile)
    rs = _retrieval_setup(args, profile)
    embedder = rs.embedder
    flt = RetrievalFilter(subsystems=args.subsystem or (), exclude_commits=args.exclude_commit or (),
                          projects=rs.projects)
    # With --line, a target too long to embed whole is embedded around that line.
    focus_line = args.line - target.start_line if args.line else None
    results = rs.search(Query(target.code, target.function_name, target.subsystem, focus_line),
                               args.top_k, flt)
    tdict = _target_metadata(target)
    rec.save_json("target.json", tdict)
    rec.save_json("retrieval.json", {
        **rs.provenance(),
        "embedder": embedder.name, "top_k": args.top_k, "filter": flt.to_dict(),
        "results": [r.to_dict() for r in results],
    })
    return target, tdict, results


def _print_results(results) -> None:
    for r in results:
        print(f"{r.rank:2}. {r.score:.4f}  {r.record.commit_sha[:12]}  [{r.record.subsystem}] "
              f"{r.record.function_name}  -- {r.record.subject[:70]}")


def cmd_search(args) -> int:
    profile = _profile(args)
    rec = _start_run(args, "search", profile)
    _, _, results = _retrieve(args, rec, profile)
    _finish_run(rec)
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
    else:
        _print_results(results)
        print(f"(run saved to {rec.dir})")
    return 0


def cmd_generate(args) -> int:
    from .llm import LLMError, make_client
    from .generation import PROMPT_VERSION, build_prompt, generate, mutant_schema, system_prompt
    from .test_context import check_target_match, load_test_context

    profile = _profile(args)
    rec = _start_run(args, "generate", profile)
    target, tdict, results = _retrieve(args, rec, profile)
    _print_results(results)
    if not results:
        _eprint("no historical bugs retrieved; is the index empty or the filter too strict?")
        return 1

    test_context = None
    tc_meta: dict | None = None
    if args.test_context:
        test_context = load_test_context(args.test_context)
        mismatches = check_target_match(test_context, target)
        if mismatches:
            if not args.allow_stale_test_context:
                _eprint("test context does not match target:\n  - " + "\n  - ".join(mismatches)
                        + "\nRe-run `discover-tests` or pass --allow-stale-test-context to override.")
                _finish_run(rec, error="stale_test_context")
                return 1
            _eprint("warning: using stale/mismatched test context: " + "; ".join(mismatches))
        rec.save_json("test_context.json", test_context)
        tc_meta = {
            "path": str(Path(args.test_context).resolve()),
            "run_id": test_context.get("run_id"),
            "method": test_context.get("method"),
            "sha256": prov.sha256_text(json.dumps(test_context, sort_keys=True)),
            "stale": bool(mismatches),
            "n_tests": len(test_context.get("tests") or []),
            "n_gaps": len(test_context.get("observed_gaps") or []),
        }

    cfg = _llm_config(args)
    client = make_client(cfg)
    schema = mutant_schema(with_test_context=test_context is not None)
    gen_meta = {"prompt_version": PROMPT_VERSION, "n_mutants": args.n_mutants,
                "max_changed_lines": args.max_changed_lines, "llm_config": cfg.to_dict(),
                "llm_cli_version": client.version(), "system_prompt": system_prompt(profile),
                "json_schema": schema, "seed": args.seed, "project": profile.provenance(),
                "seed_note": "The agent CLIs expose no sampling seed; generation is not bit-reproducible. "
                             "The exact prompt and raw response are saved instead."}
    if tc_meta is not None:
        gen_meta["test_context"] = tc_meta
    if args.dry_run:
        prompt = build_prompt(target, results, args.n_mutants, args.max_changed_lines, test_context=test_context,
                              profile=profile)
        rec.save_text("prompt.txt", prompt)
        rec.save_json("generation_meta.json", gen_meta)
        _finish_run(rec, dry_run=True)
        print(f"dry run: prompt saved to {rec.path('prompt.txt')}")
        return 0
    try:
        gen = generate(target, results, client, args.n_mutants, args.max_changed_lines, test_context=test_context,
                       profile=profile)
    except LLMError as e:
        rec.save_json("llm_error.json", {"error": str(e), "type": type(e).__name__, "returncode": e.returncode,
                                            "stdout": e.stdout[-20000:], "stderr": e.stderr[-20000:]})
        _finish_run(rec, error=str(e))
        _eprint(f"generation failed: {e} (details in {rec.dir})")
        return 1
    rec.save_text("prompt.txt", gen.prompt)
    rec.save_json("llm_response.json", gen.response)
    gen_meta.update(prompt_sha256=prov.sha256_text(gen.prompt), models_used=gen.response["models_used"],
                    duration_s=gen.response["duration_s"], argv=gen.response["argv"])
    rec.save_json("generation_meta.json", gen_meta)
    doc = {
        "schema_version": 1, "run_id": rec.run_id, "created_at": _now(),
        "target": tdict,
        "retrieval": [r.to_dict() for r in results],
        "generation": {k: v for k, v in gen_meta.items() if k not in ("json_schema", "system_prompt")},
        "mutants": [m.to_dict() for m in gen.mutants],
    }
    if tc_meta is not None:
        doc["test_context"] = tc_meta
    rec.save_json("mutants.json", doc)
    for m in gen.mutants:
        if m.patch:
            (rec.dir / "patches").mkdir(exist_ok=True)
            rec.save_text(f"patches/{m.id}.patch", m.patch)
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    _finish_run(rec)
    ok = [m for m in gen.mutants if m.status == "candidate"]
    print(f"\n{len(ok)} candidate mutants ({len(gen.mutants) - len(ok)} rejected) -> "
          f"{args.out or rec.path('mutants.json')}")
    for m in gen.mutants:
        flag = "OK " if m.status == "candidate" else f"REJ({m.reject_reason})"
        print(f"  {m.id} {flag} [{m.bug_pattern}] refs={','.join(c[:10] for c in m.historical_commits)}")
    return 0


# ---- pr (incremental, diff-based) -------------------------------------------

def _safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)[:80]


def cmd_pr(args) -> int:
    from .generation import MUTANT_SCHEMA, PROMPT_VERSION, build_prompt, generate, system_prompt
    from .llm import LLMError, make_client
    from .pr import changed_functions, resolve_range
    from .retrieval import Query, RetrievalFilter

    profile = _profile(args)
    rec = _start_run(args, "pr", profile)
    rng = resolve_range(args.repo, args.base, args.head)
    changes = changed_functions(rng, args.path, args.include_tests, profile)
    funcs = changes.functions
    print(f"diff {rng.merge_base[:12]}..{rng.head_commit[:12]} ({len(rng.commits)} commits): "
          f"{len(funcs)} changed function(s)")
    for path, why in changes.skipped_files.items():
        print(f"  skip {path}: {why}")
    for path, lines in changes.unmapped_lines.items():
        print(f"  {path}: {len(lines)} changed line(s) outside any function (not mutated)")
    if args.max_functions is not None and len(funcs) > args.max_functions:
        # Most-changed functions first: they carry most of the new behavior.
        funcs = sorted(funcs, key=lambda f: -len(f.changed_lines))[:args.max_functions]
        _eprint(f"warning: limited to the {args.max_functions} most-changed functions (--max-functions)")
    rec.save_json("pr.json", dict(rng.to_dict(), paths=args.path, include_tests=args.include_tests,
                                  skipped_files=changes.skipped_files, unmapped_lines=changes.unmapped_lines))
    if not funcs:
        _finish_run(rec)
        print("nothing to mutate")
        return 0

    rs = _retrieval_setup(args, profile)
    embedder = rs.embedder
    # The change under test must never be its own inspiration.
    flt = RetrievalFilter(subsystems=args.subsystem or (),
                          exclude_commits=tuple(args.exclude_commit or ()) + tuple(rng.commits),
                          projects=rs.projects)
    cfg = _llm_config(args)
    client = make_client(cfg)
    gen_meta = {"prompt_version": PROMPT_VERSION, "n_mutants_per_function": args.n_mutants,
                "max_changed_lines": args.max_changed_lines, "context_lines": args.context_lines,
                "llm_config": cfg.to_dict(),
                "llm_cli_version": None if args.dry_run else client.version(),
                "system_prompt": system_prompt(profile), "json_schema": MUTANT_SCHEMA, "seed": args.seed,
                "project": profile.provenance(),
                **rs.provenance(),
                "embedder": embedder.name, "top_k": args.top_k, "filter": flt.to_dict()}
    rec.save_json("generation_meta.json", gen_meta)

    targets, all_mutants, failures = [], [], 0
    for i, cf in enumerate(funcs):
        target = cf.target(rng.repo)
        sub = f"functions/{i:03d}_{_safe_name(cf.path)}_{_safe_name(target.function_name)}"
        (rec.dir / sub).mkdir(parents=True)
        results = rs.search(Query(target.code, target.function_name, target.subsystem), args.top_k, flt)
        tdict = dict(target.to_dict(), base_commit=rng.head_commit, changed_lines=cf.changed_lines)
        entry = {"index": i, "target": tdict, "retrieval": [r.to_dict() for r in results],
                 "mutant_ids": [], "error": None, "run_subdir": sub}
        targets.append(entry)
        label = f"[{i + 1}/{len(funcs)}] {cf.path}:{target.function_name} ({len(cf.changed_lines)} changed line(s))"
        rec.save_json(f"{sub}/target.json", tdict)
        rec.save_json(f"{sub}/retrieval.json", entry["retrieval"])
        if not results:
            entry["error"] = "no historical bugs retrieved"
            print(f"{label}: {entry['error']}")
            continue
        if args.dry_run:
            rec.save_text(f"{sub}/prompt.txt", build_prompt(target, results, args.n_mutants, args.max_changed_lines,
                                                            changed_lines=cf.changed_lines,
                                                            context_lines=args.context_lines, profile=profile))
            print(f"{label}: prompt saved")
            continue
        try:
            gen = generate(target, results, client, args.n_mutants, args.max_changed_lines,
                           changed_lines=cf.changed_lines, context_lines=args.context_lines, profile=profile)
        except LLMError as e:
            failures += 1
            entry["error"] = f"{type(e).__name__}: {e}"
            rec.save_json(f"{sub}/llm_error.json", {"error": str(e), "type": type(e).__name__,
                                                       "returncode": e.returncode, "stdout": e.stdout[-20000:],
                                                       "stderr": e.stderr[-20000:]})
            print(f"{label}: generation failed ({e})")
            continue
        rec.save_text(f"{sub}/prompt.txt", gen.prompt)
        rec.save_json(f"{sub}/llm_response.json", gen.response)
        entry.update(prompt_sha256=prov.sha256_text(gen.prompt), models_used=gen.response["models_used"],
                     duration_s=gen.response["duration_s"])
        seen = {m["id"] for m in all_mutants}
        for m in gen.mutants:
            if m.id in seen:
                m.id += f"-{i}"
            entry["mutant_ids"].append(m.id)
            all_mutants.append(m.to_dict())
            if m.patch:
                (rec.dir / "patches").mkdir(exist_ok=True)
                rec.save_text(f"patches/{m.id}.patch", m.patch)
        ok = sum(m.status == "candidate" for m in gen.mutants)
        print(f"{label}: {ok} candidate(s), {len(gen.mutants) - ok} rejected")

    doc = {
        "schema_version": 1, "kind": "pr", "run_id": rec.run_id, "created_at": _now(),
        "pr": rng.to_dict(),
        "generation": {k: v for k, v in gen_meta.items() if k not in ("json_schema", "system_prompt")},
        "targets": targets,
        "mutants": all_mutants,
    }
    if args.dry_run:
        _finish_run(rec, dry_run=True)
        print(f"dry run: prompts saved under {rec.dir / 'functions'}")
        return 0
    rec.save_json("mutants.json", doc)
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    _finish_run(rec, failed_functions=failures)
    ok = [m for m in all_mutants if m["status"] == "candidate"]
    reasons = Counter(m["reject_reason"].split(" (")[0] for m in all_mutants if m["status"] != "candidate")
    print(f"\n{len(ok)} candidate mutants across {len(funcs)} function(s); rejected: {dict(reasons) or 0} -> "
          f"{args.out or rec.path('mutants.json')}")
    print(f"validate at the PR head: python -m mutant_rag validate --input {args.out or rec.path('mutants.json')} "
          f"--build-cmd ... --test-cmd ...")
    return 1 if failures and failures == len(funcs) else 0


# ---- validate ---------------------------------------------------------------

def cmd_validate(args) -> int:
    from .validation import BASELINE_OK, ValidationConfig, Validator

    doc = json.loads(Path(args.input).read_text())
    if doc.get("kind") == "pr":  # mutants were computed against the PR head
        repo, base = doc["pr"].get("repo"), doc["pr"].get("head_commit")
    else:
        repo, base = (doc.get("target") or {}).get("repo"), (doc.get("target") or {}).get("base_commit")
    repo, base = args.repo or repo, args.base or base
    if not repo:
        _eprint("no --repo given and the mutants file names no repository")
        return 2
    profile = _validation_profile(args, doc)
    build_cmd = args.build_cmd if args.build_cmd is not None or profile is None else profile.build_cmd
    test_cmds = args.test_cmd if args.test_cmd is not None or profile is None else list(profile.test_cmds)
    cfg = ValidationConfig(build_cmd=build_cmd, test_cmds=test_cmds,
                           build_timeout_s=args.build_timeout, test_timeout_s=args.test_timeout, base=base,
                           worktree_mode=args.worktree_mode, worktree_root=args.worktree_root,
                           keep_worktrees=args.keep_worktrees, keep_going=args.keep_going,
                           baseline=not args.no_baseline, include_rejected=args.include_rejected)
    rec = _start_run(args, "validate", profile)
    mutants = doc.get("mutants", [])
    if args.mutant:
        mutants = [m for m in mutants if m["id"] in set(args.mutant)]
    result = Validator(repo, cfg, log_dir=rec.dir / "logs").run(mutants)
    result.update(schema_version=1, run_id=rec.run_id, created_at=_now(), input=str(Path(args.input).resolve()),
                  generation_run_id=doc.get("run_id"))
    rec.save_json("validation.json", result)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    _finish_run(rec)
    if result["baseline"]:
        print(f"baseline: {result['baseline']['status']}")
    for r in result["results"]:
        print(f"  {r['mutant_id']}: {r['status']}" + (f" ({r['failed_test']})" if r["failed_test"] else ""))
    print(json.dumps(result["summary"]))
    if not result["main_checkout_unchanged"]:
        _eprint("WARNING: the main checkout changed during validation (possibly by another process)")
    print(f"results -> {args.out or rec.path('validation.json')}")
    if result["baseline"] and result["baseline"]["status"] not in BASELINE_OK:
        _eprint(f"error: the unmutated baseline is {result['baseline']['status']}, so no mutant was run; "
                f"see {rec.dir / 'logs' / 'baseline'}")
        return 1
    return 0


# ---- parser -----------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mutant_rag", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs-dir", default=DEFAULT_RUNS, help="where run artifacts are written")
    common.add_argument("--seed", type=int, default=prov.DEFAULT_SEED)
    common.add_argument("--project", metavar="NAME|PATH",
                        help=f"project profile: built-in name ({', '.join(available_profiles())}) or a .toml file "
                             f"(default {DEFAULT_PROJECT}; validate defaults to the profile the mutants were made with)")
    sub = p.add_subparsers(dest="command", required=True)

    m = sub.add_parser("mine", parents=[common], help="mine candidate bug fixes from git history")
    m.add_argument("--repo", required=True)
    m.add_argument("--out", help=DATASET_HELP + "; existing records are kept")
    m.add_argument("--rev", default="HEAD")
    m.add_argument("--since")
    m.add_argument("--until")
    m.add_argument("--max-commits", type=int)
    m.add_argument("--max-candidates", type=int)
    m.add_argument("--min-score", type=float, default=2.0)
    m.add_argument("--max-files", type=int, help="production files a fix may touch (default: profile, 3)")
    m.add_argument("--max-changed-lines", type=int,
                   help="production lines a fix may add+delete (default: profile, 60)")
    m.set_defaults(func=cmd_mine)

    lb = sub.add_parser("label", help="review and label mined candidates")
    lb.add_argument("--project", metavar="NAME|PATH", help="project profile; picks the default --dataset")
    lb.add_argument("--dataset", help=DATASET_HELP)
    lb.add_argument("--id", help="label one record non-interactively (id or unique prefix)")
    lb.add_argument("--set", choices=LABELS)
    lb.add_argument("--notes")
    lb.add_argument("--reviewer")
    lb.add_argument("--min-score", type=float)
    lb.add_argument("--subsystem")
    lb.add_argument("--stats", action="store_true", help="label/triage counts and human-vs-Claude agreement")
    lb.add_argument("--triage-queue", choices=["all", "untriaged", "uncertain", "audit"], default="all",
                    help="uncertain: Claude unsure/low confidence; audit: random sample of confident verdicts "
                         "(Claude's verdict hidden unless --show-triage)")
    lb.add_argument("--min-confidence", type=float, default=0.8, help="confidence threshold for the queues")
    lb.add_argument("--sample", type=int, help="review at most N records (random for audit)")
    lb.add_argument("--seed", type=int, default=prov.DEFAULT_SEED, help="seed for the audit sample")
    lb.add_argument("--show-triage", action=argparse.BooleanOptionalAction, default=None,
                    help="show Claude's verdict while reviewing (default: yes, except in audit)")
    lb.set_defaults(func=cmd_label)

    def llm_args(sp):
        sp.add_argument("--backend", choices=BACKENDS, default="claude",
                        help="agent CLI used as the LLM (default claude)")
        sp.add_argument("--model", help="model for the backend (default: the CLI's default). claude: alias or id "
                                        "(haiku, sonnet...); codex: e.g. gpt-5.5; opencode: provider/model, "
                                        "e.g. openrouter/deepseek/deepseek-v3.2")
        sp.add_argument("--effort", help="reasoning effort. claude: low..max; codex: minimal..xhigh; "
                                         "opencode: provider variant (e.g. high, minimal)")
        sp.add_argument("--timeout", type=float, default=300.0, help="seconds per LLM call")
        sp.add_argument("--llm-bin", "--claude-bin", dest="llm_bin",
                        help="path to the backend executable (default: claude, codex or opencode on PATH)")

    tr = sub.add_parser("triage", parents=[common], help="pre-classify unreviewed candidates with an LLM (claude/codex/opencode)")
    tr.add_argument("--dataset", help=DATASET_HELP)
    tr.add_argument("--batch-size", type=int, default=5, help="candidates per LLM call")
    tr.add_argument("--limit", type=int, help="triage at most N records (highest heuristic score first)")
    tr.add_argument("--min-score", type=float)
    tr.add_argument("--subsystem")
    tr.add_argument("--redo", action="store_true", help="re-triage records that already have a verdict")
    llm_args(tr)
    tr.add_argument("--dry-run", action="store_true", help="save the first prompt without calling the LLM")
    tr.set_defaults(func=cmd_triage)

    ix = sub.add_parser("index", parents=[common], help="embed records and build/update the FAISS index")
    ix.add_argument("--dataset", action="append", default=None, help=DATASET_HELP + "; repeatable")
    ix.add_argument("--index-dir", help=INDEX_HELP)
    ix.add_argument("--embedder", default=None, help="sentence-transformers model name, or hashing-<dim>")
    ix.add_argument("--labels", nargs="+", choices=LABELS, help=f"labels to index (default {CONFIRMED})")
    ix.add_argument("--include-unreviewed", action="store_true", help="also index unreviewed/uncertain records")
    ix.add_argument("--triage-min-confidence", type=float, default=None,
                    help="also index unreviewed records Claude triaged as bug_fix with at least this confidence")
    ix.add_argument("--no-prune", action="store_true",
                    help="keep index entries that are not eligible in the given datasets")
    ix.add_argument("--rebuild", action="store_true", help="discard the existing index first")
    ix.set_defaults(func=cmd_index)

    def target_args(sp):
        sp.add_argument("--file", required=True, help="source file containing the target function")
        sp.add_argument("--function", help="function name inside --file")
        sp.add_argument("--line", type=int, help="any line inside the target function")
        sp.add_argument("--repo", help="repository the file belongs to (default: auto-detect)")
        sp.add_argument("--top-k", type=int, default=5)
        sp.add_argument("--subsystem", action="append", help="only retrieve bugs from these subsystems")
        sp.add_argument("--exclude-commit", action="append", help="exclude bugs from this commit (prefix)")
        sp.add_argument("--from-project", action="append", metavar="NAME", help=FROM_PROJECT_HELP)
        sp.add_argument("--mix", choices=["balanced", "score"], default="balanced", help=MIX_HELP)
        sp.add_argument("--index-dir", action="append", help=SEARCH_INDEX_HELP)
        sp.add_argument("--embedder", help="override the embedder recorded in the index manifest")

    dt = sub.add_parser("discover-tests", parents=[common],
                        help="find and summarize existing tests covering a target function")
    dt.add_argument("--file", required=True, help="source file containing the target function")
    dt.add_argument("--function", help="function name inside --file")
    dt.add_argument("--line", type=int, help="any line inside the target function")
    dt.add_argument("--repo", help="repository the file belongs to (default: auto-detect)")
    dt.add_argument("--method", choices=["agent", "static"], default="agent",
                    help="agent: read-only agent CLI searches the repo (default); "
                         "static: deterministic grep + tool-less LLM summary")
    dt.add_argument("--coverage", help="optional lcov.info file for exact covered/uncovered lines")
    dt.add_argument("--max-static-chars", type=int, default=24000,
                    help="character budget for gathered test excerpts in --method static")
    llm_args(dt)
    dt.add_argument("--out", help="also write test_context JSON here")
    dt.add_argument("--dry-run", action="store_true", help="build and save the prompt without calling the LLM")
    dt.set_defaults(func=cmd_discover_tests)

    s = sub.add_parser("search", parents=[common], help="retrieve historical bugs similar to a function")
    target_args(s)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_search)

    g = sub.add_parser("generate", parents=[common], help="generate mutants with an LLM (claude/codex/opencode)")
    target_args(g)
    g.add_argument("--n-mutants", type=int, default=5)
    g.add_argument("--max-changed-lines", type=int, default=3)
    g.add_argument("--test-context", help="path to test_context.json from `discover-tests` to focus mutants on test gaps")
    g.add_argument("--allow-stale-test-context", action="store_true",
                   help="allow using a test context whose target function or code SHA does not match")
    llm_args(g)
    g.add_argument("--out", help="also write mutants JSON here")
    g.add_argument("--dry-run", action="store_true", help="build and save the prompt without calling the LLM")
    g.set_defaults(func=cmd_generate)

    pr = sub.add_parser("pr", parents=[common],
                        help="incremental mutation testing: generate mutants for the functions a diff/PR changes")
    pr.add_argument("--repo", required=True, help="git repository (the PR need not be checked out)")
    pr.add_argument("--base", required=True, help="base ref, e.g. origin/master; the diff starts at merge-base(base, head)")
    pr.add_argument("--head", default="HEAD", help="PR head ref (default HEAD), e.g. refs/pull/123/head")
    pr.add_argument("--path", action="append", help="only files matching this glob (repeatable), e.g. 'src/wallet/*'")
    pr.add_argument("--include-tests", action="store_true", help="also mutate test/bench/fuzz sources")
    pr.add_argument("--context-lines", type=int, default=0,
                    help="accept mutants within N lines of a changed line (default 0: on changed lines only)")
    pr.add_argument("--max-functions", type=int, help="cap the number of functions (most-changed first)")
    pr.add_argument("--top-k", type=int, default=5)
    pr.add_argument("--subsystem", action="append", help="only retrieve bugs from these subsystems")
    pr.add_argument("--exclude-commit", action="append",
                    help="exclude bugs from this commit (prefix); the PR's own commits are always excluded")
    pr.add_argument("--from-project", action="append", metavar="NAME", help=FROM_PROJECT_HELP)
    pr.add_argument("--mix", choices=["balanced", "score"], default="balanced", help=MIX_HELP)
    pr.add_argument("--index-dir", action="append", help=SEARCH_INDEX_HELP)
    pr.add_argument("--embedder", help="override the embedder recorded in the index manifest")
    pr.add_argument("--n-mutants", type=int, default=3, help="mutants requested per changed function")
    pr.add_argument("--max-changed-lines", type=int, default=3)
    llm_args(pr)
    pr.add_argument("--out", help="also write mutants JSON here")
    pr.add_argument("--dry-run", action="store_true", help="save one prompt per function without calling the LLM")
    pr.set_defaults(func=cmd_pr)

    v = sub.add_parser("validate", parents=[common], help="apply, build and test mutants in temporary worktrees")
    v.add_argument("--input", required=True)
    v.add_argument("--repo", help="repository to validate against (default: target.repo from input)")
    v.add_argument("--base", help="commit for worktrees (default: target.base_commit from input, else HEAD)")
    v.add_argument("--build-cmd", help="shell command run inside the worktree; {worktree} {file} {repo} expand "
                                       "(default: the project profile's build_cmd)")
    v.add_argument("--test-cmd", action="append", help="shell test command (repeatable; default: the project "
                                                       "profile's test_cmds)")
    v.add_argument("--build-timeout", type=float, default=3600.0)
    v.add_argument("--test-timeout", type=float, default=1800.0)
    v.add_argument("--worktree-mode", choices=["shared", "per-mutant"], default="shared")
    v.add_argument("--worktree-root", help="parent directory for temporary worktrees")
    v.add_argument("--keep-worktrees", action="store_true")
    v.add_argument("--keep-going", action="store_true", help="run remaining tests after a failure")
    v.add_argument("--no-baseline", action="store_true")
    v.add_argument("--include-rejected", action="store_true")
    v.add_argument("--mutant", action="append", help="only validate these mutant ids")
    v.add_argument("--out")
    v.set_defaults(func=cmd_validate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "index" and args.embedder is None:
        from .embedding import DEFAULT_MODEL

        args.embedder = DEFAULT_MODEL
    try:
        _fill_default_paths(args)
        return args.func(args)
    except ModuleNotFoundError as e:
        _eprint(f"error: missing dependency {e.name!r} for {sys.executable}.\n"
                "Activate the project virtualenv (`source .venv/bin/activate`) or install the package into "
                "this interpreter (`pip install -e .`).")
        return 1
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as e:
        _eprint(f"error: {e}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
