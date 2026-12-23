# mutant_rag — historical-bug-based mutation testing for Bitcoin Core

Given a C++ function from Bitcoin Core (or a function from another project in C, C++, Rust or
Elixir, see [Project profiles](#project-profiles)), `mutant_rag` retrieves similar
**historical bug fixes** from the project's git history. It then asks an LLM (through the
Claude Code, Codex or opencode CLI) to generate **realistic mutants** that re-introduce analogous faults. Each mutant
is a unified diff with an explanation and the historical commits that inspired it.
A separate stage applies, compiles and tests mutants in throwaway git worktrees.

```
git history ──mine──▶ candidates.jsonl ──label──▶ confirmed bugs ──index──▶ FAISS + metadata
                                                                               │
target.cpp ─────────────────────────────────────────────search (top-k)◀────────┘
     │                                                       │
     └──────────────▶ prompt ──agent CLI (no tools)──▶ snippets ──▶ patches (difflib)
                                                                        │
                                       validate: git worktree → apply → build → tests
```

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'      # sentence-transformers, faiss-cpu, numpy, pytest, tree-sitter grammars
```

Projects in Rust or Elixir need their tree-sitter grammar: `pip install -e '.[rust]'` or
`'.[elixir]'` (the `test` extra includes both).

You also need one agent CLI installed and logged in. Pick it with `--backend` on `triage` and
`generate`:

| `--backend` | CLI | `--model` examples | notes |
|---|---|---|---|
| `claude` (default) | [Claude Code](https://docs.claude.com/en/docs/claude-code) | `haiku`, `sonnet`, `opus` | subscription login; `ANTHROPIC_API_KEY` is removed from the child env |
| `codex` | [Codex CLI](https://github.com/openai/codex) | `gpt-5.5` (what your account allows) | ChatGPT login; `OPENAI_API_KEY`/`CODEX_API_KEY` are removed from the child env |
| `opencode` | [opencode](https://opencode.ai) | `openrouter/deepseek/deepseek-v3.2`, `opencode/gpt-5.4-nano` (`opencode models` lists them) | any provider configured in opencode (`opencode auth list`), so cheap and local models work too |

`--model` defaults to the CLI's own default, `--effort` maps to `--effort` (claude),
`model_reasoning_effort` (codex) or `--variant` (opencode), and `--llm-bin` points to a
non-default executable (`--claude-bin` still works).

```bash
python -m mutant_rag generate --backend opencode --model openrouter/deepseek/deepseek-v3.2 \
       --file ~/src/bitcoin/src/txmempool.cpp --function TrimToSize --out mutants.json
python -m mutant_rag triage --backend codex --batch-size 5 --limit 50
```

## Quick start (synthetic data, ~1 minute)

```bash
python -m mutant_rag index --dataset examples/synthetic_bugs.jsonl --index-dir data/demo-index
python -m mutant_rag search   --file examples/target_mempool.cpp --top-k 3 --index-dir data/demo-index
python -m mutant_rag generate --file examples/target_mempool.cpp --top-k 3 --index-dir data/demo-index \
       --out mutants.json
```

`examples/synthetic_bugs.jsonl` contains **hand-written, synthetic** bug/fix pairs. They have fake
`5e5e…` SHAs and `source: "synthetic"`. Use them for demos and tests only, never for research results.

## Real workflow

```bash
# 1. Mine candidate fixes (read-only on the repo). Everything starts as `unreviewed`.
python -m mutant_rag mine --repo ~/src/bitcoin --since 2018-01-01

# 2. Let Claude pre-classify candidates (optional, see "Triage" below)
python -m mutant_rag triage [--limit 50] [--model opus]

# 3. Manually validate candidates (y = confirmed bug fix, n = not, u = uncertain, s = skip, q = quit)
python -m mutant_rag label                              # everything, highest heuristic score first
python -m mutant_rag label --triage-queue uncertain     # only what Claude was unsure about
python -m mutant_rag label --triage-queue audit --sample 30   # blind audit of confident verdicts
python -m mutant_rag label --id 1a2b3c4d5e6f --set confirmed_bug --notes "off-by-one"
python -m mutant_rag label --stats                      # counts + human/Claude agreement

# 4. Index (incremental: only new/changed records are embedded; ineligible ones are pruned)
python -m mutant_rag index                              # human-confirmed only
python -m mutant_rag index --triage-min-confidence 0.8  # + unreviewed records Claude accepts

# 5. Retrieve similar historical bugs for a target function
python -m mutant_rag search --file ~/src/bitcoin/src/txmempool.cpp --function TrimToSize --top-k 5 \
       [--subsystem mempool --subsystem validation] [--exclude-commit <sha>]

# 5b. (Optional) Discover and summarize existing tests covering the target function
python -m mutant_rag discover-tests --file ~/src/bitcoin/src/txmempool.cpp --function TrimToSize \
       [--method agent|static] [--coverage lcov.info] --out test_context.json

# 6. Generate mutants (calls the agent CLI; nothing in the repo is modified)
python -m mutant_rag generate --file ~/src/bitcoin/src/txmempool.cpp --function TrimToSize \
       --top-k 5 --n-mutants 5 [--test-context test_context.json] \
       [--backend opencode --model provider/model] [--dry-run] --out mutants.json

# 7. Validate in temporary worktrees
python -m mutant_rag validate --input mutants.json \
  --build-cmd "cmake -B build -DBUILD_GUI=OFF -DCMAKE_CXX_COMPILER_LAUNCHER=ccache && cmake --build build -j8 --target test_bitcoin" \
 --test-cmd  "build/bin/test_bitcoin --run_test=mempool_tests"
```

### Incremental mutation testing for a PR or diff

`pr` mutates only what a change touches. It diffs `merge-base(--base, --head)..--head`, maps the
hunks to the C++ functions they fall in (in the head version), and runs retrieval and generation
once per function. Claude is shown the changed lines, and any mutant whose edit isn't on a changed
line (or within `--context-lines`) is rejected as `outside_pr_diff`. Sources are read with
`git show`, so the PR doesn't need to be checked out.

```bash
git -C ~/src/bitcoin fetch origin pull/12345/head:pr-12345
python -m mutant_rag pr --repo ~/src/bitcoin --base origin/master --head pr-12345 \
       --n-mutants 3 [--context-lines 1] [--path 'src/wallet/*'] [--max-functions 20] [--dry-run] \
       --out pr_mutants.json
python -m mutant_rag validate --input pr_mutants.json --build-cmd "..." --test-cmd "..."
```

* Only production C++ under `src/` is mutated by default; `--include-tests` adds test, bench and
  fuzz sources. Vendored subtrees are always skipped. Changed lines outside any function
  (declarations, globals) are reported but not mutated.
* New functions count as fully changed. A pure deletion marks the lines on either side of it.
* The PR's own commits are always excluded from retrieval.
* The output holds every function's target, changed lines, retrieval results and mutants in one
  file. `validate` reads `pr.head_commit` from it, so one baseline build covers the whole PR.
  Each function's prompt and raw response go under `runs/<id>_pr_*/functions/`.

`--file` must identify one function. Pass `--function NAME` or `--line N` when the file defines
several. A file with exactly one function, or with no recognizable function at all, is used as-is.
With `--line`, a target too long for the embedder's input is embedded around that line instead of
from its first line (Claude still gets the whole function).

### Mining heuristics: why "fix" is not enough

A commit becomes a candidate only if **all** of these hold:

* Its message scores at least `--min-score` (default 2.0). Positive indicators are weighted
  (crash, overflow, off-by-one, race, UB, CVE, uninitialized, …). Negative indicators in the
  subject subtract (typo, doc/comment, lint, `build:`/`ci:`/`test:` prefixes, refactor, rename,
  scripted-diff, move-only, …). A bare "fix" is worth only +1.
* It is not a merge commit, and it touches ≤ 3 production C++ files with ≤ 60 changed lines.
  Vendored subtrees (leveldb, secp256k1, …), tests and benches don't count as bug locations.
* The change maps to ≤ 3 functions that exist both before and after the commit, matched by full
  name. An overload the commit adds is not paired with one it left unchanged.

The score and the matched reasons are stored per record (`candidate_score`,
`candidate_reasons`), so the heuristic itself can be audited. Mined records are stored as
**`unreviewed`**, and `index` only includes `confirmed_bug` unless you pass
`--include-unreviewed` (useful for exploration, not for experiments). Re-mining never
overwrites existing records, so manual labels are preserved.

### Triage: Claude-assisted labeling

`triage` sends unreviewed candidates to the selected backend in batches (`--batch-size`, default 5),
using the same tool-less, sandboxed invocation as generation. For each candidate Claude returns:

* `verdict`: `bug_fix`, `not_bug_fix` or `uncertain`, judged against explicit criteria
  (refactors, logging, warnings, test-only changes and features are not bug fixes)
* `confidence` between 0 and 1, a short `reason`, and a `bug_pattern`
* `fix_in_this_function`: whether *this* function's diff contains the fix, or the function only
  changed as plumbing. A real fix commit often touches several functions, and only the ones that
  hold the fix make good retrieval examples.

These go into separate `triage_*` fields. **Triage never writes the human `label`**, so the two
can always be compared. The rules that tie them together:

* `index` ignores triage unless you pass `--triage-min-confidence X`. Then it also admits
  `unreviewed` records with `bug_fix`, confidence ≥ X and `fix_in_this_function` true.
  A human `rejected` always wins, and a later rejection is pruned from the index on the next run.
  `index.json` lists which records were admitted via triage.
* `label --triage-queue uncertain` shows only records that are uncertain, below
  `--min-confidence`, or not yet triaged. Claude's verdict and reason are shown while you review.
* `label --triage-queue audit --sample N` draws a seeded random sample of *confident* verdicts.
  Claude's verdict is **hidden** so it can't anchor your judgment. `label --stats` then reports
  agreement: accuracy, false positives and false negatives. This gives you a measured error rate
  for the triage-admitted part of the dataset.
* The dataset is saved after every batch, so an interrupted run loses nothing. Records that
  already have a verdict are skipped unless `--redo` is given. A failed batch (timeout, CLI
  error) is recorded and the run continues. Each batch's exact prompt and raw response are
  saved under `runs/<id>_triage_*/batches/`.

A suggested protocol for research use: triage everything, hand-label the `uncertain` queue,
audit a random sample of ~30–50 confident verdicts, and report that agreement alongside results.
Optionally, run experiments on both the human-only and human+triage datasets.

## Project profiles

Everything specific to one codebase lives in a **project profile**, a TOML file read by
`mutant_rag/profile.py`:

* source layout: file extensions, source roots, vendored subtrees, and test/bench paths
* the path → subsystem map
* how to find functions: the built-in C/C++ extractor and the macros it has to know
  (thread-safety annotations, `MAIN_FUNCTION`), or a tree-sitter grammar for other languages
* extra commit-message scoring rules for mining
* prompt wording (project name, language, code fence) and code that must not be mutated
  (logging)
* test layout for `discover-tests`
* default `validate` build and test commands

Built-in profiles:

| `--project` | repository | notes |
|---|---|---|
| [`bitcoin-core`](mutant_rag/profiles/bitcoin-core.toml) (default) | bitcoin/bitcoin | reproduces the tool's earlier hardcoded behavior exactly (`tests/test_profile.py` checks this against a snapshot) |
| [`secp256k1`](mutant_rag/profiles/secp256k1.toml) | bitcoin-core/secp256k1 | C; production code is mostly `*_impl.h` headers; `VERIFY_CHECK` and timing-only changes are not mutated; validation enables the recovery module, which is off by default |
| [`rust-bitcoin`](mutant_rag/profiles/rust-bitcoin.toml) | rust-bitcoin/rust-bitcoin | Rust (tree-sitter); a Cargo workspace whose crates were split out of one `src/` over the history; inline `#[cfg(test)]` modules and Kani proofs are test code; validation runs `cargo test --workspace` |
| [`exnode`](mutant_rag/profiles/exnode.toml) | brunoerg/exnode | Elixir (tree-sitter); the clauses of a function (`name/arity`) are one definition; Conventional Commits `fix(scope):` subjects count as fixes; ExUnit `test`/`property` blocks count as test code; the C NIFs in `native/` are not covered; `validate` copies `deps/` and the compiled test dependencies from the main checkout and links its `vendor/bitcoin` |
| [`libbitcoin-system`](mutant_rag/profiles/libbitcoin-system.toml) | libbitcoin/libbitcoin-system | C++20; templates live in `include/bitcoin/system/impl/**/*.ipp` (`TEMPLATE`/`CLASS` macros); subsystems come from the directory, merging names the layout used over the years; `BC_ASSERT` is not mutated; vendored libqrencode is excluded |

Select a profile with `--project NAME|path.toml` on any command that takes `--runs-dir`, plus
`label`:

```bash
python -m mutant_rag mine  --project secp256k1 --repo ~/src/secp256k1   # -> data/secp256k1/bugs.jsonl
python -m mutant_rag index --project secp256k1                          # -> data/secp256k1/index
```

Each project keeps its data under `data/<project>/`: `bugs.jsonl` is the default for `mine --out`
and for `--dataset`, and `index/` is the default for `--index-dir`. Explicit paths always win.
With an explicit `--dataset`, `index` and `triage` take the project from its records when
`--project` is not given. `index` refuses to pick a default index if the records are from several
projects or don't match `--project`; pass `--index-dir` for those. `triage` judges one project at a
time: on a mixed dataset, `--project` selects whose records to triage.
For `bitcoin-core`, the pre-profile layout (`data/bugs.jsonl`, `data/index`) is still used when
only it exists, with a note asking you to move it.

All fields except `name` are optional; unknown keys and values of the wrong type are rejected. Runs record the profile's
name, path and SHA-256 in `run.json`, and generation runs also record them in the mutants file.
`validate` reuses the profile the mutants were generated with, so its `[validation]` defaults
apply without repeating `--build-cmd`/`--test-cmd`. If that profile can no longer be loaded, pass
`--project`, or both commands.

### Languages other than C/C++

The function extractor has two backends. C and C++ use the built-in heuristic (`cpp.py`). It
needs no build, so it also works on old file snapshots. Other languages use a
[tree-sitter](https://tree-sitter.github.io/) grammar, chosen in the profile:

```toml
language = "Rust"        # as written in prompts
code_fence = "rust"

[extractor]
backend = "tree-sitter"
grammar = "rust"         # the Python package tree_sitter_rust (pip install tree-sitter-rust)

[generation]
fault_examples = "off-by-one, unchecked arithmetic, wrong byte order, ..."   # prompt requirement 6
```

Each grammar also needs a spec in `mutant_rag/treesitter.py` saying which syntax nodes are function
definitions and how to name them. Rust and Elixir have one:

* **Rust:** methods are named after their `impl` type (`Weight::to_kwu_ceil`), and methods of
  trait impls use Rust's path syntax (`<Bar as fmt::Display>::fmt`), so `impl From<u8>` and
  `impl From<u16>` don't collide. Functions inside brace-bodied macro calls (rust-bitcoin's
  `define_extension_trait! { ... }`) are found by parsing the macro body as Rust.
  `macro_rules!` templates are not definitions. Functions under `#[test]`, `#[cfg(test)]` or
  Kani proofs are marked as test code: they are never mined, and `pr` mutates them only with
  `--include-tests`.
* **Elixir:** `def`/`defp`/`defmacro` clauses of one name and arity form a single function,
  `Module.name/arity`, including clauses generated by a module-level `for`. `--function` accepts
  `Exnode.P2P.Peer.init/1`, `init/1` or `init`. ExUnit `test` and `property` blocks are marked as
  test code and named `Module.test "describe name"`.

`scripts/check_treesitter_extractor.py` checks an extractor on a checkout. It reports files the
grammar can't parse, and definition lines (`fn`, `def`, ...) that no extracted function covers:

```bash
python scripts/check_treesitter_extractor.py --repo ~/src/rust-bitcoin --project rust-bitcoin
```

On rust-bitcoin (Feb 2026 master) all 4,488 definitions with a body are covered. 124 more have no
body and 212 are in `macro_rules!` templates. One file needs tree-sitter's error recovery: the
grammar doesn't accept `where (): Trait` bounds. On exnode (Dec 2026 master) all 3,829 are covered,
with no parse errors.

Validation runs the profile's build and test commands unchanged. Mutants that don't compile come
back as `compile_failed`, as for C++.

### Retrieving fixes from other projects

`search`, `generate` and `pr` retrieve only from the target's own project by default. With
`--from-project NAME` (repeatable), they retrieve from the named projects' indexes
(`data/<project>/index`) instead. Include the target's own project to keep it. `--from-project all`
uses every project with an index under `data/`:

```bash
# A secp256k1 function, inspired by its own fixes and by libbitcoin-system's
python -m mutant_rag generate --project secp256k1 --file ~/src/secp256k1/src/ecdsa_impl.h \
    --function secp256k1_ecdsa_sig_parse --from-project secp256k1 --from-project libbitcoin-system --top-k 6
```

The indexes must be built with the same embedder. `--index-dir` (repeatable) replaces the
default indexes, for example with a single index built from several datasets. Results are always
restricted to the selected projects, so a mixed index can be shared.

Similarity favors a project's own fixes, whatever the fault, because they share its naming and
idioms. Merged purely by score (`--mix score`), secp256k1's 17 accepted fixes took 79 of the 85
top-5 slots for their own functions, even with libbitcoin-system's 114 fixes and Bitcoin Core's
254 in the pool. With more than one project selected, the default `--mix balanced` ranks each
project separately and alternates between them, starting with the target's project. A top-k of
`k` then keeps only about `k / projects` of the target's own fixes, so raise `--top-k` with it.

Fixes from another project are marked in the prompt ("project: libsecp256k1 (another codebase)").
The prompt also notes that their names and APIs do not exist in the target, so only the fault
pattern carries over. `retrieval.json` lists each index and the `balance` order.

Cross-project retrieval helps most when the target's own history is small. In leave-one-out
retrieval for secp256k1, some foreign fixes are close analogues: libbitcoin's `encode_signature`
(uninitialized variable) for `secp256k1_ecdsa_sign`, Bitcoin Core's `base_uint::bits` (signed
shift) for `secp256k1_wnaf_fixed`, and base58/hex decoders for DER parsing. Others come back
for almost every query, such as libbitcoin's long `ec_sum` and `double_sha256_x1_portable`.

## Record format (`data/<project>/bugs.jsonl`)

One JSON object per line, one per (commit, file, function):

| field | meaning |
|---|---|
| `id` | `<project>:<sha[:12]>:<file>:<function>` |
| `project` | name of the project profile the record was mined with |
| `commit_sha`, `parent_sha`, `author_date` | provenance |
| `file_path`, `function_name`, `subsystem` | location (subsystem derived from path) |
| `commit_message` | full message |
| `buggy_code`, `fixed_code` | function before / after the fix |
| `diff` | function-level unified diff |
| `label`, `label_notes`, `reviewer` | `unreviewed` / `confirmed_bug` / `rejected` / `uncertain` |
| `candidate_score`, `candidate_reasons` | mining heuristic output |
| `source`, `tags` | `mined` / `curated` / `synthetic` |
| `triage_verdict`, `triage_confidence`, `triage_reason`, `triage_bug_pattern`, `triage_fix_in_function`, `triage_model`, `triage_run_id` | Claude triage output (empty until triaged) |

You can also curate records by hand. Any JSONL file with these fields can be passed via
`index --dataset` (repeatable).

The project namespace keeps ids unique across repositories (a fork shares commits and paths with
its upstream). Records written before profiles existed have no `project` field and ids without
the namespace. They are read as `bitcoin-core` and get the `bitcoin-core:` prefix, and they're
saved in the new format the next time the file is written. Everywhere a record id is accepted
(`label --id`, the bug ids an LLM cites), the project prefix may be left out.

## Design notes

**Index** (`data/<project>/index/`): `index.faiss` is an `IndexIDMap2(IndexFlatIP)` over L2-normalized
vectors, so scores are cosine similarities. `metadata.jsonl` (records and content hashes) and
`manifest.json` (embedder, dim, text-format version) are stored separately. Reloading never
re-embeds. Incremental indexing re-embeds only records whose embedded content changed;
label-only edits update metadata in place. A different embedder or text format is rejected
rather than silently mixed in.

**Embeddings**: the default is `sentence-transformers/all-MiniLM-L6-v2` on CPU, which is
deterministic. Override the model with `--embedder` and the device with `MUTANT_RAG_DEVICE`.
`--embedder hashing-512` is an offline feature-hashing baseline used by tests.

**Focused chunking**: the model reads only 256 tokens, and most Bitcoin Core functions are
longer, so embedding a whole function would keep just its signature and first statements.
Each record's embedded text is therefore built to fit the model's token budget, in this order:
header (subsystem, function, fix subject), then the function's signature plus the lines the fix
changed and as much surrounding context as fits (with `// ...` where lines were left out), then
the fix's removed/added lines, using at most a third of the budget. When the full diff doesn't
fit, only the added lines are kept. Functions that fit are embedded whole. The stored record and
the Claude prompt always use the full function. See `chunking.py`.

**Retrieval** runs in stages: dense top-N → filters (subsystem, label, excluded commits) →
`Reranker`s → top-k. A `Reranker` is any object with
`name` and `rerank(query, candidates) -> candidates` that records its score in
`candidate.scores[name]`. BM25 or AST-similarity rerankers plug into `Retriever(rerankers=[...])`
without changing callers, and every stage's score is saved. Use `--exclude-commit` to hold out
the commit a target was taken from when evaluating.

**LLM backends** (`llm.py`) share one contract: `run_json(prompt, schema, system_prompt)` returns
a schema-valid JSON object or raises a typed `LLMError`. **Claude Code** (`claude_cli.py`) runs:

```
claude -p --output-format json --json-schema <schema> --tools "" --strict-mcp-config \
       --disable-slash-commands --no-session-persistence [--model M] [--effort E]
```

The prompt goes in on stdin, and the CLI runs in a fresh empty temp directory. With no tools,
no MCP and no repo cwd, the model cannot read or modify Bitcoin Core. The schema-validated
object is read from `structured_output`. Non-zero exits, `is_error` results, non-JSON output
and timeouts raise typed errors, and the CLI's stdout/stderr are saved in the run directory.

**Codex** (`codex_cli.py`) runs `codex exec --json --ephemeral --skip-git-repo-check --sandbox
read-only --disable shell_tool -c web_search="disabled" -c mcp_servers={} --output-schema <file> -`
in the same kind of empty temp directory. Codex enforces the schema; the reply is the last
`agent_message` of the JSONL event stream. The system prompt is placed before the user prompt.
A snap-packaged codex has a private `/tmp` and can't read the schema file there: set `TMPDIR` to a
non-hidden directory under your home, or install codex with npm.

**opencode** (`opencode_cli.py`) runs `opencode run --format json --pure --agent mutant-rag
--title mutant-rag [--model provider/model] [--variant E]`. The `mutant-rag` agent is injected
through `OPENCODE_CONFIG_CONTENT` (merged with your config): its prompt is our system prompt,
replacing opencode's long coding-agent prompt, all its tools are disabled and every permission
is denied. opencode has no structured-output flag, so the JSON Schema is appended to the prompt,
and the reply is parsed leniently (code fences and surrounding prose are tolerated) and checked
against the schema (`llm.check_schema`). The per-call cost and token counts opencode reports are
saved in `llm_response.json`. opencode retries provider errors such as rate limits or an
exhausted free quota instead of exiting, so they show up as timeouts; rerun the saved argv with
`--print-logs` to see the cause.

**Patches**: Claude returns `original_snippet` → `mutated_snippet` pairs, not diffs. The tool
locates the snippet inside the target function and builds the unified diff itself with
`difflib` against the exact file bytes. Exact matches are tried first, then a
whitespace-insensitive match with re-indentation. Candidates are rejected and kept with a
`reject_reason` when the snippet is not found or is ambiguous, the change is a no-op or
comment/whitespace-only, it only touches logging/printing statements (`LogPrintf`, `LogDebug`,
`LogInfo`, …, `printf`, `std::cout`/`std::cerr`; log output isn't tested, so these mutants are
noise, and the prompt also tells Claude not to produce them), it exceeds `--max-changed-lines` (default 3), it misses the changed
lines (`pr` only), it duplicates another mutant, or it cites no retrieved historical bug.

**Validation** never touches the main checkout. It creates `git worktree add --detach` worktrees
under a temp directory, runs `git apply --check` and then `git apply`, and runs your build and
test commands (with `{worktree}`, `{file}` and `{repo}` placeholders and `MUTANT_*` env vars). It
then removes the worktrees and prunes. `--worktree-mode shared` (the default) reuses one worktree,
reset between mutants, so incremental/ccache builds stay fast. `per-mutant` gives full
isolation. A **baseline** (unmutated) build and test run is recorded first. If it does not build
or its tests fail, no mutant is run: each one is marked `skipped` and `validate` exits with status 1,
because a mutant "killed" by tests that already fail means nothing. Choose tests that pass
without mutations, or pass `--no-baseline` to skip the check. A fingerprint of the main checkout (HEAD and
`git status`) is compared before and after.

Outcomes are `not_applicable`, `applied`, `compile_failed`, `build_timeout`, `compiled`,
`killed`, `test_timeout`, `survived`, `skipped` (the baseline failed) and `error`. **`survived` is not a verdict.** A survivor
may be equivalent or simply uncovered by the selected tests, and the tool deliberately does
not classify it as useful or non-equivalent.

## Reproducibility

Every command writes `runs/<UTC-timestamp>_<command>_<id>/`:

| file | content |
|---|---|
| `run.json` | argv, parsed args, seed, start/finish time, Python/platform/package versions, git commit of this tool |
| `mining.json` | mining config, stats, repo HEAD, IDs of new records |
| `index.json` | labels indexed, triage threshold, upsert/prune stats, manifest, record IDs, IDs admitted via triage |
| `triage_meta.json`, `batches/*`, `triage_summary.json` | triage config, system prompt, schema, CLI version; per-batch prompt + raw response |
| `target.json` | target file/function/lines, code, sha256, repo base commit, dirty flag |
| `retrieval.json` | index manifest, embedder, filter, ranked results with per-stage scores and SHAs |
| `prompt.txt` | exact prompt sent to the LLM |
| `generation_meta.json` | system prompt, JSON schema, backend config (`llm_config`) and argv, CLI `--version`, models used, prompt sha256 |
| `llm_response.json` | raw CLI response (JSON, or parsed JSONL events for codex/opencode) |
| `mutants.json`, `patches/*.patch` | all candidates, including rejected ones with reasons |
| `pr.json`, `functions/<n>_<file>_<fn>/*` | `pr` only: diff range, skipped files, and per-function target/retrieval/prompt/response |
| `validation.json`, `logs/<mutant>/*.log` | per-mutant outcomes, full build/test logs, baseline, checkout fingerprint check |

Seeds (`--seed`, default 1337) are applied to Python, NumPy and torch. None of the agent CLIs expose a
sampling seed, so generation is **not** bit-reproducible. The exact prompt and raw response are
archived instead.

## Tests

```bash
.venv/bin/python -m pytest -q                               # offline: fake claude binary, temp git repos
MUTANT_RAG_LIVE=1 MUTANT_RAG_MODEL=haiku .venv/bin/python -m pytest -q -k live   # one real `claude -p` call
```

`tests/test_e2e.py` runs the whole pipeline through the CLI on the synthetic dataset:
index → incremental re-index → filtered search → generate (fake Claude) → validate. Validate
compiles and runs a test in temporary worktrees and expects one `killed` and one `survived`
(equivalent) mutant.

## Known limitations / next steps

* Function extraction (`cpp.py`) is a heuristic brace matcher, not a parser. It works on single
  historical file snapshots without build flags, which a compiler-based parser can't do well.
  Against libclang on Bitcoin Core (Nov 2026 master, full CMake build), 99.9% of function
  definitions match exactly (same lines). The remaining misses are definitions generated entirely by
  macros, or ones split across `#ifdef` branches. Only one revision was measured, and code outside
  the build (e.g. Qt) wasn't checked. To re-check after changing `cpp.py`, or against a newer
  Bitcoin Core:

  ```bash
  pip install clang   # Python bindings; also needs a libclang library, e.g. `brew install llvm`
  python scripts/check_cpp_extractor.py --repo ~/src/bitcoin --build-dir build --fail-under 99.5
  python scripts/check_cpp_extractor.py --repo ~/src/bitcoin --files 'src/txmempool*'   # quick
  python scripts/check_cpp_extractor.py --repo ~/src/secp256k1 --project secp256k1  # another profile
  ```

  On libsecp256k1 (Dec 2026 master, default CMake build), all 930 function definitions match
  exactly (524 in production code, 406 in tests), with none spurious.
  On libbitcoin-system (May 2026 master), 3,371 of 3,373 production definitions (99.9%) match, and
  all 4,465 test definitions do. That count includes 96 member templates of class templates where
  the heuristic also keeps the class template's header line (`TEMPLATE` or `template <...>`), which
  clang leaves out but the definition needs (`exact_template_header`). The 2 that differ are
  constructors whose header is split across `#ifdef` branches. None are missed or spurious.

  The build dir needs a `compile_commands.json` (`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`). A full run
  takes a few minutes. Add each new failure the script finds to `tests/test_cpp.py` as a regression
  case.
* Mining heuristics are intentionally conservative and still noisy (expect many `rejected`
  labels). Linking commits to their PRs and labels (e.g. the `Bug` label on GitHub) would be a
  strong additional signal.
* Retrieval is dense-only today. BM25 and AST rerankers are the intended next additions.
* Building Bitcoin Core per mutant is expensive. Use `ccache`, a narrow `--target`, and the
  default shared worktree.
* macOS: `faiss-cpu` and `torch` ship separate OpenMP runtimes that segfault together when
  multithreaded, so the package sets `OMP_NUM_THREADS=1` by default on Darwin. Embedding a large
  dataset is slower as a result, but it is stable and deterministic.

## Layout

```
mutant_rag/
  records.py     BugRecord schema, JSONL I/O, label constants
  profile.py     project profiles (profiles/*.toml): everything specific to one codebase
  functions.py   function extraction entry point: picks the profile's extractor backend
  cpp.py         C/C++ function extraction heuristic (project macros come from the profile)
  treesitter.py  tree-sitter extraction for other languages (Rust, Elixir specs)
  mining.py      git mining + candidate heuristics
  triage.py      LLM-assisted pre-classification of candidates
  labeling.py    interactive / scripted manual validation, review queues, agreement stats
  chunking.py    focused chunking: narrows long functions to the changed lines for embedding
  embedding.py   sentence-transformers + hashing embedders, token budgets, record/query text
  index.py       FAISS index + metadata + manifest, incremental upsert
  retrieval.py   Retriever, filters, Reranker protocol
  target.py      target function loading (repo/relpath/subsystem detection)
  test_context.py test discovery (read-only agent / static grep / LCOV) & prompt summary
  llm.py         backend-neutral LLM client base, errors, JSON/schema helpers
  claude_cli.py  `claude -p` backend
  codex_cli.py   `codex exec` backend
  opencode_cli.py `opencode run` backend
  generation.py  prompt, JSON schema, snippet→patch post-processing
  pr.py          diff → changed functions/lines for incremental (PR) mutation testing
  validation.py  worktree-based apply/build/test
  provenance.py  run directories, seeds, environment snapshot
  synthetic.py   synthetic dataset (tests/demos)
  cli.py         argparse CLI
tests/           unit + end-to-end tests
scripts/         dev tools (check_cpp_extractor.py: compare cpp.py against libclang;
                 check_treesitter_extractor.py: coverage of a tree-sitter extractor)
examples/        synthetic dataset and demo target
```

## License

MIT. See [LICENSE](LICENSE).
