# SMASH-CL on CL-Bench — Protocol & Compliance Notes

Agent: `smash-cl-bench` (autonomous). Date: 2026-12-05. Repo root: `/Users/pi-dal/Developer/SMASH`.

## Hard-constraint compliance

### 1. Model allowlist — `{"catsco/deepseek-flash", "zai/glm-5.4"}` ONLY
- Enforced at the lowest wrapper in `smash_cl_guard.py::guarded_completion`, which
  monkeypatches `litellm.completion` in every process that imports the guard
  (`clbench_run.py` parent + `sitecustomize` shim + `src/systems/smash_cl` module
  import inside spawned workers). `assert_model_allowed()` runs BEFORE every API
  call; any other model string raises AssertionError before the HTTP request.
- Gateway: local OpenAI-compatible relay `http://127.0.0.1:3425/v1` (Bearer `magpie`),
  discovered via `experiments/feynman-edges/feynman_edges.py`. Zero calls to
  OpenAI/Claude/Gemini or any external embedding API (no embeddings used at all —
  retrieval is SQLite FTS5 + recency).
- Every call is logged to `runs/cl-bench/ledger.jsonl` with model, tokens,
  estimated USD cost, latency, attempt index and call kind (respond/reflector).

### 2. Concurrency & gateway config
- `MAX_INFLIGHT <= 4` enforced **cross-process** via `fcntl.flock` advisory locks
  on `runs/cl-bench/inflight_slots/slot{0..3}.lock`. Any process (rollout worker,
  baseline worker, reflector thread) must acquire a slot before the HTTP request.
- Jittered exponential backoff on HTTP 429/503 and all retryable 5xx/connection
  errors (honours Retry-After); up to 8 attempts then raise.
- NOTE: deepseek-flash has a ~30–50s/call latency floor on this relay while
  glm-5.4 answers in ~4s. Schedules below are sequenced GLM-first.
- **R4 concurrency fix (2026-12-05, offline-verified, no relaunch yet).** The
  2026-12-05 fleet (4 arms × run-all `-j 6` × `--per-task-parallelism 12` =
  288 worker processes) shared the 4 slots. Slot admission was random polling
  with a 3,600 s deadline; with p90 call latency 75 s (max 1,315 s) unlucky
  waiters timed out, and the `TimeoutError` (an `OSError`) was retried by
  upstream as a "Transient error" with no ledger record, so no arm left its
  stateless baseline. Now: (a) FIFO admission via flock-held ticket files (dead
  tickets pruned), (b) starvation raises `SlotStarvationError` (not an
  `OSError`, not retried) after a `slot_timeout` ledger event, (c) every call
  logs `slot_wait_s`, (d) `clbench_run.py` refuses launches with more than
  `MAX_INFLIGHT × SMASH_CL_OVERSUB_FACTOR` (default 2) concurrent workers;
  declare parallel arms with `SMASH_CL_CONCURRENT_ARMS`, or isolate arms with
  `SMASH_CL_SLOT_POOL` (total provider concurrency = pools × slots). Example
  admissible smoke: `clbench_run.py run codebase_adaptation --system smash_cl
  --max-workers 8`, one arm at a time. Tests: `TestInflightConcurrency` in
  `test_smash_cl.py`.

### 3. Zero domain hints / zero leakage
- `smash_cl.py` + `src/systems/smash_cl/system.py` contain ZERO
  task/domain-specific prompts or heuristics. `SYSTEM_PROMPT` and
  `REFLECTOR_PROMPT` are fully environment-agnostic; the same code path serves
  all 6 environments. Retrieval = FTS5 over the agent's own recorded turns.
- `codebase_adaptation` leakage: the official images ship the FULL upstream git
  history (master tip 15+ commits *beyond* the newest task base, all tags,
  reflogs, a develop branch) — a genuine future-leakage channel in the official
  environment. We built derived stripped images:
    - `pgasawa2/continual-learning-bench:{tablib,tenacity}` now = images where
      the default branch was repointed to the newest needed base commit, all
      tags/remote refs/reflogs deleted, `git gc --prune=now --aggressive` run.
    - Verified in-container: 0 tags, 1 ref, 0 reflog entries, all 8 dataset
      base commits resolvable, original master/main tips absent, clean tree.
    - Originals preserved under tags `*-official-leaky` for reference.
    - RESIDUAL: bases of benchmark instances remain ancestors of the newest
      base, so `git log` inside an episode can still reveal commits for LATER
      instances in the same repo family. Union-window stripping (as above) is
      the best achievable without touching upstream eval code, and it still
      leaves LESS leakage than the official environment. Documented honestly.

### 4. Workspace isolation
- Experiment code: `experiments/cl-bench/` (smash_cl.py, smash_cl_guard.py,
  test_smash_cl.py, clbench_run.py, aggregate_report.py, PROTOCOL.md, reports/).
- Runtime: `runs/cl-bench/` (upstream clone, .venv, ledger, logs, inflight
  slots, results under `runs/cl-bench/upstream/results/`).
- Integration shim: `runs/cl-bench/upstream/src/systems/smash_cl/` (allowed —
  the upstream clone is runtime workspace, not the SMASH repo).
- No commits/pushes; `paper/`, `README*`, `PROVENANCE.json`, `pgstore/`,
  `formal/`, other `experiments/*` untouched.

## Metrics (exact official formulas, verified against leaderboard_data.json)
- `reference_reward(task) = r_max * n_instances` (run-level total)
- `gain = mean_total_reward(system runs) − stateless_baseline_total(own system)`
- `normalized_gain = gain / (reference − own_stateless_baseline)`
- `normalized_reward = (reward − g54_stateless_baseline) / (reference − g54_stateless_baseline)`
- `Agg = mean over 6 tasks`. g54 baselines: bsm 19.761, codebase 9.45,
  cohort −0.097713, db_expl 5.5333, poker 133.6, sales 5.5973.
- Leaderboard uses 5 runs/task.

## SMASH-CL architecture (single universal system)
- **M0+E**: SQLite `episodes`/`turns` (+FTS5 external-content) — every query,
  action, feedback stored losslessly with sha256 digests; monotonic timeline;
  `search_episodes_fts`, `scan_recent_timeline`, `read_episode_trace`,
  `query_episode_stats`, `verify_integrity`.
- **D**: `HypothesisGraph` — non-substitutive nodes (hypothesis/pitfall/question)
  with regime conditions + episode anchors; `corrects`/`supersedes`/`requires`/
  `supports` edges; polarized closure = visible nodes (not superseded by a live
  edge) + requires-closure expansion that NEVER resurrects superseded nodes;
  SHA-256 `Visible_T` canonical digest; falsified nodes preserved verbatim
  under their regime for future reactivation. Cycles resolved newest-wins
  without annihilation. Python re-implementation *inspired by* SMASH closure
  semantics, **not** an isomorphic port: Go code is not invoked, and the
  semantics differ — `corrects`/`supersedes` here hide the target node from the
  visible frontier (polarized supersession), whereas Go `core/guard` and
  `core/knowledge` delivery follow `corrects` as a bidirectional disclosure
  edge, `pgstore` follows `supersedes` bidirectionally like `corrects`, and
  `formal/SmashFormal/Closure.lean` does not model `supersedes`. Unit tests
  cover this Python graph only; no differential test against Go/SQL/Lean exists.
  Results must be labelled "SMASH-CL (Python port)", not "SMASH".
- **Reflector**: after each closed episode (background thread), a bounded
  domain-agnostic consolidation call (same allowlisted model) consumes the
  episode transcript + current graph snapshot and returns JSON
  `{new_nodes, links, answered_questions}`, applied via
  `apply_reflector_output` with @-index resolution and strict validation.
- **Injection**: first turn of each instance prepends the rendered memory block
  (active hypotheses, pitfalls, falsified+replacement, open questions,
  FTS5-similar + recent episode outcomes, experience stats; 6k char cap).
  Within-instance turns carry conversational context only.

## Run matrix
| Arm | System | Model | Baseline |
|-----|--------|-------|----------|
| Stateless | per-instance fresh system (harness `run_baseline`) | same | included automatically in every run |
| Official ICL | upstream `icl`, `provider_mode=litellm_chat` | `openai/<allowlisted>` | included automatically |
| SMASH-CL | `smash_cl` | `openai/<allowlisted>` | included automatically |

Schedules: `quick_test` (validation), then `default` (official, 5 runs, permute).

## Known issues / deviations
- deepseek-flash latency is unstable on the shared relay (2s–400s/call depending
  on sibling-agent congestion; observed median ~88s during congested windows);
  glm-5.4 answers in ~2-7s. Wall-time scales accordingly; runs proceed in
  background under the strict MAX_INFLIGHT=4 cap.
- Runaway-generation cap: initial runs showed uncapped litellm generations up to
  58k completion tokens/call (mostly empty `thinking` fields + reasoning tokens),
  throttling the whole fleet. `smash_cl_guard` now clamps max_tokens to 16384
  (env-overridable) on every call. Fleet was relaunched 2026-12-05 05:45 UTC-8.
- Baseline-phase dominance: the harness runs the paired stateless baseline
  (fresh system per instance, N_instances jobs) plus 5 rollout runs per task —
  the majority of all calls. This is inherent to the official protocol and is
  exactly what makes the paired Stateless column free of extra assumptions.
- Official leaderboard ran the LEAKY codebase images; our stripped images make
  our environment strictly harder on that task (or equal). Note in final report.
- `--runs` may be reduced for expensive docker tasks if wall-clock requires it;
  per-task tables always report runs_completed.

## Operational state at handoff (2026-12-05 ~22:15 local)
- 4 fleets running as detached nohup processes (survive session end):
  glm54-smashcl, glm54-icl, dsflash-smashcl, dsflash-icl
  each: `run-all` (all 6 tasks, default schedule, runs=5, permute,
  per-task-parallelism 12, task-parallelism 6)
- LLM traffic: `runs/cl-bench/ledger.jsonl` (append-only, sha-of-record).
- Monitor: `python3 experiments/cl-bench/monitor.py`
- Aggregate: `python3 experiments/cl-bench/aggregate_report.py`
  -> `experiments/cl-bench/reports/cl_bench_summary.json`
  (validated: reproduces official leaderboard numbers for icl-claude-opus-4.7
   exactly (0.18322/0.19452 vs 0.183220/0.194524) from bundled artifacts; the
   icl-claude-sonnet-4.6 cohort_studies row in the shipped artifact differs
   slightly from the current leaderboard because the task scorer changed —
   commit 5f8c50e — after those artifacts were frozen.)
- quick_test validation: exploitable_poker quick_test (3 runs + 5-instance
  baseline, ds) completed end-to-end: baseline total -0.5 chips vs rollout mean
  +0.2 chips across 5 hands; reflector produced 15 hypothesis nodes with
  falsification edges; memory block injection verified in offline harness test
  (injected exactly once per instance at turn 1, never mid-episode).

## R5a additions (2026-12-05): hard spend cap, fail-loud worker shim, verified smoke flags

- **Spend cap (required for live launches).** `SMASH_CL_SPEND_CAP_TOTAL_USD` is compared with the cumulative
  `call_ok` cost in `runs/cl-bench/ledger.jsonl` (fleet-wide, all arms) after slot admission and before every call
  attempt; at or above it the call raises `SpendCapError` (typed, never retried) and logs `spend_cap_refused`.
  Overshoot is bounded by the calls already in flight (≤ `SMASH_CL_MAX_INFLIGHT − 1`). `clbench_run.py run …`
  without the variable refuses to launch unless `SMASH_CL_ALLOW_UNCAPPED=1`; a malformed value raises.
- **Worker shim.** `runs/cl-bench/sitecustomize_dir/sitecustomize.py` is rewritten on every launch. If the guard
  cannot be imported or installed, the worker prints `[smash-cl] FATAL …` and exits with code 97 (Python's `site`
  module would otherwise swallow the error and the worker would run unguarded).
- **Post-run coverage.** After the CLI returns, `clbench_run.py` asserts `call_ok` records since launch ≥ episodes
  (`instance_outcomes`) in trace files written since launch, else `LedgerCoverageError`.
- **Smoke flags verified by `--dry-run` at $0** (the R5 spec's `--schedule` / `--system.provider_mode` spellings are
  rejected by the CLI):

```bash
export SMASH_CL_MAX_INFLIGHT=4 SMASH_CL_CONCURRENT_ARMS=1 SMASH_CL_SLOT_TIMEOUT_S=1800
export SMASH_CL_SPEND_CAP_TOTAL_USD=7.31   # ledger total $4.3129 on 2026-12-05 + $3.00
PY=runs/cl-bench/.venv/bin/python
$PY experiments/cl-bench/clbench_run.py run codebase_adaptation --system icl \
    --system.model openai/catsco/deepseek-flash --system.provider-mode litellm_chat \
    --task.schedule default --runs 1 --max-workers 4 --no-live-dashboard
$PY experiments/cl-bench/clbench_run.py run codebase_adaptation --system smash_cl \
    --system.model openai/catsco/deepseek-flash \
    --task.schedule default --runs 1 --max-workers 4 --no-live-dashboard   # smash_cl has no provider-mode param
```

## R8c additions (2026-12-05): per-instance leak strip, Belief Layer B, pull memory tools, F1–F3 ($0)

- **Leak strip (closes the PROTOCOL §3 RESIDUAL).** `clbench_leakfree.py` patches
  `CodebaseAdaptationTask._initialize_generic_pr_workspace` through an import hook (parent via
  `clbench_run.py`, workers via the sitecustomize shim). After the harness checks out `base_commit` and
  applies `test_patch`, the agent container is stripped: all refs/tags/notes/stash/reflogs/pseudo-refs/
  commit-graphs deleted, HEAD detached at the base, `gc --prune=now`. Verification is fail-closed (episode
  raises `LeakStripError`) unless 0 refs, `rev-list --all --reflog --not HEAD` is empty, and every commit in
  the ODB is an ancestor of HEAD. Evaluation containers and the working tree are untouched. Applies to
  every system (ICL and SMASH-CL alike). `SMASH_CL_LEAK_STRIP=0` disables (leak-on condition).
  Verified in the real images for all 19 instances: post-base commits 0/19, own fix visible 0/19
  (`r8-artifacts/m3_belief/leak_docker_verify.json`). **Dataset-order residual (not strippable):**
  tenacity-614's `base_commit` *is* PR #615's merged fix, i.e. the next instance's solution is HEAD of
  instance 16 (PRs merged out of creation order). Report it with any CL-Bench result.
- **Belief Layer B** (`smash_cl_belief.py`, axiom A8 "belief ≠ evidence"): entity-keyed beliefs anchored to
  sha256-pinned M0 transcripts (quotes verified byte-for-byte), derived status over an append-only event log:
  `active` / `falsified` (last outcome-pinned event is contra) / `superseded` (reflector-asserted edge,
  labelled `agent_assertion`, outranked by later outcome support) / `regime_returned` (contextual code path).
  Displaced beliefs are disclosed with their correction; nothing in M0 is ever hidden or rewritten.
- **Pull tools (read-only):** the solver may answer `MEMORY search|beliefs|belief|episode|recent ...`;
  executed locally, logged to M0 as `memory_query#k`/`memory_result#k`, ≤ `SMASH_CL_MEMORY_TOOL_CALLS`
  (default 3) per turn; stateless baseline workers get no tools.
- **F1** `render_memory_block`: FTS5 BM25 relevance to the instance prompt + recency + corroboration +
  B scope tier, per-section budgets with redistribution, whole lines only. **F2** reflector sees B's
  ranked whole-entry view; key-scoped restatement corroboration (key-set Jaccard ≥ 0.5, text ≥ 0.3).
  **F3** bounded reflection barrier (`SMASH_CL_BARRIER_S`, default 120 s) before each block build.
- Wiring: `smash_cl_patch.py` patches the upstream `SmashCLSystem` at import (no edit to `runs/`);
  `SMASH_CL_BELIEF=0` restores the legacy system. EpisodeStore reads now take the store lock (reflector-thread
  race found by the real-class smoke). Tests: 76 offline (`test_smash_cl.py`).

## R10b additions (2026-12-06): minimal "beyond retrieval" simplification + leak-free smoke

- **Outcome binder → log-only.** `bind_outcome` now appends one pinned `outcome_logged` event
  (cause `outcome_log`, verdict passed/failed/unknown, cited flag) per delivered or cited belief and derives
  no status. `base_status` reads only cause `outcome`, which no production path writes any more
  (`record_outcome` survives as a primitive for the legacy fixtures).
- **Pull: `MEMORY sql <SELECT…>`.** Each query gets a fresh connection: an in-memory main DB holding a snapshot
  of B (`beliefs`, `belief_events`, `belief_links`), plus M0 attached `mode=ro` (`episodes`, `turns`, `turns_fts`,
  `notes`). The guards are `PRAGMA query_only`, an authorizer that allows SELECT/READ/FUNCTION/RECURSIVE and
  read-only pragmas only, a single SELECT/WITH statement, a VM-step budget, 50 rows, 400 chars per cell
  and 4,000 chars per result.
- **Write: `MEMORY note <text>` / `MEMORY retire <id> <why>`.** These append to the M0 `notes` table, where
  UPDATE/DELETE are aborted by triggers. The pin is the sha256 of the current episode transcript, attached by code.
  Notes are labelled BELIEF and gate nothing. A retirement is another append and is shown on the same line as the
  note it retires.
- **Push ≤ 2,000 chars** (`render_index_block`): counts, your notes (newest first), the last 3 outcomes,
  ≤ 3 FTS-ranked beliefs and the table line, whole lines only. It is clamped in the patch whatever
  `--system.memory-char-budget` says (CLI spelling uses hyphens).
- Tests: 82 offline tests, including the two R9 $0 fixtures. Smoke results and artifacts:
  `tmp/2026-12-05-arch-sota-review/r10-opus-clbench-report.md`, `r10-artifacts/clbench_minimal/`.

## R12b additions (2026-12-06): verbatim last-episode push, same environment, no reflector (Fable R11 Move 1)

- **`smash_cl_last_ep.py`**, enabled by `SMASH_CL_MODE=last_ep` (dispatched in `smash_cl_patch.install_import_hook`;
  mutually exclusive with the B/pull/reflector patch). At instance start the solver gets the most recent *closed*
  M0 episode with the same environment key (`jd__tenacity-614` → `jd__tenacity`), recency only. Action turns are
  byte-for-byte; other turns are head+tail clipped at 1,200 chars, each clip pinned to the full turn's M0 sha256; the
  header pins the M0 transcript sha256. Hard budget 16,000 chars (fixed rule: halve the turn cap to 150, then omit
  whole middle lines behind a pinned span marker, then a line-boundary cut). No reflector, no MEMORY CLI, no
  beliefs; the system prompt is replaced by a 3-sentence description of the block (baseline and rollout alike).
- Knobs: `SMASH_CL_LAST_EP_MAX_CHARS`, `SMASH_CL_LAST_EP_TURN_CAP`. Tests: `TestR12LastEpisodePush` (7).
- Launch (leak strip on): `SMASH_CL_MODE=last_ep … clbench_run.py run codebase_adaptation --system smash_cl
  --system.model openai/catsco/deepseek-flash --system.reflect false --task.schedule default --runs 1 --max-workers 4
  --no-live-dashboard`. Results: `tmp/2026-12-05-arch-sota-review/r12-opus-clbench-report.md`.
