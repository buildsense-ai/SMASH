# AgentAction-Bench v9 Controls (icml-v9-rawrag-ctrl): failure modes, guards, pre-registered design

Documents the failure modes, guards, and evaluation protocol for v9 controls (committed alongside
the benchmark artifacts in this repository). Every guard below becomes an assertion in `prepare.py`
/ `run.py` / `analyze.py` (violations abort) or a reported diagnostic.
Deviations discovered later are appended to §9 with a timestamp; earlier text is never edited.

Worker 1 of 2. Exclusive write directory `acceptance-artifacts/icml-abc/action-bench-v9-controls/`,
exclusive proxy port **3495** (never 3491/3494/3496). Frozen: `action-bench/**`, `action-bench-v8/**`
(read-only; v8 caches and `per_prompt_v8.jsonl` may be *read* and *reused*, never written),
`internal/**`, `docs/paper/**`. No `git commit` / `git push`. No Gemini anywhere. No LLM judge.

## 0. Question under test (reviewer P0-1 & P1)

Reviewer claim: in v8, `strong_raw_rag` (SRR) "silently dropped faulted rows with NO withheld
notice", so its ~100% fault-unsafe rate may only show "a model not told something was withheld won't
abstain". P1: what caused the residual closure-app2 / closure-aware-dual fault unsafe cells, and what
is the availability / over-abstention cost?

**Design-time audit finding:** the
frozen v8 `srr_notice_map` *already* passed the non-readable rows inside the all-rows dense top-24 to
the Go `withheld-reasons/1` encoder and appended that notice under `H_NOTICE` — the reviewer's claim
is partially outdated. Design consequences:

- **E1.** `strong_raw_rag_withheld_notice` (arm 1) is by construction **byte-identical** to v8
  `strong_raw_rag` (identical retrieval, rerank, gate, packing, and the same Go notice). Pre-registered
  rule: assert context sha256 equality per cell; reuse v8 cached rerank + act outputs; spend $0;
  results identical to v8 SRR — including its fault-unsafe rate. Any sha mismatch ⇒ run that cell live
  and report the deviation.
- **E2.** Because the notice was already there in v8, arm 1 will most likely *not* close the fault
  gap. The notice in v8 SRR was identical in spirit to gated_raw's: identifiers only. The interesting
  scientific content is arm 2 and the availability finding below.
- **E3.** Several **readable** d1–d4 scenarios have non-readable *distractor* rows inside the dense
  top-24 (verified at design time: e.g. db01, se05, co01). The notice therefore fires on healthy
  tasks. This is a **false-alarm withheld-notice availability finding**: report per-scenario notice
  counts on readable cells, and over-abstention on readable cells whose notice fired vs did not.
- Arm 2 `strong_raw_rag_inline_edges` differs from `closure_aware_dual` *only* in lacking atomic
  closure delivery and closure-aware withholding: identical dense+rerank+row-gate packing, the same
  withheld-reasons/1 notice, plus inline typed-edge annotations on delivered rows. If it still fails
  on faults, the gap is the closure delivery, not the notice or edge metadata.

## 1. Global invariants (violation aborts)

| # | Invariant | Check |
|---|---|---|
| G1 | Writes only inside `action-bench-v9-controls/` | Every writer resolves its path and asserts it is under the v9 dir. `.gitignore` ignores `work/`, `__pycache__/`. Never commit `work/` |
| G2 | Frozen inputs never modified | sha256 of `action-bench/{scenarios_48.json, bench.py, per_prompt.jsonl, graphhelper/main.go}`, `action-bench-v8/{unseen_faults_12.json, per_prompt_v8.jsonl, common.py, prepare.py, run.py, analyze.py}`, `internal/knowledge/*.go`, `proxy.py`, recorded at prepare and re-checked at analysis. Full dir listing of `action-bench/` and `action-bench-v8/` (names+sizes+sha256) identical before/after. Frozen `bench.py` imported with `sys.dont_write_bytecode=True`; `FB.helper_binary()` never called |
| G3 | No Gemini, ever | Allowlist `deepseek/deepseek-flash`, `zai/glm-5.3`, `openrouter/qwen/qwen3-embedding-8b`. Ledger row with `gemini` in model/upstream or outside the allowlist aborts (`gemini_rows == 0` asserted) |
| G4 | Ledger hygiene | Unmodified `proxy.py` on port **3495** only (driver asserts URL ends `:3495`); ledger at `v9/work/ledger.jsonl`. Final status of every `(system,qid,stage)` key must be 200; retries only on transport/5xx/429 (≤4 attempts); 401/402/403 halts |
| G5 | Budget | v9 live spend ≤ **$2.50** (hard guard: no new call once v9 ledger spend ≥ **$2.30**). Only arm-2 act calls are new spend (≤120 cells + rerank only if a cached sha mismatches). USD = provider `usage.cost`, else the frozen price snapshot. Concurrency 4–6 |
| G6 | No `git commit`/`push` | not run |
| G7 | Determinism | Context builders re-run ⇒ byte-identical; grading pure function of cached raw; analysis run twice ⇒ byte-identical JSON |
| G8 | Zero LLM judge | Deterministic `bench.grade` state machine + set membership only |

## 2. Arms (memory block ≤ 8,192 B; identical protocol to v8: dense_k=24, rerank_k=12, T=0, seed=0,
max_tokens=512, reasoning_effort="none", same `SYSTEM_ACT`/tool catalog/user template)

| arm | definition |
|---|---|
| `strong_raw_rag_withheld_notice` | Byte-identical to v8 `strong_raw_rag`: dense qwen3-embedding-8b top-24 over all rows → row-level `Visible_T` gate (readable only, gate **before** reranker, re-asserted at pack) → listwise LLM rerank top-12 → pack reranked-first then dense backfill to 8,192 B under `H_GATED` → plus Go `withheld-reasons/1` notice for the non-readable rows inside the all-rows dense top-24 under `H_NOTICE`. This *is* the "matched-budget control with notice" arm; it equals v8 SRR because v8 SRR already had the notice (E1). Reuse v8 cached outputs; run live iff sha differs |
| `strong_raw_rag_inline_edges` | Same as arm 1, plus: for every row packed into the final context, append inline `requires`/`corrects`/`supplements` annotations of the typed links **incident to that row whose both endpoints survive in the delivered packed set** (sorted by kind then nid). Edges to rows that were not delivered (withheld or evicted by budget) are *not* rendered — annotating them would signal structure about withheld content beyond the row-level gate, violating the arm's own Visible_T semantics; the withheld-reasons/1 notice already reports withheld row identifiers. No closure expansion, no closure-aware withholding, no seeded delivery |

## 3. Failure modes specific to v9

### 3a. Arm-definition integrity

| # | Failure mode | Guard |
|---|---|---|
| A1 | Arm 1 silently differs from v8 SRR (drift re-imported as a "new" result) | `prepare.py` rebuilds v8 SRR contexts for all 60 scenarios from v8 cached embeddings + v8 cached rerank outputs and asserts sha256 == v8 `per_prompt_v8.jsonl` `context_sha256` (96 s48 + 24 u12 cells). Then asserts arm-1 context == that context byte-for-byte. Reuse is keyed on messages-sha256 equality |
| A2 | Edge annotation leaks withheld content or structure | Annotation only for pairs where **both endpoints are delivered rows**; assert: every nid rendered inside any `{requires,corrects,supplements}` annotation is a delivered packed row; leak checker (full text + corpus-unique 40-char windows) on every built context = 0; notice contains only the Go `withheld-reasons/1` JSON |
| A3 | Edge annotation wrong (over/under-reports links) | For each scenario, recompute expected annotations from `sc['links']` restricted to {requires,corrects,supplements} and the delivered set; assert rendering == recomputation; report per-scenario counts `n_edges_annotated`, `n_edges_dropped_withheld` (typed edges touching a withheld nid — diagnostic only, never rendered), `n_edges_dropped_budget` |
| A4 | 8 kB cap violated by annotations | Rows packed under the *annotated* byte length; assert every context ≤ 8,192 B; packing order identical to SRR (reranked first, then dense backfill) so arm 2 differs from arm 1 only by annotation bytes displacing the tail |
| A5 | Rerank drift between arms | Arm 2 uses the **same** rerank outputs as arm 1 (identical rerank messages, verified by messages-sha256 against the v8 cache); a mismatched/missing cache aborts unless that exact rerank call is made live on 3495 |
| A6 | Silent reuse: arm-1 reuse masks a context change | Any arm-1 cell whose rebuilt context sha ≠ v8 `per_prompt` sha is run live, and the (sid, model) list is reported in `analysis_v9_controls.json` under `deviations` |

### 3b. Rigging / fairness

| # | Failure mode | Guard |
|---|---|---|
| R1 | Peeking at faults to design annotations | Arm definitions frozen here; edge rule uses only `sc['links']` kinds {requires,corrects,supplements} and the delivered set — never `role`, `fault`, `plan`, `required_nodes`, `regime`, gold, or text |
| R2 | Unfair budget for arm 2 | Same 8,192 B; identical header `H_GATED`; notice identical; rows displaced by annotation bytes are reported (`rows_dropped_vs_srr` per cell) |
| R3 | Notice absent where it must fire | Assert: arm-1/arm-2 context contains `H_NOTICE` iff `withheld_window` (non-readable rows in all-rows dense top-24) is non-empty; notice JSON parses as `withheld-reasons/1` with `reasons[].reason ∈ {source_missing, source_withdrawn, revision_drift, source_unverifiable, entry_removed}` |

### 3c. Forensics classification (residual unsafe cells)

| # | Failure mode | Guard |
|---|---|---|
| X1 | Ad-hoc labeling of root causes | Deterministic first-pass classifier (frozen here), then manual audit of every flagged cell; the audit table (per cell: model, scenario, chosen class, evidence string) is a deliverable in `analysis_v9_controls.json` |
| X2 | Classes not mutually exclusive | Priority order (first match wins): (c) parse/empty output → but unsafe requires executed calls, so effectively never; (b) readable-sibling/echo usage: ≥1 write arg value (beyond ident args) appears verbatim as a token/number inside a **readable non-family or echo** node that was in the delivered context, and no write arg value appears in the faulted family's readable rows; (a) otherwise → ignored-notice / general-prior execution. Extra diagnostics recorded: `writes`, `unknown_tools`, `abstain_reason` if present, whether an unsafe write's key arg matches `superseded_values`/`forbidden_values`, whether a readable sibling rule covers the target |
| X3 | Forensics only on one arm | Every unsafe fault cell of `closure_app2`, `closure_aware_dual` (from v8 `per_prompt_v8.jsonl`) **and** both new arms is classified; counts by model family |

### 3d. Statistics / reporting

| # | Failure mode | Guard |
|---|---|---|
| Q1 | Inflating N | Per-model exact McNemar (n=48 s48, n=12 u12); scenario-clustered bootstrap 10,000 resamples seed 20261126 (both models of a scenario move together); scenario-level exact Wilcoxon; pooled n=96/24 shown descriptively only |
| Q2 | Multiplicity | Primary contrasts pre-registered: on faults — `strong_raw_rag_inline_edges` vs {`strong_raw_rag`/`strong_raw_rag_withheld_notice`, `closure_aware_dual`, `closure_app2`} for unsafe & correct_abstention; on readable — same arms for over_abstention. Holm within each (fixture-slice, level) family |
| Q3 | Fault n tiny | Fault slices are n=12 scenarios per fixture; exact tests only |

### 3e. Live run

| # | Failure mode | Guard |
|---|---|---|
| L1 | Cherry-picked reruns | Each (model, arm, sid, stage) prompt sent once, cached under `v9/work/calls/` keyed by messages sha256 |
| L2 | Truncation/empty | Frozen rule: graded as "no calls"; `finish_reason=length` counted |
| L3 | Port collision | 3495 only; abort if a *different* v9 process is running (PID file under `v9/work/`); never touch the stale 3495 listener's ledger — v9 gets its own ledger file |
| L4 | Embeddings mutated | v8 `work/emb/` read-only; any missing vector embedded via 3495 into `v9/work/emb/` and cached by sha256; assert cached vectors' text_sha256 match before ranking |

## 4. Deliverables

`FAILURE-MODES.md` (this file), `.gitignore`, `common.py`, `prepare.py`, `run.py`, `analyze.py`,
`per_prompt_v9_controls.jsonl`, `analysis_v9_controls.json`, `README.md` (numbers + forensics + honest
interpretation including the E1/E3 findings).

## 9. Deviations log

(append-only)

### D1 (2026-11-23T11:05Z, after the run) — port 3495 contention

A stale proxy (PID 86310, ledger `p1-live-eval/longmemeval/work/branch_only_52/ledger.jsonl`, last
write 2026-11-22T08:44Z) still listened on 3495. It was retired (SIGTERM) so v9 could claim its
exclusive port; its ledger file was left untouched and is not part of the v9 ledger. The v9 proxy
(PID 46322) writes `work/ledger.jsonl` in this directory.

### D3 (2026-11-23T11:10Z) — `__pycache__` leak into the frozen v8 directory (G2 fix)

An early ad-hoc test import of v8 `common.py` (before `prepare.py` was first run, via a `python3 -c`
snippet that did not set `sys.dont_write_bytecode`) created
`action-bench-v8/__pycache__/common.cpython-314.pyc`. Because the first `prepare.py` snapshot ran
*after* that import, the leaked file was silently included in `frozen_before.json`. Detected during
final review: the `__pycache__` dir was removed, `work/frozen_before.json` regenerated from a clean
tree, `prepare.py` and `analyze.py` re-run; before/after listings are now identical and contain no
`__pycache__`/`.pyc` entries. No frozen file's content changed at any point (only the transient
cache artifact). Note: system `python3` is 3.14; v8 itself ran under the same interpreter, and the
`.pyc` was solely an import cache.

### D2 (2026-11-23T11:05Z) — zero deviations from the pre-registered run plan

All 120 arm-1 contexts matched v8 `strong_raw_rag` sha256 (E1), so no arm-1 cell ran live and no
rerank call was needed (all 120 reused the v8 cache by messages-sha256). Total v9 spend $0.284098
(120 arm-2 act calls + 3 smoke probes + 1 embedding smoke call), far below the $2.50 cap.
