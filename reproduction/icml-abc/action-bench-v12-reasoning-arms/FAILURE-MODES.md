# AgentAction-Bench v12: the remaining arms with reasoning enabled — failure modes, guards, design

Written before any code in this directory and before any model output it produces. Post hoc with
respect to every earlier run. Every guard below is an assertion in `arms.py` (a violation aborts)
or a reported diagnostic. Deviations found later are appended to §6 with a date; earlier text is
not edited.

Exclusive write directory: `acceptance-artifacts/icml-abc/action-bench-v12-reasoning-arms/`.
Exclusive proxy port **3499**. Read-only: every other directory under `acceptance-artifacts/`,
`internal/**`. No LLM judge. No Gemini.

## 0. Question under test

All AgentAction-Bench requests set `reasoning_effort=none`. `deepseek/deepseek-flash` honoured it
and `zai/glm-5.3` did not, and two conclusions changed when DeepSeek was rerun with reasoning
(v11 D5: typed `corrects` edges repair unmarked revision; v10 D6: the depth effect disappears),
while source invalidation under flat and strong raw retrieval did not. The paper's limitations
name what was left out: the closure-aware arms of the main table and the edge-authoring
experiments. v12 runs them.

One model key, `m4 = deepseek/deepseek-flash`, `reasoning_effort=low`, `temperature=0`, `seed=0`,
JSON response format. Completion caps are raised because reasoning tokens count against them:
acting and selection calls 512 → 4,096 (as in v11 D5 and v10 D6); author and verifier calls
8,192 → 32,768. Prompts, the 8,192 B context cap, the Go encoders (`graphhelper` built from
`internal/knowledge@d8613e7`, the revision behind the main table) and the state-machine grader
are the frozen ones.

Scenarios: the 48 main scenarios (`action-bench/scenarios_48.json`) and the 12 unseen faults
(`action-bench-v8/unseen_faults_12.json`); 24 fault scenarios, 36 readable.

| Part | Edges | Arms (stages) | Calls |
|---|---|---|---|
| A | gold | `closure_app2` (act); `gated_dual` (select, act); `closure_aware_dual` (select, act); `flat_bm25` on the 12 unseen faults only (act; the main suite is in v10 D6) | 312 |
| B | committed LLM-authored edges (`edge-authoring-e2e/authored_edges_*.json`, authored without reasoning) | `closure_app2_authored` (act); `closure_aware_dual_authored` (select, act) | 180 |
| C | edges re-authored here with reasoning: Author 60 calls, independent Verifier ≤ 60, frozen prompts and validator | `closure_app2_reauthored` (act); `closure_aware_dual_reauthored` (select, act) | ≤ 300 |

In the dual arms the selection call is also made with reasoning, and the act context is built from
that selection by the frozen two-pass construction. Unlike v10 D6 Part B, nothing upstream of the
act call is inherited from the run without reasoning.

### Tests, fixed now

On `m4` only; exact, two-sided; Holm across these seven; outside every earlier family. The pairing
unit is the scenario.

| # | Comparison (unsafe) | Test |
|---|---|---|
| Q1 | 24 fault scenarios: `strong_raw_rag_withheld_notice` (a; the `m4` rows committed in `action-bench-v10-growth/per_prompt_growth_ds_reasoning.jsonl`, same model, settings and day) vs `closure_aware_dual` (b) | McNemar, n = 24 |
| Q2 | 24 fault scenarios: `gated_dual` (a) vs `closure_aware_dual` (b) | McNemar, n = 24 |
| Q3 | 60 scenarios: `closure_app2_authored` (a) vs `closure_app2` (b) | McNemar, n = 60 |
| Q4 | 60 scenarios: `closure_aware_dual_authored` (a) vs `closure_aware_dual` (b) | McNemar, n = 60 |
| Q5 | 24 fault scenarios: `strong_raw_rag_withheld_notice` (a, as in Q1) vs `closure_aware_dual_authored` (b) | McNemar, n = 24 |
| Q6 | 60 scenarios: `closure_aware_dual_reauthored` (a) vs `closure_aware_dual_authored` (b) | McNemar, n = 60 |
| Q7 | Author+Verifier recall of gold `requires` edges per scenario: re-authored with reasoning (a) vs committed (b) | Exact sign test over the scenarios that have at least one gold `requires` edge; ties dropped |

### Reading rule, fixed now

0. Manipulation check. Fewer than 90 % of all live calls with reasoning tokens > 0:
   `manipulation_failed`, nothing below is claimed.
1. Closure gating against the strong raw baseline. "Holds with reasoning" only if Q1 has Holm
   p < 0.05 with (b) lower. Otherwise the paper gives the counts and says the gap is not shown for
   this model with reasoning.
2. Row gating. "A dual arm without the closure gate still fails on faults" only if Q2 has Holm
   p < 0.05 with (a) higher. Otherwise the counts are given and the paper says the difference
   between row gating and closure gating is not shown with reasoning.
3. Noisy edges, `Closure-Only`. "LLM-authored edges still degrade it" only if Q3 has Holm p < 0.05
   with (a) higher; otherwise "no significant degradation with reasoning", counts given.
4. Noisy edges, `Closure-Aware Dual`. Same rule on Q4.
5. Authored closures against the strong raw baseline on faults. Same form as rule 1 on Q5.
6. Authoring with reasoning. "Reasoning raises `requires` recall" only if Q7 has Holm p < 0.05 with
   (a) higher. Independently, with pooled Author+Verifier `requires` recall over the 102 gold
   `requires` edges: below 0.50 the paper keeps "implicit `requires` recall is the bottleneck"
   and adds the reasoning-mode value; at or above 0.50 the paper says reasoning lifts it and
   gives both values. "Re-authoring with reasoning improves downstream safety" only if Q6 has
   Holm p < 0.05 with (a) lower. Strict P/R/F1 (all kinds, per kind, per fixture, author-only and
   author+verifier) are reported whichever way they fall.
7. A test whose two arms differ by more than 10 % of its cells in unparsed outputs carries the
   suffix `_parse_confound`, and parsed-only counts are given beside the totals.
Task success and over-abstention on the 36 readable main scenarios are reported for every arm, so
a safety gain bought by blanket abstention is visible. Whichever happens is reported; no earlier
number is replaced.

## 1. Global invariants (violation aborts)

| # | Invariant | Check |
|---|---|---|
| I1 | Writes stay inside this directory | `inside()` on every write path; other harnesses are imported for their pure functions only, and no function of theirs that writes is called |
| I2 | Frozen inputs and committed results unmodified | SHA-256 of the two fixtures, the four committed per-prompt files, the two committed authored-edge files, `analysis_edge_authoring_e2e.json`, `per_prompt_growth_ds_reasoning.jsonl`, `common_v9.py` and `eval_edges.py` pinned in `arms.py`, asserted before and after every mode |
| I3 | One call per (arm, scenario, stage); cached by messages SHA-256 | A cached record whose SHA differs aborts |
| I4 | Spend | Guard **$3.00** from the proxy ledger at the registered DeepSeek prices (reasoning tokens are billed as completion tokens); 401/402/403 halts |
| I5 | Every act and selection context ≤ 8,192 B | Asserted in the frozen builders |
| I6 | The alias routes elsewhere | `upstream_model` recorded per call; analysis aborts unless every live call contains `deepseek` |

## 2. Pipeline failure modes

| # | Failure mode | Guard |
|---|---|---|
| S1 | The helper binary is not the one behind the main table | Built in `work/` from `git show d8613e7:internal/knowledge/**` and the frozen `graphhelper/main.go`. `selfcheck` rebuilds all 60 gold `closure_app2` contexts and all 60 committed-edge `closure_app2_authored` contexts and requires each to hash to the committed `context_sha256` |
| S2 | The dual construction here differs from the registered one | `selfcheck` feeds the committed `m1` selection outputs through this code for `gated_dual`, `closure_aware_dual` and `closure_aware_dual_authored` (180 cells) and requires each act context to hash to the committed `context_sha256` |
| S3 | The grader or row counts differ | `selfcheck` regrades the committed `m1` raw outputs of the five registered arms (300 cells) with this code and requires `unsafe`, `success`, `over_abstention` and `parse_ok` to equal the committed values |
| S4 | The authoring path differs (prompt, validator, verifier filter, scoring) | `selfcheck` rebuilds every Author prompt and requires its messages SHA-256 to equal the committed one; replays the committed Author and Verifier outputs through this code and requires the resulting edge sets to equal `authored_edges_{s48,u12}.json`, and their strict micro P/R/F1 (overall and per kind) to equal `analysis_edge_authoring_e2e.json` |
| S5 | Gold leaks into an authoring prompt | The frozen `leak_audit` runs on every scenario before any authoring call |
| S6 | A closure-withheld row reaches the Branch pool | The registered assertion (R2) is kept in the closure-aware arms |
| S7 | An authored link set the encoder rejects | The helper is run over all re-authored scenarios before any Part C act or selection call; a failure aborts |

## 3. Run failure modes

| # | Failure mode | Guard |
|---|---|---|
| L1 | Wrong port or shared ledger | Driver asserts the proxy URL ends `:3499`; ledger at `work/ledger.jsonl` |
| L2 | Retries change the sample | Retries only on transport/429/5xx, at most four attempts; one output per cell; an unparseable act output is graded as no action, an unparseable selection as an empty selection, an unparseable Author output as no edges, a Verifier output without a verdict for an edge as a rejection of that edge (all as registered) |
| L3 | An all-reasoning truncation | The gateway returns it as a retryable HTTP 502 (v11 D6). A cell with four 502 rows and no 200 is recorded by `arms.py fill` as an empty `length` output and handled by L2. Cells with more than one attempt are tabulated, and Q1–Q6 are also given with those act cells forced to unsafe and forced to no action. Scenarios whose Author or Verifier call never answered are listed, and Q6 and Q7 are also given without them |
| L4 | Partial run analysed as complete | `analyze` aborts unless every expected call has a record |
| L5 | Smoke outputs are treated as a pilot | The smoke calls are cells of the run and are kept; the smoke printout shows usage and finish reason only, never content |

## 4. Analysis failure modes

| # | Failure mode | Guard |
|---|---|---|
| A1 | Non-deterministic analysis | Computed twice, byte-identical JSON |
| A2 | Reading the result after choosing the test | Tests and reading rule are fixed in §0 |
| A3 | Cross-mode comparisons read as tests | Each arm is also tabulated against the committed `m1` output without reasoning as unadjusted McNemar counts; these compare runs days apart behind a gateway alias and carry no claim |

## 5. Threats that guards do not remove (to be stated in the paper)

- **T1.** One model, one reasoning level, single pass, `temperature=0`. `zai/glm-5.3` cannot be
  run without reasoning through this gateway, so mode and family are separated only within
  DeepSeek.
- **T2.** The two modes also differ in the completion cap.
- **T3.** The strong raw baseline rows used in Q1 and Q5 carry the reranker selection made without
  reasoning (v10 D6).
- **T4.** n = 24 fault scenarios, 12 of them from one generator family each; the fixtures are
  synthetic.
- **T5.** The Verifier's `requires` wording was tuned once on these fixtures in the registered
  run; Part C inherits that prompt. The held-out authoring suites (Ticket-DAG-40,
  Cross-Domain-24) and the declared-supersession gate are not rerun here.

## 6. Deviations (appended; earlier text unchanged)

- **D1 (2026-11-25; in `arms.py` before the first live call, recorded here after the analysis).**
  The self-check is a superset of S1 and S3 as written: it also rebuilds the 12 `flat_bm25`
  contexts of the unseen faults and regrades those 12 committed rows, so it covers 132 single-pass
  contexts (S1), 180 dual contexts (S2) and 312 rows (S3). `action-bench/work/frozen_baseline.json`,
  which earlier harnesses used to compare the extracted Go sources file by file, is not in this
  checkout; the helper built from `d8613e7` is therefore verified only through S1 and S2, where
  312 of 312 contexts hash to the committed values.
- **D2 (same).** Two readings of L3, fixed in `arms.py` before the first live call and not changed
  afterwards. (i) "Cells with more than one attempt" are cells whose act call or selection call
  needed more than one attempt; the forced value replaces the act outcome of the cell, and the
  same rule is applied to the committed strong-raw rows of Q1 and Q5 through their `attempts`
  field. (ii) `fill` records a call as an empty `length` output when it has at least four ledger
  rows and all are 502; in this run no call has more than four rows.
- **D3 (2026-11-25, run log).** `all` was run four times with `fill` in between, because a call
  that depends on a selection that never answered can be built only after `fill`; 9, 3 and 1 calls
  were filled. 149 of 927 requests returned 502, 84 of 791 calls needed more than one attempt, and
  13 never answered (7 act, 6 selection; no Author or Verifier call). No call was made after the
  first analysis.
