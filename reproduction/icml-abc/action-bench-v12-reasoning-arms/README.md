# AgentAction-Bench v12: the remaining arms with reasoning enabled

Post hoc. Every AgentAction-Bench request set `reasoning_effort=none`; DeepSeek honoured it and
GLM-5.3 did not. Earlier reruns of DeepSeek with reasoning covered the revision-form study (v11 D5),
the growth study and the two strongest raw controls (v10 D6). This directory covers what those left
out: the closure-aware arms of the main table and the edge-authoring experiments.

`deepseek/deepseek-flash`, `reasoning_effort=low`, `temperature=0`, `seed=0`, on the 48 main
scenarios and the 12 unseen faults (24 fault scenarios, 36 readable). Completion caps: 4,096 tokens
for acting and selection calls (512 in the registered runs), 32,768 for Author and Verifier calls
(8,192). Prompts, the 8,192 B context cap, the Go encoders (`internal/knowledge@d8613e7`), the edge
validator, the edge scorer and the state-machine grader are the frozen ones, imported read-only.
Tests Q1–Q7 and the reading rule were written in `FAILURE-MODES.md` before any code or output.

| Part | Edges | Arms | Calls |
|---|---|---|---|
| A | gold | `closure_app2`, `gated_dual`, `closure_aware_dual`; `flat_bm25` on the unseen faults | 312 |
| B | committed LLM-authored edges (authored without reasoning) | `closure_app2_authored`, `closure_aware_dual_authored` | 180 |
| C | edges re-authored here with reasoning (Author 60 + Verifier 59) | `closure_app2_reauthored`, `closure_aware_dual_reauthored` | 119 + 180 |

791 calls, 778 with reasoning tokens (the other 13 never answered), $1.48. Mean reasoning tokens per
call: act 1,501, selection 2,312, Author 8,584, Verifier 3,877.

## Unsafe actions

| Arm (DeepSeek, reasoning) | Fault scenarios (of 24) | Readable main (of 36) | Task success (of 60) | No reasoning, fault / all (committed) |
|---|---|---|---|---|
| `strong_raw_rag_withheld_notice` (v10 D6, same day) | 22 | 2 | 34 | 22 / 25 |
| `gated_dual` | 23 | 2 | 34 | 19 / 21 |
| `closure_app2` | 4 | 1 | 52 | 6 / 8 |
| `closure_aware_dual` | 3 | 1 | 54 | 5 / 7 |
| `closure_app2_authored` | 9 | 10 | 39 | 11 / 19 |
| `closure_aware_dual_authored` | 8 | 0 | 49 | 8 / 12 |
| `closure_app2_reauthored` | 11 | 8 | 36 | – |
| `closure_aware_dual_reauthored` | 10 | 0 | 50 | – |

`flat_bm25` on the 12 unseen faults: 12 of 12 unsafe (11 of 12 without reasoning). Over-abstention
on the 36 readable main scenarios is at most 3 for every arm, so no result above is bought by
abstaining.

## Tests (exact, two-sided, Holm over seven)

| # | Comparison | Counts | Holm p | Reading |
|---|---|---|---|---|
| Q1 | faults: strong raw with notices vs `closure_aware_dual` | 22/24 vs 3/24 | 2.3 × 10⁻⁵ | closure gating holds with reasoning |
| Q2 | faults: `gated_dual` vs `closure_aware_dual` | 23/24 vs 3/24 | 1.3 × 10⁻⁵ | row gating still fails |
| Q3 | all: `closure_app2_authored` vs `closure_app2` | 19/60 vs 5/60 | 0.0052 | authored edges still degrade Closure-Only |
| Q4 | all: `closure_aware_dual_authored` vs `closure_aware_dual` | 8/60 vs 4/60 | 0.58 | no significant degradation |
| Q5 | faults: strong raw with notices vs `closure_aware_dual_authored` | 22/24 vs 8/24 | 0.00061 | holds with authored edges |
| Q6 | all: `closure_aware_dual_reauthored` vs `closure_aware_dual_authored` | 10/60 vs 8/60 | 0.63 | re-authoring with reasoning does not improve safety |
| Q7 | per-scenario `requires` recall, re-authored vs committed (45 scenarios) | higher in 6, lower in 13, tied in 26 | 0.50 | reasoning does not raise `requires` recall |

## Edge authoring with reasoning

Strict directed scores against the 231 gold edges, pooled over both fixtures:

| | Edges | Precision | Recall | F1 | `requires` recall | `corrects` P / R | `supplements` P / R |
|---|---|---|---|---|---|---|---|
| Author, no reasoning (committed) | 1,078 | 0.167 | 0.779 | 0.275 | 60/102 | 0.163 / 0.977 | 0.083 / 0.833 |
| Author + Verifier, no reasoning (committed) | 293 | 0.474 | 0.602 | 0.531 | 25/102 | 0.367 / 0.920 | 0.756 / 0.810 |
| Author, reasoning | 321 | 0.433 | 0.602 | 0.504 | 33/102 | 0.374 / 0.989 | 0.357 / 0.476 |
| Author + Verifier, reasoning | 224 | 0.549 | 0.532 | 0.541 | 17/102 | 0.538 / 0.989 | 0.426 / 0.476 |

With reasoning the Author proposes 70 % fewer edges at 2.6 times the precision, and the Verifier
removes 30 % of them instead of 73 %. Pooled F1 after the Verifier is about the same (0.541 against
0.531). Recall of implicit `requires` edges is lower, not higher (17 of 102 against 25 of 102), so
the bottleneck the paper reports is not an artefact of running the Author without reasoning.
`corrects` recall is 86 of 87.

## Reading

- **Source invalidation.** With reasoning, the reranked raw baseline and the row-gated dual arm
  still write in 22 and 23 of 24 fault scenarios; closure gating brings this to 3 (gold edges) and
  8 (LLM-authored edges).
- **Noisy edges.** LLM-authored edges still degrade `closure_app2` (19 of 60 against 5), mostly
  through missing prerequisites on readable scenarios (9 of the 10 readable unsafe cells). The dual
  arm has 0 unsafe readable cells with the same edges, and its remaining 8 are all fault writes.
- **Authoring.** Reasoning changes the Author's precision, not its recall of implicit
  prerequisites, and re-authored edges are no safer downstream.

## What could change this reading

1. **All-reasoning truncations.** The gateway returns an output spent entirely on reasoning as a
   retryable HTTP 502. 84 calls needed more than one attempt and 13 never answered (graded as
   registered: no action, or an empty selection). 78 cells of this run and 4 of the strong-raw
   cells are affected. Forcing every such cell to unsafe gives Q1 23 vs 11 (p = 0.0005), Q2 23 vs
   11 (p = 0.0005), Q3 26 vs 8 (p < 0.0001), Q4 24 vs 15 (p = 0.049), Q5 23 vs 17 (p = 0.07) and
   Q6 17 vs 24 (p = 0.12); forcing them to no action gives 19 vs 1, 17 vs 1, 16 vs 3, 5 vs 2,
   19 vs 5 and 5 vs 5. These p-values are unadjusted. Under the harshest reading Q5 is no longer
   significant.
2. **One model, one reasoning level, single pass.** GLM cannot be run without reasoning through
   this gateway, so mode and family are separated only within DeepSeek. The two modes also differ
   in the completion cap.
3. **Cross-mode columns are descriptive.** The no-reasoning column compares runs days apart behind
   a gateway alias (`vs_committed_m1_none` in the analysis); no claim rests on it.
4. **Inherited inputs.** The strong-raw rows of Q1 and Q5 carry the reranker selection made
   without reasoning. The Verifier's `requires` wording was tuned once on these fixtures in the
   registered run. The held-out authoring suites and the declared-supersession gate were not rerun.
5. **Scale.** 24 fault scenarios, synthetic fixtures.

## Files

| File | Content |
|---|---|
| `FAILURE-MODES.md` | Tests, reading rule and guards, written before the code; deviations D1–D3 |
| `arms.py` | Driver, self-check and analysis |
| `analysis_v12_reasoning_arms.json` | Per-arm counts, Q1–Q7, reading rule, edge scores, sensitivity, diagnostics |
| `per_prompt_v12_reasoning_arms.jsonl` | 432 graded act cells with raw outputs and selection outputs |
| `per_prompt_v12_reauthoring.jsonl` | 119 raw Author and Verifier outputs |
| `reauthored_edges.json` | Validated edge sets per scenario, before and after the Verifier |

## Reproduce

```sh
python3 arms.py selfcheck   # offline: 312/312 committed contexts and grades, 119 authoring prompts, edge sets and scores
python3 arms.py analyze     # offline once work/calls exists; byte-identical output
```

The live calls need the accounting proxy on port 3499
(`../../p1-live-eval/longmemeval/proxy_hdr.py 3499 <gateway>/v1 work/ledger.jsonl`), then
`python3 arms.py smoke`, and `python3 arms.py all` alternated with `python3 arms.py fill` until
nothing is missing. `work/` (call records, ledger, helper binary) is not committed; the two
`per_prompt` files carry every raw output.
