# P1 Selective Branch: readiness spec (pre-registration draft, $0, no run made)

Status: **spec only**. No live call has been made. Every number below is read from
`analysis_pareto_audit.json` (sha256 `0f10906e…`, reproducible with `python3 -I pareto_audit.py`)
or from `p1_fresh_slice_n100.json`. Failure modes: `FAILURE-MODES.md` (C1–C8, P1–P4).

## 1. Untouched LongMemEval-S pool (verified, metadata only)

Dataset `longmemeval_s_cleaned.json`, sha256 `d6f21ea9…` (equal to the pre-registered value), 500
questions, 500 unique ids.

| stratum | all 500 | diagnostic 52 | held-out 100 | **untouched 348** |
|---|---:|---:|---:|---:|
| knowledge-update | 72 | 20 | 30 | **22** |
| knowledge-update_abs | 6 | 6 | 0 | 0 |
| temporal-reasoning | 127 | 20 | 30 | **77** |
| temporal-reasoning_abs | 6 | 6 | 0 | 0 |
| multi-session | 121 | 0 | 22 | **99** |
| multi-session_abs | 12 | 0 | 12 | 0 |
| single-session-user | 64 | 0 | 0 | **64** |
| single-session-user_abs | 6 | 0 | 6 | 0 |
| single-session-assistant | 56 | 0 | 0 | **56** |
| single-session-preference | 30 | 0 | 0 | **30** |
| **total** | 500 | 52 | 100 | **348** |

The 52/100 overlap is 0. 52 + 100 + 348 = 500.

Two consequences that bind this spec:
1. **The untouched pool contains no abstention items.** The held-out 100 used all 18 remaining
   `_abs` questions. The fresh slice therefore cannot test abstention or the Premise-Mismatch path,
   and no abstention or premise-mismatch claim may be drawn from it (C6).
2. **The diagnostic 52 covers only KU + TR (+ abstention).** Three categories (single-session
   user, assistant and preference: 150 of the 348) were never seen by any arm under development.
   Trigger behaviour on them is unvalidated (C5). That makes them a real out-of-distribution test.

## 2. Fresh pre-registered slice (drawn; `p1_fresh_slice_n100.json`, sha256 `b5b57bc7…`)

- Procedure: `p1_selective_slice.py`, following `FAILURE-MODES.md` §4. The pool is sorted by
  `question_id`. Allocation is proportional to the untouched pool (largest remainder), sampled with
  `random.Random(20261124)` per stratum in sorted order. Only `question_id` and `question_type` are
  accessed. The script refuses to overwrite its output. It asserts 0 overlap with the 52 and the 100.
  `pareto_audit.py` re-asserts that overlap check on every run.
- Strata (n = 100): **KU 6 · TR 22 · MS 29 · SS-user 18 · SS-assistant 16 · SS-preference 9 ·
  abstention 0.**
- The slice records the trigger spec hash (`rule_spec_sha256 = 04f64ee1…`) and `selected_rule = R1`.
  It was drawn **after** the trigger was frozen. `pareto_audit.py` refuses a slice drawn under a
  different spec.
- Before the first live call, the coordinator must commit `p1_fresh_slice_n100.json` and this spec.
  The first ledger row must come after the commit time (same check as heldout100 Package 3, row 3.2).

## 3. Rule-based Selective Branch trigger (frozen; zero-LLM, pre-answer)

The rule family, its threshold, and the selection criterion were fixed in `FAILURE-MODES.md` §2
before any 52Q per-question outcome was opened. The 52Q diagnostic was then used only to choose
among the pre-declared variants. Nothing was derived from heldout100 per-question data: the audit
script never opens those files. Nothing was derived from the 348 untouched questions.

**Selected rule R1 = `TEMPORAL_AGG(question)`.** It is a case-insensitive regex on the question text
(full pattern in `analysis_pareto_audit.json → headroom.b_query_time_selective_branch.rule_spec`).
It matches temporal, ordering and aggregation cues: `how many|how long|when|first|last|before|after|ago|since|between|order|total|days?|…`.

- Routing: fired → `pledgemem_branch_only` (pinned `dual_v2` + `dual_v2p` build_context, Package 1
  strip, run with the `branch_stage.py` non-empty placeholder Diary so that `branch_cap =
  BRANCH_BUDGET = 9,216 B`, exactly as Branch-only was built on heldout100; no pledgemem_graph index).
  Not fired → `flat_rag` answer. Both use the same 16,384 B cap, `answer.py`, and the
  `deepseek/deepseek-flash` / `qwen3-embedding-8b` models.
- Why R1 was selected: R1 and R2 tied on 52Q at 46/52 with 48 fires each, so the tie-break picked
  the simpler rule. R3 (`LOW_COV` alone) scored 40/52.

### 52Q diagnostic headroom (in-sample, optimistic; C3/C4)

| policy | fires | correct | vs Flat (+/−) | vs Always-On (lost) | query LLM tok/q | query $/q | P50 / P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 Flat RAG | 0 | 39/52 | – | 10 | 4,335 | 0.000774 | 4,244 / 10,319 |
| **R1 (selected)** | 48 | **46/52** | +9 / −2 | 1 | 11,736 | 0.002544 | 14,188 / 34,517 |
| R2 (R1 ∨ LOW_COV 0.5) | 48 | 46/52 | +9 / −2 | 1 | 11,736 | 0.002544 | 14,188 / 34,517 |
| R3 (LOW_COV 0.5) | 5 | 40/52 | +1 / −0 | 9 | 5,361 | 0.001052 | 4,826 / 22,295 |
| R4 Always-On Branch | 52 | 47/52 | +10 / −2 | – | 12,430 | 0.002718 | 14,801 / 36,313 |
| oracle (gold labels, unattainable) | ≥ 10 | 49/52 | – | – | – | – | – |

Reading: on a KU+TR-only distribution, a principled temporal/aggregation trigger fires on 92 % of
questions, so on 52Q Selective ≈ Always-On. The rule cannot be shown to be selective here. Its value
can only appear on a distribution that includes single-session questions, which is exactly what the
fresh slice contains (43 of 100). The oracle shows the attainable floor: 10/52 questions (19 %) need
the Branch, and 2 are Flat-only wins.

## 4. Projected cost on the fresh slice (n = 100)

Basis: per-stage, per-question means pooled over the 52Q + heldout100 final-attempt ledgers
(n = 152; recomputed totals asserted equal to the frozen analyses). Prices: `deepseek/deepseek-flash`
at $0.15 / $0.60 per 1M input/output, upper bound with every prompt token at full input price.
`qwen3-embedding-8b` at $0.011096 per 1M (provider-reported). Judge: `qwen4-max` at $1.425 / $4.275.

| arm | write embed tok/q | query LLM tok/q | write $/q | query $/q | **system $ / 100 q** |
|---|---:|---:|---:|---:|---:|
| Flat RAG | 114,540 | 4,349 | 0.001271 | 0.000783 | **0.2054** |
| Always-On Branch | 120,600 | 12,477 | 0.001338 | 0.002736 | **0.4075** |
| Selective (R1) at diagnostic fire rate 0.923 | 235,141 | 11,852 | 0.002609 | 0.002586 | **0.5195** |
| Selective, p = 0.25 | 235,141 | 6,381 | 0.002609 | 0.001272 | 0.3881 |
| Selective, p = 0.50 | 235,141 | 8,413 | 0.002609 | 0.001760 | 0.4369 |
| Selective, p = 0.75 | 235,141 | 10,445 | 0.002609 | 0.002248 | 0.4857 |

- **Break-even fire rate ≈ 0.35.** As executed, Selective pays both write-time indexes (Flat
  session-chunk and Branch round embeddings). It is cheaper than Always-On in total USD only when it
  fires on fewer than ~35 % of questions: 0.003393 + 0.001953·p < 0.004074. With a shared haystack
  index, Selective would be cheaper at any p < 1. That is a disclosed what-if and is not measured.
- Absolute scale: every LME query-path difference is below $0.003/q. The dominant costs are the
  **Diary write-time index** (~660k LLM tokens, ~$0.24 per question for pledgemem_graph/Dual, ~190×
  Flat's write cost) and **latency** (Branch P50 ~14 s vs Flat ~4–5 s). Selective Branch is
  therefore mainly a latency lever.
- **Experiment cost (recommended design): $1.02 total.** Run Flat RAG ($0.205) and Always-On Branch
  ($0.407) once on the 100 questions, then judge both arms with 3-pass qwen4-max ($0.407, measured
  per arm-question on heldout100, qualifier passes included). Selective needs **no extra calls**:
  its answer per question is the Flat or the Branch answer, chosen by the frozen R1 applied to the
  question text. Its accuracy, tokens and latency follow exactly from the two arms' ledgers.
  Always-On ≡ Selective at p = 1.

## 5. Pre-registered analysis plan for the live run (to execute only after commit + approval)

Primary (fresh slice, n = 100):
1. Accuracy of Flat, Always-On and Selective-R1, overall and per stratum. Paired exact McNemar for
   Selective vs Flat and Selective vs Always-On.
2. Fire rate of R1, overall and per stratum (the quantity 52Q could not estimate).
3. Query LLM tokens, query USD (with write USD shown separately, never summed into one token
   count), and query P50/P95 per arm, measured the way heldout100 measured them.
4. Readiness decision, fixed now: Selective-R1 is **ready** iff (a) it is not Pareto-dominated by
   Flat or Always-On on (accuracy ↑, query USD ↓, query P95 ↓); (b) it loses ≤ 2 questions to
   Always-On; and (c) its measured fire rate is < 0.35, so it is also cheaper in total USD with
   unshared indexes. All three outcomes are reported whatever they are.

Disclosures carried into the run: no abstention items (C6). SS-assistant questions ask about what
the assistant said, while the Branch facet-plan prompt targets "things the user may have mentioned".
That is a risk identified from category metadata only and is reported per stratum. SS-preference is
graded with the upstream rubric prompt, which `grade.py` already dispatches by `question_type`.
The fresh slice is the first test of R1 outside KU/TR.

Out of scope until the sibling packages land (`pareto_audit.py` folds them in automatically on
re-run): a **provenance-gated** Branch (candidates restricted to Closure-admitted readable sources).
That gate is required before any Selective/Always-On Branch can be deployed where non-readable
sources exist: on actualrag20 the ungated Branch re-exposes 3–4 of 7 non-readable rows (leak rate
0.43–0.57), and under a leak = 0 constraint only the Closure cell is admissible. Dependency
coverage per arm is `pending`.
