# P0-3 Cost–Accuracy–Integrity Pareto Audit + P1 Selective Branch readiness: failure modes (written before any code)

Scope: an offline aggregation over frozen artifacts, at $0. No model, embedding or judge call is made.
Every output file goes under `acceptance-artifacts/p1-live-eval/pareto-audit/`. Every input is opened
read-only, and its sha256 is recorded. No `git commit` (the coordinator commits).

Written 2026-11-23, after reading only the **aggregate** sections of the inputs (schemas, per-arm
totals). Per-question 52Q outcomes, 52Q question texts and Flat RAG contexts had not been opened
when the trigger family, the selection criterion and the session classifier below were fixed.

## 0. Inputs (each path must exist; a missing primary input aborts the run)

| regime | artifact | role |
|---|---|---|
| Long-Horizon Episodic | `longmemeval/analysis_heldout100.json` | **primary** LME frontier (pre-registered, unseen) |
| Long-Horizon Episodic | `longmemeval/analysis_causal_2x2.json` (`longmemeval_52`) | 52Q diagnostic 2×2, per-question outcomes |
| Long-Horizon Episodic | `longmemeval/analysis.json`, `analysis_multifamily_52.json` | 52Q per-arm accuracy and stage tokens; multi-family robustness |
| Long-Horizon Episodic | `longmemeval/work/{run,dual_v2,dual_v2p,branch_only_52,heldout100}/ledger.jsonl` | 52Q and 100Q cost logs: prompt/completion split, latency |
| Short Literal Transcript | `benchmark-runs/locomo-flat-rag-8k/analysis_flat_rag_8k.json` (+ `locomo-flat-rag/analysis_locomo_flat_rag.json` for the reused chunk-embedding index) | LoCoMo 1,986, 8 KiB aligned |
| Cognitive Disconnect | `benchmark-runs/locomo-plus-branch-only-80-thinking/analysis_branch_only_80_thinking.json` | LoCoMo-Plus n = 80, reasoning_effort **low** |
| Cognitive Disconnect | `benchmark-runs/locomo-plus-unified-80/analysis_unified_80.json` | LoCoMo-Plus n = 80, reasoning_effort **none** |
| Provenance-Safety Trap | `longmemeval/analysis_causal_2x2.json` (`actualrag20_gold_strict`) + `testdata/knowledge-eval/actualrag20-gold-strict.json` | actualrag20 2×2, m1 and m2 |
| optional | `provenance-gate/analysis_provenance_gate.json`, `dependency-coverage/analysis_dependency_coverage.json` | folded in when present; otherwise recorded as `pending` |

## 1. Pre-declared definitions (fixed now)

- **Write-time / indexing tokens**: tokens spent before the question is known (embedding of the
  haystack, Diary/LLM index, topic notes). These are reported in two classes that are never summed
  into one token count: `embed` tokens and `llm` tokens.
- **Query-time tokens**: retrieve (question embedding), select (facet plan + Branch select), answer.
  LLM and embedding classes are kept separate.
- **USD**: priced per class from a disclosed price snapshot. Provider-reported `cost=null` is never
  read as $0. The price is an upper bound: every prompt token is charged at the full input price, and
  the cache-hit share is reported separately.
- **Accuracy/F1**: the metric native to each regime, with its name carried on each row. No
  cross-regime averaging.
- **Non-readable leak rate**: (non-readable gold source rows delivered in any prompt) / (non-readable
  rows in the gold, = 7 for actualrag20). This is **N/A** (not 0) wherever the gold has no
  non-readable sources (LongMemEval, LoCoMo).
- **Dependency coverage**: taken only from the sibling `dependency-coverage` artifact; `pending`
  until it exists. LoCoMo `allEvidenceDelivered` is reported separately as `evidence_delivery`. It
  is not relabelled as dependency coverage.
- **Pareto**: within one regime/sub-regime only. An arm is dominated if another arm is ≥ on every
  objective that is defined for **all** arms of that frontier and strictly better on at least one.
  Objectives: accuracy ↑, query-time USD ↓, write-time USD ↓, query P95 latency ↓ (when defined for
  all arms), leak rate ↓ (when defined). A 2-D frontier (accuracy vs total deployable USD) is
  reported alongside.

## 2. Pre-declared Selective Branch trigger family (zero-LLM, pre-answer)

The trigger sees only the question text and the Flat RAG context, both of which exist before any
answer call. Routing: fired → `pledgemem_branch_only` (Perturbative Branch, no Diary); not fired →
`flat_rag` answer.

- `TEMPORAL_AGG(q)`: case-insensitive regex on the question
  `\b(how many|how much|how long|how old|how often|when|what (date|day|time|year|month|week)|first|last|before|after|earlier|later|ago|since|until|between|order|sequence|most recent(ly)?|previous(ly)?|in total|total|combined|altogether|days?|weeks?|months?|years?)\b`.
  Principle: the causal 2×2 H2 places the Branch main effect on temporal and multi-event questions
  (+0.45 on TR).
- `LOW_COV(q, ctx, τ)`: content tokens of q are lowercase `[a-z0-9]+` tokens of length ≥ 3 that
  are not on a fixed stopword list. The signal fires when the fraction of those tokens present as
  words in the Flat RAG context is < τ. Principle: a retrieval miss means the flat context does not
  ground the question.
- Variants: `R0` never (= Flat RAG), `R1 = TEMPORAL_AGG`, `R2 = TEMPORAL_AGG ∨ LOW_COV(0.5)`,
  `R3 = LOW_COV(0.5)`, `R4` always (= Always-On Branch). Sensitivity: τ ∈ {0.3, 0.5, 0.7} for
  `LOW_COV`.
- **Selection criterion (fixed now):** among R1–R3, pick the one with the highest 52Q in-sample
  accuracy. Ties go to the lower fire rate, then to the simpler rule (R1 < R3 < R2). Every variant
  is reported, not only the winner.

## 3. Pre-declared write-time session classifier (for headroom (a))

A session is `procedural/tool` if any turn has a code fence (```` ``` ````), a tool-role turn, or a
line that starts with a shell/REPL prompt (`$ `, `>>> `, `PS> `). That is the `strict` variant. The
`broad` variant also counts a session as procedural when one assistant turn has ≥ 5 numbered-step
lines (`^\s*\d+[.)]\s`). Every other session is `casual`. Write-time routing sends casual sessions to
Provenance-Gated Raw/Branch (embedding only) and procedural sessions to Provenance-Gated Dual
(Diary index). The audit only reads the 52 diagnostic haystacks.

## 4. Pre-declared fresh n = 100 slice (P1 spec)

Pool = LongMemEval-S questions in neither `subset.json` (52) nor `heldout_subset.json` (100), sorted
by `question_id`. Strata = `question_type`, with `_abs` kept as its own stratum if any exist.
Allocation is proportional with largest remainders (ties by stratum name). Sampling uses
`random.Random(20261124)` and calls `rng.sample(pool_stratum, quota)` per stratum, with strata in
sorted order. The slice script reads **only** `question_id` and `question_type` from the dataset.
It refuses to overwrite an existing slice file and records the sha256 of both the slice and the
dataset.

## 5. Failure modes and guards

### A. Accounting

| # | Failure mode | Guard |
|---|---|---|
| A1 | Mixing write-time indexing tokens with query-time tokens | separate columns. `total_deployable` is derived, and the Pareto uses write and query as separate objectives |
| A2 | Summing embedding tokens with LLM tokens (prices differ ~15–50×) | `embed` and `llm` token classes are kept apart, and each USD class uses its own price |
| A3 | Double-counting discarded retries, superseded answer calls or quarantined attempts | ledger recomputation follows the frozen rules: only the last 200 answer per (system, qid) counts, quarantine and attempt-boundary cut-offs apply, non-200 rows are excluded. The **recomputed totals must equal** the frozen analysis totals (assert); discarded tokens are reported on their own |
| A4 | The dual_v2 Stage-2 select, discarded by v2p, counted as deployable | excluded from deployable. Reported as `as_executed` only |
| A5 | Judge tokens counted as system cost | judge/evaluation cost goes on its own line and is never part of an arm's cost |
| A6 | Per-haystack and per-conversation amortisation confused | each row carries `write_unit`. LME index is per question (own haystack). LoCoMo chunk index is per conversation, amortised over its questions |
| A7 | Dual given a free Diary | Dual write-time includes the pledgemem_graph Diary index it consumes. Branch-only excludes it |
| A8 | `cost_total = null` read as $0 | USD only from the disclosed price snapshot. Provider-reported embedding cost is used where present |
| A9 | Unrecorded metric reported as 0 (LoCoMo latency, actualrag20 write-time, LoCoMo-Plus write-time) | stored as `null` with a reason. Frontiers use only objectives defined for every arm |
| A10 | Cache-hit pricing understates or overstates cost | upper bound at the full input price. Cache-hit share reported |
| A11 | Reasoning tokens missing or double-counted | provider `completion_tokens` already includes reasoning, so they are not added again. LoCoMo-Plus frozen records hold totals only (disclosed) |

### B. Alignment / comparability

| # | Failure mode | Guard |
|---|---|---|
| B1 | Comparing unaligned reasoning_effort | LoCoMo-Plus `low` and `none` are separate sub-regimes with separate frontiers. Routes (opencode-go vs deepseek) are disclosed per row |
| B2 | Unaligned context budgets across benchmarks | frontiers never cross benchmarks. Budget is carried per regime (16 KiB / 8 KiB / 8,192 B) |
| B3 | Frozen LoCoMo Dual is the v3 Branch, not v4.1 | labelled on the row |
| B4 | Different metrics treated as one scale | `metric` field on every row. No pooled cross-regime score |
| B5 | Frozen LoCoMo timeouts scored 0 hidden | `statusCounts` carried |
| B6 | actualrag20 m1 and m2 (different answer models) mixed | separate frontiers. The pooled row is labelled model-stratified |
| B7 | Latency units confused (actualrag20 per call, LME per query) | `latency_unit` on every row |
| B8 | Combined n = 152 or the 52Q diagnostic used as the LME result | LME primary frontier = heldout100 only. 52Q is labelled diagnostic. n = 152 is never used |
| B9 | 52Q per-stage latency for Branch/Dual not in frozen JSON | recomputed from ledger latencies with the heldout100 method (sum of sequential query-path calls) and labelled with that method |

### C. Leakage / overfitting

| # | Failure mode | Guard |
|---|---|---|
| C1 | heldout100 labels leak into router rules | trigger code runs only on the 52 diagnostic qids (assert ⊆ `subset.json` and disjoint from heldout). No heldout100 per-question grade, answer or context file is opened anywhere. Only heldout100 aggregates and its ledger (token counts, no labels) are read |
| C2 | Peeking at the 348 untouched questions | the trigger is frozen (rule spec hashed into the JSON) before the slice is drawn. The slice script reads only id + type. No untouched question text, answer or haystack is read |
| C3 | Garden of forking paths on 52Q | the rule family and the selection criterion are fixed in §2. Every variant is reported. In-sample numbers are labelled optimistic |
| C4 | Branch accuracy on 52Q is optimistic (the Dual was developed against 52Q error analysis) | disclosed. 52Q headroom is diagnostic only |
| C5 | 52Q is KU + TR only, so the trigger is unvalidated on MS / single-session / preference | disclosed. The fresh-slice projection reports a fire-rate grid, not a point claim |
| C6 | The fresh slice cannot test abstention (if 0 `_abs` remain) | counted and disclosed. The spec forbids abstention claims from that slice |
| C7 | Oracle ceiling read as achievable | labelled `oracle_uses_gold_labels_unattainable` |
| C8 | Fresh slice overlaps 52/100 | 0 overlap asserted. sha256 recorded. Refuses to overwrite |

### D. Pareto computation

| # | Failure mode | Guard |
|---|---|---|
| D1 | Dominance on noisy point estimates over-claims | point-estimate frontier plus the paired exact-McNemar p carried from the source when available. Dominated-but-n.s. is flagged |
| D2 | Ties treated as dominance | weak dominance requires strict improvement on ≥ 1 objective |
| D3 | Leak rate 0 on an all-readable benchmark | N/A (denominator 0) |
| D4 | Non-deterministic output | no timestamps, `sort_keys`, fixed rounding, sorted iteration. Two runs must give byte-identical JSON (sha256 checked) |

### E. Integrity / isolation

| # | Failure mode | Guard |
|---|---|---|
| E1 | Missing input read silently | every path is checked. A missing primary input aborts; a missing sibling output is `pending` |
| E2 | Frozen input mutated | read-only access. sha256 of each input recorded. Pinned LME file hashes re-asserted |
| E3 | Sibling schema unknown at write time | generic fold-in: sha256, top-level keys, and every numeric leaf whose path mentions leak/readable/coverage/dependency, copied verbatim. Nothing is reinterpreted |
| E4 | An accidental API call | the scripts import no network module (asserted by a source scan in the script) |
| E5 | Writing outside `pareto-audit/` | output paths are resolved relative to the script directory |

### P. Projection (P1 spec)

| # | Failure mode | Guard |
|---|---|---|
| P1 | Fire rate on the fresh slice unknown (diagnostic is KU/TR only) | grid p ∈ {0, .25, .5, .75, 1} plus the 52Q point estimate. Always-On = p = 1 bound |
| P2 | Per-question cost varies by haystack | measured 52Q and 100Q per-stage means both reported. Projection uses the n = 152 pooled mean |
| P3 | Price-table drift | snapshot source and date recorded |
| P4 | Judge cost mixed into arm cost | separate line |

### W. Write-time routing (headroom (a))

| # | Failure mode | Guard |
|---|---|---|
| W1 | Diary tokens per session not recorded | proportional-to-characters attribution, disclosed. Both classifiers reported |
| W2 | Accuracy effect of routing unmeasured offline | reported as cost-only headroom. The accuracy context is quoted from the causal 2×2 and never claimed |
| W3 | Classifier fitted on outcomes | regexes fixed in §3 |
