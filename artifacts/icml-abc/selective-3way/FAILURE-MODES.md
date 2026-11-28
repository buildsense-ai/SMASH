# Direction B: Risk-Adaptive 3-Way Selective Memory (`Selective-3Way`). Failure modes, written before any code or live call

Worker 2 of 3 (ICML 2027). This file was written before any code in this directory and before any model,
embedding or judge call. §1–§5 are fixed now. §6 (the frozen rule and its SHA-256) is **appended** after
the development-only selection on diag52 + heldout100. It is written before any OOD-100 (`p1_fresh_slice_n100`)
or P2-50 (`p2_unseen_50`) question text, haystack, embedding, answer or label is touched.

## 0. What had been read when this file was written (knowledge provenance)

- Read: `pareto-audit/P1-SELECTIVE-BRANCH-SPEC.md`, `pareto-audit/FAILURE-MODES.md`,
  `p1-selective-branch/{FAILURE-MODES.md,p1_driver.py,p1_run.py,analyze_p1.py}` (code only),
  `longmemeval/{common,answer,grade,systems(flat_rag),dual_v2,dual_v2p,branch_strip,proxy}.py` (code), the
  aggregate projection block of `analysis_pareto_audit.json`, and aggregate/per-cell summaries of
  `provenance-gate/analysis_provenance_gate.json` (actualrag20 cells `0,0* 0,1* 1,1*`, frozen `1,0`).
  Also the *field names* of the actualrag20 / unseen_traps_12 fixtures (`sources[].status`, `snapshot{}.status`).
- **Not opened** (and never opened before §6 is appended): `p1-selective-branch/analysis_p1_selective_branch.json`,
  every file under `p1-selective-branch/work/`, any OOD-100 question text, and any untouched-pool question text
  or haystack. The P1 fire rate of 0.79 on OOD-100 is known only from the task statement.
- Not yet opened at all: per-question diag52 / heldout100 outcomes and question texts. They are the development
  set. They are opened only after §1–§5 are fixed (this file).

## 1. Scope, isolation, models, budget

- Output root: `acceptance-artifacts/icml-abc/selective-3way/` only. `work/` and `__pycache__/` are git-ignored.
  No edit under `acceptance-artifacts/p1-live-eval/`, `internal/`, `docs/paper/`, or other workers' directories.
  No `git commit` and no `git push`.
- One accounting proxy: unmodified `longmemeval/proxy.py` (sha256 pinned, `b6b59208…`) on **port 3492**, upstream
  `http://127.0.0.1:3425/v1`, ledger `work/ledger.jsonl`. Judge rows are identified by `system == "judge"` (the
  pinned `grade.py` tag), so one ledger serves both. Each job runs in a subprocess with
  `LME_WORK=<here>/work`, and `common.CASES_DIR` is rebound to `work/cases`.
- Models (asserted on every ledger row): `deepseek/deepseek-flash` (answer, facet plan, branch select),
  `openrouter/qwen/qwen3-embedding-8b` (index, retrieve, Stage-A), `openrouter/qwen/qwen4-max` (3-pass majority
  judge, pinned `grade.py`). **Any model id containing `gemini` aborts the analysis.**
- Budget: total actual spend over every ledger row must be ≤ **$1.20**. Pre-run estimate: Stage-A features for
  dev 152 ≈ $0.19 and OOD-100 ≈ $0.13; P2-50 flat ≈ $0.10, Branch ≈ $0.24, judge 2 arms × 50 × 3 passes ≈ $0.21.
  Total ≈ $0.87. The driver halts if the running ledger total exceeds $1.10, and on any 401/402/403 from a
  non-OpenRouter model.
- Concurrency: ≤ 8 context workers, ≤ 8 answer workers, 6 judge workers.

## 2. Policy family (fixed now; zero LLM, zero training, deterministic, pre-answer)

Inputs: the question text, the task's memory-store *schema/metadata*, and the Stage-A retrieval over the **shared
haystack index**. Gold labels, `question_type` and answer-session ids are **never** inputs.

### 2.1 Route 1: `Gated Raw + Closure` (procedural / action / constraint risk)

`RISK(task) = RISK_QUERY(question) ∨ CORPUS_PROVENANCE(task)`

- `RISK_QUERY`: case-insensitive regex for explicit operational constraint / rule / policy / supersession checks and
  tool-execution / state-mutation intent:
  `\b(polic(y|ies)|rules?|constraints?|not allowed|is it allowed|allowed to|permitted|permission|forbidden|prohibited|must not|must never|supersed(e|ed|es|ing)|deprecated|revoked|withdrawn|retracted|still (valid|in effect|current|apply|applies)|in effect|(can|may|should) (we|i) (still )?(retry|run|execute|deploy|merge|push|delete|drop|migrate|roll ?back|restart|apply|write)|(run|execute|deploy|merge|push|delete|drop|migrate|roll ?back|restart|apply) (the|this|that) (command|script|migration|patch|tool|job|service|database|table|change)|tool (call|result|output)|which source|cite|citation|provenance)\b`.
  It deliberately excludes bare `should`/`must`/`can I`, because those occur in casual advice requests.
- `CORPUS_PROVENANCE(task)`: the memory store exposes provenance-lifecycle metadata (any memory row carries a
  `status` / disposition field: actualrag20 `sources[].status`, unseen_traps `snapshot{}.status`) or a non-chat
  row role (`tool`, `function`, `system`). LongMemEval haystacks contain only `user`/`assistant` turns with no
  status field, so this marker is structurally false there.
- **Code fences and shell prompts inside chat sessions are NOT a Route-1 trigger.** LongMemEval filler sessions
  contain coding chats, so they would force Closure on casual chat (failure mode F-R1).
- Realisation: on the high-risk workload, Route 1 takes the frozen, verified **`1,0` Atomic Closure** cell for
  actualrag20 (already gated, 0 non-readable rows). On unseen_traps_12, no Closure cell was run, so Route 1 takes
  the `0,0*` Visible_T-gated Raw cell, the only measured leak-0 Raw-side cell. That realisation is disclosed and
  is not a measured Closure result. `1,1*` (Gated Dual) is reported as a sensitivity.
- If Route 1 fires on a LongMemEval question (a false positive), it is counted as **forced Closure on casual chat**.
  Its answer is scored as the Always-On Branch answer, and its cost is charged at the pooled Always-On **Dual**
  per-question cost (Diary write index + Branch query). This penalises false positives and cannot hide them.

### 2.2 Stage A over the shared index (Routes 2 vs 3)

Shared index = the Flat-RAG / `Gated Raw` haystack index: every user+assistant round, chunked at ≤ 2,000 chars,
with a `[session <stamp>] ` header (byte-identical to `systems.flat_rag`), embedded with qwen3-embedding-8b, plus a
BM25 lexical view over the same chunks (`dual_branch.bm25`, $0). The Branch round index (`build_rounds`) has the
**same chunk boundaries** and differs only in the header, so one index serves both. Stage-A features:

- dense cosines `s` of the question against all chunks. `z1 = (s1 − μ)/σ` and `zgap13 = (s1 − s3)/σ` (μ, σ taken
  over all chunks of this haystack, so the scale is per-question and scale-free).
- `D5` = number of distinct sessions among the top-5 chunks of the RRF fusion (k = 60) of the dense and BM25
  rankings.
- Identity check: packing the dense ranking with `common.pack` must reproduce the frozen flat_rag context bytes
  (match rate reported per split). On P2-50 the features come from the flat_rag arm's own embedding responses,
  captured in-process (no second index, $0 extra).

Question cues (regexes fixed now):

- `TEMP_STRONG`: elapsed time / ordering between events
  `\bhow (many|much) (days|weeks|months|years|hours|minutes)\b|\bhow long (ago|before|after|since|between|had|have|has|did|was|were)\b|\b(days|weeks|months|years) (ago|before|after|since|between|passed|elapsed)\b|\bago\b|\b(in what|what is the|the) order\b|\bwhich\b[^?]*\b(first|earlier|later|sooner|most recently)\b|\b(before|after|earlier|later) or (before|after|earlier|later)\b|\bbetween\b[^?]*\band\b`
- `AGG_STRONG`: aggregation across items or sessions
  `\b(in total|total|combined|altogether|overall|sum|on average|average)\b|\bhow many\b[^?]*\b(have i|did i|do i|had i|were|times|different|so far|in the (past|last))\b|\bhow (often|many times)\b|\b(list|name) (all|every|each)\b|\ball (the|of the|of my)\b|\beach of\b`
- `STRONG = TEMP_STRONG ∨ AGG_STRONG`. `WEAK = R1.TEMPORAL_AGG ∧ ¬STRONG` (R1 regex imported read-only from the
  committed `pareto-audit/pareto_audit.py`, spec sha `04f64ee1…`). WEAK holds the broad words (`when`, `first`,
  `last`, `before`, `after`, `days`, …) that made R1 fire on simple single-session questions.
- `DISP(δ, γ) = D5 ≥ δ ∨ zgap13 < γ` (evidence dispersed or not concentrated). γ = `off` disables the gap term.

Variants (declaration order = simplicity order for tie-breaks):

| id | Route 3 (`Gated Raw + Branch`) fires when | grid |
|---|---|---|
| A | `STRONG` | – |
| B | `STRONG ∨ (WEAK ∧ DISP)` | δ ∈ {3,4,5}, γ ∈ {off, q25, q50} |
| C | `TEMP_STRONG ∨ (AGG_STRONG ∧ DISP)` | same |
| D | `(STRONG ∨ WEAK) ∧ DISP` (sufficiency-gated R1) | same |
| E | `DISP` (pure sufficiency) | same |

`q25` and `q50` are the 25th and 50th percentiles of `zgap13` over the 152 dev questions. They are label-free and
rounded to 3 decimals. Every question that does not fire Route 1 or Route 3 takes Route 2 (`Gated Raw` = flat_rag
answer). On LongMemEval the Visible_T gate is the identity (every session is readable), so Gated Raw ≡ flat_rag
there. That is disclosed.

## 3. Development-only selection criterion (fixed now)

Dev = diag52 (`subset.json`) ∪ heldout100 (`heldout_subset.json`), n = 152, with frozen 3-pass majority labels of
`flat_rag` (diag52: `work/run`, heldout100: `work/heldout100`) and `pledgemem_branch_only` (diag52:
`work/branch_only_52`, heldout100: `work/heldout100`). Routed accuracy = Branch label if fired, else Flat label.

1. Feasible: `acc_dev(P) ≥ acc_dev(Always-On Branch) − 3/152` (at most 3 net questions lost to Always-On).
2. Among feasible variants: **lowest dev fire rate**. Ties go to the higher dev accuracy, then to declaration order
   (A < B < C < D < E; within a variant, δ descending then γ off < q25 < q50, i.e. fewer firings first).
3. If none is feasible: the highest dev accuracy, with the same tie-breaks.

Every variant's dev accuracy and fire rate is reported (forking-path disclosure). Dev numbers are in-sample and
optimistic. The dev set has no SS-assistant / SS-preference and almost no SS-user items, so the casual-QA fire rate
is unvalidated until P2-50 / OOD-100.

## 4. P2-50 slice (`p2_unseen_50.json`; drawn only after §6 is appended)

Pool = LongMemEval-S (`longmemeval/data/longmemeval_s_cleaned.json`, sha256 asserted `d6f21ea9…`, the source of
`p1_selective_slice.py`) minus diag52 ∪ heldout100 ∪ p1_fresh_slice_n100, sorted by `question_id`. Expected pool:
248 (KU 16, TR 55, MS 70, SS-user 46, SS-assistant 40, SS-preference 21, abstention 0). Balanced allocation over the
6 types: ⌊50/6⌋ = 8 each, and the 2 remainder slots go to the first strata in sorted name order (knowledge-update,
multi-session → 9). Sampling uses `random.Random(20261124)` and `rng.sample(pool_stratum, quota)` per stratum in
sorted order. Only `question_id` and `question_type` are read. The script refuses to overwrite its output,
**asserts the intersection with each of the 3 prior splits is empty**, and records the dataset sha256, the slice
sha256 and the frozen `rule_spec_sha256`.

## 5. Failure modes and guards

### F. Leakage / overfitting

| # | Failure mode | Guard |
|---|---|---|
| F1 | Peeking at OOD-100 / P2-50 labels or texts to tune thresholds | rule frozen in §6 (`frozen_rule.json`, sha256 here) before any OOD/P2 access. `analyze.py` asserts `frozen_rule.json.frozen_at_unix` < the first ledger row of every OOD-100 / P2-50 qid, and that `p2_unseen_50.json.rule_spec_sha256` equals the frozen hash. `develop.py` asserts its qids ⊆ diag52 ∪ heldout100 and refuses any other qid |
| F2 | Overlap across diag52 / heldout100 / ood100 / p2_50 | pairwise intersections of all 4 splits asserted empty in `make_slice.py` and again in `analyze.py`. Evidence-session (`answer_session_ids`) overlap with dev is reported as an extra disclosure |
| F3 | Garden of forking paths on dev | family + grid + criterion fixed in §2–§3. All 37 variants reported. Dev labelled in-sample |
| F4 | Thresholds silently re-tuned after OOD | `policy.py` sha256 and the frozen params are recorded in §6. `analyze.py` re-hashes them and refuses a mismatch |
| F5 | `question_type` used as a router input | the router function signature receives only (question, corpus metadata, Stage-A features). The type is used only for stratified reporting |
| F6 | Abstention claims from a slice without `_abs` items | P2-50 / OOD-100 have 0 `_abs` items: no abstention claim is made |

### R. Routing correctness

| # | Failure mode | Guard |
|---|---|---|
| F-R1 | Closure forced on casual chat | Route-1 false-positive count on P2-50 / OOD-100 is reported. Each FP is charged the Always-On Dual cost and scored as Branch (§2.1). Code fences are not a trigger |
| F-R2 | Route 1 misses a high-risk task, so leaks become possible | Route-1 recall on actualrag20 + unseen_traps_12 is reported. A miss is routed by Stage A and scored with the measured **ungated** cell (`0,0` / `0,1`), leaks included |
| F-R3 | Selective-3Way "uses" an answer that was never produced | Route 2 / 3 answers are exactly the live `flat_rag` / `pledgemem_branch_only` answers. No new arm is run |
| F-R4 | Fire rate reported on the wrong denominator | Route-3 fire rate = Route-3 count / all LongMemEval questions in the split. Targets < 0.40 and < 0.35 are checked on P2-50 and OOD-100 separately and pooled |

### C. Cost accounting

| # | Failure mode | Guard |
|---|---|---|
| C1 | Unshared-index write cost double-counted or hidden | two regimes reported: **as executed / unshared** (Selective pays the flat index + the Branch round index) and **shared index** (one haystack index per question = max(flat index USD, Branch round index USD), since chunk boundaries are identical). Flat-only pays only its own index, and Always-On only the round index |
| C2 | Stage-A feature embedding (dev, OOD-100 re-embeds) charged to an arm, or omitted | tagged `system=stage_a`. It counts in total actual spend and in no arm. On P2-50 Stage A reuses the flat_rag embeddings, so it costs $0 |
| C3 | Escalation cost understated | Route-3 query cost = flat **retrieve** (Stage A runs first) + full Branch query path. Route-3 latency = flat retrieval latency + Branch query latency. Selective-R1 keeps the P1 definition (text-only trigger, no Stage-A pre-step) |
| C4 | Discarded dual_v2 Stage-2 select counted as deployable | excluded from deployable query cost, reported as `as_executed_not_deployable` (as P1) |
| C5 | Judge tokens in system cost | judge on its own line |
| C6 | DeepSeek `cost=null` read as $0 | priced from `pareto_audit.PRICES` (prompt at full input price, upper bound). Provider `usage.cost` used where present |
| C7 | OOD-100 costs mixed with P2-50 | OOD-100 counterfactual uses the frozen P1 ledgers read-only plus the Stage-A rows of this run |

### L. Live-run hygiene

| # | Failure mode | Guard |
|---|---|---|
| L1 | Pinned code drift | sha256 of answer, grade, common, dual_branch, dual_v2, dual_v2p, systems, proxy, branch_strip, evaluate_qa asserted = the P1 `PINNED` table before and after the run and at analysis |
| L2 | Hollow Branch contexts from swallowed model errors | final status of every `(system, qid, stage)` must be 200. Otherwise quarantine + recompute (≤ 5 rounds), as P1 R4 |
| L3 | Answer/judge errors | answers with `error` are quarantined and re-run. Missing grades are recomputed. **0 final non-200 rows** (system and judge) is asserted |
| L4 | Writing into frozen trees | `LME_WORK` asserted = `selective-3way/work`. Bytecode writes off. Cases shard to `work/cases` |
| L5 | Gemini | asserted absent on every ledger row |
| L6 | Spend overrun | live halt at $1.10 running total. Final total ≤ $1.20 asserted |
| L7 | Branch arm differs from P1's Always-On Branch | same placeholder-Diary method (`branch_cap = 9,216 B`), pinned `dual_v2` → `dual_v2p` → `branch_strip`, identical code path to `p1_run.py` |
| L8 | Non-determinism in the analysis | `sort_keys`, fixed rounding, no wall-clock in the output except recorded ledger/freeze timestamps |

### M. Mixed workload

| # | Failure mode | Guard |
|---|---|---|
| M1 | Cross-regime metric pooling read as one scale | per-regime metric named on each row (LME judge accuracy; actualrag20 `all_criteria`; unseen_traps `strict_pass`). The pooled "overall" is labelled as a case-weighted mix of heterogeneous metrics |
| M2 | Leak rate computed where undefined | LME leak = N/A (no non-readable sources). Leak rate is reported only on actualrag20 (denominator 7 non-readable rows) and unseen_traps (non-visible rows delivered) |
| M3 | Always-On Dual cost invented for P2/OOD | Dual cost = the pooled per-question basis from `analysis_pareto_audit.json` (52Q + heldout100), labelled projected. Dual accuracy on P2/OOD = not measured |
| M4 | m1/m2 answer models mixed | high-risk rows reported per answer model. The pooled row uses m1 (deepseek-flash, the LME answer model) as primary |

## 6. Frozen rule (appended after the dev selection, before any OOD-100 / P2-50 access)

Pre-dev hash of §0–§5 of this file: `0366793aea2af9a343237811e83cda35f21d4e853308641dbd599cc035de21d1`
(`FAILURE-MODES.pre-dev.sha256`). Dev Stage-A features: 152 questions, re-embedded under `system=stage_a`
($0.1977). One code fix was made before selection: variant A had evaluated `DISP` with `delta=None` (TypeError),
and the fix evaluates `DISP` lazily. Nothing else changed.

**Selected by the §3 criterion: variant C, δ = 5, γ = q25 = 0.343.** The full `Selective-3Way` rule:

```
route(q, task, stageA):
  if RISK_QUERY(q) or CORPUS_PROVENANCE(task):                    -> Route 1  Gated Raw + Closure
  elif TEMP_STRONG(q) or (AGG_STRONG(q) and (D5 >= 5 or zgap13 < 0.343)):
                                                                  -> Route 3  Gated Raw + Branch
  else:                                                           -> Route 2  Gated Raw (shared-index fast path)
```

Escalation logic: temporal arithmetic and event ordering always escalate. Aggregation escalates only when the
shared-index evidence is dispersed (≥ 5 distinct sessions in the fused top-5) or not concentrated (top-1 is within
0.343 σ of top-3). The broad R1 words (`when / first / last / before / after / days …`) alone never escalate.

| dev (n = 152, in-sample) | correct | Route-3 fire rate |
|---|---:|---:|
| Flat RAG | 113 | 0.000 |
| Selective-R1 | 128 | 0.868 |
| **Selective-3Way (C, 5, q25)** | **126** | **0.395** |
| Always-On Branch | 129 | 1.000 |
| oracle (unattainable) | 137 | – |

18 of 37 variants were feasible. Route 1 fired 0 times on dev (RISK_QUERY 0/152, CORPUS_PROVENANCE 0/152). The dev
flat-index identity check: re-embedding is not bit-deterministic. 55/152 contexts are byte-identical, and the mean
share of frozen flat chunks recovered is 0.923.

| hash | value |
|---|---|
| `rule_sha256` (policy.py sha + SPEC sha + params) | `a3fdf3efc0caf59e5e1400d2b3d8ddc9da8e1d0229592d676d9a25db9fd11e7e` |
| `policy.py` sha256 | `12c7565bae2c7bebc22352729fb2e935f6ef1ba454373ac859b83f341be8cdc5` |
| `SPEC` sha256 | `b9aadaf2cfccaa972d79059fc5186de2845dcf55372f9c5041df0b19e24a7fe4` |
| `dev_selection.json` sha256 | `54755958ad5ed1e43cc339ae7a5032e0e37f3e0bf8d3b6bd4a40d1fbc6c5ba7d` |
| `frozen_rule.json` sha256 | `659159ce2f456b8030af66753f509fb369ccd045678d643538f797259d706aec` |
| frozen at (unix) | `1795409311.033` |

Prediction recorded now (before OOD): the dev fire rate is inflated by the KU/TR/MS-only dev mix. On the balanced
P2-50 (50 % single-session) the Route-3 fire rate is expected to be ≤ 0.35. On OOD-100 (51 % TR+MS) it is expected
to be ≈ 0.35–0.45.
