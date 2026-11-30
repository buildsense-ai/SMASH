# Tier-1 SOTA Push: Unified Evidence-First Pipeline (LoCoMo-Plus, LongMemEval-S, LoCoMo)

Follow-up to [`../official-parity/`](../official-parity/README.md). A single architecture is used across all
three benchmarks:

**Layer M hybrid retrieval (`text-embedding-3-small` dense + BM25, RRF) → selective iterative Branch (only where
recall is the bottleneck) → unified evidence-first JSON reader.**

All Tier-1 rows use **pinned official OpenAI snapshots only**: `gpt-4o-2024-08-06` (LME-S and LoCoMo-Plus reader
and official judge), `gpt-4o-mini-2024-07-18` (LoCoMo reader and Mem0 J-judge, optional Branch controller), and
`text-embedding-3-small`. The response `model` field was checked on every call, so no fallback could go
unnoticed.

> Frozen paper evidence under `artifacts/` and `PROVENANCE.json` is untouched. Working caches, prediction/grade
> rows, logs and the per-call spend ledger live in `runs/sota-push/` (gitignored). This directory holds the final
> reports and exact copies of the scripts that produced them.

## Outcome at a glance

| Benchmark | Gate / guardrails | Result |
| :--- | :--- | :--- |
| **LongMemEval-S** (500 Q, `gpt-4o` reader + official judge) | Abs ≥ 26/30, SSA ≥ 54/56, SSU drop ≤ 2: **all PASS** | **83.6%** (418/500) full-500; **81.7%** (201/246) on the frozen unseen-246 run; +9.2 pp vs the Step 4 E2 `gpt-4o` row (paired exact McNemar p = 2.3×10⁻⁷) |
| **LoCoMo-Plus** (`heldout-80` dev pilot) | Go ≥ 44/80, Kill < 38/80 | **KILL**: best arm 37/80 (46.25%). Phase 2 (321 unseen) was **not run** and no API call touched those questions |
| **LoCoMo** (10 conv, `gpt-4o-mini`) | Cat 5 drop ≤ 5 pp vs 60.3% | **Guardrail FAIL** for every reader config (Cat 5 14.8–16.9%). The all-10 row is an *operating point*, not an improvement: 79.4% Cat 1–4 vs 79.8% for the Step 6 baseline (p = 0.74) |
| **LoCoMo-Plus v2** (faithful 12-lane HyDE port, addendum) | P1 ≥ 60/80, P2a ≥ 46/80 | P1 **PASS** (cue-in-window 73/80); P2a **FAIL** (`gpt-4o` selects the cue 26/80) → STOP, 0 calls on the 321, $0.71 |
| **LoCoMo-Plus v2 CoT selector** (addendum v3) | P2a-cot ≥ 50/80, P2b-cot ≥ 44/80 | P2a-cot **PASS** (cue selected 57/80); P2b-cot **FAIL** (40/80, 50.0% dev) → STOP, no pre-registration, 0 calls on the 321, $0.78 |
| **LoCoMo-Plus v2 1-quote CoT reader** (addendum v4) | P2b-v2 ≥ 48/80 (or ≥ 46/80 with ≥ 80% on top-1 cue hits) | **FAIL** (38/80, 47.5% dev; 37/54 = 68.5% on top-1 cue hits) → STOP, no pre-registration, 0 calls on the 321, $0.26 |
| **LoCoMo-Plus v2 Concrete-Detail reader** (addendum v5, fresh `dev40`) | dev40 ≥ 23/40 AND ≥ 78% on top-1 cue hits AND 0 replies > 60 words AND mean ≤ 45 words | **FAIL** (22/40, 55.0%; 22/28 = 78.6% on top-1 cue hits) → STOP, no pre-registration, 0 calls on `test281`, $0.55 |
| **LoCoMo-Plus v2 pre-registered `test281`** (addendum v6; disclosed dev40 22/40 boundary override) | primary: `test281` accuracy, two-proportion z vs 45.7% + paired McNemar vs Step 7 E2; 0 replies > 60 words | **155/281 (55.2%)**, Wilson [49.3, 60.9]; z = 2.45 vs 45.7% (one-sided p = 0.0072); McNemar vs Step 7 E2 79 vs 31, p = 5.3×10⁻⁶; homogeneous full-401 **216/401 (53.9%)**; 0 replies > 60 words; $4.16 of a $6.00 cap |
| **LoCoMo subject-author gate** (addendum, $0) | disclosed post hoc gate | Cat 1–4 79.0% / Cat 5 67.7% (speaker mismatch only); 78.8% / 80.0% if no-citation and parse failures also abstain |
| Harness calibration | Mem0 published full-context 72.9% | **72.3%** (1113/1540) with Mem0's verbatim prompt: calibrated |

**Measured OpenAI spend: $30.74** (hard cap $38.00, never hit; 12,051 calls). See [`spend_report.json`](spend_report.json).

## Phase 0: frozen components ($0)

- **Evidence-first JSON reader** ([`scripts/evidence_reader.py`](scripts/evidence_reader.py)). It uses one schema
  (`notes[] → resolution → computation → answer`) on every benchmark; only the `answer` format adapts. The rules
  cover recency (the latest dated statement before the question date wins), abstention (only when no note
  addresses the entity or event; never refuse a preference/advice request for lack of a full profile), explicit
  enumeration before counting, and a raw-text fallback when JSON parsing fails (counted as `parse_failures`).
  Citation validity is the share of cited `notes[].turn` ids that exist in the delivered context. In LoCoMo-Plus
  mode the answer is a natural in-character reply of ≤ 60 words with at most 1 memory reference, as a
  judge-gaming guardrail.
  - **Template history.** `evidence-first-v1` ([`scripts/evidence_reader_v1.py`](scripts/evidence_reader_v1.py),
    reconstructed and verified against 5/5 cached Phase 1a reader-call hashes) was used by Phase 1a and the first
    LME `seen-254` pass. The **single permitted revision** to `evidence-first-v2` added an explicit premise check
    after v1 failed the LME abstention guardrail (20/30; 9 of the 10 misses were false-premise entity
    substitutions). Every LME and LoCoMo row reported below uses v2.
- **Rank-aware Opt A′ (`opta_v2`)** ([`scripts/opta_v2_packer.py`](scripts/opta_v2_packer.py)). A ±1 assistant
  neighbour is truncated to 200 B only if its own RRF rank is > K. **K = 5** was chosen offline on `seen-254`
  only ([`k_audit_seen254.json`](k_audit_seen254.json)): it maximised the share of questions with all gold turns
  delivered in full (91.4% vs 86.3% for E2) while keeping SSA all-full ≥ 15/16. There were 0 E2-parity mismatches.
- **Selective iterative Branch** ([`scripts/branch_search.py`](scripts/branch_search.py)). It keeps the archived
  `contextual-abductive-dense-v4.1` Round-0 abduction prompt and `finish(evidence_ids, link)` selection contract,
  re-wired to the `text-embedding-3-small` E2 hybrid index (`search(queries[], k=6)`, `open(turn, radius=3)`),
  with at most 2 search rounds after abduction.

## Phase 1a: LoCoMo-Plus `heldout-80` (dev, KILL)

`gpt-4o-2024-08-06` reader and the exact upstream `PROMPT_TEMPLATES['Cognitive']` judge. Report:
[`plus_heldout80_report.json`](plus_heldout80_report.json).

| Retrieval \ reader | Step 7 plain reader | Evidence-first reader |
| :--- | ---: | ---: |
| E2 8 kB single pass | 30/80 (37.5%), Step 7 baseline | 29/80 (36.25%) |
| Branch, `gpt-4o` controller | 29/80 (36.25%) | **37/80 (46.25%)** |
| Branch, `gpt-4o-mini` controller | n/a | 30/80 (37.5%) |

- **Decision: KILL** (37 < 38). The `gpt-4o-mini` controller was 7 questions behind `gpt-4o` (> 3), so it would
  not have been selected either. `preregistration_plus321.json` was therefore **never written**, and **no full-401
  Tier-1 LoCoMo-Plus row exists**. The best full-401 OpenAI row remains Step 7 (36.91%) in `../official-parity/`.
- **Diagnosis (2×2).** The *use* lever works. With the cue in context, the evidence-first reader is correct on
  28/47 (E2) and 36/52 (Branch) questions; with the cue missing, it gets 1/33 and 1/28. The *recall* lever failed
  in the port: Branch raised cue-in-context only from 47/80 to 52/80. The archived deepseek `branch_only`, which
  ran on a different search backend (a window reader over 8 kB windows), scores **53/80** on the same 80 questions
  under the same `gpt-4o` judge (paired McNemar vs `br4o`: 4 vs 20, p = 0.0015). The gap is in the retrieval
  backend, not the reader. Branch + evidence-first vs E2 + evidence-first: +11/−3, p = 0.057.
- **Judge-gaming check.** Reply length is flat: mean 30.3–31.0 words for the evidence-first arms vs 30.9 for
  the Step 7 baseline, with 0 replies over 60 words. Citation validity is 100% in every arm, and there were 0
  parse failures.

## Phase 1b + 3: LongMemEval-S (seen-254 dev → frozen run on unseen-246)

`gpt-4o-2024-08-06` reader (json_object, max_tokens 1000) and judge using the verbatim official `evaluate_qa.py`
prompts; 16,384 B budget. Report: [`lme_report.json`](lme_report.json).

**Dev on `seen-254`** (includes all 30 abstention and 16 SSA questions):

| Config | v1 template | v2 template | Guardrails (v2) |
| :--- | ---: | ---: | :--- |
| E2 + evidence-first (`e2r`) | 206 (81.1%) | 207 (81.5%) | Abs 24/30 **FAIL** |
| `opta_v2` K=5 + evidence-first (`optav2r`) | 207 (81.5%) | **217 (85.4%)** | Abs 26/30, SSA 16/16, SSU loss 0: **PASS** |
| Selective Branch (`gpt-4o-mini`, 124/254 triggered) + `optav2r` | n/a | 218 (85.8%) | Abs 25/30 **FAIL** |

The selection rule (the highest `seen-254` accuracy among configs that pass every guardrail) picked `optav2r`.
The freeze ([`freeze_lme.json`](freeze_lme.json): config, code SHA-256 values, unseen-ID hash) was committed in
**`062c2a30` before any unseen-246 API call**. `optav2r` then ran **once** on unseen-246.

| Population | Tier-1 `optav2r` (v2) | Step 4 E2 `gpt-4o` | Step 4 Opt A′ `gpt-4o` | McNemar vs Step 4 E2 |
| :--- | ---: | ---: | ---: | :--- |
| seen-254 (dev) | 217 (85.4%) [80.6, 89.2] | 195 (76.8%) | 193 (76.0%) | +33/−11, p = 0.0013 |
| **unseen-246 (frozen, second-use holdout)** | **201 (81.7%)** [76.4, 86.0] | 177 (72.0%) | 182 (74.0%) | **+30/−6, p = 7.0×10⁻⁵** |
| **full-500** | **418 (83.6%)** [80.1, 86.6] | 372 (74.4%) | 375 (75.0%) | +63/−17, p = 2.3×10⁻⁷ |

Brackets are Wilson 95% intervals. By category on full-500: KU 69/72, TR 105/127, MS 92/121, SSU 62/64,
SSA 54/56, preference 10/30, abstention 26/30. The full-500 guardrails (Abs ≥ 26/30, SSA ≥ 54/56) pass, but
both sit exactly at the threshold. There was 1 parse failure in 500, and citation validity is 1012/1012.

**Published context.** EverMemOS reports 83.0% with `gpt-4o`. Our 83.6% is statistically indistinguishable
(one-sample z = 0.36, p = 0.36; unpaired, so one SE is about 1.7 pp). This is **parity with the published SOTA
under an official judge, not superiority.**

## Phase 1c + 4: LoCoMo (`gpt-4o-mini-2024-07-18` reader + Mem0 J-judge)

Report: [`locomo_report.json`](locomo_report.json). Dev5 = conv-26/30/41/42/43.

| Row | dev5 Cat 1–4 (n = 762) | dev5 Cat 5 (n = 237) | all10 Cat 1–4 (n = 1,540) | all10 Cat 5 (n = 446) |
| :--- | ---: | ---: | ---: | ---: |
| Mem0 verbatim prompt, full context (calibration) | 72.7% | n/a (Mem0 protocol) | **72.3%** | n/a |
| Step 6 E2 8 kB `3-small` + plain reader (baseline) | 81.2% | 60.3% | 79.8% | 60.3% |
| E2 8 kB `3-small` + evidence-first (`e2r`) | 81.1% | **14.8%** | 79.4% | **16.4%** |
| T1-A 16 kB `qwen3-emb-8b` + evidence-first (`t1ar`) | 82.7% | 16.9% | not run | not run |
| Step 1 full context, own prompt (reference) | 62.2% | n/a | 60.8% | n/a |

- **Calibration passes.** Mem0's verbatim `rag.py` prompt (commit `d85fcda`, `chunk_size=-1`) reproduces their
  published 72.9% within 0.6 pp. This also shows that our earlier 60.8% full-context row reflects our own
  prompt, not the harness.
- **The Cat 5 guardrail fails for every reader config.** The evidence-first reader answers adversarial
  questions (wrong-speaker attribution) with the other speaker's facts instead of abstaining. The v2 premise
  check, tuned on LME, does not transfer to LoCoMo's speaker-swap premises. No Phase 1c config passed, so
  Phase 4 ran `e2r` on all 10 conversations as a labelled **operating point**. Its Cat 1–4 result is
  indistinguishable from Step 6 (+110/−116, p = 0.74), and it should **not** be used as a LoCoMo improvement.
- **The T1-A ablation was not run on all 10.** Its dev5 lift over `e2r` was +1.58 pp, below the +2 pp trigger
  (p = 0.27). T1-A also reuses cached `qwen3-emb-8b` vectors and deepseek-flash time decompositions, so it is not
  a 100% OpenAI row.
- Citation validity is 99.8% (all10 `e2r`), with 34 parse failures in 1,986.

## Addendum v2: LoCoMo subject-author gate ($0) and LoCoMo-Plus faithful 12-lane HyDE port (STOP at P2a)

This addendum follows the unified optimization plan and its independent review. Its OpenAI spend was **$0.7113**
(hard cap $9.50; 173 calls, all `gpt-4o-2024-08-06` or `text-embedding-3-small`, each with its pin checked).
The ledger is `runs/plus-v2/openai_spend_ledger.jsonl` (gitignored). Scripts are in
[`scripts/locomo_speaker_gate.py`](scripts/locomo_speaker_gate.py) and [`scripts/plus_v2/`](scripts/plus_v2/).
They read and write working data in `runs/plus-v2/`, and re-running them from cache costs $0 and reproduces every
number below.

### Step A: LoCoMo subject-author consistency gate (offline, $0)

[`locomo_speaker_gate_report.json`](locomo_speaker_gate_report.json). The gate is **disclosed and
LoCoMo-specific**, and it selects which questions get answered. It is applied post hoc to the existing all-10
`e2r` outputs (`gpt-4o-mini` evidence-first reader) and assumes a two-party dialogue in which people report
facts about themselves. It is not a general provenance invariant, and it is not Pareto-dominant over Step 6.
The pooled 1,986-question number is not a headline, because no published result is comparable to it.

How it works: a question that names exactly one speaker X gets a non-abstained answer only if one of the reader's
valid cited turns was authored by X. Names are matched on word boundaries against a per-conversation alias list
(first names plus two documented nicknames, listed in the report's `alias_list`).

| Variant | Cat 1–4 J | Cat 5 abstention | Cat 1–4 abstentions | vs Step 6 Cat 1–4 (79.8%), paired |
| :--- | ---: | ---: | ---: | :--- |
| `e2r` before the gate | 79.4% (1,223) | 16.4% (73) | 68 | −0.39 pp, p = 0.74 |
| **A: speaker mismatch only (primary)** | **79.0%** (1,216) | **67.7%** (302) | 83 | −0.84 pp [−2.74, +1.06], p = 0.42 |
| A + no valid citation | 78.8% (1,214) | 75.3% (336) | 88 | −0.97 pp [−2.87, +0.92], p = 0.35 |
| A + no citation + **parse failures** | 78.8% (1,214) | 80.0% (357) | 98 | −0.97 pp, p = 0.35 |
| Originally proposed rule (substring names) | 78.6% (1,210) | 80.0% (357) | – | −1.23 pp [−3.13, +0.67], p = 0.23 |

- **Parse failures.** The reader produced 34 JSON parse failures. Under the bundled rules, 21 Cat 5 parse
  failures are counted as correct abstentions, so the jump from 67.7% to 80.0% is mostly no-citation and
  parse-failure credit, not speaker evidence. Variant A never turns a parse failure into an abstention.
- **The 13 Cat 1–4 answers lost by the original rule:**
  - 7 dataset speaker mislabels, where the gold evidence was authored by the other speaker
  - 2 with empty notes or invalid IDs
  - 2 JSON parse failures
  - 2 two-speaker or nickname questions (conv-48-122 and conv-48-179)

  The word-boundary and alias matcher plus the repaired parser recover 4 of the 13. Variant A loses 7, and all 7
  are mislabels.
- **Fires mostly hit answers that were already wrong.** Under A, 15 Cat 1–4 fires include only 7 correct answers.
  The rule holds in both halves (dev5 Cat 5 14.8 → 63.7%, other5 18.2 → 72.3%) and replicates on dev5 `t1ar`
  (16 kB, different retrieval): Cat 1–4 82.7 → 81.9% and Cat 5 16.9 → 69.2% under A.
- **Out of scope:**
  - On LongMemEval-S the gate cannot fire (0/500), because questions never name one of two speakers. That says
    nothing about generality.
  - On LoCoMo-Plus the gate is not applied, because the items are conversational updates. A misapplication would
    fire on 9/80 `heldout-80` replies.
- This is the **second** post hoc abstention patch. The first was the v2 premise check, which was tuned on LME's
  30 abstention questions.

### Step B: `tuning-ids.json` is not recoverable

`artifacts/pledgemem-bench/results/locomo-plus/branch-only-80/analyze.py:44` loads `tuning-ids.json`. I searched
the repository and its full git history, `~/Developer`, the home directory, Spotlight, `/Volumes` and Nowledge Mem
without finding it. The upstream run directories it compared against (`locomo-plus-401-v41`,
`locomo-plus-401-ds-gemini`) are absent too.

The archived abduction prompt and `SELECTION` contract were therefore tuned on an **unrecovered subset of the 321
non-heldout questions**. Any run on those 321 must call them *port-unseen*, not *pristine-unseen*, and its
pre-registration must say so. This run never reached P3, so the issue did not come up here.

### Step C: LoCoMo-Plus faithful 12-lane window + HyDE/keywords abduction (staged gates)

[`plus_v2_faithful_hyde_report.json`](plus_v2_faithful_hyde_report.json). Parts ported verbatim from
`branch-only-80-thinking/lab/`:

- `evidence_window()`: 12 lanes (an FTS5-porter BM25 lane and a dense lane per hypothesis, depth 48,
  session-diversified), `zip_longest`, a 600-char per-turn cap, an 8,192 B compact-JSON cap, and no ±1
  neighbours
- the `SELECTION` contract and the `selections()` validator
- the selector view and request (no current date)
- the branch-only main-reader prompt

| Gate | Measured on `heldout-80` | Threshold | Outcome | USD |
| :--- | :--- | :--- | :--- | ---: |
| P0: 480 archived DeepSeek queries embedded with 3-small | cue in window **71/80** (BM25 lanes alone 54, dense alone 69) | sets P1 gate = 60 | ceiling | 0.0001 |
| P1: `gpt-4o` abduction, 6 × {keywords → BM25, past_message → dense} | cue in window **73/80** (sentence-only 71, keywords-only 66) | ≥ 60 | **PASS** | 0.29 |
| P2a: `gpt-4o` selector, verbatim `SELECTION` | cue selected **26/80**; empty `[]` 52/80 (46 with the cue in the window); 2 wrong quotes | ≥ 46 | **FAIL → STOP** | 0.42 |
| P2b: reader + official judge | not run | ≥ 44 | – | 0 |
| P3: pre-registered 321 | not run; **0 calls on the 321** | – | – | 0 |

**Diagnosis.** Retrieval is no longer the bottleneck: HyDE abduction beats the P0 ceiling set with the archived
queries. The bottleneck has moved to the selector.

- The cue's first window position has median index 1 and is in the top 5 for 55/80 cases.
- Yet `gpt-4o` selects it in only 26/73 windows that contain it (36%), against 55/66 (83%) for the archived
  DeepSeek selector (thinking = low).
- Every gpt-4o cue selection is also a DeepSeek cue selection (26 both, 29 DeepSeek only, 0 gpt-4o only).
- The verbatim contract is fail-closed ('If the link requires a missing premise, return []'), and `gpt-4o` at
  temperature 0 without a reasoning phase applies it far more strictly.
- **Not attempted:** loosening the contract, adding a reasoning field, or switching the controller. Each would be
  post hoc on `heldout-80` after seeing the gate, and needs a fresh pre-registered split.

**Disclosed port deviations:**

- The dense lane uses the cached 3-small vectors of the Step 7 contextualised turn text.
- A one-line output schema (`[{index, quote}]`) was added to the selector input after a one-case smoke test, in
  which gpt-4o keyed the quote as `text` and the archived validator rejected it. That smoke call ($0.006) is
  included in the spend.

## Addendum v3: LoCoMo-Plus Reasoning-First CoT selector (STOP at P2b-cot)

Report: [`plus_v2_cot_pilot_report.json`](plus_v2_cot_pilot_report.json). Scripts:
[`scripts/plus_v2/cot_selector.py`](scripts/plus_v2/cot_selector.py) and
[`scripts/plus_v2/run_cot.py`](scripts/plus_v2/run_cot.py). This addendum reuses the cached P1 `heldout-80`
12-lane 8 kB windows, which are re-derived at $0 and checked identical. Only the selector changes: the bare
`SELECTION` array is replaced by a JSON object
`{implicit_hypothesis, candidate_review[{index, link}], selected_indices}`. The selector returns 1–2 indices
and may return `[]` only when no excerpt has any plausible implicit link (`gpt-4o-2024-08-06`, JSON mode,
`max_tokens` 450). The reader, judge and E2 fallback are unchanged. `heldout-80` is **dev data** for this
prompt, which was written after seeing the bare P2a failure. A fresh ledger enforced a $9.00 cap.

| Gate | Measured on `heldout-80` | Threshold | Outcome | USD |
| :--- | :--- | :--- | :--- | ---: |
| P2a-cot: reasoning-first selector | cue selected **57/80** (cue first 54; 0 empty, 0 invalid; 73/80 picked two quotes); causal 16, state 16, goal 15, value 10 | ≥ 50 | **PASS** (no refinement used) | 0.55 |
| P2b-cot: clean reader + official `gpt-4o` Cognitive judge | **40/80** (50.0%, Wilson [39.3, 60.7]); causal 14, state 11, goal 7, value 8; 0 fallbacks; replies mean 37.7 words, max 55, 0 > 60 (Step 7 E2: mean 30.9) | ≥ 44 (because cue selected ≥ 54) | **FAIL → STOP** | 0.23 |
| P3: pre-registered 321 | not run; no pre-registration written; **0 calls on the 321** | – | – | 0 |

**Diagnosis.** The reasoning phase fixes selection: the cue is selected 57/80, up from 26/80. The bottleneck
has moved to the reader.

- The clean reader turns only 39 of the 57 cue-selected cases into correct replies (68%). The archived DeepSeek
  Branch got 52/55 when the cue was its one selected quote.
- With the cue as the first quote, two-quote selections score 33/47 and one-quote selections 5/7. When the
  cue was not selected, the reader scores 1/23.
- The second quote is usually a distractor that competes with the cue in the reply. Goal cases lose the most:
  8 of the 18 wrong answers with the cue selected are goal cases.
- On `heldout-80` this run scores 40/80 against Step 7 E2 `gpt-4o` 30/80 (paired exact McNemar 18 vs 8,
  p = 0.076). This is a dev-set comparison, not a result.
- **Not attempted:** forcing a single quote, or changing the reader prompt. Each would be post hoc after the
  P2b-cot gate on dev data, and needs a fresh dev gate followed by a pre-registered 321 run.

## Addendum v4: LoCoMo-Plus 1-quote link-aware CoT reader (STOP at P2b-v2)

Report: [`plus_v2_final_pilot_report.json`](plus_v2_final_pilot_report.json). Scripts:
[`scripts/plus_v2/cot_reader.py`](scripts/plus_v2/cot_reader.py) and
[`scripts/plus_v2/run_final.py`](scripts/plus_v2/run_final.py). P1 windows and P2a-cot v1 selections on
`heldout-80` are reused from cache unchanged ($0; windows checked identical). Only the reader changes
(`gpt-4o-2024-08-06`, JSON mode, `max_tokens` 220). It gets only the top-1 selected record
(`selected_indices[:1]`) plus the selector's `implicit_hypothesis` and its `candidate_review` link for that
record, and returns `{connection, reply}`. Only `reply` goes to the official `gpt-4o` Cognitive judge. A fresh
ledger enforced an $8.00 cap. `heldout-80` is dev data for this reader as well.

| Gate | Measured on `heldout-80` | Threshold | Outcome | USD |
| :--- | :--- | :--- | :--- | ---: |
| P2b-v2: 1-quote CoT reader + official judge | **38/80** (47.5%, Wilson [36.9, 58.3]); causal 9, state 11, goal 10, value 8; top-1 cue hits 37/54 (68.5%); 0 fallbacks, 0 reader/judge parse failures; replies mean 33.3 words, max 46, 0 > 60 (Step 7 E2: mean 30.9) | ≥ 48, or ≥ 46 with ≥ 80% on top-1 cue hits | **FAIL → STOP** | 0.26 |
| P3: pre-registered 321 | not run; no pre-registration written; **0 calls on the 321** | – | – | 0 |

**Diagnosis.** Second-quote dilution was not the bottleneck.

- On the 54 cases whose top-1 quote is the cue, the 1-quote reader scores 37 against 38 for the 2-quote plain
  reader (32 both, 5 new-only, 6 old-only). Over all 80 the two readers are 38 vs 40 (McNemar 6 vs 8, p = 0.79).
- A 1-quote reader can only score where the top-1 quote is the cue, so the 48/80 gate needed 47 of those 54.
- In the judge rationales inspected (cases 43, 46, 47, 52, 53, 140), the reply mentions the memory vaguely or
  a nearby consequence ("what happened on the metro", "stopping caffeine"). The judge rules that it does not
  link to the cue's specific detail. The limit is how specific the reply is, not which quote it gets.
- Against Step 7 E2 `gpt-4o` on `heldout-80`: 38 vs 30 (McNemar 16 vs 8, p = 0.15). This is a dev-set
  comparison, not a result.
- **Not attempted:** prompting the reader to name the cue's concrete detail. That would be post hoc after a
  failed gate on dev data, so it needs fresh dev data and a new pre-registration.

## Addendum v5: LoCoMo-Plus Concrete-Detail reader on a fresh `dev40` (STOP at the dev40 Go gate)

Report: [`plus_v2_sota_dev40_report.json`](plus_v2_sota_dev40_report.json). Split:
[`plus_sota_split.json`](plus_sota_split.json). Scripts:
[`scripts/plus_v2/concrete_reader.py`](scripts/plus_v2/concrete_reader.py) and
[`scripts/plus_v2/run_sota.py`](scripts/plus_v2/run_sota.py).

- **Split ($0).** The 321 port-unseen ids were split once with `random.Random(20261130)`: 10 per
  `relation_type` into a fresh `dev40`, and the remaining 281 into a sealed `test281` (causal 71, state 70, goal 70,
  value 70). A code-level seal rejected any chat call keyed to a `test281` id before a committed pre-registration.
- **Pipeline.** P1 abduction, the 12-lane 8 kB window and the P2a-cot v1 selector are byte-identical to HEAD
  (checked before the run). Only the reader is new (`gpt-4o-2024-08-06`, JSON mode, `max_tokens` 220). It gets the
  top-1 selected record plus the selector's hypothesis and link, and returns `{concrete_detail, reply}`. It must
  explicitly name the concrete past detail, write 2–3 sentences of at most 60 words, and use only that memory. Only
  `reply` is judged by the official `gpt-4o` Cognitive judge. A fresh ledger enforced a $7.50 cap.

| Gate | Measured on `dev40` | Threshold | Outcome | USD |
| :--- | :--- | :--- | :--- | ---: |
| dev40 Go gate | **22/40** (55.0%, Wilson [39.8, 69.3]); causal 7, state 8, goal 4, value 3; top-1 cue hits **22/28 (78.6%)**; 0/12 correct when the top-1 quote is not the cue; 0 fallbacks, 0 reader/judge parse failures; replies mean 43.1 words, max 54, 0 > 60 | ≥ 23/40 AND ≥ 78% on top-1 cue hits AND 0 > 60 words AND mean ≤ 45 | **FAIL (by one question) → STOP** | 0.55 |
| Pre-registered `test281` | not run; `preregistration_plus281.json` not written; **0 calls on `test281`** | – | – | 0 |

**Diagnosis.**

- Naming the concrete detail fixed most of the conversion problem. On top-1 cue hits, accuracy rose to 78.6% on
  fresh data (heldout-80: 68.5% for the 1-quote CoT reader). Replies stayed natural on spot checks, with no
  lists of memories.
- Selection is now the bottleneck. The cue was in the window in 38/40 cases but ranked first in only 28/40. For
  `value` it was selected only 4/10, giving 3/10 correct. A 1-quote reader cannot score when the top-1 quote is
  wrong (0/12).
- Remaining reader misses (for example cases 39, 94, 209, 262) name a detail from the quote but tie it to the
  wrong consequence. The judge then rules that the reply does not relate to the cue's point.
- Against Step 7 E2 `gpt-4o` on the same 40: 22 vs 11 (McNemar 15 vs 4, exact p = 0.019). This is a dev-set
  comparison, not a result.
- The contract also had a STOP rule at < 22/40, so 22 falls in a band neither rule covers. The pre-stated Go gate
  (≥ 23) was not relaxed after seeing the result.

## Addendum v6: pre-registered LoCoMo-Plus `test281` run + homogeneous `full-401` (disclosed dev40 override)

Pre-registration: [`preregistration_plus281.json`](preregistration_plus281.json), committed in `fb4e0332` before
any `test281` API call. Report: [`plus_v2_sota_401_report.json`](plus_v2_sota_401_report.json). Script:
[`scripts/plus_v2/run_sota.py`](scripts/plus_v2/run_sota.py) (`prereg --override-dev40-boundary`, then
`p3 --confirm-prereg`, then `report`).

- **Disclosed override.** dev40 missed the ≥ 23/40 Go gate by one question (22/40). Every other check passed:
  top-1 cue hits 22/28 = 78.6% (≥ 78%), 0 replies > 60 words, mean 43.1 words; dev40 vs Step 7 E2 was 22 vs 11
  (McNemar p = 0.019). The user explicitly authorized going to `test281` before any `test281` call, and the
  pre-registration records this as `dev40_override`. No pipeline component changed after dev40: `run_sota.py` only
  gained the override flag, the split-file hash and a fresh `$6.00` ledger. All frozen-code, split and shared-lib
  hashes were checked against the committed pre-registration before the run and match in the report.
- **Run once.** The full pipeline (P1 abduction → 12-lane 8 kB window → P2a-cot v1 selector → Concrete-Detail
  1-quote reader → official `gpt-4o-2024-08-06` Cognitive judge) ran once on all 281 `test281` questions. The
  same frozen reader and judge also ran on the cached `heldout-80` P2a-cot selections, so all 401 questions share
  one frozen pipeline. 0 error rows, 0 fallbacks, 0 selector/reader/judge parse failures. Only
  `gpt-4o-2024-08-06` and `text-embedding-3-small` were seen in the ledger (1,311 calls, **$4.16** of a $6.00
  cap; $4.71 including dev40).

| Slice | Correct | Acc. (Wilson 95%) | causal / state / goal / value | z vs 45.7% (p one-sided / two-sided) | z vs 41.9% (p one-sided) | McNemar vs Step 7 E2 `gpt-4o` |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **`test281` (primary)** | **155/281** | **55.2%** [49.3, 60.9] | 46/71, 38/70, 32/70, 39/70 | 2.45 (0.0072 / 0.014) | 3.42 (3.2×10⁻⁴) | 79 vs 31, p = 5.3×10⁻⁶ (E2 107/281) |
| `port-unseen-321` (dev40 + test281) | 177/321 | 55.1% [49.7, 60.5] | 53/81, 46/80, 36/80, 42/80 | 2.54 (0.0056 / 0.011) | 3.54 (2.0×10⁻⁴) | 94 vs 35, p = 2.0×10⁻⁷ (E2 118/321) |
| `full-401` (homogeneous) | 216/401 | 53.9% [49.0, 58.7] | 62/101, 60/100, 44/100, 50/100 | 2.33 (0.0099 / 0.020) | 3.39 (3.5×10⁻⁴) | 112 vs 44, p = 5.0×10⁻⁸ (E2 148/401) |
| `dev40` (dev) | 22/40 | 55.0% [39.8, 69.3] | 7, 8, 4, 3 | 1.13 (0.13 / 0.26) | 1.60 (0.055) | 15 vs 4, p = 0.019 |
| `heldout-80` (dev) | 39/80 | 48.8% [38.1, 59.5] | 9, 14, 8, 8 | 0.51 (0.31 / 0.61) | 1.13 (0.13) | 18 vs 9, p = 0.12 |

| Slice | Cue in window | Top-1 = cue | Correct on top-1 cue hits | Correct when top-1 is not the cue | Reply words (mean / median / max / > 60) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `test281` | 263/281 | 204/281 | 152/204 = 74.5% [68.1, 80.0] | 3/77 | 43.9 / 44 / 55 / 0 |
| `full-401` | 374/401 | 286/401 | 212/286 = 74.1% [68.8, 78.9] | 4/115 | 43.9 / 44 / 55 / 0 |

**Reading the result.**

- The primary endpoint passes: 55.2% on `test281` is above the ACL'26 best published 45.7% (one-sided
  p = 0.0072) and above Step 7 E2 `gpt-4o` on the same 281 questions (38.1%; paired p = 5.3×10⁻⁶).
- The z-tests against 45.7% and 41.9% are **unpaired** comparisons with published numbers from a different
  harness (Tier 3 context). Only the McNemar test against Step 7 E2 is paired on identical questions and judge.
- `test281` is **port-unseen**, not pristine: `tuning-ids.json` is unrecoverable, so some of these ids may have been
  in the archived prompt's tuning subset. They had 0 prior calls under this v2 pipeline and were never used to
  tune the selector or reader.
- `full-401` pools 120 dev questions (`heldout-80`, `dev40`) with `test281`; the pre-registered primary endpoint
  is `test281` alone. `heldout-80` is the weakest slice (48.8%).
- Top-1 selection is still the bottleneck: when the top-1 quote is not the cue, the reader is almost always wrong
  (3/77 on `test281`). `goal` is the weakest category (32/70).

## Addendum v7: F1 Feynman-vs-Dense pilot (retrieval-only, KILL at F1)

Question: can BM25 over write-time LLM "Feynman index cards" replace the dense `text-embedding-3-small` lanes?
Freeze (writer prompt, tag vocabulary, arms, gates): [`feynman_f1_freeze.json`](feynman_f1_freeze.json), committed
in `9f2d4368` before any paid call. Report: [`feynman_vs_dense_pilot_report.json`](feynman_vs_dense_pilot_report.json).
Scripts: [`scripts/feynman_pilot/`](scripts/feynman_pilot/) (`f1_cards.py --split f1`, then `f1_eval.py`, which runs
offline at $0).

- **Change one thing.** `gpt-4o-mini-2024-07-18` (temperature 0, JSON mode) wrote cards once per session for the
  272 background sessions and the 120 `heldout-80` + `dev40` cue sessions. It never sees later sessions or any
  trigger. Every card quotes an exact substring of its turn, checked mechanically: 1,623 of 1,659 cards passed
  (97.8%; all 36 rejects were non-substring quotes). Card text is **index-only**: the window still packs verbatim
  turns with the frozen 12-lane / 600-char / 8,192 B pipeline and the cached gpt-4o P1 queries.
- **Cost.** **$0.194** of the $2.00 hard cap (520 calls, `gpt-4o-mini-2024-07-18` only; ledger
  `runs/feynman-pilot/openai_spend_ledger.jsonl`).

| `heldout-80` arm (lanes per hypothesis) | Cue in window | Top-1 / top-5 | causal / state / goal / value | `dev40` |
| :--- | ---: | :--- | :--- | ---: |
| 1. BM25(turn; kw) + BM25(turn; past_message), 0 embeddings | 43/80 | 14 / 31 | 10, 9, 14, 10 | 27/40 |
| 2. BM25(turn; kw) + dense(past_message), frozen split | 73/80 | 16 / 55 | 18, 19, 19, 17 | 38/40 |
| Dense only, 6 lanes | 76/80 | 35 / 63 | 18, 19, 20, 19 | 39/40 |
| **3. BM25(turn; kw) + BM25(card; past_message), 0 embeddings** | **55/80** | 13 / 36 | 14, 11, 19, 11 | 35/40 |
| 3b. as 3 + closed-vocabulary tags on both sides | 58/80 | 13 / 36 | 14, 14, 19, 11 | 37/40 |
| **4. BM25(turn + card; kw) + dense(past_message)** | **76/80** | 19 / 55 | 20, 19, 19, 18 | 38/40 |

- **Substitution KILL.** Arms 3 and 3b are both ≤ 60/80. Arm 3 vs Arm 2: 0 cues gained, 18 lost (McNemar
  p < 10⁻⁴). Cards are better than nothing (Arm 3 vs Arm 1: +12, p = 0.0005) but do not replace the dense lane.
- **Complement not GO.** Arm 4 reaches 76/80 (+3 vs Arm 2, p = 0.25) but cue top-5 stays at 55 (gate: ≥ 75 and
  ≥ 60). This only matches dense-only (76/80). Per the frozen gates: **STOP at F1**. No `test281` cards, no F2.
- **Archived DeepSeek queries** (480, $0): Arm 1 = 54, Arm 2 = 71, Arm 3 = 62, Arm 4 = 71.
- **LoCoMo** (all gold evidence within 8 kB, Cat 1–4, $0): BM25 79.3%, BM25 + dense 82.5%, BM25 + cards 62.3%, BM25
  with cards + dense 83.0%. The card-substitution spend gate (≥ 82.5% and Cat 1 ≥ 46%) fails. About 75% of turns
  carry no card, so the card ranking is mostly ties.
- **Disclosures.** `heldout-80` is a reused dev set, so these numbers are exploratory. The leak check **fails** on
  card rate: 71% of cue turns vs 25% of background turns got a card (ratio 2.86 > 1.5), with card length matched.
  This favours the card arms, so the KILL is conservative. Fable's verbatim writer prompt lists `goal` and `value`
  as durable information types. Full list in the report.

## Comparability tiers

1. **Tier 1 (official judge, pinned OpenAI reader and embeddings):** LME-S full-500 / unseen-246; LoCoMo
   Mem0-prompt calibration; LoCoMo `e2r` operating point; LoCoMo-Plus `heldout-80` pilot; LoCoMo-Plus v2
   pre-registered `test281` / homogeneous `full-401` (addendum v6).
2. **Tier 1 with a non-OpenAI component:** LoCoMo dev5 `t1ar` (qwen3 embeddings + deepseek decompositions).
3. **Published numbers** (EverMemOS, Mem0, ACL'26 LoCoMo-Plus): unpaired context only; their harnesses differ.

## Measured spend

| Phase | USD |
| :--- | ---: |
| Phase 0, pin probe | 0.0001 |
| Phase 1a, LoCoMo-Plus `heldout-80` (4 arms + judge) | 3.66 |
| Phase 1b, LME `seen-254` (v1 + v2 × 2 arms, selective Branch) | 14.07 |
| Phase 1c, LoCoMo dev5 (Mem0 calibration, `e2r`, `t1ar`) | 5.39 |
| Phase 3, LME unseen-246 (frozen, once) | 3.14 |
| Phase 4, LoCoMo other 5 conversations (Mem0 calibration, `e2r`) | 4.48 |
| **Total** | **30.74** of a $38.00 cap |

The Mem0 full-context calibration sent a per-conversation `prompt_cache_key`, but the measured cache-hit rate
was 0%. That arm cost $3.71 on dev5 alone. Rate-limited (HTTP 429) rows were refilled at lower concurrency; every
final prediction file is complete, with 0 error rows.

## Caveats

- **unseen-246 is a second-use holdout.** These questions were used once before for the Opt A′ vs E2 blind test
  (`../official-parity/`). They were never used to tune the reader, the template or K, but they are not
  pristine.
- **The abstention guardrail is measured only on dev data.** All 30 `_abs` questions are in `seen-254`, where the
  v2 template was revised, so 26/30 is not a held-out estimate. The same applies to the `seen-254` share of
  SSA (16/16).
- The LME gain combines two levers: the reader alone (`v2/e2r` vs Step 4 E2 on seen: 207 vs 195) and packing
  (`optav2r` vs `v2/e2r`: 217 vs 207). Preference (10/30) remains weak.
- LoCoMo-Plus Branch is a port, not the archived system, and its search backend differs (see the diagnosis).
  The archived 66.25% is not reproduced here.

## Reproduction

```bash
cd runs/sota-push   # scripts are copied verbatim under experiments/tier1-sota/scripts/
../.venv/bin/python run_plus.py --split heldout80 --arms e2r,br4o,brmini   # Phase 1a
../.venv/bin/python p1a_plain_cell.py                                       # Branch + Step 7 plain reader cell
../.venv/bin/python run_lme.py --split seen254 --arms e2r,optav2r
../.venv/bin/python run_lme.py --split unseen246 --arms optav2r --confirm-frozen
../.venv/bin/python run_locomo.py --convs dev5 --arms mem0fc,e2r,t1ar
../.venv/bin/python run_locomo.py --convs all10 --arms e2r,mem0fc
../.venv/bin/python make_reports.py   # $0, rebuilds the four JSON reports
```

The SHA-256 values of the six frozen LME modules in `scripts/` match `freeze_lme.json`.
