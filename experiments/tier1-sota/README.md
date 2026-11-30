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

## Comparability tiers

1. **Tier 1 (official judge, pinned OpenAI reader and embeddings):** LME-S full-500 / unseen-246; LoCoMo
   Mem0-prompt calibration; LoCoMo `e2r` operating point; LoCoMo-Plus `heldout-80` pilot.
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
