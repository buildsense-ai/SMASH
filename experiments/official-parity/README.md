# Official OpenAI Parity + Pre-Registered Opt A′ Blind Test

Post-manuscript follow-up experiments that (a) re-measure the LoCoMo conversational-QA arms under the
**pinned official OpenAI snapshots** (`gpt-4o-mini-2024-07-18` reader + judge, Mem0/LoCoMo J-protocol) and
(b) run a **pre-registered blind test** of Opt A′ (byte-aware packing) against frozen E2 M-layer hybrid
retrieval on LongMemEval-S, judged by the official ICLR 2025 protocol with `gpt-4o-2024-08-06`.

> All frozen paper evidence under `artifacts/` and `PROVENANCE.json` remains untouched.
> Working data (resumable JSONL caches, prediction/grade rows, spend ledger) lives in `runs/official-parity/`;
> this directory holds the final reports and the exact scripts that produced them.

## Pre-registration

[`preregistration.json`](preregistration.json) was committed in `bc1cf49b` **before any API call on any unseen
LongMemEval-S question**. It pins:

- the frozen Opt A′ config (`mode=opta`, `trunc_bytes=200`, `hit_cap=0`, budget 16,384 B, `neighbor_radius=1`)
  and the SHA-256 of the packing module (`scripts/opta_packer.py`, hash `5a0cfbd1…`);
- the exact disjoint ID split: **246 unseen / 254 seen** of LongMemEval-S
  (scan rule: IDs appearing in `PROVENANCE.json`, `artifacts/**` or `runs/**` are *seen*, excluding
  `artifacts/icml-abc/**` dataset manifests and `runs/longmemeval-data/**` dataset definitions;
  unseen breakdown: MS+TR n=123, SSA n=40, 0 abstention `_abs`);
- primary endpoint: **unseen MS+TR paired exact McNemar (Opt A′ vs E2)** under the `catsco/deepseek-flash`
  primary reader; guardrail: **unseen SSA net loss ≤ 2**; secondary: full-500 `gpt-4o-2024-08-06`
  comparison rows with unseen/seen split.

## Measured OpenAI spend (hard cap $32)

| Stage | USD | Notes |
| :--- | ---: | :--- |
| Step 1 — LoCoMo `gpt-4o-mini` generation (3 arms × 1,986 Q) | $6.83 | full-context arm: 64.3M prompt tokens, **98.1% cache-hit** (63.1M cached) thanks to per-conversation `prompt_cache_key`; full-context cost $4.94 of this |
| Step 2 — unified `gpt-4o-mini` judge (8 systems × 1,540) | $0.88 | 0 parse failures |
| Step 3a — `text-embedding-3-small` for 500 haystacks (≈247k turns, 82.1M tokens) | $1.64 | head+tail truncation for >7.5k-token turns |
| Step 4 — LME-S 500×2 arms: `gpt-4o` reader + judge | $10.26 | deepseek reader costs $0 OpenAI |
| **Total** | **$19.62** | cap $32 never hit; exact per-call ledger: `runs/official-parity/openai_spend_ledger.jsonl` |

Non-OpenAI models (`catsco/deepseek-flash`, `reasoning_effort=low`) are not OpenAI spend.
Model pinning was enforced on every call: the response `model` field must end with the pinned snapshot id
(`gpt-4o-mini-2024-07-18`, `gpt-4o-2024-08-06`, `text-embedding-3-small`); zero substitutions occurred.
`system_fingerprint` was recorded per row (`fp_2de068f8aa` for gpt-4o-mini rows).

---

## 1. LoCoMo — official parity (Cat 1–4, n = 1,540; judge = `gpt-4o-mini-2024-07-18`, Mem0 J-protocol)

Report: [`locomo_official_parity_report.json`](locomo_official_parity_report.json).

| System | Reader | Budget | J-acc (gpt-4o-mini judge) | 95% Wilson CI | Cat1 | Cat2 | Cat3 | Cat4 |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `ds_cellD_full_context` | deepseek-flash | full conv | **90.00%** | [88.4, 91.4] | — | — | — | — |
| `ds_cellB` (gold sessions, oracle) | deepseek-flash | session | 89.29% | [87.6, 90.7] | — | — | — | — |
| `ds_t1a_16k` | deepseek-flash | 16 kB | 89.03% | [87.4, 90.5] | — | — | — | — |
| `ds_e2_8k` | deepseek-flash | 8 kB | 88.25% | [86.5, 89.8] | — | — | — | — |
| `flat_rag_8k` | deepseek-flash | 8 kB | 82.01% | [80.0, 83.9] | — | — | — | — |
| `gpt4omini_e2_8k` | **gpt-4o-mini** | 8 kB | 82.34% | [80.4, 84.2] | 75.9% | 77.0% | 37.5% | 91.7% |
| `gpt4omini_e2_16k` | **gpt-4o-mini** | 16 kB | 81.75% | [79.8, 83.6] | 79.1% | 72.0% | 40.6% | 91.1% |
| `gpt4omini_full_context` | **gpt-4o-mini** | full conv | **60.84%** | [58.4, 63.3] | 54.6% | 35.2% | 20.8% | 77.3% |

Key findings:

- **Reader parity confirmed in one direction, inverted in the other.** With the same frozen E2 8 kB
  retrieval, deepseek-flash (88.25%) beats gpt-4o-mini (82.34%) by +5.9 pp (paired exact McNemar
  p = 8.0×10⁻¹²). E2 retrieval ≥ published "full context" behavior only holds **with the deepseek reader**.
- **gpt-4o-mini full-context is far below its retrieval arms** (60.8% vs ~82%, McNemar p ≈ 10⁻⁶⁴): the
  ~110 kB verbatim conversation overloads this reader class. Our matched full-context ceiling
  (`ds_cellD`, 90.0%) is a deepseek-reader measurement, not an OpenAI one — an important honesty boundary.
- **Judge agreement**: Cohen's κ between gpt-4o-mini and qwen3.8-max on the deepseek arms is
  **0.85–0.88** (substantial-to-strong agreement); judge choice does not reorder systems.
- The pure budget effect (8 kB → 16 kB) is not significant under the gpt-4o-mini reader
  (McNemar p = 0.49).

### LoCoMo Cat 5 adversarial abstention (kept strictly separate from Cat 1–4)

| System | Reader | Cat 5 acc (n = 446) |
| :--- | :--- | ---: |
| T1-A 16 kB baseline (Step 0) | deepseek-flash | 69.51% [65.1, 73.6] |
| E2 8 kB | gpt-4o-mini | 57.62% |
| E2 16 kB | gpt-4o-mini | 59.87% |
| full context | gpt-4o-mini | 38.12% |
| `flat_rag_8k` (reference, prior work) | deepseek-flash | 89.24% |

gpt-4o-mini hallucinates plausible answers on adversarial questions instead of abstaining; the
deepseek-flash reader with the verbatim "No information available." prompt is substantially more disciplined.
This is a reader-property result, not a retrieval result.

## 2. LongMemEval-S — pre-registered blind test (500 Q, 16 kB)

Report: [`lme_official_500_report.json`](lme_official_500_report.json); freeze dev record:
[`opta_freeze.json`](opta_freeze.json); offline recall audit: [`opta_recall_audit.json`](opta_recall_audit.json).

**Primary endpoint (unseen MS+TR, n = 123, deepseek reader)**: Opt A′ **81.30%** vs E2 **76.42%**;
paired exact McNemar first_only = 8, second_only = 2, **p = 0.109** — positive direction, not significant at n = 123.

**Guardrail (unseen SSA, n = 40): FAILED.** Net loss 4 > 2 (E2 40/40 = 100%, Opt A′ 36/40 = 90%).
Post-hoc diagnosis of the 4 lost questions: the gold assistant turn was delivered in all 4 cases, but it
arrived as a **±1 neighbor of another hit** rather than as a ranked hit itself, so byte-aware packing
truncated it — exactly the failure mode the hit/neighbor distinction was supposed to avoid, because
long assistant answers are often retrieval-relevant yet outranked by shorter hits. The pre-registration
is sealed: no redesign or re-run after exposure.

| Population | Reader | E2 16 kB | Opt A′ 16 kB |
| :--- | :--- | ---: | ---: |
| **Unseen (n = 246)** | deepseek-flash | 83.74% | **85.77%** (McNemar p = 0.36) |
| | gpt-4o-2024-08-06 | 71.95% | **73.98%** (p = 0.51) |
| **Seen (n = 254)** | deepseek-flash | 85.04% | 87.40% |
| | gpt-4o-2024-08-06 | 76.77% | 75.98% |
| **Full 500** | deepseek-flash | 84.40% | **86.60%** (p = 0.13) |
| | gpt-4o-2024-08-06 | 74.40% | **75.00%** (p = 0.81) |

Per-category unseen detail (deepseek reader): Opt A′ lifts multi-session 72.1% → 79.4% and
temporal-reasoning 81.8% → 83.6%, preference 61.9% → 71.4%, while SSA drops 100% → 90%.
The MS/TR lift is consistent with the design goal (more, smaller pieces packed); the SSA drop is the cost.

### Comparability tiers (do not mix across tiers)

- **Tier 1 — fully comparable to published LongMemEval (ICLR 2025) rows**: only the
  `gpt-4o-2024-08-06` reader + `gpt-4o-2024-08-06` judge rows above (74.4% / 75.0% full-500), because they
  use the official judge model and prompts on the full 500-question benchmark. Vendor numbers
  (Mem0 94.4%, Mastra 94.9%, OMEGA 95.4%, Maximem 95.6%) are **self-reported with undisclosed retrieval
  budgets and write-time costs** and are cited here for context only — they must not be placed in the
  same table row as matched-condition measurements.
- **Tier 2 — within-project matched comparisons**: the deepseek-reader rows (E2 84.4% vs Opt A′ 86.6%
  full-500; 83.7% vs 85.8% unseen) measure the packing effect with $0 write-time cost. They are not
  comparable to Tier 1 rows or to any vendor table.
- **Tier 3 — vendor self-reports / leaderboards** (cited, never compared): LoCoMo leaderboard claims of
  90–93.5% use unreleased systems with unspecified judges/budgets; our Tier-1-equivalent LoCoMo rows are
  the gpt-4o-mini reader arms above (81.75–82.34% for E2 retrieval).

## 3. Reproduce

Scripts (exact copies of what ran) in [`scripts/`](scripts/):

```
scripts/parity_lib.py          # pinned-model client, USD ledger, stats
scripts/opta_packer.py         # frozen packing module (sha256 in preregistration.json)
scripts/step0_t1a_cat5.py      # T1-A Cat 5 baseline ($0)
scripts/step1_locomo_gen.py    # gpt-4o-mini LoCoMo generation, 3 arms
scripts/step2_locomo_judge.py  # unified gpt-4o-mini judge pass
scripts/step3a_lme_embed.py    # text-embedding-3-small haystack embeddings
scripts/step3b_freeze_opta.py  # dev freeze on heldout100
scripts/step3c_preregister.py  # disjoint unseen/seen split + preregistration doc
scripts/step4_lme500.py        # full-500 blind test (requires committed preregistration)
```

Working data (predictions, grades, ledger, logs): `runs/official-parity/`.
Python env: `runs/.venv` (numpy, nltk, regex). Gateway: local Magpie at `http://127.0.0.1:3425/v1`.

Repo integrity at archive time: `verify_paper_numbers.py` 52/52 PASS, `selfcheck.py` OK,
`guard_parity.py` OK, `locomo_rescore.py` OK (failures = 0).

## Caveats

1. Dev freeze used a single-pass `catsco/deepseek-flash` judge (qwen4-max is credit-blocked); the dev
   comparison is relative under a fixed judge, and the final evaluation uses the official gpt-4o judge.
2. `heldout100` contains no single-session-assistant questions, so SSA protection could not be part of
   the dev freeze metric — this gap in the dev protocol is exactly what the SSA guardrail failure exposed.
3. Judge/reader variance: gpt-4o is a stricter reader than deepseek-flash on long contexts
   (LoCoMo full-context 60.8% vs 90.0%). Cross-reader leaderboard claims are not made anywhere in this work.
