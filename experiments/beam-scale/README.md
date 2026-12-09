# `beam-scale`: Zero-Embedding Long-Horizon Scaling on `BEAM-500K` & `BEAM-1M` (`1,400` Probes)

Pre-registered multi-scale evaluation of SMASH's non-substitutive three-layer architecture ($\mathcal{M}_0 \to \mathcal{D}$ `OKF v0.2` Diary/Wiki + fail-closed closure $\mathrm{Cl}_T(S)$ computed by `beam-catslog/cmd/catslog-graph` (`stageClosure` / `QueryClosure` over Go `core/knowledge` documents; the traversal is not a `core/knowledge` API) + bounded two-level `Memory Index -> Spine` + pinned-anchor $\mathcal{M}_0$ Branch) on `Mohammadta/BEAM` **`500K`** (35 conversations × 20 probes = 700 probes, ~540K median tokens/conv) and **`1M`** (35 conversations × 20 probes = 700 probes, ~1.09M median / ~1.84M max tokens/conv).

- **Strict Model Policy**: Uses **ONLY `catsco/deepseek-flash`** (write, branch, synthesis, official judge) and **`zai/glm-5.4`** (pre-seeded 20% stratified cross-judge audit, 140 probes per scale). Zero OpenAI models and **zero external embedding API calls** (pure-stdlib word + user + morphological stem/prefix BM25 RRF).
- **Pre-registered outcome**: H1 (`catslog` > `m0_active` **and** > `m0_flat` on official score, held-out, *p* < 0.01) is **not met**: it holds vs `m0_flat` but not vs `m0_active` (held-out 500K 70.61% vs 68.85%, *p* = 0.17; 1M 71.05% vs 71.96%, −0.91 pp, *p* = 0.42, 71W/104L). H2 is **not met** on abstention (held-out 65.0% / 76.0% vs the ≥ 80% gate); its `< 5%` `budget_exceeded` clause is **not met** when a top-ranked closure that alone exceeds the budget is counted (33.9% at 500K, 11.7% at 1M; definition introduced after the fact, since the archived outcome enum had no such value; see telemetry note below). The pooled-`AMB` and 5-category tests below are **post hoc** (not in `PREREGISTRATION.md`).
- **Protocol & Pre-Registration**: [`PREREGISTRATION.md`](PREREGISTRATION.md), [`freeze.json`](freeze.json) (`dev` conv `1..10` [200 probes] frozen before locked one-pass `confirm` conv `11..35` [500 probes]).
- **Reports**: [`reports/confirm_500k.json`](reports/confirm_500k.json), [`reports/confirm_1m.json`](reports/confirm_1m.json), [`reports/glm_audit_500k.json`](reports/glm_audit_500k.json), [`reports/glm_audit_1m.json`](reports/glm_audit_1m.json), [`reports/paper_scale_summary.json`](reports/paper_scale_summary.json).

## Headline Results (`700 + 700 = 1,400` Probes)

| Scale | Arm | Write LLM | Official `BEAM` | 9-Cat (non-EO) | `AMB` All-Rubric | `GLM-5.4` 20% Audit (Official / `AMB`) |
|---|---|---|---|---|---|---|
| **`500K`** (700) | `m0_flat` (16 kB `rdpack`) | $0 | 62.20% | 66.75% | 63.38% | 61.75% / 62.35% |
| **`500K`** (700) | `m0_active` (3-round loop) | $0 | 69.72% | 74.61% | 71.35% | 72.90% / 74.01% |
| **`500K`** (700) | **`catslog` ($\mathcal{D}+\mathcal{M}_0$)** | Bounded OKF | **71.35%** | **76.98%** (*p* = 0.039) | **73.58%** (*p* = 0.034) | **75.11% / 77.28%** (97.86% agree) |
| **`1M`** (700) | `m0_flat` (16 kB `rdpack`) | $0 | 60.06% | 64.49% | 62.05% | 61.03% / 63.24% |
| **`1M`** (700) | `m0_active` (3-round loop) | $0 | 71.08% | 75.98% | 73.48% | 71.05% / 72.90% |
| **`1M`** (700) | **`catslog` ($\mathcal{D}+\mathcal{M}_0$)** | Bounded OKF | **71.16%** | **76.87%** | **75.06%** | **73.70% / 77.62%** (95.00% agree) |

- **Pooled 1,400-probe `AMB`** (*post hoc*): **74.32%** vs **72.42%** (`m0_active`, `+1.90` pp, *t* = 2.61, *p* = 0.0089) and **62.71%** (`m0_flat`, `+11.60` pp, *p* = 2.0e−39).
- **5 Structured / Longitudinal Categories** (*post hoc*; `instruction_following`, `preference_following`, `knowledge_update`, `summarization`, `contradiction_resolution`, *n* = 700): **81.30%** vs **76.87%** (`+4.44` pp, *t* = 4.49, *p* = 7.0e−6; `instruction_following` at `1M`: **93.93%** vs **81.67%**).
- **Closure Scaling Telemetry**: Up to **890 nodes / 1,384 edges** per `1M` conversation; **1,398 / 1,400** closures delivered (max `5,730` B $\le$ `6,656` B cap). The archived `budget_exceeded` count is 0 by construction: `QueryClosure` (`cmd/catslog-graph/main.go`) greedily keeps a ranked seed only if the union still fits and silently skips the rest, and its outcome enum (`delivered | partial | all_withheld | empty`) has no `budget_exceeded` value. Dropped seeds are not recorded, so no budget-refusal rate has been measured. **R5a receipt census** ($0 replay of all 1,400 ranked seed lists through `QueryClosureReceipt` in `cmd/catslog-graph/receipt.go`, which only calls the frozen `QueryClosure`; delivered closures match the archived traces on 1,400/1,400): 43.7% of top-5 seed slots (3,059/7,000) are dropped for budget, 93.5% of probes (1,309/1,400) lose at least one top-5 seed, the top-ranked seed's closure alone exceeds the budget in 22.8% of probes (237/700 = 33.9% at 500K, 82/700 = 11.7% at 1M; the 2 legacy `empty` closures at 500K are among these), and the mean closure grows from 9.0 to 72.2 nodes without a budget. Reproduce with `python3 experiments/beam-scale/closure_receipts.py`; summary in [`reports/closure_receipts.json`](reports/closure_receipts.json).

## Reproduce

```bash
# 1. Offline unit tests (0 API calls)
python3 -I -m unittest discover -s experiments/beam-scale -v

# 2. Freeze check, dev/confirm runs, GLM-5.4 audit, and deterministic summary
python3 -I experiments/beam-scale/beam_scale.py confirm 500k
python3 -I experiments/beam-scale/beam_scale.py confirm 1m
python3 -I experiments/beam-scale/beam_scale.py glm_audit
python3 -I experiments/beam-scale/make_summary.py
```
