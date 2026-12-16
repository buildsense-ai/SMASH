# AppWorld Stage 2 Confirmation (`Test-Challenge` 417 + `Test-Normal` 168 = 585 Tasks)

Frozen-protocol full-benchmark evaluation of **`$0`-write `SMASH-Exec`** (`§4.2`, Table 4, and `§4.5` replicate noise floor) on the official **AppWorld** benchmark (`appworld==0.1.3.post1` `simplified_react_code_agent`, 50-step cap, 457 APIs, `DeepSeek-V4.1-Flash` at `T=0`, `reasoning_effort=low`, `drop_reasoning_content=True`).

Builds on the mechanical $\mathcal{M}_0 + \mathcal{E}$ execution-hypergraph indexer and Stage 1 pilot in [`../appworld-stage1/`](../appworld-stage1/README.md). All online arms stream over the identical 6-round zero-ground-truth task schedule recorded in [`../appworld-stage1/reports/stage2_prereg.json`](../appworld-stage1/reports/stage2_prereg.json) (archived with its two bugfix amendments).

## Headline Results (`Test-Challenge` 417 + `Test-Normal` 168)

| Arm (`DeepSeek-V4.1-Flash`) | Write Cost | `Test-Challenge` (417) TGC / SGC | `Test-Normal` (168) TGC / SGC | All 585 TGC | Paired TC vs. `No-Mem rep1` |
|---|---:|---:|---:|---:|---|
| `No-Mem (rep1)` | `$0.00` | 83.7% / 69.1% | 91.1% / 83.9% | 85.81% | Reference |
| `No-Mem (rep2, noise floor)` | `$0.00` | 84.2% / 69.8% | 89.3% / 80.4% | 85.64% | `+0.48 pp` (28W/26L, *p* = 0.89) |
| `BM25 + dense online` | `$0.02` | 84.2% / 69.8% | 89.3% / 80.4% | 85.64% | `+0.48 pp` (vs. SMASH-Exec *p*\_Holm = 0.015) |
| `WikiTrace-style online` | `$0.58` | 82.2% / 68.3% | **94.6% / 89.3%** | 85.81% | `−1.44 pp` (vs. SMASH-Exec *p*\_Holm = 0.00073) |
| **`SMASH-Exec` (1-hop $F_{\mathcal{E}}$)** | **`$0.00`** | **89.5% / 80.6%** | 92.3% / 87.5% | **90.26%** | **`+5.76 / +11.51 pp`** (37W/13L, **McNemar *p* = 0.00094**; `+5.28 pp` vs. `rep2`, *p* = 0.0021) |

- **Honest post hoc attribution**: 16 of the 37 `Test-Challenge` wins fix `completion_convention` output formatting (`answer-mismatch` `21 → 4`); on execution/state errors alone, `SMASH-Exec` leads `No-Mem` by `21W / 12L` (*p* = 0.16). Full backward $\mathcal{E}$ traversal with `< 400 B` contrastive branch notes on multi-API pitfalls is evaluated in [`../compacted-hypergraph/`](../compacted-hypergraph/README.md) (`AppWorld-24`: `14/24 → 20/24`, pitfalls `2/12 → 10/12`, *p* = 0.0215).

## Cross-Model-Family Replication (`GLM-5.3-Flash`, `Test-Challenge` Rounds 0–1: 139 Tasks / 46 Complete Scenarios)

| Model Family (`GEN`) | Arm | Write Cost | `TC-139` TGC (`139` tasks) | `TC-139` SGC (`46` scenarios) | Paired Gain vs. Same-Backbone `No-Mem` |
|---|---|---:|---:|---:|---|
| `GLM-5.3-Flash` (`effort=max`, 8192) | `No-Mem` | `$0.00` | 82.01% (`114/139`) | 60.87% (`28/46`) | Reference (`answer-mismatch`: 14) |
| **`GLM-5.3-Flash` (`effort=max`, 8192)** | **`SMASH-Exec` (app-scoped)** | **`$0.00`** | **92.81% (`129/139`)** | **82.61% (`38/46`)** | **`+10.80 / +21.74 pp`** (19W/4L tasks **McNemar *p* = 0.0026**; 12W/2L sc. *p* = 0.0129; `answer-mismatch` `14 → 0`) |
| `DeepSeek-V4.1-Flash` (same 139t/46s slice) | `No-Mem` → **`SMASH-Exec`** | `$0.00` | 80.58% → **91.37%** | 65.22% → **89.13%** | **`+10.79 / +23.91 pp`** (16W/1L tasks, *p* = 0.00028; 12W/1L sc., *p* = 0.0034) |

## Files

| File | Role |
|---|---|
| `prereg.py` | Protocol hash freezer producing `stage2_prereg*.json` manifests prior to test-split execution |
| `s2env.py`, `arms2.py`, `cc21.py` | Environment bindings, 6-round online streaming memory arms (`nomem`, `bm25`, `wikitrace`, `smash_exec`), and `completion_convention` transition extractor |
| `pipeline.py`, `run2.py`, `dryrun2.py` | Multi-round execution driver, official AppWorld evaluator wrapper, and `$0` dry-run harness check |
| `analyze2.py` | Statistical analyzer computing TGC/SGC, exact McNemar & Holm-adjusted *p*-values, `rep2` drift, and attribution |
| `run_glm_cross_family.py`, `test_glm_cross_family.py` | Isolated `zai/glm-5.3-flash` cross-model-family driver (`GlmPledgeMemV21` app-scoped `official_pass` diary gate + reactive `4xx` triggers, zero edits to frozen files) and `$0` offline unit suite |
| [`reports/glm_tc139_cross_family_summary.json`](reports/glm_tc139_cross_family_summary.json) | Sanitized 139-task / 46-scenario `GLM-5.3-Flash` vs. `DeepSeek-V4.1-Flash` cross-family paired summary & forensic comparison |
| [`reports/per_item_grades.json`](reports/per_item_grades.json) | Sanitized per-task pass/fail grades across all arms (`Test-Challenge` 417, `Test-Normal` 168, and `test_challenge_glm_139` 139), verified by `verify_per_item_recompute.py` |
| [`../appworld-stage1/reports/stage2_prereg.json`](../appworld-stage1/reports/stage2_prereg.json), [`stage2_prereg_amendment1.json`](../appworld-stage1/reports/stage2_prereg_amendment1.json), [`stage2_prereg_amendment2.json`](../appworld-stage1/reports/stage2_prereg_amendment2.json) | Frozen-protocol SHA-256 manifest and bugfix amendments verified by `run2.py` (`check_prereg`) |
| [`../appworld-stage1/reports/stage2_summary.json`](../appworld-stage1/reports/stage2_summary.json) | Consolidated Stage 2 summary JSON checked by `verify_v2_paper_numbers.py` |

## `$0` Offline Verification

```bash
python3 -m unittest experiments/appworld-stage2/test_glm_cross_family.py
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
python3 -I paper/reproducibility/verify_per_item_recompute.py
```
