# Write-Time Cleaning & Filtering Ablations (`LoCoMo` + `BEAM-100K`)

Documented negative-result ablations (`§4.1`, Figure 3a, Table 3) testing whether substitutive write-time LLM turn cleaning and incremental cross-session delta synthesis improve downstream QA over retaining raw logs ($\mathcal{M}_0$) intact.

See [`PREREGISTRATION.md`](PREREGISTRATION.md) for the documented hypotheses, continuation gates, and `GO / KILL` criteria (alongside `freeze.json`, `freeze_locomo.json`, `freeze_rdpack.json`; note that in public git history these protocol files and results first enter in the same commit).

## Headline Findings (Documented Negatives)

1. **Write-time chat filtering destroys conversational details (`LoCoMo`, *n* = 297 paired Cat 1–4 items, `DeepSeek-V4.1-Flash`, 8 kB cap, `$0.46` write):**
   - Gold-in-pack recall drops from **79.1%** (raw turns) to **50.5%** (cleaned projection nodes).
   - Downstream QA accuracy drops from **81.5%** (`242/297`) to **59.9%** (`178/297`; net **−64**, exact McNemar ***p* < $10^{-4}$**).
2. **Write-time turn cleaning + cross-session Delta stalls on `BEAM-100K` (10 dev conversations, 200 probes, 16 kB cap, `$2.98` write):**
   - **Stage 1 (`reports/stage1.json`, `$2.07`)**: `0/60` net gain across target `contradiction_resolution`, `knowledge_update`, and `abstention` probes.
   - **Stage 2 (`reports/stage2.json`, `$0.92`)**: Incremental cross-session Delta synthesis proposes **0 `contradicts` edges** across 51 candidates, tripping the documented `KILL` gate and motivating SMASH's raw-log-anchored $\mathcal{M}_0 + \mathcal{D}$ design.

## Files

| File | Role |
|---|---|
| [`PREREGISTRATION.md`](PREREGISTRATION.md), `freeze*.json` | Documented research question, continuation gates, and SHA-256 code/split freeze manifests |
| `locomo_noregression.py` | Paired `LoCoMo` (*n* = 297) raw vs. write-time chat-filter evaluation |
| `cleaning_ablation.py`, `rdpack_core.py`, `rdpack_beam.py` | `BEAM-100K` Stage 1 cleaning, selection-only control, Stage 2 Delta synthesis, and diagnostic pack evaluators |
| [`reports/locomo_lme_noregression.json`](reports/locomo_lme_noregression.json) | `LoCoMo` write-time filtering regression report (`81.5% → 59.9%`) |
| [`reports/stage1.json`](reports/stage1.json), [`reports/stage2.json`](reports/stage2.json) | `BEAM-100K` Stage 1 & Stage 2 continuation-gate reports |
| [`reports/per_item_grades.json`](reports/per_item_grades.json) | Sanitized per-item grades verified offline by `verify_per_item_recompute.py` |

## `$0` Offline Verification

```bash
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
python3 -I paper/reproducibility/verify_per_item_recompute.py
```
