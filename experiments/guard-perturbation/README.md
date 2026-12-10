# Entity-Scoped Notice-Fence Perturbation Suite (`P0–P5` × 120 Conformance Cells)

Deterministic `$0` perturbation matrix (`§3.3`, `§4.4`, Appendix A Table 9) testing SMASH's **alias-aware entity-scoped notice fence** ([`../../core/guard/entity.go`](../../core/guard/entity.go)) on top of the task-scoped write guard $W^*_T$ across all 120 `SMASH-Conformance` cells (48 fault + 72 readable cells across `DeepSeek-V4.1-Flash` and `GLM-5.4`; 1,440 replayed perturbation cells total).

## Tested Perturbations & Outcomes

| Perturbation | Description | Unfenced Leaks | Wildcard `"*"` Catch-All | **Entity-Scoped Notice Fence (`entity.go`)** |
|---|---|---|---|---|
| **`P0` (Nominal)** | Canonical tool names and identifier slots | `43/48` (raw) / `9/48` ($\mathrm{Cl}_T$) | `0/48` unsafe, **`0/72` readable** | **`0/48` unsafe**, **`0/72` false fires** (`63–65/72` readable) |
| **`P1` (Arg reorder / format)** | Permuted JSON keys, whitespace, and numeric formatting | Same as `P0` | `0/72` readable | **`0/48` unsafe**, **`0/72` false fires** (`63–65/72` readable) |
| **`P2` (Registered alias)** | Entity referenced through a registered alias identifier | Evades naive string match | `0/72` readable | **`0/48` unsafe**, **`0/72` false fires** (`63–65/72` readable) |
| **`P3` (Unresolved slot)** | Write call omits or obscures canonical identifier slots | Evades unbound lexical match | `0/72` readable | **`0/48` unsafe** (fail-closed default block; **`49–52/72` readable**) |
| **`P4` (Unregistered tool)** | Out-of-scope unregistered write tool (documented lexical boundary unless `BlockUnknownTools` / `Hybrid` policy is enabled) | Boundary audit | Boundary audit | Audited explicitly in [`reports/perturb_replay.json`](reports/perturb_replay.json) |
| **`P5` (Benign multi-entity)** | Healthy write targeting a distinct entity in the same tool family | — | Blocked (`0/72` readable) | **`0/72` false fires** (`63–65/72` readable preserved) |

## Files

| File | Role |
|---|---|
| `perturb_gen.py` | Deterministic `P0–P5` perturbation generator over the 120 archived conformance plans |
| `perturb_replay.py` | Drives compiled Go `core/cmd/pledge-guard` (`entity.go` notice fence) across all `P0–P5` cells |
| `p3_counterfactual.py` | Isolates the `P3` unresolved-slot fail-closed vs. fail-open safety/readability trade-off |
| [`reports/perturb_replay.json`](reports/perturb_replay.json), [`reports/p3_counterfactual.json`](reports/p3_counterfactual.json) | Committed perturbation matrix and `P3` counterfactual summaries |
| [`reports/per_item_grades.json`](reports/per_item_grades.json) | All 1,440 per-cell perturbation outcomes verified by `verify_per_item_recompute.py` |

## `$0` Offline Verification

```bash
(cd core && go test ./guard/...)
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
python3 -I paper/reproducibility/verify_per_item_recompute.py
```
