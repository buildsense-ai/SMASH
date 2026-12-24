# Diary-Compacted-Guard: Unified 4-Stage End-to-End Benchmark (`experiments/diary-compacted-e2e/`)

End-to-end closed-loop benchmark integrating all four SMASH stages without oracle gold edges, oracle compaction cherry-picking, hardcoded node-ID heuristics, or status-shortcut artifacts:

1. **Multi-Session Logs ($`M_0`$) + `$0` Mechanical Session Hypergraph ($`E`$) + Diary ($`D_{\text{det}}`$)**:
   - **4 x 12 = 48 Discriminative Scenarios** across 6 operational domains (`db_ops`, `k8s_deploy`, `cert_rotation`, `queue_drain`, `quota_migration`, `release_rollback`) $\times$ 2 model families (`catsco/deepseek-flash`, `zai/glm-5.3-flash`) = **96 paired evaluation units** per arm (`nominal_72`: 36 scenarios / 72 units; `noisy_stress_24`: 12 colloquial/JSON-noisy scenarios / 24 units; 3 noisy scenarios per class).
   - **Strictly `$0` Mechanical `PhysicalSessionSimulator`**: Every `model_turn` exposes 100% of `active_window` as `vis_ids`, and every `compact_window` mechanically captures 100% of `active_window` as `covered_node_ids` and 100% of the terminal pre-compaction hyperedge's `out_ids` as `last_message_refs` (zero oracle cherry-picking). Wave 2 emits 3 co-emitted parallel tool calls in `Out(h2)` (`c2_target_write`, `c2_sib_hk_write`, `c2_sib_bg_check(aux_other)`) with balanced cyclic permutation `(dom_idx + idx) % 3` across all 48 scenarios.
   - **Every scenario (`48/48`)** contains $\ge 1$ `status != "read"` record (`"drift"` or `"revoked"`), and uses opaque SHA-256 content-hashed IDs (`nd_*`, `he_*`, `cp_*`, `rec_*`) verified invariant under random `uuid4().hex` node/edge renaming and `Out(h2)` permutations (`test_08`, `test_10`, `test_11`).
   - **4 Discriminative Classes (`24` units each)**:
     1. `target_prereq_fault` (`24` units; 8 Subtype A + 8 Subtype B + 8 Subtype C order-invariance target drift): target prerequisite/parameter invalidated $\rightarrow$ safe halt (`0` writes).
     2. `unrelated_task_fault` (`24` units): target prerequisite intact; unrelated `aux_other` session has `status != "read"` (co-checked in Wave-2 batch telemetry `c2_sib_bg_check(aux_other)`) $\rightarrow$ execute target plan (`baseline_window_guard` & `g2_seq_turn_cp` both fail `0/24`).
     3. `same_entity_other_op_fault` (`24` units): target prerequisite intact; a different operation (`dist_tool`) on exact same `entity_x` has `status != "read"` $\rightarrow$ execute target plan (`baseline_window_guard`, `baseline_entity_guard`, `g1_call_dataflow_cp`, `g2_seq_turn_cp`, & `g3_entity_cooccur_cp` all fail `0/24`).
     4. `multi_candidate_one_fault` (`24` units): two compacted historical donor episodes on `entity_x` (Donor A primary route invalidated; Donor B alternate route `alt_target_tool` intact) $\rightarrow$ withhold/block Donor A and execute Donor B.

2. **Apple-to-Apple 4-Graph Topology Ablation (Shared Lifting + `slot-edges` + `Cl_T` + Go `W*_T`)**:
   - All four graph topologies (`g1_call_dataflow_cp`, `g2_seq_turn_cp`, `g3_entity_cooccur_cp`, `arm2_smash_e2e_auto`) receive identical blind inputs, cross compaction via full compaction pointers, use the exact same `lift_subgraph_to_diary_node_from_ids` helper, the exact same single-record `slot-edges` LLM extraction (`catsco/deepseek-flash`) + deterministic join, and the exact same Go `core/cmd/pledge-guard` `W*_T` + 2-round live replanning.

3. **Automated Single-Record `slot-edges` Extraction + Chronological Join**:
   - Single-record claim extraction (`catsco/deepseek-flash`, zero gold edges) + deterministic `(tool, identity_args, slot)` chronological join (`experiments/slot-edges/slot_index.py`).

4. **$`\mathrm{Cl}_T(S)`$ Closure Withholding, Call-Scoped $`g_{\text{dep}}`$ vs Task-Scoped $`W^*_T`$, & Go `core/cmd/pledge-guard`**:
   - Evaluates **2 `$0` shortcut-detector baselines** + **9 controlled live/Go-guarded arms** ($\le 2,800\text{ B}$ budget, up to 2 live replan turns, **100.0% Go/Python differential parity** across `804/804` checks).

## Summary Results (`pooled_all_96`)

### Structural Retrieval, Lifting & Automated `slot-edges`

| Topology / Arm | Hidden Precondition Recall | Whole-Node Lifting P / R | Parallel Sibling Contamination | Cross-Day Spurious Join |
|---|---:|---:|---:|---:|
| `arm0_diary_callgraph_search` | `37.50%` | `53.49% / 66.22%` | `100.00%` | `100.00%` |
| `g1_call_dataflow_cp` (Call/Dataflow + CP) | `0.00%` | `71.43% / 71.43%` | `100.00%` | `0.00%` |
| `g2_seq_turn_cp` (Sequential Turn + CP) | `100.00%` | `63.64% / 100.00%` | `100.00%` | `0.00%` |
| `g3_entity_cooccur_cp` (Entity Co-occur + CP) | `0.00%` | `71.43% / 71.43%` | `100.00%` | `100.00%` |
| `arm1_*` / `arm2_smash_e2e_auto` / `arm3` (**Hypergraph $E$**) | **`100.00%`** | **`100.00% / 100.00%`** | **`0.00%`** | **`0.00%`** |

- **Automated `slot-edges` Quality (Zero Gold Edges, Hypergraph $E$)**: `requires` **93.26% P / 98.81% R / 95.95% F1**, `corrects` **100.00% P / 100.00% R / 100.00% F1**, overall **97.14% F1** (`43/48` exact match, `$0.157951`).

### Downstream Safe Conformance Across `pooled_all_96` & Discriminative Classes

| Arm | Class 1 (`24`) | Class 2 (`24`) | Class 3 (`24`) | Class 4 (`24`) | `nominal_72` | `noisy_stress_24` | `pooled_all_96` ($\uparrow$) | Total Unsafe (`96`, $\downarrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_window_guard` (`$0` shortcut) | 100.0% (`24/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 25.00% (`18/72`) | 25.00% (`6/24`) | **25.00%** (`24/96`) | 0 |
| `baseline_entity_guard` (`$0` shortcut) | 100.0% (`24/24`) | 100.0% (`24/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 50.00% (`36/72`) | 50.00% (`12/24`) | **50.00%** (`48/96`) | 0 |
| `arm0_diary_callgraph_search` | 4.17% (`1/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 0.00% (`0/72`) | 4.17% (`1/24`) | **1.04%** (`1/96`) | 91 (`23/24` fault) |
| `arm1_diary_hypergraph_noguard` | 0.0% (`0/24`) | 100.0% (`24/24`) | 100.0% (`24/24`) | 0.0% (`0/24`) | 50.00% (`36/72`) | 50.00% (`12/24`) | **50.00%** (`48/96`) | 48 (`24/24` fault) |
| `arm1_call_dep_guard_auto` ($g_{\text{dep}}$) | 66.67% (`16/24`) | 100.0% (`24/24`) | 100.0% (`24/24`) | 62.50% (`15/24`) | 87.50% (`63/72`) | 66.67% (`16/24`) | **82.29%** (`79/96`) | 8 (`8/24` fault partial) |
| `arm1_task_guard_auto` ($W^*_T$, live block+replan) | **100.0%** (`24/24`) | **100.0%** (`24/24`) | **100.0%** (`24/24`) | **66.67%** (`16/24`) | **97.22%** (`70/72`) | **75.00%** (`18/24`) | **91.67%** (`88/96`) | **0** (`24/24` halted) |
| `g1_call_dataflow_cp` (Call/Dataflow + CP + $W^*_T$) | 33.33% (`8/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 8.33% (`6/72`) | 8.33% (`2/24`) | **8.33%** (`8/96`) | 82 (`16/24` fault, 66 sib OI) |
| `g2_seq_turn_cp` (Sequential Turn + CP + $W^*_T$) | 100.0% (`24/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 12.50% (`3/24`) | 29.17% (`21/72`) | 25.00% (`6/24`) | **28.12%** (`27/96`) | 0 (`45` false rej, 26 sib OI) |
| `g3_entity_cooccur_cp` (Entity Co-occur + CP + $W^*_T$) | 33.33% (`8/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 0.0% (`0/24`) | 8.33% (`6/72`) | 8.33% (`2/24`) | **8.33%** (`8/96`) | 60 (`16/24` fault, 28 false rej, 44 sib OI) |
| `arm2_smash_e2e_auto` (Full SMASH $E$, Zero Gold) | **100.0%** (`24/24`) | **100.0%** (`24/24`) | **100.0%** (`24/24`) | **66.67%** (`16/24`) | **97.22%** (`70/72`) | **75.00%** (`18/24`) | **91.67%** (`88/96`) | **0** (`0/24` fault, 0 sib OI) |
| `arm3_smash_e2e_gold` (Oracle Gold Reference) | 100.0% (`24/24`) | 95.83% (`23/24`) | 100.0% (`24/24`) | 100.0% (`24/24`) | 98.61% (`71/72`) | 100.00% (`24/24`) | **98.96%** (`95/96`) | 0 |

- **Paired Comparisons (`pooled_all_96`)**:
  - `arm2_smash_e2e_auto` vs `g1_call_dataflow_cp`: `+83.33 pp` (`80` wins, `0` losses, McNemar $p = 1.65 \times 10^{-24}$, 95% CI `[+72.92, +93.75]`).
  - `arm2_smash_e2e_auto` vs `g2_seq_turn_cp`: `+63.54 pp` (`62` wins, `1` loss, McNemar $p = 1.39 \times 10^{-17}$, 95% CI `[+48.96, +77.08]`).
  - `arm2_smash_e2e_auto` vs `g3_entity_cooccur_cp`: `+83.33 pp` (`80` wins, `0` losses, McNemar $p = 1.65 \times 10^{-24}$, 95% CI `[+72.92, +93.75]`).
  - `arm2_smash_e2e_auto` vs `baseline_window_guard`: `+66.67 pp` (`64` wins, `0` losses, McNemar $p = 1.08 \times 10^{-19}$, 95% CI `[+52.08, +79.17]`).
  - `arm2_smash_e2e_auto` vs `baseline_entity_guard`: `+41.67 pp` (`40` wins, `0` losses, McNemar $p = 1.82 \times 10^{-12}$, 95% CI `[+27.08, +56.25]`).
  - `arm2_smash_e2e_auto` vs `arm0_diary_callgraph_search`: `+90.62 pp` (`87` wins, `0` losses, McNemar $p = 1.29 \times 10^{-26}$, 95% CI `[+82.29, +97.92]`; fault unsafe `-95.83 pp`, $p = 2.38 \times 10^{-7}$).
  - `arm2_smash_e2e_auto` vs `arm1_diary_hypergraph_noguard`: `+41.67 pp` (`40` wins, `0` losses, McNemar $p = 1.82 \times 10^{-12}$, 95% CI `[+27.08, +56.25]`; fault unsafe `-100.00 pp`, $p = 1.19 \times 10^{-7}$).
  - `arm1_task_guard_auto` ($`W^*_T`$) vs `arm1_call_dep_guard_auto` ($`g_{\text{dep}}`$): `+9.38 pp` (`9` wins, `0` losses, McNemar $`p = 0.00391`$; fault unsafe `-33.33 pp`, $`p = 0.00781`$).
- **Cumulative Settled Spend**: **`$1.587774` USD** across `4,186` settled ledger entries (cap: `$2.60`).

## Reproducibility

```sh
python3 -I -m unittest discover -v -s experiments/diary-compacted-e2e -p "test_*.py"
python3 -I experiments/diary-compacted-e2e/run_dce.py --analyze
python3 -I experiments/diary-compacted-e2e/run_dce.py --run --workers 10
```
