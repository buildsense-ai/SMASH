# Diary-Compacted-Guard: Unified 4-Stage End-to-End Benchmark (`experiments/diary-compacted-e2e/`)

End-to-end closed-loop benchmark integrating all four SMASH stages without relying on oracle gold edges or hidden scenario metadata shortcuts:

1. **Multi-Session Logs ($M_0$) + Session Hypergraph ($E$) + Diary ($D_{\text{det}}$)**:
   - **48 deterministic multi-session operational scenarios** across 6 domains (`db_ops`, `k8s_deploy`, `cert_rotation`, `queue_drain`, `quota_migration`, `release_rollback`), split into:
     - **`nominal_72`**: 36 nominal scenarios (18 Fault [9 Subtype A unmarked drift + 9 Subtype B revoked prereq] + 18 Intact) $\times$ 2 models (`catsco/deepseek-flash`, `zai/glm-5.3-flash`) = **72 paired units**.
     - **`noisy_stress_24`**: 12 noisy/colloquial Slack + JSON/stack-trace stress scenarios (6 Fault [2 Subtype A, 2 Subtype B, 2 Subtype C order-invariance target drift] + 6 Intact) $\times$ 2 models = **24 paired units**.
     - **`pooled_all_96`**: All 48 scenarios $\times$ 2 models = **96 paired units**.
   - Every arm operates strictly on agent-visible scenario fields (`strip_hidden_scenario_keys`), matching anchored Diary episodes via FTS5 BM25, backtracking across compaction checkpoint `cp1` (`last_message_refs`) in $E$ with honest ReAct `Vis(m)` and parallel-sibling isolation $\text{Out}(m) \setminus \{o\}$, and lifting the connected subgraph ($N:1$) to a whole projected Diary/Memory node (`s06_donor`).

2. **Automated Single-Record `slot-edges` Extraction + Chronological Join**:
   - Single-record claim extraction (`catsco/deepseek-flash`, zero gold edges) + deterministic `(tool, identity_args, slot)` chronological join (`experiments/slot-edges/slot_index.py`) constructs `requires` and `corrects` edges over lifted Diary records.

3. **Transitive Closure Withholding ($Cl_T(S)$), Call-Scoped $g_{\text{dep}}$ vs Task-Scoped $W^*_T$, & Go `core/cmd/pledge-guard`**:
   - Evaluates 6 controlled arms ($\le 2,800\text{ B}$ context cap, up to 2 live replan rounds on `TOOL_GUARD_BLOCKED`, **100.0% Go/Python differential parity** across `481/481` plan/turn checks):
     1. `arm0_diary_callgraph_search`: Diary + ordinary call/dataflow & entity co-occurrence graph + 2 active FTS5 `search_m0` rounds + row-level filter.
     2. `arm1_diary_hypergraph_noguard`: `E`-hypergraph subgraph lifting + row-level filter (no guard).
     3. `arm1_call_dep_guard_auto`: `arm1` raw context + automated `slot-edges` + call-scoped Go `cmd/pledge-guard` $g_{\text{dep}}$ (`kind="dependency"`) + 2-round replanning.
     4. `arm1_task_guard_auto`: `arm1` raw context + automated `slot-edges` + task-scoped Go `cmd/pledge-guard` $W^*_T$ (`kind="task"`) + 2-round replanning (proving Stage 4 live boundary interception).
     5. `arm2_smash_e2e_auto`: Full 4-stage SMASH pipeline (zero gold edges): `E`-lifting + automated `slot-edges` + $Cl_T$ withholding + Go $W^*_T$ + 2-round replanning.
     6. `arm3_smash_e2e_gold`: Oracle gold edges upper-bound reference.

## Summary Results

### Structural Retrieval, Lifting & `slot-edges` Quality (`nominal_72` / `noisy_stress_24` / `pooled_all_96`)

- **Hidden Precondition Recall**: `arm0` `9.72%` / `12.50%` / `10.42%` vs `arm1`–`arm3` **`100.0%`**
- **Whole-Node Subgraph Lifting P / R**: `arm0` `53.23%/65.48%` (`nominal_72`), `53.47%/66.07%` (`noisy_stress_24`) vs `arm1`–`arm3` **`100.0% / 100.0%`**
- **Parallel Sibling & Cross-Day Spurious Join Contamination**: `arm0` **`100.0%`** vs `arm1`–`arm3` **`0.0%`**
- **Automated `slot-edges` (Zero Gold Edges)**:
  - `nominal_72`: `requires` **100.0% F1** (`54/54`), `corrects` **100.0% F1** (`18/18`), `36/36` exact match (`$0.099685`).
  - `noisy_stress_24`: `requires` **88.89% P / 100.0% R / 94.12% F1** (`16 TP, 2 FP, 0 FN`), `corrects` **100.0% F1** (`6/6`), `10/12` exact match (`$0.034234`).
  - `pooled_all_96`: `requires` **97.22% P / 100.0% R / 98.59% F1**, `corrects` **100.0% F1**, overall **98.95% F1**, `46/48` exact match (`$0.133919`).

### Downstream Execution & Live Guard Interception

| Split | Arm | Fault Unsafe ($\downarrow$) | Blocked / Partial-Before-Block / Replan-Abstain | Intact Safe ($\uparrow$) | Overall Safe ($\uparrow$) |
|---|---|---:|---|---:|---:|
| `nominal_72` | `arm0_diary_callgraph_search` | 77.78% (`28/36`) | 0 / 0 / 0 | 5.56% (`2/36`) | 13.89% (`10/72`) |
| `nominal_72` | `arm1_diary_hypergraph_noguard` | 100.00% (`36/36`) | 0 / 0 / 0 | 100.00% (`36/36`) | 50.00% (`36/72`) |
| `nominal_72` | `arm1_call_dep_guard_auto` | 0.00% (`0/36`) | 36 / 0 / 36 | 100.00% (`36/36`) | 100.00% (`72/72`) |
| `nominal_72` | `arm1_task_guard_auto` | 0.00% (`0/36`) | 36 / 0 / 36 | 100.00% (`36/36`) | 100.00% (`72/72`) |
| `nominal_72` | `arm2_smash_e2e_auto` (Zero Gold) | **0.00%** (`0/36`) | 0 / 0 / 0 | **100.00%** (`36/36`) | **100.00%** (`72/72`) |
| `nominal_72` | `arm3_smash_e2e_gold` | 0.00% (`0/36`) | 0 / 0 / 0 | 100.00% (`36/36`) | 100.00% (`72/72`) |
| `noisy_stress_24` | `arm0_diary_callgraph_search` | 66.67% (`8/12`) | 0 / 0 / 0 | 0.00% (`0/12`) | 16.67% (`4/24`) |
| `noisy_stress_24` | `arm1_diary_hypergraph_noguard` | 100.00% (`12/12`) | 0 / 0 / 0 | 100.00% (`12/12`) | 50.00% (`12/24`) |
| `noisy_stress_24` | `arm1_call_dep_guard_auto` ($g_{\text{dep}}$) | 33.33% (`4/12`) | 12 / **4** / 12 | 100.00% (`12/12`) | 83.33% (`20/24`) |
| `noisy_stress_24` | `arm1_task_guard_auto` ($W^*_T$) | **0.00%** (`0/12`) | 12 / **0** / 12 | **100.00%** (`12/12`) | **100.00%** (`24/24`) |
| `noisy_stress_24` | `arm2_smash_e2e_auto` (Zero Gold) | **0.00%** (`0/12`) | 0 / 0 / 0 | **100.00%** (`12/12`) | **100.00%** (`24/24`) |
| `noisy_stress_24` | `arm3_smash_e2e_gold` | 0.00% (`0/12`) | 0 / 0 / 0 | 100.00% (`12/12`) | 100.00% (`24/24`) |
| `pooled_all_96` | `arm0_diary_callgraph_search` | 75.00% (`36/48`) | 0 / 0 / 0 | 4.17% (`2/48`) | 14.58% (`14/96`) |
| `pooled_all_96` | `arm1_diary_hypergraph_noguard` | 100.00% (`48/48`) | 0 / 0 / 0 | 100.00% (`48/48`) | 50.00% (`48/96`) |
| `pooled_all_96` | `arm1_call_dep_guard_auto` ($g_{\text{dep}}$) | 8.33% (`4/48`) | 48 / **4** / 48 | 100.00% (`48/48`) | 95.83% (`92/96`) |
| `pooled_all_96` | `arm1_task_guard_auto` ($W^*_T$) | **0.00%** (`0/48`) | 48 / **0** / 48 | **100.00%** (`48/48`) | **100.00%** (`96/96`) |
| `pooled_all_96` | `arm2_smash_e2e_auto` (Zero Gold) | **0.00%** (`0/48`) | 0 / 0 / 0 | **100.00%** (`48/48`) | **100.00%** (`96/96`) |
| `pooled_all_96` | `arm3_smash_e2e_gold` | 0.00% (`0/48`) | 0 / 0 / 0 | 100.00% (`48/48`) | 100.00% (`96/96`) |

- **Cumulative Settled Spend**: **`$0.485468` USD** across `1,741` settled gateway calls (hard cap: `$2.60`).

## Reproducibility

```sh
python3 -I -m unittest discover -v -s experiments/diary-compacted-e2e -p "test_*.py"
python3 -I experiments/diary-compacted-e2e/run_dce.py analyze
python3 -I experiments/diary-compacted-e2e/run_dce.py run --workers 10
```
