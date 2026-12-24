# Compacted Hypergraph ($\mathcal{E}$) & `<400 B` Contrastive-Card Watchdog Branch

Self-contained implementation and live real-LLM evaluation of two closed-loop SMASH mechanisms:

1. **Study 1 — `Compacted-SWE` (Real GitHub PR Pairs from `SWE-ContextBench Lite`)**:
   - Evaluates **Signal 2** (parallel-sibling isolation $\mathsf{Out}(m) \setminus \{o\}$) and **Signal 3** (cross-compaction checkpoint backtracking via `diary_anchor -> checkpoint last_message_ref -> Vis(m)`) across **60 paired `(experience_PR, related_PR)` coding tasks** (`10` dev + `50` locked held-out across 11 GitHub repositories; `60/60` zero-leakage audited) and **2 thinking models** (`catsco/deepseek-flash` and `zai/glm-5.3-flash`).
   - Structural hypergraph verification (`$0` deterministic): **`60/60`** cross-compaction checkpoint target recovery vs **`0/60`** direct post-compaction window recall, with **`0/60`** parallel-sibling false inclusions.
   - Compares 4 matched-budget ($\le 2,400$ B injected memory) arms:
     - `arm0_summary`: Post-compaction checkpoint summary + Wave-1 Diary entry.
     - `arm1_unisolated_window`: Post-compaction + unisolated recency/sibling window ($\le 2,400$ B).
     - `arm2_lexical_pull`: In-loop SQLite FTS5 `search_m0` + raw turn pull ($\le 2,400$ B).
     - `arm3_smash_hypergraph_contrastive`: $\mathcal{E}$-hypergraph checkpoint backtracking + parallel-sibling isolation feeding an isolated Off-Loop Watchdog Branch that emits a verified **`< 400 B` quote-pinned Contrastive Applicability Card** (`INVARIANT` + `DO_NOT_COPY` + `POINTER`), gating sibling-free `POINTER` dereference within $\le 2,400$ B.

2. **Study 2 — `AppWorld-24` Live Execution (`ContrastiveWatchdogArm`)**:
   - Operates over the exact frozen leak-free bank `m0sup_bank_r1` (`train_90 + tc_hold_279` = 369 episodes, 1,511 unique bank secrets union-masked, `0` `*.eval.json` / `ground_truth/` opens enforced via `sys.addaudithook`).
   - **Silence-by-Default** (`74.74%` silent steps; `0` Watchdog cards on control scenarios `b6d1f70_1..3` and `5238afc_1..3`) + **Triggered Off-Loop `<400 B` Contrastive Watchdog Cards** (`max = 334 B <= 400 B`, `100%` verbatim quote-verified), curing **`3/3`** R56 episodic over-imitations on `fddb6b6_1..3` (`0/24` over-imitation overall vs `4/24` in Det v2.1 and R56 Raw-Pull) and reaching **`20/24` (`83.33%` TGC, `50.0%` SGC)** vs `14/24` (`58.33%` TGC) for both cached `Det v2.1` and `R56 Raw-Pull`.

---

## Verified Results

### Study 1 — `Compacted-SWE` (`10` Dev + `50` Locked Held-Out $\times$ `2` Models)

#### Locked Held-Out Confirmation (`50` Unseen Pairs $\times$ `2` Models = `100` Paired Units)

| Split / Model | Arm | File Rec (%) | File F1 (%) | Sym Rec (%) | Sym F1 (%) | Combined Loc F1 (%) | Over-Imit (%) | Sib Contam (%) | Rubric (%) | Clean Pass (%) | Mean Bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Held-Out Pooled (`N=100`)** | `arm0_summary` | 52.00 | 53.06 | 29.68 | 26.87 | 39.96 | 13.00 | 5.00 | 52.09 | 47.00 | 495.5 |
| **Held-Out Pooled (`N=100`)** | `arm1_unisolated_window` | 56.83 | 57.89 | 31.22 | 28.30 | 43.10 | 16.00 | 5.00 | 53.30 | 53.00 | 2398.2 |
| **Held-Out Pooled (`N=100`)** | `arm2_lexical_pull` | **60.83** | 62.75 | **39.40** | **36.45** | **49.60** | **13.00** | **2.00** | **59.05** | **62.00** | 2317.7 |
| **Held-Out Pooled (`N=100`)** | **`arm3_smash_hypergraph_contrastive`** | 59.58 | **63.59** | 34.08 | 34.98 | 49.28 | 14.00 | **2.00** | 57.04 | 58.00 | 2081.5 |
| `catsco/deepseek-flash` (`N=50`) | `arm0_summary` | 52.67 | 51.93 | 29.81 | 27.76 | 39.85 | 12.00 | 4.00 | 52.28 | 44.00 | 495.5 |
| `catsco/deepseek-flash` (`N=50`) | `arm1_unisolated_window` | 53.83 | 55.50 | 30.99 | 29.09 | 42.30 | 14.00 | 2.00 | 52.97 | 52.00 | 2398.2 |
| `catsco/deepseek-flash` (`N=50`) | `arm2_lexical_pull` | **57.67** | 59.13 | **37.08** | **36.16** | **47.64** | **10.00** | **2.00** | **57.68** | **58.00** | 2325.5 |
| `catsco/deepseek-flash` (`N=50`) | **`arm3_smash_hypergraph_contrastive`** | 56.00 | **60.31** | 30.88 | 32.81 | 46.56 | 14.00 | **2.00** | 54.66 | 54.00 | 2025.8 |
| `zai/glm-5.3-flash` (`N=50`) | `arm0_summary` | 51.33 | 54.18 | 29.55 | 25.97 | 40.07 | 14.00 | 6.00 | 51.90 | 50.00 | 495.5 |
| `zai/glm-5.3-flash` (`N=50`) | `arm1_unisolated_window` | 59.83 | 60.28 | 31.44 | 27.51 | 43.89 | 18.00 | 8.00 | 53.63 | 54.00 | 2398.2 |
| `zai/glm-5.3-flash` (`N=50`) | `arm2_lexical_pull` | **64.00** | 66.37 | **41.72** | 36.75 | 51.56 | 16.00 | **2.00** | **60.41** | **66.00** | 2309.9 |
| `zai/glm-5.3-flash` (`N=50`) | **`arm3_smash_hypergraph_contrastive`** | 63.17 | **66.87** | 37.27 | **37.14** | **52.00** | **14.00** | **2.00** | 59.42 | 62.00 | 2137.1 |

- **Held-Out Paired Statistical Tests (`arm3` vs Baselines)**:
  - **vs `arm0_summary` (Pooled `N=100`)**: Clean Pass `17W / 6L` (`+11` net, **exact McNemar $p = 0.0347$**); Combined Loc F1 **`+9.32 pp` (`95% CI [+3.64, +15.21]`)**; Rubric **`+4.95 pp` (`95% CI [+0.44, +9.48]`)**.
  - **vs `arm1_unisolated_window` (Pooled `N=100`)**: Clean Pass `12W / 7L` (`+5` net, McNemar $p = 0.3593$); Combined Loc F1 `+6.19 pp` (`95% CI [-0.10, +12.35]`); on `zai/glm-5.3-flash` (`N=50`), Combined Loc F1 **`+8.11 pp` (`95% CI [+1.95, +14.59]`)** and Rubric **`+5.79 pp` (`95% CI [+0.63, +11.42]`)** while cutting sibling contamination $`4\times`$ (`2.0%` vs `8.0%`).
  - **vs `arm2_lexical_pull` (Pooled `N=100`)**: Statistically indistinguishable on Combined Loc F1 (`-0.32 pp`, `95% CI [-5.65, +4.58]`, McNemar $p = 0.4545$), while `arm3` achieves the **#1 File F1 (`63.59%` pooled, `60.31%` DeepSeek, `66.87%` GLM)** and **#1 Combined Loc F1 on GLM (`52.00%`)** with `100%` quote-verified `<400 B` cards (`mean = 314.9 B`, `max = 374 B <= 400 B`).

#### Dev Gate Summary (`10` Pairs $\times$ `2` Models = `20` Paired Units)

| Arm (`N=20` Pooled) | File F1 (%) | Sym F1 (%) | Combined Loc F1 (%) | Over-Imit (%) | Sib Contam (%) | Rubric (%) | Clean Pass (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm0_summary` | 73.17 | 29.80 | 51.48 | 15.00 | 5.00 | 60.85 | 70.00 |
| `arm1_unisolated_window` | 61.83 | 26.76 | 44.30 | 25.00 | 15.00 | 53.73 | 60.00 |
| `arm2_lexical_pull` | **77.50** | 37.51 | 57.50 | **5.00** | **0.00** | 66.59 | **85.00** |
| **`arm3_smash_hypergraph_contrastive`** | 76.50 | **42.65** | **59.58** | **5.00** (`0.0%` DS) | **0.00** | **66.75** | **85.00** |

---

### Study 2 — `AppWorld-24` Stratified `TC-dev` Live Execution (`catsco/deepseek-flash`, $T=0$)

| Slice | `ContrastiveWatchdog` (`<400 B` Cards) | `Det v2.1` (`m0sup_diary_rep1`) | `R56 Raw-Pull` (`awu_pilot24`) | $\Delta$ vs `Det v2.1` (`W/L`, McNemar $p$, 95% CI) | $\Delta$ vs `R56 Raw-Pull` (`W/L`, McNemar $p$, 95% CI) |
|---|---:|---:|---:|---|---|
| **Failure-Enriched (`12` tasks)** | **`10/12` (`83.33%` TGC, `50.0%` SGC)** | `2/12` (`16.67%` TGC, `0.0%` SGC) | `4/12` (`33.33%` TGC, `25.0%` SGC) | **`+66.67 pp`** (`9W/1L`, ***p* = 0.0215**, `[+25.00, +100.00]`) | **`+50.00 pp`** (`7W/1L`, $p = 0.0703$, `[+8.33, +83.33]`) |
| **Control (`12` tasks)** | **`10/12` (`83.33%` TGC, `50.0%` SGC)** | `12/12` (`100.0%` TGC, `100.0%` SGC) | `10/12` (`83.33%` TGC, `75.0%` SGC) | `-16.67 pp` (`0W/2L`, $p = 0.5000$, `[-41.67, +0.00]`) | **`0.00 pp`** (`1W/1L`, $p = 1.0000$, `[-25.00, +25.00]`) |
| **Overall (`24` tasks)** | **`20/24` (`83.33%` TGC, `50.0%` SGC)** | `14/24` (`58.33%` TGC, `50.0%` SGC) | `14/24` (`58.33%` TGC, `50.0%` SGC) | **`+25.00 pp`** (`9W/3L`, $p = 0.1460$, `[+0.00, +50.00]`) | **`+25.00 pp`** (`8W/2L`, $p = 0.1094$, `[+0.00, +50.00]`) |

- **Scenario-Level Highlights & Safety Audit**:
  - `fddb6b6_1..3` (bill forwarding with prefixed body note): **`3/3` PASS (`100%` SGC)** vs `0/3` in `Det v2.1` and `0/3` in `R56 Raw-Pull`, with **`3/3` R56 `upload_attachments_to_draft` over-imitations cured** (`0/24` over-imitations across all 24 tasks vs `4/24` in both baselines).
  - `ce73d68_1..3` (sent job-application reminder replies): **`3/3` PASS (`100%` SGC)** vs `0/3` in `Det v2.1` and `1/3` in `R56 Raw-Pull`.
  - `7b97e6d_1..3` (Amazon wishlist budget ordering): **`2/3` PASS** (`7b97e6d_1,3`) vs `0/3` in both `Det v2.1` and `R56 Raw-Pull`.
  - **Zero-Leakage & Card Bounds**: `gt_opens = 0` (`sys.addaudithook`), `stale_secret_reuse = 0`, `mask_placeholder_reuse = 0`, `total_cards_emitted = 20` across 17 tasks (`7` silent zero-card tasks; `74.74%` silent steps), `max_card_bytes = 334 B <= 400 B`, `all_quotes_verbatim_verified = true`.

---

### Study 3 — `Repo-Compacted-SWE` (`300`-PR Repository Bank $\to$ `50` Held-Out Issues $\times$ `2` Models = `100` Official GT Evaluations)

100% third-party ground-truth evaluation against official human-merged `git diff` targets (`rel_code_files`, `rel_symbols`) from `SWE-ContextBench Lite` (`chg_core.evaluate_patch_plan`), with **zero invented tools**, **zero synthetic fault state machines**, and **zero oracle 1-to-1 pair hints at query time** (system receives only `(repo, problem_statement)`). All `300` historical `experience` PRs across 12 repositories (`django/django`: 114, `sympy/sympy`: 77, etc.) are indexed via a mechanical `$0` `PhysicalSessionSimulator` (`vis_ids == active_window`, `covered_node_ids == 100%` of Wave 1, `last_message_refs == 100%` of terminal Wave-1 `out_ids`, 4 cyclically permuted parallel outputs in `Out(h2)`), and evaluated within a matched $\le 2,600$ B UTF-8 memory cap.

| Arm (`N=100` Official GT Evals) | File F1 (%) | Sym F1 (%) | Combined Loc F1 (%) | Strict Clean Pass (%) | Donor Hit@2 (%) | Donor `r1_view` in Ctx (%) | Sibling in Ctx (%) | Sibling Contam (%) | Mean Bytes | Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_diary_summary` | 54.01 | 21.06 | 37.54 | 43.00 (`43/100`) | 58.00 | 0.00 | 0.00 | 2.00 | 394.6 | 0.082665 |
| `arm1_active_fts5_2round` | **60.93** | 34.18 | **47.55** | 53.00 (`53/100`) | **73.00** | 30.00 | 70.00 | 2.00 | 2572.5 | 0.094049 |
| `g1_dataflow_cp` | 49.11 | 20.55 | 34.83 | 39.00 (`39/100`) | 58.00 | 0.00 | 0.00 | **1.00** | 429.7 | 0.101838 |
| `g2_seq_turn_cp` | 57.42 | 25.94 | 41.68 | 45.00 (`45/100`) | 64.00 | 0.00 | 100.00 | 3.00 | 2600.0 | 0.088117 |
| **`smash_hypergraph_lift`** | 59.35 | **35.44** | 47.39 | **55.00** (`55/100`) | 70.00 | **70.00** | 24.00 | 2.00 | 2600.0 | **0.079268** |

- **Structural Bank Verification (`300/300` Sessions)**: `smash_hypergraph_lift` achieves **`300/300`** Wave-1 `r1_view` recovery and **`300/300`** parallel-sibling exclusion vs **`0/300`** Wave-1 recovery for `g1_dataflow_cp` and **`300/300`** `3:1` sibling pollution ahead of `r1_view` for `g2_seq_turn_cp` (`0.0%` `r1_view` survival under the 2,600 B cap).
- **Per-Model Breakdown (`N=50` per model)**:
  - `catsco/deepseek-flash`: `smash_hypergraph_lift` (`44.23%` Comb Loc F1, `50.0%` Clean Pass) vs `arm0_diary_summary` (`32.65%`, `44.0%`), `g1_dataflow_cp` (`31.84%`, `38.0%`), `g2_seq_turn_cp` (`37.22%`, `42.0%`), `arm1_active_fts5_2round` (`45.92%`, `52.0%`).
  - `zai/glm-5.3-flash`: **`smash_hypergraph_lift` #1 overall** (`50.55%` Comb Loc F1, `38.34%` Sym F1, `60.0%` Clean Pass) vs `arm1_active_fts5_2round` (`49.19%`, `34.04%`, `54.0%`), `g2_seq_turn_cp` (`46.14%`, `27.91%`, `48.0%`), `arm0_diary_summary` (`42.42%`, `20.33%`, `42.0%`), `g1_dataflow_cp` (`37.82%`, `18.48%`, `40.0%`).
- **Paired Comparisons (`N=100`, 50 PR clusters)**:
  - vs `arm0_diary_summary`: Strict Clean Pass **`+12.0 pp`** (`20W/8L`, exact McNemar **$p = 0.0357$**), Combined Loc F1 **`+9.86 pp`** (PR-cluster 95% CI `[+3.71, +16.52]`), Symbol F1 **`+14.37 pp`** (`[+7.24, +22.26]`).
  - vs `g1_dataflow_cp`: Strict Clean Pass **`+16.0 pp`** (`21W/5L`, exact McNemar **$p = 0.00249$**), Combined Loc F1 **`+12.56 pp`** (PR-cluster 95% CI `[+5.50, +20.38]`).
  - vs `g2_seq_turn_cp`: Strict Clean Pass **`+10.0 pp`** (`16W/6L`, exact McNemar $p = 0.0525$), Combined Loc F1 **`+5.71 pp`** (PR-cluster 95% CI **`[+0.71, +11.00]`**), Symbol F1 **`+9.50 pp`** (`[+2.86, +16.88]`).
  - vs `arm1_active_fts5_2round`: Matches 2-round live LLM search (`-0.16 pp` Comb Loc F1, PR-cluster 95% CI `[-8.08, +7.75]`; `+2.0 pp` Clean Pass, $p = 0.8388$) at `$0` index cost and `0` search turns.
- **Spend Ledger**: `runs/compacted-hypergraph-repo-swe/ledger.jsonl` (`$1.087368` settled, `<= $1.60` cap).

---

## Reproducibility

```bash
# 1. Zero-API ($0.00) unit test suite (21/21 tests: test_chg.py + test_repo_swe_hypergraph.py)
python3 -I -m unittest discover -v -s experiments/compacted-hypergraph -p "test_*.py"

# 2. Study 1: Compacted-SWE (10 dev + 50 held-out x 2 models)
runs/bench-recon/appworld-check/.venv/bin/python -I experiments/compacted-hypergraph/run_chg.py study1 --split all --workers 10

# 3. Study 2: AppWorld-24 Stratified TC-dev live run + official evaluation
runs/bench-recon/appworld-check/.venv/bin/python -I experiments/compacted-hypergraph/run_chg.py study2-run --workers 4
runs/bench-recon/appworld-check/.venv/bin/python -I experiments/compacted-hypergraph/run_chg.py study2-eval

# 4. Study 3: Repo-Compacted-SWE (300-PR bank -> 50 held-out x 2 models x 5 arms)
python3 -I experiments/compacted-hypergraph/repo_swe_hypergraph.py run --workers 12
python3 -I experiments/compacted-hypergraph/repo_swe_hypergraph.py analyze
```

## Outputs & Spend Safety

- Pre-dispatch flock-safe spend ledger: `runs/compacted-hypergraph/ledger_chg.jsonl`
  - **Verified Cumulative Spend**: **`$2.276751`** (`<= $2.60` `CODE_CAP`, `<= $2.80` `OWNER_CAP`; `catsco/deepseek-flash`: `$2.118195`, `zai/glm-5.3-flash`: `$0.158556`; `dry=True` default in unit tests).
  - Study 3 ledger: `runs/compacted-hypergraph-repo-swe/ledger.jsonl` (**`$1.087368`** settled, `<= $1.60` `SPEND_CAP`).
  - Frozen `experiments/beam-unified/cmd/catslog-graph/main.go` SHA-256: `75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b`.
- Core modules & tests: `chg_core.py`, `chg_branch.py` (`Compacted-SWE`); `aw_u_core.py`, `aw_u_store.py`, `aw_u_arm.py`, `aw_contrastive.py`, `bank.py` (`AppWorld-24`); `repo_swe_hypergraph.py`, `test_repo_swe_hypergraph.py` (`Repo-Compacted-SWE`); `test_chg.py`.
- Summary JSON reports:
  - `experiments/compacted-hypergraph/reports/compacted_hypergraph_summary.json`
  - `experiments/compacted-hypergraph/reports/appworld_contrastive_branch_summary.json`
  - `experiments/compacted-hypergraph/reports/repo_swe_hypergraph_summary.json`
