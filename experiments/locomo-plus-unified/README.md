# LoCoMo-Plus Unified Zero-Embedding SMASH

Evaluates **100% Unified Zero-Embedding SMASH** (`Scale-Branchless Pull + Silence-by-Default Cognitive Watchdog`, **0 embeddings**) across all **401** cognitive-disconnect questions of **LoCoMo-Plus** under the exact official `openai/gpt-4o-2024-08-06` `PROMPT_TEMPLATES['Cognitive']` judge, eliminating the historical `12-lane HyDE + disclosed dev40 override` caveat.

## Key Results

### Primary Backbone (`catsco/deepseek-flash`, Complete 401/401 Paired)

| Arm | `dev40` (n=40) | `test281` (n=281) | `heldout80` (n=80) | **Full `401`** | Wilson 95% CI (`401`) | Cue Inspected (`401`) | Max Words (`>60`) |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `flat_m0_fts5_8k` (Arm 0) | 7/40 (17.50%) | 48/281 (17.08%) | 16/80 (20.00%) | **71/401 (17.71%)** | `[14.28%, 21.74%]` | 8.73% | 50 (`0`) |
| `smash_pull` (Arm 1) | 33/40 (82.50%) | 224/281 (79.72%) | 58/80 (72.50%) | **315/401 (78.55%)** | `[74.28%, 82.29%]` | 83.04% | 56 (`0`) |
| `smash_pull_watchdog` (Arm 2) | **33/40 (82.50%)** | 218/281 (77.58%) | **62/80 (77.50%)** | **313/401 (78.05%)** | `[73.75%, 81.83%]` | 79.80% | 55 (`0`) |

- **Zero gate override**: `dev40` cleared the `>= 23/40` (`57.5%`) Go gate cleanly at **33/40 (82.50%)** on both `smash_pull` and `smash_pull_watchdog` before `freeze.json` locked code SHA-256 hashes (`dev40_override: null`).
- **Paired comparisons (`catsco/deepseek-flash`, full 401/401, `B=10,000` bootstrap)**:
  - `smash_pull_watchdog` vs `flat_m0_fts5_8k`: **+60.35 pp** (`95% CI [55.11, 65.34]`), exact two-sided McNemar `251 vs 9` (`p < 1e-30`).
  - `smash_pull` vs `flat_m0_fts5_8k`: **+60.85 pp** (`95% CI [55.36, 66.08]`), exact two-sided McNemar `254 vs 10` (`p < 1e-30`).
  - `smash_pull_watchdog` vs `smash_pull`: **-0.50 pp** (`95% CI [-4.49, 3.49]`), exact two-sided McNemar `34 vs 36` (`p = 0.905`).
  - `smash_pull_watchdog` vs cached **Step-7 E2** (`148/401 = 36.91%`): **+41.15 pp** (`95% CI [35.66, 46.63]`), exact two-sided McNemar `179 vs 14` (`p < 1e-30`).
  - `smash_pull_watchdog` vs cached **12-lane HyDE (`plus_v2`)** (`216/401 = 53.87%` across 401; `155/281 = 55.16%` on `test281`):
    - Full `401`: **+24.19 pp** (`95% CI [18.95, 29.43]`), exact two-sided McNemar `117 vs 20` (`p < 1e-16`).
    - Sealed `test281`: **+22.42 pp** (`77.58%` vs `55.16%`, `95% CI [16.37, 28.47]`), exact two-sided McNemar `77 vs 14` (`p < 1e-10`).

### Per-Relation Breakdown (`catsco/deepseek-flash`, `all401`)

| Arm | `causal` (n=101) | `state` (n=100) | `goal` (n=100) | `value` (n=100) |
| --- | ---: | ---: | ---: | ---: |
| `flat_m0_fts5_8k` | 18/101 (17.82%) | 18/100 (18.00%) | 11/100 (11.00%) | 24/100 (24.00%) |
| `smash_pull` | 87/101 (86.14%) | 90/100 (90.00%) | 72/100 (72.00%) | 66/100 (66.00%) |
| `smash_pull_watchdog` | 86/101 (85.15%) | 85/100 (85.00%) | 75/100 (75.00%) | 67/100 (67.00%) |

### Dual-Model Confirmation (`zai/glm-5.3-flash`, `heldout80` + `dev40` = 120q)

To remain strictly within the `$3.50` `CODE_CAP` (`$0.7321` margin remaining; `test281` on GLM would require `~$1.06`), `zai/glm-5.3-flash` (`max_tokens >= 1024`) was evaluated across the two complete splits `heldout80` (80q) and `dev40` (40q):

| Split | `flat_m0_fts5_8k` | `smash_pull_watchdog` | Paired Gain (`95% CI`) | McNemar `p` | vs `12-lane HyDE` (`95% CI`) |
| --- | ---: | ---: | :---: | ---: | :---: |
| `heldout80` (n=80) | 16/80 (20.00%) | **58/80 (72.50%)** | **+52.50 pp** `[41.25, 63.75]` | `43 vs 1` (`<1e-10`) | **+23.75 pp** `[11.25, 36.25]` |
| `dev40` (n=40) | 6/40 (15.00%) | **29/40 (72.50%)** | **+57.50 pp** `[40.00, 72.50]` | `23 vs 0` (`2.4e-7`) | **+17.50 pp** `[0.00, 35.00]` |

## Architecture & Invariants

- **Zero embeddings**: Hard-blocked in `lp_core.py` (`assert_zero_embedding_request`, `load_npz_forbidden`); 100% C-native SQLite FTS5 (`porter unicode61` + `_norm_u` + `_tiered_toks`) and deterministic TF-IDF `L2` Session Macro-Spine.
- **Zero cue-date-format leakage**: Background LoCoMo sessions and the inserted cue session are normalized to identical `YYYY-MM-DD HH:MM` timestamps, sorted into uniform `B1..B_N`, assigned neutral `[m0]..[m_{M-1}]` IDs, and the trigger query is excluded from `M0`.
- **Silence-by-Default Cognitive Watchdog**: Probes `M0` via multi-angle abductive FTS5 search (`<= 10 KB` candidate window) and emits a `<= 400 B` quote-verified Contrastive Cognitive Card (`ANCHOR | QUOTE | LATENT_LINK | DO_NOT_CONFUSE`) only when a verified exact verbatim `M0` substring explains a hidden constraint/motivation/state/goal. Across `401` DeepSeek runs: `311` emits (`77.56%`, mean `399.4 B`, max `400 B`), `90` silent (`22.44%`), `57.36%` anchored directly to a cue turn.
- **Anti-judge-gaming reply contract**: All replies across all arms are natural plain dialogue (`<= 60` words, `<= 3` sentences, zero `[m<k>]` citation tags or retrieval metadata; `0` replies `> 60` words, `0` reader parse failures, `0` judge parse failures).
- **Reproducibility & Freeze**: `freeze.json` locks `lp_core.py` and `lp_eval.py` SHA-256 hashes prior to Stage 2; `experiments/beam-unified/cmd/catslog-graph/main.go` SHA-256 verified unchanged (`75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b`).

## Spend Reconciliation (`runs/locomo-plus-unified/ledger.jsonl`)

- **Hard Cap**: `$3.50` (`flock`-guarded pre-dispatch reservation)
- **Settled Total**: **`$2.767935`** (`$0.732065` remaining under cap; `5,640` settled calls, `2` retried transient HTTP errors, `1` orphaned `$0.000714` in-flight reservation from an aborted `dev40` run)
  - `catsco/deepseek-flash`: `3,560` calls = `$1.309065`
  - `openai/gpt-4o-2024-08-06` (official Cognitive judge only, `temperature=0, max_tokens=20`): `1,443` calls = `$1.206584`
  - `zai/glm-5.3-flash`: `637` calls = `$0.252266`

## Files

- [`lp_core.py`](lp_core.py) — Zero-embedding M0 FTS5 runtime, `L2` Macro-Spine, `ReadReceipt` paging, Silence-by-Default Watchdog, flock-safe `Ledger`, and reply contract enforcement.
- [`lp_eval.py`](lp_eval.py) — Stage 1 `dev40`, `freeze`, Stage 2 `confirm`, GLM runner, official `gpt-4o-2024-08-06` Cognitive judge, and statistical report generator.
- [`test_lp_unified.py`](test_lp_unified.py) — `$0` offline unit & contract test suite (`15` tests).
- [`freeze.json`](freeze.json) — Pre-Stage-2 SHA-256 code freeze and `dev40` gate record.
- [`reports/locomo_plus_unified_summary.json`](reports/locomo_plus_unified_summary.json) — Complete machine-readable summary across all splits, categories, telemetry, CIs, and spend.
- [`run_iter_dense_agentic.py`](run_iter_dense_agentic.py) & [`reports/locomo_plus_iter_dense_summary.json`](reports/locomo_plus_iter_dense_summary.json) — Matched 4-round, `16 kB`/page Iterative Dense+BM25 Hybrid Agentic RAG baseline (`openai/text-embedding-3-small` + SQLite FTS5 RRF + `page_turns` / `scan_timeline`, without $\mathcal{D}$): reaches **73.07%** (`293/401`, `68.58%` cue read) on `DS-Flash` and **63.75%** (`51/80`, `48.75%` cue read) on `GLM-5.3-Flash`, compared against `$0`-write 0-embedding SMASH (**78.55%** Loop across full-401, `+5.49 pp`, 50W/28L, exact McNemar `p = 0.0169`, `83.04%` cue read; **78.05%** +Branch, `p = 0.0375`; on the 361 independent post-freeze non-dev items `test281 + heldout80` excluding `dev40`, **78.12%** `282/361` vs **73.68%** `266/361`, `+4.43 pp`, 43W/27L, exact McNemar `p = 0.0722`; `GLM` `heldout80` **72.50%**, `+8.75 pp`).
