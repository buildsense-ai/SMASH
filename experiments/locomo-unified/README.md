# LoCoMo Unified Zero-Embedding `$0`-Write SMASH

100% Unified Zero-Embedding `$0`-Write SMASH (`Scale-Branchless Pull + Silence-by-Default Speaker/Premise Watchdog`) evaluated on **LoCoMo** (`runs/locomo-data/original/data/locomo10.json`: **1,540 Cat 1–4** + **446 Cat 5** = **1,986 questions** across all 10 conversations) under the exact official pinned `openai/gpt-4o-mini-2024-07-18` Mem0 J-protocol judge (Cat 1–4) and upstream LoCoMo Cat 5 abstention criterion.

## Architecture & Invariants

1. **Zero Embeddings & `$0` Write-Time LLM Cost**:
   - Hard-blocks any `/embeddings` API call and forbids loading `.npz` vector caches (`locomo_u_core.py`).
   - Builds lossless `M0` turns (preserving `blip_caption` image descriptions + deterministic `$0` relative-date hints), deterministic `L2` Macro-Spine (`B1..B_N` session dates, turn ranges, per-speaker TF-IDF keywords, shared media captions), and a C-native SQLite FTS5 (`porter unicode61` + `_norm_u`) index at `$0`.
2. **Paired Arms (`catsco/deepseek-flash`, `T=0`, `reasoning_effort="low"`)**:
   - **Arm 0 (`flat_m0_fts5_8k`)**: `$0`-write C-native SQLite FTS5 single-pass retrieval (`8,192 B` cap with `±1` same-session neighbors) + single-pass reader.
   - **Arm 1 (`smash_pull`)**: Scale-Branchless SMASH Pull. Step 0 provides the shared `SYSTEM_SMASH_PULL + L2_MACRO_SPINE` KV prefix (`84.52%` cache hit rate) + top-6 FTS5 `QUESTION FRAME`; reader uses `search_m0`, turn-atomic `read_turns` (`ReadReceipt`), `scan_timeline`, and `date_diff` (up to 4 tool rounds, `No-Step-0-Final`).
   - **Arm 2 (`smash_pull_watchdog`)**: Adds the off-loop **Silence-by-Default Speaker/Premise Watchdog** running strictly over pinned `M0` turns + the question. Silent by default (`99.09%` silent on Cat 1–4, `86.05%` silent overall); emits a `<= 400 B` 100%-verbatim-quote-verified `SPEAKER_PREMISE_ALERT` card only on positive speaker-swap or premise contradiction. When Watchdog is silent, Arm 2 reuses Arm 1's bit-for-bit identical execution.
3. **Locked Protocol**:
   - Stage 1 calibrated on `dev5` (`conv-26, 30, 41, 42, 43`: 762 Cat 1–4 + 237 Cat 5).
   - Frozen in [`freeze.json`](freeze.json) (code SHA-256 + `dev5` results) before running `holdout5` (`conv-44, 47, 48, 49, 50`: 778 Cat 1–4 + 209 Cat 5).
   - Flock-safe spend ledger (`runs/locomo-unified/ledger.jsonl`, `dry=True` default, hard `CODE_CAP = $2.80`).

## Results Summary

Report: [`reports/locomo_unified_summary.json`](reports/locomo_unified_summary.json).

### All 10 Conversations (`all10`)

| Arm | Cat 1–4 Acc (Wilson 95% CI) | Cat 1 | Cat 2 | Cat 3 | Cat 4 | Cat 5 Abstention (Wilson 95% CI) | Parse Fail |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat_m0_fts5_8k` (`8/10` convs, `n=1,226 / 360`)* | 82.06% [79.81, 84.10] | 69.01% | 81.64% | 39.47% | 91.04% | 62.22% [57.11, 67.08] | 0 |
| `smash_pull` (`all10`, `n=1,540 / 446`) | **87.92%** [86.20, 89.46] | 82.98% | 88.79% | 62.50% | 92.15% | 88.12% [84.78, 90.80] | 0 |
| `smash_pull_watchdog` (`all10`, `n=1,540 / 446`) | **87.73%** [85.99, 89.27] | 82.27% | 88.47% | 62.50% | 92.15% | **90.58%** [87.52, 92.96] | 0 |

*\*Note on budget cap: `smash_pull` and `smash_pull_watchdog` completed 100% of `all10` (1,986/1,986 items). `flat_m0_fts5_8k` completed 8/10 whole conversations (`dev5` 999/999 + `conv-44, 47, 48` 587/587 = 1,586 items) before halting cleanly at `$2.7181` to strictly preserve `CODE_CAP = $2.80` (`$0.0819` headroom remaining; the optional `zai/glm-5.3-flash` 200-Q slice was skipped for the same cap).*

### `dev5` vs `holdout5` Split Breakdown

| Arm | `dev5` Cat 1–4 (`n=762`) | `dev5` Cat 5 (`n=237`) | `holdout5` Cat 1–4 (`n=778`) | `holdout5` Cat 5 (`n=209`) |
| :--- | ---: | ---: | ---: | ---: |
| `flat_m0_fts5_8k` | 81.63% (`622/762`) | 62.45% (`148/237`) | 82.76% (`384/464`, 3 convs) | 61.79% (`76/123`, 3 convs) |
| `smash_pull` | 87.14% (`664/762`) | 88.19% (`209/237`) | 88.69% (`690/778`) | 88.04% (`184/209`) |
| `smash_pull_watchdog` | 87.14% (`664/762`) | **91.14%** (`216/237`) | 88.30% (`687/778`) | **89.95%** (`188/209`) |

### Paired Exact Two-Sided McNemar Comparisons

- **Internal (`all10` / shared)**:
  - `smash_pull` vs `flat_m0_fts5_8k` (`n=1,226` Cat 1–4): **+5.63 pp** (`+116/−47, p = 6.45e-8`); Cat 5 (`n=360`): **+25.56 pp** (`+102/−10, p = 2.41e-20`).
  - `smash_pull_watchdog` vs `flat_m0_fts5_8k` (`n=1,226` Cat 1–4): **+5.46 pp** (`+115/−48, p = 1.59e-7`); Cat 5 (`n=360`): **+28.61 pp** (`+109/−6, p = 1.43e-25`).
  - `smash_pull_watchdog` vs `smash_pull`: Cat 1–4 (`n=1,540`) **−0.19 pp** (`+0/−3, p = 0.25`); Cat 5 (`n=446`) **+2.47 pp** (`+11/−0, p = 0.00098`).
- **Against Cached `runs/official-parity/judge_grades_locomo.jsonl` (`n=1,540` Cat 1–4, identical `gpt-4o-mini-2024-07-18` judge)**:
  - `smash_pull_watchdog` vs `flat_rag_8k` (82.01%): **+5.71 pp** (`+154/−66, p = 2.78e-9`)
  - `smash_pull_watchdog` vs `gpt4omini_e2_8k` (82.34%): **+5.39 pp** (`+160/−77, p = 7.44e-8`)
  - `smash_pull_watchdog` vs `ds_e2_8k` (88.25%, dense embeddings): **−0.52 pp** (`+73/−81, p = 0.57`)
  - `smash_pull_watchdog` vs `ds_t1a_16k` (89.03%, dense embeddings + LLM decomp): **−1.30 pp** (`+72/−92, p = 0.14`)
  - `smash_pull_watchdog` vs `ds_cellD_full_context` (90.00%): **−2.27 pp** (`+71/−106, p = 0.010`)

## Verification & Spend Reconciliation

- Evaluation driver: [`locomo_u_eval.py`](locomo_u_eval.py); unit tests: `python3 -m unittest -v experiments/locomo-unified/test_locomo_unified.py` (17 tests, `$0` offline).
- Total spend (`runs/locomo-unified/ledger.jsonl`): **`$2.718093`** (`< $2.80` `CODE_CAP`, 13,088 calls: 10,171 `catsco/deepseek-flash` = `$2.505464`, 2,917 `openai/gpt-4o-mini-2024-07-18` = `$0.212629`).
- `experiments/beam-unified/cmd/catslog-graph/main.go` SHA-256 verified unchanged: `75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b`.
