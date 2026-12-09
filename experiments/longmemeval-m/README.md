# LongMemEval-M (~500 Sessions, ~1.21M–1.5M Tokens): 100% Unified Zero-Embedding `$0`-Write SMASH

Evaluates **100% Unified Zero-Embedding `$0`-Write SMASH** (`Scale-Branchless Pull` + `Silence-by-Default Watchdog`, **0 external embeddings**, **$0 write-time LLM cost**) on a locked **120-question unseen `LongMemEval-M` confirmation suite** under the **exact official pinned `openai/gpt-4o-2024-08-06` `evaluate_qa.py` judge**.

## 1. Corpus Geometry & Memory-Safe Streaming Extraction

`longmemeval_m_cleaned.json` (`2,737,100,077` bytes = `2.55 GiB`) was streamed once in 4 MB chunks (`O(single-object)` RAM via [`iter_json_array_stream`](lme_m_core.py)) into `runs/longmemeval-m/lme_m_135.jsonl` (`sha256: 767052ce...`):

- **`dev_15`** (`n = 15`, seed `20261209`): stratified from `seen_ids` in `experiments/official-parity/preregistration.json` (disjoint from `heldout_subset.json` and `unseen_ids`), covering all 6 `question_type`s (2 each) + 3 abstention (`_abs`) items.
- **`holdout_120`** (`n = 120`, 0 overlap with `dev_15`):
  - All **100 IDs** in `artifacts/p1-live-eval/longmemeval/heldout_subset.json` (`KU=30, TR=30, MS=22, Abs=18`) — enabling an exact paired `LongMemEval-S` (~40 sessions, ~115K tokens) vs `LongMemEval-M` (~476 sessions, ~1.21M–1.5M tokens) **10x-scale retention audit**.
  - Plus **20 stratified unseen single-session IDs** (`SSU=7, SSA=7, Pref=6`, seed `20261209`) from `unseen_ids` in `preregistration.json`.

| Split | `n` | Sessions (min / med / mean / max) | Messages (mean) | Paired Turns (mean) | Raw Text Bytes (mean) | Est. Tokens (`bytes/4` / `words×1.33`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `dev_15` | 15 | 468 / 474.0 / 474.5 / 482 | 4,858.5 | 2,449.2 | 4,780,233 B | 1,195,058 / 1,018,564 |
| `holdout_120` | 120 | 463 / 476.0 / 476.5 / 489 | 4,898.9 | 2,468.6 | 4,854,933 B | 1,213,733 / 1,034,169 |
| **`all_135`** | **135** | **463 / 476.0 / 476.3 / 489** | **4,894.4** | **2,466.5** | **4,846,633 B** | **1,211,658 / 1,032,435** |

Indexing each ~476-session haystack on-the-fly with C-native SQLite FTS5 (`m0` + `sess_fts`) and `$0` deterministic session spine took **115.4 ms/item** (`15.58s` total for all 135 items), with **0 embedding API calls** and **$0 write-time LLM spend**.

## 2. Scale-Branchless Architecture (3 Paired Arms)

1. **Arm 0 (`flat_m0_fts5_16k`)**: Single-shot `$0`-write C-native SQLite FTS5 (`_norm_u`, user-weighted BM25 + per-term FTS5 IDF RRF + date-window boost), ±1 same-session neighbor packing up to `16,384 B`, single-pass reader.
2. **Arm 1 (`smash_pull`)**: Scale-Branchless Unified SMASH Pull (`0` scale branches):
   - Driven strictly by rendered byte budget (`bytes(L1) <= 96,000 B`): on all `135/135` LongMemEval-M items (`L1` = `139,229–149,496 B > 96,000 B`), `l1_inline` automatically switches to `False` and renders a compact **`SPINE FRAME`** (full timeline date range + top-25 query/date-matched session spine lines) + top-6 FTS5 **`QUESTION FRAME`** turn previews.
   - Up to `6` in-loop tool rounds (`No-Step-0-Final`): `search_m0` (with optional `date_from`/`date_to` and `scope`), `read_turns` (turn-atomic `ReadReceipt` up to `24,000 B`/page, UTF-8 chunking for >48 KB SSA turns, `include_session` option), `scan_timeline` (`<= 32,000 B`), and `date_diff`.
3. **Arm 2 (`smash_pull_watchdog`)**: Off-loop **Silence-by-Default Watchdog** strictly over pinned `M0` turns + `question` / `question_date`. Silent (`$0` extra, 0 bytes injected) on clear single-session hits; fires ONLY on multi-session enumeration gaps, multi-date knowledge-update chains, or false-premise abstention traps, with programmatic **100%-verbatim-quote verification** for `<= 400 B` (`<= 396 B`) delta cards.

## 3. Stage 1 (`dev_15`) Calibration Gate (Frozen in [`freeze.json`](freeze.json))

| Arm (`catsco/deepseek-flash`) | Accuracy | 95% Wilson CI | Watchdog Silence | False-Abs Regressions |
| :--- | ---: | :--- | ---: | ---: |
| `flat_m0_fts5_16k` | 53.33% (8/15) | [30.1%, 75.2%] | — | — |
| `smash_pull` | **93.33% (14/15)** | [70.2%, 98.8%] | — | — |
| `smash_pull_watchdog` | **93.33% (14/15)** | [70.2%, 98.8%] | 80.0% (12/15) | **0** |

Gate passed (`pass: true`) at `$0.0728` cumulative spend before any `holdout_120` API call.

## 4. Stage 2 (`holdout_120`) Locked Confirmation Results

Official Judge: `openai/gpt-4o-2024-08-06` (`temperature=0, max_tokens=10`, model suffix asserted on every call). Report: [`reports/lme_m_unified_summary.json`](reports/lme_m_unified_summary.json).

### 4.1 Overall `holdout_120` (`n = 120`, ~476.5 sessions, ~1.21M+ tokens)

| Model | Arm | Accuracy | 95% Wilson CI | Paired vs `flat_m0_fts5_16k` (Bootstrap 95% CI, McNemar $p$) |
| :--- | :--- | ---: | :--- | :--- |
| `catsco/deepseek-flash` | `flat_m0_fts5_16k` | 57.50% (69/120) | [48.6%, 66.0%] | — |
| `catsco/deepseek-flash` | `smash_pull` | **84.17% (101/120)** | [76.6%, 89.6%] | **+26.67 pp** `[+17.50, +35.83]`, 35 vs 3, **`p = 6.68e-8`** |
| `catsco/deepseek-flash` | `smash_pull_watchdog` | **84.17% (101/120)** | [76.6%, 89.6%] | **+26.67 pp** `[+17.50, +35.83]`, 35 vs 3, **`p = 6.68e-8`** (`67.5%` silent) |
| `zai/glm-5.3-flash` | `flat_m0_fts5_16k` | 57.50% (69/120) | [48.6%, 66.0%] | — |
| `zai/glm-5.3-flash` | `smash_pull_watchdog` | **79.17% (95/120)** | [71.1%, 85.5%] | **+21.67 pp** `[+14.17, +29.17]`, 27 vs 1, **`p = 2.16e-7`** (`66.7%` silent, 3 edits) |

### 4.2 Per-Category Breakdown (`holdout_120`)

| Category | `n` | LME-S `E2` (DS, paid emb) | LME-M `flat` (DS) | LME-M `smash_pull` (DS) | LME-M `flat` (GLM) | LME-M `smash_pull_watchdog` (GLM) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `KU` (knowledge-update) | 30 | 96.67% (29/30) | 80.00% (24/30) | **90.00% (27/30)** | 80.00% (24/30) | **96.67% (29/30)** |
| `TR` (temporal-reasoning) | 30 | 76.67% (23/30) | 43.33% (13/30) | **86.67% (26/30)** | 40.00% (12/30) | **73.33% (22/30)** |
| `MS` (multi-session) | 22 | 81.82% (18/22) | 22.73% (5/22) | **77.27% (17/22)** | 27.27% (6/22) | **59.09% (13/22)** |
| `SSU` (single-session-user) | 7 | 85.71% (6/7) | 71.43% (5/7) | **85.71% (6/7)** | 57.14% (4/7) | **71.43% (5/7)** |
| `SSA` (single-session-assistant) | 7 | 100.00% (7/7) | 85.71% (6/7) | **100.00% (7/7)** | 85.71% (6/7) | **100.00% (7/7)** |
| `Pref` (single-session-pref) | 6 | 66.67% (4/6) | 0.00% (0/6) | 16.67% (1/6) | 0.00% (0/6) | **33.33% (2/6)** |
| `Abs` (abstention) | 18 | 83.33% (15/18) | 88.89% (16/18) | **94.44% (17/18)** | 94.44% (17/18) | **94.44% (17/18)** |

### 4.3 Exact Paired 10x-Scale Retention (`LongMemEval-S` -> `LongMemEval-M` on `heldout_subset.json`, `n = 100`)

| System | Scale | Embeddings / Write Cost | `heldout_100` Acc | Retention vs LME-S `E2` | Paired vs LME-S `E2` (McNemar $p$) |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `E2` (`deepseek-flash`) | LME-S (~40 sess, ~115K) | `text-embedding-3-small` | 85.00% (85/100) | 100.0% (ref) | — |
| `flat_m0_fts5_16k` (DS) | LME-M (~476 sess, ~1.21M+) | **0 embeddings / $0** | 58.00% (58/100) | **68.24%** | −27.0 pp `[-36.0, -18.0]`, `p = 4.63e-7` |
| `smash_pull` / `+watchdog` (DS) | LME-M (~476 sess, ~1.21M+) | **0 embeddings / $0** | **87.00% (87/100)** | **102.35%** | **+2.0 pp** `[-5.0, +9.0]`, 8 vs 6, `p = 0.791` |

## 5. Ledger Reconciliation & Integrity Checks

- **Flock-safe Spend Ledger** (`runs/longmemeval-m/ledger.jsonl`):
  - **Total Settled USD**: **`$1.1180`** (under `CODE_CAP = $3.20`, `$2.0820` remaining; `1,865` settled rows, `1` failed retry).
  - `catsco/deepseek-flash`: `770` calls = `$0.4271`
  - `zai/glm-5.3-flash`: `449` calls = `$0.3194`
  - `openai/gpt-4o-2024-08-06` (Judge): `646` calls = `$0.3715`
- **`catslog-graph/main.go` SHA-256**: `75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b` (intact).
- **Offline Unit Tests**: `python3 -m unittest -v experiments/longmemeval-m/test_lme_m.py` — 17/17 PASS (`$0` dry mode).
