# LongMemEval-M (~500 Sessions, ~1.21M–1.5M Tokens): 100% Unified Zero-Embedding `$0`-Write SMASH

Evaluates **100% Unified Zero-Embedding `$0`-Write SMASH** (`Scale-Branchless Pull` + `Silence-by-Default Watchdog`, **0 external embeddings**, **`$0` write-time LLM cost**) on a locked **120-question unseen `LongMemEval-M` confirmation suite** under the **exact official pinned `openai/gpt-4o-2024-08-06` `evaluate_qa.py` judge**.

## 1. Corpus Geometry & Memory-Safe Streaming Extraction

`longmemeval_m_cleaned.json` (`2,737,100,077` bytes = `2.55 GiB`) was streamed once in 4 MB chunks (`O(single-object)` RAM via [`iter_json_array_stream`](lme_m_core.py)) into `runs/longmemeval-m/lme_m_135.jsonl` (`sha256: 767052ce...`):

- **`dev_15`** (`n = 15`, seed `20261209`): stratified from `seen_ids` in [`../longmemeval-unified/lme_split_prereg.json`](../longmemeval-unified/lme_split_prereg.json) (disjoint from `heldout_subset.json` and `unseen_ids`), covering all 6 `question_type`s (2 each) + 3 abstention (`_abs`) items.
- **`holdout_120`** (`n = 120`, 0 overlap with `dev_15`):
  - All **100 IDs** in `artifacts/p1-live-eval/longmemeval/heldout_subset.json` (`KU=30, TR=30, MS=22, Abs=18`) — enabling an exact paired `LongMemEval-S` (~40 sessions, ~115K tokens) vs `LongMemEval-M` (~476 sessions, ~1.21M–1.5M tokens) **10x-scale retention audit**.
  - Plus **20 stratified unseen single-session IDs** (`SSU=7, SSA=7, Pref=6`, seed `20261209`) from `unseen_ids` in [`../longmemeval-unified/lme_split_prereg.json`](../longmemeval-unified/lme_split_prereg.json).

| Split | `n` | Sessions (min / med / mean / max) | Messages (mean) | Paired Turns (mean) | Raw Text Bytes (mean) | Est. Tokens (`bytes/4` / `words×1.33`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `dev_15` | 15 | 468 / 474.0 / 474.5 / 482 | 4,858.5 | 2,449.2 | 4,780,233 B | 1,195,058 / 1,018,564 |
| `holdout_120` | 120 | 463 / 476.0 / 476.5 / 489 | 4,898.9 | 2,468.6 | 4,854,933 B | 1,213,733 / 1,034,169 |
| **`all_135`** | **135** | **463 / 476.0 / 476.3 / 489** | **4,894.4** | **2,466.5** | **4,846,633 B** | **1,211,658 / 1,032,435** |

Indexing each ~476-session haystack on-the-fly with C-native SQLite FTS5 (`m0` + `sess_fts`) and `$0` deterministic session spine took **115.4 ms/item** (`15.58s` total for all 135 items), with **0 embedding API calls** and **`$0` write-time LLM spend**.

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

### 4.3 Same-Scale Paid Dense Hybrid $\mathcal{M}_0$ Baseline & Paired 10×-Scale Retention ([`reports/lme_m_dense_hybrid_summary.json`](reports/lme_m_dense_hybrid_summary.json))

Evaluating a single-shot (`16,384 B` cap, matching `flat_m0_fts5_16k`) paid-embedding Dense Hybrid $\mathcal{M}_0$ baseline (`openai/text-embedding-3-small` + BM25 RRF, `$1.20` embedding spend, `30.3 s`/item indexing vs. `115.4 ms`/item `$0` local FTS5) directly on `holdout_120`:

| System | Scale | Embeddings / Write Cost | `holdout_120` Acc | 10× Retention (`LongMemEval-S` → `-M`) | Paired on `holdout_120` (McNemar $p$) |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Paid Dense Hybrid $\mathcal{M}_0$ (`DS-Flash`) | LME-M (~476 sess, 1.21M) | `text-embedding-3-small` (`$1.20`) | 69.17% (83/120) | **81.37%** (`85.00% → 69.17%`; `MS` `81.82% → 54.55%`) | Reference |
| Paid Dense Hybrid $\mathcal{M}_0$ (`GLM-5.3`) | LME-M (~476 sess, 1.21M) | `text-embedding-3-small` (shared) | 70.00% (84/120) | — | Reference (`GLM`) |
| `flat_m0_fts5_16k` (`DS-Flash`) | LME-M (~476 sess, 1.21M) | **0 embeddings / `$0`** | 57.50% (69/120) | 68.24% (`heldout_100`: `58/100`) | −11.67 pp vs. Dense |
| **`smash_pull` / `+watchdog` (`DS-Flash`)** | LME-M (~476 sess, 1.21M) | **0 embeddings / `$0`** | **84.17% (101/120)** | **94.39%** (`89.17% → 84.17%`, 120 IDs); **95.60%** (`91.00% → 87.00%`, 100 IDs) | **`+15.00 pp`** vs. paid Dense (`19W/1L`, **`p = 4.01e-5`**) |
| **`smash_pull_watchdog` (`GLM-5.3`)** | LME-M (~476 sess, 1.21M) | **0 embeddings / `$0`** | **79.17% (95/120)** | — | **`+9.17 pp`** vs. paid Dense (**`p = 0.0266`**) |

## 5. Ledger Reconciliation & Integrity Checks

- **Flock-safe Spend Ledger** (`runs/longmemeval-m/ledger.jsonl`):
  - **Total Settled USD**: **`$1.1180`** (under `CODE_CAP = $3.20`, `$2.0820` remaining; `1,865` settled rows, `1` failed retry).
  - `catsco/deepseek-flash`: `770` calls = `$0.4271`
  - `zai/glm-5.3-flash`: `449` calls = `$0.3194`
  - `openai/gpt-4o-2024-08-06` (Judge): `646` calls = `$0.3715`
- **`catslog-graph/main.go` SHA-256**: `75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b` (intact).
- **Evaluation Drivers**: [`lme_m_eval.py`](lme_m_eval.py) (zero-embedding SMASH evaluation, up to 6 rounds / `24 kB` per page), [`run_dense_hybrid_m0.py`](run_dense_hybrid_m0.py) (1-shot paid `text-embedding-3-small` Dense Hybrid $\mathcal{M}_0$ baseline: `69.17%` DS / `70.00%` GLM), [`run_iter_dense_agentic.py`](run_iter_dense_agentic.py) ([`reports/lme_m_iter_dense_summary.json`](reports/lme_m_iter_dense_summary.json): same-backbone 4-round, `16 kB`/page Iterative Dense+BM25 Hybrid Agentic RAG baseline without $\mathcal{D}$, scoring `80.00%` DS / `78.33%` GLM vs. `$0`-write 0-embedding SMASH **84.17%** DS / **79.17%** GLM at 6r/24k, `p = 0.38` on DS with `30.7%` fewer prompt tokens, `262.6×` faster indexing, and `5.7×–6.7×` lower single-query *K* = 1 cost / `1.49×–1.87×` lower query-only cost as *K* → ∞), and [`run_matched_4r16k.py`](run_matched_4r16k.py) ([`reports/lme_m_matched_4r16k_summary.json`](reports/lme_m_matched_4r16k_summary.json): strictly cap-matched 4-round, `16,000 B`/page SMASH control on `holdout_120`, reaching **85.83%** (`103/120`, `3.55` loop / `3.90` +branch steps, `2.55` tool calls, `49.2%–50.4%` fewer prompt tokens) on `DS-Flash` and **82.50%** +branch (`99/120`; **84.17%** / `101/120` loop; `2.42` / `2.78` steps, `1.43` tool calls, `66.8%–68.3%` fewer prompt tokens) on `GLM-5.3-Flash`, alongside full per-item step/call/token telemetry for both `6r/24k` and `4r/16k`).
- **Offline Unit Tests**: `python3 -m unittest -v experiments/longmemeval-m/test_lme_m.py experiments/longmemeval-m/test_matched_4r16k.py` — 20/20 PASS (`$0` dry mode).
