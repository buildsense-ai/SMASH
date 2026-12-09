# LongMemEval-S 100% Unified Zero-Embedding `$0`-Write SMASH

Unifies **LongMemEval-S** (all 500 questions in `runs/longmemeval-data/longmemeval_s_cleaned.json`) onto the **Zero-Embedding `$0`-Write SMASH** architecture (`Scale-Branchless Pull + Silence-by-Default Watchdog`, turn-atomic `ReadReceipt`), evaluated on the pre-registered `seen-254` / `unseen-246` split (`experiments/official-parity/preregistration.json`) under the exact official `openai/gpt-4o-2024-08-06` `evaluate_qa.py` judge.

## Key Invariants
- **Zero External Embeddings & `$0` Write-Time Indexing**: Every haystack is indexed deterministically in Python + C-native SQLite FTS5 (`porter unicode61` + `_norm_u` digit/unit splitting + user-weighted BM25/IDF + native FTS5 prefix-stem fallback). Embedding endpoints and `.npz` vector caches are hard-blocked (`EmbeddingBlockedError`).
- **Turn-Atomic `ReadReceipt` Paging**: `read_turns(turn_indices, cursor=None)` delivers full verbatim `(User + Assistant)` exchange turns up to `24,000 B`/page (UTF-8 chunking only above `48,000 B`), eliminating `Opt A'`'s 200-byte neighbor truncation on `single-session-assistant`.
- **`L2` Session-Date Macro-Spine + `No-Step-0-Final`**: Step 0 provides `QUESTION_DATE`, chronological `L2` session-date lines (`B1..B_N` with user-turn IDF headline keywords), and top-6 FTS5 `QUESTION FRAME` previews; `final` is disallowed at `step == 0`. Tools: `search_m0`, `read_turns`, `scan_timeline`, `date_diff`.
- **Silence-by-Default Watchdog**: Off-loop check strictly over `M0` + question/date (`<= 400 B` 100%-verbatim-quote-verified cards; completely silent on `81.40%` of full-500 questions):
  - `(a) PREMISE_CHECK`: catches false-premise entity/role/location/attribute substitutions against `M0`.
  - `(b) CHRONOLOGY / ENUM`: deterministic `$0` multi-session anchor card + 1-step grounded verification over unread dated `M0` turns.
- **Flock-Safe Spend Ledger**: `runs/longmemeval-unified/ledger.jsonl` (`dry=True` by default, hard `CODE_CAP = $3.50` under `fcntl.flock`).

## Results Summary (`openai/gpt-4o-2024-08-06` Official Judge)

### Primary Reader (`catsco/deepseek-flash`, Full `500` Questions)

| Split | `flat_m0_fts5_16k` | `smash_pull` | `smash_pull_watchdog` | Watchdog Silence Rate |
|---|---:|---:|---:|---:|
| `seen-254` (dev) | 67.32% (171/254) | 92.52% (235/254) | **94.88% (241/254)** | 83.07% (211/254) |
| `unseen-246` (locked) | 69.11% (170/246) | **91.87% (226/246)** | 91.46% (225/246) | 79.67% (196/246) |
| **`full-500`** | **68.20% (341/500)** | **92.20% (461/500)** | **93.20% (466/500)** | **81.40% (407/500)** |
| Bootstrap 95% CI (`full-500`) | `[0.6400, 0.7220]` | `[0.8980, 0.9440]` | `[0.9100, 0.9520]` | — |

### Full-500 Category Breakdown (`smash_pull` / `smash_pull_watchdog` vs `flat_m0_fts5_16k`)

| Category | `n` | `flat_m0_fts5_16k` | `smash_pull` | `smash_pull_watchdog` |
|---|---:|---:|---:|---:|
| `knowledge-update` | 72 | 84.72% (61/72) | 98.61% (71/72) | **98.61% (71/72)** |
| `temporal-reasoning` | 127 | 59.84% (76/127) | 93.70% (119/127) | **93.70% (119/127)** |
| `multi-session` | 121 | 38.02% (46/121) | 87.60% (106/121) | **88.43% (107/121)** |
| `single-session-user` | 64 | 92.19% (59/64) | 96.88% (62/64) | **96.88% (62/64)** |
| `single-session-assistant` | 56 | 100.0% (56/56) | 98.21% (55/56) | **98.21% (55/56)** |
| `single-session-preference` | 30 | 46.67% (14/30) | **80.00% (24/30)** | 76.67% (23/30) |
| `abstention` | 30 | 96.67% (29/30) | 80.00% (24/30) | **96.67% (29/30)** |

### Guardrails
- `seen-254` Abstention: **29/30** (`>= 26/30` pass)
- `seen-254` SSA: **16/16** (`>= 15/16` pass)
- `seen-254` Watchdog false-abstention / answerable regressions vs `smash_pull`: **0** (`== 0` pass)
- `full-500` Abstention: **29/30** (`>= 26/30` pass)
- `full-500` SSA: **55/56** (`>= 54/56` pass)

### Paired Exact McNemar (`full-500`)
- `smash_pull_watchdog` vs `flat_m0_fts5_16k`: `+25.00 pp` (`132 vs 7`, `p = 5.17e-31`)
- `smash_pull` vs `flat_m0_fts5_16k`: `+24.00 pp` (`130 vs 10`, `p = 8.91e-28`)
- `smash_pull_watchdog` vs `smash_pull`: `+1.00 pp` (`7 vs 2`, `p = 0.1797`; on `seen-254`: `+2.36 pp`, `6 vs 0`, `p = 0.03125`)
- `smash_pull_watchdog` (zero embeddings, `$0` write) vs cached dense-embedding baselines:
  - vs `e2_dense_ds` (`84.40%`): `+8.80 pp` (`56 vs 12`, `p = 6.21e-08`; `unseen-246`: `+7.72 pp`, `p = 0.00188`)
  - vs `tier1_sota_optav2` (`83.60%`): `+9.60 pp` (`56 vs 8`, `p = 5.56e-10`; `unseen-246`: `+9.76 pp`, `p = 1.93e-05`)
  - vs `e2_dense_gpt4o` (`74.40%`): `+18.80 pp` (`102 vs 8`, `p = 6.84e-22`; `unseen-246`: `+19.51 pp`, `p = 1.10e-11`)

### Cross-Family Confirmation (`zai/glm-5.3-flash`, `heldout_subset.json`, `n=100`)
Ran on the 100-question `heldout_subset.json` slice to remain strictly under `CODE_CAP = $3.50`:
- `flat_m0_fts5_16k_glm`: **65.00% (65/100)**, Bootstrap 95% CI `[0.5600, 0.7400]`
- `smash_pull_watchdog_glm`: **89.00% (89/100)**, Bootstrap 95% CI `[0.8300, 0.9500]` (`KU=30/30`, `TR=25/30`, `MS=17/22`, `Abs=17/18`)
- Paired McNemar: `+24.00 pp` (`25 vs 1`, `p = 8.05e-07`); Watchdog silence rate `82.00%` (1 question `gpt4_7f6b06db` hit Z.ai `http_400 contentFilter 1301` in both arms and scored 0 in both).

### Gold-Session Inspection Recall & Ledger Reconciliation
- Gold-session inspection recall (`full-500`): `flat_m0_fts5_16k` **83.57%**, `smash_pull` **93.18%** (`read_turns`) / **96.64%** (with Step-0 frame), `smash_pull_watchdog` **93.26%** (`read_turns`) / **96.64%** (with Step-0 frame).
- Total settled spend across all runs: **`$2.5481`** (`CODE_CAP = $3.50`, headroom `$0.9519`):
  - `catsco/deepseek-flash`: `$1.6654`
  - `openai/gpt-4o-2024-08-06`: `$0.6303`
  - `zai/glm-5.3-flash`: `$0.2524`

## Files & Reproduction
- `lme_u_core.py`: zero-embedding M0 FTS5 store, `L2` macro-spine, turn-atomic `ReadReceipt`, `scan_timeline`, `date_diff`, Silence-by-Default Watchdog, flock-safe `Ledger`.
- `lme_u_eval.py`: CLI driver (`stage1`, `freeze`, `stage2`, `glm`, `report`).
- `run_glm_check.py`: cross-family `zai/glm-5.3-flash` runner importing frozen `lme_u_core`/`lme_u_eval`.
- `freeze.json`: SHA-256 lock and calibrated `seen-254` metrics.
- `reports/lme_s_unified_summary.json`: complete machine-readable report.
- `test_lme_unified.py`: 19 `$0` offline unit tests (`python3 -m unittest -v experiments/longmemeval-unified/test_lme_unified.py`).
