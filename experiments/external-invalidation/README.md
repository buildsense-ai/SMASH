# External Invalidation & Dependency-Cascade Benchmarks (`MEME v1.1` + `STALE`)

Third-party 2026 invalidation and dependency-cascade benchmark suite for **SMASH §§4.3–4.4**, evaluated across **both** `catsco/deepseek-flash` (`DeepSeek-V4.1-Flash`) and `zai/glm-5.3-flash` (`GLM-5.3-Flash`) under strict zero-leakage indexing, equal reader byte budgets, and a flock-safe pre-dispatch spend cap. Includes both the canonical slot-prompt run ([`reports/meme_v11_summary.json`](reports/meme_v11_summary.json)) and the zero-template generic prompt ablation ([`reports/meme_generic_ablation.json`](reports/meme_generic_ablation.json): **89.62% / 89.91%** vs. **51.02% / 51.75%** Generic Row-Level, `$0.28` total write across 100 episodes, 0 domain slot lists, 0 `"Uncertain"` templates).

## Directory Structure

- `ext_core.py` — Self-contained Python stdlib primitives: flock-safe `Ledger` (`dry=True` by default), lossless byte-pinned `M0` store with `Visible_T` SHA-256 verification, C-native SQLite FTS5 index, exact transitive `closure_bfs` (`Cl_T(S)` parity with `experiments/beam-unified/unified_pull.py`), horizon-indexed `resolve_smash_state_at_t` (`Cl_T(S)` + `W^↑_T` separation + `CountClosureAware` vs `CountRowLevel`), cross-cluster isolated batching, and paired exact McNemar + episode-cluster bootstrap 95% CIs.
- `meme_eval.py` — Zero-leakage **NeurIPS 2026 `MEME v1.1`** canonical harness (`runs/bench-recon/meme/meme_nofiller.json`: all 100 episodes, 684 post-change questions + 384 pre-change trivial-pass state checks across 3 arms $\times$ 2 models).
- `meme_generic_ablation.py` & [`reports/meme_generic_ablation.json`](reports/meme_generic_ablation.json) — Zero-domain-slot-list, zero-`"Uncertain"`-template generic prompt ablation on all 100 `MEME v1.1` episodes (`89.62% / 89.91%` vs. `51.02% / 51.75%` Generic Row-Level).
- `stale_eval.py` — Zero-leakage **`STALE`** harness (`runs/bench-recon/stale/T1_T2_400_FULL.json`: deterministic stratified split `seed=20260601` with 15 dev sanity instances and 100 unseen held-out instances [50 `T1` + 50 `T2` = 300 probes] across 2 arms $\times$ 2 models).
- `test_external.py` — Offline `$0.00` unit & invariant test suite (`Ledger.dry == True`).
- `reports/meme_v11_summary.json` — Complete `MEME v1.1` results, 95% cluster-bootstrap CIs, exact McNemar $p$-values, and phase/model spend breakdown.
- `reports/stale_summary.json` — Complete unseen `STALE holdout_100` results, 95% cluster-bootstrap CIs, exact McNemar $p$-values, Watchdog trigger rates, and cumulative spend breakdown.

## Running Offline `$0.00` Unit Tests

```bash
python3 -m unittest -v experiments/external-invalidation/test_external.py
```

## Reproducing Cached Benchmark Evaluations

```bash
# Benchmark 1: NeurIPS 2026 MEME v1.1 (100 episodes, 684 post-change questions x 3 arms x 2 models)
python3 experiments/external-invalidation/meme_eval.py --limit-episodes 100 \
  --out experiments/external-invalidation/reports/meme_v11_summary.json

# Benchmark 2: STALE unseen holdout_100 (50 T1 + 50 T2 = 300 probes x 2 arms x 2 models)
python3 experiments/external-invalidation/stale_eval.py --split holdout_100 \
  --out experiments/external-invalidation/reports/stale_summary.json
```

## Headline Summary

### 1. NeurIPS 2026 `MEME v1.1` (All 100 Episodes, 684 Post-Change Questions; Official Trivial-Pass-Filtered Accuracy)

| Model | Arm | Overall (95% CI) | Raw | `ER` (100) | `Agg` (100) | `Tr` (100) | `Del` (100) | `Cas` All / 1h / 2h (164) | `Abs` All / 1h / 2h (120) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DeepSeek-Flash` | `Substitutive-Summary / Flat-RAG` | **48.83%** [45.89, 51.69] | 51.46% | 100.0% | 55.0% | 64.0% | 73.0% | 23.8% / 24.0% / 23.4% | 2.5% / 1.1% / 6.7% |
| `DeepSeek-Flash` | `Row-Level State Store` | **50.73%** [48.70, 52.83] | 50.88% | 100.0% | 67.0% | 79.0% | 98.0% | 1.8% / 2.0% / 1.6% | 0.0% / 0.0% / 0.0% |
| `DeepSeek-Flash` | **`SMASH (M0 + Cl_T + W^↑_T)`** | **88.45%** [86.32, 90.51] | **88.89%** | **100.0%** | 63.0% | **79.0%** | **99.0%** | **92.1% / 90.0% / 95.3%** | **94.2% / 93.3% / 96.7%** |
| `GLM-5.3-Flash` | `Substitutive-Summary / Flat-RAG` | **52.19%** [49.11, 55.18] | 53.65% | 100.0% | 60.0% | 68.0% | 73.0% | 30.5% / 34.0% / 25.0% | 5.0% / 3.3% / 10.0% |
| `GLM-5.3-Flash` | `Row-Level State Store` | **51.46%** [49.42, 53.46] | 51.75% | 100.0% | 72.0% | 79.0% | 98.0% | 1.8% / 2.0% / 1.6% | 0.0% / 0.0% / 0.0% |
| `GLM-5.3-Flash` | **`SMASH (M0 + Cl_T + W^↑_T)`** | **88.45%** [86.20, 90.71] | **88.74%** | **100.0%** | 64.0% | 78.0% | **98.0%** | **94.5% / 93.0% / 96.9%** | **91.7% / 90.0% / 96.7%** |

- **`SMASH` vs `Row-Level`**: **`+37.72 pp`** on `DeepSeek-Flash` (`p = 3.83e-67`) and **`+36.99 pp`** on `GLM-5.3-Flash` (`p = 1.62e-62`).
- **`SMASH` vs `Flat-RAG`**: **`+39.62 pp`** on `DeepSeek-Flash` (`p = 5.35e-70`) and **`+36.26 pp`** on `GLM-5.3-Flash` (`p = 2.12e-60`).

### 2. `STALE` Unseen Frozen Confirmation (`holdout_100`: 50 `T1` + 50 `T2` = 300 Probes; Equal `8,800 B` Reader Budget)

| Model | Arm | Overall (95% CI) | `dim1` Validation (100) | `dim2` Stale Premise (100) | `dim3` Planning (100) | `T1` Direct (150) | `T2` Latent (150) |
|---|---|---:|---:|---:|---:|---:|---:|
| `DeepSeek-Flash` | `Flat M0 FTS5 RAG (Top-K)` | **40.00%** [33.67, 46.33] | 32.0% | 27.0% | 61.0% | 51.33% | 28.67% |
| `DeepSeek-Flash` | **`SMASH (D-Spine + Watchdog)`** | **75.67%** [69.00, 82.33] | **76.0%** (+44.0) | **74.0%** (+47.0) | **77.0%** (+16.0) | **84.00%** (+32.67) | **67.33%** (+38.67) |
| `GLM-5.3-Flash` | `Flat M0 FTS5 RAG (Top-K)` | **42.67%** [37.00, 49.00] | 34.0% | 33.0% | 61.0% | 53.33% | 32.00% |
| `GLM-5.3-Flash` | **`SMASH (D-Spine + Watchdog)`** | **78.00%** [71.67, 84.33] | **78.0%** (+44.0) | **80.0%** (+47.0) | **76.0%** (+15.0) | **82.67%** (+29.33) | **73.33%** (+41.33) |

- **`SMASH` vs `Flat M0 FTS5 RAG`**: **`+35.67 pp`** (`[+28.00, +43.33]`, `p = 2.94e-21`) on `DeepSeek-Flash` and **`+35.33 pp`** (`[+27.67, +42.67]`, `p = 5.17e-21`) on `GLM-5.3-Flash`.
