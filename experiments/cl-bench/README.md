# SMASH-CL: Session-Hypergraph Continual Learning on CL-Bench (6 Environments)

Unified, **strictly domain-agnostic, zero-leakage** evaluation of SMASH's Session-Hypergraph Continual Learning architecture ($`\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})`$) across all 6 Continual Learning Bench (CL-Bench) environments on `catsco/deepseek-flash`.

## Headline Results (6 Environments, 301 Paired Instances)

| System | Backbone | Norm. Reward | Norm. Gain | Protocol / Notes |
|---|---|---:|---:|---|
| **SMASH-CL ($`\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})`$)** | `catsco/deepseek-flash` | **0.3593** | **0.3298** | 1 full rollout + paired stateless baseline (`n=301`); leak-free `codebase_adaptation` |
| Official `ICL` (same backbone) | `catsco/deepseek-flash` | 0.3355 | 0.2896 | 1 full rollout + paired stateless baseline (`n=301`); leak-free `codebase_adaptation` |
| Official Leaderboard #1 (`ICL`) | `Claude Sonnet 4.6` | 0.1960 | 0.2406 | Official 5-run reference (`$30.43`) |
| Official Leaderboard #2 (`ICL`) | `GPT-5.4` | 0.1890 | 0.1890 | Official 5-run reference (`$18.39`) |
| Official Leaderboard #3 (`Claude Code`) | `Sonnet 4.6` | 0.1855 | 0.2414 | Official 5-run reference (`$38.60`) |
| Official Leaderboard #5 (`Mem0`) | `GPT-5.4` | 0.1481 | 0.2237 | Official 5-run reference (`$18.34`) |
| Official `ACE` | `GPT-5.4` | 0.0647 | 0.0816 | Official 5-run reference |

### Per-Environment Breakdown (`catsco/deepseek-flash`)

| Environment ($n$) | Stateless (SMASH / ICL) | Official `ICL` | **SMASH-CL** | Norm. Reward (ICL / SMASH) | Norm. Gain (ICL / SMASH) | Hypergraph $\mathcal{D}$ (`nodes` / `corrects` / `requires` / `supplements`) |
|---|---:|---:|---:|---:|---:|---|
| `sales_prediction` (12) | 5.887 / 5.825 | 8.219 | **10.893** | 0.4094 / **0.8271** | 0.3876 / **0.8189** | 60 / 16 / 9 / 34 (`11/11` reflected) |
| `codebase_adaptation` (19, leak-free) | 11.500 / 10.225 | **15.350** | 14.750 | **0.6178** / 0.5550 | **0.5840** / 0.4333 | 100 / 5 / 15 / 50 (`18/18` reflected) |
| `blind_spectrum_monitoring` (90) | 19.760 / 19.760 | **55.105** | 49.832 | **0.5032** / 0.4281 | **0.5032** / 0.4281 | 146 / 3 / 2 / 130 (`88/89` reflected) |
| `database_exploration` (40) | 4.534 / 6.467 | 15.467 | **17.733** | 0.2882 / **0.3540** | 0.2684 / **0.3722** | 196 / 18 / 23 / 79 (`39/39` reflected) |
| `cohort_studies` (20) | 0.379 / 0.497 | **0.833** | 0.278 | **0.2784** / 0.1123 | **0.1223** / -0.0355 | 100 / 11 / 4 / 64 (`19/19` reflected) |
| `exploitable_poker` (120) | 54.000 / 173.100 | **49.400** | 12.500 | **-0.0838** / -0.1205 | -0.1281 / **-0.0383** | 422 / 13 / 63 / 337 (`103` reflected) |
| **6-Env Macro Mean** | — | — | — | 0.3355 / **0.3593** | 0.2896 / **0.3298** | **1,024 nodes / 66 `corrects` / 116 `requires` / 694 `supplements`** |

- Across `n=301` paired instances vs its own `Stateless` baseline, `SMASH-CL` achieves `178 wins / 50 losses / 73 ties` (`mean normalized delta = +0.1546`, 95% bootstrap CI `[0.1101, 0.1991]`, `p < 1e-6`).
- On `sales_prediction`, `SMASH-CL` doubles same-backbone `ICL` (`0.8271` vs `0.4094`, `11/12` wins, `p = 0.0029`) and beats `ICL · Claude Sonnet 4.6` (`0.6904`).
- On `database_exploration`, `SMASH-CL` beats both same-backbone `ICL` (`0.3540` vs `0.2882`) and `Mem0 · GPT-5.4` (`0.3397`).

## Architecture ($`\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})`$)

1. **$\mathcal{M}_0 + \mathcal{E}$ (`EpisodeStore`, `$0` write-time LLM)**: Losslessly persists every `(query, action, feedback)` turn with SHA-256 integrity digests in SQLite + FTS5 (`turns_fts`), plus mechanical execution hyperedges (`exec_edges`) classifying each step into `terminal_outcome`, `clean_observation`, `error_or_failure`, or `redundant_retry`.
2. **$\mathcal{D}$ (`SessionHypergraph` + Fail-Closed Closure $\mathrm{Cl}_T$)**: Extracts episode-anchored nodes (`VERIFIED` / `FALSIFIED` with verified transcript quotes & turn indices) and typed hyperedges (`corrects`, `requires`, `supplements`). Fail-closed closure $\mathrm{Cl}_T$ demotes `corrects`-superseded hypotheses into explicit `[FALSIFIED — DO NOT REPEAT]` contrastive warnings while recursively pulling `requires` / `supplements` closures without ever resurrecting a falsified node.
3. **Non-Substitutive Dual Assembly**: Delivers **Block 1** (Hypergraph Frontier $\mathcal{D}$ & Contrastive Watchdogs, `<= 8,000` chars) alongside **Block 2** (FTS5-matched + recent $\mathcal{E}$-filtered verbatim $\mathcal{M}_0$ evidence, `<= 180,000` chars), plus a `$0` local mid-episode error watchdog (`lookup_watchdog_hint`).

## Integrity & Reproducibility

- **Zero Domain Prompts**: `test_smash_cl.py::TestZeroDomainLeakage` verifies zero task names or domain keywords exist in `smash_cl.py` or `SmashCLSystem`.
- **Leak-Free `codebase_adaptation`**: `clbench_leakfree.py` strips all refs, tags, reflogs, and unreachable commits from every agent Docker container and verifies `refs=0 extra=0 orphan_commits=0` (`LEAKFREE_OK`) fail-closed before episode 1.
- **Ledger & Recompute**: Every API call is logged in `runs/cl-bench-hypergraph/ledger.jsonl` (`10,775` total calls including `8` recovered empty-content retries, `0` failed calls, `$11.45` total USD across all pilot + final runs). Recompute all summary metrics at `$0` cost via `python3 -m unittest discover -s experiments/cl-bench -p "test_*.py"`.

## Files

- [smash_cl.py](smash_cl.py) — Session-Hypergraph engine ($\mathcal{M}_0$, $\mathcal{E}$, $\mathcal{D}$, $\mathrm{Cl}_T$, non-substitutive assembly, watchdog)
- [smash_cl_guard.py](smash_cl_guard.py) — Model allowlist, cross-process FIFO slot pool, empty-content retry, spend cap, JSONL ledger
- [clbench_leakfree.py](clbench_leakfree.py) — Fail-closed per-instance git-history stripping for `codebase_adaptation`
- [clbench_run.py](clbench_run.py) — Guarded CLI entrypoint & worker `sitecustomize` shim
- [aggregate_report.py](aggregate_report.py) — Viewer artifact & ledger aggregator
- [test_smash_cl.py](test_smash_cl.py) — Offline unit & `$0` recompute test suite
- [PROTOCOL.md](PROTOCOL.md) — Exact formulas, concurrency/leak-strip invariants, and run accounting
- [reports/cl_bench_summary.json](reports/cl_bench_summary.json) — Complete 6-environment summary & paired statistics
- [reports/per_item_grades.json](reports/per_item_grades.json) — Per-instance grades (`smash.per_item_grades.v1`, `n=301`)
- [remedy_regime_audit.py](remedy_regime_audit.py), [test_cl_remedy.py](test_cl_remedy.py) & [reports/cl_bench_remedy_summary.json](reports/cl_bench_remedy_summary.json) — `$0` post-hoc Section 6 boundary-remedy audit: (1) single-window token-thresholded (`<= 110K` tokens: macro Norm. Reward `0.3670`) and overflow-triggered (`has_truncated == False`: macro Norm. Reward `0.3775`, `+0.0419` vs. `ICL`) full-log passthrough, and (2) sliding recency-decay window (`W = 8` episodes) on 120-hand `exploitable_poker`, cutting post-warmup cross-opponent rule contamination in $\mathrm{Cl}_T$ from **`33.54%` (`706/2,105` nodes across `84/84` post-switch hands) → `0.73%` (`6/826`)**
