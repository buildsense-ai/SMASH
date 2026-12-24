# BEAM-10M Full 10-Conversation / 200-Probe Evaluation (`D_det + M0 FTS5 + Watchdog`)

Full 10-conversation, 200-probe **BEAM-10M** (~100M total corpus tokens across `conv_1`..`conv_10`) evaluation using a **`$0.00`-write-time-LLM, zero-embedding Deterministic Segmented-`L2` Spine ($`\mathcal{D}_{\text{det}}`$) + Turn-Atomic SQLite FTS5 $`\mathcal{M}_0`$ Pull + Silence-by-Default Watchdog** architecture over the Session Hypergraph $`\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D}_{\text{det}})`$.

## Why Deterministic $\mathcal{D}_{\text{det}}$ Replaces Multi-Wave LLM Diaries at 10M

In our 40-probe `conv_1..2` pilot (`runs/beam-r51-10m`, `runs/beam-r52b-10m`), 20-wave LLM diary synthesis cost `$6.82` at write time and suffered cross-subplan synonym merge collisions across 10 parallel subplans (`71.47` Per-Item / `67.94` Official in R51; `70.01` / `64.83` in R52b).

Instead, `experiments/beam-10m/` constructs $`\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D}_{\text{det}})`$ mechanically at **`$0.0000` write-time LLM cost** and **`0` external embeddings**:
1. **Lossless $\mathcal{M}_0$ SQLite FTS5 Substrate (`beam10m_core.py`, `beam10m_spine.py`)**: Indexes every turn losslessly (`user`, `asst`, `b_num`, `ti`, `_norm_u` unit-splitting) plus an `instr_fts` table over explicit User standing instructions/preferences.
2. **Deterministic Segmented-`L2` Spine ($\mathcal{D}_{\text{det}}$)**: Partitions each 10M conversation's 100 chronological batches (`B1..B100`) into `20` Macro-Epochs (`E01..E20`) and `500` `L1` sub-blocks (`S001..S500`), extracting verbatim quoted strings, proper nouns, versions, error names, and corpus TF-IDF terms into a `~15.9 KB` (`<= 28 KB`) prefix-cached `SPINE FRAME` (100% byte-identical across all 20 probes of a conversation).
3. **Pull Tools**: `browse_spine`, `list_matching_sessions`, `search_m0`, `read_turns` (turn-atomic `ReadReceipt`, 24 KB pages), `scan_timeline`, and `date_diff`.
4. **Silence-by-Default Watchdog (`beam10m_watchdog.py`)**: Stays silent (`77.5%` on full 200 probes; `85.0%` on `dev_40`) and fires only on `PREMISE` (false-premise veto), `ABSTAIN_RESCUE` (false-abstention rescue over $\mathcal{M}_0$), and `OMISSION` (`< 400 B` quote-pinned delta card for unread updates/siblings), with **0** Watchdog-induced false abstentions.

## Model & Judge Parity

- **Reader & Watchdog**: `zai/glm-5.3-flash` (`effort="max"`, `input=$0.15/1M, output=$0.50/1M, cache_read=$0.03/1M`)
- **Official BEAM Judge**: `catsco/deepseek-flash` via exact `experiments/beam-watchdog/beam_judge_io.py` rubric & EO Kendall-tau-b evaluator
- **Gateway**: `http://127.0.0.1:3425/v1/chat/completions`

## Headline Results

### 1. `dev_40` (`conv_1..2`, Head-to-Head vs 20-Wave LLM-Diary Pilot)

| System | Write LLM (USD) | Per-Item Mean | Official Macro-10 | ABS | IF | PF | TR | EO (item / tau) | False Abstentions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R52b 20-wave LLM Diary | — | 70.01 | 64.83 | 50.00 | 100.00 | 100.00 | 75.00 | 85.97 / 34.09 | 1 (`c2_tr_1`) |
| R51 20-wave LLM Diary | `$6.82` | 71.47 | 67.94 | 50.00 | 100.00 | 81.25 | 75.00 | 64.66 / 29.39 | 1 (`c2_tr_1`) |
| `smash_det_pull` (`$0` write) | **`$0.00`** | 71.13 | 67.84 | 75.00 | 100.00 | 100.00 | 87.50 | 64.26 / 31.33 | 1 (`c1_ku_0`) |
| `smash_det_pull_plus_watchdog` | **`$0.00`** | **73.63** | **70.34** | **100.00** | **100.00** | **100.00** | **87.50** | 64.26 / 31.33 | **0 (0.0%)** |

### 2. Frozen `heldout_160` (`conv_3..10`, Virgin) & `full_200` (`conv_1..10`, ~100M Tokens)

| Split & Arm | Probes | Per-Item Mean | Official Macro-10 | 9-Cat ex-EO | ABS | CR | EO (item / tau) | IE | IF | KU | MSR | PF | SUM | TR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `heldout_160` `M0-FTS5` (multi-step, no $\mathcal{D}_{\text{det}}$) | 160 | 67.79 | 64.64 | — | — | — | — | — | — | — | — | — | — | — |
| `heldout_160` Pull | 160 | 67.51 | 64.01 | 68.15 | 62.50 | 62.50 | 61.81 / 26.78 | 82.81 | 93.75 | 87.50 | 28.12 | 73.96 | 59.67 | 62.50 |
| `heldout_160` Pull + Watchdog | 160 | **67.98** | **64.48** | **68.67** | **68.75** | 62.50 | 61.81 / 26.78 | 81.25 | 93.75 | 87.50 | 28.12 | 73.96 | 59.67 | 62.50 |
| `full_200` `M0-FTS5` (multi-step, no $\mathcal{D}_{\text{det}}$) | 200 | 68.41 | 65.47 | — | 65.00 | — | — | — | — | **95.00** | **34.92** | 68.33 | — | — |
| `full_200` Pull | 200 | 68.24 | 64.78 | 68.90 | 65.00 | 62.50 | 62.30 / 27.69 | 76.25 | 95.00 | 82.50 | 32.50 | 79.17 | 59.65 | 67.50 |
| `full_200` Pull + Watchdog | 200 | **69.11** | **65.65** | **69.87** | **75.00** | 62.50 | 62.30 / 27.69 | 75.00 | 95.00 | 82.50 | 32.50 | **79.17** | 59.65 | 67.50 |

- **Same-backbone multi-step `M0-FTS5` comparison ([`reports/beam_10m_m0_fts5_summary.json`](./reports/beam_10m_m0_fts5_summary.json))**: At $10^7$ tokens, `$0` $\mathcal{D}_{\text{det}}$ statistically ties multi-step `M0-FTS5` in overall accuracy (`67.98 vs 67.79` on `heldout_160`, cluster 95% CI `[−4.28, +4.24] pp`; `69.11 vs 68.41` on `full_200`) while raising KV prefix-cache hits by **`+24.7 pp`** (`38.7% → 63.5%`) and lifting `PF` (`+10.8 pp`) and `ABS` (`+10.0 pp`).

- **Telemetry (`full_200`)**: `63.48%` KV-cache hit rate (`10,615,744 / 16,723,376` prompt tokens cached), `4.73` mean reader steps (`3.73` tool calls), `0` forced finals, `15,897.2 B` mean `SPINE FRAME` size.
- **Watchdog (`full_200`)**: `77.5%` silent (`155/200`), `22.5%` triggered (`45/200`), `7/200` edited (`+0.87 pp` Per-Item Mean, `0` Watchdog-induced false abstentions).
- **Cost (`runs/beam-10m-det/ledger.jsonl`)**: `$0.0000` write-time LLM, `$2.0037` final Pull reader cost across 200 probes (`$0.4483` `dev_40` + `$1.5553` `heldout_160`), `$3.3612` total cumulative spend across all dev iterations, held-out evaluation, Watchdog, and DeepSeek judging.

## Files & Reproduction

- [freeze.json](./freeze.json) — Locked parameters & signatures before `heldout_160`
- [run_beam10m.py](./run_beam10m.py) & [test_beam_10m.py](./test_beam_10m.py) — `$0` $\mathcal{D}_{\text{det}}$ evaluation runner & offline unit tests
- [run_m0_fts5_baseline.py](./run_m0_fts5_baseline.py) & [reports/beam_10m_m0_fts5_summary.json](./reports/beam_10m_m0_fts5_summary.json) — Same-backbone multi-step `M0-FTS5` baseline (`--dry-check` / `--live`)
- [reports/beam_10m_summary.json](./reports/beam_10m_summary.json) — Full summary report (`dev_40`, `heldout_160`, `full_200`, telemetry, spend)
- [reports/per_item_grades.json](./reports/per_item_grades.json) — Sanitized `smash.per_item_grades.v1` file for all 200 probes
- [remedy_sql_aggregate.py](./remedy_sql_aggregate.py), [test_sql_remedy.py](./test_sql_remedy.py) & [reports/beam_10m_sql_remedy_summary.json](./reports/beam_10m_sql_remedy_summary.json) — Post-hoc Section 6 boundary-remedy ablation (`MSR` + `KU`, 40 probes across `dev_40` + `heldout_160`, `$0.3619` spend): adding `$0` deterministic SQLite exhaustive scan (`aggregate_m0_turns` + `AggregateReceipt`) lifts `KU` via `latest_first` ordering (`full_200` `82.50% -> 88.75%`, `+6.25 pp`; `dev_40` `62.50% -> 87.50%`; `heldout_160` `87.50% -> 89.06%`), whereas flat lexical scanning without $\mathcal{D}$ sub-plan/`corrects` filtering over-sums homonymous drafts on `MSR` (`heldout_160` `28.12% -> 24.17%`), showing that homonymous drafts must be partitioned by typed sub-plan/slot and resolved along `corrects` chains before `CountClosureAware` aggregates over $\mathcal{H} \setminus W^{\uparrow}_T$

```bash
# Offline $0 verification & unit tests
python3 -m unittest discover -s experiments/beam-10m -p "test_*.py" -v
python3 -I experiments/beam-10m/run_beam10m.py verify-spine

# Live evaluation (requires an OpenAI-compatible gateway such as reproduce/gateway/router.py)
python3 -I experiments/beam-10m/run_beam10m.py dev-40 --live
python3 -I experiments/beam-10m/run_beam10m.py freeze
python3 -I experiments/beam-10m/run_beam10m.py heldout-160 --live
python3 -I experiments/beam-10m/run_beam10m.py report
```
