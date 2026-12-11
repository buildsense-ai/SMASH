# `experiments/beam-watchdog` — Apples-to-Apples `$0`-Write `M0-FTS5 Pull` Baseline & Silence-by-Default Post-Pull Watchdog Branch

Resolves two key architectural questions on the **480 Virgin Held-Out BEAM probes** (`100K c11–c20` [200p], `500K c30,c21,c34,c35` [80p], `1M HO10` [200p]) under identical reader (`zai/glm-5.3-flash`, `effort="max"`) and official BEAM judge (`catsco/deepseek-flash`) conditions:

1. **Gap 1 — Isolated Contribution of Layer `D` (`D-Spine + O(active) Pins + Cl_T(S)`) on the Exact Same `GLM-5.3-Flash (max)` Reader**:
   Evaluates an exact same-backbone `$0`-Write `M0-FTS5 Pull` baseline (same C-native SQLite FTS5 `search_m0` with `_norm_u` + `_tiered_toks` + user-weighted BM25/IDF RRF, turn-atomic `read_turns`, `M0`-only batch-stratified user timeline `scan_timeline`, `date_diff`, `No-Step-0-Final`, and `QUESTION FRAME`, **without** any Layer `D` hierarchical `L2`/`L1` Diary index, `O(active)` pins, `inspect_d_closure`, or `scan_d_all`) across all **480 Virgin Held-Out probes**.
2. **Gap 2 — Rehabilitating the Asynchronous Branch via a Silence-by-Default Post-Pull Watchdog Branch (`SMASH Pull + Watchdog`)**:
   Replaces noisy Always-On Step-0 Push (`10:1–24:1` distractor injection on 100% of probes) and broad 37.5%-triggered post-draft verifiers with an off-loop **Silence-by-Default Watchdog Branch** (`91.92%` silent on Dev 260, `94.58%` silent on Virgin 480) that triggers isolated scratch-context verification **only** on deterministic structural premise/omission flags, validated against a strict pre-registered Hard Dev Gate (`<= 1.0%` false abstentions, net positive lift) on `260` cached dev probes before one-pass confirmatory execution on Virgin 480.

---

## 1. Headline Results Across All 480 Virgin Held-Out Probes

*(All scores formatted as **`Per-Item / Official`** (`9-Cat ex-EO` shown separately). Paired bootstrap CIs use `B = 10,000` conversation-cluster resamples at `seed = 0`.)*

| Split (`Probes`, `Convs`) | `Hist / Push / catslog` (`DeepSeek-V4.1-Flash`) | **`$0`-Write `M0-FTS5 Pull` (`GLM-5.3-Flash max`)** | **`SMASH Pull` (`GLM-5.3-Flash max`)** | **`SMASH Pull + Watchdog` (`GLM-5.3-Flash max`)** | `9-Cat` (`M0` -> `Pull` -> `+WD`) | Watchdog Silent % (`Edits`) |
|---|---:|---:|---:|---:|---:|---:|
| **Virgin `100K c11–c20`** (`200p`, `10c`) | `80.43 / 76.95` | `79.22 / 75.85` | **`80.49 / 77.65`** | **`80.49 / 77.65`** | `81.26 -> 82.04 -> 82.04` | `96.00%` (`0`) |
| **Virgin `500K H500`** (`80p`, `4c`) | `72.78 / 70.99` | `73.83 / 72.11` | **`75.80 / 73.70`** | **`75.80 / 73.70`** | `77.27 -> 79.54 -> 79.54` | `92.50%` (`0`) |
| **Virgin `1M HO10`** (`200p`, `10c`) | `76.55 / 72.02` | `77.85 / 73.26` | **`81.05 / 76.20`** | **`81.55 / 76.70`** | `78.59 -> 81.93 -> 82.48` | `94.00%` (`1`) |
| **All-3-Scale Virgin Pooled** (`480p`, `24c`) | `77.54 / 73.90` | `77.75 / 74.15` | **`79.94 / 76.39`** | **`80.15 / 76.59`** | `79.48 -> 81.58 -> 81.81` | **`94.58%`** (`1`) |

### Paired Deltas & Conversation-Cluster 95% Bootstrap CIs (`B = 10,000`, `seed = 0`)

| Comparison Pair | Split | `Δ Per-Item` | **Cluster 95% CI (`Item`)** | `Δ Official` | **Cluster 95% CI (`Off`)** | `Δ 9-Cat` | `W / L / T` (`Item`) |
|---|---|---:|---|---:|---|---:|---:|
| **1. `SMASH Pull` vs `$0`-Write `M0-FTS5 Pull`** *(Same `GLM-5.3-Flash max`)* | `100K` (`200p`) | **`+1.27`** | `[-1.98, +4.62]` | **`+1.80`** | `[-1.21, +4.99]` | `+0.78` | `43 / 27 / 130` |
| | `500K` (`80p`) | **`+1.97`** | `[-2.46, +7.32]` | **`+1.59`** | `[-2.37, +5.56]` | `+2.27` | `11 / 13 / 56` |
| | `1M` (`200p`) | **`+3.20`** | **`[+1.11, +5.32]`** | **`+2.94`** | **`[+0.93, +5.03]`** | **`+3.34`** | `48 / 25 / 127` |
| | **Pooled (`480p`)** | **`+2.19`** | **`[+0.31, +4.08]`** | **`+2.24`** | **`[+0.56, +3.93]`** | **`+2.10`** | `102 / 65 / 313` |
| | *Equal-Scale 3-Split* | **`+2.15`** | **`[+0.09, +4.42]`** | **`+2.11`** | **`[+0.33, +3.93]`** | — | `102 / 65 / 313` |
| **2. `SMASH Pull + Watchdog` vs `SMASH Pull`** *(Locked One-Pass)* | `100K` (`200p`) | `0.00` | `[0.00, 0.00]` | `0.00` | `[0.00, 0.00]` | `0.00` | `0 / 0 / 200` |
| | `500K` (`80p`) | `0.00` | `[0.00, 0.00]` | `0.00` | `[0.00, 0.00]` | `0.00` | `0 / 0 / 80` |
| | `1M` (`200p`) | **`+0.50`** | `[0.00, +1.50]` | **`+0.50`** | `[0.00, +1.50]` | `+0.55` | `1 / 0 / 199` |
| | **Pooled (`480p`)** | **`+0.21`** | `[0.00, +0.62]` | **`+0.20`** | `[0.00, +0.62]` | `+0.23` | **`1 / 0 / 479`** |
| **3a. `SMASH Pull + Watchdog` vs `$0`-Write `M0-FTS5 Pull`** *(Same `GLM-5.3-Flash max`)* | `1M` (`200p`) | **`+3.70`** | **`[+1.47, +5.87]`** | **`+3.44`** | **`[+1.25, +5.61]`** | **`+3.89`** | `48 / 24 / 128` |
| | **Pooled (`480p`)** | **`+2.40`** | **`[+0.48, +4.35]`** | **`+2.44`** | **`[+0.70, +4.21]`** | **`+2.33`** | `102 / 64 / 314` |
| | *Equal-Scale 3-Split* | **`+2.32`** | **`[+0.25, +4.61]`** | **`+2.28`** | **`[+0.47, +4.12]`** | — | `102 / 64 / 314` |
| **3b. `SMASH Pull + Watchdog` vs `Hist/Push/catslog`** *(`DeepSeek` Base)* | `1M` (`200p`) | **`+5.00`** | **`[+1.24, +9.62]`** | **`+4.68`** | **`[+0.99, +9.40]`** | **`+4.70`** | `56 / 21 / 123` |
| | **Pooled (`480p`)** | **`+2.61`** | **`[+0.41, +5.10]`** | **`+2.69`** | **`[+0.71, +5.06]`** | **`+2.28`** | `118 / 63 / 299` |
| | *Equal-Scale 3-Split* | **`+2.69`** | **`[+0.89, +4.72]`** | **`+2.70`** | **`[+0.84, +4.73]`** | — | `118 / 63 / 299` |

---

## 2. Per-Category Breakdown (Pooled 480 Virgin Probes) & Reader Efficiency

| Category (`n=48` each) | `Hist / Push / catslog` (`DS`) | **`$0`-Write `M0-FTS5` (`GLM`)** | **`SMASH Pull` (`GLM`)** | **`SMASH Pull + Watchdog` (`GLM`)** | Layer `D` Lift (`Pull - M0`) | `+Watchdog` Lift (`+WD - M0`) |
|---|---:|---:|---:|---:|---:|---:|
| `ABS` (`Abstention`) | `76.04` | `69.79` | `63.54` | **`65.62`** | `-6.25` | `-4.17` (`+2.08` vs Pull) |
| `CR` (`Contradiction Resolution`) | `71.88` | `87.76` | **`92.97`** | **`92.97`** | **`+5.21`** | **`+5.21`** |
| `EO` (`Event Ordering`, Per-Item) | `59.61` | `62.16` | **`65.26`** | **`65.26`** | **`+3.10`** | **`+3.10`** |
| `EO` (`Event Ordering`, Kendall `tau_norm`) | *`23.21`* | *`26.11`* | ***`29.68`*** | ***`29.68`*** | ***`+3.57`*** | ***`+3.57`*** |
| `IE` (`Information Extraction`) | `83.62` | **`84.99`** | `83.57` | `83.57` | `-1.42` | `-1.42` (`+9.92` at `1M`!) |
| `IF` (`Instruction Following`) | `96.53` | `85.07` | **`96.18`** | **`96.18`** | **`+11.11`** | **`+11.11`** |
| `KU` (`Knowledge Update`) | `84.38` | **`87.50`** | `85.42` | `85.42` | `-2.08` | `-2.08` (`95.0` both at `1M`) |
| `MSR` (`Multi-Session Reasoning`) | `71.43` | `71.69` | **`73.23`** | **`73.23`** | **`+1.54`** | **`+1.54`** |
| `PF` (`Preference Following`) | `94.10` | `90.45` | **`94.27`** | **`94.27`** | **`+3.82`** | **`+3.82`** |
| `SUM` (`Summarization`) | `62.13` | `54.76` | **`61.32`** | **`61.32`** | **`+6.56`** | **`+6.56`** |
| `TR` (`Temporal Reasoning`) | `75.69` | `83.33` | **`83.68`** | **`83.68`** | `+0.35` | `+0.35` |
| **`9-Cat ex-EO`** | `79.53` | `79.48` | **`81.58`** | **`81.81`** | **`+2.10`** | **`+2.33`** |
| **Composite (`Per-Item / Official`)** | `77.54 / 73.90` | `77.75 / 74.15` | **`79.94 / 76.39`** | **`80.15 / 76.59`** | **`+2.19 / +2.24`** | **`+2.40 / +2.44`** |
| Mean Reader Steps / Probe (`Forced`) | — | `3.99` (`0`) | **`2.78`** (`0`) | **`2.78 + 0.054`** (`0`) | **`-1.21` steps (`-30%`)** | `-1.16` steps |
| KV Prefix Cache Hit Rate | — | `30.3%` | **`73.3%`** | **`73.3%`** | **`+43.0 pp`** | `+43.0 pp` |

---

## 3. Pre-Registered Dev Gate Results (`260` Cached Dev Probes)

Validated on `runs/beam-r43` (`100K dev c1–c4` [80p] + `500K dev c1–c4` [80p]) and `runs/beam-r48` (`1M dev c1–c5` [100p]) **prior** to Virgin 480 execution (`runs/beam-watchdog/results/dev_gate_lock.json`):

- **Silence-by-Default Rate**: **`91.92%` SILENT** (`239/260` silent, `21/260 = 8.08%` triggered: `13` Premise + `8` Omission).
- **False-Abstention Hard Gate (`<= 1.0%`)**: **PASSED** — **`0.00%` Watchdog-induced false abstentions** (`0 / 234` non-ABS dev probes; `0.85%` total including 2 pre-existing R43 reader false abstentions).
- **Net Score Improvement Hard Gate**: **PASSED** — **`+2.30 pp` Per-Item** (`80.72 -> 83.02`) and **`+2.31 pp` Official** (`76.55 -> 78.86`), **`6W / 0L / 254T`** (dev `ABS` `57.69% -> 80.77%`, `+23.08 pp`), settled dev cost **`$0.0369`**.
- **Omission Watchdog Gate (`net >= 0`, `0` regressions)**: **PASSED** (`0.00 / 0.00`, `0` losses) -> kept enabled for Virgin 480 (`0` regressions on Virgin 480 as well).

---

## 4. Exact Spend & 100% Ledger Reconciliation

- **Code Cap**: `$4.20` (`OWNER_CAP = $4.50`)
- **Total Settled (`runs/beam-watchdog/ledger_watchdog.jsonl`)**: **`$3.5400`** (`5,810` settled calls, `683` retried-failed, `0` in-flight, `0` unknown; **`$0.6600` under `$4.20` code cap**)
  - `dev_wd` (`260` dev probes + judging): `$0.0369`
  - `virgin_wd` (`480` virgin probes + judging): `$0.0306`
  - `m0_100k` (`200` virgin probes + judging): `$1.3012` (`$1.0659` GLM + `$0.2352` DS)
  - `m0_500k` (`80` virgin probes + judging): `$0.5734` (`$0.4614` GLM + `$0.1121` DS)
  - `m0_1m` (`200` virgin probes + judging): `$1.5979` (`$1.2296` GLM + `$0.3683` DS)
- **`fe` Backstop (`runs/beam-watchdog/ledger.jsonl`)**: **`$3.5400`** (`5,810` rows: `1,962` `zai/glm-5.3-flash` = `$2.8213` + `3,848` `catsco/deepseek-flash` = `$0.7187`) — **`$0.0000` discrepancy**.

---

## 5. `$0` Offline Unit & Contract Tests

```bash
python3 -m unittest -v experiments/beam-watchdog/test_watchdog.py
```

Runs `19` offline unit & contract tests (`LEDGER.dry == True`, `$0.0000` API spend).
