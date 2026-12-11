# AppWorld 417-TC Domain-Agnostic Contrastive Branch

Full 417-task `Test-Challenge` (`139` scenarios) zero-ground-truth online evaluation of SMASH's **Off-Loop Contrastive Watchdog Branch** under SMASH's pure zero-prompt-engineering AppWorld Stage-2 scaffold (`simplified_react_code_agent`, `vendor_official/instructions.txt`, 50-step cap, `DeepSeek-V4.1-Flash` at `T=0`, `reasoning_effort=low`, `drop_reasoning_content=True`, `random_seed=100`, `raise_on_extra_parameters=True`).

## Motivation & Differences vs. `AppWorld-24` Mechanism Ablation

The earlier `AppWorld-24` mechanism ablation ([`../compacted-hypergraph/aw_contrastive.py`](../compacted-hypergraph/aw_contrastive.py)) tested `<=400 B` quote-pinned contrastive cards (`INVARIANT` / `DO_NOT_COPY` / `POINTER`) against raw-code pasting when a matching donor exists in a pre-built 369-episode bank (`train_90 + tc_hold_279`), eliminating raw-trajectory over-imitation (`4/24 -> 0/24`) and lifting failure-enriched pitfalls (`2/12 -> 10/12`, `p=0.0215`), while carrying Gmail/Amazon domain rules in `WATCHDOG_SYSTEM_PROMPT`.

This suite tests full-split cold-start generalization across the **entire 417-task `Test-Challenge` split** under strictly domain-agnostic, OS-isolated controls:
- **100% Domain-Agnostic Prompt & Triggering**: Zero app-specific or endpoint-specific hints in `WATCHDOG_SYSTEM_PROMPT`; triggers exclusively on explicit `api_docs.show_api_doc(app, write_api)` calls when a verified donor has semantic non-default optional arguments and sufficient intent overlap (`>=0.52` for frequent APIs, `>=0.25` moderate, `>=0.15` rare).
- **Silence-by-Default Deterministic Base**: Step-0 (`begin`) emits only verified `cc21` completion convention notes (omitting `SMASH-Exec`'s Step-0 `D` diary summary and `consequence`/`handle_flow` notes), while mid-episode (`after_step`) emits verified 4xx backtraces, live schema page-boundary alerts, app login conventions, and triggered `<=400 B` Watchdog cards.
- **Zero-Ground-Truth 6-Round Online Streaming**: Identical to Stage-2 `arms2.schedule('test_challenge', 6)`. Seeded solely by the 90 official `train` tasks (`train_seed`, official eval allowed on train only; `89/90` pass). Online rounds `r = 1..5` ingest only episodes from rounds `< r` with self-reported completion status; **zero `test_challenge` evaluation files exist on disk until all 417 tasks finish executing**.
- **OS-Level Sandbox Isolation**: During `run`, [`sandbox.sh`](sandbox.sh) mounts only `tasks/<tid>/dbs` and `specs.json` (never `ground_truth/`); official `evaluate_task` runs post-hoc in a separate namespace.
- **Deterministic Verification & Anti-Leakage**: Every card is verified to `<= 400` UTF-8 bytes, exact verbatim substring `quote` inside masked donor M0 Turn `#k` (with zero `<secret>` placeholder quotes), zero code fences, and union-masked bank secrets (`<secret>`).

## Results on Full 417 `Test-Challenge` (`139` Scenarios)

All 417/417 tasks settled and graded cleanly (`0` ungraded, `0` retries).

| Arm (`DeepSeek-V4.1-Flash`, Official Scaffold) | TC TGC (417) | TC SGC (139) | Paired vs. Ours (W/L, Net, McNemar *p*) | Write Cost | Total TC Spend |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `No-Mem (rep1)` | 83.69% (349/417) | 69.06% (96/139) | 34W / 15L (`+19`, ***p* = 0.0094**) | `$0.00` | `$3.10` |
| `No-Mem (rep2)` | 84.17% (351/417) | 69.78% (97/139) | 30W / 13L (`+17`, ***p* = 0.0137**) | `$0.00` | — |
| `BM25+Dense Online` | 84.17% (351/417) | 69.78% (97/139) | 32W / 15L (`+17`, ***p* = 0.0186**) | `$0.02` | — |
| `WikiTrace Online` | 82.25% (343/417) | 68.35% (95/139) | 41W / 16L (`+25`, ***p* = 0.00126**) | `$0.58` | `$3.42` |
| `SMASH-Exec` (`pledgemem_online`) | **89.45% (373/417)** | **80.58% (112/139)** | 16W / 21L (`-5`, *p* = 0.511, n.s.) | **`$0.00`** | `$3.045` |
| **`Silence-by-Default + Contrastive Branch` (Domain-Agnostic, Ours)** | **88.25% (368/417)** | **79.14% (110/139)** | — | **`$0.00`** | **`$2.820`** |

### Telemetry, Safety & 3-Stage Cost
- **Silence-by-Default**: **81.99%** silent steps (`6,014 / 7,335` steps; `17.59` mean steps/task).
- **Watchdog Cards & Unseen-App Cold Start**: `34` cards emitted across `30/417` (`7.2%`) tasks (`0` cards in Rounds 0–1 due to 95.4% unseen `Test-Challenge` apps; all `34` cards fire in Rounds 2–5 as online write-API coverage accumulates); mean **`278.9 B`**, max **`362 B`** (`<= 400 B`), **`100.0%` (`34/34`) verbatim quote verified**.
- **Anti-Leakage**: **`0`** cross-episode secret leaks in injected notes; **`0`** `<secret>` placeholder reuse in generated code.
- **3-Stage Cost** (SMASH Stage-2 price table: `$0.15/1M` uncached input, `$0.003/1M` cache read, `$0.60/1M` output):
  - `C_index` (write-side): **`$0.00`** (deterministic `D`/`E` + M0 indexing; one-time `train_seed` baseline rollout `$0.3679`).
  - `C_retrieve` (TC-417 Main): **`$2.7955`** (`7,335` calls, `91.59M` prompt tokens, **`92.71%`** prefix cache hit, `2.57M` completion tokens).
  - `C_retrieve` (TC-417 Watchdog Branch): **`$0.0245`** (`34` calls, `$0.00006`/task amortized).
  - Combined TC-417 spend: **`$2.820`** (lower than both `No-Mem` `$3.10` and `SMASH-Exec` `$3.045`).

### Key Scientific Takeaway
Scaling the Contrastive Branch to all 417 `Test-Challenge` tasks **without domain-specific prompt rules** establishes two complementary boundaries:
1. **Zero over-imitation collapse at full scale**: Unlike raw trajectory pull (`R56`) or LLM-distilled `WikiTrace` (`82.25%`), the 100% domain-agnostic Contrastive Branch preserves statistically significant gains over `No-Mem` (`+4.56 pp` TGC / `+10.07 pp` SGC, `p=0.0094`), `No-Mem rep2` (`p=0.0137`), `BM25+Dense` (`p=0.0186`), and `WikiTrace` (`p=0.00126`) at lower total cost (`$2.820`) with `0` cross-episode secret leaks.
2. **Clear boundary between `$0` `SMASH-Exec` and off-loop contrastive cards on single-window histories**: Because 95.4% of `Test-Challenge` tasks involve unseen apps and single-window AppWorld runs do not undergo context compaction, the domain-agnostic Watchdog fires conservatively on `30/417` tasks (`27/30` vs. `29/30` for `SMASH-Exec`, `p=0.625`; `27/30` vs. `26/30` for `No-Mem`) and shows no statistically significant difference from `$0` deterministic `SMASH-Exec` overall (`368/417` [88.25%] vs. `373/417` [89.45%], `p=0.511`). Thus, on non-compacted AppWorld, `$0` deterministic execution verification (`SMASH-Exec`) already captures the generalizable cross-task gain, while the off-loop branch operates safely at `$0.00006`/task and delivers net lift primarily across context-compaction boundaries (`Compacted-SWE`) and premise-abstention checks.

## Reproducibility
```bash
# Offline unit tests ($0, verifies domain-agnostic prompt, <=400B quote pinning, secret word boundaries, budget cap, 6-round schedule)
python3 -I experiments/appworld-contrastive-tc417/test_contrastive_tc417.py -v

# Live re-run against the repository's local OpenAI-compatible router (http://127.0.0.1:3425/v1 or SMASH_GATEWAY_URL)
python3 -I experiments/appworld-contrastive-tc417/runner.py --phase train_seed --run-dir runs/appworld-contrastive-tc417
python3 -I experiments/appworld-contrastive-tc417/runner.py --phase tc417 --run-dir runs/appworld-contrastive-tc417
python3 -I experiments/appworld-contrastive-tc417/analyze.py --run-dir runs/appworld-contrastive-tc417

# Sanitized committed artifacts
# - reports/per_item_grades.json (417 binary official grades in smash.per_item_grades.v1 schema)
# - reports/summary.json (paired McNemar stats, subgroup analysis, telemetry, 3-stage cost)
```
