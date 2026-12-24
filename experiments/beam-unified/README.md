# `experiments/beam-unified` — 100% Unified Zero-Branch SMASH Pull Architecture

Self-contained, zero-embedding, zero-branch implementation of the **SMASH Pull** reader (`D-Spine + O(active) Pins + Lossless M0 FTS5 Pull`) scaling uniformly across **100K, 500K, 1M, and 10M+ token** multi-session conversations with **zero** scale branches (`if scale == ...`), **zero** node-count switches (`if len(nodes) > 900`), **zero** conversation-ID special-casing, and **zero** external embeddings or Go IPC.

## Architecture Invariants

| Component | Unified Zero-Branch Rule | Cross-Scale Behavior (`100K`–`10M`) |
|---|---|---|
| **Active Pins** (`render_active_pins`) | Always-on `O(active)` frontier compaction (`<= 16,000 B`) with **Same-Tier Supersession Guard** (`u --(corrects)--> v` only supersedes when `u` is a pin candidate and not `contradiction_claim`, unioning `v`'s turn span into `u`) + `ACTIVE_RULE_RE` (`prefer(?:s|ence|red)?`) | `100%` (`60/60`) `IF/PF` pin parity on `100K–1M`; `<= 16 KB` bounded frontier on `10M`; passive preferences marked `[PREF]` |
| **Spine Hierarchy** (`L2` + `L1`) | Always-on `L2` Macro-Spine (`B1..B_last`) + **byte-driven `L1` inline** (`bytes(L1) <= 96,000 B` → inline full `L1`; else emit dynamic `SPINE FRAME`) | `100%` (`66/66`) `100K–1M` inline full `L1` (`max 86.1 KB`); `0/2` `10M` (`580–628 KB`) auto-switch to `SPINE FRAME` |
| **M0 + Diary Index** (`rank_m0`, `_query_diary_tiered`) | C-native `:memory:` SQLite FTS5 (`porter unicode61`) indexed with `_norm_u` (digit+unit splitting), queried via `_tiered_toks` (preserving digits & 2-char technical tokens) + user-weighted `bm25(m0, 0, 0, 2.0, 1.0)` + per-term FTS5 IDF | `< 3 ms`, zero pure-Python BM25; `search_m0@16` matches/beats legacy Python BM25+RRF across `100K/500K/1M` |
| **Graph Closure** (`closure_bfs_py`) | Pure-Python transitive `Cl_T(S)` BFS (outgoing `requires`, bidirectional `corrects`/`supplements`) | `< 0.5 ms`, zero Go IPC, `100%` superset of pre-truncated `24 KB` Go `stageClosure` |
| **Diary Inspection** (`inspect_d_closure`) | Byte-driven: `all_days`/`batches` unpaged (`cursor=null`) if `<= 160,000 B`; 1-page `<= 48 KB` (`cursor=null`) batch-stratified overview if `> 160,000 B` and `> 3` batches; `48 KB` pagination for `nids`/query closures & `<= 3` huge batches | Full unpaged dumps on `100K/500K` (zero cursor loops); 1-page stratified overview on `1M` full dumps & `10M` multi-batch `SUM` |
| **Timeline Scan** (`scan_timeline`) | Unified Hybrid Verbatim+Diary: `q_t = max(1, 100 // nbat)` user M0 turns + `q_d = 44 // nbat` deduplicated `[User]` Diary digests (`0` when `nbat > 44`), auto-fitted `<= 32,000 B` | Lifts `500K/1M` EO recall & keeps `100`-batch `10M` crisp inside `<= 32 KB` |
| **Completeness & Reasoning** | Always-on `scan_d_all` (`CompletenessReceipt`), deterministic `date_diff`, **`No-Step-0-Final`** (disallows `action="final"` at `step == 0`), softened `Rule A`, `Rule C` full milestone chain (`v1 -> v2 -> ... -> latest`), EO collaborator/phase-folding | Uniform single system prompt (`SYSTEM_UNIFIED`) across all horizons |

## Files & Reports

- `unified_core.py`: Self-contained stdlib primitives (`build_m0_store`, `extract_probes`, `gold_turns_for_convs`, `format_final_response`, UTF-8 helpers, and `dry=True` default `Ledger`), shared with `beam-watchdog` and `beam-10m`.
- `beam_eval_shared.py`: Shared flock-safe `AblationLedger`, read-through cached gateway client, official `100K/500K/1M` BEAM judge pipeline, and paired conversation-cluster bootstrap utilities used across the ablation and deterministic-spine runners.
- `unified_pull.py`: The complete zero-branch `Runtime`, `render_active_pins`, `SYSTEM_UNIFIED`, `make_validator`, and `answer` loop.
- `run_dgraph_ablation.py` & [`reports/dgraph_ablation_summary.json`](reports/dgraph_ablation_summary.json): Held-out 60-probe $2 \times 2$ $\mathcal{D}$ component ablation (latest-state entries vs. `L2/L1` index) and $T_{\text{fold}} \in \{32, 48, 96, 192\}\text{ kB}$ folding sensitivity sweep (§4.3).
- `run_det_vs_llm_spine.py` & [`reports/beam_det_vs_llm_spine_summary.json`](reports/beam_det_vs_llm_spine_summary.json): Head-to-head comparison of `$0.00`-write deterministic $`\mathcal{D}_{\text{det}}`$ (**85.13 / 81.40**, `100%` abstention, `72.1%` KV cache) vs. `$0.20`/conv $`\mathcal{D}_{\text{llm}}`$ (**81.47**, `−26%` reader steps) on the 60 stratified `BEAM 100K/500K/1M` probes (§4.3).
- `run_det_480_full.py` & [`reports/beam_det_480_summary.json`](reports/beam_det_480_summary.json): Full 480-probe held-out `BEAM 100K / 500K / 1M` `$0`-write deterministic $`\mathcal{D}_{\text{det}}`$ + asynchronous recall branch evaluation (**80.53 / 76.58** pooled vs. `77.75 / 74.15` `M0-FTS5` and `79.94 / 76.39` [Loop] / `80.15 / 76.59` [+Branch] `$0.20`/conv $`\mathcal{D}_{\text{llm}}`$; **81.66 / 76.97** on `1M`, `+3.81 / +3.71 pp`, cluster 95% CI `[+1.05, +7.22] pp`; `81.6%` KV cache; `98.75%` branch silence; `0` induced false abstentions) plus the deconfounded `100K -> 10M` scaling curve (§4.3).
- `run_independent_det_ablation.py` & [`reports/beam_independent_det_ablation_summary.json`](reports/beam_independent_det_ablation_summary.json): Zero-overlap $`2 \times 2`$ component decomposition of `$0`-write $`\mathcal{D}_{\text{det}}`$ across 60 stratified probes drawn from 12 untouched `BEAM-500K` and `BEAM-1M` conversations (`0` overlap with `dev`, `virgin_480`, `r50_260`, or the prior 60-probe slice: `68.54 / 66.68` `No-D` -> `75.25 / 72.80` `Det-Pins` / `74.75 / 72.16` `Det-Spine` -> **75.56 / 73.70** `Full D_det`, cluster 95% CI `[+1.85, +13.38] pp`; **80.04 / 77.09** on `1M`, `+5.18 / +5.46 pp` over `Det-Pins`, eliminating $`\mathcal{D}_{\text{llm}}`$'s `-1.63 pp` summary-distraction trade-off; §4.3).
- `cmd/catslog-graph/`: Standalone Go dependency-closure CLI engine (`go test ./...`).
- `export_summary.py`: Deterministic `$0` exporter regenerating [`reports/beam_unified_summary.json`](reports/beam_unified_summary.json) and [`reports/per_item_grades.json`](reports/per_item_grades.json) from cached probe rows while preserving `det_480_*` splits.
- [`reports/beam_unified_summary.json`](reports/beam_unified_summary.json) & [`reports/per_item_grades.json`](reports/per_item_grades.json): Committed multi-scale summary and sanitized per-item grades across `100K`, `500K` (80p + 260p `R50`/`R53` replicate audit), `1M`, `$0`-write `det_480` splits, and `10M` pilot splits.
- `test_unified.py`: Comprehensive `$0` offline unit & cross-scale verification suite.

## Running `$0` Verification

```bash
python3 -m unittest -v experiments/beam-unified/test_unified.py
```

Zero paid API calls are ever executed (`LEDGER.dry = True`).
