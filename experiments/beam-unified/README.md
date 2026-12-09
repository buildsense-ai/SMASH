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

## Files

- `unified_core.py`: Self-contained stdlib primitives (`build_m0_store`, `extract_probes`, `gold_turns_for_convs`, `format_final_response`, UTF-8 helpers, and `dry=True` default `Ledger`).
- `unified_pull.py`: The complete zero-branch `Runtime`, `render_active_pins`, `SYSTEM_UNIFIED`, `make_validator`, and `answer` loop.
- `test_unified.py`: Comprehensive `$0` offline unit & cross-scale verification suite across synthetic fixtures and all locally cached `100K`, `500K`, `1M`, and `10M` diaries.

## Running `$0` Verification

```bash
python3 -m unittest -v experiments/beam-unified/test_unified.py
```

Zero paid API calls are ever executed (`LEDGER.dry = True`).
