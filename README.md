# SMASH

[中文](README.zh-CN.md) · [Paper (PDF)](paper/smash.pdf) · [论文 (PDF)](paper/smash_zh.pdf) · [Apache-2.0](LICENSE)

**Structured Memory from Agent Session Hypergraphs** — *Agent Memory from the Structure of Prior Sessions*.

An agent's work history is neither a flat bag of text chunks nor a linear chain of pairwise entity triples—it is a **multi-scale directed hypergraph**. Flat search misses preconditions hidden behind surface-dissimilar tool calls or context-compaction boundaries, lossy write-time summarization destroys verbatim details before queries are known, and per-record filtering leaves downstream derived records intact when a prerequisite fails.

**SMASH** models multi-session agent history as one **non-substitutive session hypergraph** $\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})$ over shared byte-pinned anchors:

1. **Construct ($\mathcal{M}_0, \mathcal{E}, \mathcal{D}$):** Retain every raw turn and tool artifact losslessly in $\mathcal{M}_0$ (`$0` write-time LLM, zero external embeddings), mechanically derive the intra-session **execution hypergraph** $\mathcal{E}$ ($h_m = (\mathsf{Vis}(m) \to \mathsf{Out}(m))$ + compaction checkpoints, `$0` write-time LLM), and project non-substitutive cross-session **$\mathcal{D}$-Spines** (`L2`/`L1`) and closed-schema **`slot-edges`** (`corrects`, `requires`, `supplements`) byte-pinned to $\mathcal{M}_0$.
2. **Traverse (Scale-Branchless Pull + Silence-by-Default Watchdog):** Navigate from `100K` to `10M+` tokens (~100M corpus tokens across 200 `BEAM-10M` probes) and 6 stateful continual-learning environments (`CL-Bench`) with one branchless zero-embedding reader ($\mathcal{D}$-Spine + $O(\text{active})$ pins + SQLite FTS5 & turn-atomic `ReadReceipt` over $\mathcal{M}_0$), paired with an off-loop pointer-only **Watchdog** (`67.5%–99.1%` silent) that backtracks $\mathcal{E}$ checkpoints and emits `< 400 B` **Contrastive Watchdog Cards** (`INVARIANT` + `DO_NOT_COPY` + `POINTER`) or premise rescues.
3. **Enforce (Fail-Closed Closures, Lean 4 Verified):** Re-prove byte anchors at read time ($\mathsf{Visible}_T$), enforce all-or-nothing mandatory-disclosure closures $\mathrm{Cl}_T(S)$ across cross-track and count gates ($W^\uparrow_T$), and block unsafe writes via order-independent task-scoped guards ($W^*_T \supseteq W^\uparrow_T$)—mechanized in **36 zero-`sorry` Lean 4 theorems** with **520/520** three-way Lean/Python/Go parity.

## Quickstart

Requires **Go ≥ 1.25** and **Python ≥ 3.10** (standard library only). All checks below run offline with zero API calls.

```bash
# 1. Go core (hypergraph closures, delivery, tool-boundary guards) & PostgreSQL reference store
(cd core && go vet ./... && go test ./...)
(cd pgstore && go test ./...)

# 2. Verify all manuscript hypergraph metrics, 17/17 per-item offline recomputations, closed-loop invariants (124/124), & conformance analyses (60/60)
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
python3 -I paper/reproducibility/verify_per_item_recompute.py
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. Verify Go-to-Lean guard parity (3,240/3,240) & three-way Lean/Python/Go closure parity (520/520)
python3 -I formal/verify_guard_parity.py
python3 -I formal/verify_closure_parity.py
```

## Session Hypergraph Architecture

```
   raw session logs: turns, parallel tool calls/returns, compaction checkpoints
                                       │
 ┌─ 1. Construct: Non-Substitutive Session Hypergraph H = (M0, E, D)
 │  M0: lossless byte-pinned verbatim substrate ($0 write LLM, 0 embeddings)
 │  E:  execution hyperedges h_m = (Vis(m) -> Out(m)) + compaction checkpoints ($0)
 │  D:  Diary/Wiki L2->L1 Spine + closed-schema slot-edges (requires, corrects, supplements)
 │                                     │
 ├─ 2. Traverse: Scale-Branchless Pull + Off-Loop Silence-by-Default Watchdog
 │  in-loop Pull: D-Spine (<= 96 KB inline L1 / auto SPINE FRAME) + pins + M0 SQLite FTS5
 │  off-loop Watchdog (68-99% silent): E checkpoint backtrack + <400 B contrastive cards
 │                                     │
 └─ 3. Enforce: Fail-Closed Hypergraph Closures (36 zero-sorry Lean 4 theorems)
    Visible_T byte-anchor reproof -> atomic closure Cl_T(S) (gate W^↑_T) -> task guard W*_T
```

## Headline Results Across the Four Hypergraph Pillars

Every number traces to committed JSON reports checked automatically by [`paper/reproducibility/verify_v2_paper_numbers.py`](paper/reproducibility/verify_v2_paper_numbers.py). See [the paper](paper/smash.pdf) and [`experiments/README.md`](experiments/README.md) (15 core suites) for full protocols and scope boundaries.

| Hypergraph Pillar | Benchmarks | Headline Result | Status |
|---|---|---|---|
| **1. Non-substitutive construction** ($\mathcal{M}_0, \mathcal{E}, \mathcal{D}$) | 1,983 real coding logs; `LoCoMo` (297); `BEAM-100K`; `slot-edges` (72 dev + 24 unseen) | Real logs have **11.5–15.9%** parallel hyperedges & **21.0%** compacted sessions. Lossy write-time chat filtering drops `LoCoMo` **81.5% → 59.9%** (*p* < $10^{-4}$) & pairwise LLM linking fails (*p* = 0.26), whereas closed-schema **`slot-edges`** achieve **36/36** `corrects`, **24/24** `requires`, and **0/48** unsafe writes on frozen unseen domains | Pre-registered negatives + **Confirmatory** held-out |
| **2. Execution hypergraph traversal** ($\mathcal{E}$ + Contrastive Watchdog) | `Compacted-SWE` (60 GitHub PR pairs × 2 models); `AppWorld` (585 test tasks + `AppWorld-24`) | `Compacted-SWE`: **60/60** post-compaction recall (0/60 window, 0/60 sibling leaks), File F1 **63.59%** (#1), Loc F1 **49.28%** (`+9.32 pp` vs compaction summary, *p* = 0.0347). `AppWorld`: `$0`-write **SMASH-Exec** lifts `TC` (417) to **89.5 / 80.6** vs No-Mem 83.7 / 69.1 (*p* = 0.00094; 585 total **90.3%**, **100%** drifted edges withheld); `< 400 B` **Contrastive Watchdog Cards** lift `AppWorld-24` from **14/24 → 20/24** (pitfalls **2/12 → 10/12**, *p* = 0.0215, **0/24** over-imitations) | **Confirmatory** + paired live ablation |
| **3. Cross-session hypergraph Pull + Watchdog** ($\mathcal{D} + \mathcal{M}_0$, zero embeddings) | Untouched held-out `BEAM-100K/500K/1M` (480p); `LongMemEval-S` (500) & `-M` (120, 1.21M tok); `LoCoMo-Plus` (401); `LoCoMo` (1,986) | `BEAM` (same-backbone `GLM-5.3`): `M0-FTS5` 77.75 / 74.15 → `Pull+WD` **80.15 / 76.59** (`1M` **81.55 / 76.70**, **94.58%** silent, **0** false abstentions / 740p, −30% steps). Official OpenAI judges (`$0` write, 0 embeddings): `LongMemEval-S` **93.20%** (Abs **29/30**); `LongMemEval-M` **84.17%** (**102.35%** 10× retention); `LoCoMo-Plus` **78.55%** (vs 17.71% Flat FTS5); `LoCoMo` Cat 1–4 **87.92%** & Cat 5 **90.58%** (**99.09%** silence) | **Confirmatory** (frozen dev → locked unseen) |
| **4. Fail-closed dependency closures** ($\mathrm{Cl}_T(S), W^\uparrow_T, W^*_T$) | `SMASH-Conformance` (120c + live replan + `P0–P5`); NeurIPS'26 `MEME v1.1` (684q); `STALE` (300p); PostgreSQL 17; Lean 4 | Unsafe writes: per-record **43/48** → closure delivery **9/48** → task guard $W^*_T$ **0/48** (replay & live replan, **63–65/72** readable vs **25/48** call-scoped). `MEME v1.1`: **88.45% / 88.45%** vs 48.83% Flat & 50.73% Row-Level (*p* < $10^{-60}$, Cascade **92.07% / 94.51%**). `STALE`: **75.67% / 78.00%** vs 40.00% / 42.67% (*p* < $10^{-20}$). PG leaks **64/90 → 0/90** | **Confirmatory** + **36** Lean 4 theorems (**520/520** 3-way parity) |

## Repository Map

| Directory | Contents |
|---|---|
| [`paper/`](paper/README.md) | English ([`smash.pdf`](paper/smash.pdf)) & Chinese ([`smash_zh.pdf`](paper/smash_zh.pdf)) manuscripts, vector figures, and `$0` verifiers |
| [`core/`](core/README.md) | Go dependency-closure encoder (`applicability/2`), `ReadReceipt`, and `pledge-guard` ($W^*_T$ + entity-scoped notice fence) |
| [`pgstore/`](pgstore/README.md) | PostgreSQL 17 reference hypergraph store (`Backtrace`, `ReadClosureFrontier`, `CountClosureAware`, `SearchFTS`) |
| [`formal/`](formal/README.md) | 36 zero-`sorry` Lean 4 theorems across 6 modules + `3,240/3,240` guard & `520/520` three-way closure parity harnesses |
| [`experiments/`](experiments/README.md) | 15 self-contained experiment suites across the 4 session-hypergraph pillars |
| [`reproduce/`](reproduce/README.md) & [`artifacts/`](artifacts/README.md) | Deterministic replay harnesses and SHA-256-verified (`PROVENANCE.json`) conformance archives |

## License

[Apache License 2.0](LICENSE).
