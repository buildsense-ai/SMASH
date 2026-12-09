# SMASH

[中文](README.zh-CN.md) · [Paper (PDF)](paper/smash.pdf) · [论文 (PDF)](paper/smash_zh.pdf) · [Apache-2.0](LICENSE)

**Structured Memory from Agent Session Hypergraphs** — *Agent Memory from the Structure of Prior Sessions*.

An agent's session history often holds the single fact that decides the current task: a precondition that still holds, an implicit revision that superseded an old rule, or the failure that followed ignoring it. Because these records rarely resemble the current prompt lexically, flat content search misses them—while lossy write-time summarization discards the verbatim evidence needed later. SMASH indexes the execution and session structure already present in raw logs (at **$0 write-time LLM cost** for lossless `M0 + E` and zero external embeddings), retrieves via a **scale-branchless pull architecture** paired with an off-loop **silence-by-default Watchdog**, and enforces **fail-closed dependency-closure gating** before stale or incomplete evidence can enter context or authorize side-effecting tool calls.

- **Index (`$0` write LLM for `M0 + E`, zero external embeddings).** Byte-pin every raw turn, tool call, and compaction checkpoint (`M0`), derive a typed intra-session execution hypergraph (`E`) mechanically, and project cross-session **Diary/Wiki Graph** views (`D`) and closed-schema **slot edges** (`corrects` / `requires`) without overwriting `M0`.
- **Retrieve (Scale-Branchless Pull + Silence-by-Default Watchdog).** Read across `100K` to `1M+` tokens with one branchless contract (`D`-Spine + guarded `O(active)` pins + lossless `M0` SQLite FTS5 pull), backed by an off-loop pointer-only Watchdog that stays silent (`67.5%–99.1%` silence) unless a temporal/multi-session omission, supersession drift, abstention trap, or `< 400 B` contrastive pitfall (`INVARIANT` + `DO_NOT_COPY` + `POINTER`) is verified.
- **Inject & Guard (fail-closed, Lean 4 verified).** Re-prove every source anchor at read time and enforce atomic dependency closures ($W^\uparrow_T$) plus task-scoped tool-boundary guards ($W^*_T$) and entity-scoped notice fences, backed by **36 zero-`sorry` Lean 4 theorems** and **520/520** three-way Lean/Python/Go parity checks.

## Quickstart

Requires **Go ≥ 1.25** and **Python ≥ 3.10** (standard library only). All checks below run offline with zero API calls.

```bash
# 1. Go core (closure encoding, delivery, tool-boundary guards) & PostgreSQL reference store
(cd core && go vet ./... && go test ./...)
(cd pgstore && go test ./...)          # PostgreSQL-backed checks need PGSTORE_REQUIRE_PG=1 (step 8 below)

# 2. Reconcile all manuscript headline metrics (74/74), closed-loop contracts (124/124), & archived conformance analyses (60/60)
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
# -> Summary: 124/124 deterministic M1-M4 checks passed
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
# -> Summary: 74/74 v2 checks passed
python3 -I paper/reproducibility/verify_paper_numbers.py
# -> Summary: 60/60 checks passed -> paper/reproducibility/verification_report.json

# 3. Verify Go-to-Lean guard parity (3,240/3,240) & three-way Lean/Python/Go closure parity (520/520)
python3 -I formal/verify_guard_parity.py
python3 -I formal/verify_closure_parity.py
```

Want to embed the closure encoder or tool-boundary guards in your own Go service? Start at [`core/README.md`](core/README.md), [`pgstore/README.md`](pgstore/README.md), and [`formal/README.md`](formal/README.md).

## Architecture

SMASH organizes memory around a strictly non-substitutive three-layer hypergraph hierarchy (**`E`** intra-session execution hypergraph + compaction checkpoints, **`M0` / `M`** lossless byte-pinned raw substrate + optional exact-cut `N:M` cleaned projection, **`D`** cross-session Diary & Wiki graph views) across a closed four-stage loop:

```
   agent session logs: turns, tool calls/returns, compaction checkpoints, DB diffs
                                   │
 ┌─ 1. Index ($0 write LLM for E + M0; zero external embeddings)
 │  E:       intra-session execution hypergraph + cross-compaction checkpoint chains
 │  M0 / M:  lossless byte-pinned substrate + optional N:M contraction / quote-bridge notes
 │  D:       Diary (date) & Wiki (topic) views (L2 Macro-Spine + L1 episodes, slot-edges)
 │                                 │
 ├─ 2. Retrieve (Scale-Branchless Pull + Off-Loop Silence-by-Default Watchdog)
 │  main-loop reader: D-Spine (<= 96 KB inline L1) + O(active) pins + M0 FTS5 pull
 │  off-loop Watchdog: pointer-only completeness/supersession/abstention & <400 B contrastive cards
 │                                 │
 ├─ 3. Inject & Guard (fail-closed, 36 zero-sorry Lean 4 theorems)
 │  read-time provenance re-proof + atomic dependency-closure gate (W^↑_T)
 │  task-scoped write guard (W*_T) + entity-scoped notice fence on side-effecting tool calls
 │                                 │
 └─ 4. Feedback Evidence & Cross-Session Citation Write-Back
    Observed >= Delivered >= {Cited, Retained} (plain delivery != used)
    dual-reproved session_graph_citations reconnecting new turns to prior revisions
```

| Stage / Component | Implementation |
|---|---|
| Index (`M0` + `E`, **SMASH-Exec**) | [`experiments/appworld-stage1/`](experiments/appworld-stage1/), [`experiments/appworld-stage2/`](experiments/appworld-stage2/), [`experiments/compacted-hypergraph/`](experiments/compacted-hypergraph/) |
| Index (`D`-Spine, **Diary/Wiki Graph**, **slot-edges**) | [`experiments/beam-unified/`](experiments/beam-unified/), [`experiments/slot-edges/`](experiments/slot-edges/), [`experiments/appworld-full/`](experiments/appworld-full/) |
| Retrieve (**Scale-Branchless SMASH Pull** + **Watchdog**) | [`experiments/beam-unified/`](experiments/beam-unified/), [`experiments/beam-watchdog/`](experiments/beam-watchdog/), [`experiments/longmemeval-unified/`](experiments/longmemeval-unified/), [`experiments/longmemeval-m/`](experiments/longmemeval-m/), [`experiments/locomo-plus-unified/`](experiments/locomo-plus-unified/), [`experiments/locomo-unified/`](experiments/locomo-unified/) |
| Inject, Guards & Formal Proofs (`core/`, `pgstore/`, Lean 4) | [`core/`](core/) (Go closure encoder, guards, `pledge-guard` CLI), [`pgstore/`](pgstore/) (PostgreSQL reference store), [`formal/`](formal/) (36 Lean 4 theorems + 3-way parity), [`experiments/external-invalidation/`](experiments/external-invalidation/), [`experiments/live-replanning/`](experiments/live-replanning/), [`experiments/guard-perturbation/`](experiments/guard-perturbation/) |

## Headline results

Every number traces to a committed JSON report and is checked automatically by [`paper/reproducibility/verify_v2_paper_numbers.py`](paper/reproducibility/verify_v2_paper_numbers.py) (**74/74**). Full tables, protocols, terminology mappings, and scope boundaries are in [the paper](paper/smash.pdf) (§3–§8) and [`experiments/README.md`](experiments/README.md).

| Finding | Benchmark | Headline result | Status |
|---|---|---|---|
| Scale-branchless `100K–1M` long-horizon recall + silent Watchdog | `BEAM-100K/500K/1M` (480 untouched held-out probes + 260 dev calibration probes up to ~1.84M tokens; `GLM-5.3-Flash` reader, official `DS-Flash` judge) | Same-backbone `$0`-write `M0-FTS5 Pull` **77.75 / 74.15** → **Scale-Branchless SMASH Pull** **79.94 / 76.39** → **+Silence-by-Default Watchdog** **80.15 / 76.59** (`+2.40/+2.44 pp`, both cluster CIs > 0; Held-out `1M` 200p **81.55 / 76.70**, `+5.00/+4.68 pp` over Prior Push+Branch; **94.58%** Watchdog silence, **0** Watchdog-induced false abstentions across 740 probes, −30% steps, +43.0 pp KV cache) | **Confirmatory** (260 dev cached probes frozen before 480 untouched held-out probes; `10M` diagnostic pilot `70.01–71.47`, `98.48%` Diary recall) |
| Unified zero-embedding `$0`-write conversational & cognitive memory | `LongMemEval-S` (500q) & `LongMemEval-M` (120q, ~1.21M tokens, 10× scale); `LoCoMo-Plus` (401q, `<= 60` words); `LoCoMo` (1,986q = 1,540 Cat 1–4 + 446 Cat 5) under official OpenAI judges | `LongMemEval-S`: `Flat FTS5` 68.20% → `SMASH Pull` **92.20%** → `+Watchdog` **93.20%** (**+8.80 pp** over Dense Hybrid `M0` 84.40%, *p* = $6.21 \times 10^{-8}$; `Abs` 24/30 → **29/30**). `LongMemEval-M`: 57.50% → **84.17%** (**+26.67 pp**, *p* = $6.68 \times 10^{-8}$; **102.35%** 10×-scale retention vs `-S` Dense Hybrid `M0`; `GLM-5.3` **79.17%**). `LoCoMo-Plus`: 17.71% → **78.55%** (**+24.19 pp** over Multi-Query HyDE 53.87%, *p* < $10^{-16}$; `GLM-5.3` `heldout80` **72.50%**). `LoCoMo`: Cat 1–4 **87.92%** (`+Watchdog` **87.73%** at **99.09%** silence, matching Dense Hybrid `M0` 88.25% with 0 embeddings) & Cat 5 adversarial abstention **90.58%** (*p* = 0.00098 vs `Pull`) | **Confirmatory** (dev splits frozen via `freeze.json` before locked unseen splits; official pinned judges) |
| `$0`-write execution-indexed recall & `< 400 B` contrastive Watchdog cards on live APIs | `AppWorld` Stage 2 (585 test tasks, primary `Test-Challenge` 417, `DS-Flash`) + `AppWorld-24` failure-enriched `TC-dev` live execution | Stage 2 **SMASH-Exec**: `TC` TGC/SGC **89.5 / 80.6** vs No-Mem 83.7 / 69.1 (*p* = 0.00094; Holm-significant vs BM25+dense 84.2 / 69.8 & WikiTrace 82.2 / 68.3; 585-task total **90.3%**, 93.2% prefix cache). `AppWorld-24`: **Contrastive Watchdog Cards** lift TGC from **14/24 (58.33%)** (**SMASH-Exec** & **In-Loop Raw-Donor Pull**) to **20/24 (83.33%)**, cutting raw-donor over-imitations **4/24 → 0/24** (pitfalls 2/12 → **10/12**, *p* = 0.0215) | **Pre-registered, confirmatory** (Stage 2: 16/37 wins fix `completion_convention`; execution/state alone 21W/12L, *p* = 0.16) + **Paired live ablation** (`AppWorld-24`) |
| Cross-compaction execution hypergraph recall on real repositories | `Compacted-SWE` (60 multi-PR task pairs across 11 GitHub repos from `SWE-ContextBench Lite`: 10 dev + 50 held-out × 2 models, `<= 2,400 B` cap) | **60/60** post-compaction checkpoint recall (0/60 sliding window, 0/60 sibling leaks); held-out File F1 **63.59%** (#1), Function/Hunk Loc F1 **49.28%** (`+9.32 pp` over compaction summary, Clean Pass *p* = 0.0347; matches multi-turn in-loop Pull at zero main-loop turn overhead) | **Confirmatory** (50 unseen pairs × `DS-Flash` & `GLM-5.3-Flash`) |
| External dependency-cascade & implicit-invalidation suites | NeurIPS 2026 `MEME v1.1` (100 episodes, 684 post-change questions) & unseen `STALE` (`holdout_100` = 300 probes), `DS-Flash` / `GLM-5.3-Flash` | `MEME v1.1`: SMASH ($\mathcal{M}_0 + \mathrm{Cl}_T(S) + W^\uparrow_T$) **88.45% / 88.45%** vs Flat-RAG 48.83% / 52.19% & Row-Level Store 50.73% / 51.46% (*p* < $10^{-60}$; Cascade **92.07% / 94.51%**). `STALE`: SMASH (`D`-Spine + Watchdog) **75.67% / 78.00%** vs Flat FTS5 40.00% / 42.67% (*p* < $10^{-20}$) | **Confirmatory** (dual-model unseen evaluation) |
| Heavy write-time LLM summarization & unconstrained pairwise linking do not pay | `LoCoMo` (297 pairs), `BEAM-100K`, 72 unmarked-revision scenarios | **Write-Time Chat Filter** drops `LoCoMo` 81.5% → 59.9% (net **−64**); **Cleaning + Cross-Session Delta** proposes **0** `contradicts` edges; **Pairwise LLM Linking** leaves **86/144** unsafe writes vs 96/144 BM25 (*p* = 0.26), whereas closed-schema **slot-edges** achieve **36/36** `corrects`, **24/24** `requires`, and **0/48** unsafe writes on frozen held-out domains | **Pre-registered negatives** + **Confirmatory** held-out `slot-edges` |
| Fail-closed closure enforcement, live multi-turn replanning & notice fence | `SMASH-Conformance` (120 cells = 48 fault + 72 readable), `live-replanning/`, `guard-perturbation/`, 2,716-edge drift stress test, PostgreSQL 17 | Unsafe writes: per-record filtering **43/48** → closure delivery **9/48** → task-scoped guard ($W^*_T$) **0/48** (both upfront and 2-round live replanning, preserving **63–65/72** readable tasks vs **25/48** unsafe under call-scoped guard); **Entity-Scoped Notice Fence** keeps **0/48** unsafe across `P0–P3` & **0/72** false fires on `P0/P1/P2/P5`; drift stress test withholds **100%** (1,740/1,740) drifted edges (**0%** false drops); live store leaks **64/90 → 0/90** | **Confirmatory** + **36 zero-`sorry` Lean 4 theorems**, **3,240/3,240** guard parity, **520/520** 3-way closure parity & **124/124** M1–M4 lifecycle checks |

**Why closures instead of per-record filtering?** Filtering only the invalidated record still executes an unsafe write in **43/48** fault cells because downstream derived summaries remain intact. Withholding the task's entire typed dependency closure ($W^\uparrow_T$) at delivery drops unsafe writes to **9/48** regardless of call order. Pairing closure delivery with a task-scoped deterministic guard ($W^*_T$) at the tool boundary reaches **0/48** under both upfront plan vetting and live multi-turn step-by-step replanning (`live-replanning/`), whereas a call-scoped guard leaves **25/48** unsafe writes because intact prerequisite calls execute before the invalidated write is reached.

## Reproduce

The numbered steps below verify the archived conformance (`SMASH-Conformance`), scaling, and QA artifacts in `artifacts/` (Go ≥ 1.25, Python ≥ 3.10; steps 1–6 are offline stdlib-only, step 7 uses [uv](https://docs.astral.sh/uv/), step 8 needs PostgreSQL, step 9 uses your own model keys). For all 24 experiment suites in `experiments/`, see [`experiments/README.md`](experiments/README.md).

```bash
# 1. Core builds and tests pass
(cd core && go vet ./... && go test ./...)

# 2. Archived conformance and edge-discovery numbers reconcile with analyses (60/60)
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. PROVENANCE.json matches all 468 files, core/ regenerates 204 closure contexts byte-for-byte,
#    step-by-step guard replay matches committed output, LoCoMo / LoCoMo-Plus re-derive from grades
python3 -I reproduce/selfcheck.py

# 4. Re-run AgentAction-Bench v10–v13 analyses on archived model calls
python3 -I reproduce/run.py replay

# 5. Fresh v13 run over HTTP with the model router answering from the archive
python3 -I reproduce/run.py wire v13

# 6. Go guards match the archived harness on every archived plan
python3 -I reproduce/guard_parity.py

# 7. LoCoMo and LoCoMo-Plus grades match archived answers
uv run reproduce/locomo_rescore.py

# 8. Storage guarantees on PostgreSQL (initdb/pg_ctl on PATH, or PGSTORE_DSN)
(cd pgstore && PGSTORE_REQUIRE_PG=1 go test ./... && go run ./cmd/pgstore-eval)

# 9. Live re-run of v13 against your own providers (try --smoke first)
python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json
```

Steps 2–4, 6, and 7 emit byte-stable JSON reports under `paper/reproducibility/` and `reproduce/reports/`. See [`reproduce/README.md`](reproduce/README.md) for what each step proves and how to configure step 9.

## Where to go next

| Goal | Start here |
|---|---|
| Read the SMASH manuscript (EN / ZH) & verifiers | [`paper/README.md`](paper/README.md) |
| Browse all 24 experiment suites, glossary, protocols, and entrypoints | [`experiments/README.md`](experiments/README.md) |
| Use the Go closure encoder & guards in your own code | [`core/README.md`](core/README.md) |
| Inspect the PostgreSQL reference store & benchmarks | [`pgstore/README.md`](pgstore/README.md) |
| Inspect the 36 zero-`sorry` Lean 4 mechanized proofs & 3-way parity harnesses | [`formal/README.md`](formal/README.md) |
| Run conformance replays or live model comparisons | [`reproduce/README.md`](reproduce/README.md) |
| Audit archived conformance datasets, model calls, and gaps | [`artifacts/README.md`](artifacts/README.md) |

## Caveats & provenance

- **Naming & Terminology.** This project is named **SMASH** (formerly working-titled `PledgeMem`). Frozen archives (`artifacts/`, `PROVENANCE.json`), Go module paths (`github.com/buildsense-ai/pledge-mem/{core,pgstore}`), `core/cmd/pledge-guard`, and pre-registered JSON keys retain historical identifiers to preserve exact SHA-256 provenance; [`experiments/README.md`](experiments/README.md) provides the complete mapping between unified manuscript names and code/report keys.
- **Live re-runs vs. archived replays.** Steps 3–6 replay archived model calls deterministically. Live re-runs (step 9; original conformance run cost ~$7.53) hit current models behind the same aliases, so expect directional agreement rather than identical counts.
- **Internal-service measurements & known gaps.** The 90-cell live-store leak test ran on the authors' private service (`pgstore/` re-verifies the invariants on public fixtures). Every gap in the v1 archive is catalogued in [`artifacts/README.md#gaps`](artifacts/README.md#gaps).
- **Audit trail.** [`PROVENANCE.json`](PROVENANCE.json) records the source revision, original SHA-256, and transformed SHA-256 for every archived file; `reproduce/selfcheck.py` checks both hashes and exact inverse transforms.

## License

[Apache License 2.0](LICENSE).
