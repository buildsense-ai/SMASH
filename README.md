# SMASH

[中文](README.zh-CN.md) · [Paper (PDF)](paper/smash.pdf) · [论文 (PDF)](paper/smash_zh.pdf) · [Apache-2.0](LICENSE)

**Structured Memory from Agent Session Hypergraphs** — *Agent Memory from the Structure of Prior Sessions*.

An agent's session history often holds the single fact that decides the current task: a precondition that still holds, or the failure that followed ignoring it. Because these records rarely resemble the current prompt, content search misses them. SMASH indexes the execution structure already present in session logs at **$0 write-time LLM cost**, retrieves along pinned source anchors, and withholds any evidence whose provenance or dependency closure fails read-time verification.

- **Index ($0 write LLM).** Byte-pin every raw turn and tool call (`M0`) and derive a typed intra-session execution graph (`E`) mechanically.
- **Retrieve.** Trace back from pinned source anchors through execution records, optionally with a pointer-only asynchronous branch in the background.
- **Inject (fail-closed).** Re-prove every source link at read time; withhold drifted records or incomplete dependency closures as a unit before they enter context or authorize side-effecting writes.

## Quickstart

Requires **Go ≥ 1.25** and **Python ≥ 3.10** (standard library only). All checks below run offline with zero API calls.

```bash
# 1. Go core (closure encoding, delivery, tool-boundary guards) & PostgreSQL reference store
(cd core && go vet ./... && go test ./...)
(cd pgstore && go test ./...)          # PostgreSQL-backed checks need PGSTORE_REQUIRE_PG=1 (step 8 below)

# 2. Reconcile all manuscript headline metrics, closed-loop contracts (M1-M4), & archived conformance analyses
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
# -> Summary: 54/54 v2 checks passed
python3 -I paper/reproducibility/verify_paper_numbers.py
# -> Summary: 60/60 checks passed -> paper/reproducibility/verification_report.json

# 3. Offline unit tests for the four-layer AppWorld stack (49 checks, model calls stubbed;
#    needs Python 3.12 with appworld==0.1.3.post1)
python -I experiments/appworld-full/test_feynman_v2.py
# -> 49/49 passed
```

Want to embed the closure encoder or tool-boundary guards in your own Go service? Start at [`core/README.md`](core/README.md) and [`pgstore/README.md`](pgstore/README.md).

## Architecture

SMASH organizes memory around a three-layer graph hierarchy (**`E`** execution hypergraph + compaction checkpoints, **`M0` / `M`** lossless raw substrate + optional exact-cut N:M cleaned projection, **`D`** cross-session Diary & Wiki views) across a closed four-stage loop:

```
   agent session logs: turns, tool calls/returns, checkpoints, per-step DB diffs
                                   │
 ┌─ 1. Index ($0 write LLM for E + M0; bounded Cleaning Contract)
 │  E:       intra-session execution hypergraph + compaction checkpoints
 │  M0 / M:  lossless byte-pinned substrate + optional N:M contraction / active Feynman
 │  D:       Diary (date) & Wiki (topic) views (3-hop or direct pins, slot-edges)
 │                                 │
 ├─ 2. Retrieve (Converge + Continual Diverge)
 │  main-loop convergence over D closures + live tool_result cues to Branch
 │  async Branch Agent (pointer-only over E + M/M0, non-destructive typed rerank)
 │                                 │
 ├─ 3. Inject & Guard (fail-closed)
 │  read-time provenance re-proof + atomic dependency-closure gate (W*_T)
 │  task-scoped guard on side-effecting tool calls
 │                                 │
 └─ 4. Feedback Evidence & Cross-Session Citation Write-Back
    Observed >= Delivered >= {Cited, Retained} (plain delivery != used)
    dual-reproved session_graph_citations reconnecting new turns to prior revisions
```

| Stage / Component | Implementation |
|---|---|
| Index (`M0` + `E`) | [`experiments/appworld-stage1/`](experiments/appworld-stage1/) (`m0.py`, `index.py`), [`experiments/appworld-full/`](experiments/appworld-full/) (`m0_full.py`, `index_full.py`) |
| Index (`D` / `slot-edges` / `Feynman v2`) | [`experiments/slot-edges/`](experiments/slot-edges/), [`experiments/appworld-full/`](experiments/appworld-full/) (`feynman_v2.py`, `clean_graph.py`), [`experiments/beam-catslog/`](experiments/beam-catslog/) (`OKF v0.2` + `core/knowledge` $\mathrm{Cl}_T(S)$) |
| Retrieve (Async Branch Agent) | [`experiments/appworld-full/`](experiments/appworld-full/) (`branch_faithful.py`, `branch_agent.py`), [`experiments/beam-catslog/`](experiments/beam-catslog/) (`beam_catslog.py`), [`experiments/beam-scale/`](experiments/beam-scale/) (`beam_scale.py`), [`experiments/beam-sota/`](experiments/beam-sota/) (`beam_sota.py`) |
| Inject (Re-proof, closure gate & guards) | [`core/`](core/) (Go closure encoder, guards, `pledge-guard` CLI), [`pgstore/`](pgstore/) (PostgreSQL reference store), [`experiments/appworld-full/`](experiments/appworld-full/) (`gate_faithful.py`, `gate.py`) |

## Headline results

Every number traces to a report in this repo; the **Status** column states what weight each finding carries. Full tables, protocols, and caveats are in [the paper](paper/smash.pdf) (§4–§6, §8) and [`experiments/README.md`](experiments/README.md).

| Finding | Benchmark | Headline result | Status |
|---|---|---|---|
| Execution-indexed recall helps on unseen apps | AppWorld (585 test tasks, primary Test-Challenge 417, `DeepSeek-V4.1-Flash`) | `Det v2.1 online` **89.5 / 80.6** TGC/SGC vs No-Mem 83.7 / 69.1 (*p* = 0.00094); Holm-significant vs BM25+dense (84.2 / 69.8) & WikiTrace-style (82.2 / 68.3); 585-task total **90.3%**; $0 write LLM, 93.2% prefix-cache hit | **Pre-registered, confirmatory** (16/37 wins fix `completion_convention`; execution/state alone 21W/12L, *p* = 0.16; Test-Normal n.s.) |
| Read-time re-proof catches drifted evidence | 2,716 `E` edges under controlled anchor/hash & schema perturbations | **100%** (1,740/1,740) drifted edges withheld; **0%** (0/1,460) false drops on healthy controls | $0 offline stress test |
| Four-layer ablation (`Feynman v2` + Branch) | AppWorld TC-120 subset (114 scored) | `A-faithful` **88.6 / 82.1** vs No-Mem 83.3 / 66.7, BM25 85.1 / 66.7, WikiTrace 86.0 / 76.9; 4xx failure recovery **86.7%** vs 66.7% (rep1; rep2 83.3%); late delivery **2.5%** | **Diagnostic** (11.0% citation < 30% gate; trails `Det v2.1` 93.0 / 89.7 on AppWorld's closed 457-API space; `LongMemEval S→M` pending) |
| Non-substitutive `D + M0` long-horizon recall | `BEAM-100K` (400 probes across 20 150K-token conversations, `DeepSeek-V4.1-Flash`) | **76.90%** official `BEAM` (`dev` 76.85%, `held-out` **76.95%**, 9-cat **82.92%**; `AMB` all-rubric **80.56%**) vs $0-write `M0`-active **72.19%** (*p* = 0.0014) & flat 47.26%; $1.30 write cost | **Confirmatory** (`dev` conv 1–10 frozen via `freeze.json` before locked `confirm` conv 11–20) |
| Zero-embedding 500K–1M scaling | `BEAM-500K` + `BEAM-1M` (1,400 probes across 70 conversations up to ~1.84M tokens, `DS-Flash` + 20% `GLM-5.4` audit) | Official **71.35% / 71.16%** vs flat 62.20% / 60.06% (*p* < $10^{-12}$, >2× `LIGHT` 35.9% / 33.6%); vs $0-write `M0`-active on the locked held-out 500 per scale: 70.61% vs 68.85% (*p* = 0.17) at 500K and **71.05% vs 71.96%** at 1M (−0.91 pp, *p* = 0.42, 71W/104L); `AMB` **73.58% / 75.06%** (*post hoc, not in `PREREGISTRATION.md`*: pooled **74.32%** vs `M0`-active 72.42%, *p* = 0.0089; 5 structured cats **81.30%** vs 76.87%, *p* = $7.0 \times 10^{-6}$); **1,398/1,400** closures delivered (up to 890 nodes / 1,384 edges; the greedy closure packer skips seeds that overflow the budget without recording them, so no budget-refusal rate is measured) | **Pre-registered; H1 vs `M0`-active and H2 not met** (`dev` 1–10 frozen before `confirm` 11–35; H1 holds vs flat only; H2 held-out abstention 65.0% / 76.0% < 80% gate) |
| Zero-LLM lossless `M0` reaches QA parity | LongMemEval-S (500, `gpt-4o-2024-08-06`); LoCoMo Cat 1–4 (1,540, `gpt-4o-mini-2024-07-18`) | LongMemEval-S **83.6%** (418/500; parity with EverMemOS 83.0%, *z* = 0.36); LoCoMo **79.8%** (vs calibrated Mem0 full-context 72.3%) | Confirmatory (pinned OpenAI snapshots) |
| Heavy write-time LLM indexing does not pay | LoCoMo (297 pairs), BEAM-100K, 72 unmarked-revision scenarios | LoCoMo cleaning 59.9% vs 81.5% (net **−64**); BEAM-100K Delta proposes **0** `contradicts`; Feynman pairwise edges 86 vs 96/144 unsafe (*p* = 0.26) | Pre-registered negative results |
| Read-time denoising (`rdpack`) | BEAM-100K dev (185 pairs) | 57.3% vs 43.8% (+25 net), stopped by abstention guardrail (−3) | **Dev only** (guardrail stop) |
| Fail-closed closure enforcement | `SMASH-Conformance` (48 fault cells = 24 scenarios × 2 models) | Unsafe writes: per-record filtering **43/48** → closure delivery **9/48** → task-scoped guard **0/48** (gold edges); `slot-edges` 15/144 vs BM25 96/144 on unmarked revisions | Confirmatory with gold edges and lexical attribution; task guard is post hoc replay; `slot-edges` **dev only**. Scope: the guard does not check tools missing from its registry or writes whose identifier arguments are absent from record text; `Hybrid`/`Cited` attribution has not been run with a model |
| Cross-track gating on a live store | PostgreSQL 17, 90 cells (internal service HTTP E2E) | Leaks **64/90 → 0/90**, 7–14 ms overhead | Internal service; public [`pgstore/`](pgstore/) verifies the invariants on its own fixtures (14 → 0 leaks / 34 cells) |
| Closed-loop lifecycle contracts (M1–M4) | `core/knowledge` + 124 deterministic cases (`verify_closed_loop_mechanisms.py`) | Checkpoint recall **24/24** (window **0/24**); 3-hop/backlink leaks **0/30**; Feynman/rerank drops **0/40**; dual-reproved citations **30/30** (**0/30** leaks) | **$0 mechanism verified** |

**Why closures instead of per-record filtering?** Filtering only the invalid record still executes an unsafe write in **43/48** fault cells. Withholding the task's entire typed dependency closure at delivery drops that to **9/48** regardless of call order. A deterministic guard at the tool boundary reaches **0/48** when vetting the full plan up front (vs **25/48** step-by-step, because intact prerequisite writes run first); scoping the guard to all failing closures of the task restores **0/48** under both execution models.

## Reproduce

The numbered steps below verify the archived conformance (`SMASH-Conformance`), scaling, and QA artifacts in `artifacts/` (Go ≥ 1.25, Python ≥ 3.10; steps 1–6 are offline stdlib-only, step 7 uses [uv](https://docs.astral.sh/uv/), step 8 needs PostgreSQL, step 9 uses your own model keys). For all experiment suites in `experiments/`, see [`experiments/README.md`](experiments/README.md).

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
| Browse all experiments, protocols, and entrypoints | [`experiments/README.md`](experiments/README.md) |
| Use the Go closure encoder & guards in your own code | [`core/README.md`](core/README.md) |
| Inspect the PostgreSQL reference store & benchmarks | [`pgstore/README.md`](pgstore/README.md) |
| Inspect the zero-`sorry` Lean 4 mechanized proofs | [`formal/README.md`](formal/README.md) |
| Run conformance replays or live model comparisons | [`reproduce/README.md`](reproduce/README.md) |
| Audit archived conformance datasets, model calls, and gaps | [`artifacts/README.md`](artifacts/README.md) |

## Caveats & provenance

- **Naming.** This project is named **SMASH** (formerly working-titled `PledgeMem`). Frozen v1 archives (`artifacts/`, `PROVENANCE.json`), Go module paths (`github.com/buildsense-ai/pledge-mem/{core,pgstore}`), `core/cmd/pledge-guard`, and pre-registered experiment filenames retain `pledge-mem` / `pledgemem` identifiers to preserve exact reproducibility and SHA-256 provenance.
- **Live re-runs vs. archived replays.** Steps 3–6 replay archived model calls deterministically. Live re-runs (step 9; original v13 run cost ~$7.53) hit current models behind the same aliases, so expect directional agreement rather than identical counts.
- **Internal-service measurements & known gaps.** The 90-cell live-store leak test ran on the authors' private service (`pgstore/` re-verifies the invariants on public fixtures). Re-grading LoCoMo-Plus with an LLM judge is a live step, and the 52-question diagnostic LongMemEval subset cannot be re-run because its question list was not archived. Every gap is catalogued in [`artifacts/README.md#gaps`](artifacts/README.md#gaps).
- **Audit trail.** [`PROVENANCE.json`](PROVENANCE.json) records the source revision, original SHA-256, and transformed SHA-256 for every archived file; `reproduce/selfcheck.py` checks both hashes and exact inverse transforms.

## License

[Apache License 2.0](LICENSE).
