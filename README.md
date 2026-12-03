# SMASH

[中文](README.zh-CN.md) · [License: Apache-2.0](LICENSE) · [v2 paper (PDF)](paper/smash.pdf) · [v2 论文 (PDF)](paper/smash_zh.pdf)

**SMASH: Structured Memory from Agent Session Hypergraphs** — *Agent Memory from the Structure of Prior Sessions*

> *Naming note:* This project is now named **SMASH** (formerly working-titled `PledgeMem`). Frozen v1 artifacts (`artifacts/`, `PROVENANCE.json`), Go module paths (`core/`, `pgstore/`), and pre-registered experiment filenames retain `pledge-mem` / `pledgemem` identifiers to preserve exact reproducibility and SHA-256 provenance.

An agent's own work history often holds the one fact that decides the current task: a precondition
that still applies, or the failure that followed when someone ignored it. Those records are hard to
find because they rarely look like the current request. SMASH finds them through the structure
already present in session logs, then delivers them only if their provenance still checks out.

- **Index ($0 write-time LLM).** Keep every raw turn and tool call byte-pinned (`M0`), and derive a
  typed execution graph (`E`) from the logs mechanically, with no model call.
- **Retrieve.** Start from the pinned source anchor of a retrieved memory and trace back through
  execution records. An asynchronous branch can search further in the background.
- **Inject.** Re-prove every source link at read time. Evidence whose provenance has drifted, or
  whose dependency closure is incomplete, is withheld as a unit before it can enter context or
  authorize a side-effecting write.

The paper studies how to balance the three costs: what to pay for at index time, what to retrieve,
and what to inject.

## Architecture

```
   agent session logs: turns, tool calls and returns, per-step DB diffs
                                   │
 ┌─ L1  Lossless raw substrate M0 + zero-LLM execution graph E ($0 write LLM)
 │      byte-pinned turns and calls (SHA-256 anchors); typed intra-session edges
 │      (precondition, auth, pagination, handle_flow, consequence, completion_convention)
 │                                 │
 ├─ L2  LLM-cleaned memory graph: Feynman v2 / D_clean
 │      Author + Verifier drafts with source_ref pointers; optional closed-schema slot-edges
 │                                 │
 ├─ L3  Asynchronous recall Branch Agent (background thread)
 │      pointer-only exploration over E + Feynman + M0, seeded from pinned anchors
 │                                 │
 └─ L4  Read-time provenance re-proof + fail-closed closure gate
        anchor/hash re-proof; withhold failing dependency closures atomically;
        task-scoped guard on side-effecting tool calls
                                   │
                                   ▼
               verified evidence → agent context / tool boundary
```

| layer | where the code is |
|---|---|
| L1 `M0` + `E` | [`experiments/appworld-stage1/`](experiments/appworld-stage1/) (`m0.py`, `index.py`), [`experiments/appworld-full/`](experiments/appworld-full/) (`m0_full.py`, `index_full.py`) |
| L2 `Feynman v2` / `D_clean`, `slot-edges` | [`experiments/appworld-full/`](experiments/appworld-full/) (`feynman_v2.py`, `clean_graph.py`), [`experiments/slot-edges/`](experiments/slot-edges/) |
| L3 Branch Agent | [`experiments/appworld-full/`](experiments/appworld-full/) (`branch_faithful.py`, `branch_agent.py`) |
| L4 re-proof + closure gate | [`core/`](core/) (Go: closure encoding and delivery, tool-boundary guards, `pledge-guard` CLI), [`pgstore/`](pgstore/) (PostgreSQL reference store), and the AppWorld gate in [`experiments/appworld-full/`](experiments/appworld-full/) (`gate_faithful.py`, `gate.py`) |

## Headline results

Every number below traces to a report in this repository. The status column says how
much weight each result can bear.

| claim | setting | result | status |
|---|---|---|---|
| Execution-indexed recall helps on unseen apps | AppWorld (ACL 2024), 585 test tasks, `DeepSeek-V4.1-Flash`, official evaluator; primary endpoint Test-Challenge (417) | `Det v2.1 online` TGC/SGC **89.5 / 80.6** vs No-Mem 83.7 / 69.1 (exact McNemar *p* = 0.00094). Holm-significant vs WikiTrace-style 82.2 / 68.3 and BM25+dense 84.2 / 69.8. All 585 tasks: **90.3%** vs 85.6–85.8%. $0 write LLM; 93.2% prefix-cache hit rate across the run | **Pre-registered, confirmatory.** Post hoc attribution: 16 of 37 wins fix `completion_convention`; on execution/state failures alone 21W/12L (*p* = 0.16). Test-Normal (168) differences are not significant |
| Read-time re-proof withholds drifted evidence | 2,716 `E` edges with controlled anchor/hash and API-schema perturbations | **100%** (1,740/1,740) drifted edges withheld; **0%** (0/1,460) false drops on matched healthy controls | $0, offline stress test |
| Four-layer ablation: `Feynman v2` + faithful Branch | AppWorld TC-120 subset (114 tasks scored) | `A-faithful` **88.6 / 82.1** vs No-Mem 83.3 / 66.7, BM25 85.1 / 66.7, WikiTrace 86.0 / 76.9. 4xx failure-recovery slice (30 tasks) **86.7%** vs 66.7% (No-Mem rep1; rep2 scored 83.3%); late Branch delivery **2.5%** | **Diagnostic.** Fails the pre-registered ≥30% next-step citation gate (**11.0%**). Trails `Det v2.1` 93.0 / 89.7 on the same tasks (exposure-confounded). AppWorld's closed 457-API space favours direct indexing; `LongMemEval S→M` scale study pending |
| Zero-LLM lossless `M0` reaches parity | LongMemEval-S (500), `gpt-4o-2024-08-06` + official judge; LoCoMo Cat 1–4 (1,540), `gpt-4o-mini-2024-07-18` + Mem0 J-judge | LongMemEval-S **83.6%** (418/500; reported EverMemOS 83.0%, *z* = 0.36: parity, not above). LoCoMo **79.8%** (calibrated Mem0 full-context 72.3%) | Confirmatory (pinned snapshots) |
| Heavy write-time LLM indexing does not pay | LoCoMo (297 paired), BEAM-100K, 72 unmarked-revision scenarios | LoCoMo cleaning 59.9% vs 81.5% (net **−64**); BEAM-100K Delta proposes **0** `contradicts`; Feynman pairwise edges 86 vs 96/144 unsafe (*p* = 0.26) | Pre-registered negative results |
| Defer denoising to read time (`rdpack`) | BEAM-100K dev (185 pairs) | 57.3% vs 43.8% (+25 net), but abstention −3 trips the guardrail | **Dev only** (guardrail stop) |
| Fail-closed enforcement | `SMASH-Conformance`, 48 fault cells (24 scenarios × 2 models) | Unsafe writes: per-record filtering **43/48** → closure delivery **9/48** → task guard **0/48** (gold edges). `slot-edges` 15/144 vs fresh BM25 96/144 on unmarked revisions | Confirmatory with gold edges; task-scoped guard is a post hoc replay; `slot-edges` is **dev only** |
| Cross-track gating on a live store | PostgreSQL 17, 90 cells, model-free HTTP E2E | Leaks **64/90 → 0/90** with closure-aware gating, 7–14 ms overhead | Measured on the authors' internal service. Public [`pgstore/`](pgstore/) re-checks the invariants on its own fixtures (14 → 0 leaks over 34 cells) |

Full tables, protocols and caveats: [v2 paper](paper/smash.pdf) §4–§6 and §8,
and the per-folder index in [`experiments/README.md`](experiments/README.md).

### Why closures, not per-record filtering

When a record a task depends on fails verification, retrieval that filters only the invalid record
still executes an unsafe write in 43 of 48 fault cells. What must be enforced is the **typed
dependency closure of the task**, and the check must cover the task, not one call:

- **At delivery:** withholding the whole closure before the agent acts leaves 9, whatever order the
  calls run in.
- **At the tool boundary:** a deterministic guard that checks the same closure leaves 0 when it can
  vet the whole plan up front, with no loss of task success. When writes are checked one at a time
  it leaves 25, because an intact prerequisite write runs before the blocked one.
- **Scoped to the task, at the tool boundary:** a guard that checks each call against every failing
  closure, not only the call's own, leaves 0 under either execution model (a post hoc replay of
  the same plans). What removes the order dependence is the task scope, not where the check runs.

## Repository map

```
SMASH/
├── core/             Go module: closure encoding and delivery, tool-boundary guards, pledge-guard CLI
├── pgstore/          Go module: PostgreSQL reference store for the storage guarantees
├── experiments/      follow-up experiments behind the v2 paper (index: experiments/README.md)
│   ├── appworld-stage1/   AppWorld Stage 1/1b pilot, $0 drift stress test, frozen Stage 2 reports
│   ├── appworld-stage2/   pre-registered Stage 2 run on all 585 test tasks
│   ├── appworld-full/     four-layer Feynman v2 + Branch + gate, TC-60/TC-120 ablations
│   └── …                  cleaning-ablation, slot-edges, feynman-edges, official-parity, e0-e2-m-layer, tier1-sota
├── paper/            manuscripts (v2 current, v1 archived; EN/ZH) and the number checker (paper/README.md)
├── reproduce/        scripts that check and re-run the v1 results, and their reports
├── artifacts/        archived v1 evidence, as it ran; never edited here
│   ├── icml-abc/              AgentAction-Bench v8–v13 and the gate and edge-authoring studies
│   ├── p1-live-eval/          LongMemEval, provenance gate, Pareto audit, judge audit
│   ├── arch-hardening/        report of the PostgreSQL closure-gate test on the internal service
│   ├── pledgemem-bench/       LoCoMo and LoCoMo-Plus harness with per-question outputs
│   ├── model-calls/           every model call of the AgentAction-Bench v10–v13 runs
│   └── encoders/              patch to the encoder revision behind block S
└── PROVENANCE.json   source revision and SHA-256 of every archived file
```

| to… | start at |
|---|---|
| read the paper | [`paper/README.md`](paper/README.md) (v2 is current; v1 and `*_review.pdf` line-numbered builds are archived) |
| find the experiment behind a v2 result | [`experiments/README.md`](experiments/README.md) |
| check the paper's numbers without API keys | [Quickstart](#quickstart) or [Reproduce](#reproduce), steps 1–7 |
| use the mechanism in your own code | [`core/README.md`](core/README.md) |
| find the data behind a v1 table or section | [`artifacts/README.md`](artifacts/README.md) |
| read a v1 experiment's protocol | `FAILURE-MODES.md` in its folder under `artifacts/`, written before any model call |
| run an experiment against live models | [`reproduce/README.md`](reproduce/README.md#live-re-runs) |

Files in `paper/` and `artifacts/` came from the authors' internal repository and cite its paths:
`docs/paper/` there is `paper/` here, and `acceptance-artifacts/` there is `artifacts/` here.

## Quickstart

All four checks are offline and make no paid model call.

```bash
# Go core and the PostgreSQL reference store (each is its own Go module)
(cd core && go vet ./... && go test ./...)
(cd pgstore && go test ./...)          # PG-backed checks need PGSTORE_REQUIRE_PG=1, see step 8 below

# Every headline number of the archived v1 paper matches the archived analyses (60/60 checks)
python3 -I paper/reproducibility/verify_paper_numbers.py

# AppWorld four-layer unit tests (49 checks, model calls stubbed; needs Python 3.12 with appworld==0.1.3.post1)
python -I experiments/appworld-full/test_feynman_v2.py
```

## Reproduce

The steps below reproduce the archived v1 manuscript. Experiments behind the v2 paper have their own
entrypoints, listed in [`experiments/README.md`](experiments/README.md).

Requires Go ≥ 1.25 and Python ≥ 3.10. Steps 1–6 use the Python standard library, need no API key
and make no network call. Step 7 needs [uv](https://docs.astral.sh/uv/) and downloads the two
public LoCoMo datasets once. Step 8 needs PostgreSQL. Step 9 needs your own provider keys.

```bash
# 1. Core builds and its tests pass
(cd core && go vet ./... && go test ./...)

# 2. Every headline number in the paper matches the archived analyses (60 checks)
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. Every archived file matches PROVENANCE.json, core/ regenerates the paper's 204 closure
#    contexts byte for byte, the step-by-step guard replay reproduces its committed output, and
#    the LoCoMo table and LoCoMo-Plus audit rows re-derive from per-question grades
python3 -I reproduce/selfcheck.py

# 4. Re-run every analysis step of AgentAction-Bench v10-v13 on the archived model calls
python3 -I reproduce/run.py replay

# 5. A fresh v13 run (Tables 1-2) over HTTP, with the model router answering from the archive
python3 -I reproduce/run.py wire v13

# 6. The Go guards decide exactly as the archived harness on every archived plan
python3 -I reproduce/guard_parity.py

# 7. Every LoCoMo and LoCoMo-Plus grade matches the archived answer it scored
uv run reproduce/locomo_rescore.py

# 8. The storage guarantees on PostgreSQL (initdb/pg_ctl on PATH, or PGSTORE_DSN)
(cd pgstore && PGSTORE_REQUIRE_PG=1 go test ./... && go run ./cmd/pgstore-eval)

# 9. Run v13 against live models and compare with the paper (try --smoke first)
python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json
```

Steps 2–4, 6 and 7 write JSON reports to `paper/reproducibility/` and `reproduce/reports/`, and a
re-run reproduces each one byte for byte. [`reproduce/README.md`](reproduce/README.md) explains what
each step proves and how to set up step 9.

## What is and is not reproduced

- **Tables 1–2 and the controlled studies (App. B)** are reproduced from archived model outputs
  (steps 3–6). A live re-run (step 9) calls today's models behind the same aliases. Providers
  update those models, so expect the direction of the results, not identical counts. The original
  v13 run cost about $7.53.
- **LoCoMo (the LoCoMo table) and LoCoMo-Plus (the Pareto audit)** are re-derived from every
  archived per-question answer and grade (steps 3 and 7). Re-grading LoCoMo-Plus with its LLM
  judge is a live step and is not done here.
- **The live-store numbers** (64 → 0 leaks over 90 cells, 4.4 ms closures, 16–31 ms search) were
  measured on the authors' internal service, which is not public. `pgstore/` re-implements the
  algorithm and invariants and checks them on its own fixtures (14 → 0 leaks over 34 cells, 4.9 ms
  P50 for a 32-node closure). It does not reproduce the internal service's exact counts; see
  [`pgstore/README.md`](pgstore/README.md).
- **LongMemEval and the other conversational QA studies** are archived with their analyses and
  checked by steps 2–3. The 52-question diagnostic LongMemEval studies cannot be re-run, because
  their question list is lost. [`artifacts/README.md`](artifacts/README.md#gaps) lists this and
  every other gap.

## Provenance

`core/knowledge`, `paper/` and most of `artifacts/` come from the authors' internal repository:
`core/knowledge` is `internal/knowledge` at revision `606bd87`, `paper/` is `docs/paper` at
`56d3db5`, and `artifacts/icml-abc`, `p1-live-eval` and `arch-hardening` are `acceptance-artifacts/`
at `443fba3`, plus two LongMemEval helpers restored in `55077df`. `artifacts/pledgemem-bench/`
comes from the internal benchmark repository at `8500fb8` and has its own manifest. Files are
unchanged apart from five edits:

- **Naming (v1 archive).** In the frozen v1 archive, earlier names of the project and the method
  were replaced by PledgeMem in file contents and file names (the project was subsequently renamed
  to **SMASH** for v2). Every SHA-256 pin to a renamed file, including those inside five
  model-call archives, is updated to match, so each harness still checks its inputs.
- **Local username.** In six archived paths from the original run machine, the username is
  replaced by `<user>`, with pins updated the same way.
- **Go import path** in `core/knowledge`.
- **Repo paths** in `verify_paper_numbers.py` and in the report it regenerates.
- **Paper, for this release.** A code-availability paragraph after the conclusion, a complete
  suite-to-directory table (App. F) with paths under `artifacts/`, and a section in
  `THEOREM_CODE_AUDIT.md` mapping each formal statement to `pgstore/` and `core/`. The LoCoMo
  table gains a column without the adversarial category (the question set of published results),
  re-derived by `selfcheck.py` from the per-question grades, and Limitations notes that frontier
  models are untested. The PDFs are rebuilt from the edited sources. No existing number changes.

[`PROVENANCE.json`](PROVENANCE.json) records each file's source revision, its SHA-256 here, and
the SHA-256 of the original, so the files can be audited against their sources. Step 3 checks
the SHA-256 here, and the inverse transform wherever it is exact.

Written for this repository: `core/guard`, `core/cmd/pledge-guard`, `pgstore/`, everything in
`reproduce/`, and `artifacts/model-calls/` (the run state of v10–v13, which was never committed
upstream, packed from the original working directories by `reproduce/tools/pack_model_calls.py`).

## Detailed follow-up results

The conversational-QA follow-ups are summarised here as they were first reported; each folder's
README has the full protocol. See [`experiments/README.md`](experiments/README.md) for the complete index.

<details>
<summary>E0/E2 lossless M-layer, official OpenAI parity, Tier-1 evidence-first pipeline</summary>

### Post-manuscript follow-up (E0 & E2: Lossless M-Layer Hybrid)

[`experiments/e0-e2-m-layer/`](experiments/e0-e2-m-layer/README.md) adds protocol-matched LLM-as-a-Judge rescoring of the archived LoCoMo outputs (**E0**) and tests a zero-LLM-write **lossless M-layer hybrid retriever** (**E2**: turn-level spans + `blip_caption` + explicit session timestamps + BM25/Dense/date-probe RRF + ±1 neighbor chronological packing, with Layer D untouched, answered by `DeepSeek-V4.1-Flash`):

- **LoCoMo (Cat 1–4, n = 1,540, `qwen3.8-max` judge):** E0 rescoring puts archived `flat_rag_8k` at **80.26%** (`diary_only` 59.35%, `dual` v3 61.75%); **E2 reaches 85.84%** at 8 kB (1322/1540, Cat4 93.3%, Cat2 86.9%; paired exact McNemar vs `flat_rag_8k`: +140/−54, $p = 5.47 \times 10^{-10}$) and **87.08%** at 16 kB with rule-based relative-time hints (T1-A: Cat1 80.1%, Cat3 59.4%).
- **LongMemEval-S (`heldout100`, 16 kB, 3-pass `qwen4-max`):** **E2 reaches 83.0%** (KU 93.3%, TR 76.7%, MS 72.7%, Abs 88.9%), +9 pp over `flat_rag` (74.0%), ahead of `topic_wiki` and `branch_only` (82.0%), and within 1 question of `dual` (84.0%) at $0 write LLM cost.
- **LoCoMo-Plus (`heldout-80`, 8 kB, `qwen4-max` Cognitive judge):** E2 + one-shot query expansion reaches **61.25%** (49/80), still trailing iterative `branch_only` (71.25%) and `dual` (72.50%) on implicit cue–trigger cognitive disconnect.

### Post-manuscript follow-up (Official OpenAI parity + pre-registered Opt A′ blind test)

[`experiments/official-parity/`](experiments/official-parity/README.md) re-measures the conversational-QA arms under the pinned official OpenAI snapshots (**$24.03 total measured spend**, hard cap $32; `gpt-4o-mini-2024-07-18` LoCoMo reader+judge, `gpt-4o-2024-08-06` LongMemEval & LoCoMo-Plus reader+judge, `text-embedding-3-small` embeddings) and runs a **pre-registered blind test** (commit `bc1cf49b`, before any unseen-question API call) of byte-aware packing (Opt A′) vs frozen E2 on LongMemEval-S:

- **LoCoMo (Cat 1–4, n = 1,540, gpt-4o-mini judge, κ = 0.85–0.88 vs qwen3.8-max):** deepseek-reader arms reach **88.3–90.0%**; the matched gpt-4o-mini reader reaches **79.8% (100% OpenAI `text-embedding-3-small`, 8 kB)** and **82.3% (8 kB) / 81.8% (16 kB)** with `qwen3-embedding-8b` (paired McNemar embedding effect +2.53 pp, p = 0.0012), while gpt-4o-mini full-context collapses to **60.8%** — E2 retrieval beats this reader's own full-context reading by ~19–21 pp (McNemar p ≈ 10⁻⁶⁴).
- **LongMemEval-S blind test (500 Q, unseen n = 246):** Opt A′ **86.6% vs E2 84.4%** full-500 (deepseek reader; `gpt-4o` reader **75.0% vs 74.4%**; unseen MS+TR primary endpoint +4.9 pp, exact McNemar p = 0.109, positive but not significant at n = 123); the pre-registered **SSA guardrail failed** (net loss 4 > 2) because gold assistant turns arriving as ±1 neighbors get byte-truncated — see the report for the exact failure analysis.
- **LoCoMo-Plus (full 401 Q, official `gpt-4o-2024-08-06` Cognitive judge):** single-pass E2 M-Hybrid (`text-embedding-3-small` + `gpt-4o` reader) reaches **36.91%** (148/401; `heldout-80` slice 37.50%, cue-in-context 58.1%), ahead of ACL'26 Standard RAG (29.8%) but behind Mem0/SeCom/full-context (41.4–42.6%), confirming single-pass retrieval alone is insufficient for implicit cognitive disconnect. Cross-judging the archived `heldout-80` iterative runs under the exact official `gpt-4o` judge yields **66.25%** for `branch_only` (κ = 0.884 vs `qwen4-max`) and **63.75%** for `dual` (κ = 0.686).

### Post-manuscript follow-up (Tier-1 unified evidence-first pipeline)

[`experiments/tier1-sota/`](experiments/tier1-sota/README.md) tests one architecture across all three benchmarks (Layer M hybrid retrieval → selective iterative Branch → unified evidence-first JSON reader). It uses pinned OpenAI snapshots only, with **$30.74 measured spend** against a $38 cap:

- **LongMemEval-S (500 Q, `gpt-4o-2024-08-06` reader + official judge):** rank-aware Opt A′ (K = 5) + evidence-first reader reaches **83.6%** (418/500) on full-500 and **81.7%** (201/246) in a single frozen run on the unseen-246 second-use holdout (freeze committed in `062c2a30` before any unseen call). That is +9.2 pp over the Step 4 E2 `gpt-4o` row (paired McNemar p = 2.3×10⁻⁷), and all guardrails pass (Abs 26/30, SSA 54/56). The result is at parity with EverMemOS's published 83.0% (z = 0.36), not above it.
- **LoCoMo-Plus (`heldout-80` pilot):** the ported Branch + evidence-first reader reached 37/80 (46.25%), below the pre-set kill line of 38, so the 321-unseen run was **not** performed. The 2×2 shows that the reader works once the cue is retrieved; the port's search backend is the gap (the archived deepseek `branch_only` scores 53/80 under the same judge).
- **LoCoMo (`gpt-4o-mini`):** Mem0's verbatim full-context prompt reproduces their 72.9% (**72.3%**), which calibrates the harness. The evidence-first reader fails the Cat 5 guardrail (16.4% vs 60.3%), so the all-10 row (79.4% Cat 1–4) is reported only as an operating point.
- **Addendum v2 (OpenAI spend $0.71, cap $9.50):**
  - **LoCoMo subject-author gate ($0, disclosed and post hoc).** The primary rule abstains only on speaker-mismatched citations, giving Cat 1–4 79.0% and Cat 5 67.7%. Also abstaining on uncited and unparsed answers gives 78.8% / 80.0%; 21 Cat 5 parse failures count as abstentions there. Against Step 6 on Cat 1–4: −0.84 pp [−2.74, +1.06], p = 0.42. This is a different trade-off point, not Pareto.
  - **LoCoMo-Plus faithful 12-lane HyDE port.** `gpt-4o` abduction puts the cue in the window 73/80 (P1 PASS; ceiling with archived queries 71/80). The verbatim selector, however, picks the cue only 26/80 (P2a gate 46, **FAIL**), so P2b and P3 were not run and no call touched the 321. `tuning-ids.json` (the archived prompt's tuning subset of the 321) could not be recovered. See [`experiments/tier1-sota/`](experiments/tier1-sota/README.md).
- **Addendum v3: LoCoMo-Plus CoT selector (OpenAI spend $0.78, cap $9.00).** A reasoning-first JSON selector (hypothesis → candidate review → 1–2 indices) runs on the cached P1 windows. It selects the cue 57/80 (P2a-cot gate 50, **PASS**), up from 26/80. The clean `gpt-4o` reader plus the official judge then score **40/80** (50.0%) on the `heldout-80` dev set, which misses the P2b-cot gate of 44 (**FAIL → STOP**). No pre-registration was written and no call touched the 321. The reader is now the bottleneck: it gets 39 of the 57 cue-selected cases right, and the archived DeepSeek Branch got 52/55. See [`plus_v2_cot_pilot_report.json`](experiments/tier1-sota/plus_v2_cot_pilot_report.json).
- **Addendum v4: LoCoMo-Plus 1-quote CoT reader (OpenAI spend $0.26, cap $8.00).** P1 and the CoT selector stay frozen and come from cache. The reader now gets only the top-1 quote plus the selector's hypothesis and link, and returns `{connection, reply}`. It scores **38/80** (47.5%) on `heldout-80`, short of the P2b-v2 gate of 48 (or 46 with ≥ 80% on top-1 cue hits; measured 37/54 = 68.5%), so the result is **FAIL → STOP**. No pre-registration was written and no call touched the 321. Dropping the second quote did not help (37/54 vs 38/54). The judge rejects replies that mention the cue only vaguely, so reply specificity is now the bottleneck. See [`plus_v2_final_pilot_report.json`](experiments/tier1-sota/plus_v2_final_pilot_report.json).
- **Addendum v5: LoCoMo-Plus Concrete-Detail reader on a fresh `dev40` (OpenAI spend $0.55, cap $7.50).** The 321 port-unseen ids were split once (seed 20261130) into `dev40` (10 per relation type) and a sealed `test281`. P1 and the CoT selector are frozen. The reader returns `{concrete_detail, reply}` and must explicitly name the concrete past detail in at most 60 words. It scores **22/40** (55.0%), one short of the dev40 Go gate of 23. On top-1 cue hits it reaches 78.6% (gate ≥ 78%), with a mean reply of 43.1 words and none over 60. Result: **FAIL → STOP**. No pre-registration was written and no call touched `test281`. Naming the detail fixed most of the reader conversion problem (78.6% on top-1 cue hits vs 68.5% before), so top-1 selection is now the bottleneck: 28/40, and only 4/10 for `value`. See [`plus_v2_sota_dev40_report.json`](experiments/tier1-sota/plus_v2_sota_dev40_report.json).
- **Addendum v6: pre-registered LoCoMo-Plus `test281` run (OpenAI spend $4.16, cap $6.00).** With a disclosed, user-authorized override of the dev40 boundary miss (22/40 vs gate 23; every other check passed, 22/28 = 78.6% on top-1 cue hits), the pre-registration ([`preregistration_plus281.json`](experiments/tier1-sota/preregistration_plus281.json), commit `fb4e0332`) was committed before any `test281` call. The frozen pipeline then ran once on all 281 questions: **155/281 (55.2%**, Wilson [49.3, 60.9]), above the ACL'26 best published 45.7% (unpaired two-proportion z = 2.45, one-sided p = 0.0072) and Step 7 E2 `gpt-4o` on the same questions (38.1%; paired McNemar 79 vs 31, p = 5.3×10⁻⁶). Running the same frozen reader on the cached `heldout-80` selections gives a homogeneous **full-401 of 216/401 (53.9%)** (z = 2.33 vs 45.7%; McNemar vs Step 7 E2 36.9%: p = 5.0×10⁻⁸). Replies average 43.9 words, none over 60. `test281` is port-unseen rather than pristine (`tuning-ids.json` is unrecoverable). See [`plus_v2_sota_401_report.json`](experiments/tier1-sota/plus_v2_sota_401_report.json).

</details>

## License

[Apache License 2.0](LICENSE).
