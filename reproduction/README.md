# reproduction

[中文](README.zh-CN.md)

Everything behind the paper's numbers: the manuscript, frozen fixtures, harnesses, every model
call's graded record, the analysis files, and checks that tie them together.

## Contents

| path | what it is |
|---|---|
| `paper/` | Manuscript in English and Chinese (`.tex`, `.pdf`, two-column and line-numbered review builds), `references.bib`, and internal audits. |
| `paper/reproducibility/` | Suite inventory ([README](paper/reproducibility/README.md): suite → paper location → split → controls → scoring → artifact), the zero-API verifier, and its report. `THEOREM_CODE_AUDIT.md` maps each formal statement to code. |
| `icml-abc/` | AgentAction-Bench and its follow-ups: v8 to v13 (v13 is the unified protocol behind Tables 1–2), edge authoring, held-out ticket-DAG authoring, the `corrects` gate, gate generalization, phase transition, selective three-way, statistics audit. |
| `p1-live-eval/` | Conversational QA and provenance studies (LongMemEval held-out and multi-family, dependency coverage, provenance gate, Pareto audit, 60-item human audit of the LLM judge, selective Branch). |
| `arch-hardening/closure-aware-branch/` | Archived report of the production PostgreSQL closure-gate E2E (64 → 0 leaks over 90 cells). |
| `catslog-memory-bench/` | Byte-identical archive of `buildsense-ai/catslog-memory-bench` at `8500fb8`: the Pi-agent LoCoMo and LoCoMo-Plus harness, the per-question outputs behind every row of `tab:locomo`, and the LoCoMo-Plus n = 80 runs the Pareto audit reports ([ARCHIVE.md](catslog-memory-bench/ARCHIVE.md)). |
| `encoders/` | Patch from `core/knowledge` (catslog `606bd87`) to the `d8613e7` encoder behind block S, with per-file SHA-256. |
| `selfcheck.py` | Repository self-check (below). |
| `run.py` | Runs the archived v10–v13 harnesses from this repository: `replay` and `wire` offline, `setup` for a live run (below). |
| `guard_parity.py` | Checks the Go guards in `core/guard` against the archived harness guards on every archived plan. |
| `gateway/` | `router.py`, the OpenAI-compatible model router that stands in for the private gateway: replay from the archive, or live with your own keys ([README](gateway/README.md)). |
| `model-calls/` | The run state of v10–v13 that catslog never committed: one record per model call, the accounting ledgers and `prepared.json`, in deterministic archives with a manifest of every member's SHA-256. |
| `tools/pack_model_calls.py` | Maintainer tool that packed `model-calls/` from a catslog checkout. |
| `EXTRACTION_MANIFEST.json` | Source path, source revision, and SHA-256 before and after extraction for each of the 480 extracted files. |

Every suite directory has a `README.md` (results and how to reproduce them) and a
`FAILURE-MODES.md` (protocol, hypotheses, tests, and reading rules written before any model call,
with deviations logged afterwards). `analysis_*.json` holds the numbers. `per_prompt*.jsonl` holds
one graded record per model call.

## What runs from this repository

| level | command | needs | checks |
|---|---|---|---|
| 1. Numbers | `python3 -I reproduction/paper/reproducibility/verify_paper_numbers.py` | Python | 52 checks: 24 primary artifacts exist with recorded SHA-256, and every headline number in Tables 1–14 and Figure 3 reconciles. |
| 2. Mechanism | `python3 -I reproduction/selfcheck.py` | Python, Go ≥ 1.25, git | The manifest holds (480 files). The archived bridge, compiled against `core/` at both registered encoder revisions, regenerates all 204 `closure_app2` contexts of the v13 protocol byte-for-byte. The archived `step_replay.py` replays every block-S plan through the unchanged guard code and reproduces `step_replay.json` byte-for-byte, which re-derives the step-by-step guard counts (25/48, 7/48). The `catslog-memory-bench/` archive matches its manifest (17,809 files), and its offline test passes. Its four analysis files the Pareto audit reads carry the SHA-256 the audit recorded. Each row of the paper's LoCoMo table is re-derived from its 1,986 per-question grades, and every cell (EN and ZH) equals the analysis. Every arm of the two LoCoMo-Plus n = 80 frontiers is re-derived from its 80 grades, and the audit's rows agree. |
| 3. Analyses | `python3 -I reproduction/run.py replay` | Python, Go ≥ 1.25 | Builds a catslog-shaped tree in a temporary directory, restores the archived model calls, and runs every analysis step of v10, v11, v12 and v13 with the unchanged harnesses. Every file a step writes equals the committed one, and the `prepared.json` of v10 and v11 is regenerated identically. Report: `replay_report.json`. |
| 4. Wire | `python3 -I reproduction/run.py wire v13` | Python, Go ≥ 1.25, free port 3500 | A fresh `unified.py all` and `analyze` (Tables 1–2), sending all 2,175 requests over HTTP through the archived accounting proxy to `gateway/router.py` in replay mode. Every prompt must be in the archive, and the outputs must equal the committed ones. |
| 5. Guards | `python3 -I reproduction/guard_parity.py` | Python, Go ≥ 1.25 | `core/guard` and the archived harness guard (`unified.guard_blocks`) agree on every blocked call and trigger, across 480 block-S cells and 60 gold plans for `g_any`, `g_local`, and `g_dep` over gold and authored edges. An extension (a task-scoped guard, outside the paper) is replayed post hoc. Report: `guard_parity_report.json`. |
| 6. Answers | `uv run reproduction/locomo_rescore.py` | Python, uv, git, network on first run | Clones the public LoCoMo and LoCoMo-Plus datasets at the pinned revisions and checks their SHA-256. Every LoCoMo grade behind `tab:locomo` (3 × 1,986) equals the upstream F1 scorer applied to the archived answer. Every LoCoMo-Plus n = 80 grade (640) carries the digest of the judge prompt built from its archived answer. Report: `locomo_rescore_report.json`. |
| 7. Live | `python3 -I reproduction/run.py live SUITE DIR --config my-router.json` | Python, Go ≥ 1.25, provider keys | Runs a suite against real models and compares the fresh analysis with the committed one (below). |
| 8. Store | `cd pgstore && go test ./... && go run ./cmd/pgstore-eval` | Go ≥ 1.25, PostgreSQL | The storage guarantees on a reference store. See [`pgstore/README.md`](../pgstore/README.md). |
| 9. Paper | `pdflatex` (EN) or `xelatex` (ZH), plus `bibtex`, on `paper/*.tex` | TeX Live | The EN source uses the standard `article` class. The ZH source needs `xeCJK` and `ctex`. PDFs are committed. |

All reports are deterministic, so a re-run reproduces them byte-for-byte.

## Re-running the experiments

The suite harnesses (`*.py`, `run.sh`) are **byte-identical archives** of the catslog originals.
Many pin their own and their neighbours' SHA-256 before doing anything, so they are never edited.
They expect the catslog layout: this folder as `acceptance-artifacts/`, the encoder as
`internal/knowledge`, built with `git show <rev>`, and their uncommitted `work*/` run state.
`run.py` builds that layout from this repository alone. The encoder comes from `core/` and, for
revision `d8613e7`, from `encoders/`, and is placed where the harness looks for its cached build.
The run state comes from `model-calls/`.

**Running the benchmark live (AgentAction-Bench v10–v13).** With your provider keys:

```bash
cp reproduction/gateway/router.example.json my-router.json   # set each alias's provider model ID
export DEEPSEEK_API_KEY=... ZHIPU_API_KEY=...
python3 -I reproduction/run.py live v13 runs/v13 --config my-router.json --smoke   # a few calls first
python3 -I reproduction/run.py live v13 runs/v13 --config my-router.json           # Tables 1-2
```

`live` builds the tree, states the original cost and asks before any call, starts
`gateway/router.py` and the archived accounting proxy on the suite's registered port, and runs the
suite's steps with the unchanged harness. It then compares the fresh analysis with the committed
one (every registered test's counts, Holm-adjusted p and direction, and every reading-rule verdict)
and writes `runs/v13/compare_v13.json`. Run the same command again to resume; calls are cached in
the run directory. `run.py compare SUITE DIR` repeats only the comparison. Expect the direction of
the results, not identical counts: providers update the models behind an ID. To benchmark another
model, or to try the whole live path at no cost against a replay router, see
[`gateway/README.md`](gateway/README.md).

**LoCoMo.** `catslog-memory-bench/results/locomo/` holds the analysis behind `tab:locomo` and
1,986 per-question predictions and grades for each of its rows: Flat RAG in `flat-rag-8k/`,
Diary-Only and Dual in the frozen run `full-02/`. Level 2 re-derives all three rows from those
grades and checks every cell of the table against the analysis. Level 6 checks each grade against the
archived answer. Questions without an answer score
0: Diary-Only 208 of 1,986 (timeouts), Dual 10 (9 timeouts, 1 runtime error). The Flat RAG code is
archived in `locomo-flat-rag-8k/runner/` but needs pinned wheels and a chunk-embedding index that
are not in the source repository, so it documents the method rather than reruns as is.

**LoCoMo-Plus.** `catslog-memory-bench/results/locomo-plus/` holds the two n = 80 runs behind the
Pareto audit's LoCoMo-Plus frontiers (reasoning effort `none` and `low`). Level 2 checks that both
analysis files are the ones the audit read and re-derives every arm's accuracy and per-category
accuracy from its 80 qwen4-max grades. Level 6 ties each grade to the answer it judged
([ARCHIVE.md](catslog-memory-bench/ARCHIVE.md)).

**Other suites** (v8, v9, edge authoring, `p1-live-eval/`, `arch-hardening/`) are archived with
their analyses, and the numbers the paper takes from them are checked at level 1. Re-running their harnesses still needs a checkout of
`buildsense-ai/catslog` at `443fba3`. The two shared LongMemEval helpers that
443fba3 lacks, `p1-live-eval/longmemeval/proxy.py` (the accounting proxy) and `common.py` (shared
settings and the proxy client), were restored in catslog `55077df` and are included here; level 2
checks that they have the SHA-256 the archived drivers pinned at run time. One input is still
missing: `p1-live-eval/longmemeval/subset.json`, the 52 diagnostic LongMemEval questions (SHA-256
`13f1ad56…`, pinned by the Pareto audit). The held-out 100 (`heldout_subset.json`) is present, so
that study can be re-run. The 52-question studies (`ag_runner.py`; `dual_v2.py` and `dual_v2p.py`
unless given question IDs) and the analyses that read the subset cannot, although their archived
outputs and analyses are complete. `arch-hardening/closure-aware-branch/run.sh` drives the full
CatsLog service on PostgreSQL 17. Level 8 checks the same guarantees on `pgstore/`.
