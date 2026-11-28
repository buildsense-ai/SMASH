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
| `encoders/` | Patch from `core/knowledge` (catslog `606bd87`) to the `d8613e7` encoder behind block S, with per-file SHA-256. |
| `selfcheck.py` | Repository self-check (below). |
| `EXTRACTION_MANIFEST.json` | Source path, source revision, and SHA-256 before and after extraction for each of the 478 extracted files. |

Every suite directory has a `README.md` (results and how to reproduce them) and a
`FAILURE-MODES.md` (protocol, hypotheses, tests, and reading rules written before any model call,
with deviations logged afterwards). `analysis_*.json` holds the numbers. `per_prompt*.jsonl` holds
one graded record per model call.

## What runs from this repository

| level | command | needs | checks |
|---|---|---|---|
| 1. Numbers | `python3 -I reproduction/paper/reproducibility/verify_paper_numbers.py` | Python | 52 checks: 24 primary artifacts exist with recorded SHA-256, and every headline number in Tables 1–14 and Figure 3 reconciles. |
| 2. Mechanism | `python3 -I reproduction/selfcheck.py` | Python, Go ≥ 1.25, git | The manifest holds (478 files). The archived bridge, compiled against `core/` at both registered encoder revisions, regenerates all 204 `closure_app2` contexts of the v13 protocol byte-for-byte. The archived `step_replay.py` replays every block-S plan through the unchanged guard code and reproduces `step_replay.json` byte-for-byte, which re-derives the step-by-step guard counts (25/48, 7/48). |
| 3. Paper | `pdflatex` (EN) or `xelatex` (ZH), plus `bibtex`, on `paper/*.tex` | TeX Live | The EN source uses the standard `article` class. The ZH source needs `xeCJK` and `ctex`. PDFs are committed. |

Both reports (`paper/reproducibility/verification_report.json`, `selfcheck_report.json`) are
deterministic, so a re-run reproduces them byte-for-byte.

## Re-running the experiments themselves

The suite harnesses (`*.py`, `run.sh`) are **byte-identical archives** of the catslog originals.
They are not adapted to this layout, on purpose. Many of them pin their own and their neighbours'
SHA-256 before doing anything, so any edit would trip those guards. As a result they:

- resolve paths in the catslog layout, where this folder is `acceptance-artifacts/` and the encoder
  is `internal/knowledge`;
- build the Go encoder at the registered revision with `git show <rev>:internal/knowledge/...`,
  which needs catslog's history;
- call models through `p1-live-eval/longmemeval/proxy.py`, an OpenAI-compatible gateway whose key
  is read from `CATSLOG_EVAL_PROVIDER_KEY`. Each suite's README lists its port, its models, and its
  recorded spend.

To re-run a suite offline (fixture regeneration, self-checks, regrading cached outputs) or live,
use a checkout of `buildsense-ai/catslog` at `443fba3`. The exception is
`icml-abc/action-bench-v13-unified/step_replay.py`, which runs from this repository (level 2). Then follow that suite's README from
`acceptance-artifacts/<suite>/`. `arch-hardening/closure-aware-branch/run.sh` also needs a local
PostgreSQL 17, because it drives the full CatsLog service.

Use levels 1 and 2 when reviewing the paper. They show that the archived numbers are the ones in
the paper and that `core/` is the code that produced the contexts the models saw.
