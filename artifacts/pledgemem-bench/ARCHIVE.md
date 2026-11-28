# pledgemem-bench (archived)

An archive of the authors' internal benchmark repository at revision
`8500fb847fc49105613e34940540f56f65a0b061` (2026-11-28). This file and `ARCHIVE_MANIFEST.json`
were added here. Every other file is the source tree with the project name normalised to
PledgeMem (the `rename` transform in [`../../PROVENANCE.json`](../../PROVENANCE.json), applied to
contents and file names, with SHA-256 pins updated to match). The manifest records each file's
SHA-256, and the source SHA-256 of every file the rename changed. `reproduce/selfcheck.py` checks the
manifest, runs the offline test below, and re-derives the paper's LoCoMo table and the Pareto
audit's LoCoMo-Plus rows from the per-question grades in `results/`.
`reproduce/locomo_rescore.py` checks those grades against the archived answers: it re-scores
every LoCoMo answer with the upstream F1 scorer, and ties every LoCoMo-Plus grade to the answer
it judged through the judge-prompt digest, using the public datasets at the pinned revisions.

## Role in the paper

| path | what it is | paper |
|---|---|---|
| `results/locomo/flat-rag-8k/` | The Flat RAG run behind `tab:locomo`: `analysis_flat_rag_8k.json` plus 1,986 predictions and grades. The analysis also summarises the frozen arms of `full-02` and runs paired tests against Flat RAG. | the Flat RAG row of `tab:locomo`, the 81.1% evidence delivery, the Pareto audit's LoCoMo frontier |
| `results/locomo/full-02/` | The frozen run `locomo-full-02`: 1,986 predictions and grades each for `pledgemem_diary` and `pledgemem_dual`, plus its `config.json`. | the Diary-Only and Dual rows of `tab:locomo` |
| `results/locomo/flat-rag/` | An earlier Flat RAG run at a 16 kB cap (overall F1 0.4499), whose chunk embeddings the 8 kB run reuses read-only. | none; it is an input of the Pareto audit |
| `results/locomo/locomo-flat-rag{,-8k}/runner/` | The Flat RAG code for both runs: indexing, retrieval, answering through Pi, grading (`flat_rag.py`), the analysis scripts, and each run's `config.json`. | how the Flat RAG row was produced |
| `results/locomo-plus/unified-80/` | LoCoMo-Plus, 80 held-out cues, four arms (`plain`, `pledgemem_diary`, `pledgemem_branch_only`, `pledgemem_dual`) at reasoning effort `none`, graded by qwen4-max: predictions, grades, `analysis_unified_80.json`, run scripts and a copy of `lab/`. | Pareto audit frontier `locomo_plus_80_none` |
| `results/locomo-plus/branch-only-80/` | The same 80 cues: frozen Plain, Diary-Only and Dual predictions at reasoning effort `low` (`frozen-predictions/`) with their qwen4-max grades, plus an earlier Branch-only run; `analysis_branch_only_80.json` adds a cross-check against the original gpt-6-luna judge. | the Plain, Diary-Only and Dual rows of frontier `locomo_plus_80_low` |
| `results/locomo-plus/branch-only-80-thinking/` | Branch-only rerun at reasoning effort `low` to match the frozen arms; `analysis_branch_only_80_thinking.json` combines it with the frozen grades above. | the Branch-only row of frontier `locomo_plus_80_low` |
| `results/locomo-plus/compact-20/` | A five-arm LoCoMo-Plus study on 20 cues, summarised in `lab/locomo-compact-five-arm.json`. | none |
| `lab/locomo_full.py`, `lab/agent_bench.py` | The harness for the Pi memory arms on all 1,986 LoCoMo questions and 401 LoCoMo-Plus cues (`lab/locomo-full-manifest.json`, category sizes 282 / 321 / 96 / 841 / 446), and the upstream F1 scorer (`lab/locomo_grade.py`). | how the Diary-Only and Dual rows were produced |

All four analysis files the Pareto audit reads from this repository have the SHA-256 that
`../p1-live-eval/pareto-audit/analysis_pareto_audit.json` recorded for its inputs
`locomo_flat_rag_8k`, `locomo_flat_rag_chunk_index`, `locomo_plus_80_low` and
`locomo_plus_80_none`.

The LongMemEval-S files under `lab/` are a separate Pi-agent study. The paper's LongMemEval-S
numbers come from `../p1-live-eval/longmemeval/`.

## Disclosed in the analyses, not in the paper

- **Answer model route.** Flat RAG, the LoCoMo-Plus Branch-only runs and all four `unified-80` arms
  were answered through `deepseek/deepseek-flash`; the frozen arms (`full-02`, and the frozen LoCoMo-Plus arms) through
  `opencode-go/deepseek-v4.1-flash`, which hit its quota on 2026-11-22. The analyses record a
  request capture showing identical request bodies, including `reasoning_effort: low`, apart from
  the model ID. The analyses say the two routes serve the same model family but that identical
  weights cannot be confirmed.
- **Unanswered questions score 0.** In `full-02`, Diary-Only has 208 of 1,986 timeouts and Dual 9
  timeouts plus one runtime error; the frozen Obelisk arm has 202 timeouts and one runtime error.
  Flat RAG answered all 1,986.

## What this archive does not contain

- **Per-question outputs of the frozen `plain` and `obelisk` LoCoMo arms.** Their scores exist
  only as the summary in `analysis_flat_rag_8k.json`. Neither is a row of `tab:locomo`.
- **Everything Flat RAG needs to run again.** `flat_rag.py` expects its original run-directory
  layout: a `lab/` copy and a `recovery/` directory (pinned wheels and the LoCoMo-Plus
  `build_conv` data) next to it, and the chunk-embedding index of `locomo-flat-rag/`. None of these
  is in the source repository, so the runner documents the method, and the archived predictions and
  grades stand in for a rerun.

The analysis and config files of the LoCoMo-Plus runs contain a local path from the original run
machine (`/Users/<user>/Developer/buildsense-ai/benchmark-runs/...`). The username is replaced by
`<user>` (the `redact` transform in `PROVENANCE.json`); the rest of each path is as recorded.

## Running

Offline, from this directory, with no model calls and no credentials:

```bash
python3 -I lab/check.py
```

A live run needs Pi 1.5.2, Obelisk 0.3.2, the `openai` Python package and provider
credentials. See [`lab/README.md`](lab/README.md).
