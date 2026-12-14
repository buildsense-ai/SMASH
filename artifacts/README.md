# artifacts

[中文](README.zh-CN.md)

Immutable archived evidence behind `SMASH-Conformance` (§4.1, §4.4 Table 6; archived under its pre-publication suite name `AgentAction-Bench v8–v13`) and the earlier `LoCoMo`/`LongMemEval` baselines: fixtures, harnesses, per-call logs, analyses, and run
state, kept exactly as executed and never edited here. (All 20 current session-hypergraph experiment suites and their sanitized `per_item_grades.json` reports live in [`../experiments/`](../experiments/README.md).) The only change from the internal source repository is the naming
transform recorded in [`../PROVENANCE.json`](../PROVENANCE.json) (468 SHA-256-locked files). Many harnesses verify their
own SHA-256 before running; to check or replay them, use [`../reproduce/`](../reproduce/README.md).

The files cite paths in the authors' internal repository: `acceptance-artifacts/` there is `artifacts/` here, and
`docs/paper/` there is `paper/` here.

## Contents

> [!NOTE]
> The **Archived Protocol Ref** column below cites the table/appendix numbers of the original conformance protocol checked by [`../paper/reproducibility/verify_paper_numbers.py`](../paper/reproducibility/verify_paper_numbers.py) (`60/60`); see [`../paper/reproducibility/README.md`](../paper/reproducibility/README.md) (§2.2) for the complete mapping to `SMASH-Conformance` (§4.1 & §4.4 Table 6) in the current **SMASH** manuscript ([`../paper/smash.pdf`](../paper/smash.pdf)).

| path | what it is | Archived Protocol Ref |
|---|---|---|
| `icml-abc/action-bench-v13-unified/` | AgentAction-Bench under the unified protocol: retrieval arms, closure delivery and tool-boundary guards on block S | Tables 1–2, §4.1–4.3 |
| `icml-abc/action-bench/` | The first AgentAction-Bench: frozen scenarios, and `graphhelper/`, the bridge that calls `core/knowledge` | fixtures of later versions |
| `icml-abc/action-bench-v8/` | 48 scenarios × 2 model families, plus 12 unseen faults | Table 4, Fig. 3b, App. B.2 |
| `icml-abc/action-bench-v9-controls/` | Raw-RAG controls and forensics | Table 4, App. B.2 |
| `icml-abc/edge-authoring-e2e/` | End-to-end LLM edge authoring | Table 4, App. B.2, B.4 |
| `icml-abc/action-bench-v10-growth/` | Growth study: record volume and prerequisite depth | Table 5, App. B.3, §4.4 |
| `icml-abc/action-bench-v11-revision-form/` | Revision form: explicit, unmarked and stated corrections | Table 6, App. B.3 |
| `icml-abc/action-bench-v12-reasoning-arms/` | Closure arms and edge authoring with reasoning | App. B.3, B.4, B.7 |
| `icml-abc/heldout-nl-authoring/` | Zero-tuning held-out ticket-DAG authoring | App. B.4, Table 8 |
| `icml-abc/corrects-gate-v1/` | The declared-supersession `corrects` gate | App. B.4, Table 8 |
| `icml-abc/gate-generalization-24/` | The `corrects` gate on 24 fresh cases | see its README |
| `icml-abc/v9-audit-stats/` | Statistical and format audit | App. B.1, B.6 |
| `icml-abc/phase-transition/` | Natural-language multi-day DAGs | archived; not in the manuscript |
| `icml-abc/selective-3way/` | Risk-adaptive three-way selective memory | see its README |
| `p1-live-eval/longmemeval/` | LongMemEval-S: held-out 100, three-family 52, causal 2×2 | Table 3, Table 7, Fig. 3a, §4.4, App. B.6 |
| `p1-live-eval/provenance-gate/` | Unified provenance gate and 2×2 ablation | App. B.5, Table 9 |
| `p1-live-eval/dependency-coverage/` | Synthetic multi-day DAGs | App. B.5 |
| `p1-live-eval/human-audit-60/` | 60-item human audit of the LLM judge | App. B.1, App. F |
| `p1-live-eval/pareto-audit/` | Cost–accuracy Pareto audit across benchmarks | Fig. 3a, Table 11 |
| `p1-live-eval/p1-selective-branch/` | Selective Branch on a fresh slice | see its FAILURE-MODES |
| `p1-live-eval/internal/` | Inputs of the causal 2×2 cells | |
| `arch-hardening/closure-aware-branch/` | Report of the PostgreSQL closure-gate test on the internal service (64 → 0 leaks over 90 cells) | §4.4, App. B.5 |
| `pledgemem-bench/` | The internal benchmark repository at `8500fb8`: the Pi-agent harness, and per-question outputs behind every row of the LoCoMo table and the Pareto audit's LoCoMo-Plus rows ([ARCHIVE.md](pledgemem-bench/ARCHIVE.md)) | LoCoMo table (App. D), Fig. 3a |
| `model-calls/` | The run state of v10–v13, never committed upstream: one record per model call, accounting ledgers and `prepared.json`, in deterministic archives with every member's SHA-256 in `MANIFEST.json`; also `feynman-edges.tar.gz`, the run state of the Feynman edge-discovery study (§4.1, see [its README](../experiments/feynman-edges/README.md)) | inputs of steps 4–5 |
| `encoders/` | Patch from `core/knowledge` (internal revision `606bd87`) to the `d8613e7` encoder behind block S, with per-file SHA-256 | input of step 3 |

[`paper/reproducibility/README.md`](../paper/reproducibility/README.md) gives each suite's split,
controls and scoring in detail.

## Inside a suite folder

| file | content |
|---|---|
| `FAILURE-MODES.md` | Protocol, hypotheses, tests and reading rules, written before any model call; deviations are logged afterwards |
| `README.md` | Results, and how they were produced |
| `analysis_*.json` | The numbers the paper cites |
| `per_prompt*.jsonl` | One graded record per model call |
| `*.py`, `run.sh` | The harness, as it ran |

The `work*/` run state is not here. For v10–v13 it is in `model-calls/`, as is the Feynman study's. For the other suites it
is not included.

## Gaps

- **LongMemEval diagnostic 52.** `p1-live-eval/longmemeval/subset.json` (SHA-256 `13f1ad56…`,
  pinned by the Pareto audit) is lost. The held-out 100 (`heldout_subset.json`) is complete and
  can be re-run. The 52-question studies (`ag_runner.py`; `dual_v2.py` and `dual_v2p.py` unless
  given question IDs) and the analyses that read the list cannot, although their outputs and
  analyses are archived.
- **Pareto audit inputs.** `pareto_audit.py` also reads three run-state files that are lost:
  `longmemeval/work/run/attempt_boundaries.json`, `work/heldout100/attempt_boundaries.json` and
  `work/heldout100/quarantine.json`. Its analysis is archived and checked; the script cannot be
  re-run from raw run state.
- **LoCoMo Flat RAG runner.** `pledgemem-bench/results/locomo/locomo-flat-rag-8k/runner/`
  documents the method but expects its original run folder: pinned wheels, the LoCoMo-Plus
  `build_conv` data and a chunk-embedding index. Its predictions and grades are archived.
- **LoCoMo frozen Plain and Obelisk arms.** Only their summary scores exist. Neither is a row of
  the LoCoMo table.
- **The internal service** is not public, so `arch-hardening/` is a report. `pgstore/` checks the
  same guarantees on its own fixtures.
- **Local paths.** Six config and analysis files (LoCoMo-Plus and LongMemEval) contain a local
  path from the original run machine, with the username replaced by `<user>`. These paths do not
  exist on other machines.
