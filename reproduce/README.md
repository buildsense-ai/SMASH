# reproduce

[中文](README.zh-CN.md)

The scripts that check SMASH's archived conformance evidence (`SMASH-Conformance`, archived as `AgentAction-Bench v8–v13`) against
[`../artifacts/`](../artifacts/) and re-run those archived harnesses. (For the 18 session-hypergraph suites and `$0` manuscript verifiers, see [`../experiments/README.md`](../experiments/README.md) and [`../paper/README.md`](../paper/README.md).) Run all commands below from the repository root; they never modify `artifacts/`.

| file | what it does | report |
|---|---|---|
| `selfcheck.py` | Provenance, closure contexts, guard replay and the LoCoMo numbers (step 3) | `reports/selfcheck_report.json` |
| `run.py` | Runs the archived AgentAction-Bench v10–v13 harnesses: `replay`, `wire`, `live`, `compare`, `setup`, `list` (steps 4, 5, 9) | `reports/replay_report.json` |
| `guard_parity.py` | Compares the Go guards in `core/guard` with the archived harness guards (step 6) | `reports/guard_parity_report.json` |
| `locomo_rescore.py` | Checks every LoCoMo and LoCoMo-Plus grade against the archived answer (step 7) | `reports/locomo_rescore_report.json` |
| `gateway/` | `router.py`, an OpenAI-compatible model router that stands in for the original private gateway: replays the archive, or forwards to your providers ([README](gateway/README.md)) | |
| `tools/pack_model_calls.py` | Maintainer tool that packed `artifacts/model-calls/` from a checkout of the internal repository (`--feynman` / `--slot-edges`: the Feynman and slot-edges studies' run state from this repository) | |

## What each step proves

The step numbers are those of the [top-level README](../README.md#reproduce).

| step | command | needs | checks |
|---|---|---|---|
| 1. Core | `(cd core && go vet ./... && go test ./...)` | Go ≥ 1.25 | The mechanism and guard unit tests, built around the paper's running example. |
| 2. Numbers | `python3 -I paper/reproducibility/verify_paper_numbers.py` | Python | 60 checks across primary archived conformance (`SMASH-Conformance`), scaling, and edge-discovery artifacts and their recorded SHA-256 hashes. Report: `paper/reproducibility/verification_report.json`. |
| 3. Mechanism | `python3 -I reproduce/selfcheck.py` | Python, Go ≥ 1.25, git | All 468 files in `PROVENANCE.json` match, and the two restored LongMemEval helpers match the SHA-256 the archived drivers pinned. The archived bridge, compiled against `core/` at both registered encoder revisions, regenerates all 204 `closure_app2` contexts of the v13 protocol byte for byte. The archived `step_replay.py` replays every block-S plan through the unchanged guard code and reproduces `step_replay.json`, which re-derives the step-by-step guard counts (25/48, 7/48). `pledgemem-bench/` matches its own manifest (17,809 files) and its offline test passes. Each archived LoCoMo arm is re-derived from its 1,986 per-question grades and equals the analysis. Every arm of the two LoCoMo-Plus n = 80 frontiers of the Pareto audit is re-derived from its 80 grades. |
| 4. Analyses | `python3 -I reproduce/run.py replay` | Python, Go ≥ 1.25 | Restores the archived model calls and runs every analysis step of v10, v11, v12 and v13 with the unchanged harnesses. Every file a step writes equals the committed one, and the `prepared.json` of v10 and v11 is regenerated identically. |
| 5. Wire | `python3 -I reproduce/run.py wire v13` | Python, Go ≥ 1.25, free port 3500 | A fresh `unified.py all` and `analyze` (`SMASH-Conformance`, §4.4 Table 6): all 2,175 requests go over HTTP through the archived accounting proxy to `gateway/router.py` in replay mode. Every prompt must be in the archive, and the outputs must equal the committed ones. |
| 6. Guards | `python3 -I reproduce/guard_parity.py` | Python, Go ≥ 1.25 | `core/guard` and the archived harness guard (`unified.guard_blocks`) block the same calls with the same triggers, across 480 block-S cells and 60 gold plans, for `g_any`, `g_local`, and `g_dep` over gold and authored edges. The task-scoped guard of §3.3 & §4.4 (Table 6) is replayed post hoc on the same plans, and its counts must equal those the paper quotes. |
| 7. Answers | `uv run reproduce/locomo_rescore.py` | Python, uv, git, network on first run | Clones the public LoCoMo and LoCoMo-Plus datasets at the pinned revisions into `runs/locomo-data` and checks their SHA-256. Every LoCoMo grade behind the LoCoMo table (3 × 1,986) equals the upstream F1 scorer on the archived answer. Every LoCoMo-Plus n = 80 grade (640) carries the digest of the judge prompt built from its archived answer. |
| 8. Store | `(cd pgstore && go test ./... && go run ./cmd/pgstore-eval)` | Go ≥ 1.25, PostgreSQL | The storage guarantees on a reference store ([`pgstore/README.md`](../pgstore/README.md)). |
| 9. Live | `python3 -I reproduce/run.py live SUITE DIR --config my-router.json` | Python, Go ≥ 1.25, provider keys | Runs a suite against real models and compares the result with the committed analysis ([below](#live-re-runs)). |

Reports are deterministic: a re-run reproduces each one byte for byte. To build the paper, run
`pdflatex` (EN) or `xelatex` (ZH, needs `xeCJK` and `ctex`) and `bibtex` on `paper/*.tex`. The
PDFs are committed.

## How the archived harnesses run unchanged

The harnesses under `artifacts/` (`*.py`, `run.sh`) are archived as they ran. Many check their
own and their neighbours' SHA-256 before doing anything, so they are never edited. They expect
their original layout: `artifacts/` as `acceptance-artifacts/`, the encoder
as `internal/knowledge`, built with `git show <rev>`, and their uncommitted `work*/` run state.
`run.py` builds that layout from this repository alone: the encoder from `core/` (and, for
revision `d8613e7`, from `artifacts/encoders/`), and the run state from `artifacts/model-calls/`.

## Live re-runs

**AgentAction-Bench v10–v13.** With your provider keys:

```bash
cp reproduce/gateway/router.example.json my-router.json   # set each alias's provider model ID
export DEEPSEEK_API_KEY=... ZHIPU_API_KEY=...
python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json --smoke   # a few calls first
python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json           # SMASH-Conformance (§4.4 Table 6)
```

`live` builds the tree, states the original cost and asks before any call, starts
`gateway/router.py` and the archived accounting proxy on the suite's registered port, and runs the
suite's steps with the unchanged harness. It then compares the fresh analysis with the committed
one (every registered test's counts, Holm-adjusted p and direction, and every reading-rule verdict)
and writes `runs/v13/compare_v13.json`. Run the same command again to resume; calls are cached in
the run directory. `run.py compare SUITE DIR` repeats only the comparison, and `run.py list`
shows the suites. Expect the direction of the results, not identical counts: providers update the
models behind an ID. To benchmark another model, or to try the whole live path at no cost against a
replay router, see [`gateway/README.md`](gateway/README.md).

**LoCoMo and LoCoMo-Plus.** The memory arms run from
`artifacts/pledgemem-bench/lab/` with Pi 1.5.2, Obelisk 0.3.2 and your own keys; see its
[`lab/README.md`](../artifacts/pledgemem-bench/lab/README.md). Each LoCoMo-Plus run in
`results/locomo-plus/` also keeps a copy of the exact `lab/` it ran with.

**Other suites** (v8, v9, edge authoring, the gate studies, `p1-live-eval/`, `arch-hardening/`)
cannot be re-run from this repository: their run state and the service they drive are internal.
Their archived outputs and analyses are complete, and steps 2–3 check the numbers the paper takes
from them. `arch-hardening/closure-aware-branch/run.sh` drives the internal service on
PostgreSQL 17; step 8 checks the same guarantees on `pgstore/`.

What cannot be re-run, and why, is listed under
[Gaps](../artifacts/README.md#gaps) in `artifacts/README.md`.
