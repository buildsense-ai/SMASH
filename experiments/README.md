# experiments

Experiments behind the **v2 paper** ([EN PDF](../paper/smash.pdf) ·
[ZH PDF](../paper/smash_zh.pdf)). They came after the archived v1 manuscript, whose
evidence lives in [`../artifacts/`](../artifacts/) and is reproduced by [`../reproduce/`](../reproduce/).

Every folder keeps its original name and relative paths, because scripts import each other across
folders and pre-registrations pin file hashes. Working data (ledgers, caches, raw episodes) goes to
`runs/<experiment>/`, which is gitignored. Each folder commits the final reports and the exact scripts
that wrote them.

Section numbers refer to the v2 paper: §4 Index, §5 Retrieve, §6 Inject, §8 Limitations.

## Status tags

- **Confirmatory**: pre-registered (or frozen before the unseen split was touched) and the result passed its registered test.
- **Pre-registered negative**: pre-registered, and the hypothesis was not supported.
- **Diagnostic**: controlled ablation; it informs the design, but no headline claim rests on it alone.
- **Dev only**: built and debugged on the same set; needs a fresh pre-registered confirmation.
- **Archived**: superseded or exploratory runs kept for the record.

## Master index

| folder | v2 paper | purpose | status | key report | repro entrypoint |
|---|---|---|---|---|---|
| [`appworld-stage1/`](appworld-stage1/README.md) | §5.1 | AppWorld Stage 1 pilot (train 90 → dev 57, 4 arms) and Stage 1b (`completion_convention`, stricter source verification), plus the $0 offline drift stress test: **100%** (1,740/1,740) drifted edges withheld, **0%** (0/1,460) false drops | Pilot (dev split); stress test is $0 offline | [`reports/stage1b_stress_test.json`](appworld-stage1/reports/stage1b_stress_test.json), [`reports/stage1_summary.json`](appworld-stage1/reports/stage1_summary.json), [`reports/stage1b_summary.json`](appworld-stage1/reports/stage1b_summary.json) | `run.py`, `analyze.py`, `analyze_s1b.py`, `stress_verify.py` (see folder README) |
| [`appworld-stage2/`](appworld-stage2/) | §5.1 | Pre-registered Stage 2 run on all 585 AppWorld test tasks (Test-Challenge 417 + Test-Normal 168), `DeepSeek-V4.1-Flash`, official evaluator. `Det v2.1 online` TC TGC/SGC **89.5 / 80.6** vs No-Mem 83.7 / 69.1 (*p* = 0.00094); 585 combined **90.3%** | **Confirmatory** (post hoc attribution: 16/37 wins from `completion_convention`; execution/state only 21W/12L, *p* = 0.16; TN differences not significant) | **Stored in `appworld-stage1/reports/` for backward compatibility:** [`stage2_prereg.json`](appworld-stage1/reports/stage2_prereg.json) (+ `stage2_prereg_amendment{1,2}.json`, `stage2_cc21_loo_train90.json`), [`stage2_summary.json`](appworld-stage1/reports/stage2_summary.json) | `prereg.py` → `run2.py` (refuses to start unless the prereg hashes match) → `analyze2.py` |
| [`appworld-full/`](appworld-full/README.md) | §5.1 | Complete four-layer implementation: lossless `M0` + `E`, LLM-cleaned `Feynman v2` / `D_clean` (Author + Verifier), pointer-only faithful Branch, read-time gate. TC-60 ablation (Full v1/v2) and TC-120 ablation: `A-faithful` **88.6 / 82.1** on 114 scored tasks, failure recovery 86.7% vs 66.7% (No-Mem rep1; rep2 83.3%), late 2.5% | **Diagnostic** (fails the ≥30% citation gate at 11.0%; trails `Det v2.1` 93.0 / 89.7 on the same tasks; `LongMemEval S→M` scale study pending) | [`reports/feynman_v2_tc120_summary.json`](appworld-full/reports/feynman_v2_tc120_summary.json), [`reports/full_v2_tc60_summary.json`](appworld-full/reports/full_v2_tc60_summary.json), [`reports/full_pilot_summary.json`](appworld-full/reports/full_pilot_summary.json) | `test_feynman_v2.py` and `test_full.py` ($0 unit tests); `run_feynman_v2.py` → `analyze_feynman_v2.py` |
| [`cleaning-ablation/`](cleaning-ablation/PREREGISTRATION.md) | §4.2 | Does write-time LLM cleaning (`SourceMemoryProjection`) beat lossless raw turns? C1 on LoCoMo: 59.9% vs 81.5% (net **−64**, *n* = 297). C2 on BEAM-100K: flat on target probes, Delta proposes **0** `contradicts`. Read-time `rdpack` on BEAM-100K dev: 57.3% vs 43.8% (+25 net), abstention −3 | C1/C2: **pre-registered negative**. `rdpack`: **dev only** (guardrail stop) | [`reports/locomo_lme_noregression.json`](cleaning-ablation/reports/locomo_lme_noregression.json), [`reports/stage1.json`](cleaning-ablation/reports/stage1.json), [`reports/stage2.json`](cleaning-ablation/reports/stage2.json), [`reports/beam_rdpack_dev.json`](cleaning-ablation/reports/beam_rdpack_dev.json) | `cleaning_ablation.py {freeze,probe,stage1,stage2,report}`, `locomo_noregression.py`, `rdpack_beam.py {freeze,dev}` |
| [`slot-edges/`](slot-edges/README.md) | §4.3, §6.1 | Closed-schema single-record slot extraction plus a deterministic slot index that resolves `corrects` / `requires`. 168/168 unmarked `corrects` recovered; **15/144** unsafe vs 96/144 fresh BM25 | **Dev only** (same 72 scenarios it was built on; one disclosed post-dev fix) | [`reports/dev.json`](slot-edges/reports/dev.json), [`reports/dev_downstream.json`](slot-edges/reports/dev_downstream.json) | `test_slot_index.py`; `slot_edges.py evaluate` → `slot_edges.py analyze` |
| [`feynman-edges/`](feynman-edges/README.md) | §4.2 | Pairwise-comparison edge discovery on unmarked revisions. Deployed prompt 0/168; widened definition 84/168 at 0.07 precision; downstream 86 vs 96/144 unsafe (*p* = 0.26) | **Pre-registered negative** (post hoc coverage analysis is $0 and labelled as such) | [`reports/authoring.json`](feynman-edges/reports/authoring.json), [`reports/final.json`](feynman-edges/reports/final.json), [`reports/posthoc_coverage.json`](feynman-edges/reports/posthoc_coverage.json) | `feynman_edges.py authoring` → `feynman_edges.py analyze`; `posthoc_coverage.py` |
| [`e0-e2-m-layer/`](e0-e2-m-layer/README.md) | §4.1, §5.2 | E0: protocol-matched re-judging of archived LoCoMo outputs. E2: the zero-LLM-write lossless `M`-layer hybrid retriever on LoCoMo, LongMemEval-S `heldout100` and LoCoMo-Plus `heldout-80`, compared with the archived branch/dual runs | **Archived** (internal gateway judges; superseded by the pinned-snapshot runs in `official-parity/` and `tier1-sota/`) | [`reports/`](e0-e2-m-layer/reports/) (`e2_locomo_catsco_b8192_report.json`, `e2_longmemeval_heldout100_catsco_report.json`, `e2_locomo_plus_catsco_report.json`, …) | `scripts/run_e0.py`, `scripts/run_e2_{locomo,lme,plus}.py`, `scripts/run_t1_*.py` |
| [`official-parity/`](official-parity/README.md) | §4.1 | Re-measure the conversational-QA arms under pinned OpenAI snapshots, and a pre-registered Opt A′ blind test on LongMemEval-S. LoCoMo Cat 1–4 with `gpt-4o-mini` + `text-embedding-3-small`: **79.8%** (1,229/1,540) | **Confirmatory** for the LoCoMo parity row; the Opt A′ blind test failed its SSA guardrail (see README) | [`locomo_gpt4omini_3small_report.json`](official-parity/locomo_gpt4omini_3small_report.json), [`lme_official_500_report.json`](official-parity/lme_official_500_report.json), [`preregistration.json`](official-parity/preregistration.json) | `scripts/step0_…` through `scripts/step7_…` (see README §4) |
| [`tier1-sota/`](tier1-sota/README.md) | §4.1, §5.2 | Unified evidence-first pipeline. LongMemEval-S **83.6%** (418/500; parity with reported EverMemOS 83.0%, not above). LoCoMo-Plus studies: dev pilots with stop gates, the 12-lane HyDE port, and the pre-registered `test281` run at 55.2% (155/281) | LongMemEval-S row: **confirmatory** (full 500 includes the 254 seen questions; the single frozen run on the unseen 246 scores 81.7%). `test281`: pre-registered with a disclosed gate override; port-unseen, not pristine. Other LoCoMo-Plus pilots: **archived** (failed their gates) | [`lme_report.json`](tier1-sota/lme_report.json), [`plus_v2_sota_401_report.json`](tier1-sota/plus_v2_sota_401_report.json), [`preregistration_plus281.json`](tier1-sota/preregistration_plus281.json) | `scripts/run_lme.py`, `scripts/run_plus.py`, `scripts/run_locomo.py`, `scripts/make_reports.py` (see README "Reproduction") |

## Running the experiments

- **$0 checks** run offline with no paid model call: `appworld-full/test_feynman_v2.py` (49 checks),
  `appworld-full/test_full.py`, `slot-edges/test_slot_index.py`, and the `analyze*` / `make_reports.py` steps, which only read
  existing `runs/` outputs.
- **AppWorld folders** need Python 3.12 with `appworld==0.1.3.post1` installed and the AppWorld data;
  the folder READMEs call that interpreter `runs/bench-recon/appworld-check/.venv/bin/python -I`.
- **Paid runs** each enforce a hard spend cap in code and write every call to a ledger under `runs/`.
  The cap and the models are listed at the top of each folder's README or driver script.

## Where the numbers are checked

- [`../paper/reproducibility/verify_closed_loop_mechanisms.py`](../paper/reproducibility/verify_closed_loop_mechanisms.py)
  verifies the 154 deterministic M1–M4 closed-loop lifecycle cases ($0 LLM cost) and writes `closed_loop_verification_report.json`.
- [`../paper/reproducibility/verify_v2_paper_numbers.py`](../paper/reproducibility/verify_v2_paper_numbers.py)
  checks the v2 paper's headline numbers, p-values, costs, closed-loop invariants, and citation parity (41/41) against the reports linked above.
- [`../paper/reproducibility/verify_paper_numbers.py`](../paper/reproducibility/verify_paper_numbers.py)
  checks the archived v1 paper's headline numbers and the `feynman-edges` / `slot-edges` reports (60/60).
