# Reproducibility & Data Protocol Index (`SMASH`)

This directory contains the zero-API deterministic verification scripts, cost/latency and session-geometry summaries, and formal-to-code audit backing **SMASH: Structured Memory from Agent Session Hypergraphs** ([`../smash.tex`](../smash.tex) / [`../smash.pdf`](../smash.pdf), and Chinese manuscript [`../smash_zh.tex`](../smash_zh.tex) / [`../smash_zh.pdf`](../smash_zh.pdf)).

---

## 1. Zero-API Deterministic Verification (Start Here)

All commands below run from the repository root with **zero LLM API calls** and **zero external embeddings** (requiring Python $\ge 3.10$ and Go $\ge 1.25$; PostgreSQL $\ge 14$ is optional for live `pgstore` integration tests, and Lean `4.36.0` via `elan`/`mise` is optional to recompile `formal/`):

```bash
# 1. Verify all 65/65 manuscript claims, p-values, Lean 4 invariants, §6 remedies, & EN/ZH citation parity
python3 -I paper/reproducibility/verify_v2_paper_numbers.py

# 2. Recompute headline metrics item-by-item from sanitized per_item_grades.json across all 18/18 suites (85/85)
python3 -I paper/reproducibility/verify_per_item_recompute.py

# 3. Verify 124/124 closed-loop lifecycle invariants (M1 cross-compaction, M2-M4 provenance/backlink/feedback)
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py

# 4. Verify 60/60 archived conformance (SMASH-Conformance / AgentAction-Bench v8-v13) & edge-discovery checks
python3 -I paper/reproducibility/verify_paper_numbers.py

# 5. Verify 468 SHA-256 provenance pins in PROVENANCE.json, 204 byte-identical closure contexts, & step replay
python3 -I reproduce/selfcheck.py

# 6. Verify Go core/guard vs. archived SMASH-Conformance harness parity
python3 -I reproduce/guard_parity.py

# 7. Verify Go-to-Lean guard parity (3,240/3,240) and 3-way Lean/Python/Go closure & W^up_T/W*_T parity (520/520)
python3 -I formal/verify_guard_parity.py
python3 -I formal/verify_closure_parity.py

# 8. Core Go library and PostgreSQL 17 reference store unit & integration tests
(cd core && go vet ./... && go test ./...)
(cd pgstore && go vet ./... && go test ./...)   # add PGSTORE_REQUIRE_PG=1 when PostgreSQL is running
```

Outputs emitted by these verifiers:
- `paper/reproducibility/verification_report.json` (`verify_paper_numbers.py`)
- `paper/reproducibility/closed_loop_verification_report.json` (`verify_closed_loop_mechanisms.py`)
- `reproduce/reports/selfcheck_report.json` (`selfcheck.py`)
- `reproduce/reports/guard_parity_report.json` (`guard_parity.py`)

---

## 2. Complete Benchmark & Data Protocol Inventory

### 2.1 Active Experiment Suites (`experiments/`, 18/18 Covered by `verify_per_item_recompute.py`)

| Suite | Paper | Split / Size | Pre-Registration & Zero-Overlap Controls | Judge / Scoring Mechanism | Primary Committed Report |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`slot-edges/`** | §3.1, §4.1, §6 | 72 dev scenarios (144 cells) + 24 unseen paraphrased scenarios across 3 OOD domains (48 cells) + §6 24 ambiguous/unregistered nickname controls | Frozen SHA-256 pins; zero overlap on unseen domains; post-hoc §6 `Propose-Verify + P3` preserves confirmatory held-out report | Deterministic state machine + exact McNemar; strict edge recall/precision | [`experiments/slot-edges/reports/heldout.json`](../../experiments/slot-edges/reports/heldout.json), [`alias_remedy_summary.json`](../../experiments/slot-edges/reports/alias_remedy_summary.json) |
| **`cleaning-ablation/`** | §4.1 | `LoCoMo` ($n{=}297$ paired Cat 1--4) + `BEAM-100K` Stage 1 (60 probes) & Stage 2 (51 candidates) | Pre-registered continuation gates (`PREREGISTRATION.md`) | Official `LoCoMo` J-judge + deterministic BEAM judge | [`experiments/cleaning-ablation/reports/locomo_lme_noregression.json`](../../experiments/cleaning-ablation/reports/locomo_lme_noregression.json), [`stage1.json`](../../experiments/cleaning-ablation/reports/stage1.json), [`stage2.json`](../../experiments/cleaning-ablation/reports/stage2.json) |
| **`feynman-edges/`** | §4.1 | 72 unmarked-revision scenarios (144 cells) | Pre-registered negative evaluation of unconstrained pairwise LLM revision linking | Deterministic state machine + exact McNemar | [`experiments/feynman-edges/reports/final.json`](../../experiments/feynman-edges/reports/final.json), [`posthoc_coverage.json`](../../experiments/feynman-edges/reports/posthoc_coverage.json) |
| **`compacted-hypergraph/`** | §3.2, §4.2 | **`Compacted-SWE`**: 60 real multi-PR pairs across 11 repos (`SWE-ContextBench Lite`; 10 dev + 50 held-out $\times$ 2 models = 100 unseen evals); **`AppWorld-24`**: 12 pitfalls + 12 controls over `m0sup_bank_r1` | Zero patch leakage audited (`60/60`); `sys.addaudithook` zero `ground_truth/` opens; `< 400 B` verbatim-quote verification (`100%`) | File/Symbol/Loc F1 + Clean Pass McNemar (`Compacted-SWE`); official `appworld==0.1.3.post1` TGC/SGC (`AppWorld-24`) | [`experiments/compacted-hypergraph/reports/compacted_hypergraph_summary.json`](../../experiments/compacted-hypergraph/reports/compacted_hypergraph_summary.json), [`appworld_contrastive_branch_summary.json`](../../experiments/compacted-hypergraph/reports/appworld_contrastive_branch_summary.json) |
| **`appworld-stage2/`** | §4.2, §4.5 | 585 official `AppWorld` tasks (`Test-Challenge` 417 + `Test-Normal` 168, `DS-Flash`) + `No-Mem rep2` 585-task replicate + `GLM-5.3-Flash` `TC-139` (46 scenarios) cross-family slice | 6-round cold-start zero-GT online schedule; identical `simplified_react_code_agent` scaffold | Official `appworld==0.1.3.post1` TGC/SGC + exact McNemar + Holm | [`experiments/appworld-stage1/reports/stage2_summary.json`](../../experiments/appworld-stage1/reports/stage2_summary.json), [`experiments/appworld-stage2/reports/glm_tc139_cross_family_summary.json`](../../experiments/appworld-stage2/reports/glm_tc139_cross_family_summary.json) |
| **`appworld-contrastive-tc417/`** | §4.2 | Full 417 `AppWorld` `Test-Challenge` tasks (139 scenarios) | Zero domain-specific prompt rules; OS-isolated `sandbox.sh` without `ground_truth/` | Official `appworld==0.1.3.post1` TGC/SGC + exact McNemar | [`experiments/appworld-contrastive-tc417/reports/summary.json`](../../experiments/appworld-contrastive-tc417/reports/summary.json) |
| **`appworld-stage1/`** | §4.2 | Dev pilot (`train 90 -> dev 57`) + offline anchor/schema drift stress test over 2,716 $\mathcal{E}$ edges (1,740 drifted + 1,460 unperturbed) | Frozen `m0.py` / `index.py` deterministic edge verification | Deterministic withholding & false-drop counts | [`experiments/appworld-stage1/reports/stage1b_stress_test.json`](../../experiments/appworld-stage1/reports/stage1b_stress_test.json) |
| **`beam-unified/`** | §3.2, §4.3, §4.5 | `BEAM 100K-1M` 480 held-out probes ($\mathcal{D}_{\text{det}}$ & $\mathcal{D}_{\text{llm}}$) + independent zero-overlap unseen 60-probe $2{\times}2$ $\mathcal{D}_{\text{det}}$ ablation + 60-probe $\mathcal{D}_{\text{llm}}$ / $T_{\text{fold}}$ / $\mathcal{D}_{\text{det}}$-vs-$\mathcal{D}_{\text{llm}}$ ablations | Zero overlap on unseen 60-probe ablation; 60+420 promotion disclosed; frozen `catslog-graph/main.go` SHA-256 | Official `BEAM` `DeepSeek-V4.1-Flash` judge ($T{=}0$); 10k conversation-cluster bootstrap CIs | [`experiments/beam-unified/reports/beam_det_480_summary.json`](../../experiments/beam-unified/reports/beam_det_480_summary.json), [`beam_independent_det_ablation_summary.json`](../../experiments/beam-unified/reports/beam_independent_det_ablation_summary.json), [`dgraph_ablation_summary.json`](../../experiments/beam-unified/reports/dgraph_ablation_summary.json), [`beam_det_vs_llm_spine_summary.json`](../../experiments/beam-unified/reports/beam_det_vs_llm_spine_summary.json) |
| **`beam-watchdog/`** | §3.2, §4.3 | Same-backbone `M0-FTS5` vs. `SMASH Loop` vs. `+Branch` across 480 held-out probes (`100K/500K/1M`) + `500K` 260p replicate (`R50`/`R53`) | 260-probe dev frozen before 480 untouched held-out probes | Official `BEAM` `DeepSeek-V4.1-Flash` judge ($T{=}0$) | [`experiments/beam-watchdog/reports/beam_watchdog_summary.json`](../../experiments/beam-watchdog/reports/beam_watchdog_summary.json) |
| **`beam-10m/`** | §4.3, §6 | `BEAM-10M` full 200 probes (~100M corpus tokens: `dev-40` + frozen `heldout-160`) + `M0-FTS5` baseline + §6 40-probe SQL scan remedy | `freeze.json` locked parameters on `dev-40` before `heldout-160` | Official `BEAM` `DeepSeek-V4.1-Flash` judge + EO Kendall-tau-b | [`experiments/beam-10m/reports/beam_10m_summary.json`](../../experiments/beam-10m/reports/beam_10m_summary.json), [`beam_10m_m0_fts5_summary.json`](../../experiments/beam-10m/reports/beam_10m_m0_fts5_summary.json), [`beam_10m_sql_remedy_summary.json`](../../experiments/beam-10m/reports/beam_10m_sql_remedy_summary.json) |
| **`cl-bench/`** | §4.3, §6, App. A | All 6 stateful `CL-Bench` environments (301 paired instances, `DeepSeek-V4.1-Flash`) + §6 overflow passthrough & `W=8` poker decay audit | Zero domain prompts; git-history-stripped `codebase_adaptation` | Official `CL-Bench` environment evaluators (NormR / Gain vs. `GPT-5.4`) | [`experiments/cl-bench/reports/cl_bench_summary.json`](../../experiments/cl-bench/reports/cl_bench_summary.json), [`cl_bench_remedy_summary.json`](../../experiments/cl-bench/reports/cl_bench_remedy_summary.json) |
| **`longmemeval-unified/`** | §4.3 | `LongMemEval-S` full 500 questions (`seen-254` -> `unseen-246`) + `GLM-5.3` `ho100` | `freeze.json` locked on `seen-254` before `unseen-246` | Official `openai/gpt-4o-2024-08-06` `evaluate_qa.py` judge | [`experiments/longmemeval-unified/reports/lme_s_unified_summary.json`](../../experiments/longmemeval-unified/reports/lme_s_unified_summary.json) |
| **`longmemeval-m/`** | §4.3, §4.5 | `LongMemEval-M` (~476 sessions / 1.21M tokens; `dev_15` -> locked `holdout_120`, incl. 100 paired 10x retention IDs) + 1-shot & 4-round Iter. Dense (`DS` & `GLM`) | `freeze.json` locked on `dev_15` before `holdout_120`; 100% auto-folded `L1 -> L2` above 96 kB | Official `openai/gpt-4o-2024-08-06` `evaluate_qa.py` judge + exact McNemar | [`experiments/longmemeval-m/reports/lme_m_unified_summary.json`](../../experiments/longmemeval-m/reports/lme_m_unified_summary.json), [`lme_m_dense_hybrid_summary.json`](../../experiments/longmemeval-m/reports/lme_m_dense_hybrid_summary.json), [`lme_m_iter_dense_summary.json`](../../experiments/longmemeval-m/reports/lme_m_iter_dense_summary.json) |
| **`locomo-plus-unified/`** | §4.3, §4.5 | `LoCoMo-Plus` full 401 cognitive-disconnect probes (`dev40` -> full-401, `<= 60`-word cap) + 4-round Iter. Dense (`DS` & `GLM` `ho80`) | `dev40` frozen gate (`33/40`, zero override) | Official `openai/gpt-4o-2024-08-06` cognitive judge + exact McNemar | [`experiments/locomo-plus-unified/reports/locomo_plus_unified_summary.json`](../../experiments/locomo-plus-unified/reports/locomo_plus_unified_summary.json), [`locomo_plus_iter_dense_summary.json`](../../experiments/locomo-plus-unified/reports/locomo_plus_iter_dense_summary.json) |
| **`locomo-unified/`** | §4.3 | `LoCoMo` all 10 conversations (1,986 questions: 1,540 Cat 1--4 + 446 Cat 5 adversarial abstention) | `dev5` frozen before `holdout5` | Official `openai/gpt-4o-mini-2024-07-18` J-judge (Cat 1--4) & Cat 5 abstention | [`experiments/locomo-unified/reports/locomo_unified_summary.json`](../../experiments/locomo-unified/reports/locomo_unified_summary.json) |
| **`external-invalidation/`** | §4.3, §4.4 | **`MEME v1.1`**: 100 episodes / 684 post-change questions (canonical & zero-template generic) across `DS-Flash` & `GLM-5.3-Flash`; **`STALE`**: 100 unseen `holdout_100` histories (300 `T1`/`T2` probes) | Benchmark annotations stripped; zero-template generic removes all 118 domain slot/synonym terms & template strings | Official `MEME v1.1` evaluator (filtered & unfiltered 6-task macro) + official `STALE` judge | [`experiments/external-invalidation/reports/meme_v11_summary.json`](../../experiments/external-invalidation/reports/meme_v11_summary.json), [`meme_generic_ablation.json`](../../experiments/external-invalidation/reports/meme_generic_ablation.json), [`stale_summary.json`](../../experiments/external-invalidation/reports/stale_summary.json) |
| **`live-replanning/`** | §4.4 | 120 `SMASH-Conformance` cells (`DS-Flash` + `GLM-5.4`) under 2-round live replanning | 240/240 Turn-1 context SHA-256 verified | Deterministic state machine + Go `pledge-guard` | [`experiments/live-replanning/reports/live_replan_report.json`](../../experiments/live-replanning/reports/live_replan_report.json) |
| **`guard-perturbation/`** | §3.3, §4.4, App. A | 120 `SMASH-Conformance` cells $\times$ 6 perturbations (`P0-P5`, 1,440 cell replays) | Zero-LLM deterministic replay of `core/guard/entity.go` | Deterministic unsafe-write & readable-success counts | [`experiments/guard-perturbation/reports/perturb_replay.json`](../../experiments/guard-perturbation/reports/perturb_replay.json), [`p3_counterfactual.json`](../../experiments/guard-perturbation/reports/p3_counterfactual.json) |

### 2.2 Archived Conformance & Mechanism Evidence (`artifacts/`, Covered by `verify_paper_numbers.py` & `selfcheck.py`)

| Archived Suite | Paper Location | Scope & Size | Primary Archived Artifact |
| :--- | :--- | :--- | :--- |
| **`SMASH-Conformance` (`action-bench-v13-unified`)** | §4.4, Table 6, Fig. 5a, App. A | Block S (48 main + 12 `unseen_faults_12`, 120 fault/readable cells) & Block R (72 scenarios $\times$ explicit/unmarked), deterministic guards (`g_local`, `g_any`, `g_dep`) + step-by-step replay (`step_replay.py`) | [`artifacts/icml-abc/action-bench-v13-unified/analysis_v13_unified.json`](../../artifacts/icml-abc/action-bench-v13-unified/analysis_v13_unified.json) |
| **`action-bench-v12-reasoning-arms`** | §4.4, App. A | `22/24` vs. `3/24` test-time reasoning ablation (`deepseek-flash`, `reasoning_effort=low`, 791 calls) | [`artifacts/icml-abc/action-bench-v12-reasoning-arms/analysis_v12_reasoning_arms.json`](../../artifacts/icml-abc/action-bench-v12-reasoning-arms/analysis_v12_reasoning_arms.json) |
| **`action-bench-v8` / `v9-controls` / `v10-growth` / `v11-revision-form`** | §4.4 (`SMASH-Conformance` lineage) | Conformance guard/volume/revision-form baselines and `Strong Raw-RAG` controls | [`artifacts/icml-abc/action-bench-v8/analysis_action_bench_v8.json`](../../artifacts/icml-abc/action-bench-v8/analysis_action_bench_v8.json) (and sibling `analysis_*.json`) |
| **`phase-transition` (`Ticket-DAG-40`) & `gate-generalization-24` (`Cross-Domain-24`)** | §4.1 footnote 1 | 40 engineering-ticket DAGs ($\rho{=}0.641$, 39/40 success) & 24 cross-domain OOD scenarios (0.752 micro F1) | [`artifacts/icml-abc/phase-transition/analysis_phase_transition.json`](../../artifacts/icml-abc/phase-transition/analysis_phase_transition.json), [`gate-generalization-24/analysis_gate_gen24.json`](../../artifacts/icml-abc/gate-generalization-24/analysis_gate_gen24.json) |
| **`edge-authoring-e2e` / `heldout-nl-authoring` / `corrects-gate-v1`** | §4.1 footnote 1 | Declared-supersession `corrects` gate (0.830 F1, 1.000 `corrects` precision) & zero-tuning ticket DAG authoring | [`artifacts/icml-abc/corrects-gate-v1/analysis_corrects_gate_v1.json`](../../artifacts/icml-abc/corrects-gate-v1/analysis_corrects_gate_v1.json) |
| **`closure-aware-branch` (Go + PG17)** | §4.4, App. A | Cross-track sibling leak test across 90 cells (64/90 $\to$ 0/90 leaks, 0 false drops) | [`artifacts/arch-hardening/closure-aware-branch/report.json`](../../artifacts/arch-hardening/closure-aware-branch/report.json) |
| **`p1-live-eval/` & `pledgemem-bench/`** | Legacy archived baseline packet | Earlier archived evaluation & `human-audit-60` blinded rating packet (preserved for `selfcheck.py` and `verify_paper_numbers.py`, distinct from the unified `$0`-write `experiments/` suites in `smash.tex`) | [`artifacts/p1-live-eval/pareto-audit/analysis_pareto_audit.json`](../../artifacts/p1-live-eval/pareto-audit/analysis_pareto_audit.json) |

---

## 3. Data Hygiene, Cost Ledgers, and Formal-to-Code Audit

1. **Cost & Latency Ledgers**: Three-stage costs $\mathbf{C}_{\text{total}} = (\mathbf{C}_{\text{index}}, \mathbf{C}_{\text{retrieve}}, \mathbf{C}_{\text{inject}})$, wall-clock latencies, and replicate variance audits are consolidated in [`pareto_cost_latency_report.json`](pareto_cost_latency_report.json), and real coding-agent session geometry is recorded in [`session_geometry_1469.json`](session_geometry_1469.json). Temporary runtime caches (`runs/`, `__pycache__/`) are gitignored.
2. **No Fabricated Human Scores**: The 60-item blinded rating packet ([`artifacts/p1-live-eval/human-audit-60/`](../../artifacts/p1-live-eval/human-audit-60/)) is archived for optional independent inspection; human ratings are **not** claimed anywhere in the paper.
3. **Formal-to-Code Guarantee Audit**: See [`THEOREM_CODE_AUDIT.md`](THEOREM_CODE_AUDIT.md) for the clause-by-clause mapping between every formal definition/invariant in [`../smash.tex`](../smash.tex) and [`pgstore/`](../../pgstore/), [`core/`](../../core/), [`experiments/beam-unified/unified_pull.py`](../../experiments/beam-unified/unified_pull.py), and [`formal/`](../../formal/), including explicit scope boundaries and non-isomorphisms.
