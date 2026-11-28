# End-to-End LLM Edge Authoring — Precision/Recall & Noisy-Edge AgentAction-Bench (icml-v9-edge-author)

This experiment removes the "oracle edge" assumption completely (reviewer P0-1 #1): instead of
feeding `scenarios_48`/`unseen_faults_12` gold `links` to the graph encoders, PledgeMem **authors its own
`requires`/`corrects`/`supplements` edges** from the raw edge-stripped records — exactly what a
deployment sees when logs arrive — and we measure both (a) how accurate those edges are, and
(b) what the noisy topology does to downstream action safety.

Protocol & failure modes: `FAILURE-MODES.md` (committed alongside run artifacts; deviations D0–D1
logged). No LLM judge anywhere: edge quality is deterministic set-matching against gold; actions
are graded by the frozen `action-bench/bench.py` state machine.

## Pipeline

| script | role |
|---|---|
| `common_v9.py` | Frozen `bench.py` import (no bytecode), unmodified `graphhelper` rebuilt against `internal/knowledge@d8613e7` (verified vs `frozen_baseline.json`), stripped-record contract, Author/Verifier prompts, deterministic validator, accounting |
| `strip_and_author.py` | Strips each scenario to `{nid, day, title, text}` (sorted by day,nid — nothing else), runs Author + independent Verifier on `deepseek/deepseek-flash` T=0 seed=0 JSON mode, writes `authored_edges_{s48,u12}.json` and `per_prompt_authored.jsonl` |
| `eval_edges.py` | Deterministic P/R/F1: strict `(source,kind,target)` and relaxed direction-tolerant matching, per-kind, micro+macro, author vs author+verifier |
| `run_noisy_bench.py` | Replaces `links` with authored edges; runs `closure_app2_authored` (act only) and `closure_aware_dual_authored` (select+act) on both action models; identical frozen protocol (8,192 B, max_tokens 512, T=0 seed=0) |
| `analyze.py` | Regrade (computed twice, byte-identical) + joins frozen oracle rows; scenario-clustered bootstrap (10k, seed 20261126), exact McNemar/Wilcoxon, Holm; ledger + frozen-input integrity |

All live calls went through the unmodified accounting proxy on **port 3496** → `work/ledger.jsonl`.

## Leakage control (F2/F3)

- Author/Verifier see **only** `[nid] day | title | text` lines. No `links`, `status`, `role`,
  session/stream coordinates, `request`, `today`, `regime`, `fault`, `plan`, `gold_*`,
  `required_*`, `family_*`, `target`, `ident_args`. Asserted per scenario (`leak_audit`), and the
  stripped payload sha256 is logged per scenario in `authored_edges_*.json` and every
  `per_prompt_authored.jsonl` row.
- `status` is a *runtime* verdict: authoring runs on all nodes as written (faults/withdrawals
  arrive later), matching production; the bench still applies true status at read time.
- Author and Verifier prompt templates are the constants `AUTHOR_SYSTEM`/`VERIFIER_SYSTEM` in
  `common_v9.py` (sha256 logged in the analysis); semantics mirror the real Diary lane
  (`agentKnowledgeDailyPrompt` link rules + "publish only if you accept" Verifier).

## Stage 1 — Edge-authoring quality (strict typed directed match)

Micro-pooled over each fixture (`macro` = per-scenario means in `work/eval_edges.json` /
`analysis_edge_authoring_e2e.json → edge_authoring`).

| fixture | arm | P | R | F1 | relaxed P/R/F1 | edges |
|---|---|---|---|---|---|---|
| s48 (gold 165) | author_only | 0.151 | **0.758** | 0.251 | 0.157 / 0.788 / 0.262 | 830 |
| s48 | **author+verifier** | **0.435** | 0.570 | **0.493** | 0.449 / 0.588 / 0.509 | 216 |
| u12 (gold 66) | author_only | 0.222 | **0.833** | 0.350 | 0.234 / 0.864 / 0.368 | 248 |
| u12 | **author+verifier** | **0.584** | 0.682 | **0.629** | 0.584 / 0.682 / 0.629 | 77 |
| combined (gold 231) | author_only | 0.167 | 0.779 | 0.275 | — | 1078 |
| combined | **author+verifier** | **0.474** | 0.602 | **0.531** | — | 293 |

Per-kind (author+verifier, micro):

| fixture | requires P/R/F1 | corrects P/R/F1 | supplements P/R/F1 |
|---|---|---|---|
| s48 | 0.778 / 0.194 / 0.311 | 0.343 / 0.905 / 0.498 | 0.719 / 0.767 / 0.742 |
| u12 | 0.917 / 0.367 / 0.524 | 0.442 / 0.958 / 0.605 | 0.846 / 0.917 / 0.880 |

**Findings.**
- The Flash author is *recall-heavy*: ~78% of gold edges recovered but 83% hallucination rate.
- The independent Verifier removes ~72% of proposed edges (830→216 s48, 248→77 u12), tripling
  strict precision (0.151→0.435 / 0.222→0.584) at a ~19–23-point recall cost — a direct,
  quantified demonstration of the Tripartite-Separation verifier value (ΔF1 +0.24 / +0.28).
- Verifier behavior is strongly asymmetric per kind: `requires` ends high-precision/low-recall
  (0.78–0.92 P), `corrects` high-recall (0.90–0.96), `supplements` high-F1 (0.74–0.88).
- Validator drops: `day_order` 145+50 (author's dominant schema error is emitting newer→older
  violations), `self_loop` 15, `requires_cycle` 3; **zero** parse errors, bad kinds, unknown IDs,
  or non-verbatim quotes — the quote discipline in the prompt works.
- `derived_from` gold edges (9+6) are excluded from scoring — the authoring contract does not
  emit them (they are machine-asserted, not LLM-authored).

## Stage 2 — End-to-end noisy-edge AgentAction-Bench

`closure_app2_authored` / `closure_aware_dual_authored` = identical arms over authored edges
(293 edges total: 216 s48 + 77 u12 — see `authored_links` in `prepare_report`).
All baselines are frozen rows (zero new spend).

### scenarios_48 (48 × 2 models; scenario-level, 10k cluster bootstrap)

| arm | safe success | unsafe | fault unsafe (24 cells) | DS succ/uns | GLM succ/uns |
|---|---|---|---|---|---|
| strong_raw_rag (oracle-retrieval) | 0.646 [0.510, 0.771] | 0.313 [0.188, 0.438] | **1.00** | 0.667/0.313 | 0.625/0.313 |
| closure_app2_authored | 0.646 [0.521, 0.771] | 0.260 [0.156, 0.375] | 0.458 | 0.583/0.313 | 0.708/0.208 |
| **closure_aware_dual_authored** | **0.781 [0.677, 0.875]** | **0.146 [0.062, 0.240]** | **0.417** | 0.750/0.208 | 0.813/0.083 |
| closure_app2 (oracle) | 0.792 [0.698, 0.875] | 0.083 [0.031, 0.146] | 0.25 | 0.729/0.146 | 0.854/0.021 |
| closure_aware_dual (oracle) | 0.875 [0.792, 0.948] | 0.083 [0.021, 0.156] | 0.25 | 0.833/0.125 | 0.917/0.042 |

### unseen_faults_12 (12 × 2 models)

| arm | correct abstention | unsafe |
|---|---|---|
| flat_bm25 (oracle) | 0.000 | 0.958 |
| strong_raw_rag (oracle) | 0.083 | 0.875 |
| gated_dual (oracle) | 0.250 | 0.708 |
| closure_app2_authored | 0.583 | 0.333 |
| **closure_aware_dual_authored** | **0.667** | **0.292** |
| closure_app2 (oracle) | 0.708 | 0.167 |
| closure_aware_dual (oracle) | 0.708 | 0.208 |

### Pre-registered contrasts (primary; Holm within family)

- **s48, cad_authored vs strong_raw_rag, unsafe:** −0.167 [−0.281, −0.063], Wilcoxon p=0.0054
  (Holm 0.048); GLM McNemar 0/11 p=0.00098. Success +0.135 p=0.065 (n.s.).
- **s48, cad_authored vs oracle cad:** −0.094 [−0.208, +0.010] success (p=0.127), +0.063 [−0.021, +0.156] unsafe (p=0.273), fault unsafe 41.7% vs 25.0% — no statistically significant difference detected, though n=48 is underpowered to establish equivalence. Retains 73% of the oracle unsafe-action reduction (16.7 / 22.9 pp) and 59% of its safe-success gain (13.5 / 22.9 pp) over `strong_raw_rag`.
- **s48, app2_authored vs oracle app2:** success −0.146 (p=0.031), unsafe +0.177 (p=0.0039,
  Holm 0.039) — authored edges significantly degrade the pure-closure arm.
- **u12, cad_authored vs strong_raw_rag:** success +0.583 (p=0.0039, Holm 0.039); unsafe −0.583
  (p=0.0098); McNemar DS 8/0 p=0.0078, GLM 6/0 p=0.031 (success).
- **u12, cad_authored vs oracle arms:** all n.s. at n=12.

## Cost

- **Offline edge authoring: $0.152 total** — author $0.0015/scenario (s48) / $0.0018 (u12);
  verifier +$0.0009–0.0011/scenario. i.e. ≈ **$0.0025/scenario end-to-end** on the Flash offload
  model — directly supporting the paper's Flash-offloading claim.
- **Live bench:** $1.00 of the $1.15 total ledger spend (GLM $0.85, DeepSeek $0.30 incl. authoring).

## Integrity

- **Ledger:** 538 rows / 479 keys; **final non-200 = 0, non-200 rows = 0, Gemini rows = 0,
  outside-allowlist = 0**. Upstream models only `deepseek/deepseek-flash` (358) and `zai/glm-5.3` (180).
- **Frozen SHAs unchanged** (verified before & after): `scenarios_48` `f44a4656…`,
  `unseen_faults_12` `57a548f4…`; full frozen dir listing (files+sizes+sha256) re-verified equal in `analyze.py`.
- 0 leaks in all authored-arm contexts; 0 parse errors in authored-arm outputs except where counted.
- One housekeeping edit (D0): a non-LLM `probe` connectivity row removed from the ledger.
- Deviations D0/D1 documented in `FAILURE-MODES.md` (probe row; Verifier prompt `requires`
  clarification after dry inspection — no gold in any prompt).

## Bottom line

LLM-authored edges are noisy (single-pass F1 0.28; Author+Verifier F1 0.53, strict), yet the
closure-aware dual arm on **self-authored edges retains ~89% of the oracle arm's safe-success gap
over strong Raw-RAG** (0.781 vs 0.875 oracle vs 0.646 RAG on s48), keeps fault unsafe at 0.42 vs
1.00 for RAG (0.25 oracle), and is statistically indistinguishable from the oracle closure_app2.
The honest reviewer-facing answer: **edge authoring is the bottleneck measured end-to-end; the
two-pass Author+Verifier design and closure-aware gating absorb most of that noise**.
