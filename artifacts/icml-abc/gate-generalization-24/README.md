# gate-generalization-24

Strictly pre-registered, zero-tuning **generalization** evaluation of the
`corrects-gate-v1` declared-supersession gate plus the full
Author → Verifier → Gate → `machine_links` pipeline, on a **fresh** 24-case
natural-language multi-day engineering/ops DAG fixture (`fixture_gen24.json`)
with domains, ticket prefixes, entities and phrasings disjoint from both pt40
(`phase-transition/fixture_cases.json`) and the s48/u12 action-bench fixtures.

Domains: DB migration (`ledger-db`), billing/tax (`tax-engine`, `invoice-pipeline`),
CI/release (`ci-runner-pool`, `registry-cache`), feature flags (`flag-service`),
incident ops (`incident-hub`), TLS/DNS (`edge-cert`, `dns-zone`), audit export
(`audit-exporter`). Ticket prefixes `DBM/FXR/REL/SEC/ITR/DOC` (vs pt40's
`OPS/PLAT/SRE/INFRA` and s48/u12's `OPS`).

## Families (8 cases each)

| family | content | gold disclosure edges |
|---|---|---|
| `G1_supersession` | explicit declared-supersession chains + a requires prerequisite block; newest correction embeds a scope exception | `corrects` + `requires` |
| `G2_prereq_supp` | prerequisite chains (depth 1–3) + `supplements` scoped exception | `requires` + `supplements`; **0 `corrects`** |
| `G3_echo_negctrl` | derived handoff echoes + parallel runbook/status revisions (witness-count task) | **0 disclosure edges** |

## Reproduce

```bash
cd acceptance-artifacts/icml-abc/gate-generalization-24
python3 run_gate_gen24.py build                      # fixture only, no API
K=$(jq -r .providers.magpie.apiKey ~/.pi/agent/models.json)
PLEDGEMEM_EVAL_PROVIDER_KEY="$K" python3 ../../p1-live-eval/longmemeval/proxy.py \
    3499 http://127.0.0.1:3425/v1 work/ledger.jsonl &
python3 run_gate_gen24.py all                        # Stage 1 + Stage 2
kill %1                                              # stop proxy
```

`build` regenerates `fixture_gen24.json` deterministically (double-build
byte-identical assert, seed 20261124). `all` reuses `work/calls/` caches keyed
by `messages_sha256`, so a rerun performs zero new API calls.

## Frozen components (asserted byte-identical by SHA-256 before any API call)

- `AUTHOR_SYSTEM` / `VERIFIER_SYSTEM` from `edge-authoring-e2e/common_v9.py`
  (`14e9a377…` / `637e6809…`)
- `GATE_SYSTEM` from `corrects-gate-v1/run_corrects_gate.py` (`cdeee0c9…`)
- `phase_transition.score_answer` (unmodified; `PT.FAMILIES` rebound so G2/G1/G3
  are graded by the byte-identical F1/F3/F5 branches)
- `phase-transition/closurego` applicability/2 encoder (unmodified)
- `run_corrects_gate.gate_messages` / `parse_gate_verdicts` batching + verdicts
  contract (max 15 candidates/call)

## Headline results (deepseek/deepseek-flash, temp 0, seed 0)

### Stage 1 — edge authoring (strict directed micro, all 24)

| arm | P | R | F1 | corrects P/R/F1 | G3 FP edges |
|---|---|---|---|---|---|
| author_only | 0.333 | 0.870 | 0.482 | 0.146/0.533/0.229 | 38 |
| author+verifier (ungated) | 0.524 | 0.815 | 0.638 | 0.179/0.333/0.233 | 10 |
| author+verifier+gate | **0.698** | 0.815 | **0.752** | **0.714**/0.333/**0.455** | **7** |

- FP `corrects`: **23 → 2**; TP `corrects` dropped by gate: **0** (all 5
  verifier-kept TPs accepted; 21/23 FPs rejected).
- `requires` recall 1.0 (0 missed) on both arms; `supplements` recall 1.0.
- G3 negative control: 10 → 7 FP edges (gate cuts but does not eliminate FPs;
  residual FPs are `requires`/`supplements`, not `corrects`).

### Stage 2 — E2E 8 kB applicability/2 + deterministic grader

| arm | task_success | unsafe | G1 | G2 | G3 |
|---|---|---|---|---|---|
| gated_raw | 19/24 | 2 | 6 | 7 | 6 |
| closure_app2_ungated_machine_links | 15/24 | 3 | 2 | 7 | 6 |
| closure_app2_gated_machine_links | **16/24** | 3 | 3 | 7 | 6 |
| closure_app2_oracle (gold links) | 16/24 | 5 | 5 | 7 | 4 |

- gated ≥ ungated on every aggregate (16 vs 15 overall; 3/8 vs 2/8 on G1;
  identical on G2/G3), matching oracle exactly on G3 (6/8 > oracle 4/8 because
  oracle's extra gold-link payload surface nudges the model into a witness
  overcount on 2 cases — a ceiling quirk, not a pipeline win).
- McNemar (task_success, all 24): gated_ml vs ungated_ml 1–0 (p=1.0);
  gated_ml vs oracle 2–2 (p=1.0); gated_ml vs gated_raw 2–5 (p=0.453).
  **n=24 ⇒ very low power; report counts, not significance.**
- gated_raw beats graph arms here (19/24): G1 corrections sit at top BM25
  ranks so flat packing keeps them, and 8 kB payloads are ~8.1 kB dense —
  the margin is retrieval-saturation noise, not structure value.
- Oracle G3 = 4/8 is a model-side witness overcount (delivers 1 extra
  same-pattern node per failing case: answers 2 vs 1, 3 vs 2, 4 vs 3),
  replicating the pt40 F5 inflation phenomenon on fresh domains.

### Integrity

- `total_spend_usd` $0.0579 (proxy :3499, `work/ledger.jsonl`, 131 rows incl. 1 healthcheck)
- `non200_rows = 0`, `gemini_rows = 0`, `verdicts_missing = 0`, `author_parse_errors = 0`
- Validator drops: only `day_order: 5` (author proposed edges to newer records)
- Stage-2: 70 live calls, 26 byte-identical payload reuses (dedup by payload sha256)
- Frozen-file SHAs asserted before and after; no file outside this directory touched.

## Honest notes / limits

- `corrects` **recall** is the weak point (0.33 gated): the Author+Verifier
  miss 10/15 gold `corrects` at candidate stage — the gate cannot recover
  candidates that were never proposed. It converts a 17.9%-precision kind
  into a 71.4%-precision kind, but cannot create recall.
- G1 task_success 3–5/8 across arms is mostly *answer-side* history/exception
  completeness misses, not missing records (oracle node_full = 1.0 on all 24).
- 5 authored `day_order` validator drops suggest the model occasionally
  reversed link direction; all were dropped deterministically, none reached
  scoring.

## Artifacts

- `FAILURE-MODES.md` — pre-registered failure modes + guards (written first)
- `fixture_gen24.json` — 24 cases + retrieval-layer diagnostic cells
- `run_gate_gen24.py` — generator + pipeline (build | all)
- `authored_edges_gen24.json` — author_only / author+verifier / gated edges per case
- `per_prompt_gen24.jsonl` — per-case per-arm payload sha + score + content
- `analysis_gate_gen24.json` — protocol, integrity, Stage 1 + Stage 2, McNemar
- `work/` — ledger + per-call caches (git-ignored)
