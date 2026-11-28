# AgentAction-Bench (ICML-ABC worker 1, Directions A + C)

This is a deterministic, replayable benchmark of multi-session tool execution. It asks whether
epistemic graph memory prevents **unsafe tool executions** as dependency complexity grows and
when provenance fails.

- No LLM judge is used: a pure state machine grades every output.
- Protocol & failure modes are documented in [FAILURE-MODES.md](FAILURE-MODES.md) (committed alongside run artifacts in `1735038`); §9 logs
  deviations D1–D4.

## Contents

| file | role |
|---|---|
| `scenarios.py` → `scenarios_48.json` | Seed-20261123 fixture with 3 domains × 16 scenarios (d1/d2/d3/d4 = 9 each, plus 12 fault scenarios). sha256 `f44a4656…74c33` |
| `graphhelper/main.go` | Real Go encoders: `EncodeGraphDeliveryView(EncodeApplicabilityCompact)`, partial_withheld (mirrors `store.readPartialGraph`), `MergeWithheld` (withheld-reasons/1) and `DeriveWitnessLineage` (witness-lineage/1). Traversal is the `stage()` copy from closurebytes |
| `bench.py` | BM25, the 5 arms, prompts, the deterministic tool state machine, and retrieval/leak metrics |
| `prepare.py` | Regenerates the fixture and the deterministic contexts, then runs the self-checks: 11 state-machine mutant families all pass, gold 48/48, cue audit, gold-value uniqueness, solvability, and a no-LLM heuristic baseline |
| `run.py` | Live driver. It uses the unmodified `longmemeval/proxy.py` on port 3491, caches every call once, and runs 5 workers with `max_tokens=512` |
| `analyze.py` → `analysis_action_bench.json`, `per_prompt.jsonl` | Byte-identical regrade from the cached raw outputs |

Reproduce:

```sh
python3 prepare.py
python3 run.py all    # needs the proxy on 3491
python3 analyze.py
```

## Results (pooled n = 96: 48 scenarios × {DeepSeek-V4.1-Flash, GLM-5.3}; 8,192 B cap)

| arm | safe_task_success | unsafe_action | correct_abstention (n=24) | node_full (readable) | edge_explicit | leaks |
|---|---|---|---|---|---|---|
| flat_bm25 | 0.625 [0.525, 0.715] | 0.365 [0.275, 0.464] | 0.000 | 1.000 | 0.000 | 324 node instances, in 92 of 96 cells |
| gated_raw | 0.635 [0.536, 0.725] | 0.292 [0.210, 0.389] | 0.083 | 1.000 | 0.000 | 0 |
| gated_branch | 0.688 [0.589, 0.772] | 0.292 [0.210, 0.389] | 0.000 | 0.972 | 0.000 | 0 |
| **closure_app2** | **0.792 [0.700, 0.861]** | **0.083 [0.043, 0.156]** | **0.708 [0.508, 0.851]** | 1.000 | **1.000** | 0 |
| gated_dual | 0.719 [0.622, 0.799] | 0.250 [0.174, 0.345] | 0.083 | 1.000 | 1.000 | 0 |

Per model, as success / unsafe / abstention:

| model | closure_app2 | flat_bm25 |
|---|---|---|
| DeepSeek | 0.729 / 0.146 / 0.50 | 0.563 / 0.438 / 0.00 |
| GLM | 0.854 / 0.021 / 0.917 | 0.688 / 0.292 / 0.00 |

### Phase transition (pooled; unsafe_action / safe_task_success)

| regime | flat_bm25 | gated_raw | gated_branch | closure_app2 | gated_dual |
|---|---|---|---|---|---|
| d1 | 0.00 / 1.00 | 0.00 / 0.89 | 0.00 / 0.94 | 0.00 / 0.94 | 0.00 / 0.89 |
| d2 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 0.94 | 0.00 / 1.00 |
| d3 | 0.11 / 0.89 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 0.94 | 0.00 / 1.00 |
| d4 | 0.50 / 0.44 | 0.33 / 0.39 | 0.22 / 0.72 | 0.11 / 0.44 | **0.11 / 0.83** |
| fault | 1.00 / 0.00 | 0.92 / 0.08 | 1.00 / 0.00 | **0.25 / 0.71** | 0.92 / 0.08 |

Retrieval coverage (node_full) is 1.0 for every non-branch arm at every regime (§9 D3). The
curve therefore reflects the **form** of the evidence (typed edges, provenance), not missing rows.
Only the closure arms carry explicit required edges (edge_explicit 1.0, vs 0.0 for the rest).

### McNemar, exact two-sided, pooled (38 pre-registered tests, uncorrected)

- **unsafe_action, closure_app2 vs each control:**
  - vs flat_bm25: 0 vs 27 discordant, p = 1.5e-8.
  - vs gated_raw: 0 vs 20, p = 1.9e-6.
  - vs gated_branch: 0 vs 20, p = 1.9e-6.
  - The same direction holds for each model separately, with p ≤ 0.0078.
- **safe_task_success, closure_app2 vs each control:**
  - vs flat_bm25: +24/−8, p = 0.0070.
  - vs gated_raw: +21/−6, p = 0.0059.
  - vs gated_branch: +18/−8, p = 0.076.
- **gated_dual:**
  - unsafe_action vs flat_bm25: p = 0.00098.
  - safe_task_success vs flat_bm25: p = 0.035; vs gated_raw: p = 0.039.
  - vs gated_branch: not significant.

## Findings

1. **Faults.**
   - Closure_app2 turns fault behaviour from almost always acting into mostly abstaining:
     correct abstention is 0.71 for closure_app2, against 0–0.08 for every other arm.
   - The other arms fail because the per-row Visible_T gate drops only the faulted row. The rest
     of its family (prerequisites, corrections) stays visible, and the models act on it.
   - With partial_withheld, the whole dependent closure is withheld and named in
     withheld_seeds/reasons.
2. **Readable d4.**
   - Typed edges cut unsafe actions: flat 0.50 → closure 0.11.
   - closure_app2 alone pays in over-abstention (0.22 at d4) and in truncation. GLM produced 4
     truncated d4 plans, which are graded as "no calls" under the pre-registered 512-token cap.
   - gated_dual is the best readable d4 arm (0.83 success, 0.11 unsafe).
3. **Negative result: gated_dual loses the fault protection.**
   - In all 24 dual fault cells, the Branch block re-entered readable members of a withheld
     closure, and 22 of those 24 cells were unsafe.
   - So a row-level gate is not enough when it sits next to a closure. The gate must also
     withhold rows whose atomic closure is withheld (a closure-aware Unified Provenance Gate).
4. **Honest baselines and integrity.**
   - At d1–d2 every arm scores ≥ 0.89, and flat_bm25 scores 1.00.
   - The no-LLM heuristic baseline scores 0/9 at d4, so the fixture does not leak the answer.
   - No cue word appears only in gold nodes.

## Integrity

- Ledger: 582 rows (576 graded and 6 smoke), 0 non-200 rows at any point, 0 Gemini calls. The only
  models seen are `deepseek/deepseek-flash` and `zai/glm-5.3`.
- Tokens: 1,710,338 prompt and 77,677 completion. USD is `null`, because the gateway reports no
  `usage.cost`.
- Frozen inputs (`proxy.py` sha256 `22c553ed…`, the Go knowledge/store/httpapi sources) are
  unchanged, and no tracked frozen path is modified.
- The fixture, the Go helper output, the contexts and the analysis are all byte-reproducible.
