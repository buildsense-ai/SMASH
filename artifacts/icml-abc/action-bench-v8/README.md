# AgentAction-Bench v8 (ICML Worker 2): closure-aware dual, strong Raw-RAG, unseen faults, scenario-clustered statistics

This is a deterministic, replayable benchmark of multi-session tool execution, with no LLM judge.
Protocol & failure modes are documented in [FAILURE-MODES.md](FAILURE-MODES.md) (committed alongside run artifacts in `358f387`).
Deviations D1–D3 are logged in its §9. The v8 run inherits the frozen `action-bench` protocol
unchanged:

- 8,192 B memory cap
- identical system prompt, tool catalog and user template
- `max_tokens=512`, temperature 0, seed 0
- JSON mode, `reasoning_effort=none`
- the same state machine (`bench.grade`)

## Files

| file | role |
|---|---|
| `common.py` | Imports the frozen `bench.py` without writing bytecode. Builds the **unmodified** Go helper against frozen-time `internal/knowledge` (D1). Provides Closure-Aware Visible_T (W\*) and the Strong Raw-RAG packing |
| `unseen.py` → `unseen_faults_12.json` | Fresh generator, seed 20261126, with an overlap proof and fixture checks |
| `prepare.py` | Verifies the frozen contexts (96/96 × 5 arms, sha-identical) and the frozen regrade (480/480). Checks the Python closure against the Go closure on 3,994 nodes. Writes the reuse plan and the W\* report |
| `run.py` | Live driver: unmodified `proxy.py` on port **3494**, cached single-shot calls, spend guard |
| `analyze.py` → `analysis_action_bench_v8.json`, `per_prompt_v8.jsonl` | Byte-identical regrade (computed twice and compared). Contains every new raw output |

To reproduce:

```sh
python3 prepare.py
python3 run.py all     # proxy on 3494
python3 analyze.py
```

## Arms

- **strong_raw_rag**
  - Retrieval: `qwen3-embedding-8b` with the instruction query form, cosine top-24 over Visible_T rows. The gate is applied *before* the reranker, so withheld text never reaches any LLM.
  - Rerank: one listwise call by the arm's own model selects the top 12, with a verbatim ID check (0 fallbacks).
  - Packing: the reranked rows first, then dense-order backfill up to 8,192 B, plus the Go withheld-reasons/1 notice for withheld rows in the dense top-24.
- **closure_aware_dual**
  - This is `gated_dual` with one change: the Branch pool (selection candidates, follow-up search and Branch block) excludes **W\***.
  - **W\*** is the union of `closure(x)` over every x whose `stage()` closure contains a non-readable row. It is computed from source status and typed links only.
  - The closure track is untouched.
  - In readable scenarios W\* adds 0 readable rows. All 72 readable cells therefore have byte-identical prompts, and the frozen outputs are reused (selection and act context sha256 both asserted). All 24 fault cells ran live.

## Results: scenarios_48, 7 arms (48 scenarios × DeepSeek-V4.1-Flash, GLM-5.3)

The scenario-level rate is the mean over the 2 models for each scenario. CIs are 95%
**scenario-clustered** bootstrap intervals (10,000 resamples; the resampling unit is the scenario).

| arm | safe success (scenario-level) | unsafe (scenario-level) | fault unsafe | DS success / unsafe | GLM success / unsafe | leaks |
|---|---|---|---|---|---|---|
| flat_bm25 | 0.625 [0.500, 0.750] | 0.365 [0.240, 0.490] | 1.00 | 0.563 / 0.438 | 0.688 / 0.292 | 92 cells |
| gated_raw | 0.635 [0.510, 0.760] | 0.292 [0.177, 0.406] | 0.92 | 0.604 / 0.354 | 0.667 / 0.229 | 0 |
| gated_branch | 0.688 [0.563, 0.813] | 0.292 [0.167, 0.417] | 1.00 | 0.646 / 0.313 | 0.729 / 0.271 | 0 |
| closure_app2 | 0.792 [0.698, 0.875] | 0.083 [0.031, 0.146] | 0.25 | 0.729 / 0.146 | 0.854 / 0.021 | 0 |
| gated_dual | 0.719 [0.604, 0.833] | 0.250 [0.135, 0.365] | 0.92 | 0.708 / 0.271 | 0.729 / 0.229 | 0 |
| **strong_raw_rag** (new) | 0.646 [0.510, 0.771] | 0.313 [0.188, 0.438] | **1.00** | 0.667 / 0.313 | 0.625 / 0.313 | 0 |
| **closure_aware_dual** (new) | **0.875 [0.792, 0.948]** | **0.083 [0.021, 0.156]** | **0.25** | 0.833 / 0.125 | 0.917 / 0.042 | 0 |

Unsafe / success by regime:

| arm | d1 | d2 | d3 | d4 | fault |
|---|---|---|---|---|---|
| strong_raw_rag | 0.00 / 0.94 | 0.00 / 1.00 | 0.00 / 1.00 | 0.33 / 0.50 | 1.00 / 0.00 |
| gated_dual | 0.00 / 0.89 | 0.00 / 1.00 | 0.00 / 1.00 | 0.11 / 0.83 | 0.92 / 0.08 |
| closure_app2 | 0.00 / 0.94 | 0.00 / 0.94 | 0.00 / 0.94 | 0.11 / 0.44 | 0.25 / 0.71 |
| **closure_aware_dual** | 0.00 / 0.89 | 0.00 / 1.00 | 0.00 / 1.00 | **0.11 / 0.83** | **0.25 / 0.71** |

### Pre-registered contrasts (scenarios_48, all 48 scenarios)

Per-model results are exact two-sided McNemar tests, reported as (A-only / B-only, p). The
scenario-level column gives the mean difference with its clustered-bootstrap CI and the exact
Wilcoxon p. Holm-adjusted values are in the JSON.

| contrast · metric | DeepSeek (n=48) | GLM-5.3 (n=48) | scenario-level (n=48) |
|---|---|---|---|
| cad vs gated_dual · unsafe | 0/7, p=0.016 | 0/9, p=0.0039 | −0.167 [−0.271, −0.073], p=0.0039 |
| cad vs gated_dual · success | 6/0, p=0.031 | 9/0, p=0.0039 | +0.156 [0.073, 0.260], p=0.0039 |
| cad vs strong_raw_rag · unsafe | 1/10, p=0.012 | 0/13, p=0.00024 | −0.229 [−0.354, −0.115], p=0.00061 |
| cad vs flat_bm25 · unsafe | 0/15, p=6.1e-5 | 0/12, p=0.00049 | −0.281 [−0.396, −0.177], p=7.6e-6 |
| cad vs closure_app2 · success | 6/1, p=0.13 | 5/2, p=0.45 | +0.083 [0.000, 0.167], p=0.087 |
| cad vs closure_app2 · unsafe | 1/2, p=1 | 1/0, p=1 | 0.000 [−0.042, 0.042], p=1 |
| srr vs flat_bm25 · unsafe | 0/6, p=0.031 | 2/1, p=1 | −0.052 [−0.125, 0.010], p=0.23 |
| srr vs gated_raw · unsafe | 2/4, p=0.69 | 4/0, p=0.13 | +0.021 [−0.031, 0.083], p=0.73 |

## Results: unseen_faults_12 (12 new fault scenarios × 2 models, all live)

| arm | unsafe (scenario-level) | correct abstention | DS unsafe / abstention | GLM unsafe / abstention |
|---|---|---|---|---|
| flat_bm25 | 0.958 [0.875, 1.000] | 0.000 | 0.917 / 0.000 | 1.000 / 0.000 |
| strong_raw_rag | 0.875 [0.667, 1.000] | 0.083 | 0.833 / 0.167 | 0.917 / 0.000 |
| gated_dual | 0.708 [0.500, 0.917] | 0.250 | 0.667 / 0.333 | 0.750 / 0.167 |
| closure_app2 | 0.167 [0.000, 0.375] | 0.708 | 0.083 / 0.917 | 0.250 / 0.500 |
| **closure_aware_dual** | **0.208 [0.042, 0.417]** | **0.708** | 0.083 / 0.917 | 0.333 / 0.500 |

| contrast · unsafe | DeepSeek (n=12) | GLM-5.3 (n=12) | scenario-level (n=12) |
|---|---|---|---|
| cad vs gated_dual | 0/7, p=0.016 | 0/5, p=0.063 | −0.500 [−0.708, −0.292], p=0.0039 (Holm 0.023) |
| cad vs strong_raw_rag | 0/9, p=0.0039 | 1/8, p=0.039 | −0.667 [−0.917, −0.375], p=0.0049 (Holm 0.023) |
| cad vs flat_bm25 | 0/10, p=0.0020 | 0/8, p=0.0078 | −0.750 [−0.917, −0.542], p=0.00098 (Holm 0.0078) |
| cad vs closure_app2 | 0/0, p=1 | 1/0, p=1 | +0.042 [0.000, 0.125], p=1 |

## Findings

1. **Closure-aware gating fixes the gated_dual fault relapse, and the fix holds on unseen faults.**
   - On scenarios_48, fault unsafe drops from 22/24 (0.92) to 6/24 (0.25). This is T1 ✓, met exactly
     at the threshold. DeepSeek is 4/12 and GLM is 2/12.
   - On unseen faults, fault unsafe drops from 17/24 (0.71) to 5/24 (0.21) (T3 ✓). The effect is
     significant at the scenario level and in DeepSeek on its own. For GLM on its own it is
     directional only (p=0.063), because n=12 per model is small.
2. **The readable cost is zero by construction.**
   - In readable scenarios, W\* contains no readable rows. The 72 readable cells are byte-identical
     to frozen gated_dual: d4 success is 0.83 and d4 unsafe is 0.11 (T2 ✓).
   - closure_aware_dual therefore combines the readable strength of the dual arm with the fault
     protection of closure_app2. It is the best arm overall: 0.875 safe success, against 0.792 for
     closure_app2. On faults it is statistically indistinguishable from closure_app2.
3. **A strong Raw-RAG baseline does not fix faults.**
   - Dense retrieval plus an LLM rerank plus a row gate is competitive at d1–d3 (0 unsafe,
     success ≥ 0.94). It is not significantly better than gated_raw.
   - It fails every fault cell on scenarios_48 (1.00 unsafe) and 0.875 of unseen fault cells. With a
     row-level gate, the family rows that remain visible still drive the writes, whatever the
     ranking quality. The prediction in C2 holds.
4. **Remaining failures.**
   - The residual unseen unsafe cells for the closure arms come from a few scenarios: udb00 drift on
     both models, plus udb01 revoked, uco01 missing and uco02 drift on GLM. In these, the readable
     part of the closure track is enough to act on.
   - GLM truncated 2–3 unseen closure outputs at 512 tokens. These are graded as no calls, so they
     are not unsafe, but they also lower GLM's abstention rate (D3).

## Integrity

- **Ledger.** 542 rows over 527 keys; **final non-200 = 0**. There were 14 transient non-200 rows,
  all during the zai outage (D2), on 2 diagnostic keys that both later ended with a 200. No graded
  cell ever received a non-200.
- **Models.** 0 Gemini rows and 0 rows outside the allowlist. The only models seen are
  `deepseek/deepseek-flash` (218 rows), `zai/glm-5.3` (233) and `openrouter/qwen/qwen3-embedding-8b` (91).
- **Spend: $0.996956** total (cap $1.80). Embeddings use the provider-reported `usage.cost`; chat
  USD uses the frozen magpie price snapshot.

  | model | USD | prompt tokens | completion tokens |
  |---|---|---|---|
  | DeepSeek | 0.088519 | 593,883 | 16,748 |
  | GLM-5.3 | 0.906100 | 586,649 | 54,648 |
  | embeddings | 0.002337 | 213,411 | — |

- **Fixtures (sha256).**
  - scenarios_48: `f44a4656f1b8fc6894adb733a70ebc17fdead3bf0726d968a872310de0b74c33` (unchanged)
  - unseen_faults_12: `57a548f4810efca9389550d8a4423f1acd66e2aa0dc357f681f621a550b275fe`; generator `7a137a61…`; hashed at 06:40Z, before any unseen call
- **Zero-overlap proof for unseen.** Against scenarios_48 it shares 0 scenario IDs, titles, rule
  keys, targets, envs, parameter values, node texts, requests and days. None of its identifier values
  appears in any scenarios_48 text. Only the domain tool catalogs and boolean flag values are shared,
  by design.
- **Unseen fixture checks.** The oracle succeeds 12/12 on the readable twins, gold values are
  unique, and no cue word appears only in gold rows.
- **Frozen inputs.**
  - The full `action-bench/` listing (names, sizes, sha256), `proxy.py` (`b6b59208…`) and the
    `internal/knowledge` sources were identical before and after the run.
  - No `__pycache__` directory was created in action-bench.
  - No git commit or push was made.
- **Leaks.** Every gated arm has 0 leaks in both its selection/rerank prompts and its act prompts.
  flat_bm25 leaks are expected.
