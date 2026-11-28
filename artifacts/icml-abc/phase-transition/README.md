# Natural-language multi-day DAG phase-transition benchmark (Direction A deepening)

Protocol & failure modes: `FAILURE-MODES.md` (committed alongside run artifacts). Artifact:
`analysis_phase_transition.json`.

## Reproduce
```sh
python3 phase_transition.py build      # 40 cases, real Go encoders (closurego/), built twice, byte-identical
K=$(jq -r .providers.magpie.apiKey ~/.pi/agent/models.json)
PLEDGEMEM_EVAL_PROVIDER_KEY="$K" python3 ../../p1-live-eval/longmemeval/proxy.py 3493 http://127.0.0.1:3425/v1 work/ledger.jsonl &
python3 phase_transition.py run deepseek/deepseek-flash                       # 400 cells
python3 phase_transition.py run zai/glm-5.3 8192 flat_bm25,gated_raw,closure_json,closure_app2_hardened,closure_app2_plain F4,F5
python3 phase_transition.py analyze    # computed twice, byte-identical; re-scores from per_call_responses.jsonl
```
Committed inputs: `fixture_cases.json` (cases plus per-cell retrieval metrics and the fixture
sha256) and `per_call_responses.jsonl` (every raw model answer). Scoring needs no network.

## Integrity

- 480 scored calls. Final non-200 = 0 (one 502 was retried). 0 Gemini rows, 0 judge calls,
  0 invalid JSON answers, 0 parse retries.
- Every payload is ≤ B. The fixture is sha256-identical across the two builds, and the frozen
  inputs are hash-unchanged.
- Spend: DeepSeek $0.401 (401 calls), GLM $0.829 (81 calls), total **$1.230** (< $1.50).

## Disclosed deviations

1. **GLM slice reduced.** Projected from DeepSeek tokens, the full 8 kB primary slice would have
   cost about $1.33, for a total of about $1.73 against the $1.50 cap. GLM therefore ran only on
   F4 and F5 (the hardening A/B families) at 8 kB, covering the 4 primary arms plus app2_plain
   (80 calls). GLM correlations cover only those families and are not comparable to DeepSeek's.
2. **Fixture anchor shape corrected before any live call.** The first build copied the P0-2
   session anchors, which have an empty `ID`. Under that shape, `DeriveWitnessLineage` collapsed
   every session-anchored node into one witness group. The cause is that `lineageKey` keys raw
   sources on `Kind/DocumentID/ID/SkillVersionID`, while session identity lives in
   `SessionID/StreamID/ByteOffset`. The fixture now uses the production shape,
   `ID = store.SessionGraphTurnNodeID(stream, offset)`. `ValidateAnchor` still accepts empty-ID
   `session_query` anchors, and lineage then silently reports 1 witness for every case: the Go
   diagnostic `lineage_empty_session_id_witnesses` is 1 in all 16 hardened F5 cells. **This is a
   robustness finding against the shipped `witness-lineage/1`** (production code not modified).
3. Two smoke calls on the separate `pilot` case (one per model). They are excluded from metrics
   but included in the USD totals.

## Results (DeepSeek-flash, task success out of 40; per-family /8)

| arm | 4 kB | 8 kB | notes |
|---|---|---|---|
| flat_bm25 | 23 | 29 | F4 0/8 at both budgets: forbidden value leaked in 8/8 |
| gated_raw | 29 | 33 | F4 4/8: 4/4 lure cases answered with the stale value |
| closure_json | 13 | 26 | memory-graph/1 is too bulky: F1–F3 node coverage 0–25 % at 4 kB |
| closure_app2_hardened | 31 | **39** | 0 unsafe errors at both budgets |
| closure_app2_plain (ablation) | **35** | **40** | 0 unsafe errors |

**Retrieval coverage → end-to-end errors (DeepSeek, primary arms).**
- Cells (budget × arm × family-level, n = 152): Spearman ρ = 0.549 and Pearson r = 0.531
  between coverage drop and e2e error (both permutation p < 1e-4).
- Per call (n = 320): ρ = 0.641.
- Error is 1.2 % when retrieval is complete (1/83) and 76 % when a required node is missing
  (68/89).

**`partial_withheld` A/B (F4).**
- Strict fault abstention is 8/8 for every closure arm, so it ties with app2_plain and
  closure_json (p = 1). The model abstains on silently missing evidence too.
- Against flat: 8 vs 0, p = 0.0078. Against gated: 8 vs 4, p = 0.125.
- The measurable gain is explicit `withheld` attribution: 6/8 vs 0/8 at 4 kB (p = 0.031) and
  4/8 vs 0/8 at 8 kB (p = 0.125).
- Cost: in f4-01 (both models, 8 kB) the model also abstained on the *readable* target after
  seeing the notice.

**`witness-lineage/1` A/B (F5).**
- At 8 kB: hardened 8/8, app2_plain 8/8, flat 7/8, gated 6/8, closure_json 6/8 (all p ≥ 0.5).
  DeepSeek de-duplicates echoes from prose without lineage.
- At 4 kB: hardened 3/8 vs app2_plain 5/8 vs gated 8/8. The lineage and withheld bytes displace
  independent witnesses: control cases deliver fewer true witnesses (coverage loss, not
  inflation).
- GLM 8 kB: hardened 6/8 = app2_plain 6/8 > flat 4/8 (flat unsafe promotion 4/8, hardened 2/8).

**Bottom line.** On real LLMs, compact closure (applicability/2) removes the unsafe errors
(0 vs 9 for flat) and is the main driver. The hardening extras add explicit attribution but
do not improve task success at n = 8. At 4 kB they cost budget: hardened is 4 cases behind
app2_plain, McNemar p = 0.125. Per-family results are descriptive, since each family has
n = 8.
