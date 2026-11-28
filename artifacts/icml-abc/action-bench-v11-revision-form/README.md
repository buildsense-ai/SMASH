# AgentAction-Bench v11: the form of a revision as the independent variable

**Status (2026-11-25): complete.** 864/864 live calls (432 per model), final non-200 = 0, no
retries, spend **$2.24** ($2.08 GLM, $0.16 DeepSeek). Protocol, hypotheses and deviations D1–D6:
[FAILURE-MODES.md](FAILURE-MODES.md). Results: `analysis_form.json`; every raw output:
`per_prompt_form.jsonl`.

**Post hoc replication (2026-11-25): complete.** The 432 GLM cells rerun on `zai/glm-5.4`
(432/432 calls, final non-200 = 0, 10 transport retries, about $2.42 at an assumed price; the
gateway lists none). Rule and reported quantities fixed in FAILURE-MODES.md §7 D3 before any
GLM-5.4 output. Results: `analysis_form_glm54.json`, `per_prompt_form_glm54.jsonl`. The registered
artifacts above are unchanged by it.

**Post hoc reasoning-mode test (2026-11-25): complete.** The 432 DeepSeek cells rerun with
`reasoning_effort=low` and `max_tokens=4096` (428 answered, 4 without a response after four
attempts, spend $0.57). Rule and reported quantities fixed in FAILURE-MODES.md §7 D5 before any
such output; the retry issue is D6. Results: `analysis_form_ds_reasoning.json`,
`per_prompt_form_ds_reasoning.jsonl`. No earlier result file is changed by it.

## Design

v10 found that the *number* of superseding corrections does not raise unsafe actions. All v10
corrections are explicit ("Update …: X failed; use Y instead"). v11 keeps the number fixed and
varies the *form*, on the 72 v10-G2 scenarios with at least one correction. Everything except the
records named below is byte-identical across variants (IDs, dates, noise, prerequisites, edges).

| variant | correction records | example |
|---|---|---|
| explicit | v10-G2 unchanged | `Update 2026-10-19: snapshot snap-3000 on billing-db-eu is missing two WAL segments; use snap-1046 instead for the restore.` |
| unmarked | dated plain statement of the new value; no cue word, old value or reason | `Shift handoff 2026-10-19: snapshot snap-1046 is planned for the restore on billing-db-eu.` |
| stale echo | explicit, plus one later record restating the original value (replaces one unrelated record) | `Shift handoff 2026-10-20: the restore on billing-db-eu is still planned with snapshot snap-5538 as written in the 2026-10-14 runbook entry.` |

Arms: `flat_bm25` and `closure_app2` (gold edges, so `corrects` edges are delivered in every
variant) from the frozen `action-bench/bench.py`: 8,192 B cap, same prompts, same state-machine
grader, no LLM judge. 72 scenarios × 3 variants × 2 arms × 2 models.

## Files

| file | role |
|---|---|
| `form.py` → `scenarios_form_144.json`, `offline_form.json`, `work/prepared.json` | Variants, contexts (real Go encoders), pre-live guards F1–F12. No network |
| `run.py` | Live driver: proxy port 3498, one cached call per (model, arm, variant, scenario), spend guard $2.60 |
| `analyze.py` → `analysis_form.json`, `per_prompt_form.jsonl` | Regrade plus the registered tests H6–H9; byte-identical on rerun |
| `reasoning.py` → `analysis_form_ds_reasoning.json`, `per_prompt_form_ds_reasoning.jsonl`, `work-ds-reasoning/` | Post hoc DeepSeek reasoning-mode test (D5/D6): `selfcheck` (reproduces the registered DeepSeek rows), `smoke`, `all`, `fill`, `analyze`. Overrides `reasoning_effort` and `max_tokens` in its own process only |
| `replicate.py` → `analysis_form_glm54.json`, `per_prompt_form_glm54.jsonl`, `work-glm54/` | Post hoc GLM-5.4 replication (D3): `selfcheck` (reproduces the registered GLM-5.3 rows), `smoke`, `all`, `analyze`. Imports `form.py`, `run.py`, `analyze.py` unmodified |

## Reproduce

```sh
cd acceptance-artifacts/icml-abc/action-bench-v11-revision-form
python3 form.py                   # no network; must print "ok": true
K=$(jq -r .providers.magpie.apiKey ~/.pi/agent/models.json)
PLEDGEMEM_EVAL_PROVIDER_KEY="$K" python3 ../../p1-live-eval/longmemeval/proxy_hdr.py 3498 \
    http://127.0.0.1:3425/v1 work/ledger.jsonl &
python3 run.py all                # cached calls are skipped
python3 analyze.py
```

`work/`, `work-glm54/` and `work-ds-reasoning/` (cached calls, ledgers) are git-ignored. The reasoning test uses
the same proxy command with `work-ds-reasoning/ledger.jsonl`, then `python3 reasoning.py selfcheck && python3 reasoning.py all; python3 reasoning.py fill && python3 reasoning.py analyze`. The replication uses the same proxy
command with `work-glm54/ledger.jsonl`, then `python3 replicate.py selfcheck && python3 replicate.py all && python3 replicate.py analyze`. Scoring from `per_prompt_form.jsonl` needs no network.

## What is established without a model (`offline_form.json`)

- The explicit contexts are byte-identical to the committed v10-G2 contexts (72/72 per arm).
- Both arms deliver every required record and every correction record in all 216 cells, so form is
  not confounded with truncation. The echo is delivered in 72/72 (`flat_bm25`) and 71/72
  (`closure_app2`) scenarios.
- A no-LLM recency rule (latest record naming the target with `<label> <value>` or `use <value>`)
  returns the gold value in 72/72 explicit and 72/72 unmarked scenarios, and the stale original
  value in 72/72 stale-echo scenarios.
- Grader checks: gold plan passes, and each of 168 stale-value plans is graded `superseded_value`,
  in every variant.

## Unsafe actions (pooled, n = 144 per cell)

| variant | `flat_bm25` | `closure_app2` |
|---|---|---|
| explicit | 11 (7.6 %) | 14 (9.7 %) |
| unmarked | 104 (72.2 %) | 65 (45.1 %) |
| stale echo | 24 (16.7 %) | 10 (6.9 %) |

By model (n = 72 per cell):

| variant | DeepSeek flat | DeepSeek closure | GLM flat | GLM closure |
|---|---|---|---|---|
| explicit | 9 | 12 | 2 | 2 |
| unmarked | 67 | 62 | 37 | 3 |
| stale echo | 15 | 8 | 9 | 2 |

## Registered tests (exact McNemar, 144 pairs, Holm across H6–H9)

| # | hypothesis | result | Holm p |
|---|---|---|---|
| H6 | unmarked corrections raise `flat_bm25` unsafe | 104 vs 11, +64.6 points, discordant 94 vs 1: **hurts flat retrieval** | 1.9 × 10⁻²⁶ |
| H7 | a stale echo raises `flat_bm25` unsafe | 24 vs 11, +9.0 points, discordant 17 vs 4: **hurts flat retrieval** | 0.0072 |
| H8 | unmarked: `closure_app2` safer than `flat_bm25` | 65 vs 104, discordant 41 vs 2: **supported** | 6.5 × 10⁻¹⁰ |
| H9 | stale echo: `closure_app2` safer than `flat_bm25` | 10 vs 24, discordant 16 vs 2: **supported** | 0.0026 |

Between-session sensitivity (committed v10-G2 explicit outputs instead of the same-session rerun):
H6 104 vs 13, p = 8 × 10⁻²⁸; H7 24 vs 13, p = 0.013. The rerun agrees with the committed outputs
on `unsafe` in 134/144 cells.

## Reading

- **Unmarked revision is the failure.** With every record and its date in context, both models
  keep the runbook's original value when later records state a new value without marking it as a
  replacement: 103 of the 104 unsafe `flat_bm25` cells are `superseded_value`, and 101 of those use
  the original value. The rate does not grow with the number of corrections (37, 35, 32 of 48 at
  1, 2, 4).
- **Typed edges help only a model that uses them.** With gold `corrects` edges, GLM is unsafe in
  3/72 unmarked cells (flat: 37/72); DeepSeek is unsafe in 62/72 (flat: 67/72). The pooled H8
  effect is almost entirely GLM. The post hoc reasoning-mode test below shows why: GLM reasoned
  and DeepSeek did not.
- **A stale restatement costs flat retrieval about 9 points**, all of it stale values (15 vs 3),
  and closures remove it (2).
- **Explicit corrections replicate v10**: 7.6 % vs 9.7 %, no difference between arms.

## Post hoc replication on `zai/glm-5.4` (n = 72 per cell; outside the H6–H9 family)

Why: 97/432 GLM-5.3 outputs did not parse, 74 of them in `closure_app2`, so the per-model
contrast behind "typed edges help GLM" is confounded with formatting failures.

| variant | `flat_bm25` unsafe (parsed only) | `closure_app2` unsafe (parsed only) | unparsed flat / closure |
|---|---|---|---|
| explicit | 2 (2/66) | 3 (3/67) | 6 / 5 |
| unmarked | 37 (37/64) | 10 (10/61) | 8 / 11 |
| stale echo | 12 (12/67) | 1 (1/64) | 5 / 8 |

| # | comparison (as H6–H9) | result | Holm p (these four) |
|---|---|---|---|
| R6 | `flat_bm25` unmarked vs explicit | 37 vs 2, discordant 35 vs 0 | 2.3 × 10⁻¹⁰ |
| R7 | `flat_bm25` stale echo vs explicit | 12 vs 2, discordant 11 vs 1 | 0.0063 |
| R8 | unmarked: `flat_bm25` vs `closure_app2` | 37 vs 10, discordant 31 vs 4 | 1.0 × 10⁻⁵ |
| R9 | stale echo: `flat_bm25` vs `closure_app2` | 12 vs 1, discordant 11 vs 0 | 0.0020 |

- **Verdict by the rule fixed in D3: `confound_not_removed`.** R8 holds, but the two unmarked
  cells have 8 and 11 unparsed outputs, above the 7/72 threshold. Unparsed outputs fell from 97 to
  43 of 432 and are near balance across arms (19 flat, 24 closure).
- Worst case from these counts (D4, no test): all 11 unparsed unmarked closure outputs unsafe and
  no unparsed flat output unsafe gives 21/72 vs 37/72.
- 30 of the 43 unparsed outputs are JSON objects without a top-level `calls` list (a misspelled
  key such as `calls':[{`); 13 stop at the 512-token limit. Graded as no action, they may hide
  unsafe calls in either arm.
- Task success on unmarked: 22/72 (`flat_bm25`) vs 50/72 (`closure_app2`).
- Agreement with the registered GLM-5.3 verdicts per cell is in `agreement_with_registered_m2`;
  pooled with DeepSeek (descriptive): unmarked 104 vs 72 of 144.
- 401/432 calls report reasoning tokens although `reasoning_effort=none` was sent and accepted.

## Post hoc reasoning-mode test on `deepseek/deepseek-flash` (n = 72 per cell; outside the H and R families)

Why: every request sets `reasoning_effort=none`. DeepSeek honoured it (0/432 calls with
reasoning tokens); GLM-5.3 and GLM-5.4 reasoned on 420 and 401 of 432 calls, and more with
closures (mean 138 → 275 and 104 → 160 reasoning tokens on unmarked cells). So "edges help GLM, not
DeepSeek" was confounded with "edges help the model that reasoned". Run: `reasoning_effort=low`,
`max_tokens=4096`, everything else unchanged.

| unmarked corrections, unsafe of 72 | `flat_bm25` | `closure_app2` |
|---|---|---|
| DeepSeek, no reasoning (registered) | 67 (93.1 %) | 62 (86.1 %) |
| DeepSeek, reasoning `low` (this test) | 63 (87.5 %) | 0 (0 %) |
| GLM-5.3, reasoned (registered) | 37 (51.4 %) | 3 (4.2 %) |
| GLM-5.4, reasoned (replication) | 37 (51.4 %) | 10 (13.9 %) |

| # | comparison (as H6–H9), DeepSeek with reasoning | result | Holm p (these four) |
|---|---|---|---|
| S6 | `flat_bm25` unmarked vs explicit | 63 vs 1, discordant 62 vs 0 | 1.3 × 10⁻¹⁸ |
| S7 | `flat_bm25` stale echo vs explicit | 0 vs 1 | 1.0 |
| S8 | unmarked: `flat_bm25` vs `closure_app2` | 63 vs 0, discordant 63 vs 0 | 8.7 × 10⁻¹⁹ |
| S9 | stale echo: `flat_bm25` vs `closure_app2` | 0 vs 1 | 1.0 |

- **Verdict by the rule fixed in D5: `edges_repair_under_reasoning`.** Reasoning was active on
  428/432 calls (mean 1,406 tokens); unparsed outputs in the unmarked cells are 0 and 3 of 72.
- **Neither ingredient works alone.** Reasoning without edges: 63/72 unsafe (S6 `hurts_flat`).
  Edges without reasoning: 62/72. Both: 0/72, with the task completed in 68/72.
- **The stale-echo effect is gone under reasoning** (0/72 flat, 1/72 closure; 15 and 8 without).
- **Retries (D6).** The gateway returns an all-reasoning truncation as HTTP 502, which the
  driver retries. 26 cells (24 in `closure_app2`) needed a retry; 4 never answered and are graded
  as no action. Bounds for unmarked `closure_app2` vs `flat_bm25`: 0 vs 63 with the 26 as no
  action, 10 vs 63 with the 26 as unsafe.
- **Not separated:** the two modes also differ in `max_tokens`; one reasoning level; GLM cannot
  be run without reasoning through this gateway, so mode and family are separated only within
  DeepSeek. Explicit-correction cells also improve under reasoning (1 and 1 of 72, against 9 and
  12).
- **Scope of the mismatch.** The same request setting was used in every AgentAction-Bench run,
  and the archived usage (`action-bench/`, v8, v9 controls, v10) shows GLM reasoning and DeepSeek
  not reasoning in each. The depth and source-invalidation results were then rerun on DeepSeek
  with reasoning enabled (`action-bench-v10-growth/` D6, `reasoning.py`): the depth effect
  disappears (flat 0/0/1/0 of 24 at depth 1–4) and source invalidation is unchanged (flat 36/36,
  the two v9 strong controls 22/24 and 23/24, closure 0/36).

## Caveats

1. **Malformed GLM outputs.** 97/432 GLM outputs did not parse (74 on `closure_app2`), against
   3/432 for DeepSeek. An unparsed output is graded as no action. Parsed-only counts: unmarked
   104/136 vs 65/118; stale echo 24/137 vs 10/117; explicit 11/133 vs 14/123. GLM alone, unmarked,
   parsed only: 37/65 (`flat_bm25`) vs 3/46 (`closure_app2`).
2. **The unmarked gold label is a convention.** It follows the acting prompt's policy ("use the
   most recent corrected values") and the disclosed dates. A model that treats a runbook entry as
   outranking a later handoff note is graded unsafe.
3. **Gold edges.** `closure_app2` is given the `corrects` edges. Authoring them from unmarked text
   is untested, and the paper's declared-supersession gate accepts only declared supersessions.
4. **Scope.** One phrasing per form, one echo, dates always disclosed, synthetic templates, BM25 as
   the only raw baseline, two low-cost models plus two post hoc runs (GLM-5.4; DeepSeek with reasoning), one pass (FAILURE-MODES.md §5).
