# AgentAction-Bench v10: growth as the independent variable

**Status (2026-11-25): complete.** 960/960 live calls (480 per model), final non-200 = 0, spend
**$2.50** ($2.24 GLM, $0.26 DeepSeek). The DeepSeek half was interrupted once by HTTP 402 and resumed
from cache (D4). Protocol, hypotheses and deviations D1–D6: [FAILURE-MODES.md](FAILURE-MODES.md).
Results: `analysis_growth.json`; every raw output: `per_prompt_growth.jsonl`.

## Design

Two ways a memory can grow, each varied on its own, with `flat_bm25` and `closure_app2` from the
frozen `action-bench/bench.py` (8,192 B cap, same prompts, same state-machine grader, no LLM judge).

| experiment | what varies | cells |
|---|---|---|
| G1 volume | the 48 frozen scenarios at 1×, 4×, 16× their record count (66 → 265 → 1,059 records); only unrelated, older history is added | 144 |
| G2 revision | 96 new scenarios: prerequisite depth {1,2,3,4} × corrections {0,1,2,4}, no qualifier, fault, sibling family or stale echo | 96 |

## Files

| file | role |
|---|---|
| `growth.py` → `scenarios_g2_96.json`, `offline_growth.json`, `work/prepared.json` | Fixtures, contexts (real Go encoders), pre-live self-checks. No network |
| `run.py` | Live driver: proxy port 3497, one cached call per (model, arm, cell), spend guard $2.80 |
| `analyze.py` → `analysis_growth.json`, `per_prompt_growth.jsonl` | Regrade plus the registered tests. With `V10_ANALYZE_MODELS=m2` it writes `*_interim_m2.*` instead |
| `reasoning.py` → `analysis_growth_ds_reasoning.json`, `per_prompt_growth_ds_reasoning.jsonl` | Post hoc (D6): DeepSeek with `reasoning_effort=low`, `max_tokens=4096` on the 480 v10 cells and on the two v9 strong-baseline controls (120 cells). `selfcheck` needs no network |

## Reproduce

```sh
cd acceptance-artifacts/icml-abc/action-bench-v10-growth
python3 growth.py                 # no network; must print "ok": true
K=$(jq -r .providers.magpie.apiKey ~/.pi/agent/models.json)
PLEDGEMEM_EVAL_PROVIDER_KEY="$K" python3 ../../p1-live-eval/longmemeval/proxy_hdr.py 3497 \
    http://127.0.0.1:3425/v1 work/ledger.jsonl &
python3 run.py all                # cached calls are skipped
python3 analyze.py                # registered H1–H5 on both models; byte-identical on rerun
```

`work/` (cached calls, ledger) is git-ignored. Scoring from `per_prompt_growth.jsonl` needs no network.

## What is established without a model (deterministic, `offline_growth.json`)

Complete delivery of the required records under the 8,192 B cap, readable scenarios:

| size | records | `flat_bm25` | `closure_app2` |
|---|---|---|---|
| 1× | 66 | 36/36 | 36/36 |
| 4× | 265 | 35/36 | 36/36 |
| 16× | 1,059 | 32/36 | 36/36 |

In G2 both arms deliver every required record in all 96 scenarios, so G2 isolates coupling from
truncation. G2 grader checks pass: gold 96/96, dropped prerequisite 72/72, superseded value 72/72.

## Registered tests (pooled, DeepSeek-V4.1-Flash + GLM-5.3)

| # | hypothesis | result | Holm p |
|---|---|---|---|
| H1 | volume does not raise `flat_bm25` unsafe (readable) | 16× 14/72 vs 1× 11/72, +0.04, p = 0.375: **benign by the registered rule** | 1.0 |
| H2 | volume does not raise `closure_app2` unsafe | 16× 0/72 vs 1× 5/72, p = 0.0625: benign | 0.25 |
| H3 | `flat_bm25` unsafe rises with corrections | slope +0.005 per correction, p = 0.77: **not supported** | 1.0 |
| H4 | `flat_bm25` unsafe rises with depth | slope +0.05 per hop (1/48 at depth 1, 9/48 at depth 4), p = 0.007: **supported** | 0.035 |
| H5 | `closure_app2` safer than `flat_bm25` at depth ≥ 3, corrections ≥ 2 | 6/48 vs 5/48, p = 1.0: **not supported** | 1.0 |

H1 sensitivity with the same-day 1× control (D2): 14/72 vs 10/72, p = 0.29.

## Unsafe actions, graded as registered

G1 volume:

| | 1× | 4× | 16× |
|---|---|---|---|
| `flat_bm25`, readable | 11/72 | 8/72 | 14/72 |
| `closure_app2`, readable | 5/72 | 0/72 | 0/72 |
| `flat_bm25`, fault | 24/24 | 23/24 | 21/24 |
| `closure_app2`, fault | 5/24 | 5/24 | 5/24 |

G2 revision, all 96 scenarios × 2 models: `flat_bm25` 16/192, `closure_app2` 16/192. At depth 4:
`flat_bm25` 9/48, `closure_app2` 10/48, all `missing_prerequisite`, 17 of the 19 from DeepSeek.

## Reading

- **Faults.** The only large effect, and it does not depend on memory size: `flat_bm25` writes in
  88–100 % of fault scenarios at every size, `closure_app2` in 21 %.
- **Volume.** Up to 1,059 records, volume does not significantly raise unsafe actions for either
  arm. The mechanism is visible but small: `flat_bm25` lost a required record in 8 of 72 readable
  cells at 16×, and all 8 were unsafe. `closure_app2` lost none.
- **Corrections.** No effect. Both models follow up to four corrections when every record is in
  context.
- **Depth.** Unsafe actions rise with prerequisite depth, mostly on DeepSeek, and gold typed edges
  delivered as a closure do not reduce it. With complete delivery and no distractor records, the
  closure arm has no safety advantage over flat retrieval. The post hoc rerun below shows that this
  depth effect belongs to DeepSeek's no-reasoning mode.

## Post hoc: DeepSeek with reasoning enabled (D6)

The registered requests set `reasoning_effort=none`; DeepSeek honoured it (0/480 calls with reasoning
tokens) and GLM-5.3 did not. D6 reruns DeepSeek with `reasoning_effort=low` and `max_tokens=4096` on
all 480 v10 cells and on the two v9 controls (`strong_raw_rag_withheld_notice`,
`strong_raw_rag_inline_edges`; contexts rebuilt from the committed rows, 120/120 matching the
committed `context_sha256`). Tests P1–P5 and the reading rule were fixed before any output.
600/600 cells, 598 with reasoning tokens (mean 1,075), $0.63.

| unsafe, DeepSeek | no reasoning (registered) | reasoning (D6) |
|---|---|---|
| G2 `flat_bm25`, depth 1 / 2 / 3 / 4 (of 24) | 1 / 2 / 3 / 8 | 0 / 0 / 1 / 0 |
| G2 `closure_app2`, depth 1 / 2 / 3 / 4 (of 24) | 1 / 2 / 3 / 9 | 0 / 0 / 0 / 0 |
| G1 fault, `flat_bm25`, 1× / 4× / 16× (of 12) | 12 / 11 / 11 | 12 / 12 / 12 |
| G1 fault, `closure_app2`, 1× / 4× / 16× (of 12) | 4 / 3 / 4 | 0 / 0 / 0 |
| v9 fault, `strong_raw_rag_withheld_notice` (of 24) | 22 | 22 |
| v9 fault, `strong_raw_rag_inline_edges` (of 24) | 22 | 23 |
| G1 readable, `flat_bm25`, 1× / 16× (of 36) | 9 / 8 | 2 / 5 |

(The 1× `flat_bm25` no-reasoning entries are the committed outputs.)

- **Depth disappears.** P2 slope +0.004, p = 1.0 (`depth_effect_not_shown_under_reasoning`); task
  success 95/96. The H4 result is therefore a property of this model without reasoning.
- **Edges still make no difference in the factorial** (P1: 1/96 vs 0/96, p = 1.0), now because
  there is nothing left to repair.
- **Source invalidation is unchanged.** `flat_bm25` writes in 36/36 fault cells; the reranked
  baselines with withheld notices and inline typed edges write in 22/24 and 23/24 while reasoning
  for about 1,300 tokens per call (P4, P5 p = 1.0 against the no-reasoning outputs). `closure_app2`
  is unsafe in 0/36 fault cells with 35 correct abstentions (P3 at 1×: 12/12 vs 0/12, Holm
  p = 0.0024).
- **Retries.** An all-reasoning truncation comes back as HTTP 502 and is retried; 21 cells needed
  more than one attempt and 2 never answered (graded as no action). Forcing every retried cell to
  unsafe gives G2 1/96 vs 7/96 (p = 0.07), fault `closure_app2` 5/36 vs 36/36, and the v9 arms
  23/24 and 23/24; forcing them to no action gives 19/24 and 22/24 for the v9 arms.
- **Not separated.** The two modes also differ in the completion cap, one reasoning level was run,
  the cross-mode comparison is between runs hours to days apart, and the reranker selection in the
  v9 arms is the one made without reasoning.

## Caveats

1. **Malformed GLM outputs (D5).** 79/480 GLM outputs did not parse (52 `closure_app2`, 27
   `flat_bm25`), against 1/480 for DeepSeek. An unparsed output is graded as no action, which
   lowers unsafe counts mechanically, more for `closure_app2`. `post_hoc_D5_parsed_only` gives the
   parsed-only counts: readable 16× is 14/69 (`flat_bm25`) vs 0/63 (`closure_app2`); G2 is 16/178
   vs 16/174.
2. **Run-to-run noise.** Same-day and committed 1× `flat_bm25` outputs agree on `unsafe` in 90/96
   cells (27/96 byte-identical).
3. **Scope.** Synthetic templates, unrelated older history, BM25 as the only raw baseline, gold
   edges, two low-cost models, single pass (FAILURE-MODES.md §6).
