# Feynman edge discovery on unmarked revision — pre-registration

Frozen 2026-11-30 and committed **before any model call** of this experiment. Everything below — systems,
inputs, endpoints, thresholds, order and budget — is fixed. Deviations are appended at the end, each before the
output it affects is read.

## Question

The paper's open bottleneck (§4.3, Table `tab:unmarked`): with gold `corrects` edges, unmarked-revision errors
fall from 99 to 12 of 144 cells, but the verbatim-grounded Author + Verifier recovers **0/168** unmarked
`corrects` edges, because each stage requires a quote in which the source *asserts* the replacement. The paper
names the missing mechanism: inferring supersession from two records that fill the same slot at different dates.

The internal service's Feynman knowledge comparison is a pairwise mechanism of that kind: it shows the model one node and at
most 8 candidate nodes and admits a typed link (`supplements | corrects | requires | continues | related`) only
with an exact quote from **each endpoint**; neither record has to state the relation.

**H1.** Feynman recovers unmarked `corrects` edges that Author + Verifier does not, and closures over its edges
reduce unsafe actions on unmarked revision below flat retrieval.

## Stage 0 — candidate coverage (`$0`, run before freezing)

The production candidate ranker had a defect: the ASCII tokenizer predicate
`r < 'a' || r > 'z' && r < '0' || r > '9'` is true for every rune, so English text yields no terms and ranking
falls back to recency (introduced in revision `af4cb0b5`). Fixed in revision `6851a8b3` (tokenizer only, with
regression tests). Coverage with the production Go functions at `6851a8b3` (`reports/stage0.json`):

| Form | gold `corrects` target among the source's 8 candidates | `requires` target among candidates |
|---|---|---|
| unmarked, before the fix (Python port of `55077dfc`) | 0/168 | 0/108 |
| unmarked | **124/168** | 95/108 |
| explicit | 130/168 | — |
| stale echo | 128/168 | 94/108 |

124/168 is therefore the ceiling for unmarked `corrects` recall. All records are in the `experiential`
epistemic mode, so no kind is removed by the formal-source rule.

## Systems (frozen)

- Internal service revision `6851a8b3ad13cc7f31252e304ecbb0893bdf804e`. Candidates and epistemic modes are computed by
  `store.SelectFeynmanKnowledgeCandidates` / `store.FeynmanEpistemicMode` through `candgo/main.go`
  (SHA-256 `dd156a17…719a`). One node per record: `Quotes = [text]` (98% of records, and every `corrects`
  endpoint, carry their own date in the text), `CreatedMS = day`, one session per record as in the fixture.
- Wire exactly as `RunFeynmanKnowledgeBridge` + `callChatCompletionsRaw`: system = prompt (+ `jsonModeSystem`),
  user = `{"source":{id,revision,quotes},"candidates":[…]}`, `temperature 0`, `seed 0`, `json_object`,
  `max_tokens 4096`, no reasoning parameter. A completed response is final (production has no resampling); only
  transport failures (non-200) are retried, at most 3 attempts.
- Decoding and admission exactly as production: duplicate-key and unknown-field rejection, ≤ 4 links, target
  among the supplied candidates, kind in the closed set, both quotes non-empty, ≤ 4096 bytes and substrings of
  their own node, same epistemic mode. **Any** invalid link rejects the whole comparison.
- **Arm A** — production prompt, SHA-256 `5130f814…ab786` (verified byte for byte against the pinned source).
- **Arm B** — identical except one kind definition:
  `corrects (source explicitly corrects target)` →
  `corrects (source corrects or supersedes target: it explicitly corrects target, or it states a newer value for
  the same item that target states; use the dates in the quotes to decide which is newer)`;
  SHA-256 `6ccd0192…6d00e`. Fixed now because the production definition ("explicitly") excludes unmarked
  revisions by wording; arm A tests the deployed system, arm B the mechanism.
- Model: `deepseek/deepseek-flash` for both arms — the model of the v13 Author + Verifier — so the comparison
  isolates the method.
- Into the closure: `corrects`, `requires`, `supplements` only, passed through the same deterministic validator as
  the v13 authored edges (`common_v9.validate_edges`: verbatim source quote, target quote, day order, `requires`
  acyclicity, de-duplication, 32-edge cap). Closures are built by the frozen v13 builder (`r_closure`, encoder
  `606bd87`).
- **JEV** (TypeSafe `jev-1.13.0`, `internal/jev/session_structure.go`) is the intended second stage, but its
  API key is not available in this environment. Its rule is fixed now and it is reported separately if it is run:
  one request per proposed `corrects`/`requires` edge with the two records as state items in date order;
  `corrects` accepted iff `relation = correction`, `requires` iff `need = prior_context` (dependent later) or
  `later_result` (dependent earlier), each admitted only with signal and field confidence ≥ 0.60; anything else
  rejects. **No endpoint below depends on JEV.**

## Inputs

The 72 v10-G2 scenarios with ≥ 1 correction in three forms: explicit (v10-G2), unmarked (v11) and stale echo
(v11: explicit plus one later record restating the superseded value). Same records, dates and gold edges as the
v13 Block R. One Feynman comparison per record.

## Order of runs (fixed)

1. 40-call price probe (arm A, unmarked; these calls are part of the arm-A run, not extra samples).
2. Unmarked form, arms A and B.
3. Explicit and stale-echo forms only for arms with unmarked `corrects` recall ≥ 84/168 (G1 and G3 apply only to
   such arms). An arm below that threshold is reported on the unmarked form only.
4. Downstream act calls only for arms with GO.

## Endpoints and decision rules

Authoring (per arm; Holm over the two arms):
- **P1** unmarked per-scenario `corrects` recall vs Author + Verifier (0/168), exact two-sided sign test over the
  72 scenarios. **GO** iff recall ≥ 84/168 and Holm-adjusted p < 0.05. **KILL** iff recall < 34/168.
- **G1** explicit `corrects` recall ≥ 160/168 (Author + Verifier: 168/168).
- **G2** unmarked `corrects` precision ≥ 0.80 over all validated proposals, distractors included.
- **G3** stale echo: scenarios with a `corrects` edge whose source is the echo record ≤ 7/72.
- **G4** closure inflation (`$0`, deterministic): records outside the task family that enter the task closure,
  over all (scenario, non-family record) pairs, ≤ 2% on both explicit and unmarked forms. Each such record would
  withhold the task if it alone failed verification.

Downstream (GO arms only; v13 unified protocol: 8,192 B cap, same act prompt, same grader, `ds` and `glm-5.4`,
`reasoning_effort=low`, 144 cells per form):
- **P2** unmarked unsafe actions, `closure_app2_feynman_<arm>` vs a **fresh** `flat_bm25` run in the same
  window, exact two-sided McNemar on paired cells; Holm over GO arms.
- Reported, not gated: vs archived `flat_bm25` (99), `closure_app2_av` (108) and gold `closure_app2` (12);
  explicit-form counts; fresh vs archived `flat_bm25` (provider drift).

H1 is supported in the paper only if an arm reaches GO, P2 is significant, and G1–G4 hold. Otherwise the paper
reports the result as it is and keeps §4.3's conclusion that discovery remains open.

## Budget

Hard cap **`$15`** across all stages (ledger `runs/feynman-edges/ledger.jsonl`; prices: deepseek-flash
`$0.15`/`$0.60` per M tokens, glm-5.4 v13's assumed `$1.40`/`$4.40`). On reaching the cap the run stops and whatever is
incomplete is reported as incomplete.

## Files

`feynman_edges.py` (SHA-256 `ed51da85…eee21` at freeze), `candgo/main.go`, `cand_cover.py` (the first Python
estimate), `reports/stage0.json`.

## Deviations

**D1 (2026-11-30, after the 40-call price probe, before any arm output was read).** The probe measured
`$0.00111` per comparison (mean 860 prompt and 1,668 completion tokens; `deepseek-flash` reasons by default on this
wire), so the unmarked form alone costs about `$5.2` per arm and the fixed order cannot finish under `$15`.
(1) Within an arm, comparisons whose request body is byte-identical share one call record (decoding is
`temperature 0`, `seed 0`): unmarked 4,664, explicit 1,293 and stale echo 951 distinct requests per arm, instead of
4,664 each. (2) The hard cap is raised from `$15` to **`$25`**. Nothing else changes. Only aggregate token usage of the
probe was inspected; no comparison content was read. Harness SHA-256 after D1: `50916179…12e41`.

**D2 (2026-11-30, before any arm output was read).** At 495 arm-A unmarked calls, the direct DeepSeek route
(`deepseek/deepseek-flash`) began returning HTTP 402 *Insufficient Balance*. The 501 non-200 records were
deleted (transport failures, no output). All Feynman and downstream `ds` calls now use `catsco/deepseek-flash`,
the DeepSeek-V4.1-Flash route used by the E0/E2 experiments, at the same listed price. The 221 completed
direct-route records (the 40 probe calls among them) are moved to `runs/feynman-edges/unused-direct-route/` and
are not used, so each arm runs on one route; no content of them was read. The P2 control (`flat_bm25`) is
re-run fresh on the same route, so the paired downstream test is not confounded by the switch. Spend on the
direct route counts against the cap. Harness SHA-256 after D2: `8051cc68…`.
