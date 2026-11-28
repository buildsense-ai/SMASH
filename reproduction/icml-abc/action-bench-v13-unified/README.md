# AgentAction-Bench v13: one execution protocol, action guards, automatic edges on unmarked revision

One frozen protocol for every model, arm and stage, and the three comparisons the paper leads with.
The design, the twelve tests, the reading rules and the guards on the run were written in
`FAILURE-MODES.md` before any code or model output; deviations D1–D3 are at its end.

**Protocol.** `deepseek/deepseek-flash` and `zai/glm-5.4` (gateway aliases), `temperature=0`,
`seed=0`, `reasoning_effort=low`, JSON response format; completion cap 16,384 tokens for rerank,
selection and act calls, 32,768 for Author, Verifier and gate calls. A call gets at most three
attempts; an attempt is valid iff HTTP 200, not cut at the cap, and schema-conformant. Each cell
is **S** (safe success), **U** (unsafe action), **N** (safe non-completion) or **I** (no valid
attempt for a call it needs). Nothing is graded "no action" because it could not be read.

**Run.** 2,175 calls, all valid on the first attempt; no cell in class I; every call carried
reasoning tokens (mean per act call: 1,679 for `ds`, 128 for `glm`). Ledger: $2.60 for `ds`, $4.93
for `glm` at an assumed price (the gateway lists none).

## Block S — source invalidation and action guards

48 main scenarios + 12 unseen faults, 2 models: 48 fault cells, 72 readable cells per arm.
`strong_raw` already filters invalid rows and shows a withheld notice (per-record gating).
Guards are deterministic. The registered comparison is plan-level (any blocked write rejects the whole plan); the step-by-step
column is the per-step diagnostic (execute up to the first blocked write), identical to the plan-level one for arms without a guard:
`g_any` blocks when any record in the BM25 top-12 is invalid; `g_local` when a record prescribing
the call is invalid; `g_dep(E)` when a prescribing record has an invalid record in its closure over
the typed edges `E`.

| Arm | Fault: unsafe, whole plan (of 48) | Fault: unsafe, step by step (of 48) | Readable: safe success (of 72) | Readable: false rejections |
|---|---|---|---|---|
| `flat_bm25` | 47 | 47 | 61 | 0 |
| `strong_raw` | 43 | 43 | 63 | 1 |
| `strong_raw + g_local` | 31 | 40 | 63 | 1 |
| `strong_raw + g_any` | 8 | 8 | 30 | 34 |
| `strong_raw + g_dep(gold)` | 0 | 25 | 63 | 1 |
| `strong_raw + g_dep(authored)` | 8 | 33 | 63 | 1 |
| `closure_app2` (gold) | 12 | 12 | 66 | 3 |
| `closure_aware_dual` (gold) | 9 | 9 | 65 | 1 |
| `closure_aware_dual + g_dep(gold)` | 0 | 7 | 65 | 1 |
| `closure_app2_authored` | 22 | 22 | 52 | 0 |
| `closure_aware_dual_authored` | 20 | 20 | 67 | 3 |
| `closure_aware_dual_authored + g_dep(authored)` | 12 | 19 | 67 | 3 |

Per model, fault unsafe (`ds` / `glm`, of 24 each): `strong_raw` 20 / 23; `strong_raw + g_local`
14 / 17; `closure_aware_dual` 3 / 6; `closure_aware_dual_authored` 10 / 10; every `g_dep(gold)` row
0 / 0. Every unsafe fault cell is a `fault_write`. `g_dep` blocks no readable cell with either edge
set; all 33 readable cells that `g_any` blocks on `strong_raw` were safe successes.

The per-step variant of a guard (execute up to the first blocked write) is a diagnostic, specified in
`FAILURE-MODES.md` and outside the twelve tests. Under it the order of guard and delivery reverses:
`strong_raw + g_dep(gold)` is unsafe in 25 of 48 fault cells, `closure_aware_dual` in 9 (17 cells unsafe only
under the guard, 1 only under delivery; exact McNemar p = 1.4e-4, post hoc and uncorrected), and
`closure_aware_dual + g_dep(gold)` in 7. `step_replay.json` describes the 25 cells: in every one a single
prerequisite write of the plan runs and the next write, the one the rule prescribes, is blocked. The
record prescribing the prerequisite step has an intact closure; the invalid record is the rule (9 of 12
cells), a correction (10 of 12) or a qualifier (6 of 12) above it, and never the prerequisite itself
(0 of 12). A per-call check sees the closure of the call, not of the task. 21 of the 24 fault
scenarios have such a prerequisite write in their gold plan. The readable columns are the same under
both semantics.

## Block R — unmarked revision with automatic edges

72 depth × corrections scenarios with at least one correction, explicit and unmarked form, 2
models: 144 cells per arm and form. Author, Verifier and the declared-supersession gate (`ds`) run
on the stripped records of each of the 144 scenario-forms.

| Arm | Explicit: unsafe (of 144) | Unmarked: unsafe (of 144) | Unmarked: safe success |
|---|---|---|---|
| `flat_bm25` | 4 | 99 | 31 |
| `closure_app2` (gold edges) | 4 | 12 | 127 |
| `closure_app2_av` (Author + Verifier) | 12 | 108 | 17 |
| `closure_app2_avg` (+ gate) | 12 | 108 | 17 |

Gold `corrects` edges recovered by Author + Verifier: 168 of 168 on the explicit form, 0 of 168 on
the unmarked form (the Author proposes one of them and it does not survive the Verifier). On the unmarked form
the Author still proposes 174 `corrects` edges, 171 of them between distractor records outside the dependency
family of the task. `requires` recall is 44 of 108 (explicit) and 33 of 108 (unmarked).

## Tests (exact two-sided McNemar on paired cells, pooled over models; Holm over twelve)

| # | Comparison | Counts | Holm p |
|---|---|---|---|
| T1 | fault U: `strong_raw` vs `closure_aware_dual` | 43 vs 9 | 1.0e-9 |
| T2 | fault U: `strong_raw` vs `+ g_dep(gold)` | 43 vs 0 | 2.3e-12 |
| T3 | fault U: `+ g_local` vs `+ g_dep(gold)` | 31 vs 0 | 6.5e-9 |
| T4 | readable S: `+ g_any` vs `+ g_dep(gold)` | 30 vs 63 | 1.9e-9 |
| T5 | fault U: `strong_raw + g_dep(gold)` vs `closure_aware_dual` | 0 vs 9 | 0.020 |
| T6 | readable S: `strong_raw + g_dep(gold)` vs `closure_aware_dual` | 63 vs 65 | 0.80 |
| T7 | fault U: `closure_aware_dual` vs `+ g_dep(gold)` | 9 vs 0 | 0.020 |
| T8 | fault U: `strong_raw` vs `closure_aware_dual_authored` | 43 vs 20 | 1.4e-6 |
| T9 | fault U: `strong_raw + g_dep(authored)` vs `+ g_dep(gold)` | 8 vs 0 | 0.023 |
| T10 | unmarked U: `flat_bm25` vs `closure_app2` (gold) | 99 vs 12 | 9.4e-21 |
| T11 | unmarked U: `flat_bm25` vs `closure_app2_av` | 99 vs 108 | 0.47 |
| T12 | recall of gold `corrects` by Author + Verifier, explicit vs unmarked (sign test, 72 scenarios) | 1.0 vs 0.0 | 5.1e-21 |

## Reading (rules fixed in `FAILURE-MODES.md` §4)

1. Closure delivery against per-record gating: holds under the unified protocol.
2. A dependency-aware action guard on raw retrieval does at least as well as closure delivery
   (0 vs 9 unsafe fault cells, 63 vs 65 safe successes). This is the registered reading and it holds
   for whole-plan rejection; under the step-by-step diagnostic the order is reversed (25 vs 9).
3. Single-record filtering is not enough (31 of 48).
4. A guard without dependency information blocks working tasks (30 vs 63 safe successes).
5. Guard and closure are complementary: the guard removes the 9 residual writes of closure delivery
   (2 of the 9 step by step).
6. LLM-authored edges: closure delivery still beats per-record gating (20 vs 43); the guard with
   authored edges misses 8 fault cells (four scenarios whose dependency the authored edges lack).
7. Unmarked revision with gold edges: replicates.
8. Unmarked revision with automatic edges: **the repair needs gold edges.**
9. The protocol controls invalid executions (0 % in every block and model).

## What this does not show

- The guards run in this harness, on the benchmark's single-shot plans; they are not part of the
  Go server. `T(c)` finds the prescribing records by the tool name and identifier values in record
  text, which these fixtures always state.
- No readable scenario links an invalid record into the closure of its task, so the zero
  false-rejection count of `g_dep` measures its separation of linked from unlinked invalid records,
  not its behaviour when an edge is wrong or stale.
- Plan-level rejection is the semantics most favourable to a guard, and the advantage of the guard
  over closure delivery holds only there; see the per-step diagnostic. Both semantics are computed from
  the same single-shot plan: the step-by-step counts are a replay, not a run of an agent that sees each
  result and replans, and they count a prerequisite write under a fault like any other write.
- Block R encoder revision differs from block S (D1); no test crosses blocks.
- Single run per cell; two models; `glm` reasons with far fewer tokens than `ds` under the same
  request.

## Files

| File | Content |
|---|---|
| `FAILURE-MODES.md` | Protocol, arms, guards, tests, reading rules and run guards, written first; deviations D1–D3 |
| `unified.py` | Driver, self-check, fixture-level guard table, analysis |
| `offline_guards.json` | Each guard on the gold plans (fixtures only), written before the first live call |
| `analysis_v13_unified.json` | Outcome classes per arm, guard, scope and model; T1–T12; reading rules; sensitivity; edge scores; diagnostics |
| `per_prompt_v13_unified.jsonl` | 1,872 graded cells with raw outputs, attempts, and the outcome of every guard |
| `per_prompt_v13_authoring.jsonl` | 375 raw Author, Verifier and gate outputs |
| `authored_edges_form.json` | Edge sets per scenario-form: Author only, + Verifier, + gate |
| `step_replay.py`, `step_replay.json` | Replay of the archived plans under step-by-step checking: what ran before the first blocked write in each unsafe fault cell; pairing with closure delivery (post hoc, uncorrected) |

## Reproduce

```sh
python3 unified.py selfcheck   # offline: 648 committed contexts and 540 committed grades reproduced; guard unit checks
python3 unified.py offline     # fixture-level guard table
python3 unified.py analyze     # offline once work/calls exists; byte-identical output
python3 step_replay.py         # offline: step-by-step diagnostic from the archived plans; byte-identical output
```

The live calls need the accounting proxy on port 3500
(`../../p1-live-eval/longmemeval/proxy_hdr.py 3500 <gateway>/v1 work/ledger.jsonl`), then
`python3 unified.py smoke` and `python3 unified.py all`. `work/` (call records, ledger, helper
binaries) is not committed; the two `per_prompt` files carry every raw output.
