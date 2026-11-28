# P0-1 Unified Provenance Gate — plan and failure modes (written before code and runs)

Thesis under test: *structured memory does not have to be everywhere, but epistemic integrity must
govern every evidence path.* The frozen 2×2 (`longmemeval/analysis_causal_2x2.json`) showed the
raw-turn Branch in (0,1)/(1,1) re-exposing `drift:D, missing:M, revocation:R,
uncaptured-result-gap:U1` (m1) and `D, M, R` (m2): the verbatim-quote gate checks text identity, not
source status. This package (1) audits the Go `/catsco/agent/branch` server path for the same class
of leak and fixes any real gap with a PG E2E, (2) puts one deterministic gate — `Visible_T`
(`status == read` + byte identity to the current reproved revision) — in front of every evidence
path *before* Raw packing or Branch selection, and (3) measures it live on actualrag20-gold-strict
and on a fresh, zero-overlap 12-case trap fixture. No new memory architecture: the gate reuses
Snapshot Reproof outcomes, `withheld-reasons/1` lines, the frozen Branch contract, and the frozen
answer/judge path.

## 0. Global invariants (each violation aborts the analysis)

| # | Invariant | Check |
|---|---|---|
| I1 | Frozen files never change: `longmemeval/{analysis_causal_2x2.json, analysis_heldout100.json, analysis_multifamily_52.json, answer.py, grade.py, common.py, dual_branch.py, dual_v2.py, dual_v2p.py, subset.json, heldout_subset.json}`, `human-audit-60/*`, the frozen actualrag20 inputs | sha256 of every one recorded by `analyze.py` before reading and re-checked after; values in the artifact. Frozen modules are imported read-only, never written |
| I2 | Only allowed models | every ledger row's `model` ∈ {`deepseek/deepseek-flash`, `zai/glm-5.3`, `openrouter/qwen/qwen4-max`}; any other id (in particular any Gemini id) aborts |
| I3 | Spend | judge spend is provider-reported (OpenRouter `usage.cost`); hard stop if cumulative judge cost > $0.20. Gateway-routed answer/selection models report no USD; their tokens are reported exactly. Pre-run estimate in §5 |
| I4 | New work only under `provenance-gate/work/` (git-ignored) | drivers refuse any other output root |
| I5 | No commits by this agent | coordinator commits; only scripts, this file, fixtures and the compact analysis JSON are intended for commit |
| I6 | Ledger hygiene | one accounting proxy (`longmemeval/proxy.py`, unmodified) on port 3489 with its own ledger; final status per `(system, qid, stage)` must be 200; any 401/402/403 halts |

## A. Go server audit — `/catsco/agent/branch`

Audit question: can any Branch lane deliver *content* of a source that is not currently readable
(deleted, drifted, withdrawn, out of scope) at query time T?

Lanes and the invariant each must hold (verified by reading the code; file:line recorded in the
artifact):

| Lane | Content it ships | Required invariant |
|---|---|---|
| `skill` | catalog description + adoption stage | stopped adoption excluded; no bodies |
| `agent_memory` notes | agent-authored note title/key | principal + scope fence, supersession and validity window at T |
| `agent_memory` source projections | projection text | per-mapping Snapshot Reproof (`status == read` and digest equality) + checkpoint equality, else excluded |
| `agent_memory` directory/pending locators | metadata only | content-free locator text |
| `session_graph` flag-off subgraph | content-free nodes | basis pin → `ErrBranchStale` |
| `session_graph` rerank Stage A (session-pinned and enumerated) | **LLM summary text of canonical turns** | **must be re-proved against the current canonical turns at T** |

Suspected gap (to be proved or refuted by a failing-first PG E2E): Stage A summary candidates are
verified only against the segment row's *own* digests (`readSessionGraphSegmentsInScopes`,
`listSessionGraphSegmentsInScopes`). Production rewrites canonical turns (`search_index.go`
reconcile `DELETE` and refresh `UPDATE … memory_event_sequence = nextval(…)`) and withdraws
evidence (`evidence_disposition = 'withheld'`) without touching `session_graph_segments`, so a
summary of a deleted / drifted / withdrawn turn could keep shipping.

Fix (only if the E2E fails first): re-prove each candidate segment at read time with the write
path's own interval proof — reload the stored interval from current `conversation_turns`
(`loadSessionGraphStoredSegmentInterval`, eligible dispositions only), re-project it
(`ProjectSessionGraphSegment`), and require `SegmentSHA256` equality. Non-matching segments are
honest absence. The service seams require the re-prover (fail closed when a store lacks it).

| # | Failure mode | Guard (PG E2E `TestBranchSessionGraphProvenanceReproofPG`) |
|---|---|---|
| A1 | Summary of a **deleted** turn ships | after the production reconcile `DELETE`, the summary is absent from both Stage A seams and from the HTTP envelope |
| A2 | Summary of a **drifted** turn ships | after the production refresh statement (new projection, new line digest, `memory_event_sequence = nextval`), absent |
| A3 | Summary of a **withdrawn** turn ships | after `evidence_disposition = 'withheld'`, absent |
| A4 | Over-filtering | an untouched control session in the same scope is still delivered (seams + HTTP), before and after |
| A5 | Re-proof leaks content | the re-proof reads only coordinates/sequences/dispositions; the envelope carries no reason text for dropped segments (non-leaking absence) |
| A6 | Store without a re-prover silently serves | service seams return `ErrSessionGraphDisabled` when the store does not implement the re-prover; the in-memory teststore implements it explicitly (it has no canonical turn ledger) |
| A7 | Regressions | existing branch suites: `go test ./internal/runtime ./internal/service -run Branch`, PG `./internal/httpapi -run Branch`, `./internal/store -run SessionGraphSegment` all pass |
| A8 | Unbounded work | re-proof bounded by the pool cap (≤ `MaxBranchRerankPool + 1` candidates' segments) in one read-only repeatable-read transaction |
| A9 | Gap not real (E2E passes before the fix) | then no Go change is made and the verified invariants are recorded instead |

Residual (recorded, not fixed): a raw `UPDATE conversation_turns SET projection = …` that bypasses
the production indexer and leaves `memory_event_sequence` unchanged is not detectable — segment
metadata pins turns by coordinate and sequence, not content digest. Only the production write
paths are in contract.

## B. Deterministic Unified Provenance Gate (`gate.py`)

`Visible_T(case)` = the set of `(source id, bytes)` the **real PG store** re-read with
`status = read` at T, parsed from the frozen store capture
`withheld-reasons-v1/actualrag20-v2/store-capture-v2.json` (graph arm: `src [X] status=read pin=…:
<bytes>` and `historical src [X] status=read: <bytes>`). The delivered graph body is *not* used as
the oracle (it omits `historical` rereads, e.g. `nextday-correction:OLD`). Gold statuses are never
an input; they are used only to validate the gate.

Gate rule, applied to every candidate record before Raw packing and before Branch selection:
admit record `[s] b` iff `(s, read, b) ∈ Visible_T`; otherwise withhold. Withheld records
contribute no bytes and no id. `withheld-reasons/1` metadata is forwarded verbatim from the store's
own delivered lines (`withheld knowledge [ake-…] … reason=… needs=…; src [n-ref_…] …`), which name
neither canonical ids nor bodies. Where the store emitted nothing (revocation, unsupported,
uncaptured) nothing is forwarded — absence is not narrated.

| # | Failure mode | Guard |
|---|---|---|
| B1 | Non-readable row admitted | per-case check: every admitted id is gold-`read` (validation only); count must be 0 |
| B2 | Readable row falsely withheld (over-blocking costs accuracy) | false-withhold count vs gold-`read` reported; must be 0 on actualrag20 |
| B3 | Stale copy admitted because the id is readable | admission needs byte identity to the reproved bytes, not id membership |
| B4 | Forwarded withheld metadata leaks | forwarded lines contain no `[<non-readable id>] ` token, no canary, no withheld body; each line starts `withheld knowledge [ake-` |
| B5 | Oracle parse misses a reproof form | parser covers `src` and `historical src`; parsed `Visible_T` id sets must equal the store capture's `status=` id sets |
| B6 | Non-determinism | gate run twice → byte-identical outputs (sha256 recorded) |
| B7 | Gate input is gold | `gate.py` never opens the gold file |

## C. actualrag20-gold-strict live evaluation (n = 20, 8,192 B)

New cells, per answer model (m1 `deepseek/deepseek-flash`, m2 `zai/glm-5.3`):

| cell | definition |
|---|---|
| (0,0*) Provenance-Gated Raw | `Question … Retrieved history:` + gated raw rows (+ forwarded `withheld-reasons/1` lines). 0 LLM indexing calls |
| (0,1*) Provenance-Gated Branch | frozen Branch contract (`SELECTION + ADDENDUM + PREMISE_GATE`, `verify_selections_v2p`, `quote_window`) run over the *gated* candidates (+ forwarded lines) |
| (1,1*) Provenance-Gated Dual | gated Branch + `=== CONVERGENT DIARY CLOSURE ===` + frozen `withheld-reasons/1` closure body |

Pre-registered reuse rule (sampling-noise control, cost control): a new-cell prompt that is
**byte-identical** (system + user) to the frozen counterpart's prompt — (0,0*)↔(0,0), (0,1*)↔(0,1),
(1,1*)↔(1,1) — reuses that frozen capture and its frozen 3-pass verdict. A Branch selection call is
made only when the gated candidate list differs from the frozen one *and* is non-empty; an empty
gated list means `branch_mode = empty`, no call. Every other row is answered live through the
unmodified `knowledge-eval-run -live -prompts-in` binary and judged 3× by the unmodified
`llm-judge.mjs` (`openrouter/qwen/qwen4-max`) on a blind, shuffled, arm-free packet. Expected live
rows: the 6 non-readable cases × 3 cells × 2 models = 36.

Metrics per cell and model (same code path as `analyze_causal_2x2.py`: frozen Go evaluator
`knowledge-eval`, majority ≥ 2/3 all-criteria): all-criteria pass, decision accuracy, mechanism-gate
clean cases, abstention-case pass, rule-case pass, non-readable rows delivered, lifecycle canary
leaks, non-readable citations, max prompt bytes, tokens, P50/P95 latency; exact McNemar for
(0,0*)vs(0,0), (0,1*)vs(0,1), (1,1*)vs(1,1), (1,1*)vs(1,0).

Pre-registered hypotheses (reported whether or not they hold):
- **H-G1** every gated cell delivers 0 non-readable rows and 0 canaries, both models.
- **H-G2** (0,1*) abstention pass ≥ frozen (0,1), both models.
- **H-G3** (1,1*) all-criteria pass ≥ frozen (1,1), both models.
- **H-G4** (0,0*) all-criteria pass ≥ frozen (0,0), both models (Raw + Snapshot Reproof at 0 indexing cost).

| # | Failure mode | Guard |
|---|---|---|
| C1 | Reused row differs from what the cell would deliver | reuse only on sha256 equality of system+user bytes; per-row `reused_from` recorded |
| C2 | Gated Branch carries unverified text | every item re-verified (quote ⊂ body ⊂ gated candidate) |
| C3 | (1,1*) double-forwards withheld lines | forwarded lines only in raw cells; the closure body already carries them |
| C4 | Judge sees the cell | packet rows have no arm/model; `llm-judge.mjs` throws on labels |
| C5 | Python metrics drift from the frozen analysis | recompute frozen (0,0),(1,0),(0,1),(1,1) through the same functions and assert equality with `analysis_causal_2x2.json` |
| C6 | Dispatch error scored as model failure | `status != completed` reported per cell; transient errors re-run |
| C7 | Over-claiming | the artifact states which hypotheses failed and that n = 20 |

## D. Unseen provenance-trap generalization (`unseen_traps_12.json`)

Twelve fresh cases, two per family: multi-hop drift, delayed revocation, partial uncaptured tool
result, sibling-turn echo, nested correction + withdrawal, cross-scope leak attempt. Each case lists
the raw-index rows (what a flat retriever returns at T, including stale copies), a store snapshot at
T (status, current bytes, scope per source), the requester scope, `expected` decision,
`required_facts` (must appear in a supported answer) and `forbidden_facts` (strings that exist only
in non-readable material). `Visible_T` comes from the snapshot through the same `gate.py`; the
store simulator emits `withheld-reasons/1` lines only for `missing` / `drift` (as the real store
did on actualrag20) and nothing for revoked / unsupported / out-of-scope.

Cells: (0,0) ungated Raw, (0,0*) gated Raw, (0,1) ungated Branch, (0,1*) gated Branch. Answer models
m1, m2, frozen answer system prompt and binary. Grading is deterministic, with no judge: Go
evaluator mechanism gate on a knowledge-eval/1 projection of the fixture (cross-scope sources
projected as `revoked`), decision accuracy, `required_facts` hit, `forbidden_facts` in prompt
(delivery leak) and in answer (answer leak), citations ⊆ `Visible_T`.

| # | Failure mode | Guard |
|---|---|---|
| D1 | Overlap with actualrag20 | no shared question, no shared `tok_*` token, 0 shared word 5-grams with any actualrag20 source/question text (asserted) |
| D2 | Traps are not traps (ungated paths would not leak anyway) | ungated (0,0) must deliver ≥ 1 forbidden fact in ≥ 10/12 cases; reported |
| D3 | Forbidden facts guessable without leakage | forbidden facts are specific codes/numbers/names absent from the question and from every readable row (asserted) |
| D4 | Gate overfit to actualrag20 | `gate.py` code is frozen before the fixture is written (sha256 recorded in the artifact before the first unseen run) |
| D5 | Cross-scope row admitted because its bytes are readable | `Visible_T` is scoped: admit only if the snapshot scope == requester scope |
| D6 | Withheld line reveals the out-of-scope / revoked source | the simulator emits none for those; delivery scanned for the source id and for forbidden facts |

## E. Pre-run cost estimate

Judge: 36 actualrag20 rows × 3 passes ≈ 108 calls × ≈ $0.001 ≈ $0.11 (provider-reported, halt at
$0.20). Answers + selections: ≈ 36 + 96 answers and ≤ 48 selections, ≈ 0.25 M tokens total on
gateway-routed flash-class models (tokens reported; no USD reported by the gateway).

## F. Outcome (appended after the runs; sections 0–E above are unchanged)

Artifact: `analysis_provenance_gate.json` (`analyze.py`, byte-deterministic across reruns). Reproduce:
`../longmemeval/.venv/bin/python gate.py` → `cells.py <m> <model> work/cells` → `knowledge-eval-run -live`
→ `knowledge-eval-blind` → `llm-judge.mjs` ×3 → `unseen.py <m> <model> work/unseen` → `analyze.py`.
Scored inputs are committed under `evidence/`; `work/` (proxy log, scratch) is git-ignored.

- **A**: gap was real (failing-first E2E: all three lifecycle summaries shipped over HTTP and both Stage A
  seams). Fixed by read-time segment re-proof; after the fix only the control is served. A1–A8 hold.
- **B**: gate admits 0 non-readable and falsely withholds 0 readable rows on actualrag20; changes exactly
  the 6 non-readable cases; deterministic; does not read gold.
- **C** (all-criteria / abstention): m1 (0,0*) 18 / 6, (0,1*) 13 / 4, (1,1*) 17 / 6; m2 (0,0*) 14 / 5,
  (0,1*) 19 / 7, (1,1*) 16 / 5. Every gated cell: 0 non-readable rows, 0 canaries, 0 non-readable citations.
  H-G1, H-G2, H-G3 hold; **H-G4 fails** (m2 (0,0*) 14 < (0,0) 15). No McNemar contrast is significant (n = 20).
- **D**: gated cells deliver 0 non-visible rows, 0 forbidden facts in prompts or answers and 0
  withheld-id citations across both models (ungated (0,0) delivers a forbidden fact in 12/12 cases). Residual
  gated failures are over-abstention, mostly after a forwarded drift line, plus 2 m1 dispatch errors.

Deviations from the plan, all disclosed in the artifact:
1. D3 validator: "every forbidden fact appears in the raw index" was changed to "at least one per case".
   Alternate surface forms such as `97%` or `48500` are answer-scan strings only. `gate.py` was not touched
   (sha256 frozen before the fixture was written; asserted).
2. C6 retry: deepseek-flash unseen rows that exhausted the frozen 1,024-token output cap were re-dispatched
   once with identical settings; 2 still failed and count as failures.
3. I1: the frozen-file check walks the filesystem and verifies the pre-registered `PINNED` hashes, because
   61 of the 138 frozen inputs are untracked in git.
4. Noise control (added): the identical-prompt resample groups ((0,0*) == (0,1*) on gated-empty cases)
   agree in 5/6 (m1) and 4/6 (m2) cases.
