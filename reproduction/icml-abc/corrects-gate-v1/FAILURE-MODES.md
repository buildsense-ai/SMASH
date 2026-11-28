# FAILURE-MODES — corrects-gate-v1

Written **before** any code or API call (AGENTS.md testing policy). This document
enumerates the ways the `corrects` gate and its evaluation could fail or silently
lie, and the guard each failure mode maps to.

## The problem being fixed

`author_plus_verifier` `corrects` precision on heldout-nl-authoring (pt40) is
0.195 (15 TP / 62 FP out of 77 predicted; 20 of the FPs sit on F5 echo-only
controls and degrade the F5 downstream arm from 8/8 → 3/8). The frozen
Stage-1 Verifier checks that the source "states it replaces or fixes content in
the target" but in practice accepts **mere value-difference**: any record
asserting a different value for a similar parameter is treated as a correction.
On F5 (echo-only records whose whole point is that restatements are *not*
corrections) that produces fabricated correction chains.

## Gate design (v1)

A second-stage **declared-supersession gate** applied to `corrects` candidates
only, **identically** to pt40, s48 and u12. It re-derives the existing authoring
contract more strictly, with no new semantics:

- The authoring contract already says relations are *stated, not proven* and
  that `corrects` means the source "corrects or replaces a value or instruction
  stated in the target". The gate enforces the missing clause: the source text
  must *assert* the revision, supersession, negation, or correction itself —
  not merely *contain* a different value.
- Acceptance classes (general semantic categories, no dataset terms): explicit
  replacement/negation/correction markers ("instead", "not X but Y", "was
  wrong", "use B not A"), or an explicit update-relative assertion relative to
  prior content ("now", "no longer", "we moved it to", "bumping it to",
  reason-given revision). Rejection class: bare value statements or bare
  change-reports that do not assert a relation to prior content ("set to N",
  "raised to N"), proposals/rejected drafts, and subject mismatches.
- Implemented as an LLM call (deepseek/deepseek-flash, temperature 0, seed 0,
  JSON verdicts, max ~15 candidates per call), because the distinction is
  semantic, not lexical. A pure regex gate would hard-code the F5 echo templates
  — exactly the dataset-specific tuning this task forbids.

## Failure modes and guards

**G1 — Overfitting to F5 lexical quirks.** A gate built from F5 surface
templates (e.g. regex on "set to N after the load test") would "fix" F5 without
generalizing. *Guard*: the gate prompt names only general semantic categories
(stated-revision vs. bare value-report vs. proposal vs. subject mismatch); it is
applied identically to all three fixtures; s48/u12 deltas must be reported
honestly even if the gate also removes their FPs or TPs.

**G2 — Destroying s48/u12 `corrects` recall.** The frozen Verifier retains
0.91/0.96 recall; a too-strict gate could collapse it. *Guard*: s48/u12 gated
`corrects` P/R/F1 is measured on the identical deterministic grader
(eval_edges.py semantics); task gate: s48+u12 combined `corrects` recall must
stay ≥ 0.85. If it fails we report it — we do not retune the prompt.

**G3 — Destroying pt40 `corrects` recall.** The gate must not reject the F3/F4
gold `corrects` TPs the Verifier already kept (15 TP). These TPs carry genuine
declared-revision markers (re-measured/bumping/moved it/is now). *Guard*:
report pt40 TP/FP/FN before and after gating; report any TP drops
individually.

**G4 — Leaking gold edges or labels into the gate.** The gate must see only what
an author-side component could see: stripped record fields (nid, day, title,
text), the candidate edge, and its verbatim quotes. *Guard*: the gate prompt
contains only the two involved records' texts and the candidate list; no gold
links, family labels, or fixture identifiers beyond the records themselves.

**G5 — Breaking 8 kB budget parity in Phase B.** Gated edges could push the
applicability/2 payload over 8192 bytes, making downstream scores incomparable.
*Guard*: byte-length assert `<= 8192` on every gated payload, same as H6 in
run_heldout_nl.py; payload is produced by the *unmodified* closurego binary
built from the frozen source the same way PT.run_go builds it.

**G6 — Silent non-200s / spend overrun.** Live calls could silently fail or
exceed the $0.50 cap. *Guards*: dedicated accounting proxy on port 3498
(distinct from 3497 used by the heldout run) logging one ledger row per request
with provider usage; local USD computation identical to run_heldout_nl
(deepseek-flash pricing incl. cached-token discount); spend-cap assert at
$0.45 < $0.50; post-run assert `non200_rows == 0` and `gemini_rows == 0`; retry
policy identical to the frozen script (4 attempts, only on 429/5xx/599, halt on
401/402/403).

**G7 — Non-determinism / non-repeatability.** *Guards*: temperature 0, seed 0;
every live call cached under work/calls/ keyed by messages_sha256, so re-runs
are byte-deterministic; unchanged 8 kB payloads reuse the frozen
per_prompt_pt40.jsonl score rows instead of re-querying; Go stdout SHA-256
recorded; analysis JSON built twice and asserted identical.

**G8 — Frozen-file mutation.** The gate must not modify fixtures or prior
artifacts. *Guards*: SHA-256 of fixture_cases.json and the three authored-edge
files recorded before and after; all writes confined to this directory
(.gitignore excludes work/, __pycache__/, *.pyc); sys.dont_write_bytecode set
before importing common_v9/phase_transition.

**G9 — Scope creep into other edge kinds.** `requires`/`supplements` FPs are a
separate problem; gating them now would change many more payloads and blur the
attribution of the F5 fix. *Guard*: only `corrects` candidates pass through the
gate; other kinds pass through unchanged; report per-kind metrics so this is
visible.

**G10 — Verifier-chain ambiguity in attribution.** Gated edges feed the same
Go encoder + deterministic grader as run_heldout_nl.py; to attribute changes to
the gate we reuse the identical comparison matrix (flat_rag 29/40, gated_raw
33/40, authored 34/40, hardened "oracle" 39/40) and exact two-sided McNemar on
paired task_success per case.

**G11 — Confounded downstream attribution (discovered during evaluation).**
The F5 downstream regression (8/8 -> 3/8) turned out NOT to be caused by the FP
`corrects` edges: after the gate removed every F5 disclosure FP, the
`derived_only` link policy (keep only machine `derived_from`, as in
run_heldout_nl.py) still scored F5 3/8 with byte-equal node content — because
dropping machine-asserted `continues`/`related` links changes document
revision hashes (`DeriveRevision` covers links), and the witness-count task is
sensitive to that perturbation. *Guard*: add a second Phase-B arm
`machine_links` that keeps ALL machine-asserted non-disclosure links
(derived_from + continues + related — the same machine-vs-authored precedent
the frozen run already used for `derived_from`); arm B restores byte-identical
F5 payloads vs the hardened arm (verified 8/8 identical), isolating the true
cause and giving an honest gated E2E number.

## Evaluation plan (Phase A offline first, then Phase B)

1. Offline: recompute Stage-1 edge metrics on all three fixtures from archived
   authored edges — zero API spend.
2. Live gate (only if offline numbers justify): ≤ ~300 `corrects` candidates,
   ~25 calls, deepseek-flash, projected < $0.05.
3. Phase A: strict P/R/F1 per fixture, per-kind `corrects`, F5 FP count.
4. Phase B: gated pt40 edges → unmodified closurego 8 kB payloads under TWO
   link policies (A: derived_from-only, frozen precedent; B: all machine
   non-disclosure links, fixing G11) → byte-equal payload reuse of
   per_prompt_pt40.jsonl and frozen hardened scores; live deepseek-flash calls
   only for changed payloads; deterministic score_answer grading; exact
   McNemar vs. all baselines; F5 family score.
5. Emit analysis_corrects_gate_v1.json + README.md with honest deltas.

---

# APPENDIX — 2x2 factorial completion (pre-registered before code/API)

Missing cell: `(Gate OFF, machine_links)` = `closure_app2_ungated_machine_links` —
ungated `author_plus_verifier` disclosure edges + ALL retained machine
non-disclosure links (`derived_from`/`continues`/`related`), unmodified Go
`applicability/2` at 8 kB. Written before editing `run_corrects_gate.py` or
spending a cent.

## Pre-registered hypotheses

**H-A (primary, from G11).** On F5, `(OFF, ML)` payloads will NOT be byte-equal
to hardened: the 20 ungated FP `corrects`/`supplements` edges are authored
disclosure edges that DO appear in `edges`/closure, unlike the pure
machine-link differences of G11. Therefore `(OFF, ML)` F5 < 8/8 — the gate's
E2E value on F5 is real only under the ML policy, and the `(OFF, ML)` cell is
the control that separates "payload-hash perturbation" (G11, already shown)
from "delivered FP edges" (this cell).

**H-B.** If, contrary to H-A, `(OFF, ML)` F5 = 8/8 (e.g. FP edges excluded by
closure/budget admission or ignored by the witness-count reasoning), then the
gate delivers ZERO end-to-end benefit on pt40 under ML and the correct paper
claim is "edge-level hygiene only" — we must report that, not bury it.

**H-C.** On F1–F4, `(OFF, ML)` ≈ `(OFF, derived_only)` (31/32) modulo payload-
perturbation noise; any F1–F4 flips between OFF/DO and OFF/ML must be
classified per case as revision-hash-only diffs vs delivered-edge diffs.

## New failure modes and guards

**G12 — Confounded link-policy attribution.** The OFF-arm link policy must be
the only change vs `(ON, ML)`; edge sets (gated vs ungated) must be the only
change vs `(OFF, derived_only)`. *Guard*: one `build_variants()` call sites
already exist; the new arm reuses it with `keep_all_machine=True` and the
UNGATED edge map; per-case delivered `edges` (decoded from the payload, kind
resolved through `kinds` + entry ids) are recorded in the forensics block so a
reviewer can verify what the model actually saw.

**G13 — Hash-only vs semantic diffs mislabeled as content diffs.** Revision
ids, `graph_sha256`, seeds, and the `revisions` table change whenever links
change; bodies/titles/doc-days/entry ids/edge triples/lineage may not. *Guard*:
a `semantic signature` (resolved node triples minus revision bytes + resolved
edge triples + lineage groups + withheld reasons) is computed per arm per case;
"revision-only diff" is asserted by signature equality, "semantic diff" by
signature inequality — not by byte comparison alone.

**G14 — Cache/reuse leakage across arms.** Byte-identical payloads to ANY prior
arm (hardened, authored_ungated derived_only, gated derived_only, gated ML, or
a cached bench8k_uml call) reuse the already-measured score; anything else is a
live deepseek-flash call through proxy :3498 with `system_tag`/`stage` distinct
from prior arms. *Guard*: the same sha256-equal reuse chain used for arm B,
plus `messages_sha256` assert inside `cached_chat`; every reused case labeled
in `per_prompt_ungated_ml_pt40.jsonl`.

**G15 — Ledger contamination from re-run.** The rerun executes the whole
`run_all()` again (offline + gate + arms A/B are fully cached → zero new spend)
and appends to `work/ledger.jsonl`. *Guard*: post-run asserts still
`gemini_rows == 0`, `non200_rows == 0`, and integrity block now reports
`phase_b_uml_live_calls`/`phase_b_uml_reused` alongside prior fields.

**G16 — Statistical overreach.** n=40 (F5 n=8) paired McNemar has very low
power; a non-significant factorial cell ≠ "no effect". *Guard*: report exact
discordant counts and p-values for all six factorial contrasts on
{all40, F1–F4 32, F5 8} × {task_success, unsafe}, never headline a p<0.05 that
isn't there; root-cause claims rest on per-case payload forensics, not on the
aggregate alone.
