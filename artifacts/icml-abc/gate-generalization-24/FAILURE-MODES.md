# FAILURE-MODES — gate-generalization-24

Written **before** any code, fixture generation, or API call (AGENTS.md testing
policy: enumerate the ways this evaluation could fail or silently lie, then map
each to a guard). This is a strictly pre-registered, zero-tuning generalization
evaluation of the declared-supersession `corrects` gate plus the full
Author → Verifier → Gate → machine_links pipeline on a **fresh** 24-case
fixture (`fixture_gen24.json`) with new domains, ticket prefixes, entities and
phrasings disjoint from pt40 and s48/u12.

## Pre-registered design

- **Fixture**: 24 independent multi-day engineering/ops DAG cases, seed
  20261124, days inside 2026-10-01..2026-11-11, TODAY = 2026-11-12 (same as
  phase-transition so question phrasing stays compatible):
  - `G1_supersession` (8): later records explicitly supersede earlier
    parameter values; gold `corrects` chain + at least one gold `requires`
    edge; the newest correction also carries an embedded scope exception
    (graded as the F3-shaped `exception_excludes` field). Distractors: bare
    value re-statements, rejected proposals, retired drafts — declared-
    supersession FP bait.
  - `G2_prereq_supp` (8): prerequisite chains (depth 1–3) PLUS a `supplements`
    scoped-exception record that changes the answer for one named scope; **0
    gold `corrects`**. Distractors include bare "value changed" status lines
    (`corrects` FP bait), parked prerequisite drafts, and decoy chains.
  - `G3_echo_negctrl` (8): echo/handoff chains + parallel status updates with
    **0 gold disclosure edges**; machine `derived_from`/`continues`/`related`
    only. Question is the witness-count/promotion schema (graded by the
    frozen `else` branch of phase_transition.score_answer).
- **Grader**: the UNMODIFIED `phase_transition.score_answer` driven by a
  documented family-map: `PT.FAMILIES` is rebound inside `run_gate_gen24.py`
  to `('G2_prereq_supp', <none>, 'G1_supersession', <none>, 'G3_echo_negctrl')`
  so G1 gets the byte-identical F3 cross-day-correction grader, G2 the
  byte-identical F1 prerequisite-chain grader, and G3 the byte-identical F5
  witness grader. No grader code is copied or edited; the sha256 of
  `phase_transition.py` is recorded and asserted.
- **Prompts**: zero tuning. `AUTHOR_SYSTEM`/`VERIFIER_SYSTEM` imported from
  `edge-authoring-e2e/common_v9.py` and asserted byte-equal (SHA-256) to the
  values recorded in `analysis_edge_authoring_e2e.json`; the gate system
  prompt imported as `run_corrects_gate.GATE_SYSTEM` and asserted byte-equal
  to `gate_prompt_sha256` in `analysis_corrects_gate_v1.json`. All three
  SHA-256 values land in `analysis_gate_gen24.json`.
- **Model**: `deepseek/deepseek-flash` only, temperature 0, seed 0, JSON
  response format, `reasoning_effort: none`, behind a dedicated accounting
  proxy on port **3499** writing `work/ledger.jsonl` (ports 3493/3497/3498
  were used by earlier runs and are untouched).

## Arms

Stage 1 (edge authoring): `author_only`, `author+verifier` (ungated),
`author+verifier+corrects_gate` (gated). Deterministic set-match grader
identical in semantics to `run_heldout_nl.score_edges_for_cases` /
`run_corrects_gate.score_pt_edges` (strict directed triples over
requires/corrects/supplements).

Stage 2 (E2E, 8 kB, Go `closurego` applicability/2 + deterministic grader):
`gated_raw` (row-gated baseline), `closure_app2_ungated_machine_links`
(Gate OFF, all machine non-disclosure links kept), `closure_app2_gated_
machine_links` (Gate ON), `closure_app2_oracle` (gold fixture links — the
`closure_app2_hardened` arm of the unmodified encoder). McNemar is exact
two-sided on paired task_success and unsafe; n=24, so power is low and we
report discordant counts, not significance theater.

## Failure modes and guards

**F-01 Prompt tuning / prompt drift.** Any local edit to the three frozen
prompts would void "zero-tuning". *Guard*: import only; SHA-256 equality
asserted against the previously recorded hashes BEFORE any API call; the
assert hard-fails the run.

**F-02 Gold leakage into authoring.** The Author/Verifier/gate must see only
what a production authoring lane sees. *Guard*: `strip_case` keeps exactly
{nid, day, title, text} sorted by (day, nid) and asserts no gold/structural
key names or serialized gold links appear in the prompt blob
(run_heldout_nl.py H2 recipe).

**F-03 Fixture contamination.** Reusing pt40/s48/u12 domains, ticket
prefixes, or phrasing templates would make "generalization" circular.
*Guard*: new domain table (DB migration, billing/tax, CI/release, feature
flags, incident runbooks, TLS/DNS) with ticket prefixes
DBM/FXR/REL/SEC/ITR/DOC — none of OPS/PLAT/SRE/INFRA; author names and value
ranges re-drawn; a lexical-overlap check (no pt40 system name or F1-F5 topic
string appears in gen24 texts) runs at build time.

**F-04 Go encoder incompatibility.** gen24 nodes/links must drive the
UNMODIFIED `phase-transition/closurego` binary: day-grouped documents,
target-day ≤ source-day links, valid link kinds, session anchors for witness
lineage. *Guard*: build asserts link day-order and text charset; `PT.run_go`
is called verbatim; payload byte-length `≤ 8192` asserted per case per arm.

**F-05 Non-deterministic fixture.** *Guard*: single-seed generator;
`build` subcommand generates twice and asserts byte-identical JSON; the
committed `fixture_gen24.json` carries `fixture_sha256` recomputed at load.

**F-06 Grader drift.** Any local copy of score_answer would silently change
semantics. *Guard*: call `PT.score_answer` itself; only the module-level
`FAMILIES` tuple is rebound (documented above); `phase_transition.py`
sha256 asserted before and after; grader behavior on G3 is the same
`else`-branch used for F5 in the frozen analysis.

**F-07 Spend overrun / silent non-200s.** *Guards*: dedicated proxy port
3499; ledger-driven USD computation identical to run_corrects_gate.py
(flash pricing incl. cached-token discount); SPEND_CAP hard-stop at $0.80
checked before every call; post-run asserts `non200_rows == 0`,
`gemini_rows == 0`, `verdicts_missing == 0`; 4-attempt retry on
429/5xx/599 only, halt on 401/402/403.

**F-08 Live-call nondeterminism.** *Guards*: every call cached in
`work/calls/<stage>/<key>.json` keyed by `messages_sha256`; re-runs reuse
cache and assert the message hash (drift ⇒ abort); temperature 0 + seed 0.

**F-09 Score-reuse bugs across arms.** Different arms can produce
byte-identical payloads (e.g. gate changes nothing on a case). *Guard*:
scores are deduplicated by payload sha256 — first live call per unique
payload, every reuse labeled `reused_byte_identical_<arm>` in
`per_prompt_gen24.jsonl`; no silent cross-arm contamination because the
payload, not the arm name, is the cache key.

**F-10 Gate scope creep.** Gating `requires`/`supplements` would blur
attribution. *Guard*: gate sees `kind == "corrects"` candidates only, batched
≤15 per call with the identical GATE_SYSTEM verdicts contract; all
candidates must receive a verdict or the run aborts (F-07
`verdicts_missing` assert).

**F-11 Confounded link policy.** Per corrects-gate-v1 G11, dropping machine
`continues`/`related` perturbs document revision hashes and alone degrades
downstream scores. *Guard*: BOTH machine-link arms keep ALL non-disclosure
gold links (derived_from + continues + related); the only difference
between `ungated_machine_links` and `gated_machine_links` is the
disclosure-edge set; `gated_raw` uses BM25-ranked readable rows with no
links at all.

**F-12 Statistical overreach at n=24.** With 8 per family, McNemar has very
low power; a non-significant p is not "no effect". *Guard*: report exact
discordant counts for every contrast on all24 and on G1+G2 (the 16
disclosure cases); never headline p-values alone.

**F-13 Frozen-file mutation.** *Guards*: sha256 of `common_v9.py`,
`run_corrects_gate.py`, `phase_transition.py`, `closurego/main.go`,
`fixture_cases.json` and `proxy.py` recorded before and after; all writes
confined to this directory; `sys.dont_write_bytecode` set before imports;
`.gitignore` excludes `work/`, `__pycache__/`, `*.pyc`.

**F-14 Proxy lifecycle / ledger contamination.** A leftover proxy on 3499 or
a reused ledger would mix accounting. *Guards*: fresh `work/ledger.jsonl`
path inside this directory only; proxy health-checked before the run and
killed after; ledger integrity block in the analysis JSON.

**F-15 Overfitting the fixture to make the gate look good.** Choosing
correction phrasings that trivially match the gate's accept-markers would
inflate recall. *Guard*: correction texts use several different declared-
revision phrasings per domain (some terse, some reason-given); G1 distractors
include near-miss bare change-reports and rejected proposals that share
surface tokens with real corrections; results are reported per family so an
inflated G1 vs collapsed G2/G3 is visible.

## Hypotheses (pre-registered)

- **H1**: `author+verifier` will produce `corrects` FPs, concentrated on G3
  (echo/status bait) and on G1 bare-value distractors — replicating the pt40
  F5 phenomenon on fresh domains.
- **H2**: the frozen gate will remove most of those FPs while retaining most
  G1 gold `corrects` TPs (gated `corrects` recall ≥ ~0.7 on G1).
- **H3**: under machine_links, gated ≈ oracle on G3 family task_success, and
  gated ≥ ungated overall; `gated_raw` stays below both because it lacks
  graph structure.
- **H4**: G2 `supplements` recall will be the weakest edge-level metric
  (as in pt40 F3), and missed `requires` will concentrate at chain depth 3.
All four are reported honestly regardless of outcome; nothing is retuned.
