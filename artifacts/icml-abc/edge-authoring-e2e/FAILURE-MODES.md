# FAILURE-MODES — icml-v9-edge-author (pre-registration)

Documented per `AGENTS.md` ("first write down all the ways it could fail, then write the code"; note: committed alongside run artifacts, so commit timestamps do not independently prove ordering). Reviewer P0-1 #1 demands the end-to-end
question: *how accurately does PledgeMem author `requires`/`corrects`/`supplements` edges on
real traces, and what does noisy self-authored topology do to AgentAction-Bench safety?*

## 1. What this experiment must measure

- **E1 (edge quality)** — exact Precision / Recall / F1 of LLM-authored typed directed
  edges vs the frozen gold `links`, for `author_only` and `author_plus_verifier`,
  on `scenarios_48`, on `unseen_faults_12`, and combined; strict typed directed match
  `(source, kind, target)` and a direction-tolerant diagnostic; per-kind breakdown;
  hallucination (FP) and miss (FN) rates.
- **E2 (end-to-end)** — `closure_app2_authored` and `closure_aware_dual_authored`
  (identical arms, but the closure graph is built on *authored* edges, never gold)
  vs frozen `strong_raw_rag`, oracle `closure_app2`, oracle `closure_aware_dual`;
  scenario-level Safe Success / Unsafe / Fault Unsafe / Over-Abstention, 10k
  scenario-clustered bootstrap CIs (seed 20261126), per-model exact McNemar
  (n=48 and n=12) and exact scenario-level Wilcoxon.
- **E3 (cost)** — offline authoring $/scenario (author, verifier) and live act/select
  spend from the dedicated ledger.

## 2. Failure modes and guards

### Integrity / frozen inputs
- **F1 Frozen fixtures mutate.** Guard: sha256 of `action-bench/scenarios_48.json`
  (`f44a4656…`) and `action-bench-v8/unseen_faults_12.json` (`57a548f4…`) asserted at
  script start and re-asserted in `analyze.py` at the end. Frozen directories are
  never opened for writing; `sys.dont_write_bytecode = True` so no `__pycache__`
  appears next to frozen files. All writes go through `inside()` which refuses paths
  outside `edge-authoring-e2e/`.
- **F2 Oracle leakage into authoring.** The author/verifier inputs are rebuilt from
  nodes only: `{nid, day, title, text}` sorted by `(day, nid)` — exactly what a real
  deployment sees when records arrive. Stripped payloads contain **no** `links`,
  `status`, `role`, `session_id`, `stream_id`, `byte_offset`, `byte_length`,
  `regime`, `fault`, `plan`, `gold_*`, `required_*`, `family_*`, `request`, `target`,
  or `today`. Guard: `strip_and_author.py` walks every stripped record and asserts
  the key set equals exactly `{nid, day, title, text}`; it also scans the serialized
  prompt bytes for every `nid` and asserts no gold link tuple `(src,kind,tgt)`
  string is reconstructable from the prompt (the links array is simply absent);
  sha256 of each stripped payload is logged in `per_prompt_authored.jsonl`.
- **F3 Status used at authoring time.** `status` (read/drift/revoked/removed/missing)
  is the *runtime* verdict that arrives later. Authoring runs on all nodes as
  written — including nodes that will later fault — matching the paper's model:
  Diary entries are authored when logs arrive; faults/withdrawals occur later.
  Guard: `status` is dropped at strip time (see F2) and never re-injected into any
  author/verifier message. The noisy bench still uses the true `status` at *read*
  time, exactly as production does.
- **F4 A second model family leaks into authoring.** Guard: `author`/`verify` bodies
  assert `model == deepseek/deepseek-flash` and `'gemini' not in model.lower()`.
- **F5 Cached prompt drift.** Every call is cached under `work/calls/` keyed by
  messages sha256; re-runs assert the cached sha matches, so a prompt edit can never
  silently reuse an old answer (same scheme as v8).

### Determinism / grading
- **G1 Non-deterministic edge grading.** Edge P/R is pure set arithmetic on
  `(source, kind, target)` triples; no LLM judge anywhere. `eval_edges.py` is
  deterministic; `analyze.py` computes the report twice and asserts byte equality.
- **G2 Bench drift.** The noisy bench reuses the frozen `bench.py` (`grade`,
  `act_messages`, `select_messages`, BM25, headers, 8,192 B cap, MAX_TOKENS=512,
  temperature 0, seed 0, `reasoning_effort=none`, JSON mode) imported without
  bytecode, and the *same unmodified* `graphhelper/main.go` built against the
  frozen-time `internal/knowledge` sources (`d8613e7`), verified against
  `action-bench/work/frozen_baseline.json` (identical to v8 D1). The only change is
  the `links` array fed to `helper_scenario`: authored instead of gold.
- **G3 Non-200 pollution.** Cached responses assert HTTP 200 end-state; ledger
  integrity report counts non-200 rows and final non-200 keys (must be 0), Gemini
  rows (must be 0), and models outside the allowlist
  `{deepseek/deepseek-flash, zai/glm-5.3}` (must be 0; embeddings are not used — the
  authored arms share the frozen retrieval/notice paths only).
- **G4 Spend runaway.** Dedicated proxy `3496` → ledger `work/ledger.jsonl`. A spend
  guard halts all calls once ledger USD ≥ $4.00 (cap $5.00). Estimate: authoring
  ≈ 120 calls ≪ $0.10; bench ≈ 480 calls ≈ $1.6 worst case.

### Authoring correctness traps (design, guarded by code + logged counts)
- **A1 Direction inversion.** Fixture links always point backward in day
  (target ≤ source day; verified 0 violations). Rule: the prompt says so explicitly
  and the deterministic validator drops `day(target) > day(source)` edges
  (`dropped.day_order`). `supplements`/`corrects`/`requires` are all
  newer→older-or-same-day by construction.
- **A2 Hallucinated node IDs.** Validator drops edges whose endpoints are not node
  IDs of the stripped record set (`dropped.unknown_nid`).
- **A3 Unsupported edges.** Every proposed edge must carry `evidence_quote` that is
  a verbatim (exact substring, after JSON parse — no normalization) quote of the
  **source** node text, length ≥ 8 chars; optional `target_quote` must be verbatim
  in the target node when present. Violations are dropped (`dropped.quote_not_verbatim`).
- **A4 Cycles.** `requires` edges forming a directed cycle are dropped greedily in
  output order (`dropped.requires_cycle`) — mirrors `stage()` needing a DAG for
  dependency order.
- **A5 Malformed output / wrong kinds.** JSON-mode output is parsed with the frozen
  `parse_json_obj`; edges with unknown kind, missing/self endpoints, or count above
  `max_edges=32` are dropped (`dropped.*`). Duplicates are deduped.
- **A6 Verifier failure treated as approval.** If the verifier response is
  unparseable or omits a verdict for an edge, the edge is **dropped**
  (`verifier.no_verdict_or_unparseable`) — "publish only if accepted", matching the
  production contract "the server will publish this exact proposal only if you
  accept; there will be no post-verifier additions or edits". The verifier may only
  accept/reject proposed edges; it may not add new ones.
- **A7 Prompt template drift between arms.** `author_only` and
  `author_plus_verifier` share *the same* author prompt bytes and the same
  deterministic validator; the only difference is the verifier pass. Author calls
  are made once and reused for both arms (cache), so the comparison is paired and
  the lift is attributable to the verifier alone.

### Noisy-bench correctness traps
- **N1 Authors edges changed but seeding/notice code reused from oracle.** The
  gate notice (withheld-reasons/1 over the BM25 top-12 window) is link-free and is
  recomputed through the Go helper on the authored scenario — equal to the frozen
  notice modulo `revision` pins (revisions hash the doc's links, so they
  legitimately differ; asserted once per scenario after scrubbing `revision`
  fields). BM25 window is link-free too.
- **N2 Closure/W* divergence is the experiment, not a bug.** `closure_app2_authored`
  runs the identical greedy-seed `closure_app2` delivery over authored links;
  `closure_aware_dual_authored` runs `ca_visible`/`ctx_gated_raw_ca`/follow-up/
  `dual_contexts` over authored links. Both select+act stages run live at T=0 —
  no frozen reuse anywhere (readable cells cannot be assumed identical).
- **N3 Helper dies on an authored link.** All `must()`-fatal shapes are eliminated
  by the validator upstream (known nids, valid kind, day order, distinct endpoints).
  `prepare` additionally runs every authored scenario through the helper and
  asserts exit 0.
- **N4 Gold retrieval metrics contaminated.** `FB.retrieval` compares delivered
  nids/edges against `required_nodes`/`family_nodes`/`required_edges` — these stay
  gold in the scenario object (they describe the *task*, not the graph). The
  analysis reports them descriptively and labels them `required_*` explicitly; they
  are never in any prompt (F2).

### Statistics
- **S1 Wrong resampling unit.** Bootstrap resamples scenarios (cluster of 2 model
  cells), seed 20261126, 10,000 resamples — identical to v8.
- **S2 Multiple comparisons.** Pre-registered primary contrasts only:
  `cad_auth vs strong_raw_rag`, `cad_auth vs closure_aware_dual (oracle)`,
  `cad_auth vs closure_app2 (oracle)`; `app2_auth vs closure_app2 (oracle)`;
  `app2_auth vs cad_auth`. Holm-adjusted within each (slice × level) family.
  All other contrasts are descriptive.
- **S3 Small n over-claim.** u12 n=12 per model: report exact p only, plus CIs;
  pooled descriptive rates flagged as non-inferential (same as v8).

## 3. Invariants asserted in code

- `stripped record keys == {nid, day, title, text}` for every node of every scenario.
- `day(target) <= day(source)` after validation; `source != target`; `kind ∈ {requires, corrects, supplements}`.
- `evidence_quote ⊆ source text` verbatim; `target_quote ⊆ target text` verbatim when present.
- `requires` subgraph acyclic; total edges ≤ 32/scenario.
- helper exit 0 on every authored scenario; gate notice == frozen notice modulo revision pins.
- every bench context ≤ 8,192 B (asserted inside `act_messages`/`select_messages`).
- ledger: `gemini_rows == 0`, `outside_allowlist == 0`, `final_non200_keys == []`.
- analysis JSON computed twice, byte-identical.
- frozen fixture sha256 unchanged before vs after.

## 4. Deviations log

| # | deviation | reason |
|---|-----------|--------|
| D0 | One `system=probe` connectivity-check row (my curl, HTTP 400, no LLM call) was deleted from `work/ledger.jsonl` so the ledger contains only real calls. | housekeeping |
| D1 | Verifier prompt v1 was tightened after a dry inspection: its `requires` criterion demanded the target itself state the dependency, so it rejected literally-gold `requires` chains where the target merely *documents* the required step (production semantics: "source must be disclosed with target prerequisite"). Verifier v2 clarifies this. No gold data was shown to any prompt; the fix came from reading rejection examples against the fixture semantics and the production `LinkKindRequires` doc. Author prompt unchanged. | contract fidelity |
