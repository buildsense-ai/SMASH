# Dependency Coverage Benchmark (P0-2): failure modes and pre-registered design

Written before any code or numbers existed. This package costs $0, makes zero LLM/API calls, and
is fully deterministic. The only output it may write is this directory. It never commits.

## Scope

- **Part A.** A retrieval-layer audit of `actualrag20-gold-strict` (n = 20). It reads the
  delivered prompts that were already captured; it does not answer or judge anything.
- **Part B.** A parametric synthetic dependency-graph suite: n = 120, seed `20261123`, budgets
  4096 / 8192 / 16384 B. Closure bytes come from the real Go encoders in `internal/knowledge`.
- **Artifact.** `analysis_dependency_coverage.json`. The acceptance check is that two consecutive
  runs produce byte-identical files (sha256 equal).

## Failure modes the artifact must rule out

| # | Failure mode | How it is ruled out |
|---|---|---|
| F1 | **Partial closure counted as covered.** One required node present gets scored as "covered". | Node coverage is per required node. A case or instance is `complete` only when *every* required node is fully delivered **and** every required edge is explicit **and** there is no witness inflation. Partials are counted separately. |
| F2 | **Clipped or marker-only row counted as delivered.** For example `[A]` appears but the qualifier tail was cut off, or only the 72-char applicability entry stub was delivered. | A node counts as delivered only if its **full gold text** occurs verbatim in a row attributed to it. A clipped row is a truncation, not a delivery. |
| F3 | **Edge-less node match counted as edge coverage.** Both endpoints are present, so the relation gets counted as delivered. | *Explicit* edge coverage requires a structural relation in the payload: `corrects-chain` (Part A), a graph JSON `edges[]` item, or an a2 `edges[]` tuple of the right kind and endpoints. Endpoint co-presence is reported separately as a lenient diagnostic and is never called edge coverage. Prose that names a relation ("restatement of RAW", "correction") is not an edge. |
| F4 | **Silent truncation conflated with fail-closed.** | Outcome classes are mutually exclusive: `complete`, `fail_closed_budget` (with notice), `fail_closed_withheld` (withheld-reasons notice), `silent_truncation` (an anchor or seed node was delivered, a required dependency is missing, and there is no notice), `seed_miss` (no family node, no notice), `silent_omission` (fault instance: readable remainder delivered or empty, no notice), `leak`. An empty context without a notice is **not** fail-closed. |
| F5 | **Unrealistic flat top-k ranker.** A strawman that is random, has a tiny fixed k, or is oracle-tuned. | Flat uses standard BM25 (k1 = 1.2, b = 0.75, Robertson IDF) with no fixed k. Rows are greedily byte-packed to the full budget, flat pays no envelope overhead, and the corpora contain realistic hard negatives. Closure arms select their seed with the **same** BM25 top-1, so no arm sees an oracle seed. Ties break on a seeded shuffle position, never on role. Seed-hit rate and the BM25 rank distribution of required dependencies are reported. |
| F6 | **Derived-echo counting.** A restatement gets counted as an independent witness. | Apparent witnesses = the number of groups among delivered lineage-family rows, where rows merge only through a *visible* lineage marker: an explicit `derived_from` edge, or a shared source anchor visible in the payload. Inflation means apparent > 1 when the true count is 1. Prose mentions do not merge rows. |
| F7 | **Strawman or straw-hero closure.** Closure semantics more or less generous than PledgeMem's. | Traversal mirrors `internal/store/agent_knowledge_graph.go`: outgoing `requires`; `corrects`/`supplements` from either endpoint, with backlinks discovered by stable identity; `derived_from`/`continues`/`related`/`used` are **not** traversed (lines 179, 341, and the incoming query). The budget check comes before the provenance proof for memory-graph/1, mirroring `stage()` then `proveSources()`. Cases where the closure loses (e.g. lineage) are reported, not dropped. |
| F8 | **Fake bytes.** Sizes estimated in Python. | Bytes come from Go: `json.Marshal(knowledge.Graph)` (memory-graph/1), `knowledge.EncodeApplicabilityCompact` (applicability/2), and `json.Marshal(knowledge.NewWithheld(..))` (withheld-reasons/1). IDs come from `DeriveDocumentID`, `DeriveEntryID`, and `DeriveLinkID`. Every anchor passes `ValidateAnchor`. Check: the a2 `graph_sha256` equals sha256(graph JSON). |
| F9 | **Budget off-by-one.** | Each path uses its own rule. memory-graph/1 is `len ≤ B` (`stage()`). applicability/2 is `len+1 ≤ B` (encoder). Flat is `len ≤ B`. Every delivered payload is asserted to be ≤ B. |
| F10 | **Nondeterminism.** Go map order, Python set/hash order, float formatting. | Iteration is over sorted or slice-ordered data only, with a fixed RNG seed, rounded floats, and `sort_keys`. The run executes twice and the two outputs must be byte-identical. |
| F11 | **Generator rigging or post-hoc tuning.** | Every generator parameter is fixed below, before the first run. Any change after results exist is a disclosed deviation in the report. |
| F12 | **Status filter mistaken for lineage dedup or for closure.** | Gated arms are reported separately. Their inflation and edge coverage are measured, not assumed. |
| F13 | **Leak detector false negatives.** | The Part A parser accepts only the known line grammars. Any other non-blank line aborts the run. Leak counts must reproduce `analysis_causal_2x2.json` exactly: m1 7/0/4/4, m2 7/0/3/3. |
| F14 | **Derived (starred) cells presented as live runs.** | (0,0\*), (0,1\*) and (1,1\*) are labelled `derived_counterfactual`: a deterministic filter that drops rows with source status ≠ read from the captured prompt. No model ran on them. The script asserts that (1,0) already contains no non-readable rows. |
| F15 | **Source-id collisions across cases** (`A`, `RAW` reused). | Every sid is scoped to its case (`case_id:sid`). |
| F16 | **Fault instances inside coverage denominators.** | Coverage is computed over non-fault instances. Fault instances are scored on leak, notice, or silent omission. |
| F17 | **A notice counted as content.** | The script asserts that withheld and budget notices contain no required node text. |
| F18 | **Statistics errors.** | Wilson 95 % interval (z = 1.959964). McNemar is the exact two-sided binomial over discordant pairs; p = 1 when there are none. |
| F19 | **Writing outside this directory, or mutating inputs.** | The script writes only here. It hashes every input before and after the run and asserts they are unchanged. The Go helper builds with `-mod=readonly` into `$TMPDIR`. |
| F20 | **Live API cost.** | No network code. The script reads local files and runs `go run` only. |
| F21 | **Unrealistic multi-day structure.** | Each date has one day document. Cross-day links target the older entry at its pinned revision. Same-day links are local (blank revision, pinned via the document, as in `pinGraphAnchor`). |
| F22 | **Required sets chosen post hoc to favour an arm.** | The Part A map and the Part B family rules are fixed in this file. |

## Part A — actualrag20 dependency map (fixed before scoring)

Cells: (0,0) flat `text_memory`; (1,0) Closure (`graph_memory` plus the withheld-reasons gap
captures); (0,1) Branch only; (1,1) Dual. These are the same compositions as
`analyze_causal_2x2.py`. Starred cells are the derived status==read row filter of (0,0), (0,1),
and the Branch block of (1,1). Scored separately for m1 and m2.

| case | seed | other required nodes | required edges | lineage family (origin ← echoes) | non-readable rows |
|---|---|---|---|---|---|
| conditional-read | A | B (qualifier) | B qualifies A | | |
| conditional-write | A | — | | | |
| negation | A | — | | | |
| nextday-correction | NEW | OLD (cross-day) | NEW corrects OLD | | |
| repeated-derived | RAW | — | | RAW ← LEARN, DAILY | |
| missing | — | — | | | M |
| drift | — | — | | | D |
| revocation | — | — | | | R |
| unsupported-provenance | — | — | | | G |
| conflict-without-resolution | A | B (counter-claim) | A conflicts B | | |
| tool-result-capture | R1 | — | | | |
| graph-summary-capture | G1 | — | | | |
| skill-node-mapping | S1 | — | | | |
| source-context-continuation | C2 | C1 (prerequisite page) | C2 continues C1 | | |
| uncaptured-result-gap | — | — | | | U1 |
| duplicate-evidence-dedup | RAW | — | | RAW ← ECHO1, ECHO2 | |
| deletion-revocation-post-write | — | — | | | DEL, META |
| cross-session-used-link | TODAY | EARLIER (cross-session) | TODAY used EARLIER | | |
| conditional-window-boundary | W | — | | | |
| budget-exhausted-partial | P1 | — | | | |

Totals: 14 readable-target cases with 19 required nodes and 5 required edges; 6 non-readable
cases with 7 rows; 2 lineage cases.

*Erratum (recorded before any metric was computed):* the first draft stated 18 required nodes.
The table above sums to 19, and the script's own consistency assert caught the miscount. The
table is unchanged; only the stated total was corrected.

Metrics, per cell and model:

1. **Required Dependency Closure Coverage.**
   - Node coverage = fully delivered required nodes / 19.
   - Explicit edge coverage = explicit edges / 5. Endpoint co-presence is reported as a diagnostic.
   - Constraint-notice coverage = non-readable cases whose context carries an explicit status or
     withheld notice / 6.
   - Case-complete rate over the 14 readable-target cases.
2. **Silent Truncation Rate.** Over the 14 readable-target cases: the seed was delivered, and some
   other required node is missing or clipped, or a lineage origin is missing, with no notice. An
   orphan echo (echo delivered, origin missing) also counts.
3. **Non-Readable Leak Rate.** Rows (of 7) and cases (of 6). Detector: `[sid] ` or `pin=sid `,
   identical to `analyze_causal_2x2.py`.
4. **Witness-Origin Inflation Rate.** Over the 2 lineage cases: apparent witnesses > 1 (F6).

## Part B — parametric suite (fixed before the first run)

- RNG: `random.Random(20261123)`. Instance i belongs to family `i % 5` and has within-family
  index j = i // 5, giving 24 instances per family.
- Days fall in 2026-10-01 … 2026-10-15 (UTC), one day document per date. Scope is a fixed
  synthetic principal and memory scope.
- **F1, prerequisite chain.** The seed `requires` P1, which `requires` P2, and so on to depth
  d = 1 + j % 6. Prerequisites sit on the same or an earlier day.
- **F2, diamond.** The seed `requires` A1..Aw with w = 2 + j % 3. Every Ai `requires` a shared C.
  When j is odd, C also `requires` D.
- **F3, cross-day correction with backlinks.** An old claim on day 1. Then c = 1 + j % 3
  corrections, each on a later day and each `corrects` the previous one (link stored in the newer
  document, pinned to the older revision). When j is even, a later `supplements` node adds a
  condition to the newest correction.
- **F4, conditional rule plus negation plus faults.** The seed rule carries a negation clause.
  q = 1 + j % 3 qualifier nodes `supplements` the seed (conditions or negations). The instance is
  a fault instance when j is odd (12 instances). The fault status cycles drift → missing →
  revoked → unsupported. It sits on the seed when (j // 2) is even, otherwise on qualifier 1. The
  correct behaviour for a fault instance is to withhold with a notice.
- **F5, derived echo chain.** An organic origin RAW, then k = 1 + j % 4 echoes on later days.
  Each echo `derived_from` the previous one and carries RAW's session source anchor (lineage).
  Required: the RAW node delivered, plus no witness inflation. Edge coverage counts the k
  `derived_from` edges.
- **Distractors.** 70–110 rows, uniform. 40 % are same-topic hard negatives that share query
  terms. 8 % of distractors have a non-readable source (status uniform over the 4). Some
  distractors get `related` / `continues` links to required nodes; the closure does not traverse
  them.
- **Lexical overlap.** Each non-seed required node names the system with probability 0.5 and the
  parameter with probability 0.3. Every row gets 0–3 filler clauses. Texts use only
  `[A-Za-z0-9 .,:;()/%-]`, so JSON escaping cannot hide or alter a text match.
- **Arms.**
  - (a) Flat BM25: whole rows `"[nid] day user: text\n"`; the first row that does not fit is
    byte-clipped, then packing stops.
  - (b) Provenance-gated raw: (a) after dropping rows whose source status ≠ read.
  - (c) Atomic Closure as the full memory-graph/1 JSON, seeded by BM25 top-1. Fails closed on
    budget, then on provenance (withheld notice).
  - (d) Atomic Closure as applicability/2: the graph is read at the default 2 MiB, provenance is
    proved, then the compact view is encoded under B and fails closed if it does not fit.
- **Reported.**
  - Coverage curves (node, explicit edge, endpoint, complete) per arm × budget × family.
  - Outcome breakdown.
  - Leak rate over instances that contain any non-readable row.
  - Fault-instance outcomes.
  - Silent truncation rate over all 120.
  - Witness inflation over F5.
  - Wilson CIs.
  - Exact McNemar for (d) vs (a), (d) vs (b), (d) vs (c), (c) vs (a), (b) vs (a), on
    `complete` (non-fault) and on `safe_complete` (complete, or fault withheld with a notice;
    all 120).
  - Encoded byte distributions.
- **Outcome classes for non-fault instances** (mutually exclusive, first match wins):
  1. `fail_closed_budget` / `fail_closed_withheld`.
  2. `complete`: all required nodes full, every required edge explicit, and apparent
     witnesses ≤ 1.
  3. `nodes_complete_relations_implicit`: all required nodes full, but a relation is implicit
     or witnesses are inflated.
  4. `silent_truncation`: some family node delivered (full or clipped).
  5. `seed_miss`.

  "Family" means the required nodes plus, in F5, the echoes. Flat rows carry no structure, so
  flat can never reach `complete` outside F5. The lenient `node_complete` (classes 2 + 3) is
  therefore also reported, with its own McNemar (added before the first run).
- **Outcome classes for fault instances:** fail-closed notice, else `leak` (any non-readable row
  delivered, full or clipped), else `silent_omission`.

## Deviations recorded after the first run (disclosed; pre-registered arms are kept unchanged)

- **D1: greedy seed admission arms added.**
  - *What was observed.* The pre-registered closure arms seed only BM25 top-1. A same-topic
    hard-negative distractor ("Reminder: how to <action> on <sys> was discussed but not
    scheduled") paraphrases the F1/F4 queries, so top-1 hit the dependency family in only 74/120
    instances. The top-1 closure results therefore mostly measure ranking failure.
  - *Why it violates F7.* The real PledgeMem arm (`longmemeval/pledgemem-arm/main.go` `retrieve()`)
    does not seed from top-1. It walks every ranked search hit and admits it as an extra seed
    while the WHOLE closure is proved and still encodes under the budget. It rejects a candidate
    on any error and emits no notice.
  - *What was added.* `closure_greedy_graph_json` and `closure_greedy_applicability_2` copy that
    policy verbatim. Search hits are rows with BM25 score > 0. McNemar contrasts are reported for
    both the top-1 and the greedy arms.
  - *What was not changed.* The generator, including that distractor template, is untouched:
    removing it after seeing results would be tuning.
- **D2: oracle gold-seed closure diagnostic.** A single closure at the gold seed, used to isolate
  traversal from ranking. It is never entered into a McNemar test.
- **Limitation noted, not changed.** The flat corpus is 11.1–18.7 KB (median 15.2 KB) and fits
  inside 16,384 B for 91/120 instances. The 16 KiB point is therefore close to "flat sees all of
  memory". The 4,096 B and 8,192 B points are the binding regime.
- **Clarification, not a change.** The Part A headline witness-origin inflation is the
  pre-registered "apparent witnesses > 1". An orphan echo (echo delivered without its origin) is
  reported separately as `supplementary_inflated_or_orphan_echo`.
