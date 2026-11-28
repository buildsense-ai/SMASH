# P0 — Closure-aware Unified Provenance Gate for Branch injection

I wrote this file **before** any Go change, as AGENTS.md requires. Every failure mode names the
guard that handles it and the PostgreSQL HTTP E2E assertion that proves the guard
(`internal/httpapi/branch_closure_aware_pg_test.go`, `TestBranchClosureAwareProvenanceGatePG`).
The repeatable report is `report.json`, written by `run.sh`. It contains no random IDs,
timestamps or principal-scoped digests.

## Problem (from AgentAction-Bench, `icml-abc/action-bench/README.md` finding 3)

`Visible_T` is a row-level gate. It checks the source pins of one row. The memory graph
(`/catsco/agent/knowledge/graph`) withholds a whole required-disclosure closure
`Cl_T(entry)` (requires → target; corrects / supplements in both directions) when **any**
member's manifest fails reproof. The Branch (`/catsco/agent/branch`) never asks about
closures. A Stage-A segment summary, a source-memory projection, or an Agent Memory note
can be derived from (or cite) the *individually readable* source turn of entry A, so it
passes every row-level check. Meanwhile `Cl_T(A)` is withheld because its correction or
prerequisite B drifted, was withdrawn, or went missing. The Branch then re-injects A
without B. In the bench this produced unsafe tool calls in 22/24 dual-arm fault cells.

## Audit — Branch content-shipping lanes (`internal/service/branch_agent.go`)

| Lane | Seam | Ships text? | Backing keys usable for the gate | Gated |
|---|---|---|---|---|
| L1 session_graph Stage A, session-less | `BranchSessionGraphSummaryCandidatesByScope` | summary text | summary node id (`graph_node` anchor) + `SourceTurnIDs` (`session_query` anchor ids) | yes |
| L2 session_graph Stage A, session-pinned | `BranchSessionGraphSummaryCandidates` | summary text | same as L1 | yes (per proof window, so healthy rows still backfill) |
| L3 agent_memory notes | `BranchAgentMemoryNotes` → `SearchMemoryNotes` | title / key | `source_refs` in the documented citation grammar `<stream_id>#<byte_offset>` → `SessionGraphTurnNodeID` | yes |
| L4 agent_memory source projections (episode + over-budget locator) | `BranchAgentMemoryNotes` → `SearchSourceMemoryProjections` | projection evidence text / metadata | projection opaque ref (`source_memory_projection_node.source_projection_ref`); `source-memory:<stream>:<rev>` | yes |
| L5 agent_memory pending projection locators + references-only directory | `branchPendingProjectionReference`, `SearchProjectionDirectory` | metadata-only locator | same as L4 | yes (same note-level gate) |
| L6 session_graph flag-off seeded subgraph | `BranchSessionGraphSubgraph` | **no** (content-free ids the caller seeded) | — | no: not a content lane (FM-12) |
| L7 skill catalog | `BranchSkillCatalog` | skill description | not backed by daily knowledge entries | no: out of scope (FM-13) |

## Gate semantics

For each candidate page of a lane, and before delivery:

1. Derive the candidate's backing keys from its in-process provenance only (L1–L5 above). The
   gate never derives a key from wire input.
2. In **one** read-only REPEATABLE READ snapshot T, find every `active` entry in the
   candidate's own memory scope whose **head** revision carries a source anchor equal to one of
   those keys.
3. For each such entry, reprove `Cl_T(entry@head)` with the production
   `knowledgeGraphSnapshot.stage` + `proveSources`. These are the same staging and
   whole-manifest proof that `/catsco/agent/knowledge/graph` uses.
4. Withhold the candidate if any backed entry's closure fails. The candidate disappears as
   honest absence: no reason, no title, no count, and no flag flip on the wire.

## Failure modes

| # | Failure mode | Guard | Proof (E2E assertion) |
|---|---|---|---|
| FM-1 | A readable sibling A of a **drifted** closure member B (`B corrects A`, B's turn rewritten) is re-injected by L1/L2/L3 | the gate reproves `Cl_T(A)`; B's drifted manifest fails `proveSources`, so the candidate is withheld | `corrects/drift`: ACT marker absent from the L1 pool, L2 pinned, L3 notes and HTTP, while present before the fault |
| FM-2 | Same as FM-1 when B's source is **withdrawn** (knowledge witness tombstone). The segment reproof does not see tombstones, so the turn stays "eligible" | same, via the tombstone check inside `proveSources` | `corrects/withdrawn` |
| FM-3 | Same as FM-1 when B's source turn is **missing** (deleted) | same, via the source-missing check | `corrects/missing` |
| FM-4 | A **requires** a cross-document prerequisite K and K is faulted; A's own row stays readable | `stage` follows outgoing `requires`, so K's revision joins the proof | `requires/{drift,withdrawn,missing}` |
| FM-5 | The faulted member's own derived rows (B's segment summary or note) still ship. Example: a drift that leaves `memory_event_sequence` and `line_digest` untouched is invisible to segment reproof (residual R1 of `reproof-and-longturn`) | B is backed by its own turn, and `Cl_T(B)` fails | CON marker absent for every fault class |
| FM-6 | **Over-filtering**: a healthy closure `Cfix corrects C`, or a candidate that backs no entry at all, gets dropped | per-entry verdicts; a candidate with no backed entry skips the proof entirely | `control` (CTRL markers) and `unrelated` (FREE markers) are delivered in every lane before and after the faults: 0 false drops |
| FM-7 | **Leaking the withheld closure** through Branch error text, warnings or counts | the store API returns only `[]bool`. The service drops rows without touching the `truncated` flag or the error. The HTTP status stays 200 | the HTTP body after the faults contains no ACT/CON marker, no B/K title or text, no `withheld`, `revision_drift`, `source_missing` or `source_withdrawn` |
| FM-8 | **Unbounded DB fan-out** from the page or the corpus | one transaction per gate call; one entry-match query per distinct scope; at most `MaxBranchClosureGateEntries`=64 closure proofs per call, each bounded by the graph limits; keys capped by `MaxBranchClosureGateKeys` | code review of `agent_knowledge_closure_gate.go`. Overflow fails closed (FM-9) |
| FM-9 | A budget overflow or an unprovable closure (node/edge/byte budget, stale anchor, missing revision) silently passes the candidate | anything except success, transport unavailability or context cancellation counts as **withheld**. More than 64 backed entries ⇒ every keyed candidate in that scope is withheld | code review; the same fail-closed rule the graph endpoint applies (a budget failure returns no content) |
| FM-10 | **Cycle loops**: `A corrects B corrects A`, or a requires cycle, loops the proof | `stage` deduplicates by pinned anchor (`queued`) and bounds the walk with `NodeBudget` | `cycle` scenario: a two-entry corrects cycle with one faulted member is withheld, and the request terminates |
| FM-11 | Snapshot skew: the gate and the closure proof read different moments | key match and every closure proof share one RR read-only transaction. A fault committed after the candidate read but before the gate is caught (the gate is the later snapshot) | design; the faults in the E2E land between "before" and "after" reads |
| FM-12 | Content-free L6 ids leak content | L6 emits only ids the caller already seeded, never text or title | out of scope; recorded |
| FM-13 | Skill descriptions back knowledge entries | skills are governed by adoption stages, not daily knowledge closures | out of scope; recorded |
| FM-14 | Breaking existing Branch / AgentKnowledge suites, or stores without a knowledge corpus (teststore) | the gate is an optional store seam; a store without it has no closures and passes through. Production `*store.MetadataStore` is asserted at compile time | `run.sh regress`: Branch + AgentKnowledge PG suites, plus `go test ./internal/service ./internal/runtime ./internal/httpapi` |
| FM-15 | Gate errors (DB unavailable) degrade into delivering ungated rows | a gate error fails the lane closed (the error propagates; no rows) | code review |
| FM-16 | Cross-scope confusion: entries of scope S1 gate candidates of scope S2, or a foreign principal's entries are consulted | every query is keyed by `(principal_id, memory_scope_id)` of the candidate's own server-resolved scope | code review |
| FM-17 | A removed or retired entry (no longer `active` at its head) still withholds or passes candidates | only `active` entries at the document head are considered. A removed entry is not disclosed by the graph endpoint either, so it imposes no closure | code review (the `status='active'` and head-revision join) |
| FM-18 | Rows with no scope attribution: an empty `memory_scope_id` either slips through or forces a false drop | a keyed candidate with no scope is withheld (fail closed). The references-only directory (L5) returns locators without a scope, so the service passes its server-resolved `AgentSubjectMemoryScopeID` explicitly | `TestBranchProjectionDiscoverySingleConnectionPG` (deviation D1 below) |

## Residuals (recorded, not fixed)

- **R1.** Whole-manifest granularity: one faulted source in a daily document withholds the
  closures of *all* entries in that document revision. This is the same boundary
  `/knowledge/graph` enforces. The Branch therefore also withholds candidates backed by sibling
  entries of that document. This is intended consistency, not a false drop.
- **R2.** Agent Memory notes carry only *untrusted* citations. Only the documented grammar
  `<stream_id>#<byte_offset>` and `source-memory:<stream>:<revision>` link a note to knowledge.
  A note that paraphrases a withheld closure without citing it cannot be detected without
  semantic matching, which this design refuses (Occam's razor: provenance, not similarity).
- **R3.** The gate uses the default graph *ceilings* (`knowledge.DefaultGraphLimits()` Max*),
  not a deployment's custom `SetGraphLimits`. A closure larger than the default ceiling is
  withheld (fail closed).
- **R4.** The L4 projection key path shares the matching code with L1–L3. It is not driven by
  its own E2E fixture here: writing a proven projection-anchored entry needs the full
  projection pipeline.

## Deviations found while implementing

- **D1 (FM-18).** The first gate draft treated directory locators as unattributable,
  because `SearchProjectionDirectory` fills no `MemoryScopeID`. It withheld them, which was a
  false drop. The existing `TestBranchProjectionDiscoverySingleConnectionPG` caught it. Fix: the
  directory branch passes its server-resolved scope to the gate. Unattributed rows on every
  other lane stay fail-closed.
- **D2 (FM-8, cost).** One closure walk plus one whole-manifest proof per backed entry cost
  about 8 ms per entry. The gate now stages the *union* of all backed closures in one
  multi-seed walk and proves it with one statement. This is sound: `Cl_T(e)` is a subset of the
  union, and manifest visibility is a per-revision conjunction. Only a failing union falls back
  to per-entry walks and one cached proof per distinct revision.
