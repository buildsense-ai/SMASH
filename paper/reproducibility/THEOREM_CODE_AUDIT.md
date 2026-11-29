# Formal-to-Code Guarantee Audit (`PledgeMem` v9)

This audit maps every formal statement in the paper (**Definition 1**, **Proposition 1**, **Algorithm 1**, **Invariant 1**, and **Invariant 2(a, b, c)** — explicitly named *Invariants* in v9 to accurately reflect executable storage contracts rather than abstract theorems) directly to the production Go implementation and its executable PostgreSQL verification suites. Every boundary, precondition, and residual caveat is recorded explicitly to eliminate over-claiming.

---

## 0. Where these statements live in this repository

The code locations below (`internal/store/…`, `internal/service/…`, `internal/httpapi/…`) are in
the authors' internal service, which is not public. This repository carries an independent
reference implementation of the storage guarantees in [`pgstore/`](../../pgstore/) and the
encoder and tool-boundary guards in [`core/`](../../core/). They check the same statements on
their own fixtures, not the internal service's exact counts.

| Formal statement | In this repository | Checked by |
| :--- | :--- | :--- |
| **Proposition 1** (transitive reduction, $O(1)$ bracketing) | Not included: the session execution graph belongs to the internal service. | — |
| **Definition 1 & Algorithm 1** (closure $\Cl_T(S)$) | `pgstore/closure.go` `ReadClosure`, in one read-only `REPEATABLE READ` transaction, ending in one SQL statement that re-proves the union of manifests | `pgstore` tests, `cmd/pgstore-eval` |
| **Invariant 1(a, b)** (all or nothing; multi-seed partial withholding) | `pgstore/closure.go` `ReadClosure`, `ReadDelivery`; the delivered encoding is `core/knowledge` (`EncodeGraphDeliveryView`, `MergeWithheld`) | `pgstore` tests; `reproduce/selfcheck.py` rebuilds every closure context of the paper byte for byte |
| **Invariant 2(a)** (snapshot provenance, depth bound 16) | `pgstore/schema.sql` `pm_projection_reason`, `pm_revision_reason` | `pgstore` tests |
| **Invariant 2(b)** (`Visible_T` before `LIMIT`) | `pgstore/search.go` `Search` (filter-after-limit mode as the ablation) | `cmd/pgstore-eval` leak fixture |
| **Invariant 2(c)** (closure-aware gate, $W^*_T$) | `pgstore/gate.go` `Gate` (row-level mode as the ablation) | `cmd/pgstore-eval` leak fixture (14 → 0 leaks over 34 cells) |
| Tool-boundary guards of Tables 1–2 and the task-scoped guard of §3.3 | `core/guard` (`Check` finds the blocked calls; `Evaluate` summarizes them for whole-plan and step-by-step execution; kind `Task` checks against $W^*_T$) | `reproduce/guard_parity.py` against the archived harness |

The rest of this audit is kept as written against the internal service.

---

## 1. Summary Verdict

| Formal Statement | Code Location | Status | Explicit Scope / Caveat Verified |
| :--- | :--- | :---: | :--- |
| **Proposition 1** (Closed-form transitive reduction & $O(1)$ bracketing) | `internal/store/session_graph_rich.go` | **MATCH (tightened)** | Lexicographic order updated in paper from `(row, k)` to `(row, l, k)` matching lines 476–489; applies to $1 \le Q \le 2048$, $A \le 4096$, $\le 64$ calls/query (larger sessions return `ErrSessionGraphRichOverbound`); ignores compaction; proof indexes $q_0,\dots,q_{Q-1}$ and $S_i$ explicitly. |
| **Definition 1 & Algorithm 1** (Required-disclosure closure $\Cl_T(S)$) | `internal/store/agent_knowledge_graph.go`, `internal/store/agent_knowledge_graph_proof.go` | **MATCH** | Single read-only `REPEATABLE READ` tx; deduplication at enqueue; outgoing `requires`, in-revision bidirectional `supplements`/`corrects`, and current-head incoming backlinks via materialized `heads` CTE; single-statement union manifest SQL proof. |
| **Invariant 1(a, b)** (All-or-nothing condition preservation) | `internal/store/agent_knowledge_graph.go`, `internal/store/agent_knowledge_graph_delivery.go` | **MATCH (tightened)** | Default `ReadGraph` returns 0 partial nodes on every failure path (abstract budget-exceeded rejection maps to `ErrGraphBudget` in Go). Under opt-in multi-seed `partial_withheld` (`ReadGraphDelivery`), any faulted closure is still discarded whole (0 partial nodes of any faulted closure), and any budget overflow fails the whole request closed. |
| **Invariant 2(a)** (Snapshot provenance soundness & anti-drift) | `internal/store/agent_knowledge_document_visibility.go`, `internal/store/agent_knowledge_learning_node_visibility.go`, `internal/store/agent_knowledge_graph_proof.go` | **MATCH (tightened)** | Depth bound `16` enforced (`w.depth < 16`, nonterminals at `depth >= 16` rejected); abstract stale/withheld rejection maps to `ErrStale` / `WithheldError` (unwrapping to `ErrStale`) in Go and discloses reasons only after re-verifying active scope; budget guards may abort staging before SQL proof executes; legacy items without raw pins bind disclosed UTF-8 byte windows. |
| **Invariant 2(b)** (Paginated search non-leakage) | `internal/store/agent_knowledge_documents.go` | **MATCH** | `visible_revisions` CTE evaluates `agentKnowledgeDocumentSourcesVisibleSQL` strictly before ranking, MAC-authenticated cursor filtering, and `LIMIT`; withheld-reason disclosure on search suppresses withdrawn/privacy-sensitive reasons silently (`lines 940–956`). |
| **Invariant 2(c)** (Cross-track closure-aware Branch inheritance) | `internal/store/agent_knowledge_closure_gate.go`, `internal/service/branch_closure_gate.go`, `internal/service/branch_agent.go` | **MATCH (tightened)** | Exact set $W^*_{T_{\text{gate}}}(\sigma)$ over active head entries $\mathcal{A}_{T_{\text{gate}}}(\sigma, c)$ backed by server-derived keys $K(c)$ across content-shipping lanes L1–L5; single `REPEATABLE READ` gate snapshot $T_{\text{gate}}$; fail-closed on `ErrGraphBudget`, empty scope, or gate caps (`>4096` keys / `>64` backed entries / `>512` candidates); zero false drops on healthy closures **within gate caps** (modulo document-revision manifest granularity). |

---

## 2. Clause-by-Clause Code Audit

### 2.1 Proposition 1 — `SessionGraphRichProjection`
- **Implementation**: `internal/store/session_graph_rich.go`
  - Vertex & edge closed-form assertion (`lines 443–446`): `len(expansion.nodes) != queryCount+toolCalls+1 || len(expansion.edges) != 2*toolCalls+expansion.callFree` returns `ErrSessionGraphRichCorrupt`.
  - $O(1)$ lower bound `DependsOn` (`lines 453–455, 464–474`): compares `dependency.row < dependent.row || (dependency.row == dependent.row && dependency.level == 0 && dependent.level == 1)`.
  - $O(1)$ upper bound `ExecutedBefore` (`lines 460–462, 476–489`): lexicographic comparison on `(row, level, ordinal)` — paper updated to $(\text{row}, \ell, k)$ for exact parity.
- **Explicit Bounds & Caveats**:
  - `MaxSessionGraphRichQueries = 2048`, `MaxSessionGraphRichToolCallsPerQuery = 64`, `MaxSessionGraphRichToolCalls = 4096`, `MaxSessionGraphRichCanonicalBytes = 256 KiB` (`lines 38–44`). Sessions exceeding caps return typed `ErrSessionGraphRichOverbound` (never silently truncated).
  - Requires canonical non-empty ReAct turn sequence (`CanonicalTurnCount >= 1 && CanonicalTurnCount == len(Turns)`, `line 213`) without compaction.

### 2.2 Definition 1, Algorithm 1, & Invariant 1 — Atomic Closure
- **Implementation**: `internal/store/agent_knowledge_graph.go` (`ReadGraph`, `stage`, `incoming`) and `internal/store/agent_knowledge_graph_proof.go` (`proveSources`)
  - **Line 1** (scope + RR tx): `resolveAgentKnowledgeScope` (`line 54`) + `BeginTx(Isolation: sql.LevelRepeatableRead, ReadOnly: true)` (`line 58`).
  - **Line 2** (seed enqueue & $B_V$): `enqueue` (`lines 239–252`) deduplicates by pinned `Anchor` in `queued` map and enforces `len(queue) >= q.NodeBudget -> ErrGraphNodes` (wraps `ErrGraphBudget`).
  - **Line 4** (live head identity & status): `entryHead` (`lines 104–126, 320–328`) queries `agent_knowledge_entries`; missing head identity returns `WithheldError{Reason: WithheldEntryRemoved}` (unwraps to `ErrStale`).
  - **Line 5** (outgoing `requires` + incident `supplements`/`corrects`): `lines 339–348` pin local endpoints via `pinGraphAnchor` and stage distinct edges via `addEdge` (`lines 253–282`).
  - **Line 6** (current-head incoming backlinks): `incoming` (`lines 397–445`) runs materialized `heads` CTE filtering `l.kind IN ('corrects','supplements')` joined to `d.head_revision`, preserving exact pinned target revision without silent rebinding.
  - **Line 8–9** (budgets): `EdgeBudget -> ErrGraphEdges`, `DocumentByteBudget -> ErrGraphDocumentBytes`, incremental `payloadBytes` and final `json.Marshal(out)` against `ByteBudget -> ErrGraphEncodedBytes` (all wrap `ErrGraphBudget`).
  - **Line 10** (union manifest SQL proof): `proveSources` (`agent_knowledge_graph_proof.go:33–67`) checks `(SELECT count(*) FROM graph_revisions)=? AND agentKnowledgeDocumentSourcesVisibleSQL(...)` over the distinct union of staged manifests in one SQL statement.
  - **Line 11** (re-verify active binding & commit): `resolveAgentKnowledgeScope` (`lines 75–77`) + `tx.Commit()` (`line 78`).
- **Opt-In `partial_withheld` Boundary (`internal/store/agent_knowledge_graph_delivery.go`)**:
  - When `opts.Enabled() == false` (default), `ReadGraphDelivery` delegates verbatim to `ReadGraph` (`lines 20–23`).
  - When `opts.PartialWithheld == true`, `readPartialGraph` (`lines 96–170`) isolates multi-seed requests per seed: any seed whose closure fails staleness/missing proof is placed in `WithheldSeeds` and its closure is **discarded whole** (zero partial nodes of any faulted closure are ever returned); budget exhaustion (`ErrGraphBudget`) or unavailability fails the entire request closed (`lines 137–140, 162`).

### 2.3 Invariant 2(a, b) — Shared `Visible_T` Predicate & Paginated Search
- **Implementation**: `internal/store/agent_knowledge_document_visibility.go`, `internal/store/agent_knowledge_entry_lineage.go`, `internal/store/agent_knowledge_learning_node_visibility.go`, `internal/store/agent_knowledge_documents.go`
  - Shared predicate `agentKnowledgeDocumentSourcesVisibleSQL` (`agent_knowledge_document_visibility.go:133–142`) is invoked uniformly by `graph` (`agent_knowledge_graph_proof.go:34`), `read` (`agent_knowledge_documents.go:371,383,477,563`), and pre-`LIMIT` `search` (`agent_knowledge_documents.go:969`).
  - Raw digest pins (`revision_pin` / `marker_pin`) check `sha256(projection::text)` (`lines 58–62`); legacy items lacking raw pins check disclosed UTF-8 byte-window `content_hash` (`lines 63–66`).
  - Recursive ancestor visibility (`agent_knowledge_learning_node_visibility.go:196–247`) expands strictly while `w.depth < 16` and rejects any nonterminal (`knowledge_entry`, `learning_node`, `source_memory_projection_node`) still requiring expansion at `l.depth >= 16`.
  - Paginated search (`agentKnowledgeSearchSQL`, `agent_knowledge_documents.go:962–979`) materializes `visible_revisions` strictly prior to ranking, MAC-authenticated keyset cursor filtering, and `LIMIT`.
- **Recorded Residuals (Honest Contract Boundary)**:
  - Raw SQL mutating `conversation_turns.projection` out-of-band without modifying `line_digest` or `memory_event_sequence` remains outside the storage contract (stated explicitly in §7 Limitations).
  - Budget guards run during staging prior to SQL proof, so an over-budget faulted closure may return `ErrGraphBudget` rather than `ErrStale` (stated explicitly in Appendix A.3).

### 2.4 Invariant 2(c) — Closure-Aware Unified Provenance Gate on Branch
- **Implementation**: `internal/store/agent_knowledge_closure_gate.go`, `internal/service/branch_closure_gate.go`, `internal/service/branch_agent.go`
  - **Covered content-shipping lanes**: L1 (`BranchSessionGraphSummaryCandidatesByScope`), L2 (`BranchSessionGraphSummaryCandidates`), L3 (`SearchMemoryNotes`), L4 (`SearchSourceMemoryProjections`), L5 (`branchPendingProjectionReference` & `SearchProjectionDirectory` with explicit server-resolved `MemoryScopeID`).
  - **Out-of-scope lanes (explicitly audited in `FAILURE-MODES.md`)**: L6 (`BranchSessionGraphSubgraph`, returns only caller-seeded content-free IDs) and L7 (`BranchSkillCatalog`, governed by skill adoption lifecycle rather than daily Diary closures).
  - **Gate snapshot & exact set**: Inside one read-only `REPEATABLE READ` transaction $T_{\text{gate}}$ (`agent_knowledge_closure_gate.go:143`), `branchClosureEntriesSQL` (`lines 85–98`) resolves all `active` head entries $\mathcal{A}_{T_{\text{gate}}}(\sigma, c)$ citing any server-derived key $k \in K(c)$, then stages & reproves $\Cl_{T_{\text{gate}}}(\{e\})$ via the production `knowledgeGraphSnapshot.stage` + `proveSources` engine (`lines 225–266, 286–349`).
  - **Fail-closed ceilings**:
    - `MaxBranchClosureGateCandidates = 512` (returns error → caller serves zero rows, `line 119`).
    - `MaxBranchClosureGateKeys = 4096` and `MaxBranchClosureGateEntries = 64` per scope (`withholdAll()`, `lines 177, 216`).
    - Empty `MemoryScopeID` on keyed candidate → withheld (`line 130`).
    - Any staging/reproof failure (`ErrStale`, `ErrNotFound`, `ErrGraphBudget`) → withheld (`lines 322, 353–361`); `ErrUnavailable` / context cancellation → error returning zero rows (`lines 355–359`).
    - Uses `knowledge.DefaultGraphLimits()` ceilings (`line 148`).
  - **Zero false drops boundary**: Fast path proves the multi-seed union $\bigcup_e \Cl_{T_{\text{gate}}}(\{e\})$ in one pass; union failure falls back to per-entry isolation (`lines 243–266`). Healthy closures within gate caps suffer **0 false drops** (verified on 90/90 PostgreSQL HTTP E2E cells), modulo whole-document-revision manifest granularity (one faulted source in a daily document withholds all entries sharing that document revision — matching `/knowledge/graph`).
  - **Verified E2E**: `TestBranchClosureAwareProvenanceGatePG` (`internal/httpapi/branch_closure_aware_pg_test.go`), repeatable report `acceptance-artifacts/arch-hardening/closure-aware-branch/report.json` (`row_level_only`: 64/90 leaks → `closure_aware`: 0/90 leaks, 0 false drops, 0 HTTP forbidden substrings, 0 non-200).
