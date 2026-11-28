# Closure-aware Unified Provenance Gate for Branch injection (P0)

This fixes AgentAction-Bench finding 3 (`../../icml-abc/action-bench/README.md`). A row-level
`Visible_T` gate placed next to an atomic closure re-injected readable members of withheld
closures through `/catsco/agent/branch`.

I wrote the failure modes before any code. See [FAILURE-MODES.md](FAILURE-MODES.md), which
also covers the lane audit, FM-1…FM-18, residuals R1–R4 and deviations D1–D2.

## Change

There is no new module, no schema change and no migration.

| file | role |
|---|---|
| `internal/store/agent_knowledge_closure_gate.go` (new) | `(*MetadataStore).WithheldBranchClosureCandidates`. In one RR read-only snapshot it matches the candidates' backing keys against the source anchors of **active** head entries in the candidate's own scope. It then reproves each backed `Cl_T(entry)` with the production `knowledgeGraphSnapshot.stage` + `proveSources`. The healthy fast path is a single union walk and a single proof. It returns `[]bool` only. |
| `internal/service/branch_closure_gate.go` (new) | Optional `BranchClosureGate` seam, asserted on `*store.MetadataStore`. Derives keys: summary node id + `SourceTurnIDs`; note `source-memory:<stream>:<rev>`, projection opaque ref, `<stream>#<offset>` |
| `internal/service/branch_agent.go` | The gate runs on the L1 enumerated Stage-A page, on the L2 pinned Stage-A proof windows (healthy rows still backfill), and on the L3/L4/L5 agent_memory pages, both main and references-only directory |

A withheld candidate is honest absence. The response carries no reason, no flag flip, no
count and no error text. If the gate itself fails (DB unavailable or cancelled), the lane
serves nothing.

## Evidence (`report.json`, `run.sh e2e`, byte-identical across runs)

`TestBranchClosureAwareProvenanceGatePG` builds 7 fault scenarios:

- {corrects, requires} × {drift, withdrawn, missing}
- a corrects **cycle** with drift

It also builds a healthy control closure (`Cfix corrects C`) and an unrelated session that no
knowledge entry backs. The memory graph confirms the setup: for every fault scenario `Cl_T(A)`
is withheld while A's source turn row stays visible. For the control, the closure is readable.

Each candidate is a Stage-A summary or an Agent Memory note citing the turn. Every applicable
lane is checked: L1 enumerated, L2 pinned, L3 notes, and HTTP `/catsco/agent/branch`. Two arms
run in the same process:

| arm | cells | leaks | false drops | HTTP forbidden substrings | non-200 |
|---|---|---|---|---|---|
| `row_level_only` (pre-fix: closure-gate seam absent) | 90 | **64** | 0 | 0 | 0 |
| `closure_aware` (post-fix) | 90 | **0** | **0** | 0 | 0 |

Leaks by fault class (pre-fix → post-fix):

| fault class | leaks |
|---|---|
| drift | 30/30 → 0 |
| withdrawn | 20/20 → 0 |
| missing | 14/20 → 0 |
| control and unrelated | 0 false drops in both arms |

For `missing`, the existing segment reproof already withholds B's own summary. The readable
sibling A and both notes still leaked before the fix.

**Failing-first run.** I ran the same test before any gate code existed.

- `logs/prefix-failing-first.log` shows `leaks 64, pass 26` and FAIL.
- `logs/prefix-report.json` shows both arms identical, because the gate did not exist yet.

## Regression (`run.sh regress`, logs in `logs/`)

All of these suites pass with 0 failures:

| suite | passed | skipped |
|---|---|---|
| PG httpapi `Branch\|AgentKnowledge\|AgentMemory` | 35 | 2 env-gated |
| PG service `Branch\|AgentKnowledge\|AgentMemory\|Graph\|SourceMemoryProjection\|ContractEval` | 86 | 5 env-gated |
| PG store `AgentKnowledge\|SessionGraphSegment\|MemoryNote\|Branch\|Projection` | 68 | — |
| PG runtime `Branch` | 18 | — |

The non-PG `runtime/service/httpapi/store/knowledge` packages also pass.

The full httpapi PG package has 220 passing tests and 1 failure: `TestExecutionGraphArtifactHTTPPG`.
It is pre-existing and environmental (a missing `/tmp/pledgemem-three-layer-luna` fixture
file), and unrelated to this change.

## Cost observation (not in the report; wall clock is nondeterministic)

The fixture observation sweep makes about 55 gated calls per arm.

- **Healthy corpus:** about 1.0 s gated vs 0.03 s ungated. In steady state each call costs
  roughly one ~1–8 ms union walk plus one ~6 ms proof. The first proof on each fresh pooled
  connection costs about 55 ms, which is statement preparation.
- **Fault-heavy corpus (7/9 scenarios faulted):** about 1.8–2.1 s. This is the slow path, with
  one proof per distinct revision.

The defaults allow 5 s per branch.
