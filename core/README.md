# core: dependency-closure encoders

[中文](README.zh-CN.md)

Go module `github.com/buildsense-ai/dependency-closure-memory/core`. It has no third-party
dependencies (`go test ./...` runs offline). The package is catslog `internal/knowledge` at
`606bd87`. The only edit is the Go import path, so every other byte is identical to the encoder
that produced the paper's block R contexts.

## What the paper uses

| file | role in the paper |
|---|---|
| `graph.go` | `memory-graph/1` closure contract and limits: what a typed dependency closure is and how large it may get. |
| `graph_delivery.go` | `EncodeGraphDeliveryView` delivers a closure atomically or not at all (fail-closed). `MergeWithheld` and `DeriveWitnessLineage` build the `withheld-reasons/1` and `witness-lineage/1` sections. |
| `applicability.go` | `EncodeApplicabilityCompact` (`applicability/2`) is the prompt view used by every `closure_*` arm. `EncodeApplicabilityInterned` is the `applicability/3` per-closure interning variant. |
| `withheld.go` | Closed reason codes for a fail-closed read. They carry no content, only the reason, the evidence the caller needs, and identifiers. |
| `corrects_gate.go` | `EvaluateCorrectsGate`, the deterministic declared-supersession gate on authored `corrects` edges (App. B.4, `corrects-gate-v1`). |
| `validate.go`, `types.go`, `ids.go`, `daykey.go`, `okf*.go`, `vocab/` | Document, link, and anchor validation. Typed link vocabulary (`requires`, `corrects`, `supplements`, `derived_from`, …). |

The remaining files (`delivery.go`, `feedback.go`, `session_*.go`, `source*.go`, `skill_source.go`,
`runtime_observation.go`, …) are other CatsLog contracts in the same package. They are kept so that
the package stays byte-identical to the revision the experiments ran.

Not in this module:

- The **dependency-aware action guards** (`g_local`, `g_any`, `g_dep`, Tables 1–2) are
  deterministic plan-level checks in the benchmark harness:
  `reproduction/icml-abc/action-bench-v13-unified/unified.py` (`guard_blocks`, `run_guard`).
- The **production integration**, i.e. the PostgreSQL-backed closure gate on CatsLog's
  Agent Knowledge read path (`internal/store/agent_knowledge_graph*.go`,
  `agent_knowledge_closure_gate.go`, `internal/service/branch_closure_gate.go`), lives in catslog.
  It needs the full service and database. Its archived E2E report is in
  `reproduction/arch-hardening/closure-aware-branch/`.

## Encoder revisions

The experiments used two revisions of this package (v13 `FAILURE-MODES.md`, deviation D1).
The two differ in output only through `lineageKey`: catslog `1735038` bound session coordinates into the
witness identity.

| revision | used for |
|---|---|
| `606bd87`, this module | v10 growth, v11 revision-form, v13 block R |
| `d8613e7` | v8, v9, edge authoring, v12, v13 block S (source invalidation, Tables 1–2) |

`reproduction/encoders/knowledge-606bd87-to-d8613e7.patch` restores `d8613e7` exactly.
`reproduction/selfcheck.py` builds both revisions and reproduces every registered closure context.

## Build and test

```bash
cd core
go vet ./...
go test ./...
```

For a worked caller, see `reproduction/icml-abc/action-bench/graphhelper/main.go`. It builds day
documents for AgentAction-Bench scenarios and runs them through `EncodeGraphDeliveryView`,
`MergeWithheld`, and `DeriveWitnessLineage`.
