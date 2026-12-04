# core: PledgeMem dependency-closure encoders and guards

[中文](README.zh-CN.md)

Go module `github.com/buildsense-ai/pledge-mem/core`. It has no third-party
dependencies (`go test ./...` runs offline). It has two packages:

- `knowledge/` is `internal/knowledge` at revision `606bd87` of the authors' internal repository.
  The edits are the Go import path and the project name in a few output strings (the OKF renderer
  and feedback references). Neither reaches a closure context: `reproduce/selfcheck.py` rebuilds
  every context of the paper byte for byte.
- `guard/` holds the tool-boundary guards of Tables 1–2, written for this repository (below).

## What the paper uses (`knowledge/`)

| file | role in the paper |
|---|---|
| `graph.go` | `memory-graph/1` closure contract and limits: what a typed dependency closure is and how large it may get. |
| `graph_delivery.go` | `EncodeGraphDeliveryView` delivers a closure atomically or not at all (fail-closed). `MergeWithheld` and `DeriveWitnessLineage` build the `withheld-reasons/1` and `witness-lineage/1` sections. |
| `applicability.go` | `EncodeApplicabilityCompact` (`applicability/2`) is the prompt view used by every `closure_*` arm. `EncodeApplicabilityInterned` is the `applicability/3` per-closure interning variant. |
| `withheld.go` | Closed reason codes for a fail-closed read. They carry no content, only the reason, the evidence the caller needs, and identifiers. |
| `corrects_gate.go` | `EvaluateCorrectsGate`, the deterministic declared-supersession gate on authored `corrects` edges (App. B.4, `corrects-gate-v1`). |
| `validate.go`, `types.go`, `ids.go`, `daykey.go`, `okf*.go`, `vocab/` | Document, link, and anchor validation. Typed link vocabulary (`requires`, `corrects`, `supplements`, `derived_from`, …). |

The remaining files (`delivery.go`, `feedback.go`, `session_*.go`, `source*.go`, `skill_source.go`,
`runtime_observation.go`, …) are other contracts in the same package. They are kept so that the
package stays the revision the experiments ran.

## Guards (`guard/`, `cmd/pledge-guard/`)

`guard` implements the deterministic checks the paper runs before a write call executes:
`Window` (`g_any`), `Record` (`g_local`), `Dependency` (`g_dep`, over gold or LLM-authored
edges), and `Task` ($W^*_T$, blocking writes prescribed by any record in the union of failing
closures), under whole-plan or step-by-step checking and three attribution modes: `Lexical`
(token match on tool + identity arguments), `Cited` (cite-to-act), and `Hybrid`
(`Lexical ∪ Cited` plus mandatory verified citations outside $W^*_T$ on `Destructive` calls,
matching `SmashFormal/Optimizations.lean`). `reproduce/guard_parity.py` and
`formal/verify_guard_parity.py` drive `cmd/pledge-guard` across all 3,240 archived block-S checks.

Not in this module: the PostgreSQL closure read, search and closure-aware gate. The internal service runs
them; [`pgstore/`](../pgstore/) is a standalone reference implementation, and the
archived end-to-end report of the internal service is in `artifacts/arch-hardening/closure-aware-branch/`.

## Encoder revisions

The experiments used two revisions of this package (v13 `FAILURE-MODES.md`, deviation D1).
The two differ in output only through `lineageKey`: revision `1735038` bound session coordinates into the
witness identity.

| revision | used for |
|---|---|
| `606bd87`, this module | v10 growth, v11 revision-form, v13 block R |
| `d8613e7` | v8, v9, edge authoring, v12, v13 block S (source invalidation, Tables 1–2) |

`artifacts/encoders/knowledge-606bd87-to-d8613e7.patch` restores `d8613e7` exactly.
`reproduce/selfcheck.py` builds both revisions and reproduces every registered closure context.

## Build and test

```bash
cd core
go vet ./...
go test ./...
```

For a worked caller, see `artifacts/icml-abc/action-bench/graphhelper/main.go`. It builds day
documents for AgentAction-Bench scenarios and runs them through `EncodeGraphDeliveryView`,
`MergeWithheld`, and `DeriveWitnessLineage`.
