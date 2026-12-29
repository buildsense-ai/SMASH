# core

[中文](README.zh-CN.md)

Zero-dependency Go kernel for **SMASH** dependency-closure encoding (`applicability/2`), turn-atomic log paging (`ReadReceipt`), and deterministic tool-boundary write guards (`pledge-guard`).

## Usage & Tests

Requires **Go ≥ 1.25** (`0` third-party dependencies; runs completely offline):

```bash
cd core
go vet ./...
go test ./...

# Evaluate a JSONL write-guard request on stdin
echo '{"kind":"task","tools":{"restore_snapshot":"write"},"ident_args":["cluster"],"store":{"records":[{"id":"e1","text":"restore_snapshot db1","valid":false}]},"calls":[{"tool":"restore_snapshot","args":{"cluster":"db1"}}]}' | go run ./cmd/pledge-guard
```

For a complete Go caller building daily documents and running `EncodeGraphDeliveryView`, `MergeWithheld`, and `DeriveWitnessLineage`, see [`../artifacts/icml-abc/action-bench/graphhelper/main.go`](../artifacts/icml-abc/action-bench/graphhelper/main.go).

## Package API

### 1. `knowledge/` — Dependency Closures, Receipts & Anchor Validation

| File | Contract & Role in SMASH |
|---|---|
| `graph.go` | `memory-graph/1` typed dependency-closure contract ($`\mathrm{Cl}_T(S)`$) and node/edge/byte budget caps (§2.2 Def. 3, §3.3 Invariant 1). |
| `graph_delivery.go` | `EncodeGraphDeliveryView`: all-or-nothing closure delivery (fail-closed on any budget or provenance fault). `MergeWithheld` and `DeriveWitnessLineage` emit `withheld-reasons/1` and `witness-lineage/1`. |
| `applicability.go` | `EncodeApplicabilityCompact` (`applicability/2`): lossless tuple-interned prompt serialization (§3.3, Fig. 5b); `EncodeApplicabilityInterned` (`applicability/3`) adds per-closure interning. |
| `withheld.go` | Leak-free closed reason codes for withheld closures (identifiers and reason codes only, zero payload text). |
| `read_receipt.go` | `PageTurns`, `RenderReadPage`, `VerifyReadReceipt`: turn-atomic $\mathcal{M}_0$ paging (§3.2) with zero unmarked mid-turn cuts and SHA-256-bound resume cursors. |
| `closure_receipt.go` | `ClosureReceipt`: typed per-seed closure packing accounting (`admitted`, `dropped_budget`, `withheld`, `top5_dropped`; §3.3). |
| `corrects_gate.go` | `EvaluateCorrectsGate`: deterministic declared-supersession verifier on authored `corrects` links (§4.1 footnote). |
| `discriminative.go` | `DiffCallVisibility`, `BuildContrastiveLearningDraft`, `CompactSupplementCluster`, `SelectInlineEntries`, `ClassifyFeedbackAttribution`, `EvenSplitHopCaps`, `BuildCoverageReceipt`, `BuildConjunctiveCoverageReceipt`, `BuildPagedSearchReceipt`, `VerifyPagedSearchCursor`, `SelectContextRoute`, `ShouldReverifyPreChangepoint`, `VerifyPostChangepointSupport`, `VerifyPostChangepointSupportAt`, `ValidateAnchoredObservation`, `ValidateReadOnlyClosureSQL`, `FilterVisibleObservations`: sibling-isolated visibility diffs, `Offered`-closed `draft` contrastive rules, conflict-safe anchor-preserving `Superseded + MergedInto` supplement compaction, `FeedbackEvent` interference-vs-recall attribution, diagnostic Step-0 coverage telemetry, match-set-intersected `ReadExcerpt`-vs-`ReadVerbatim` paged search receipts (`paged-search-receipt/1`) with missing-batch tracking and SHA-256-bound cursors, §6 context-passthrough routing with decision-turn-cutoff and SHA-256 digest-verified environment-witness post-changepoint verification, closure-safe read-only SQL view validation, strict `environment`/`tool_result` `session_result`-anchored structured observations, and 16 KiB Step-0 inline packing. |
| `validate.go`, `types.go`, `ids.go`, `daykey.go`, `okf*.go`, `vocab/` | Document, link, and byte-anchor validation; typed link vocabulary (`requires`, `corrects`, `supplements`, `continues`, `related`). |

### 2. `guard/` & `cmd/pledge-guard/` — Tool-Boundary Guards & Notice Fence

`guard/` implements the deterministic pre-write checks evaluated in SMASH §3.3, §4.4 (Table 6), and Appendix A (Table 8):

- **Guard scopes:** `Window` (`g_any`), `Record` (`g_local`), call-scoped `Dependency` (`g_dep`), and order-independent task-scoped **`Task`** ($W^*_T$, blocking any mutating call whose supporting records intersect the union of failing closures), under whole-plan or step-by-step execution.
- **Attribution modes:** `Lexical` (Unicode-boundary match on tool + identity arguments), `Cited` (cite-to-act), and `Hybrid` (`Lexical ∪ Cited` + mandatory healthy citation outside $W^*_T$ on `Destructive` calls, matching [`../formal/SmashFormal/Optimizations.lean`](../formal/SmashFormal/Optimizations.lean)).
- **Entity-scoped notice fence (`guard/entity.go`):** Alias-aware fence without any `"*"` wildcard catch-all—restricts only the registered write tools named in a withhold notice and blocks calls matching canonical entity aliases or unresolved identifier slots (`P0–P5` perturbation suite in [`../experiments/guard-perturbation/`](../experiments/guard-perturbation/README.md)).

[`../reproduce/guard_parity.py`](../reproduce/guard_parity.py) and [`../formal/verify_guard_parity.py`](../formal/verify_guard_parity.py) verify `cmd/pledge-guard` across all `3,240 / 3,240` archived evaluations with `0` mismatches. PostgreSQL storage and cross-track disclosure gating ($W^{\uparrow}_T$) live in [`../pgstore/`](../pgstore/README.md).

## Provenance & Archived Encoder Revisions

> [!NOTE]
> Go module path `github.com/buildsense-ai/pledge-mem/core` and auxiliary contract files in `knowledge/` (`delivery.go`, `feedback.go`, `session_*.go`, `source*.go`, `skill_source.go`, `runtime_observation.go`) are preserved at internal revision `606bd87` so [`../reproduce/selfcheck.py`](../reproduce/selfcheck.py) matches [`../PROVENANCE.json`](../PROVENANCE.json) and rebuilds every archived closure context byte for byte.

| Revision | Archived `SMASH-Conformance` (`AgentAction-Bench`) Suites |
|---|---|
| `606bd87` (this directory) | `v10` growth, `v11` revision-form, `v13` block R |
| `d8613e7` ([patch](../artifacts/encoders/knowledge-606bd87-to-d8613e7.patch)) | `v8`, `v9`, edge authoring, `v12`, `v13` block S (§4.4 Table 6; differs only in `lineageKey` session binding) |
