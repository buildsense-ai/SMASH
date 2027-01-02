# pgstore

[中文](README.zh-CN.md)

Standalone **PostgreSQL** reference store for **SMASH** (§§2.2, 3.2–3.3, 4.4–4.5, and [`../paper/reproducibility/THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md); PostgreSQL ≥ 14, benchmarked on 16.15 in [`eval_report.json`](eval_report.json)), implementing append-only byte-anchored provenance ($\mathrm{Visible}_T$), session execution hypergraph backtracking ($\mathcal{E}$), all-or-nothing dependency closures ($`\mathrm{Cl}_T(S)`$), closure-aware cross-track & count gating ($`W^{\uparrow}_T`$), and zero-embedding full-text search (`SearchFTS`).

## Run & Test

Requires **Go ≥ 1.25** (sole dependency: [`pgx`](https://github.com/jackc/pgx)) and **PostgreSQL ≥ 14** (tested on 16.15 and 17). Either place `initdb` and `pg_ctl` on `PATH` (e.g., `brew install postgresql@17`, which spins up and tears down a temporary local cluster on `127.0.0.1`) or set `PGSTORE_DSN` to a database where your role may create schemas:

```bash
cd pgstore
go vet ./...
PGSTORE_REQUIRE_PG=1 go test ./...          # integration tests (skipped without PostgreSQL unless PGSTORE_REQUIRE_PG=1)
go run ./cmd/pgstore-eval -out eval_report.json
```

`pgstore-eval` exits non-zero if any storage guarantee fails; counts are deterministic while latencies depend on hardware.

## Storage Guarantees & Code Map

> [!NOTE]
> **Schema-to-manuscript notation:** In `schema.sql`, raw append-only sources and SHA-256 byte-window projections (`pm_source` / `pm_projection`, labeled `E → M` in SQL comments) instantiate the manuscript's **raw session log & source anchors $\mathcal{M}_0$** (§2.2 Def. 1); `pm_hg_*` tables instantiate the **intra-session execution hypergraph $\mathcal{E}$** (§2.2 Def. 2); and `pm_document` / `pm_entry` / `pm_link` instantiate the **cross-session dependency graph $\mathcal{D}$** and disclosure gate $W^{\uparrow}_T$ (§2.2 Def. 3, §3.3). Exact source-line anchors cited in [`THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md) correspond to the frozen [`arxiv-2612.38062v1`](https://github.com/buildsense-ai/SMASH/releases/tag/arxiv-2612.38062v1) release tag.

| SMASH Manuscript Contract | PostgreSQL / Go Implementation |
|---|---|
| **Append-only $\mathcal{M}_0$ & $\mathcal{D}$ store** (§2.2 Def. 1 & 3) | `schema.sql`: raw sources may drift or be withdrawn; projections pin exact byte spans by SHA-256; revisions, entries, links, and manifests reject `UPDATE`/`DELETE` via triggers. |
| **Execution hypergraph $\mathcal{E}$ & `Backtrace` / `BacktraceFromEntry`** (§2.2 Def. 2, §3.2, Fig. 1a) | `hypergraph.go` (`PutArtifact` with optional `ProjectionID`, `AppendHyperedge`, `AppendCheckpoint`, `Backtrace`, `BacktraceFromEntry`) + `pm_hg_*` tables: multi-way hyperedges $`\mathrm{Vis}(m) \to \mathrm{Out}(m)`$, paired $`F_{\mathcal{E}}`$ edges, SHA-256 compaction checkpoints, sibling isolation, `Visible_T` verification of `M_0`-anchored artifacts, and end-to-end $`\mathcal{D} \to \mathcal{E} \to \mathcal{M}_0`$ backtracking gated by $`W^{\uparrow}_T`$. |
| **Source-link verification $\mathrm{Visible}_T$** (§3.3) | `pm_projection_reason`, `pm_revision_reason` in `schema.sql`: re-hash every pinned byte window, verify parent-projection chains up to strict depth `< 16`, and fail closed on overflow or withdrawal. |
| **All-or-nothing closure $\mathrm{Cl}_T(S)$** (§2.2 Def. 3, §3.3 Sys. Invariant 1) | `closure.go` `ReadClosure`: bounded deduplicating BFS inside one read-only `REPEATABLE READ` transaction over outgoing `requires` and incoming head `corrects`/`supplements`, followed by batched union reproof. Returns the complete closure or zero partial nodes. |
| **Multi-seed partial withholding** (§3.3, App. A) | `closure.go` `ReadDelivery`: withholds each faulted seed's closure whole (returning only identifiers and closed reason codes) while delivering the closed union of healthy seeds. |
| **Cross-track disclosure gate $W^{\uparrow}_T$** (§3.3) | `gate.go` `Gate`: admits a secondary-track candidate iff it satisfies $\mathrm{Visible}_T$ and backs no active head entry in $W^{\uparrow}_T$ (`GateRowLevel` is the leaking ablation; `GateEntryAware` refines to entry-level manifests). |
| **Zero-embedding FTS & pre-`LIMIT` filtering** (§3.2, App. A) | `search.go` `Search`, `primitives.go` `SearchFTS` ($\mathcal{D}$), & `SearchProjectionsFTS` ($\mathcal{M}_0$): GIN-indexed `tsvector` + `websearch_to_tsquery` (`"phrase"`, `OR`, `-negation`) applying $\mathrm{Visible}_T$ strictly before `LIMIT`, with domain-separated HMAC keyset cursors (`FilterAfterLimit` is the ablation). |
| **Monotonic timeline & range scans** (§3.2, App. A) | `primitives.go` `ScanEntriesRange` & `ScanProjectionsTimeline`: strict monotonic `seq bigserial` scans excluding drifted or withdrawn rows before `ORDER BY seq ASC LIMIT`. |
| **Closure-aware SQL aggregation** (§3.3, App. A) | `primitives.go` `CountClosureAware` & `GroupCountByDocClosureAware`: count only $\mathrm{Visible}_T$ active head entries outside $W^{\uparrow}_T$ inside one snapshot (`CountRowLevel` is the sibling-leaking ablation). |
| **Lean-verified structural optimizations** (§4.4, App. A Table 8) | `optimizations.go`: `ReadPolarizedClosure` (eliminates shared-modifier bridge contagion), `CommitEntries` / `ReadEntryClosure` (eliminates same-day co-tenancy drops), and `ReadClosureFrontier` ($O(1)$ `< 1 kB` active frontier across 365-day supersession chains). |
| **Physical storage, query-plan & `WithTx` optimizations** (representation-isomorphic) | `hypergraph_vis*.go` (`pm_hg_vis_specs` / `pm_hg_vis_deltas` causal prefix+delta encoding isomorphic to the 3-table Levi view `pm_hg_vis_effective`, toggleable via `SetCompactVisDisabled`), `source_chunks.go` (64 KiB content-addressed $`\mathcal{M}_0`$ chunk deduplication), `content_reuse.go` (per-scope `pm_projection_bodies` / `pm_artifact_bodies` & GIN sharing), `search_verify.go` (`force_custom_plan` + batched snapshot `Visible_T` verification), and `store.go` `WithTx` (`SAVEPOINT`-backed atomic $`\mathcal{M}_0 + \mathcal{E}`$ writes), each with verified online migration and rollback. |

## Test Coverage

- `store_test.go` & `hypergraph_test.go`: running example (`e4` fault withholds `{e1,…,e5}` whole), cycles/diamonds, all four budget caps, drifted/withdrawn/missing sources, depth-16 rejection, append-only triggers, multi-seed delivery, and compacted hypergraph `Backtrace`.
- `TestSnapshotIsolation`: mutates a source *between staging and reproof*—passes under `REPEATABLE READ` and fails if weakened to `READ COMMITTED`.
- `TestLeakAblation` (`evaluation/`): fails with `14` cross-track leaks if closure gating in `Gate` is bypassed.
- `primitives_test.go` & `optimizations_test.go`: zero-embedding FTS queries, cross-primitive cursor-replay rejection, pre- vs. post-`LIMIT` filtering, partition-additive `GroupCountByDocClosureAware == CountClosureAware`, and 365-day `ReadClosureFrontier` compaction.

## Reference Benchmark Results (`eval_report.json`, Apple M2 Max)

| Workload | Measured Outcome |
|---|---|
| Leak fixture (`{requires, corrects}` × `{drift, withdrawn, missing}`, cycle, healthy control, unrelated session; 34 cells) | Row-level gate: **14 / 34 leaks**, `0` false drops; Closure-aware gate ($W^{\uparrow}_T$): **0 / 34 leaks**, **`0` false drops** |
| Gate latency (34 candidates in one snapshot) | Row-level: **1.3 ms** P50; Closure-aware ($W^{\uparrow}_T$): **5.97 ms** P50 |
| 32-node / 31-hop `requires` chain | `ReadClosure`: **4.87 ms** P50 / **5.22 ms** P95 (20 runs) |
| Search over 12,000 entries (10% drifted, 1,543 visible matches, page size 20) | Pre-`LIMIT` $\mathrm{Visible}_T$: all **1,543** rows across 78 pages (`0` leaks, 32 ms P50 first page); Post-`LIMIT`: halts early at 17 rows |

## Scope vs. Authors' Internal Service

The manuscript's live-service numbers (`64/90 → 0/90` E2E leaks across 3 HTTP injection seams at `4.4 ms` P50; archived in [`../artifacts/arch-hardening/closure-aware-branch/`](../artifacts/README.md)) were measured on the authors' internal service. This ~3.2k-LOC standalone module (`github.com/buildsense-ai/pledge-mem/pgstore`) re-implements the same SQL/Go algorithms on self-contained fixtures without the internal HTTP/auth wrapper, returning sorted JSON closures (compact `applicability/2` serialization lives in [`../core/`](../core/README.md)).
