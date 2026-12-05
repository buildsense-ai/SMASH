# pgstore: PostgreSQL reference store

[中文](README.zh-CN.md)

Go module `github.com/buildsense-ai/pledge-mem/pgstore`. Its only dependency is
[pgx](https://github.com/jackc/pgx). It is a fresh, minimal implementation of the paper's storage
read path on PostgreSQL, written so that outsiders can run and test every storage guarantee
the paper states.

The paper's live-store numbers (64 → 0 leaks in 90 cells, 4.4 ms P50 closures, 16–31 ms search)
were measured on the authors' internal service, which is not public. This module re-implements the same
algorithm and invariants in about 1.2k lines (2.4k with tests and evaluation) and reports
**its own** numbers on **its own** fixtures. Use it to check the guarantees, not to reproduce the internal service's exact counts.

## What is here

| paper | code |
|---|---|
| Layers E → M → D (§3.1, App. A.1), append-only | `schema.sql`: sources (E) may drift, be withdrawn or be deleted. Projections (M) pin a byte window by SHA-256. Revisions, entries, links and manifests (D) reject `UPDATE`/`DELETE` through triggers. A document head only moves forward. |
| `Visible_T` (Invariant 2) | `pm_projection_reason`, `pm_revision_reason` in `schema.sql`: re-hash every pinned window, follow parent projections to depth 16, and fail closed beyond it. |
| Definition 1, Algorithm 1, Invariant 1 | `closure.go` `ReadClosure`: breadth-first staging inside one read-only `REPEATABLE READ` transaction. It follows outgoing `requires`, incident `supplements`/`corrects` and current-head incoming `supplements`/`corrects`, checks the live head status of every entry, and enforces node, edge, fetched-byte and encoded-byte budgets. Then one SQL statement re-proves the union of staged manifests. The result is the whole closure or an error with nothing in it. |
| Multi-seed partial withholding | `closure.go` `ReadDelivery`: each faulted seed's closure is withheld whole and replaced by identifiers and reason codes. |
| Invariant 2b: search, `Visible_T` before `LIMIT` | `search.go` `Search`: keyset pages with cursors authenticated by HMAC over (scope, query, position). `FilterAfterLimit` is the ablation. |
| Invariant 2c: closure-aware gate, `W*_T` | `gate.go` `Gate`: a Memory Branch candidate is admitted iff it re-proves and no active head entry citing its backing keys has a failing closure. It works in one snapshot with candidate and entry caps, and returns booleans only. `GateRowLevel` is the ablation; `GateEntryAware` refines gating to entry-granularity manifests (`pm_entry_manifest`). |
| Session Execution Hypergraph `E` (§2.1 Def. 1, §3.2) | `hypergraph.go` (`PutArtifact`, `AppendHyperedge`, `AppendCheckpoint`, `Backtrace`) + `pm_hg_*` tables in `schema.sql`: append-only directed hyperedges `Vis(m) -> Out(m)`, paired `F_E` edges, SHA-256 compaction checkpoints, and snapshot backtracking with entity dataflow ranking, parallel-sibling isolation, and cross-compaction `frontier_refs` reachability. |
| Lean-verified closure & manifest optimizations | `optimizations.go`: `ReadPolarizedClosure` (eliminates shared-modifier bridge contagion), `CommitEntries` / `ReadEntryClosure` / `GateEntryAware` (eliminates same-day document co-tenancy false drops), and `ReadClosureFrontier` (`O(1)` self-contained `supersedes` active frontier across 365+ day chains, failing closed on frontier drift). |
| Zero-embedding structured retrieval | `primitives.go` `SearchFTS`: full-text search over the generated `body_tsv` tsvector columns (`schema.sql`, GIN-indexed) using `websearch_to_tsquery` — exact `"phrase"`, `OR` and `-negation` with no external embedding API. `Visible_T` before `LIMIT` (Invariant 2b), keyset pages, HMAC cursors domain-separated (`"fts\x00"+query`) so `Search` and `SearchFTS` cursors cannot be cross-replayed. |
| Chronological timeline & range scan | `primitives.go` `ScanEntriesRange`: inclusive `(doc_id, eid)` range scan across Event-Day documents with pre-`LIMIT` `Visible_T`; `ScanProjectionsTimeline`: strict monotonic append-order scan over the M layer using the `seq bigserial` coordinate, drifted/withdrawn/missing projections excluded before `ORDER BY seq ASC LIMIT`. |
| Closure-aware gated aggregation | `primitives.go` `CountClosureAware` / `GroupCountByDocClosureAware`: inside one `REPEATABLE READ` snapshot, count active head entries (optionally filtered by a websearch FTS query) that are `Visible_T` and whose mandatory closure succeeds whole (`e ∉ W*_T`); `CountRowLevel` is the ablation control that leaks readable siblings of a faulted closure into cross-session totals. |

## Run it

Needs Go ≥ 1.25 and PostgreSQL ≥ 14 (tested on 16.15). Either put `initdb` and `pg_ctl` on `PATH` (e.g.
`brew install postgresql@16`), in which case a throwaway cluster on 127.0.0.1 is created and
removed, or set `PGSTORE_DSN` to a database where the role may create schemas.

```bash
cd pgstore
go vet ./...
PGSTORE_REQUIRE_PG=1 go test ./...          # 21 tests across store, hypergraph, optimizations, primitives & evaluation; skipped without PostgreSQL
go run ./cmd/pgstore-eval -out eval_report.json
```

`pgstore-eval` exits non-zero if any guarantee fails. Its counts are deterministic. Its timings
depend on the machine.

## Tests

`store_test.go` covers the paper's running example (a fault on e4 withholds `{e1,…,e5}` whole),
cycles and diamonds, every budget dimension, drift/withdrawn/missing sources, head-status
withdrawal and removal, the projection depth bound, append-only triggers, multi-seed delivery and
search pagination and cursors. Two tests guard the mechanisms themselves:

- `TestSnapshotIsolation` drifts a source **between staging and re-proof**. Under
  `REPEATABLE READ` the read sees its snapshot; switching the transaction to `READ COMMITTED`
  makes the test fail.
- `TestLeakAblation` (in `evaluation/`) fails with 14 leaks if the closure check in `Gate` is
  bypassed.

`primitives_test.go` covers zero-embedding FTS phrases, `OR` and `-negation`, cross-primitive
cursor replay rejection, `FilterBeforeLimit` vs `FilterAfterLimit`, chronological entry scans and
projection timelines with strict monotonic `seq` ordering and immediate drift exclusion, and the
closure-aware aggregation side channel: on the running example with `e4` drifted, row-level
counting leaks the readable siblings while closure-aware counting withholds every faulted-closure
entry, with `GroupCountByDocClosureAware` summing exactly to `CountClosureAware`.

## Results (`eval_report.json`: PostgreSQL 16.15, Apple M2 Max, Go 1.27)

| workload | result |
|---|---|
| Leak fixture: {requires, corrects} × {drift, withdrawn, missing}, a corrects cycle, a healthy control, an unrelated session; 4 candidates each (turn and note of both sessions) | row-level gate: **14 leaks** / 34 cells (drift 6, withdrawn 4, missing 4), 0 false drops; closure-aware gate: **0 leaks, 0 false drops** |
| Gate cost, 34 candidates in one call | row-level 1.3 ms, closure-aware 6.0 ms (P50) |
| 32-node / 31-hop `requires` chain | `ReadClosure` 4.9 / 5.2 ms (P50 / P95, 20 runs) |
| Search over 12,000 entries, 10 % of documents drifted, 1,543 visible matches, pages of 20 | `Visible_T` before `LIMIT`: all 1,543 returned over 78 full pages, 0 invisible rows, first page 32 ms P50; after `LIMIT`: stops after one page of 17 |

## What is not carried over from the internal service

- **Service layer.** There is no HTTP API, authentication or scope resolution: callers pass the
  scope (Algorithm 1 lines 1 and 11 belong to the embedding service). An empty scope fails closed.
- **The Memory Branch itself.** Only its gate is here. The internal service runs the gate at three injection
  seams (enumerated, pinned and note pages); this module has one entry point, so its fixture has
  34 cells, not 90.
- **Richer `Visible_T`.** The internal service also checks session identity, role and rendered UTF-8 windows
  against raw digests. Here a projection pins a raw byte window of its source.
- **Encoding.** Closures are returned as plain sorted JSON. The compact `applicability/2`
  encoding the paper measures is in `core/knowledge` (`EncodeApplicabilityCompact`).
- **Budgets.** The encoded-byte budget is checked once on the complete payload (Algorithm 1
  line 9). It is not also estimated during staging.
- **Search ranking.** Pages are in keyset order `(doc, eid)`, not ranked. The cursor does not bind
  a feedback snapshot.
