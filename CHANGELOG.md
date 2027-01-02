# Changelog

All notable changes to **SMASH** (*Structured Memory from Agent Session Hypergraphs* — zero-embedding provenance-anchored memory architecture, Go `core` & `pgstore` engines, Lean 4 formalization, and benchmark reproduction suite) are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **`pgstore` atomic transactions & scoped body sharing**: Added `WithTx` transaction binding for atomic `M0` and Layer-`E` writes and per-scope shared projection bodies, `tsvector`s, and artifact bodies with verified migration and rollback.

### Performance
- **`pgstore` isomorphic storage & query-plan optimizations**: Added 64 KiB content-addressed chunk deduplication for immutable `M0` sources, compact hyperedge visibility via causal bases and deltas, custom query-plan batch verification for FTS and timeline candidates, and zero-allocation `guard.Withheld` fast paths for isolated records.

## [arxiv-2612.38062v1] — 2026-12-24

### Added
- Frozen reproducibility snapshot accompanying **arXiv:2612.38062v1**:
  - **`core/`**: Pure-Go reference implementation of the three-layer (`M0` verbatim source spans, `E` execution hypergraph, `D` closure-verified knowledge) memory engine and fail-closed Write Guard.
  - **`pgstore/`**: Production PostgreSQL storage and GIN/FTS retrieval backend.
  - **`formal/`**: Mechanized Lean 4 proof suite (38 theorems, zero `sorry`) verifying closure soundness, revocation completeness, and monotonic write-guard invariants.
  - **`experiments/` & `reproduce/`**: End-to-end benchmark harnesses, 95% confidence-interval verifiers, and artifact reproduction workflows across LoCoMo, LoCoMo-Plus, LongMemEval-S/M, and BEAM.

[Unreleased]: https://github.com/buildsense-ai/SMASH/compare/arxiv-2612.38062v1...main
[arxiv-2612.38062v1]: https://github.com/buildsense-ai/SMASH/releases/tag/arxiv-2612.38062v1
