# formal

[中文](README.zh-CN.md)

Zero-dependency **Lean 4 (`v4.36.0`)** formalization of SMASH's session-hypergraph backtracking, mandatory dependency closures, snapshot provenance verification, two-set withholding gates ($W^{\uparrow}_T \subseteq W^*_T$), task-scoped tool-boundary guards, and structural optimizations ([`paper/smash.tex`](../paper/smash.tex) §§2–3, Appendix A Table 8, and [`paper/reproducibility/THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md)).

All **39 machine-checked theorems** across 6 modules compile against Lean 4's standard library alone (`0` `mathlib` dependency, **`0` `sorry`**, **`0` custom `axiom` declarations**): **32 are universally quantified general laws** and **7 are constructive witnesses** (`searchPostLimit_can_false_empty`, `rowLevel_leaks_while_closureAware_blocks`, `withheldUp_strict_subset_withheldUnion`, `rowLevelCount_leaks_faulted_closure_siblings`, `dependency_guard_order_dependent`, `polarized_eliminates_bridge_contagion`, `entryManifest_eliminates_same_day_false_drop`).

## Quick Start (Offline After Toolchain Install)

With [`mise`](https://mise.jdx.dev/) (pinned in [`../mise.toml`](../mise.toml)) or [`elan`](https://github.com/leanprover/elan) (pinned in [`lean-toolchain`](lean-toolchain)):

```bash
mise install && mise run formal         # from repo root: build 39 theorems + run both parity harnesses
# or step by step inside formal/:
cd formal
mise exec -- lake build                 # compile all 6 proof modules + `lean-guard` & `lean-closure-cli`
mise exec -- lake test                  # verify all 39 theorem signatures, #print axioms, and fixtures
python3 -I verify_guard_parity.py       # 3,240/3,240 exact differential parity: Lean `lean-guard` vs Go `pledge-guard`
python3 -I verify_closure_parity.py     # 520/520 3-way set-exact closure & W_up <= W_star parity: Lean vs Python vs Go
```

## Paper-to-Code-to-Lean Mapping

### 1. Core Manuscript Invariants (`Hypergraph`, `Closure`, `Gate`, `Guard`)

| SMASH Manuscript Statement | Go / SQL / Python Implementation | Lean 4 Module & Theorems |
|---|---|---|
| **§2.2 Def. 2 & §3.2**: Execution hypergraph $\mathcal{E}$, parallel-sibling isolation, compaction checkpoints | [`pgstore/hypergraph.go`](../pgstore/hypergraph.go) `PutArtifact`, `AppendHyperedge`, `AppendCheckpoint`, `Backtrace` | [`SmashFormal/Hypergraph.lean`](SmashFormal/Hypergraph.lean): `parallel_sibling_not_visible`, `backtrace_excludes_parallel_siblings`, `compaction_preserves_ancestor_reachability`, `strict_reach_irreflexive` |
| **§2.2 Def. 3**: Mandatory-disclosure closure $\mathrm{Cl}_T(S)$, seed additivity, weak-link exclusion | [`pgstore/closure.go`](../pgstore/closure.go) `stage`; [`experiments/beam-unified/unified_pull.py`](../experiments/beam-unified/unified_pull.py) `closure_bfs_py` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `closure_least_fixed_point`, `weak_links_excluded_from_closure`, `closure_union_additive` |
| **§4.1 & App. A**: Link-set monotonicity & error bracketing under noisy edge extraction | [`core/knowledge/corrects_gate.go`](../core/knowledge/corrects_gate.go) `EvaluateCorrectsGate` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `closure_monotone_links` (auxiliary lemma), `closure_error_bracketing` |
| **§3.3 (`Visible_T`)**: Snapshot byte-span provenance & strict depth-16 lineage bound | [`pgstore/schema.sql`](../pgstore/schema.sql) `pm_projection_reason`, `pm_revision_reason` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `checkProjectionChain_isNone_iff` (auxiliary lemma), `projectionVisible_depth16_rejected` |
| **§3.3 Sys. Invariant 1**: $B_V$-bounded BFS termination, all-or-nothing closure delivery, reverse completeness (`iff`), multi-seed `partial_withheld` | [`pgstore/closure.go`](../pgstore/closure.go) `ReadClosure`, `ReadDelivery` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `bfsStageLoop_terminates_in_node_budget`, `readClosure_all_or_nothing`, `readClosure_complete`, `readClosure_ok_iff`, `readDelivery_sound_and_closed` |
| **§3.2 & App. A**: Pre-`LIMIT` provenance filtering (zero stale leaks, zero false empty pages) | [`pgstore/search.go`](../pgstore/search.go) `Search` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean): `searchPreLimit_no_leak_and_nonempty`, `searchPostLimit_can_false_empty` |
| **§3.3 ($`W^{\uparrow}_T \subseteq W^*_T`$)**: Cross-track closure-aware disclosure gate $`W^{\uparrow}_T`$, two-set inclusion & strict separation $`W^{\uparrow}_T \subsetneq W^*_T`$, and union fast-path fallback | [`pgstore/gate.go`](../pgstore/gate.go) `Gate` + [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean) `checkEntriesFastFallback` (Appendix A multi-seed union fast-path with per-entry `closureHealthy` fallback) + [`LeanClosureCli.lean`](LeanClosureCli.lean) | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean): `gateClosureAware_sound_and_complete`, `withheldUp_subset_withheldUnion`, `withheldUp_strict_subset_withheldUnion`, `union_fast_path_sound`, `rowLevel_leaks_while_closureAware_blocks` |
| **§3.3 & §4.4 Table 6**: Call-scoped `Dependency` order-dependence vs. task-scoped `Task` ($W^*_T$) order-independence | [`core/guard/guard.go`](../core/guard/guard.go) `Withheld`, `Check`, `Evaluate` + [`LeanGuardCli.lean`](LeanGuardCli.lean) | [`SmashFormal/Guard.lean`](SmashFormal/Guard.lean): `withheld_contains_entire_faulted_closure`, `dependency_guard_order_dependent`, `task_guard_step_blocks_any_order`, `task_guard_preserves_healthy_writes` |

### 2. Structured Read & Aggregation Primitives ([`SmashFormal/Primitives.lean`](SmashFormal/Primitives.lean))

| SMASH Manuscript Statement | Go / SQL Implementation | Lean 4 Theorems |
|---|---|---|
| **§3.2 (`scan_timeline`)**: Pre-`LIMIT` timeline range scan is strictly ordered, leak-free in `[lo, hi]`, and free of false empty pages | [`pgstore/primitives.go`](../pgstore/primitives.go) `ScanProjectionsTimeline`, `ScanEntriesRange` | `timelineRangeScan_strict_order_and_visible` |
| **§3.3 (`CountClosureAware`)**: Naive row-level `COUNT(*)` leaks faulted-closure siblings ($W^{\uparrow}_T$ side channel) | [`pgstore/primitives.go`](../pgstore/primitives.go) `CountRowLevel` vs. `CountClosureAware` | `rowLevelCount_leaks_faulted_closure_siblings` |
| **§3.3 (`CountClosureAware`)**: Closure-aware counting is invariant to adding/mutating $W^{\uparrow}_T$ entries and exact over healthy closures | [`pgstore/primitives.go`](../pgstore/primitives.go) `CountClosureAware` | `closureAwareCount_non_leakage_and_exact` |
| **App. A Table 8**: Per-bucket closure-aware counts sum identically to the global closure-aware count | [`pgstore/primitives.go`](../pgstore/primitives.go) `GroupCountByDocClosureAware` | `closureAwareGroupCount_partition_additive` |

### 3. Formalized Structural Optimizations ([`SmashFormal/Optimizations.lean`](SmashFormal/Optimizations.lean))

| Optimization | Go / SQL Implementation | Bottleneck Resolved | Mechanized Theorems |
|---|---|---|---|
| **Polarized Directed Closure** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `ReadPolarizedClosure` | Shared `supplements`/`corrects` bridging unrelated rules into one fault component | `polarized_subset_unpolarized`, `polarized_preserves_modifiers_and_prereqs`, `polarized_eliminates_bridge_contagion` |
| **Entry-Granularity Manifests** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `CommitEntries`, `ReadEntryClosure`; [`pgstore/gate.go`](../pgstore/gate.go) `GateEntryAware` | Same-day document-revision co-tenancy false drops | `entryGate_sound_and_complete`, `entryManifest_eliminates_same_day_false_drop` |
| **Closure-Safe Supersession Quotient** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `ReadClosureFrontier` (`< 1 kB` at 365 days) | Linear byte growth on multi-month daily revision chains | `supersessionQuotient_preserves_maximal_active`, `supersessionChain_constant_one_for_all_days` ($\forall\,\text{days} \in \mathbb{N}$, size $= 1$) |
| **Proof-Carrying Hybrid Guard (`Lexical ∪ Cited`)** | [`core/guard/guard.go`](../core/guard/guard.go) `Hybrid` | Parameter-aliasing evasion on destructive tools under pure lexical attribution | `hybridGuard_subsumes_lexical_and_cited`, `hybridGuard_blocks_uncited_or_faulted_destructive` |
| **Anchor-Union Supplement Compaction** | [`core/knowledge/discriminative.go`](../core/knowledge/discriminative.go) `CompactSupplementCluster`; [`pgstore/discriminative.go`](../pgstore/discriminative.go) `CompactSupplementChain` | Monotonic `supplements` patch bloat without losing constituent $\mathcal{M}_0$ invalidation | `anchorUnionCompaction_preserves_entryVisibility` |

## Scope Boundaries

1. **Functional specification + differential parity (`3,240/3,240` & `520/520`)**: The Lean modules prove pure functional models of the Go/SQL/Python kernels. [`verify_guard_parity.py`](verify_guard_parity.py) checks compiled `lean-guard` against Go [`core/cmd/pledge-guard`](../core/cmd/pledge-guard) across `3,240` archived evaluations (`0` mismatches); [`verify_closure_parity.py`](verify_closure_parity.py) checks compiled [`LeanClosureCli.lean`](LeanClosureCli.lean) (`lean-closure-cli`), Python [`unified_pull.py`](../experiments/beam-unified/unified_pull.py) (`Runtime.closure_bfs_py`), and Go [`core/guard`](../core/guard/guard.go) across `520` cyclic, diamond, and faulted multi-document graphs plus 6 multi-revision & depth-16 boundary unit tests (including `153` strict $W^{\uparrow}_T \subsetneq W^*_T$ witnesses) with `0` mismatches; clause-by-clause SQL↔Lean audit lives in [`THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md). PostgreSQL `REPEATABLE READ` isolation and SHA-256 collision resistance remain explicit environmental assumptions.
2. **Empirical benchmarks remain statistical**: Downstream benchmark scores (`AppWorld`, `BEAM`, `LongMemEval`, `LoCoMo`, `MEME`, `STALE`, `CL-Bench`) are empirical results verified in [`experiments/`](../experiments/README.md) and [`reproduce/`](../reproduce/README.md), not deductive theorems.
