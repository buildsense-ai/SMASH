# `formal/` — Lean 4 Mechanized Proofs & Differential Parity for SMASH

[中文说明](README.zh-CN.md)

Zero-dependency **Lean 4 (`v4.36.0`)** formalization of the discrete hypergraph, closure, provenance, cross-track gating, tool-boundary guard invariants, and next-stage theoretical optimizations of **SMASH** ([`paper/smash.tex`](../paper/smash.tex) §§2–3 and [`paper/reproducibility/THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md)).

Every theorem (36 machine-checked theorems across 6 modules) compiles against Lean 4's standard library alone (no `mathlib` download), with **zero `sorry`**, **zero custom `axiom` declarations**, **3,240 / 3,240 exact differential parity** between the Lean 4 `lean-guard` executable and Go [`core/cmd/pledge-guard`](../core/cmd/pledge-guard) across all archived `AgentAction-Bench v13` evaluations, and **520 / 520 three-way set-exact closure and $W^\uparrow_T \subseteq W^*_T$ gate parity** across Lean 4 [`lean-closure-cli`](LeanClosureCli.lean), Python [`closure_bfs_py`](../experiments/beam-unified/unified_core.py), and Go [`core/guard`](../core/guard/guard.go) ([`verify_closure_parity.py`](verify_closure_parity.py), including 153 strict $W^\uparrow_T \subsetneq W^*_T$ witnesses).

Of the 36 theorems, **30 are general laws** and **6 are constructive witnesses** — counterexamples or separations proved on fixed fixtures (by `decide` or an explicit existential): `searchPostLimit_can_false_empty`, `rowLevel_leaks_while_closureAware_blocks`, `rowLevelCount_leaks_faulted_closure_siblings`, `dependency_guard_order_dependent`, `polarized_eliminates_bridge_contagion`, `entryManifest_eliminates_same_day_false_drop`. The witnesses show that a failure mode exists or that one design avoids it on a concrete store; they are not universally quantified invariants.

## Quick Start (Offline after Toolchain Install)

With [`mise`](https://mise.jdx.dev/) (pinned in [`mise.toml`](mise.toml)) or [`elan`](https://github.com/leanprover/elan) (pinned in [`lean-toolchain`](lean-toolchain)):

```bash
cd formal
mise install                            # one-time toolchain fetch (Lean 4.36.0)
mise exec -- lake build                 # compile all 6 proof modules + `lean-guard` CLI
mise exec -- lake test                  # check all 36 theorem signatures, #print axioms, and run fixtures
python3 -I verify_guard_parity.py       # 3,240/3,240 exact differential parity: Lean `lean-guard` vs Go `pledge-guard`
python3 -I verify_closure_parity.py     # 520/520 3-way set-exact closure & W_up <= W_star parity: Lean vs Python vs Go
```

## Paper-to-Code-to-Lean Mapping

### 1. Core Paper Invariants (`Hypergraph`, `Closure`, `Gate`, `Guard`)

| Paper Statement | Reference Go / SQL Implementation | Lean 4 Module & Theorems |
|---|---|---|
| **Def. 1 & §3.2**: Session hypergraph $\mathcal{E}$, parallel sibling isolation, compaction checkpoints | [`pgstore/hypergraph.go`](../pgstore/hypergraph.go) `PutArtifact`, `AppendHyperedge`, `AppendCheckpoint`, `Backtrace` | [`SmashFormal/Hypergraph.lean`](SmashFormal/Hypergraph.lean): `parallel_sibling_not_visible`, `backtrace_excludes_parallel_siblings`, `compaction_preserves_ancestor_reachability`, `strict_reach_irreflexive` |
| **Def. 2**: Required-disclosure closure $\mathrm{Cl}_T(S)$, seed additivity, weak-link exclusion | [`pgstore/closure.go`](../pgstore/closure.go) `stage` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `closure_least_fixed_point`, `weak_links_excluded_from_closure`, `closure_union_additive` |
| **Remark 2 (`rem:asymmetry`)**: Link-set monotonicity & error bracketing under noisy authoring | §3.4 / RQ3 authoring analysis | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `closure_monotone_links`, `closure_error_bracketing` |
| **Invariant 2(a)**: Snapshot provenance $\mathsf{Visible}_T$ & strict depth-16 lineage bound | [`pgstore/schema.sql`](../pgstore/schema.sql) `pm_projection_reason`, `pm_revision_reason` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `checkProjectionChain_isNone_iff`, `projectionVisible_depth16_rejected` |
| **Alg. 1 & Invariant 1**: $B_V$-bounded BFS termination, all-or-nothing closure delivery, reverse completeness (`iff`), `partial_withheld` isolation | [`pgstore/closure.go`](../pgstore/closure.go) `ReadClosure`, `ReadDelivery` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `bfsStageLoop_terminates_in_node_budget`, `readClosure_all_or_nothing`, `readClosure_complete`, `readClosure_ok_iff`, `readDelivery_sound_and_closed` |
| **Invariant 2(b)**: Pre-`LIMIT` provenance filtering (no stale leak, no false empty page) | [`pgstore/search.go`](../pgstore/search.go) `Search` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean): `searchPreLimit_no_leak_and_nonempty`, `searchPostLimit_can_false_empty` |
| **Invariant 2(c) & App. A.2**: Cross-track closure-aware Branch gate $W^*_T$ & union fast-path fallback | [`pgstore/gate.go`](../pgstore/gate.go) `Gate` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean): `gateClosureAware_sound_and_complete`, `union_fast_path_sound`, `rowLevel_leaks_while_closureAware_blocks` |
| **§3.3 & Tables 1–2**: Call-scoped `Dependency` order-dependence vs. task-scoped `Task` ($W^*$) order-independence | [`core/guard/guard.go`](../core/guard/guard.go) `Withheld`, `Check`, `Evaluate` + [`LeanGuardCli.lean`](LeanGuardCli.lean) | [`SmashFormal/Guard.lean`](SmashFormal/Guard.lean): `withheld_contains_entire_faulted_closure`, `dependency_guard_order_dependent`, `task_guard_step_blocks_any_order`, `task_guard_preserves_healthy_writes` |

### 2. Structured Read Primitives ([`SmashFormal/Primitives.lean`](SmashFormal/Primitives.lean))

| Paper Statement | Reference Go / SQL Implementation | Lean 4 Theorems |
|---|---|---|
| **Invariant 2(d)**: Pre-`LIMIT` timeline range scan is strictly ordered, leak-free in `[lo, hi]`, and free of false empty pages | [`pgstore/primitives.go`](../pgstore/primitives.go) `ScanProjectionsTimeline`, `ScanEntriesRange` | `timelineRangeScan_strict_order_and_visible` |
| **Invariant 2(e)**: Naive row-level `COUNT(*)` leaks faulted-closure siblings ($W^*_T$ side channel polluting cross-session totals) | [`pgstore/primitives.go`](../pgstore/primitives.go) `CountRowLevel` vs `CountClosureAware` | `rowLevelCount_leaks_faulted_closure_siblings` (constructive witness: active `e1` requiring withdrawn `e2` yields `countRowLevel > 0` but `countClosureAware = 0`) |
| **Invariant 2(e)**: Closure-aware counting is invariant to adding/mutating $W^*_T$ entries (zero side-channel leakage) and exact over healthy closures (zero false drops) | [`pgstore/primitives.go`](../pgstore/primitives.go) `CountClosureAware` | `closureAwareCount_non_leakage_and_exact` |
| **Invariant 2(e′)**: Per-bucket closure-aware counts sum exactly to the global count over any covering distinct bucket keys (`multi_session_reasoning`) | [`pgstore/primitives.go`](../pgstore/primitives.go) `GroupCountByDocClosureAware` | `closureAwareGroupCount_partition_additive` |

### 3. Formalized Architectural Optimizations ([`SmashFormal/Optimizations.lean`](SmashFormal/Optimizations.lean))

| Optimization | Reference Go / SQL Implementation | Bottleneck Resolved | Mechanized Theorems |
|---|---|---|---|
| **Polarized Directed Closure** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `ReadPolarizedClosure` | Shared `supplements`/`corrects` bridging two unrelated rules into one fault-contagion component | `polarized_subset_unpolarized`, `polarized_preserves_modifiers_and_prereqs`, `polarized_eliminates_bridge_contagion` |
| **Entry-Granularity Manifests** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `CommitEntries`, `ReadEntryClosure`, [`pgstore/gate.go`](../pgstore/gate.go) `GateEntryAware` | Same-day document-revision co-tenancy false drops (`rem:granularity`) | `entryGate_sound_and_complete`, `entryManifest_eliminates_same_day_false_drop` |
| **Closure-Safe Supersession Quotient** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `ReadClosureFrontier` (`<1 kB` at 365 days) | Linear byte growth hitting 16 kB budget cliff (~57 days) on daily revision chains | `supersessionQuotient_preserves_maximal_active`, `supersessionChain_constant_one_for_all_days` ($\forall\,\text{days} \in \mathbb{N}$, size $= 1$) |
| **Proof-Carrying Hybrid Guard (`Lexical ∪ Cite-to-Act`)** | [`core/guard/guard.go`](../core/guard/guard.go) `Hybrid` | Parameter-aliasing evasion on destructive tools under pure lexical attribution | `hybridGuard_subsumes_lexical_and_cited`, `hybridGuard_blocks_uncited_or_faulted_destructive` |

## Explicit Scope Boundaries

1. **Functional specification + 3,240-case guard parity + 520-case 3-way closure/gate parity**: The Lean modules verify pure functional models of the Go/SQL/Python algorithms (`ReadClosure`, `ReadDelivery`, `Search`, `Gate`, `Check`, `Evaluate`). In [`verify_guard_parity.py`](verify_guard_parity.py), the compiled Lean guard (`lean-guard`) is cross-checked against Go (`pledge-guard`) across all 3,240 archived v13 evaluations with 0 mismatches; in [`verify_closure_parity.py`](verify_closure_parity.py), the compiled Lean closure/gate runner ([`LeanClosureCli.lean`](LeanClosureCli.lean), `lean-closure-cli`) is cross-checked against Python `beam-unified` `Runtime.closure_bfs_py` and Go `core/guard` across 520 cyclic, diamond, multi-revision, and faulted graphs (including 153 strict $W^\uparrow_T \subsetneq W^*_T$ witnesses) with 0 mismatches; SQL↔Lean correspondence for search and count is audited in [`THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md). PostgreSQL `REPEATABLE READ` isolation and SHA-256 collision resistance remain explicit environmental assumptions (`Snapshot`, `hashFn`).
2. **Empirical results remain statistical**: Benchmark accuracy gains (`AppWorld`, `LongMemEval`, `LoCoMo`) and LLM edge-authoring $F_1$ scores are empirical findings verified by [`reproduce/`](../reproduce/) and [`experiments/`](../experiments/), not deductive theorems.
