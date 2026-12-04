# `formal/` — Lean 4 Mechanized Proofs for SMASH

[中文说明](README.zh-CN.md)

Zero-dependency **Lean 4 (`v4.36.0`)** formalization of the discrete hypergraph, closure, provenance, cross-track gating, and tool-boundary guard invariants of **SMASH** ([`paper/smash.tex`](../paper/smash.tex) §§2–3, [`paper/icml2027_pledgemem.tex`](../paper/icml2027_pledgemem.tex) §3 & Appendices A–C, and [`paper/reproducibility/THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md)).

Every theorem compiles against Lean 4's standard library alone (no `mathlib` download), with **zero `sorry`**, **zero custom `axiom` declarations**, and executable fixture parity against [`pgstore/`](../pgstore/) and [`core/guard/`](../core/guard/).

## Quick Start (Offline after Toolchain Install)

With [`mise`](https://mise.jdx.dev/) (pinned in [`mise.toml`](mise.toml)) or [`elan`](https://github.com/leanprover/elan) (pinned in [`lean-toolchain`](lean-toolchain)):

```bash
cd formal
mise install                  # one-time toolchain fetch (Lean 4.36.0)
mise exec -- lake build       # compile all 4 proof modules
mise exec -- lake test        # check theorem signatures, print axioms, and run parity fixtures
```

## Paper-to-Code-to-Lean Mapping

| Paper Statement | Reference Go / SQL Implementation | Lean 4 Module & Theorem |
|---|---|---|
| **Def. 1 & §3.2**: Session hypergraph $\mathcal{E}$, parallel sibling isolation, compaction checkpoints | Session hypergraph & backtrace selection | [`SmashFormal/Hypergraph.lean`](SmashFormal/Hypergraph.lean): `parallel_sibling_not_visible`, `backtrace_excludes_parallel_siblings`, `compaction_preserves_ancestor_reachability`, `strict_reach_irreflexive` |
| **Def. 2**: Required-disclosure closure $\mathrm{Cl}_T(S)$, seed additivity, weak-link exclusion | [`pgstore/closure.go`](../pgstore/closure.go) `stage` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `closure_least_fixed_point`, `weak_links_excluded_from_closure`, `closure_union_additive` |
| **Remark 2 (`rem:asymmetry`)**: Link-set monotonicity & error bracketing under noisy authoring | §3.4 / RQ3 authoring analysis | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `closure_monotone_links`, `closure_error_bracketing` |
| **Invariant 2(a)**: Snapshot provenance $\mathsf{Visible}_T$ & strict depth-16 lineage bound | [`pgstore/schema.sql`](../pgstore/schema.sql) `pm_projection_reason`, `pm_revision_reason` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `checkProjectionChain_isNone_iff`, `projectionVisible_depth16_rejected` |
| **Alg. 1 & Invariant 1**: $B_V$-bounded BFS termination, all-or-nothing closure delivery, `partial_withheld` isolation | [`pgstore/closure.go`](../pgstore/closure.go) `ReadClosure`, `ReadDelivery` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean): `bfsStageLoop_terminates_in_node_budget`, `readClosure_all_or_nothing`, `readDelivery_sound_and_closed` |
| **Invariant 2(b)**: Pre-`LIMIT` provenance filtering (no stale leak, no false empty page) | [`pgstore/search.go`](../pgstore/search.go) `Search` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean): `searchPreLimit_no_leak_and_nonempty`, `searchPostLimit_can_false_empty` |
| **Invariant 2(c) & App. A.2**: Cross-track closure-aware Branch gate $W^*_T$ & union fast-path fallback | [`pgstore/gate.go`](../pgstore/gate.go) `Gate` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean): `gateClosureAware_sound_and_complete`, `union_fast_path_sound`, `rowLevel_leaks_while_closureAware_blocks` |
| **§3.3 & Tables 1–2**: Call-scoped `Dependency` order-dependence vs. task-scoped `Task` ($W^*$) order-independence | [`core/guard/guard.go`](../core/guard/guard.go) `Withheld`, `Check`, `Evaluate` | [`SmashFormal/Guard.lean`](SmashFormal/Guard.lean): `withheld_contains_entire_faulted_closure`, `dependency_guard_order_dependent`, `task_guard_step_blocks_any_order`, `task_guard_preserves_healthy_writes` |

## Explicit Scope Boundaries

1. **Functional specification vs. binary verification**: The Lean modules verify pure functional models isomorphic to the Go/SQL algorithms (`ReadClosure`, `ReadDelivery`, `Search`, `Gate`, `Check`, `Evaluate`). PostgreSQL `REPEATABLE READ` snapshot isolation and SHA-256 collision resistance are modeled as explicit structural inputs (`Snapshot`, `hashFn`).
2. **Future-work lifecycle extension**: Memory forgetting and associative weight-decay metabolism (scoped to Future Work in [`paper/smash.tex`](../paper/smash.tex) §8) are intentionally left out of this formalization package.
3. **Empirical results remain statistical**: Benchmark accuracy gains (`AppWorld`, `LongMemEval`, `LoCoMo`) and LLM edge-authoring $F_1$ scores are empirical findings verified by [`reproduce/`](../reproduce/) and [`experiments/`](../experiments/), not deductive theorems.
