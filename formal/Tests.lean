import SmashFormal

open SmashFormal.Hypergraph
open SmashFormal.Closure
open SmashFormal.Gate
open SmashFormal.Guard
open SmashFormal.Optimizations
open SmashFormal.Primitives

-- 1. Hypergraph theorems
#check @parallel_sibling_not_visible
#check @backtrace_excludes_parallel_siblings
#check @compaction_preserves_ancestor_reachability
#check @strict_reach_irreflexive

-- 2. Closure & Provenance theorems
#check @closure_least_fixed_point
#check @weak_links_excluded_from_closure
#check @closure_union_additive
#check @closure_error_bracketing
#check @projectionVisible_depth16_rejected
#check @bfsStageLoop_terminates_in_node_budget
#check @readClosure_all_or_nothing
#check @readClosure_complete
#check @readClosure_ok_iff
#check @readDelivery_sound_and_closed

-- 3. Gate & Pre-LIMIT Search theorems (Invariant 2b & 2c)
#check @searchPreLimit_no_leak_and_nonempty
#check @searchPostLimit_can_false_empty
#check @gateClosureAware_sound_and_complete
#check @union_fast_path_sound
#check @rowLevel_leaks_while_closureAware_blocks
#check @withheldUp_subset_withheldUnion
#check @withheldUp_strict_subset_withheldUnion

-- 4. Tool-Boundary Guard theorems (§3.3 & core/guard parity)
#check @withheld_contains_entire_faulted_closure
#check @dependency_guard_order_dependent
#check @task_guard_step_blocks_any_order
#check @task_guard_preserves_healthy_writes

-- 5. Theoretical Optimizations theorems (Polarized Closure, Entry Manifest, Supersession Quotient, Hybrid Guard)
#check @polarized_subset_unpolarized
#check @polarized_preserves_modifiers_and_prereqs
#check @polarized_eliminates_bridge_contagion
#check @entryGate_sound_and_complete
#check @entryManifest_eliminates_same_day_false_drop
#check @supersessionQuotient_preserves_maximal_active
#check @supersessionChain_constant_one_for_all_days
#check @hybridGuard_subsumes_lexical_and_cited
#check @hybridGuard_blocks_uncited_or_faulted_destructive
#check @anchorUnionCompaction_preserves_entryVisibility

-- 6. Structured Primitives theorems (Timeline Scan & Closure-Aware Aggregation)
#check @timelineRangeScan_strict_order_and_visible
#check @rowLevelCount_leaks_faulted_closure_siblings
#check @closureAwareCount_non_leakage_and_exact
#check @closureAwareGroupCount_partition_additive

-- 7. Axiom footprint audit (must use only standard Lean foundations, zero sorryAx)
#print axioms parallel_sibling_not_visible
#print axioms backtrace_excludes_parallel_siblings
#print axioms compaction_preserves_ancestor_reachability
#print axioms strict_reach_irreflexive
#print axioms closure_least_fixed_point
#print axioms weak_links_excluded_from_closure
#print axioms closure_union_additive
#print axioms closure_error_bracketing
#print axioms projectionVisible_depth16_rejected
#print axioms bfsStageLoop_terminates_in_node_budget
#print axioms readClosure_all_or_nothing
#print axioms readClosure_complete
#print axioms readClosure_ok_iff
#print axioms readDelivery_sound_and_closed
#print axioms searchPreLimit_no_leak_and_nonempty
#print axioms searchPostLimit_can_false_empty
#print axioms gateClosureAware_sound_and_complete
#print axioms union_fast_path_sound
#print axioms rowLevel_leaks_while_closureAware_blocks
#print axioms withheldUp_subset_withheldUnion
#print axioms withheldUp_strict_subset_withheldUnion
#print axioms withheld_contains_entire_faulted_closure
#print axioms dependency_guard_order_dependent
#print axioms task_guard_step_blocks_any_order
#print axioms task_guard_preserves_healthy_writes
#print axioms polarized_subset_unpolarized
#print axioms polarized_preserves_modifiers_and_prereqs
#print axioms polarized_eliminates_bridge_contagion
#print axioms entryGate_sound_and_complete
#print axioms entryManifest_eliminates_same_day_false_drop
#print axioms supersessionQuotient_preserves_maximal_active
#print axioms supersessionChain_constant_one_for_all_days
#print axioms hybridGuard_subsumes_lexical_and_cited
#print axioms hybridGuard_blocks_uncited_or_faulted_destructive
#print axioms anchorUnionCompaction_preserves_entryVisibility
#print axioms timelineRangeScan_strict_order_and_visible
#print axioms rowLevelCount_leaks_faulted_closure_siblings
#print axioms closureAwareCount_non_leakage_and_exact
#print axioms closureAwareGroupCount_partition_additive

def assertEq [BEq α] [Repr α] (label : String) (got want : α) : IO Unit := do
  if got != want then
    throw <| IO.userError s!"FAIL [{label}]: got {repr got}, want {repr want}"

def main : IO Unit := do
  -- 1. Hypergraph checks
  let g := sampleCompactedSession
  assertEq "parallel sibling c2 excluded from m0 visible inputs"
    ((backtraceCandidates g 0 ["acct-7"]).contains 2) false
  assertEq "r1 outside post-compaction visible window"
    ((stepVisibleIds g 1).contains 3) false
  assertEq "r1 still ancestor-reachable from c3 across checkpoint"
    (reachesBool g 3 6) true
  IO.println "Hypergraph tests passed."

  -- 2. Closure & Provenance checks
  assertEq "healthy cyclic/diamond closure returns exact 5 nodes (weak x1 excluded)"
    (sampleHealthyClosureCount) 5
  assertEq "drifted e4 withholds entire Cl(e1) with 0 partial nodes"
    (sampleDriftedClosureIsWithheld) true
  assertEq "tight node budget rejects with budgetExceeded and 0 partial nodes"
    (sampleTightBudgetIsExceeded) true
  assertEq "partial_withheld isolates faulted seed e1 while delivering healthy seed x1"
    (samplePartialDeliveryNodes) [ { doc := "d1", rev := 1, eid := "x1" } ]
  assertEq "depth-16 lineage chain fails closed while depth-15 succeeds"
    (sampleDepth15And16Vis) (true, false)
  IO.println "Closure tests passed."

  -- 3. Cross-track Gate & Search checks (pgstore/gate.go & search.go parity)
  assertEq "row-level gate leaks readable backing projection of withheld closure; closure-aware blocks it and keeps unrelated"
    (sampleGateRowVsClosureAware) ([true, true], [false, true])
  assertEq "gate cap overflow fails closed"
    (sampleGateCapOverflowRejected) true
  assertEq "shared prerequisite is healthy outside W_up while faulted rule is inside W_up"
    ( closureHealthy mkSharedPrereqSnapshot sharedPrereqAnchor defaultTestBudgets
    , closureHealthy mkSharedPrereqSnapshot sharedRuleAnchor defaultTestBudgets )
    (true, false)
  IO.println "Gate tests passed."

  -- 4. Guard checks (exact parity with TestScopeDualityOnRunningExample in core/guard/guard_test.go)
  assertEq "RecordKind guard on runningExample: blocked=false, stepExecuted=4, calls=[]"
    (sampleGuardVerdict .record) (false, 4, [])
  assertEq "Dependency guard on runningExample: blocked=true, stepExecuted=3, calls=[3]"
    (sampleGuardVerdict .dependency) (true, 3, [3])
  assertEq "Task guard on runningExample: blocked=true, stepExecuted=1, calls=[1, 2, 3]"
    (sampleGuardVerdict .task) (true, 1, [1, 2, 3])
  assertEq "Task guard leaves intact rotate_logs (x1) alone"
    (sampleHealthyTaskAllowed) true
  IO.println "Guard tests passed."

  -- 5. Theoretical Optimizations checks
  assertEq "Polarized closure prevents bridge modifier contagion while keeping local modifier"
    (sampleBridgeStandardVsPolarized) (false, true)
  assertEq "Entry-level manifest avoids same-day co-tenancy false drop"
    (sampleSameDayRevVsEntryVis) (false, true)
  assertEq "100-day supersession chain collapses from 101 full nodes to 1 frontier node"
    (sample100DayFullVsFrontier) (101, 1)
  assertEq "Hybrid guard blocks aliased uncited destructive call while allowing validly cited destructive call"
    (sampleHybridAliasedBlockedVsCitedAllowed) (true, false)
  IO.println "Optimizations tests passed."

  -- 6. Lexical token boundary parity with core/guard/guard_test.go TestHasToken
  assertEq "hasToken exact word boundary suite (10/10 cases from Go TestHasToken)"
    [ hasToken "run restore_snapshot on db-1." "restore_snapshot"
    , hasToken "run restore_snapshot_v2" "restore_snapshot"
    , hasToken "cluster inventory-db-us-2" "inventory-db-us"
    , hasToken "cluster inventory-db-us." "inventory-db-us"
    , hasToken "cluster inventory-db-us, then" "inventory-db-us"
    , hasToken "x.db-1 y" "db-1"
    , hasToken "(db-1)" "db-1"
    , hasToken "aa db-1" "a"
    , hasToken "ü db-1" "db-1"
    , hasToken "üdb-1" "db-1"
    ]
    [true, false, false, false, true, false, true, false, true, false]
  assertEq "hasToken CJK & curly-quote punctuation boundary parity"
    [ hasToken "“db-1”" "db-1"
    , hasToken "执行—db-1…后" "db-1"
    , hasToken "部署→db-1。" "db-1"
    , hasToken "集群、db-1（测试）" "db-1"
    , hasToken "注意db-1。" "db-1"
    ]
    [true, true, true, true, false]
  IO.println "Token boundary tests passed."

  -- 7. Structured Primitives checks (pgstore/primitives.go parity)
  assertEq "pre-LIMIT timeline scan drops invisible s1/s3, keeps ordered visible page"
    (sampleTimelineScanPage) ["s2", "s4"]
  assertEq "paginated limit=1 scan yields [s2] and true-empty out-of-range scan yields []"
    (sampleTimelineScanPaginated) (["s2"], ([] : List String))
  assertEq "row-level count leaks faulted e1 (1) while closure-aware count is exact (0)"
    (sampleWithdrawnRowVsClosureAware) (1, 0)
  assertEq "per-bucket closure-aware counts sum to exact global total while row-level leaks f1"
    (sampleTwoDocPartitionCounts) ([1, 1], 2, 2, 3)
  assertEq "anchor-union compaction keeps intact merged entry visible (true) and withholds drifted constituent union (false)"
    (sampleCompactedHealthyVsDrifted) (true, false)
  IO.println "Primitives tests passed."
