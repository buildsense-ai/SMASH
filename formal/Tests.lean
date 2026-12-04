import SmashFormal

open SmashFormal.Hypergraph
open SmashFormal.Closure
open SmashFormal.Gate
open SmashFormal.Guard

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
#check @readDelivery_sound_and_closed

-- 3. Gate & Pre-LIMIT Search theorems (Invariant 2b & 2c)
#check @searchPreLimit_no_leak_and_nonempty
#check @searchPostLimit_can_false_empty
#check @gateClosureAware_sound_and_complete
#check @union_fast_path_sound
#check @rowLevel_leaks_while_closureAware_blocks

-- 4. Tool-Boundary Guard theorems (§3.3 & core/guard parity)
#check @withheld_contains_entire_faulted_closure
#check @dependency_guard_order_dependent
#check @task_guard_step_blocks_any_order
#check @task_guard_preserves_healthy_writes

-- 5. Axiom footprint audit (must use only standard Lean foundations, zero sorryAx)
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
#print axioms readDelivery_sound_and_closed
#print axioms searchPreLimit_no_leak_and_nonempty
#print axioms searchPostLimit_can_false_empty
#print axioms gateClosureAware_sound_and_complete
#print axioms union_fast_path_sound
#print axioms rowLevel_leaks_while_closureAware_blocks
#print axioms withheld_contains_entire_faulted_closure
#print axioms dependency_guard_order_dependent
#print axioms task_guard_step_blocks_any_order
#print axioms task_guard_preserves_healthy_writes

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
