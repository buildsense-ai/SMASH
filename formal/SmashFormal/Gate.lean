/-
  SmashFormal.Gate
  ================
  Formalization of Invariant 2(b) (Paginated Search Non-Leakage & No False Empty Pages,
  `pgstore/search.go`) and Invariant 2(c) (Cross-Track Closure-Aware Branch Gate `W^\uparrow_T`
  & Union Fast-Path Fallback, `pgstore/gate.go`).
-/

import SmashFormal.Closure

namespace SmashFormal.Gate

open SmashFormal.Closure

/-! ## 1. Invariant 2(b): Pre-`LIMIT` Provenance Filtering (`pgstore/search.go`) -/

/-- `FilterBeforeLimit` (symbol `FilterBeforeLimit` in `pgstore/search.go`): applies `Visible_T` strictly prior to `LIMIT`. -/
def searchPreLimit (matchesList : List α) (visible : α → Bool) (limit : Nat) : List α :=
  (matchesList.filter visible).take limit

/-- `FilterAfterLimit` ablation (symbol `FilterAfterLimit` in `pgstore/search.go`): takes `LIMIT` first, filters after. -/
def searchPostLimit (matchesList : List α) (visible : α → Bool) (limit : Nat) : List α :=
  (matchesList.take limit).filter visible

/-- **Invariant 2(b)**: Filtering by `Visible_T` before `LIMIT`:
    (1) never leaks an invisible/stale/withdrawn entry, and
    (2) never returns a false empty page when `limit > 0` and at least one visible match exists. -/
theorem searchPreLimit_no_leak_and_nonempty (matchesList : List α) (visible : α → Bool) (limit : Nat) :
    (∀ x ∈ searchPreLimit matchesList visible limit, visible x = true) ∧
    (0 < limit → (∃ x ∈ matchesList, visible x = true) → searchPreLimit matchesList visible limit ≠ []) := by
  refine ⟨?_, ?_⟩
  · intro x hx
    unfold searchPreLimit at hx
    have hmem : x ∈ matchesList.filter visible := List.mem_of_mem_take hx
    exact (List.mem_filter.mp hmem).2
  · intro hLim ⟨x, hxMem, hxVis⟩
    unfold searchPreLimit
    have hxFilt : x ∈ matchesList.filter visible := List.mem_filter.mpr ⟨hxMem, hxVis⟩
    cases hList : matchesList.filter visible with
    | nil =>
      rw [hList] at hxFilt
      nomatch hxFilt
    | cons y ys =>
      cases limit with
      | zero => omega
      | succ k =>
        simp

/-- **Ablation Witness (`FilterAfterLimit`)**: Post-`LIMIT` filtering can produce a false empty page
    (`[]`) even when `limit > 0` and visible matches exist, whereas `searchPreLimit` returns `[1]`. -/
theorem searchPostLimit_can_false_empty :
    ∃ (matchesList : List Nat) (visible : Nat → Bool) (limit : Nat),
      0 < limit ∧
      (∃ x ∈ matchesList, visible x = true) ∧
      searchPostLimit matchesList visible limit = [] ∧
      searchPreLimit matchesList visible limit = [1] := by
  refine ⟨[0, 1], (· == 1), 1, by omega, ⟨1, by simp, by decide⟩, by decide, by decide⟩

/-! ## 2. Invariant 2(c): Cross-Track Closure-Aware Gate `W*_T` (`pgstore/gate.go`) -/

/-- Gate mode (`pgstore.GateMode`). -/
inductive GateMode where
  | rowLevel
  | closureAware
  deriving DecidableEq, Repr

/-- Auxiliary recall candidate (Memory Branch hit) over `M`/`E`, identified by its projection. -/
structure Candidate where
  projectionId : String
  deriving DecidableEq, Repr

/-- Gate resource ceilings (`pgstore.GateLimits`). Exceeding any cap fails closed (`ErrGateCap`). -/
structure GateLimits where
  maxCandidates : Nat
  maxEntries    : Nat
  closure       : Budgets
  deriving DecidableEq, Repr

/-- Server-derived backing keys `K(c)` (backing-key walk inside `citingEntries`, `pgstore/gate.go`):
    Walks `c.projectionId`'s parent chain up to depth `< 16` (`rem = 15`), collecting
    `projectionId` and `sourceId` at each hop. -/
def collectBackingKeys (snap : Snapshot) (cur : String) : Nat → List String
  | 0 =>
    match snap.findProjection? cur with
    | none   => []
    | some p => [p.projectionId, p.sourceId]
  | rem + 1 =>
    match snap.findProjection? cur with
    | none   => []
    | some p =>
      let here := [p.projectionId, p.sourceId]
      match p.parentId with
      | none        => here
      | some parent => here ++ collectBackingKeys snap parent rem

def backingKeys (snap : Snapshot) (c : Candidate) : List String :=
  (collectBackingKeys snap c.projectionId 15).eraseDups

/-- Active head entries `A_T(sigma, c)` citing any key in `K(c)` at document-revision manifest
    granularity (`citingEntries` in `pgstore/gate.go`). -/
def citingEntries (snap : Snapshot) (c : Candidate) : List Anchor :=
  let keys := backingKeys snap c
  let headDocs := snap.heads.filter fun hd =>
    snap.manifests.any fun m =>
      m.doc == hd.doc && m.rev == hd.headRev &&
      match snap.findProjection? m.projectionId with
      | none   => false
      | some p => keys.contains p.projectionId || keys.contains p.sourceId
  let entries := snap.entries.filter fun e =>
    e.status == .active &&
    headDocs.any (fun hd => e.anchor.doc == hd.doc && e.anchor.rev == hd.headRev)
  (entries.map (·.anchor)).eraseDups

/-- `closureHealthy` (symbol `closureHealthy` in `pgstore/gate.go`):
    `true` iff `readClosure snap [e] b` succeeds; both `.withheld` and `.budgetExceeded` map to `false`. -/
def closureHealthy (snap : Snapshot) (e : Anchor) (b : Budgets) : Bool :=
  match readClosure snap [e] b with
  | .ok _ => true
  | _     => false

/-- Withheld set predicate `c ∈ W^\uparrow_T(sigma)` for cross-track candidate gating (Invariant 2c):
    `c` backs at least one active head entry whose required-disclosure closure fails staging,
    budget, or provenance re-proof.
    Note: this is the *own-closure* set (`W^\uparrow_T`, defined at entry level by `inWithheldUp`),
    distinct from the task guard's failing-closure union `W*_T` (`inWithheldUnion` below and
    `SmashFormal.Guard.withheldSet`). The two-set inclusion `W^\uparrow_T ⊆ W*_T` and strict
    proper inclusion `W^\uparrow_T ⊊ W*_T` on shared prerequisites are mechanized in
    `withheldUp_subset_withheldUnion` and `withheldUp_strict_subset_withheldUnion`. -/
def inWithheldStar (snap : Snapshot) (b : Budgets) (c : Candidate) : Prop :=
  ∃ e ∈ citingEntries snap c, closureHealthy snap e b = false

/-- Entry-level upward invalidation set `W^\uparrow_T`:
    stored entries `u ∈ snap.entries` whose own required-disclosure closure `readClosure snap [u] b`
    fails staging, budget, or provenance verification (`closureHealthy snap u b = false`). -/
def inWithheldUp (snap : Snapshot) (b : Budgets) (u : Anchor) : Prop :=
  (∃ se ∈ snap.entries, se.anchor = u) ∧ closureHealthy snap u b = false

/-- Entry-level failing-closure union `W*_T` (matching `Guard.withheldSet`):
    anchors lying inside `Cl_T({e})` for at least one entry `e ∈ W^\uparrow_T`. -/
def inWithheldUnion (snap : Snapshot) (b : Budgets) (u : Anchor) : Prop :=
  ∃ e : Anchor, inWithheldUp snap b e ∧ InClosureNodes snap [e] u

/-- **Two-Set Inclusion (`withheldUp_subset_withheldUnion`)**:
    For every snapshot `snap`, budget `b`, and anchor `u`,
    `W^\uparrow_T ⊆ W^*_T`: every entry whose own closure fails lies inside the failing-closure union. -/
theorem withheldUp_subset_withheldUnion (snap : Snapshot) (b : Budgets) (u : Anchor)
    (hu : inWithheldUp snap b u) :
    inWithheldUnion snap b u :=
  ⟨u, hu, InClosureNodes.seed (List.mem_singleton.mpr rfl)⟩

/-- Error returned when gate caps (`MaxCandidates` or `MaxEntries`) are exceeded; caller admits nothing. -/
inductive GateError where
  | capExceeded
  deriving DecidableEq, Repr

def distinctCitedEntries (snap : Snapshot) (cands : List Candidate) : List Anchor :=
  let visibleCands := cands.filter (fun c => projectionVisible snap c.projectionId)
  (visibleCands.foldl (fun acc c => acc ++ citingEntries snap c) []).eraseDups

/-- `Gate` (method `(*Store).Gate` in `pgstore/gate.go`):
    Evaluates all candidates in snapshot `snap` with fail-closed candidate and entry ceilings. -/
def gateEval (snap : Snapshot) (cands : List Candidate) (mode : GateMode)
    (lim : GateLimits) : Except GateError (List Bool) :=
  if cands.length > lim.maxCandidates then
    .error .capExceeded
  else
    match mode with
    | .rowLevel =>
      .ok (cands.map (fun c => projectionVisible snap c.projectionId))
    | .closureAware =>
      if (distinctCitedEntries snap cands).length > lim.maxEntries then
        .error .capExceeded
      else
        .ok <| cands.map fun c =>
          projectionVisible snap c.projectionId &&
          (citingEntries snap c).all (fun e => closureHealthy snap e lim.closure)

/-- **Invariant 2(c) (`gateClosureAware_sound_and_complete`)**:
    1. On cap overflow, `gateEval` fails closed (`.error .capExceeded`), returning no candidates.
    2. Whenever `gateEval snap cands .closureAware lim = .ok mask`, for every candidate `c` and
       its verdict `allow` (`(c, allow) ∈ cands.zip mask`):
       `allow = true ↔ (projectionVisible snap c.projectionId = true ∧ ¬ inWithheldStar snap lim.closure c)`.
       Thus **zero** candidates in `W^\uparrow_T` leak through the Branch, and **zero** healthy candidates
       are falsely dropped within gate caps (modulo document-revision manifest granularity). -/
theorem gateClosureAware_sound_and_complete (snap : Snapshot) (cands : List Candidate)
    (lim : GateLimits) {mask : List Bool}
    (hok : gateEval snap cands .closureAware lim = .ok mask) :
    mask.length = cands.length ∧
    ∀ p ∈ cands.zip mask,
      (p.2 = true ↔ (projectionVisible snap p.1.projectionId = true ∧
                     ¬ inWithheldStar snap lim.closure p.1)) := by
  unfold gateEval at hok
  by_cases hCandCap : cands.length > lim.maxCandidates
  · simp [hCandCap] at hok
  · simp only [hCandCap, ↓reduceIte] at hok
    by_cases hEntryCap : (distinctCitedEntries snap cands).length > lim.maxEntries
    · simp [hEntryCap] at hok
    · simp only [hEntryCap, ↓reduceIte] at hok
      injection hok with hMask
      subst hMask
      refine ⟨List.length_map .., ?_⟩
      intro p hp
      have hZipMap : ∀ (xs : List Candidate) (f : Candidate → Bool) (q : Candidate × Bool),
          q ∈ xs.zip (xs.map f) → q.2 = f q.1 := by
        intro xs f
        induction xs with
        | nil => intro _ h; nomatch h
        | cons x xs ih =>
          intro q hq
          simp only [List.map_cons, List.zip_cons_cons, List.mem_cons] at hq
          rcases hq with rfl | hrest
          · rfl
          · exact ih q hrest
      have hEq := hZipMap cands _ p hp
      rw [hEq]
      simp only [Bool.and_eq_true, List.all_eq_true, inWithheldStar, not_exists, not_and]
      constructor
      · intro ⟨hVis, hAll⟩
        refine ⟨hVis, ?_⟩
        intro e he hFalse
        rw [hAll e he] at hFalse
        nomatch hFalse
      · intro ⟨hVis, hNoBad⟩
        refine ⟨hVis, ?_⟩
        intro e he
        cases hCh : closureHealthy snap e lim.closure with
        | true  => rfl
        | false => exact False.elim (hNoBad e he hCh)

/-! ## 3. Appendix A.2 Union Fast-Path with Per-Entry Fallback -/

/-- Multi-seed union fast path with per-entry fallback (Appendix A.2 & `THEOREM_CODE_AUDIT.md` §2.4):
    Attempts one multi-seed `readClosure snap entries b` pass; if union fails (e.g. due to one
    faulted peer or combined budget overflow), isolates per entry so healthy closures suffer 0 drops. -/
def checkEntriesFastFallback (snap : Snapshot) (entries : List Anchor) (b : Budgets) : List Bool :=
  match readClosure snap entries b with
  | .ok _ => entries.map (fun _ => true)
  | _     => entries.map (fun e => closureHealthy snap e b)

/-- **Appendix A.2 Fast-Path Soundness (`union_fast_path_sound`)**:
    1. When the single-pass multi-seed union `readClosure snap entries b` succeeds with `payload`,
       every individual seed `e ∈ entries` has its entire closure `Cl_T({e})` contained in
       `payload.nodes` with every node active and provenance-verified (`Visible_T`).
    2. When the union fails (including union budget overflow), `checkEntriesFastFallback` degrades
       exact-per-entry to `closureHealthy snap e b`, guaranteeing zero false drops on healthy entries. -/
theorem union_fast_path_sound (snap : Snapshot) (entries : List Anchor) (b : Budgets) :
    (∀ payload, readClosure snap entries b = .ok payload →
      ∀ e ∈ entries, ∀ u, InClosureNodes snap [e] u →
        u ∈ payload.nodes ∧ entryLiveActive snap u = true ∧ revisionVisible snap u.doc u.rev = true) ∧
    (∀ e ∈ entries, closureHealthy snap e b = true →
      ∀ p ∈ entries.zip (checkEntriesFastFallback snap entries b), p.1 = e → p.2 = true) := by
  refine ⟨?_, ?_⟩
  · intro payload hok e he u huSingle
    obtain ⟨hNodesIff, _, hLiveVis, _, _, _, _⟩ := readClosure_all_or_nothing snap entries b hok
    have huMulti : InClosureNodes snap entries u :=
      inClosureNodes_mono_seeds (fun x hx => by
        rw [List.mem_singleton.mp hx]; exact he) huSingle
    have huMem : u ∈ payload.nodes := (hNodesIff u).mpr huMulti
    exact ⟨huMem, hLiveVis u huMem⟩
  · intro e _ hHealthy p hp hpEq
    unfold checkEntriesFastFallback at hp
    have zipMapLem : ∀ (xs : List Anchor) (f : Anchor → Bool) (q : Anchor × Bool),
        q ∈ xs.zip (xs.map f) → q.2 = f q.1 := by
      intro xs f
      induction xs with
      | nil => intro _ h; nomatch h
      | cons x xs ih =>
        intro q hq
        rcases List.mem_cons.mp hq with rfl | hr
        · rfl
        · exact ih q hr
    cases hUnion : readClosure snap entries b with
    | ok payload =>
      rw [hUnion] at hp
      exact zipMapLem entries (fun _ => true) p hp
    | withheld ws =>
      rw [hUnion] at hp
      rw [zipMapLem entries (fun x => closureHealthy snap x b) p hp, hpEq]
      exact hHealthy
    | budgetExceeded dim =>
      rw [hUnion] at hp
      rw [zipMapLem entries (fun x => closureHealthy snap x b) p hp, hpEq]
      exact hHealthy

/-! ## 4. Concrete Separation Fixture (`row_level_only` Leaks vs `closure_aware` Blocks) -/

/-- Snapshot extending `mkRunningSnapshot true` (`e4` drifted, `p_ok` intact) with an independent
    healthy document `d2/u1` backed by `p_unrel`. -/
def mkGateSnapshot : Snapshot :=
  let base := mkRunningSnapshot true
  { base with
    sources := base.sources ++ [{ sourceId := "s_unrel", content := "healthy-unrel-bytes" }]
  , projections := base.projections ++
      [{ projectionId := "p_unrel", sourceId := "s_unrel", sliceText := "healthy", digest := "H:healthy" }]
  , manifests := base.manifests ++ [{ doc := "d2", rev := 1, projectionId := "p_unrel" }]
  , heads := base.heads ++ [{ doc := "d2", headRev := 1 }]
  , entries := base.entries ++
      [{ anchor := { doc := "d2", rev := 1, eid := "u1" }, bodyBytes := 32, status := .active }]
  }

def defaultGateLimits : GateLimits :=
  { maxCandidates := 64, maxEntries := 64, closure := defaultTestBudgets }

def sampleGateRowVsClosureAware : List Bool × List Bool :=
  let cands : List Candidate := [{ projectionId := "p_ok" }, { projectionId := "p_unrel" }]
  let rowRes := match gateEval mkGateSnapshot cands .rowLevel defaultGateLimits with
    | .ok m => m | .error _ => []
  let caRes := match gateEval mkGateSnapshot cands .closureAware defaultGateLimits with
    | .ok m => m | .error _ => []
  (rowRes, caRes)

def sampleGateCapOverflowRejected : Bool :=
  let tinyLim := { defaultGateLimits with maxCandidates := 1 }
  let cands : List Candidate := [{ projectionId := "p_ok" }, { projectionId := "p_unrel" }]
  match gateEval mkGateSnapshot cands .closureAware tinyLim with
  | .error .capExceeded => true
  | .ok _               => false

local instance [DecidableEq ε] [DecidableEq α] : DecidableEq (Except ε α)
  | .error e₁, .error e₂ =>
    if h : e₁ = e₂ then isTrue (h ▸ rfl) else isFalse (fun heq => by injection heq with h'; exact h h')
  | .ok a₁, .ok a₂ =>
    if h : a₁ = a₂ then isTrue (h ▸ rfl) else isFalse (fun heq => by injection heq with h'; exact h h')
  | .error _, .ok _ => isFalse (fun h => nomatch h)
  | .ok _, .error _ => isFalse (fun h => nomatch h)

/-- Machine-checked separation theorem: on `mkGateSnapshot`, `p_ok` is individually provenance-valid
    so `GateMode.rowLevel` leaks it (`true`), whereas `GateMode.closureAware` blocks `p_ok` (`false`)
    because `Cl_T({e1})` contains drifted `e4`, while admitting unrelated healthy `p_unrel` (`true`). -/
theorem rowLevel_leaks_while_closureAware_blocks :
    gateEval mkGateSnapshot [{ projectionId := "p_ok" }, { projectionId := "p_unrel" }]
      .rowLevel defaultGateLimits = .ok [true, true] ∧
    gateEval mkGateSnapshot [{ projectionId := "p_ok" }, { projectionId := "p_unrel" }]
      .closureAware defaultGateLimits = .ok [false, true] := by
  decide

/-! ## 5. Two-Set Strict Separation Fixture (`W^\uparrow_T ⊊ W^*_T` on Shared Prerequisites) -/

def sharedRuleAnchor : Anchor := { doc := "d_bad", rev := 1, eid := "e_rule" }
def sharedPrereqAnchor : Anchor := { doc := "d_ok", rev := 1, eid := "e_prereq" }

/-- Minimal 2-entry snapshot demonstrating strict separation `W^\uparrow_T ⊊ W^*_T`:
    active rule `e_rule` (`d_bad@1`, drifted source `s_bad`) requires intact prerequisite
    `e_prereq` (`d_ok@1`, valid source `s_ok`). -/
def mkSharedPrereqSnapshot : Snapshot :=
  { sources :=
      [ { sourceId := "s_bad", content := "tampered-bad-bytes" }
      , { sourceId := "s_ok", content := "valid-prereq-bytes" }
      ]
  , projections :=
      [ { projectionId := "p_rule", sourceId := "s_bad", sliceText := "rule-slice", digest := "H:rule-slice" }
      , { projectionId := "p_prereq", sourceId := "s_ok", sliceText := "valid-prereq", digest := "H:valid-prereq" }
      ]
  , manifests :=
      [ { doc := "d_bad", rev := 1, projectionId := "p_rule" }
      , { doc := "d_ok", rev := 1, projectionId := "p_prereq" }
      ]
  , heads :=
      [ { doc := "d_bad", headRev := 1 }
      , { doc := "d_ok", headRev := 1 }
      ]
  , entries :=
      [ { anchor := sharedRuleAnchor, bodyBytes := 60, status := .active }
      , { anchor := sharedPrereqAnchor, bodyBytes := 40, status := .active }
      ]
  , links :=
      [ { kind := .requires, src := sharedRuleAnchor, dst := sharedPrereqAnchor } ]
  , hashFn := fun s => "H:" ++ s
  }

/-- **Constructive Strict Separation (`withheldUp_strict_subset_withheldUnion`)**:
    On `mkSharedPrereqSnapshot`, the shared prerequisite `e_prereq` is live and active,
    individually healthy (`¬ inWithheldUp`, hence readable & gate-admitted outside `W^\uparrow_T`),
    yet belongs to the failing-closure union `W^*_T` (`inWithheldUnion`) via faulted `e_rule`,
    establishing `W^\uparrow_T ⊊ W^*_T`. -/
theorem withheldUp_strict_subset_withheldUnion :
    entryLiveActive mkSharedPrereqSnapshot sharedPrereqAnchor = true ∧
    ¬ inWithheldUp mkSharedPrereqSnapshot defaultTestBudgets sharedPrereqAnchor ∧
    inWithheldUnion mkSharedPrereqSnapshot defaultTestBudgets sharedPrereqAnchor := by
  refine ⟨?_, ?_, ?_⟩
  · decide
  · intro hUp
    have hHealthy : closureHealthy mkSharedPrereqSnapshot sharedPrereqAnchor defaultTestBudgets = true := by
      decide
    rw [hUp.2] at hHealthy
    nomatch hHealthy
  · refine ⟨sharedRuleAnchor, ⟨⟨{ anchor := sharedRuleAnchor, bodyBytes := 60, status := .active }, ?_, ?_⟩, ?_⟩, ?_⟩
    · simp [mkSharedPrereqSnapshot]
    · rfl
    · decide
    · let edgeReq : Edge := { kind := .requires, src := sharedRuleAnchor, dst := sharedPrereqAnchor }
      have hSeed : InClosureNodes mkSharedPrereqSnapshot [sharedRuleAnchor] sharedRuleAnchor :=
        InClosureNodes.seed (List.mem_singleton.mpr rfl)
      have hEdge : edgeReq ∈ incidentDisclosureEdges mkSharedPrereqSnapshot sharedRuleAnchor := by
        decide
      exact InClosureNodes.edgeDst hSeed hEdge

end SmashFormal.Gate
