/-
  SmashFormal.Hypergraph
  ======================
  Formalization of Definition 1 (Agent Session Hypergraph `E`) and Section 3.2
  (Structured Backtrace Selection & Compaction Checkpoints) of the SMASH paper.

  Covers:
  1. Append-only directed session hypergraph `E = (V_E, H_E, F_E)` plus compaction
     checkpoint frontier links (`last_message_ref` / `frontier_refs`).
  2. Strict separation between parallel sibling outputs `Out(m)` and visible inputs `Vis(m)`
     (`parallel_sibling_not_visible`, `backtrace_excludes_parallel_siblings`).
  3. Strict separation between a post-compaction call's visible window `Vis(m')` and
     cross-compaction historical provenance reachability (`compaction_preserves_ancestor_reachability`).
  4. Strict causal acyclicity (`strict_reach_irreflexive`) across hyperedges, tool returns,
     and compaction checkpoints.
-/

namespace SmashFormal.Hypergraph

abbrev ArtifactId := Nat

/-- Immutable artifact kinds in `V_E` (Definition 1). -/
inductive ArtifactKind where
  | userMsg
  | assistantMsg
  | toolCall
  | toolResult
  | checkpoint
  | toolSchema
  deriving DecidableEq, Repr

/-- An immutable artifact node in `V_E`. -/
structure Artifact where
  id           : ArtifactId
  kind         : ArtifactKind
  /-- Normalized entity/argument tokens carried by this artifact (for §3.2 signal 1). -/
  entities     : List String := []
  /-- For `checkpoint` nodes: `last_message_ref` / `frontier_refs` anchoring compacted prefix ends. -/
  frontierRefs : List ArtifactId := []
  deriving DecidableEq, Repr

/-- A ReAct model invocation hyperedge `h_m = (Vis(m) -> Out(m))` in `H_E`. -/
structure Hyperedge where
  stepId  : Nat
  /-- Ordinal position at which step `m` emits `Out(m)`. -/
  emitPos : Nat
  vis     : List ArtifactId
  outs    : List ArtifactId
  deriving DecidableEq, Repr

/-- Paired directed function edge `(c -> r_c)` in `F_E` from a tool call to its tool result. -/
structure FunctionEdge where
  call   : ArtifactId
  result : ArtifactId
  deriving DecidableEq, Repr

/-- Directed compaction frontier link `(f -> cp)` anchoring pre-compaction frontier `f` to `cp`. -/
structure CheckpointEdge where
  frontier   : ArtifactId
  checkpoint : ArtifactId
  deriving DecidableEq, Repr

/-- Agent session hypergraph `E = (V_E, H_E, F_E)` with append-only ordinal `pos`. -/
structure SessionHypergraph where
  artifacts   : List Artifact
  pos         : ArtifactId → Nat
  hyperedges  : List Hyperedge
  funcEdges   : List FunctionEdge
  ckptEdges   : List CheckpointEdge
  deriving Nonempty

/-- Well-formed append-only session hypergraph invariants (Definition 1 & §2.2). -/
structure WellFormedHypergraph (g : SessionHypergraph) : Prop where
  /-- Every hyperedge emits at least one message or tool call (`Out(m)` non-empty). -/
  outs_nonempty : ∀ h ∈ g.hyperedges, h.outs ≠ []
  /-- Every artifact visible to `m` was appended strictly prior to `m`'s emission position. -/
  vis_before_emit : ∀ h ∈ g.hyperedges, ∀ v ∈ h.vis, g.pos v < h.emitPos
  /-- Every output emitted in `Out(m)` (including parallel sibling calls) is stamped at `emitPos`. -/
  outs_at_emit : ∀ h ∈ g.hyperedges, ∀ o ∈ h.outs, g.pos o = h.emitPos
  /-- Every output artifact has at most one producing hyperedge (`pm_hg_out` `UNIQUE`). -/
  outs_unique_producer :
    ∀ h₁ ∈ g.hyperedges, ∀ h₂ ∈ g.hyperedges, ∀ o : ArtifactId,
      o ∈ h₁.outs → o ∈ h₂.outs → h₁ = h₂
  /-- Every paired tool result is appended strictly after its originating tool call. -/
  func_monotone : ∀ e ∈ g.funcEdges, g.pos e.call < g.pos e.result
  /-- Function edges pair each tool call and each tool result uniquely (`pm_hg_fn_edges` `UNIQUE`). -/
  func_unique_endpoints :
    ∀ e₁ ∈ g.funcEdges, ∀ e₂ ∈ g.funcEdges,
      (e₁.call = e₂.call ∨ e₁.result = e₂.result) → e₁ = e₂
  /-- Every compaction checkpoint is appended strictly after the frontier artifacts it summarizes. -/
  ckpt_monotone : ∀ c ∈ g.ckptEdges, g.pos c.frontier < g.pos c.checkpoint

/-- One-step causal/provenance step in `E`:
    (1) hyperedge step `v ∈ Vis(m) -> o ∈ Out(m)`,
    (2) paired function return `(c -> r_c) ∈ F_E`, or
    (3) compaction frontier anchor `(f -> cp)`. -/
inductive StepEdge (g : SessionHypergraph) : ArtifactId → ArtifactId → Prop where
  | hyper (h : Hyperedge) (hm : h ∈ g.hyperedges) (u : ArtifactId) (hu : u ∈ h.vis)
      (v : ArtifactId) (hv : v ∈ h.outs) : StepEdge g u v
  | func (e : FunctionEdge) (he : e ∈ g.funcEdges) : StepEdge g e.call e.result
  | ckpt (c : CheckpointEdge) (hc : c ∈ g.ckptEdges) : StepEdge g c.frontier c.checkpoint

/-- Non-empty transitive causal/provenance reachability (`+`) in `E`. -/
inductive StrictReach (g : SessionHypergraph) : ArtifactId → ArtifactId → Prop where
  | single {u v : ArtifactId} : StepEdge g u v → StrictReach g u v
  | tail {u w v : ArtifactId} : StrictReach g u w → StepEdge g w v → StrictReach g u v

/-- Reflexive-transitive provenance reachability (`*`) in `E`. -/
inductive AncestorReach (g : SessionHypergraph) : ArtifactId → ArtifactId → Prop where
  | refl (u : ArtifactId) : AncestorReach g u u
  | step {u v : ArtifactId} : StrictReach g u v → AncestorReach g u v

/-- Theorem 1a: Parallel sibling outputs emitted in `Out(m)` are never in `Vis(m)`. -/
theorem parallel_sibling_not_visible {g : SessionHypergraph} (wf : WellFormedHypergraph g)
    {h : Hyperedge} (hh : h ∈ g.hyperedges) {o : ArtifactId} (ho : o ∈ h.outs) :
    o ∉ h.vis := by
  intro hvis
  have hlt : g.pos o < h.emitPos := wf.vis_before_emit h hh o hvis
  have heq : g.pos o = h.emitPos := wf.outs_at_emit h hh o ho
  omega

/-- Look up artifact metadata by ID. -/
def findArtifact? (g : SessionHypergraph) (id : ArtifactId) : Option Artifact :=
  g.artifacts.find? (fun a => a.id == id)

/-- Look up hyperedge by `stepId`. -/
def findHyperedge? (g : SessionHypergraph) (stepId : Nat) : Option Hyperedge :=
  g.hyperedges.find? (fun h => h.stepId == stepId)

/-- Visible artifact IDs of step `stepId`. -/
def stepVisibleIds (g : SessionHypergraph) (stepId : Nat) : List ArtifactId :=
  match findHyperedge? g stepId with
  | none   => []
  | some h => h.vis

/-- Structured backtrace candidate filter (§3.2 signals 1–3):
    Selects visible `toolResult` artifacts from `Vis(m)` that share at least one normalized
    entity/argument key with `queryEntities` (when `queryEntities` is non-empty), strictly
    respecting `Vis(m)` visibility boundaries (and thus automatically excluding `Out(m)` siblings). -/
def backtraceCandidates (g : SessionHypergraph) (stepId : Nat)
    (queryEntities : List String) : List ArtifactId :=
  match findHyperedge? g stepId with
  | none   => []
  | some h =>
    h.vis.filter fun vid =>
      match findArtifact? g vid with
      | none   => false
      | some a =>
        a.kind == ArtifactKind.toolResult &&
        (queryEntities.isEmpty || queryEntities.any (fun q => a.entities.contains q))

private theorem findHyperedge_mem {g : SessionHypergraph} {stepId : Nat} {h : Hyperedge}
    (hf : findHyperedge? g stepId = some h) : h ∈ g.hyperedges := by
  exact List.mem_of_find?_eq_some hf

/-- Theorem 1b: Structured backtrace at step `m` never includes any parallel sibling output of `m`. -/
theorem backtrace_excludes_parallel_siblings {g : SessionHypergraph} (wf : WellFormedHypergraph g)
    {stepId : Nat} {h : Hyperedge} (hf : findHyperedge? g stepId = some h)
    {o : ArtifactId} (ho : o ∈ h.outs) (queryEntities : List String) :
    o ∉ backtraceCandidates g stepId queryEntities := by
  simp only [backtraceCandidates, hf, List.mem_filter]
  intro ⟨hvis, _⟩
  exact parallel_sibling_not_visible wf (findHyperedge_mem hf) ho hvis

/-- Every single step strictly increases `g.pos`. -/
theorem step_edge_lt_pos {g : SessionHypergraph} (wf : WellFormedHypergraph g)
    {u v : ArtifactId} (hs : StepEdge g u v) : g.pos u < g.pos v := by
  cases hs with
  | hyper h hm u hu v hv =>
    have h1 := wf.vis_before_emit h hm u hu
    have h2 := wf.outs_at_emit h hm v hv
    omega
  | func e he =>
    exact wf.func_monotone e he
  | ckpt c hc =>
    exact wf.ckpt_monotone c hc

/-- Transitive reachability strictly increases `g.pos`. -/
theorem strict_reach_lt_pos {g : SessionHypergraph} (wf : WellFormedHypergraph g)
    {u v : ArtifactId} (hr : StrictReach g u v) : g.pos u < g.pos v := by
  induction hr with
  | single hs => exact step_edge_lt_pos wf hs
  | tail _ hs ih =>
    have h2 := step_edge_lt_pos wf hs
    omega

/-- Theorem 2: Strict causal/provenance reachability in `E` is irreflexive (DAG invariant). -/
theorem strict_reach_irreflexive {g : SessionHypergraph} (wf : WellFormedHypergraph g)
    (v : ArtifactId) : ¬ StrictReach g v v := by
  intro hr
  have hlt := strict_reach_lt_pos wf hr
  omega

/-- Theorem 3: Compaction checkpoints separate active context window bytes from historical
    provenance reachability (§2.2): even when pre-compaction artifact `u` is outside `hPost.vis`,
    if `u` reaches frontier artifact `f` (`AncestorReach g u f`), `(f -> cp)` is anchored in
    `ckptEdges`, and `cp ∈ hPost.vis`, then every post-compaction output `oPost ∈ hPost.outs`
    retains strict provenance reachability from `u` (`StrictReach g u oPost`), while `u ∉ hPost.vis`. -/
theorem compaction_preserves_ancestor_reachability {g : SessionHypergraph}
    {u : ArtifactId} {c : CheckpointEdge} (hc : c ∈ g.ckptEdges)
    (huf : AncestorReach g u c.frontier)
    {hPost : Hyperedge} (hh : hPost ∈ g.hyperedges)
    (hcpVis : c.checkpoint ∈ hPost.vis)
    (huNotVis : u ∉ hPost.vis)
    {oPost : ArtifactId} (ho : oPost ∈ hPost.outs) :
    u ∉ hPost.vis ∧ StrictReach g u oPost := by
  refine ⟨huNotVis, ?_⟩
  have hCkptStep : StepEdge g c.frontier c.checkpoint := StepEdge.ckpt c hc
  have hPostStep : StepEdge g c.checkpoint oPost :=
    StepEdge.hyper hPost hh c.checkpoint hcpVis oPost ho
  cases huf with
  | refl =>
    exact StrictReach.tail (StrictReach.single hCkptStep) hPostStep
  | step hStrict =>
    exact StrictReach.tail (StrictReach.tail hStrict hCkptStep) hPostStep

/-- Executable boolean reachability over `g` (bounded by `g.artifacts.length + 1` hops) for testing. -/
def oneStepSuccessors (g : SessionHypergraph) (u : ArtifactId) : List ArtifactId :=
  let viaHyper := g.hyperedges.foldl (fun acc h =>
    if h.vis.contains u then acc ++ h.outs else acc) []
  let viaFunc := g.funcEdges.foldl (fun acc e =>
    if e.call == u then acc ++ [e.result] else acc) []
  let viaCkpt := g.ckptEdges.foldl (fun acc c =>
    if c.frontier == u then acc ++ [c.checkpoint] else acc) []
  (viaHyper ++ viaFunc ++ viaCkpt).eraseDups

def reachesBool (g : SessionHypergraph) (src dst : ArtifactId) : Bool :=
  let rec loop (fuel : Nat) (frontier visited : List ArtifactId) : Bool :=
    match fuel with
    | 0 => false
    | fuel' + 1 =>
      if frontier.contains dst then true
      else
        let visited' := (visited ++ frontier).eraseDups
        let next := (frontier.foldl (fun acc u => acc ++ oneStepSuccessors g u) []).filter
          (fun v => !visited'.contains v)
        if next.isEmpty then false
        else loop fuel' next.eraseDups visited'
  let init := oneStepSuccessors g src
  loop (g.artifacts.length + 2) init [src]

/-- Concrete compacted session fixture with parallel tool calls and checkpoint frontier. -/
def sampleCompactedSession : SessionHypergraph :=
  { artifacts :=
      [ { id := 0, kind := .userMsg, entities := ["acct-7"] }
      , { id := 1, kind := .toolCall, entities := ["acct-7"] }
      , { id := 2, kind := .toolCall, entities := ["other"] }
      , { id := 3, kind := .toolResult, entities := ["acct-7"] }
      , { id := 4, kind := .toolResult, entities := ["other"] }
      , { id := 5, kind := .checkpoint, frontierRefs := [3, 4] }
      , { id := 6, kind := .toolCall, entities := ["acct-7"] }
      ]
  , pos := fun
      | 0 => 0
      | 1 => 1
      | 2 => 1  -- parallel sibling emitted at same step m0 (`emitPos = 1`)
      | 3 => 2
      | 4 => 3
      | 5 => 4
      | 6 => 5
      | n => n
  , hyperedges :=
      [ { stepId := 0, emitPos := 1, vis := [0], outs := [1, 2] }
      , { stepId := 1, emitPos := 5, vis := [5], outs := [6] }
      ]
  , funcEdges :=
      [ { call := 1, result := 3 }
      , { call := 2, result := 4 }
      ]
  , ckptEdges :=
      [ { frontier := 3, checkpoint := 5 }
      , { frontier := 4, checkpoint := 5 }
      ]
  }

/-- Machine-checked proof that `sampleCompactedSession` satisfies `WellFormedHypergraph`. -/
theorem sampleCompactedSession_wellFormed : WellFormedHypergraph sampleCompactedSession := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h hh
    simp [sampleCompactedSession] at hh
    rcases hh with rfl | rfl <;> simp
  · intro h hh v hv
    simp [sampleCompactedSession] at hh
    rcases hh with rfl | rfl <;> simp at hv <;> subst hv <;> decide
  · intro h hh o ho
    simp [sampleCompactedSession] at hh
    rcases hh with rfl | rfl <;> simp at ho
    · rcases ho with rfl | rfl <;> decide
    · subst ho; decide
  · intro h₁ hh₁ h₂ hh₂ o ho₁ ho₂
    simp [sampleCompactedSession] at hh₁ hh₂
    rcases hh₁ with rfl | rfl <;> rcases hh₂ with rfl | rfl
    · rfl
    · simp at ho₁ ho₂
      subst ho₂
      rcases ho₁ with h | h <;> cases h
    · simp at ho₁ ho₂
      subst ho₁
      rcases ho₂ with h | h <;> cases h
    · rfl
  · intro e he
    simp [sampleCompactedSession] at he
    rcases he with rfl | rfl <;> decide
  · intro e₁ he₁ e₂ he₂ hEq
    simp [sampleCompactedSession] at he₁ he₂
    rcases he₁ with rfl | rfl <;> rcases he₂ with rfl | rfl
    · rfl
    · simp at hEq
    · simp at hEq
    · rfl
  · intro c hc
    simp [sampleCompactedSession] at hc
    rcases hc with rfl | rfl <;> decide

/-!
  Subsection A: Intra-Session Rewound Branch Isolation & `$0` Contrastive Visibility Diffs
  ========================================================================================
  Models intra-session branch rewinds / abandoned tool trajectories within an append-only
  `SessionHypergraph` without mutating historical records, plus `$0` contrastive visibility
  diffs between an active retry hyperedge and an inactive rewound hyperedge.
-/

/-- Branch activity status of a model invocation step in an append-only session log. -/
inductive BranchState where
  | active
  | inactive
  deriving DecidableEq, Repr

/-- Branch-status annotation over hyperedge `stepId`s. -/
abbrev BranchAnnotation := Nat → BranchState

/-- Branch-filtered visible artifact IDs of step `stepId`:
    returns `h.vis` when `branchOf stepId == BranchState.active`, else `[]`. -/
def activeStepVisibleIds (g : SessionHypergraph) (branchOf : Nat → BranchState)
    (stepId : Nat) : List ArtifactId :=
  match findHyperedge? g stepId with
  | none   => []
  | some h => if branchOf stepId == BranchState.active then h.vis else []

/-- True iff `oid` is emitted in `Out(h)` by a hyperedge `h` on an `active` branch. -/
def isActiveProducer (g : SessionHypergraph) (branchOf : Nat → BranchState)
    (oid : ArtifactId) : Bool :=
  g.hyperedges.any (fun h => h.outs.contains oid && (branchOf h.stepId == BranchState.active))

/-- Branch-aware structured backtrace candidate filter:
    restricts `backtraceCandidates` to active query steps and excludes candidate artifacts
    whose producing hyperedge (directly via `Out(h)` or via its paired originating tool call
    in `F_E`) is `inactive`. -/
def activeBacktraceCandidates (g : SessionHypergraph) (branchOf : Nat → BranchState)
    (stepId : Nat) (queryEntities : List String) : List ArtifactId :=
  if branchOf stepId == BranchState.active then
    (backtraceCandidates g stepId queryEntities).filter fun vid =>
      if g.hyperedges.any (fun h => h.outs.contains vid) then
        isActiveProducer g branchOf vid
      else
        g.funcEdges.any (fun e => e.result == vid && isActiveProducer g branchOf e.call)
  else
    []

/-- `$0` contrastive visibility diff `Vis(h_pos) \ Vis(h_neg)` isolating post-divergence
    positive preconditions visible to `h_pos` that were absent from `h_neg`. -/
def contrastPositiveVisDiff (posVis negVis : List ArtifactId) : List ArtifactId :=
  posVis.filter (fun v => !negVis.contains v)

/-- Inactive steps expose an empty active visibility set. -/
theorem activeStepVisibleIds_eq_nil_of_inactive (g : SessionHypergraph)
    (branchOf : Nat → BranchState) {stepId : Nat}
    (h_inact : branchOf stepId = BranchState.inactive) :
    activeStepVisibleIds g branchOf stepId = [] := by
  unfold activeStepVisibleIds
  cases findHyperedge? g stepId with
  | none => rfl
  | some h => simp [h_inact]

/-- Active steps expose the exact underlying `stepVisibleIds`. -/
theorem activeStepVisibleIds_eq_of_active (g : SessionHypergraph)
    (branchOf : Nat → BranchState) {stepId : Nat}
    (h_act : branchOf stepId = BranchState.active) :
    activeStepVisibleIds g branchOf stepId = stepVisibleIds g stepId := by
  unfold activeStepVisibleIds stepVisibleIds
  cases findHyperedge? g stepId with
  | none => rfl
  | some h => simp [h_act]

/-- Theorem 4a: Unique output ownership (`outs_unique_producer`) guarantees that no output `o`
    emitted by an `inactive` rewound hyperedge `h_dead` can ever be claimed by an `active`
    producing hyperedge. -/
theorem active_backtrace_excludes_inactive_outputs {g : SessionHypergraph}
    (wf : WellFormedHypergraph g) {branchOf : Nat → BranchState}
    {h_dead : Hyperedge} (hh_dead : h_dead ∈ g.hyperedges)
    (h_inact : branchOf h_dead.stepId = BranchState.inactive)
    {o : ArtifactId} (ho : o ∈ h_dead.outs) :
    isActiveProducer g branchOf o = false := by
  unfold isActiveProducer
  rw [Bool.eq_false_iff]
  intro hAny
  rw [List.any_eq_true] at hAny
  rcases hAny with ⟨h, hh, hCond⟩
  rw [Bool.and_eq_true] at hCond
  rcases hCond with ⟨hMemBool, hActBool⟩
  simp at hMemBool
  have hEq : h = h_dead := wf.outs_unique_producer h hh h_dead hh_dead o hMemBool ho
  subst hEq
  rw [h_inact] at hActBool
  cases hActBool

/-- Corollary 4a': Any direct output `o ∈ h_dead.outs` of an inactive hyperedge is excluded
    from `activeBacktraceCandidates` at every step. -/
theorem active_backtrace_candidates_excludes_inactive_outputs {g : SessionHypergraph}
    (wf : WellFormedHypergraph g) {branchOf : Nat → BranchState}
    {h_dead : Hyperedge} (hh_dead : h_dead ∈ g.hyperedges)
    (h_inact : branchOf h_dead.stepId = BranchState.inactive)
    {o : ArtifactId} (ho : o ∈ h_dead.outs)
    (stepId : Nat) (queryEntities : List String) :
    o ∉ activeBacktraceCandidates g branchOf stepId queryEntities := by
  unfold activeBacktraceCandidates
  split
  · simp only [List.mem_filter]
    intro ⟨_, hKeep⟩
    have hHasOut : g.hyperedges.any (fun h => h.outs.contains o) = true := by
      rw [List.any_eq_true]
      exact ⟨h_dead, hh_dead, by simp [ho]⟩
    simp only [hHasOut, ↓reduceIte] at hKeep
    have hFalse := active_backtrace_excludes_inactive_outputs wf hh_dead h_inact ho
    rw [hFalse] at hKeep
    cases hKeep
  · simp

/-- Corollary 4a'': Any paired tool result `e.result` (`e ∈ g.funcEdges`) whose originating
    call `e.call ∈ h_dead.outs` belongs to an inactive hyperedge (and where `e.result` is not
    itself a hyperedge output) is also excluded from `activeBacktraceCandidates`. -/
theorem active_backtrace_candidates_excludes_inactive_results {g : SessionHypergraph}
    (wf : WellFormedHypergraph g) {branchOf : Nat → BranchState}
    {h_dead : Hyperedge} (hh_dead : h_dead ∈ g.hyperedges)
    (h_inact : branchOf h_dead.stepId = BranchState.inactive)
    {e : FunctionEdge} (he : e ∈ g.funcEdges) (hCall : e.call ∈ h_dead.outs)
    (hNotDirectOut : ∀ h ∈ g.hyperedges, e.result ∉ h.outs)
    (stepId : Nat) (queryEntities : List String) :
    e.result ∉ activeBacktraceCandidates g branchOf stepId queryEntities := by
  unfold activeBacktraceCandidates
  split
  · simp only [List.mem_filter]
    intro ⟨_, hKeep⟩
    have hNoOut : g.hyperedges.any (fun h => h.outs.contains e.result) = false := by
      rw [Bool.eq_false_iff]
      intro hAny
      rw [List.any_eq_true] at hAny
      rcases hAny with ⟨h, hh, hMem⟩
      simp at hMem
      exact hNotDirectOut h hh hMem
    rw [hNoOut] at hKeep
    simp only [Bool.false_eq_true, ↓reduceIte, List.any_eq_true, Bool.and_eq_true] at hKeep
    rcases hKeep with ⟨e', he', hResEq, hCallAct⟩
    simp at hResEq
    have hEdgeEq : e' = e := wf.func_unique_endpoints e' he' e he (Or.inr hResEq)
    subst hEdgeEq
    have hFalse := active_backtrace_excludes_inactive_outputs wf hh_dead h_inact hCall
    rw [hFalse] at hCallAct
    cases hCallAct
  · simp

/-- Exact membership characterization of `contrastPositiveVisDiff`: isolates post-divergence
    positive visible inputs `v ∈ posVis` that were not visible in `negVis`. -/
theorem mem_contrastPositiveVisDiff_iff {posVis negVis : List ArtifactId} {v : ArtifactId} :
    v ∈ contrastPositiveVisDiff posVis negVis ↔ v ∈ posVis ∧ v ∉ negVis := by
  simp [contrastPositiveVisDiff]

/-- Theorem 4b: Same-prefix rewound branch contrastive diff `Vis(h_pos) \ Vis(h_neg)` excludes
    both parallel sibling outputs `o ∈ Out(h_pos)` and shared prefix clutter `p ∈ Vis(h_pos) ∩ Vis(h_neg)`. -/
theorem rewound_branch_contrast_excludes_siblings {g : SessionHypergraph}
    (wf : WellFormedHypergraph g)
    {h_pos h_neg : Hyperedge} (hh_pos : h_pos ∈ g.hyperedges) (_hh_neg : h_neg ∈ g.hyperedges)
    {o : ArtifactId} (ho : o ∈ h_pos.outs)
    {p : ArtifactId} (_hp_pos : p ∈ h_pos.vis) (hp_neg : p ∈ h_neg.vis) :
    o ∉ contrastPositiveVisDiff h_pos.vis h_neg.vis ∧
    p ∉ contrastPositiveVisDiff h_pos.vis h_neg.vis := by
  refine ⟨?_, ?_⟩
  · rw [mem_contrastPositiveVisDiff_iff]
    intro ⟨hVis, _⟩
    exact parallel_sibling_not_visible wf hh_pos ho hVis
  · rw [mem_contrastPositiveVisDiff_iff]
    intro ⟨_, hNotNeg⟩
    exact hNotNeg hp_neg

/-!
  Subsection B: Hierarchical Subagent Delegation Hypergraphs (`c ->> E_child`)
  ============================================================================
  Extends `SessionHypergraph` with cross-session subagent delegation edges connecting a
  parent tool call `parentCall` to a child subagent's terminal output `childTerminal` and
  returning to `parentResult`, proving global causal acyclicity alongside strict parent
  `Vis(m)` isolation and cross-delegation provenance reachability.
-/

/-- Directed subagent delegation boundary connecting `parentCall -> childTerminal -> parentResult`. -/
structure DelegationEdge where
  parentCall    : ArtifactId
  childTerminal : ArtifactId
  parentResult  : ArtifactId
  deriving DecidableEq, Repr

/-- Multi-session hierarchical hypergraph wrapping `base : SessionHypergraph` with per-artifact
    session ownership `sessionOf` and subagent delegation boundaries `delegations`. -/
structure HierarchicalHypergraph where
  base        : SessionHypergraph
  sessionOf   : ArtifactId → Nat
  delegations : List DelegationEdge
  deriving Nonempty

/-- Well-formedness invariants for hierarchical subagent delegation hypergraphs. -/
structure WellFormedHierarchicalHypergraph (hg : HierarchicalHypergraph) : Prop where
  /-- Underlying flat artifact/hyperedge/function/checkpoint invariants hold on `hg.base`. -/
  base_wf : WellFormedHypergraph hg.base
  /-- Child subagent terminal artifact is emitted strictly after the spawning parent tool call. -/
  deleg_call_to_child : ∀ d ∈ hg.delegations, hg.base.pos d.parentCall < hg.base.pos d.childTerminal
  /-- Parent delegation tool result is recorded strictly after the child terminal output. -/
  deleg_child_to_result : ∀ d ∈ hg.delegations, hg.base.pos d.childTerminal < hg.base.pos d.parentResult
  /-- Session-scoped direct visibility: every model call's `Vis(m)` contains only artifacts
      belonging to the same session scope as `Out(m)`. -/
  vis_session_scoped :
    ∀ h ∈ hg.base.hyperedges, ∀ o ∈ h.outs, ∀ v ∈ h.vis, hg.sessionOf v = hg.sessionOf o

/-- One-step causal/provenance step in a hierarchical hypergraph:
    lifts `StepEdge hg.base` with subagent spawn (`delegCall`) and return (`delegReturn`). -/
inductive HierStepEdge (hg : HierarchicalHypergraph) : ArtifactId → ArtifactId → Prop where
  | base {u v : ArtifactId} : StepEdge hg.base u v → HierStepEdge hg u v
  | delegCall (d : DelegationEdge) (hd : d ∈ hg.delegations) :
      HierStepEdge hg d.parentCall d.childTerminal
  | delegReturn (d : DelegationEdge) (hd : d ∈ hg.delegations) :
      HierStepEdge hg d.childTerminal d.parentResult

/-- Non-empty transitive causal/provenance reachability (`+`) across hierarchical delegations. -/
inductive HierStrictReach (hg : HierarchicalHypergraph) : ArtifactId → ArtifactId → Prop where
  | single {u v : ArtifactId} : HierStepEdge hg u v → HierStrictReach hg u v
  | tail {u w v : ArtifactId} :
      HierStrictReach hg u w → HierStepEdge hg w v → HierStrictReach hg u v

/-- Reflexive-transitive provenance reachability (`*`) across hierarchical delegations. -/
inductive HierAncestorReach (hg : HierarchicalHypergraph) : ArtifactId → ArtifactId → Prop where
  | refl (u : ArtifactId) : HierAncestorReach hg u u
  | step {u v : ArtifactId} : HierStrictReach hg u v → HierAncestorReach hg u v

/-- Theorem 5a: Every hierarchical step (intra-session or cross-delegation) strictly increases `pos`. -/
theorem hier_step_pos_strict {hg : HierarchicalHypergraph}
    (wf : WellFormedHierarchicalHypergraph hg) {u v : ArtifactId}
    (hs : HierStepEdge hg u v) : hg.base.pos u < hg.base.pos v := by
  cases hs with
  | base hBase => exact step_edge_lt_pos wf.base_wf hBase
  | delegCall d hd => exact wf.deleg_call_to_child d hd
  | delegReturn d hd => exact wf.deleg_child_to_result d hd

/-- Theorem 5b: Transitive hierarchical reachability strictly increases `pos`. -/
theorem hier_strict_reach_pos_lt {hg : HierarchicalHypergraph}
    (wf : WellFormedHierarchicalHypergraph hg) {u v : ArtifactId}
    (hr : HierStrictReach hg u v) : hg.base.pos u < hg.base.pos v := by
  induction hr with
  | single hs => exact hier_step_pos_strict wf hs
  | tail _ hs ih =>
    have h2 := hier_step_pos_strict wf hs
    omega

/-- Theorem 5c: Hierarchical subagent delegation preserves global causal acyclicity (DAG invariant). -/
theorem hier_strict_reach_irreflexive {hg : HierarchicalHypergraph}
    (wf : WellFormedHierarchicalHypergraph hg) :
    ∀ u : ArtifactId, ¬ HierStrictReach hg u u := by
  intro u hr
  have hlt := hier_strict_reach_pos_lt wf hr
  omega

/-- Theorem 5d: Subagent delegation isolates intermediate child-session turns from parent `Vis(m)`
    while preserving end-to-end provenance reachability: any child-session evidence `w`
    (`hg.sessionOf w ≠ hg.sessionOf o`) reaching `d.childTerminal` never pollutes `h.vis`,
    yet strictly reaches parent output `o ∈ h.outs` whenever `d.parentResult ∈ h.vis`. -/
theorem delegation_isolates_child_vis_yet_reaches_parent {hg : HierarchicalHypergraph}
    (wf : WellFormedHierarchicalHypergraph hg) :
    ∀ h ∈ hg.base.hyperedges, ∀ o ∈ h.outs, ∀ d ∈ hg.delegations, ∀ w : ArtifactId,
      hg.sessionOf w ≠ hg.sessionOf o →
      HierAncestorReach hg w d.childTerminal →
      d.parentResult ∈ h.vis →
      (w ∉ h.vis ∧ HierStrictReach hg w o) := by
  intro h hh o ho d hd w hSessNe hAnc hdVis
  refine ⟨?_, ?_⟩
  · intro hwVis
    exact hSessNe (wf.vis_session_scoped h hh o ho w hwVis)
  · have hRet : HierStepEdge hg d.childTerminal d.parentResult :=
      HierStepEdge.delegReturn d hd
    have hParent : HierStepEdge hg d.parentResult o :=
      HierStepEdge.base (StepEdge.hyper h hh d.parentResult hdVis o ho)
    cases hAnc with
    | refl =>
      exact HierStrictReach.tail (HierStrictReach.single hRet) hParent
    | step hStrict =>
      exact HierStrictReach.tail (HierStrictReach.tail hStrict hRet) hParent

end SmashFormal.Hypergraph
