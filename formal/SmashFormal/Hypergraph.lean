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

end SmashFormal.Hypergraph
