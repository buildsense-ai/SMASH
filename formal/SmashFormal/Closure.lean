/-
  SmashFormal.Closure
  ===================
  Formalization of:
  - Definition 2 (`def:closure`): Required-disclosure closure `Cl_T(S)`
  - Snapshot provenance `Visible_T` with depth-16 lineage bound (`pm_projection_reason` / Invariant 2a)
  - Least fixed point, weak-link exclusion, seed-union additivity, and link-set monotonicity /
    error bracketing (`rem:asymmetry`)
  - Algorithm 1 (`alg:closure` / `pgstore/closure.go`) & Invariant 1 (`inv:closure`):
    Bounded deduplicating BFS termination (`<= B_V` expansions on cyclic/diamond graphs),
    all-or-nothing condition preservation (`readClosure_all_or_nothing`), and multi-seed
    `partial_withheld` delivery (`readDelivery_sound_and_closed`).
-/

namespace SmashFormal.Closure

/-- Pinned diary entry coordinate `(doc, rev, eid)` matching `pgstore.Anchor`. -/
structure Anchor where
  doc : String
  rev : Nat
  eid : String
  deriving DecidableEq, Repr

/-- Typed cross-entry link kinds (`pm_links.kind` in `pgstore/schema.sql`). -/
inductive LinkKind where
  | requires
  | corrects
  | supplements
  | related
  | continues
  | derivedFrom
  | used
  deriving DecidableEq, Repr

/-- Only `requires`, `corrects`, and `supplements` enter `Cl_T(S)` (Definition 2). -/
def LinkKind.isRequiredDisclosure : LinkKind → Bool
  | .requires | .corrects | .supplements => true
  | .related | .continues | .derivedFrom | .used => false

/-- Symmetric incident disclosure kinds (`corrects`, `supplements`). -/
def LinkKind.isBidirectionalDisclosure : LinkKind → Bool
  | .corrects | .supplements => true
  | _ => false

/-- Directed typed edge between pinned anchors. -/
structure Edge where
  kind : LinkKind
  src  : Anchor
  dst  : Anchor
  deriving DecidableEq, Repr

/-- Stored link row in `pm_links`: lives in `(src.doc, src.rev)` from `src.eid` to `dst`. -/
abbrev StoredLink := Edge

/-- Entry lifecycle status (`pm_entries.status`). -/
inductive EntryStatus where
  | active
  | withdrawn
  deriving DecidableEq, Repr

/-- Stored entry row in `pm_entries`. -/
structure StoredEntry where
  anchor    : Anchor
  bodyBytes : Nat
  status    : EntryStatus
  deriving DecidableEq, Repr

/-- Document head pointer in `pm_documents`. -/
structure DocHead where
  doc     : String
  headRev : Nat
  deriving DecidableEq, Repr

/-- Raw execution/session source in `pm_sources` (Layer `E`/`M0`). -/
structure SourceRecord where
  sourceId  : String
  content   : String
  withdrawn : Bool := false
  deriving DecidableEq, Repr

/-- Source-backed projection in `pm_projections` (Layer `M0`/`M`). -/
structure ProjectionRecord where
  projectionId : String
  sourceId     : String
  parentId     : Option String := none
  sliceText    : String
  digest       : String
  deriving DecidableEq, Repr

/-- Document-revision source manifest row (`pm_manifest`). -/
structure ManifestItem where
  doc          : String
  rev          : Nat
  projectionId : String
  deriving DecidableEq, Repr

/-- Reasons a provenance check (`Visible_T`) or entry liveness check fails. -/
inductive WithheldReason where
  | missingEntry
  | entryRemoved
  | entryRetired
  | missingRevision
  | missingProjection
  | missingSource
  | withdrawnSource
  | contentDrift
  | depthExceeded
  deriving DecidableEq, Repr

/-- Withheld item identifier + reason code (carries no body/title text). -/
structure WithheldItem where
  doc    : String
  rev    : Nat
  eid    : String
  reason : WithheldReason
  deriving DecidableEq, Repr

/-- Budget dimensions (`B_V, B_E, B_doc, B_bytes`). -/
inductive BudgetDim where
  | nodes
  | edges
  | docBytes
  | encodedBytes
  deriving DecidableEq, Repr

/-- Explicit budgets for a single closure read (`pgstore.Budgets`). -/
structure Budgets where
  nodes        : Nat
  edges        : Nat
  docBytes     : Nat
  encodedBytes : Nat
  deriving DecidableEq, Repr

/-- Consistent read-only `REPEATABLE READ` snapshot `T`. -/
structure Snapshot where
  sources      : List SourceRecord
  projections  : List ProjectionRecord
  manifests    : List ManifestItem
  heads        : List DocHead
  entries      : List StoredEntry
  links        : List StoredLink
  hashFn       : String → String
  encodeCostFn : List Anchor → List Edge → Nat := fun ns es => ns.length * 64 + es.length * 48

/-! ## 1. Snapshot Provenance `Visible_T` with Depth-16 Bound (`pm_projection_reason`) -/

def Snapshot.findSource? (snap : Snapshot) (sid : String) : Option SourceRecord :=
  snap.sources.find? (fun s => s.sourceId == sid)

def Snapshot.findProjection? (snap : Snapshot) (pid : String) : Option ProjectionRecord :=
  snap.projections.find? (fun p => p.projectionId == pid)

def isCharPrefix : List Char → List Char → Bool
  | [], _ => true
  | _ :: _, [] => false
  | p :: ps, c :: cs => (p == c) && isCharPrefix ps cs

def hasCharSublist (pat : List Char) : List Char → Bool
  | [] => pat.isEmpty
  | c :: cs => isCharPrefix pat (c :: cs) || hasCharSublist pat cs

def hasWindow (haystack slice : String) : Bool :=
  hasCharSublist slice.toList haystack.toList

/-- Validate a single projection node against its source (`pm_projection_reason` single hop). -/
def checkProjectionNode (snap : Snapshot) (cur : String) :
    Except WithheldReason (Option String) :=
  match snap.findProjection? cur with
  | none => .error .missingProjection
  | some p =>
    match snap.findSource? p.sourceId with
    | none => .error .missingSource
    | some s =>
      if s.withdrawn then .error .withdrawnSource
      else if !(hasWindow s.content p.sliceText) || snap.hashFn p.sliceText != p.digest then
        .error .contentDrift
      else .ok p.parentId

/-- Recursive parent-chain provenance check with remaining hop budget `rem`
    (`rem = 15` enforces strict depth bound `< 16`, matching `pm_projection_reason` in `schema.sql`). -/
def checkProjectionChain (snap : Snapshot) (cur : String) : Nat → Option WithheldReason
  | 0 =>
    match checkProjectionNode snap cur with
    | .error r     => some r
    | .ok none     => none
    | .ok (some _) => some .depthExceeded
  | rem + 1 =>
    match checkProjectionNode snap cur with
    | .error r          => some r
    | .ok none          => none
    | .ok (some parent) => checkProjectionChain snap parent rem

/-- `pm_projection_reason`: `none` iff valid within `< 16` hops. -/
def projectionReason (snap : Snapshot) (pid : String) : Option WithheldReason :=
  checkProjectionChain snap pid 15

def projectionVisible (snap : Snapshot) (pid : String) : Bool :=
  (projectionReason snap pid).isNone

/-- Inductive characterization of a valid ancestor chain of length `<= maxHops`. -/
inductive ValidLineage (snap : Snapshot) : Nat → String → Prop where
  | root {rem : Nat} {pid : String} :
      checkProjectionNode snap pid = .ok none →
      ValidLineage snap rem pid
  | parent {rem : Nat} {pid parentId : String} :
      checkProjectionNode snap pid = .ok (some parentId) →
      ValidLineage snap rem parentId →
      ValidLineage snap (rem + 1) pid

/-- Every node that passes `checkProjectionNode` exists, has an unwithdrawn source, and matches digest. -/
theorem checkProjectionNode_sound {snap : Snapshot} {pid : String} {par : Option String}
    (hok : checkProjectionNode snap pid = .ok par) :
    ∃ p s, snap.findProjection? pid = some p ∧
           snap.findSource? p.sourceId = some s ∧
           s.withdrawn = false ∧
           hasWindow s.content p.sliceText = true ∧
           snap.hashFn p.sliceText = p.digest ∧
           p.parentId = par := by
  unfold checkProjectionNode at hok
  cases hp : snap.findProjection? pid with
  | none => simp [hp] at hok
  | some p =>
    simp only [hp] at hok
    cases hs : snap.findSource? p.sourceId with
    | none => simp [hs] at hok
    | some s =>
      simp only [hs] at hok
      by_cases hw : s.withdrawn = true
      · simp [hw] at hok
      · simp only [Bool.not_eq_true] at hw
        simp only [hw] at hok
        by_cases hd : (!(hasWindow s.content p.sliceText) || snap.hashFn p.sliceText != p.digest) = true
        · simp [hd] at hok
        · simp only [hd] at hok
          injection hok with hpar
          simp only [Bool.not_eq_true, Bool.or_eq_false_iff, Bool.not_eq_false', bne_eq_false_iff_eq] at hd
          exact ⟨p, s, rfl, hs, hw, hd.1, hd.2, hpar⟩

/-- Soundness & completeness of `checkProjectionChain` against `ValidLineage`. -/
theorem checkProjectionChain_isNone_iff (snap : Snapshot) (cur : String) (rem : Nat) :
    (checkProjectionChain snap cur rem).isNone = true ↔ ValidLineage snap rem cur := by
  induction rem generalizing cur with
  | zero =>
    unfold checkProjectionChain
    cases hn : checkProjectionNode snap cur with
    | error r =>
      simp
      intro hv; cases hv with | root h0 => rw [hn] at h0; nomatch h0
    | ok par =>
      cases par with
      | none =>
        simp
        exact ValidLineage.root hn
      | some parent =>
        simp
        intro hv; cases hv with | root h0 => rw [hn] at h0; nomatch h0
  | succ r ih =>
    unfold checkProjectionChain
    cases hn : checkProjectionNode snap cur with
    | error err =>
      simp
      intro hv
      cases hv with
      | root h0 => rw [hn] at h0; nomatch h0
      | parent h0 _ => rw [hn] at h0; nomatch h0
    | ok par =>
      cases par with
      | none =>
        simp
        exact ValidLineage.root hn
      | some parent =>
        rw [ih parent]
        constructor
        · exact ValidLineage.parent hn
        · intro hv
          cases hv with
          | root h0 => rw [hn] at h0; nomatch h0
          | parent h0 hrest =>
            rw [hn] at h0; injection h0 with hp; injection hp with hp'; subst hp'; exact hrest

/-- Predicate asserting `pid` has a chain of `n` parent links (`n` hops). -/
inductive HasParentChain (snap : Snapshot) : Nat → String → Prop where
  | zero (pid : String) : HasParentChain snap 0 pid
  | step {n : Nat} {pid parentId : String} {p : ProjectionRecord} :
      snap.findProjection? pid = some p →
      p.parentId = some parentId →
      HasParentChain snap n parentId →
      HasParentChain snap (n + 1) pid

theorem validLineage_lt_chain {snap : Snapshot} {rem : Nat} {pid : String}
    (hv : ValidLineage snap rem pid) : ¬ HasParentChain snap (rem + 1) pid := by
  induction hv with
  | root hnode =>
    obtain ⟨p, _, hp, _, _, _, _, hpar⟩ := checkProjectionNode_sound hnode
    intro hc
    cases hc with
    | step hp' hpar' _ =>
      rw [hp] at hp'; injection hp' with hp''; subst hp''
      rw [hpar] at hpar'; nomatch hpar'
  | parent hnode _ ih =>
    obtain ⟨p, _, hp, _, _, _, _, hpar⟩ := checkProjectionNode_sound hnode
    intro hc
    cases hc with
    | step hp' hpar' hrest =>
      rw [hp] at hp'; injection hp' with hp''; subst hp''
      rw [hpar] at hpar'; injection hpar' with hpar''; subst hpar''
      exact ih hrest

/-- Invariant 2a (Depth-16 Guard): Any projection whose parent lineage reaches depth 16
    (`HasParentChain snap 16 pid`) is strictly rejected (`projectionVisible snap pid = false`). -/
theorem projectionVisible_depth16_rejected {snap : Snapshot} {pid : String}
    (h16 : HasParentChain snap 16 pid) :
    projectionVisible snap pid = false := by
  unfold projectionVisible projectionReason
  by_cases h : (checkProjectionChain snap pid 15).isNone = true
  · have hvl := (checkProjectionChain_isNone_iff snap pid 15).mp h
    exact False.elim (validLineage_lt_chain hvl h16)
  · simp only [Bool.not_eq_true] at h
    exact h

/-- Manifest-granularity `Visible_T` (`pm_revision_reason` in `schema.sql`):
    revision has a non-empty manifest and every manifest projection passes `projectionVisible`. -/
def revisionReason (snap : Snapshot) (doc : String) (rev : Nat) : Option WithheldReason :=
  let items := snap.manifests.filter (fun m => m.doc == doc && m.rev == rev)
  if items.isEmpty then some .missingRevision
  else
    items.findSome? (fun m => projectionReason snap m.projectionId)

def revisionVisible (snap : Snapshot) (doc : String) (rev : Nat) : Bool :=
  (revisionReason snap doc rev).isNone

/-! ## 2. Required-Disclosure Closure `Cl_T(S)` (Definition 2) -/

def Snapshot.headRev? (snap : Snapshot) (doc : String) : Option Nat :=
  (snap.heads.find? (fun h => h.doc == doc)).map (·.headRev)

def Snapshot.findEntry? (snap : Snapshot) (a : Anchor) : Option StoredEntry :=
  snap.entries.find? (fun e => e.anchor == a)

/-- Check entry exists at pinned revision AND `eid(u)` is `active` at `doc`'s `head_revision`
    (matching `stage` lines 316–337 of `pgstore/closure.go`). -/
def checkEntryLive (snap : Snapshot) (u : Anchor) : Except WithheldItem Nat :=
  match snap.findEntry? u with
  | none => .error { doc := u.doc, rev := u.rev, eid := u.eid, reason := .missingEntry }
  | some pinned =>
    match snap.headRev? u.doc with
    | none => .error { doc := u.doc, rev := u.rev, eid := u.eid, reason := .entryRemoved }
    | some headRev =>
      match snap.findEntry? { doc := u.doc, rev := headRev, eid := u.eid } with
      | none => .error { doc := u.doc, rev := u.rev, eid := u.eid, reason := .entryRemoved }
      | some headEntry =>
        if headEntry.status == .active then .ok pinned.bodyBytes
        else .error { doc := u.doc, rev := u.rev, eid := u.eid, reason := .entryRetired }

def entryLiveActive (snap : Snapshot) (u : Anchor) : Bool :=
  match checkEntryLive snap u with
  | .ok _    => true
  | .error _ => false

/-- Incident required-disclosure edges discovered when expanding `u` (Definition 2 rules 2, 3a, 3b;
    `pgstore/closure.go` lines 345–389):
    - Rule 2 & 3a (local revision): outgoing `requires`/`corrects`/`supplements` from `u`,
      plus incoming `corrects`/`supplements` to `u` within `(u.doc, u.rev)`.
    - Rule 3b (head backlinks): incoming `corrects`/`supplements` from any document's `head_revision`
      whose destination matches `(u.doc, *, u.eid)`, preserving exact pinned `dst.rev`. -/
def incidentDisclosureEdges (snap : Snapshot) (u : Anchor) : List Edge :=
  let localEdges := snap.links.filter fun l =>
    l.src.doc == u.doc && l.src.rev == u.rev &&
    ((l.src.eid == u.eid && l.kind.isRequiredDisclosure) ||
     (l.kind.isBidirectionalDisclosure && l.dst == u))
  let headIncoming := snap.links.filter fun l =>
    l.kind.isBidirectionalDisclosure &&
    snap.headRev? l.src.doc == some l.src.rev &&
    l.dst.doc == u.doc && l.dst.eid == u.eid
  localEdges ++ headIncoming

theorem incidentDisclosureEdges_kind {snap : Snapshot} {u : Anchor} {e : Edge}
    (he : e ∈ incidentDisclosureEdges snap u) : e.kind.isRequiredDisclosure = true := by
  simp only [incidentDisclosureEdges, List.mem_append, List.mem_filter] at he
  rcases he with ⟨_, hcond⟩ | ⟨_, hcond⟩
  · simp only [Bool.and_eq_true, Bool.or_eq_true] at hcond
    rcases hcond.2 with ⟨_, hreq⟩ | ⟨hbi, _⟩
    · exact hreq
    · cases h : e.kind <;> simp [h, LinkKind.isBidirectionalDisclosure, LinkKind.isRequiredDisclosure] at hbi ⊢
  · simp only [Bool.and_eq_true] at hcond
    have hbi := hcond.1.1.1
    cases h : e.kind <;> simp [h, LinkKind.isBidirectionalDisclosure, LinkKind.isRequiredDisclosure] at hbi ⊢

/-- Inductive node membership in `Cl_T(S)` (Definition 2). -/
inductive InClosureNodes (snap : Snapshot) (seeds : List Anchor) : Anchor → Prop where
  | seed {s : Anchor} : s ∈ seeds → InClosureNodes snap seeds s
  | edgeSrc {u : Anchor} {e : Edge} :
      InClosureNodes snap seeds u → e ∈ incidentDisclosureEdges snap u → InClosureNodes snap seeds e.src
  | edgeDst {u : Anchor} {e : Edge} :
      InClosureNodes snap seeds u → e ∈ incidentDisclosureEdges snap u → InClosureNodes snap seeds e.dst

/-- Inductive edge membership in `Cl_T(S)` (Definition 2). -/
inductive InClosureEdges (snap : Snapshot) (seeds : List Anchor) : Edge → Prop where
  | expand {u : Anchor} {e : Edge} :
      InClosureNodes snap seeds u → e ∈ incidentDisclosureEdges snap u → InClosureEdges snap seeds e

/-- Least Fixed Point Theorem (`def:closure`):
    `(InClosureNodes, InClosureEdges)` is the unique least `(P_V, P_E)` containing `seeds` and
    closed under `incidentDisclosureEdges`. -/
theorem closure_least_fixed_point {snap : Snapshot} {seeds : List Anchor}
    {PV : Anchor → Prop} {PE : Edge → Prop}
    (hSeeds : ∀ s ∈ seeds, PV s)
    (hClosed : ∀ u, PV u → ∀ e ∈ incidentDisclosureEdges snap u, PE e ∧ PV e.src ∧ PV e.dst) :
    (∀ u, InClosureNodes snap seeds u → PV u) ∧ (∀ e, InClosureEdges snap seeds e → PE e) := by
  have hV : ∀ u, InClosureNodes snap seeds u → PV u := by
    intro u hu
    induction hu with
    | seed hs => exact hSeeds _ hs
    | edgeSrc _ he ih => exact (hClosed _ ih _ he).2.1
    | edgeDst _ he ih => exact (hClosed _ ih _ he).2.2
  refine ⟨hV, ?_⟩
  intro e he
  cases he with
  | expand hu hmem => exact (hClosed _ (hV _ hu) _ hmem).1

/-- Weak links (`related`, `continues`, etc.) never enter `Cl_T(S)`. -/
theorem weak_links_excluded_from_closure {snap : Snapshot} {seeds : List Anchor} {e : Edge}
    (he : InClosureEdges snap seeds e) : e.kind.isRequiredDisclosure = true := by
  cases he with
  | expand _ hmem => exact incidentDisclosureEdges_kind hmem

theorem inClosureNodes_mono_seeds {snap : Snapshot} {s₁ s₂ : List Anchor}
    (hsub : ∀ x ∈ s₁, x ∈ s₂) {u : Anchor} (hu : InClosureNodes snap s₁ u) :
    InClosureNodes snap s₂ u := by
  induction hu with
  | seed hs => exact InClosureNodes.seed (hsub _ hs)
  | edgeSrc _ he ih => exact InClosureNodes.edgeSrc ih he
  | edgeDst _ he ih => exact InClosureNodes.edgeDst ih he

/-- Seed-Union Additivity (`Cl_T(S_1 ∪ S_2) = Cl_T(S_1) ∪ Cl_T(S_2)`), used in Appendix A.2. -/
theorem closure_union_additive (snap : Snapshot) (s₁ s₂ : List Anchor) (u : Anchor) :
    InClosureNodes snap (s₁ ++ s₂) u ↔ (InClosureNodes snap s₁ u ∨ InClosureNodes snap s₂ u) := by
  constructor
  · intro hu
    induction hu with
    | seed hs =>
      rcases List.mem_append.mp hs with h1 | h2
      · exact Or.inl (InClosureNodes.seed h1)
      · exact Or.inr (InClosureNodes.seed h2)
    | edgeSrc _ he ih =>
      rcases ih with h1 | h2
      · exact Or.inl (InClosureNodes.edgeSrc h1 he)
      · exact Or.inr (InClosureNodes.edgeSrc h2 he)
    | edgeDst _ he ih =>
      rcases ih with h1 | h2
      · exact Or.inl (InClosureNodes.edgeDst h1 he)
      · exact Or.inr (InClosureNodes.edgeDst h2 he)
  · intro hor
    rcases hor with h1 | h2
    · exact inClosureNodes_mono_seeds (fun _ hx => List.mem_append_left s₂ hx) h1
    · exact inClosureNodes_mono_seeds (fun _ hx => List.mem_append_right s₁ hx) h2

/-- Replace `links` of a snapshot while holding documents/heads/entries fixed. -/
def Snapshot.withLinks (snap : Snapshot) (ls : List StoredLink) : Snapshot :=
  { snap with links := ls }

theorem incidentDisclosureEdges_mono_links {snap : Snapshot} {l₁ l₂ : List StoredLink}
    (hsub : ∀ e ∈ l₁, e ∈ l₂) {u : Anchor} {e : Edge}
    (he : e ∈ incidentDisclosureEdges (snap.withLinks l₁) u) :
    e ∈ incidentDisclosureEdges (snap.withLinks l₂) u := by
  simp only [incidentDisclosureEdges, Snapshot.withLinks, List.mem_append, List.mem_filter] at he ⊢
  rcases he with ⟨hm, hc⟩ | ⟨hm, hc⟩
  · exact Or.inl ⟨hsub e hm, hc⟩
  · exact Or.inr ⟨hsub e hm, hc⟩

theorem closure_monotone_links {snap : Snapshot} {l₁ l₂ : List StoredLink}
    (hsub : ∀ e ∈ l₁, e ∈ l₂) {seeds : List Anchor} {u : Anchor}
    (hu : InClosureNodes (snap.withLinks l₁) seeds u) :
    InClosureNodes (snap.withLinks l₂) seeds u := by
  induction hu with
  | seed hs => exact InClosureNodes.seed hs
  | edgeSrc _ he ih =>
    exact InClosureNodes.edgeSrc ih (incidentDisclosureEdges_mono_links hsub he)
  | edgeDst _ he ih =>
    exact InClosureNodes.edgeDst ih (incidentDisclosureEdges_mono_links hsub he)

/-- Remark 2 (`rem:asymmetry`): Error bracketing under noisy automated link authoring.
    For ground-truth links `lStar` and authored links `lHat`, `Cl_{lHat}(S)` is sandwiched
    between `Cl_{lHat ∩ lStar}(S)` and `Cl_{lHat ∪ lStar}(S)`. -/
theorem closure_error_bracketing (snap : Snapshot) (lHat lStar : List StoredLink)
    (seeds : List Anchor) (u : Anchor) :
    (InClosureNodes (snap.withLinks (lHat.filter (fun e => lStar.contains e))) seeds u →
      InClosureNodes (snap.withLinks lHat) seeds u) ∧
    (InClosureNodes (snap.withLinks lHat) seeds u →
      InClosureNodes (snap.withLinks (lHat ++ lStar)) seeds u) := by
  refine ⟨?_, ?_⟩
  · exact closure_monotone_links (fun e he => (List.mem_filter.mp he).1)
  · exact closure_monotone_links (fun e he => List.mem_append_left lStar he)

/-! ## 3. Algorithm 1 (`readClosure`) & Invariant 1 (`All-or-Nothing`) -/

/-- Delivered atomic closure payload (`pgstore.Closure`). -/
structure ClosurePayload where
  seeds        : List Anchor
  nodes        : List Anchor
  edges        : List Edge
  docBytes     : Nat
  encodedBytes : Nat
  deriving DecidableEq, Repr

/-- Typed result of `readClosure`: either complete `Cl_T(S)` or zero-partial-node rejection. -/
inductive ClosureResult where
  | ok (payload : ClosurePayload)
  | withheld (reasons : List WithheldItem)
  | budgetExceeded (dim : BudgetDim)
  deriving DecidableEq, Repr

/-- Failure during staging before union SQL re-proof. -/
inductive StageError where
  | withheld (item : WithheldItem)
  | budget (dim : BudgetDim)
  deriving DecidableEq, Repr

def enqueueAnchor (visited queue : List Anchor) (a : Anchor) (nodeBudget : Nat) :
    Except StageError (List Anchor) :=
  if visited.contains a || queue.contains a then
    .ok queue
  else if visited.length + queue.length >= nodeBudget then
    .error (.budget .nodes)
  else
    .ok (queue ++ [a])

def enqueueSeeds (seeds : List Anchor) (nodeBudget : Nat) : Except StageError (List Anchor) :=
  seeds.foldlM (fun q s => enqueueAnchor [] q s nodeBudget) []

def addStagedEdge (edges : List Edge) (e : Edge) (edgeBudget : Nat) :
    Except StageError (List Edge) :=
  if edges.contains e then
    .ok edges
  else if edges.length >= edgeBudget then
    .error (.budget .edges)
  else
    .ok (edges ++ [e])

def stageIncidentEdges (visited queue : List Anchor) (edges : List Edge)
    (localEdges : List Edge) (b : Budgets) :
    Except StageError (List Anchor × List Edge) :=
  localEdges.foldlM
    (fun (q, es) e => do
      let es' ← addStagedEdge es e b.edges
      let q₁  ← enqueueAnchor visited q e.src b.nodes
      let q₂  ← enqueueAnchor visited q₁ e.dst b.nodes
      pure (q₂, es'))
    (queue, edges)

/-- Bounded deduplicating BFS loop (`stage` in `pgstore/closure.go` lines 312–400).
    Takes explicit `fuel` initialized to `b.nodes`. -/
def bfsStageLoop (snap : Snapshot) (b : Budgets) :
    Nat → List Anchor → List Anchor → List Edge → Nat →
    Except StageError (List Anchor × List Edge × Nat)
  | _, visited, [], edges, docBytes =>
    .ok (visited, edges, docBytes)
  | 0, _, _ :: _, _, _ =>
    .error (.budget .nodes)
  | fuel + 1, visited, u :: qRest, edges, docBytes => do
    let bodyBytes ← match checkEntryLive snap u with
      | .ok sz   => .ok sz
      | .error w => .error (.withheld w)
    let docBytes' := docBytes + bodyBytes
    if docBytes' > b.docBytes then
      .error (.budget .docBytes)
    else
      let visited' := visited ++ [u]
      let localEdges := incidentDisclosureEdges snap u
      let (qNext, edges') ← stageIncidentEdges visited' qRest edges localEdges b
      bfsStageLoop snap b fuel visited' qNext edges' docBytes'

/-- Collect provenance failures across staged nodes (`prove` in `pgstore/closure.go`). -/
def proveStagedNodes (snap : Snapshot) (nodes : List Anchor) : List WithheldItem :=
  nodes.filterMap fun u =>
    match revisionReason snap u.doc u.rev with
    | none   => none
    | some r => some { doc := u.doc, rev := u.rev, eid := u.eid, reason := r }

/-- Algorithm 1 (`ReadClosure` in `pgstore/closure.go`):
    Stages `Cl_T(S)` with online budgets, verifies `encodedBytes`, and batch-proves `Visible_T`. -/
def readClosure (snap : Snapshot) (seeds : List Anchor) (b : Budgets) : ClosureResult :=
  match enqueueSeeds seeds b.nodes with
  | .error (.withheld w) => .withheld [w]
  | .error (.budget dim) => .budgetExceeded dim
  | .ok q0 =>
    match bfsStageLoop snap b b.nodes [] q0 [] 0 with
    | .error (.withheld w) => .withheld [w]
    | .error (.budget dim) => .budgetExceeded dim
    | .ok (nodes, edges, docBytes) =>
      let encBytes := snap.encodeCostFn nodes edges
      if encBytes > b.encodedBytes then
        .budgetExceeded .encodedBytes
      else
        let bad := proveStagedNodes snap nodes
        match bad with
        | [] => .ok { seeds := seeds, nodes := nodes, edges := edges,
                      docBytes := docBytes, encodedBytes := encBytes }
        | _ :: _ => .withheld bad

/-! ### Helper Lemmas for `readClosure_all_or_nothing` -/

private theorem enqueueAnchor_props {visited queue queue' : List Anchor} {a : Anchor} {B : Nat}
    (hLen : visited.length + queue.length ≤ B)
    (heq : enqueueAnchor visited queue a B = .ok queue') :
    (a ∈ visited ∨ a ∈ queue') ∧
    (∀ x, (x ∈ visited ∨ x ∈ queue) → (x ∈ visited ∨ x ∈ queue')) ∧
    (∀ x ∈ queue', x ∈ queue ∨ x = a) ∧
    visited.length + queue'.length ≤ B := by
  unfold enqueueAnchor at heq
  by_cases hmem : (visited.contains a || queue.contains a) = true
  · simp only [hmem] at heq
    injection heq with heq'
    subst heq'
    simp only [Bool.or_eq_true, List.contains_eq_mem, decide_eq_true_eq] at hmem
    refine ⟨hmem, fun _ hx => hx, fun _ hx => Or.inl hx, hLen⟩
  · simp only [Bool.not_eq_true] at hmem
    simp only [hmem] at heq
    by_cases hcap : visited.length + queue.length ≥ B
    · simp [hcap] at heq
    · simp [hcap] at heq
      subst heq
      refine ⟨Or.inr (List.mem_append_right _ (List.mem_singleton.mpr rfl)), ?_, ?_, ?_⟩
      · intro x hx
        rcases hx with hv | hq
        · exact Or.inl hv
        · exact Or.inr (List.mem_append_left _ hq)
      · intro x hx
        rcases List.mem_append.mp hx with hq | hs
        · exact Or.inl hq
        · exact Or.inr (List.mem_singleton.mp hs)
      · simp [List.length_append]
        omega

private theorem addStagedEdge_props {edges edges' : List Edge} {e : Edge} {B : Nat}
    (hLen : edges.length ≤ B)
    (heq : addStagedEdge edges e B = .ok edges') :
    e ∈ edges' ∧
    (∀ x ∈ edges, x ∈ edges') ∧
    (∀ x ∈ edges', x ∈ edges ∨ x = e) ∧
    edges'.length ≤ B := by
  unfold addStagedEdge at heq
  by_cases hmem : edges.contains e = true
  · simp only [hmem] at heq
    injection heq with heq'
    subst heq'
    simp only [List.contains_eq_mem, decide_eq_true_eq] at hmem
    exact ⟨hmem, fun _ hx => hx, fun _ hx => Or.inl hx, hLen⟩
  · simp only [Bool.not_eq_true] at hmem
    simp only [hmem] at heq
    by_cases hcap : edges.length ≥ B
    · simp [hcap] at heq
    · simp [hcap] at heq
      subst heq
      refine ⟨List.mem_append_right _ (List.mem_singleton.mpr rfl),
              fun _ hx => List.mem_append_left _ hx, ?_, ?_⟩
      · intro x hx
        rcases List.mem_append.mp hx with he₀ | hs
        · exact Or.inl he₀
        · exact Or.inr (List.mem_singleton.mp hs)
      · simp [List.length_append]
        omega

private theorem enqueueSeeds_fold_props (snap : Snapshot) (allSeeds remSeeds q : List Anchor) (B : Nat)
    (hSub : ∀ s ∈ remSeeds, s ∈ allSeeds)
    (hQSound : ∀ x ∈ q, InClosureNodes snap allSeeds x)
    (hQLen : q.length ≤ B)
    {qOut : List Anchor}
    (heq : remSeeds.foldlM (fun acc s => enqueueAnchor [] acc s B) q = .ok qOut) :
    (∀ s ∈ remSeeds, s ∈ qOut) ∧
    (∀ x ∈ q, x ∈ qOut) ∧
    (∀ x ∈ qOut, InClosureNodes snap allSeeds x) ∧
    qOut.length ≤ B := by
  induction remSeeds generalizing q with
  | nil =>
    simp only [List.foldlM, Pure.pure, Except.pure] at heq
    injection heq with heq'
    subst heq'
    exact ⟨(fun _ h => nomatch h), fun _ hx => hx, hQSound, hQLen⟩
  | cons s ss ih =>
    simp only [List.foldlM_cons, Bind.bind, Except.bind] at heq
    cases hStep : enqueueAnchor [] q s B with
    | error err => simp [hStep] at heq
    | ok q₁ =>
      simp only [hStep] at heq
      have hLen0 : ([] : List Anchor).length + q.length ≤ B := by simp [hQLen]
      obtain ⟨hsMem, hMono, hFrom, hLen1⟩ := enqueueAnchor_props hLen0 hStep
      simp at hsMem hMono hLen1
      have hQ1Sound : ∀ x ∈ q₁, InClosureNodes snap allSeeds x := by
        intro x hx
        rcases hFrom x hx with hq | rfl
        · exact hQSound x hq
        · exact InClosureNodes.seed (hSub x (List.mem_cons_self ..))
      obtain ⟨hSS, hQ1Sub, hOutSound, hOutLen⟩ :=
        ih q₁ (fun x hx => hSub x (List.mem_cons_of_mem s hx)) hQ1Sound hLen1 heq
      refine ⟨?_, fun x hx => hQ1Sub x (hMono x hx), hOutSound, hOutLen⟩
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hss
      · exact hQ1Sub x hsMem
      · exact hSS x hss

private theorem stageIncidentEdges_props (snap : Snapshot) (seeds visited : List Anchor)
    (u : Anchor) (hu : InClosureNodes snap seeds u)
    (remLocal : List Edge)
    (hSubLocal : ∀ e ∈ remLocal, e ∈ incidentDisclosureEdges snap u)
    (q : List Anchor) (es : List Edge) (b : Budgets)
    (hQSound : ∀ x ∈ q, InClosureNodes snap seeds x)
    (hESound : ∀ e ∈ es, InClosureEdges snap seeds e)
    (hVQLen : visited.length + q.length ≤ b.nodes)
    (hELen : es.length ≤ b.edges)
    {qOut : List Anchor} {esOut : List Edge}
    (heq : stageIncidentEdges visited q es remLocal b = .ok (qOut, esOut)) :
    (∀ e ∈ remLocal, e ∈ esOut ∧ (e.src ∈ visited ∨ e.src ∈ qOut) ∧ (e.dst ∈ visited ∨ e.dst ∈ qOut)) ∧
    (∀ x, (x ∈ visited ∨ x ∈ q) → (x ∈ visited ∨ x ∈ qOut)) ∧
    (∀ e ∈ es, e ∈ esOut) ∧
    (∀ x ∈ qOut, InClosureNodes snap seeds x) ∧
    (∀ e ∈ esOut, InClosureEdges snap seeds e) ∧
    visited.length + qOut.length ≤ b.nodes ∧
    esOut.length ≤ b.edges := by
  induction remLocal generalizing q es with
  | nil =>
    simp only [stageIncidentEdges, List.foldlM, Pure.pure, Except.pure] at heq
    injection heq with hpair
    injection hpair with hqEq hesEq
    subst hqEq; subst hesEq
    exact ⟨(fun _ h => nomatch h), fun _ hx => hx, fun _ he => he, hQSound, hESound, hVQLen, hELen⟩
  | cons e rest ih =>
    unfold stageIncidentEdges at heq
    simp only [List.foldlM_cons, Bind.bind, Except.bind] at heq
    cases hAdd : addStagedEdge es e b.edges with
    | error err => simp [hAdd] at heq
    | ok es₁ =>
      simp only [hAdd] at heq
      cases hQ1 : enqueueAnchor visited q e.src b.nodes with
      | error err => simp [hQ1] at heq
      | ok q₁ =>
        simp only [hQ1] at heq
        cases hQ2 : enqueueAnchor visited q₁ e.dst b.nodes with
        | error err => simp [hQ2] at heq
        | ok q₂ =>
          simp only [hQ2, Pure.pure, Except.pure] at heq
          have heInc : e ∈ incidentDisclosureEdges snap u := hSubLocal e (List.mem_cons_self ..)
          obtain ⟨heMem1, hesMono1, hesFrom1, hesLen1⟩ := addStagedEdge_props hELen hAdd
          obtain ⟨hSrc1, hqMono1, hqFrom1, hvqLen1⟩ := enqueueAnchor_props hVQLen hQ1
          obtain ⟨hDst2, hqMono2, hqFrom2, hvqLen2⟩ := enqueueAnchor_props hvqLen1 hQ2
          have hESound1 : ∀ x ∈ es₁, InClosureEdges snap seeds x := by
            intro x hx
            rcases hesFrom1 x hx with hx0 | rfl
            · exact hESound x hx0
            · exact InClosureEdges.expand hu heInc
          have hQSound1 : ∀ x ∈ q₁, InClosureNodes snap seeds x := by
            intro x hx
            rcases hqFrom1 x hx with hx0 | rfl
            · exact hQSound x hx0
            · exact InClosureNodes.edgeSrc hu heInc
          have hQSound2 : ∀ x ∈ q₂, InClosureNodes snap seeds x := by
            intro x hx
            rcases hqFrom2 x hx with hx1 | rfl
            · exact hQSound1 x hx1
            · exact InClosureNodes.edgeDst hu heInc
          obtain ⟨hRest, hMonoRest, hEMonoRest, hQOutSound, hEOutSound, hVQOutLen, hEOutLen⟩ :=
            ih (fun x hx => hSubLocal x (List.mem_cons_of_mem e hx))
               q₂ es₁ hQSound2 hESound1 hvqLen2 hesLen1 heq
          refine ⟨?_, ?_, fun x hx => hEMonoRest x (hesMono1 x hx),
                  hQOutSound, hEOutSound, hVQOutLen, hEOutLen⟩
          · intro x hx
            rcases List.mem_cons.mp hx with rfl | hxr
            · exact ⟨hEMonoRest x heMem1,
                     hMonoRest x.src (hqMono2 x.src hSrc1),
                     hMonoRest x.dst hDst2⟩
            · exact hRest x hxr
          · intro x hx
            exact hMonoRest x (hqMono2 x (hqMono1 x hx))

/-- Core inductive invariant of `bfsStageLoop`. -/
private theorem bfsStageLoop_props (snap : Snapshot) (seeds : List Anchor) (b : Budgets)
    (fuel : Nat) (visited queue : List Anchor) (edges : List Edge) (docBytes : Nat)
    (hVSound : ∀ x ∈ visited, InClosureNodes snap seeds x ∧ entryLiveActive snap x = true)
    (hQSound : ∀ x ∈ queue, InClosureNodes snap seeds x)
    (hESound : ∀ e ∈ edges, InClosureEdges snap seeds e)
    (hSeeds : ∀ s ∈ seeds, s ∈ visited ∨ s ∈ queue)
    (hExpanded : ∀ u ∈ visited, ∀ e ∈ incidentDisclosureEdges snap u,
        e ∈ edges ∧ (e.src ∈ visited ∨ e.src ∈ queue) ∧ (e.dst ∈ visited ∨ e.dst ∈ queue))
    (hVQLen : visited.length + queue.length ≤ b.nodes)
    (hELen : edges.length ≤ b.edges)
    (hDocLen : docBytes ≤ b.docBytes)
    {vOut : List Anchor} {eOut : List Edge} {docOut : Nat}
    (heq : bfsStageLoop snap b fuel visited queue edges docBytes = .ok (vOut, eOut, docOut)) :
    (∀ u, u ∈ vOut ↔ InClosureNodes snap seeds u) ∧
    (∀ e, e ∈ eOut ↔ InClosureEdges snap seeds e) ∧
    (∀ u ∈ vOut, entryLiveActive snap u = true) ∧
    vOut.length ≤ b.nodes ∧
    eOut.length ≤ b.edges ∧
    docOut ≤ b.docBytes := by
  induction fuel generalizing visited queue edges docBytes with
  | zero =>
    cases queue with
    | nil =>
      simp [bfsStageLoop] at heq
      obtain ⟨rfl, rfl, rfl⟩ := heq
      simp at hSeeds hExpanded hVQLen
      have hLFP := closure_least_fixed_point (snap := snap) (seeds := seeds)
        (PV := fun x => x ∈ visited) (PE := fun e => e ∈ edges)
        hSeeds (fun u hu e he => hExpanded u hu e he)
      refine ⟨fun u => ⟨fun hu => (hVSound u hu).1, hLFP.1 u⟩,
              fun e => ⟨fun he => hESound e he, hLFP.2 e⟩,
              fun u hu => (hVSound u hu).2,
              hVQLen, hELen, hDocLen⟩
    | cons u qRest =>
      simp [bfsStageLoop] at heq
  | succ f ih =>
    cases queue with
    | nil =>
      simp [bfsStageLoop] at heq
      obtain ⟨rfl, rfl, rfl⟩ := heq
      simp at hSeeds hExpanded hVQLen
      have hLFP := closure_least_fixed_point (snap := snap) (seeds := seeds)
        (PV := fun x => x ∈ visited) (PE := fun e => e ∈ edges)
        hSeeds (fun u hu e he => hExpanded u hu e he)
      refine ⟨fun u => ⟨fun hu => (hVSound u hu).1, hLFP.1 u⟩,
              fun e => ⟨fun he => hESound e he, hLFP.2 e⟩,
              fun u hu => (hVSound u hu).2,
              hVQLen, hELen, hDocLen⟩
    | cons u qRest =>
      simp only [bfsStageLoop, Bind.bind, Except.bind] at heq
      cases hLive : checkEntryLive snap u with
      | error w => simp [hLive] at heq
      | ok bodyBytes =>
        simp only [hLive] at heq
        by_cases hDoc : docBytes + bodyBytes > b.docBytes
        · simp [hDoc] at heq
        · simp only [hDoc, ↓reduceIte] at heq
          cases hStage : stageIncidentEdges (visited ++ [u]) qRest edges (incidentDisclosureEdges snap u) b with
          | error err => simp [hStage] at heq
          | ok pair =>
            rcases pair with ⟨qNext, edges'⟩
            simp only [hStage] at heq
            have huCl : InClosureNodes snap seeds u := hQSound u (List.mem_cons_self ..)
            have huActive : entryLiveActive snap u = true := by simp [entryLiveActive, hLive]
            have hVQLenStep : (visited ++ [u]).length + qRest.length ≤ b.nodes := by
              simp [List.length_append] at hVQLen ⊢
              omega
            have hQRestSound : ∀ x ∈ qRest, InClosureNodes snap seeds x :=
              fun x hx => hQSound x (List.mem_cons_of_mem u hx)
            obtain ⟨hLocalStaged, hVQMono, hEMono, hQNextSound, hEdgesSound, hVQNextLen, hEdgesLen⟩ :=
              stageIncidentEdges_props snap seeds (visited ++ [u]) u huCl
                (incidentDisclosureEdges snap u) (fun _ hx => hx)
                qRest edges b hQRestSound hESound hVQLenStep hELen hStage
            have moveMem : ∀ x, (x ∈ visited ∨ x ∈ u :: qRest) → (x ∈ visited ++ [u] ∨ x ∈ qNext) := by
              intro x hx
              apply hVQMono
              rcases hx with hv | hq
              · exact Or.inl (List.mem_append_left _ hv)
              · rcases List.mem_cons.mp hq with rfl | hqr
                · exact Or.inl (List.mem_append_right _ (List.mem_singleton.mpr rfl))
                · exact Or.inr hqr
            have hVSound' : ∀ x ∈ visited ++ [u], InClosureNodes snap seeds x ∧ entryLiveActive snap x = true := by
              intro x hx
              rcases List.mem_append.mp hx with hv | hs
              · exact hVSound x hv
              · rw [List.mem_singleton.mp hs]
                exact ⟨huCl, huActive⟩
            have hSeeds' : ∀ s ∈ seeds, s ∈ visited ++ [u] ∨ s ∈ qNext :=
              fun s hs => moveMem s (hSeeds s hs)
            have hExpanded' : ∀ w ∈ visited ++ [u], ∀ e ∈ incidentDisclosureEdges snap w,
                e ∈ edges' ∧ (e.src ∈ visited ++ [u] ∨ e.src ∈ qNext) ∧ (e.dst ∈ visited ++ [u] ∨ e.dst ∈ qNext) := by
              intro w hw e he
              rcases List.mem_append.mp hw with hv | hs
              · obtain ⟨he0, hsrc0, hdst0⟩ := hExpanded w hv e he
                exact ⟨hEMono e he0, moveMem e.src hsrc0, moveMem e.dst hdst0⟩
              · rw [List.mem_singleton.mp hs] at he
                exact hLocalStaged e he
            have hDocLen' : docBytes + bodyBytes ≤ b.docBytes := by omega
            exact ih (visited ++ [u]) qNext edges' (docBytes + bodyBytes)
              hVSound' hQNextSound hEdgesSound hSeeds' hExpanded' hVQNextLen hEdgesLen hDocLen' heq

private theorem proveStagedNodes_empty_iff (snap : Snapshot) (nodes : List Anchor) :
    proveStagedNodes snap nodes = [] ↔ ∀ u ∈ nodes, revisionVisible snap u.doc u.rev = true := by
  induction nodes with
  | nil => simp [proveStagedNodes]
  | cons u us ih =>
    unfold proveStagedNodes
    rw [List.filterMap_cons]
    cases hr : revisionReason snap u.doc u.rev with
    | none =>
      have huVis : revisionVisible snap u.doc u.rev = true := by simp [revisionVisible, hr]
      change proveStagedNodes snap us = [] ↔ _
      rw [ih]
      constructor
      · intro hall a ha
        rcases List.mem_cons.mp ha with rfl | has
        · exact huVis
        · exact hall a has
      · intro hall a ha
        exact hall a (List.mem_cons_of_mem u ha)
    | some r =>
      simp [revisionVisible, hr]

/-- **Invariant 1 (`inv:closure` — All-or-Nothing Condition Preservation & Provenance Soundness)**:
    For any snapshot `snap`, seed list `seeds`, and finite budgets `b` (including graphs with
    arbitrary cycles or diamonds):
    1. If `readClosure snap seeds b = .ok payload`, then:
       - `payload.nodes` is **exact**: `u ∈ payload.nodes ↔ InClosureNodes snap seeds u`;
       - `payload.edges` is **exact**: `e ∈ payload.edges ↔ InClosureEdges snap seeds e`;
       - Every node is live (`entryLiveActive`) and provenance-verified (`revisionVisible`);
       - Every budget (`nodes`, `edges`, `docBytes`, `encodedBytes`) holds.
    2. Otherwise, `readClosure` returns `.withheld` or `.budgetExceeded` carrying **zero** partial
       closure nodes or edges. -/
theorem readClosure_all_or_nothing (snap : Snapshot) (seeds : List Anchor) (b : Budgets)
    {payload : ClosurePayload}
    (hok : readClosure snap seeds b = .ok payload) :
    (∀ u, u ∈ payload.nodes ↔ InClosureNodes snap seeds u) ∧
    (∀ e, e ∈ payload.edges ↔ InClosureEdges snap seeds e) ∧
    (∀ u ∈ payload.nodes, entryLiveActive snap u = true ∧ revisionVisible snap u.doc u.rev = true) ∧
    payload.nodes.length ≤ b.nodes ∧
    payload.edges.length ≤ b.edges ∧
    payload.docBytes ≤ b.docBytes ∧
    payload.encodedBytes ≤ b.encodedBytes := by
  unfold readClosure at hok
  cases hEnq : enqueueSeeds seeds b.nodes with
  | error err =>
    cases err <;> simp [hEnq] at hok
  | ok q0 =>
    simp only [hEnq] at hok
    cases hBfs : bfsStageLoop snap b b.nodes [] q0 [] 0 with
    | error err =>
      cases err <;> simp [hBfs] at hok
    | ok triple =>
      rcases triple with ⟨nodes, edges, docBytes⟩
      simp only [hBfs] at hok
      by_cases hEnc : snap.encodeCostFn nodes edges > b.encodedBytes
      · simp [hEnc] at hok
      · simp only [hEnc, ↓reduceIte] at hok
        cases hProve : proveStagedNodes snap nodes with
        | cons w ws => simp [hProve] at hok
        | nil =>
          simp only [hProve] at hok
          injection hok with hPayload
          subst hPayload
          obtain ⟨hSeedsQ0, _, hQ0Sound, hQ0Len⟩ :=
            enqueueSeeds_fold_props snap seeds seeds [] b.nodes
              (fun _ hx => hx) (fun _ h => nomatch h) (Nat.zero_le _) hEnq
          obtain ⟨hNodesIff, hEdgesIff, hLive, hNLen, hELen, hDLen⟩ :=
            bfsStageLoop_props snap seeds b b.nodes [] q0 [] 0
              (fun _ h => nomatch h)
              hQ0Sound
              (fun _ h => nomatch h)
              (fun s hs => Or.inr (hSeedsQ0 s hs))
              (fun _ h => nomatch h)
              (by simp [hQ0Len])
              (Nat.zero_le _)
              (Nat.zero_le _)
              hBfs
          have hVisAll := (proveStagedNodes_empty_iff snap nodes).mp hProve
          have hEncLe : snap.encodeCostFn nodes edges ≤ b.encodedBytes := by omega
          refine ⟨hNodesIff, hEdgesIff, ?_, hNLen, hELen, hDLen, hEncLe⟩
          intro u hu
          exact ⟨hLive u hu, hVisAll u hu⟩

/-- Inductive lemma showing `fuel` satisfying `visited.length + fuel = b.nodes` never runs out
    before either emptying `queue` or tripping the `b.nodes` enqueue guard. -/
private theorem bfsStageLoop_fuel_exact (snap : Snapshot) (b : Budgets)
    (fuel extra : Nat) (visited queue : List Anchor) (edges : List Edge) (docBytes : Nat)
    (hVQLen : visited.length + queue.length ≤ b.nodes)
    (hFuel : visited.length + fuel = b.nodes)
    (hDummy : ∀ x ∈ queue, InClosureNodes snap queue x := fun _ hx => InClosureNodes.seed hx) :
    bfsStageLoop snap b fuel visited queue edges docBytes =
    bfsStageLoop snap b (fuel + extra) visited queue edges docBytes := by
  induction fuel generalizing visited queue edges docBytes with
  | zero =>
    have hq0 : queue.length = 0 := by omega
    cases queue with
    | nil => simp [bfsStageLoop]
    | cons u qRest => simp at hq0
  | succ f ih =>
    cases queue with
    | nil =>
      cases hEx : f + 1 + extra <;> simp [bfsStageLoop]
    | cons u qRest =>
      have hStepEq : f + 1 + extra = (f + extra) + 1 := by omega
      rw [hStepEq]
      simp only [bfsStageLoop, Bind.bind, Except.bind]
      cases hLive : checkEntryLive snap u with
      | error w => rfl
      | ok bodyBytes =>
        simp only
        by_cases hDoc : docBytes + bodyBytes > b.docBytes
        · simp [hDoc]
        · simp only [hDoc, ↓reduceIte]
          cases hStage : stageIncidentEdges (visited ++ [u]) qRest edges (incidentDisclosureEdges snap u) b with
          | error err => rfl
          | ok pair =>
            rcases pair with ⟨qNext, edges'⟩
            simp only
            have hVQLenStep : (visited ++ [u]).length + qRest.length ≤ b.nodes := by
              simp [List.length_append] at hVQLen ⊢
              omega
            -- Use dummy seed list `u :: qRest ++ edges-endpoints`? Even simpler: prove length bound of `stageIncidentEdges` directly!
            have hNextLen : (visited ++ [u]).length + qNext.length ≤ b.nodes := by
              have hAllSeeds : InClosureNodes snap [u] u := InClosureNodes.seed (List.mem_singleton.mpr rfl)
              -- Direct length-only induction on `localEdges`
              suffices ∀ (ls : List Edge) (q : List Anchor) (es : List Edge),
                  (visited ++ [u]).length + q.length ≤ b.nodes →
                  es.length ≤ b.edges ∨ True →
                  stageIncidentEdges (visited ++ [u]) q es ls b = .ok (qNext, edges') →
                  (visited ++ [u]).length + qNext.length ≤ b.nodes by
                exact this (incidentDisclosureEdges snap u) qRest edges hVQLenStep (Or.inr trivial) hStage
              intro ls
              induction ls with
              | nil =>
                intro q es hvq _ hs
                simp only [stageIncidentEdges, List.foldlM, Pure.pure, Except.pure] at hs
                injection hs with hp; injection hp with hq _; subst hq; exact hvq
              | cons e rest ihL =>
                intro q es hvq _ hs
                unfold stageIncidentEdges at hs
                simp only [List.foldlM_cons, Bind.bind, Except.bind] at hs
                cases ha : addStagedEdge es e b.edges with
                | error _ => simp [ha] at hs
                | ok es1 =>
                  simp only [ha] at hs
                  cases hq1 : enqueueAnchor (visited ++ [u]) q e.src b.nodes with
                  | error _ => simp [hq1] at hs
                  | ok q1 =>
                    simp only [hq1] at hs
                    cases hq2 : enqueueAnchor (visited ++ [u]) q1 e.dst b.nodes with
                    | error _ => simp [hq2] at hs
                    | ok q2 =>
                      simp only [hq2, Pure.pure, Except.pure] at hs
                      have hvq1 := (enqueueAnchor_props hvq hq1).2.2.2
                      have hvq2 := (enqueueAnchor_props hvq1 hq2).2.2.2
                      exact ihL q2 es1 hvq2 (Or.inr trivial) hs
            have hFuel' : (visited ++ [u]).length + f = b.nodes := by
              simp [List.length_append]
              omega
            exact ih (visited ++ [u]) qNext edges' (docBytes + bodyBytes) hNextLen hFuel'
              (fun _ hx => InClosureNodes.seed hx)

/-- **`B_V` Bounded Termination (`inv:closure`)**:
    Even on cyclic or diamond graphs, `b.nodes` pop iterations strictly suffice for `bfsStageLoop`:
    supplying arbitrarily many additional `extra` iterations produces the exact same result. -/
theorem bfsStageLoop_terminates_in_node_budget (snap : Snapshot) (seeds : List Anchor) (b : Budgets)
    {q0 : List Anchor} (hEnq : enqueueSeeds seeds b.nodes = .ok q0) (extra : Nat) :
    bfsStageLoop snap b b.nodes [] q0 [] 0 =
    bfsStageLoop snap b (b.nodes + extra) [] q0 [] 0 := by
  obtain ⟨_, _, _, hQ0Len⟩ :=
    enqueueSeeds_fold_props snap seeds seeds [] b.nodes
      (fun _ hx => hx) (fun _ h => nomatch h) (Nat.zero_le _) hEnq
  exact bfsStageLoop_fuel_exact snap b b.nodes extra [] q0 [] 0
    (by simp [hQ0Len]) (by simp)

/-! ### Reverse Completeness (`readClosure_complete`) & Exact `iff` (`readClosure_ok_iff`) -/

/-- Entry body byte count at pinned anchor (0 if absent). -/
def entryBodyBytes (snap : Snapshot) (u : Anchor) : Nat :=
  match snap.findEntry? u with
  | some e => e.bodyBytes
  | none   => 0

/-- Total fetched document bytes across a node list. -/
def sumEntryBytes (snap : Snapshot) : List Anchor → Nat
  | []      => 0
  | u :: us => entryBodyBytes snap u + sumEntryBytes snap us

/-- Serialization cost function is invariant under reordering of deduplicated node/edge sets
    (matching `pgstore/closure.go` lines 254–266, which canonically sorts nodes & edges before `json.Marshal`). -/
def OrderInvariantCost (cost : List Anchor → List Edge → Nat) : Prop :=
  ∀ n₁ n₂ e₁ e₂,
    n₁.Nodup → n₂.Nodup → e₁.Nodup → e₂.Nodup →
    (∀ u, u ∈ n₁ ↔ u ∈ n₂) →
    (∀ e, e ∈ e₁ ↔ e ∈ e₂) →
    cost n₁ e₁ = cost n₂ e₂

/-- Witness data for `ClosureAdmissible`. -/
structure ClosureWitness (snap : Snapshot) (seeds : List Anchor) (b : Budgets) where
  nodesWitness : List Anchor
  edgesWitness : List Edge
  nodesNodup   : nodesWitness.Nodup
  edgesNodup   : edgesWitness.Nodup
  nodesExact   : ∀ u, u ∈ nodesWitness ↔ InClosureNodes snap seeds u
  edgesExact   : ∀ e, e ∈ edgesWitness ↔ InClosureEdges snap seeds e
  liveAndVis   : ∀ u ∈ nodesWitness, entryLiveActive snap u = true ∧ revisionVisible snap u.doc u.rev = true
  nodesLe      : nodesWitness.length ≤ b.nodes
  edgesLe      : edgesWitness.length ≤ b.edges
  docBytesLe   : sumEntryBytes snap nodesWitness ≤ b.docBytes
  encBytesLe   : snap.encodeCostFn nodesWitness edgesWitness ≤ b.encodedBytes

/-- Necessary and sufficient admissibility predicate (`Prop`) for `readClosure snap seeds b` to succeed. -/
def ClosureAdmissible (snap : Snapshot) (seeds : List Anchor) (b : Budgets) : Prop :=
  Nonempty (ClosureWitness snap seeds b)

private def eraseFirst [DecidableEq α] (a : α) : List α → List α
  | []      => []
  | y :: ys => if y = a then ys else y :: eraseFirst a ys

private theorem eraseFirst_spec [DecidableEq α] (f : α → Nat) {a : α} {ys : List α} (h : a ∈ ys) :
    (eraseFirst a ys).length + 1 = ys.length ∧
    f a + (eraseFirst a ys).foldr (fun x acc => f x + acc) 0 =
      ys.foldr (fun x acc => f x + acc) 0 ∧
    (∀ z, z ≠ a → z ∈ ys → z ∈ eraseFirst a ys) := by
  induction ys with
  | nil => nomatch h
  | cons y ys ih =>
    unfold eraseFirst
    by_cases hya : y = a
    · subst hya
      simp only [↓reduceIte]
      refine ⟨rfl, rfl, ?_⟩
      intro z hza hz
      rcases List.mem_cons.mp hz with rfl | hrest
      · exact False.elim (hza rfl)
      · exact hrest
    · simp only [hya, ↓reduceIte, List.length_cons, List.foldr_cons]
      have haYs : a ∈ ys := by
        rcases List.mem_cons.mp h with rfl | hr
        · exact False.elim (hya rfl)
        · exact hr
      obtain ⟨hLen, hSum, hMem⟩ := ih haYs
      refine ⟨by omega, by omega, ?_⟩
      intro z hza hz
      rcases List.mem_cons.mp hz with rfl | hrest
      · exact List.mem_cons_self ..
      · exact List.mem_cons_of_mem y (hMem z hza hrest)

private theorem nodup_subset_bounds [DecidableEq α] (f : α → Nat) {xs ys : List α}
    (hNd : xs.Nodup) (hSub : ∀ x ∈ xs, x ∈ ys) :
    xs.length ≤ ys.length ∧
    xs.foldr (fun x acc => f x + acc) 0 ≤ ys.foldr (fun x acc => f x + acc) 0 := by
  induction xs generalizing ys with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨hxNot, hxsNd⟩ := List.nodup_cons.mp hNd
    have hxYs : x ∈ ys := hSub x (List.mem_cons_self ..)
    obtain ⟨hErLen, hErSum, hErMem⟩ := eraseFirst_spec f hxYs
    have hSubEr : ∀ z ∈ xs, z ∈ eraseFirst x ys := by
      intro z hz
      have hzx : z ≠ x := fun heq => hxNot (heq ▸ hz)
      exact hErMem z hzx (hSub z (List.mem_cons_of_mem x hz))
    obtain ⟨ihLen, ihSum⟩ := ih hxsNd hSubEr
    simp only [List.length_cons, List.foldr_cons]
    omega

private theorem sumEntryBytes_eq_foldr (snap : Snapshot) (xs : List Anchor) :
    sumEntryBytes snap xs = xs.foldr (fun u acc => entryBodyBytes snap u + acc) 0 := by
  induction xs with
  | nil => rfl
  | cons u us ih => simp [sumEntryBytes, ih]

private theorem sumEntryBytes_append (snap : Snapshot) (xs ys : List Anchor) :
    sumEntryBytes snap (xs ++ ys) = sumEntryBytes snap xs + sumEntryBytes snap ys := by
  induction xs with
  | nil => simp [sumEntryBytes]
  | cons x xs ih => simp [sumEntryBytes, ih]; omega

private theorem nodup_append_singleton {xs : List α} {a : α}
    (hNd : xs.Nodup) (ha : a ∉ xs) : (xs ++ [a]).Nodup := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨hxNot, hxsNd⟩ := List.nodup_cons.mp hNd
    have hxa : x ≠ a := fun heq => ha (heq ▸ List.mem_cons_self ..)
    have haNot : a ∉ xs := fun hm => ha (List.mem_cons_of_mem x hm)
    rw [List.cons_append, List.nodup_cons]
    refine ⟨?_, ih hxsNd haNot⟩
    intro hm
    rcases List.mem_append.mp hm with h1 | h2
    · exact hxNot h1
    · exact hxa (List.mem_singleton.mp h2)

/-- Default linear encoding cost function is order-invariant on deduplicated sets. -/
theorem defaultEncodeCost_orderInvariant :
    OrderInvariantCost (fun ns es => ns.length * 64 + es.length * 48) := by
  intro n₁ n₂ e₁ e₂ hn1 hn2 he1 he2 hni hei
  have hn12 := (nodup_subset_bounds (fun _ => 0) hn1 (fun u hu => (hni u).mp hu)).1
  have hn21 := (nodup_subset_bounds (fun _ => 0) hn2 (fun u hu => (hni u).mpr hu)).1
  have he12 := (nodup_subset_bounds (fun _ => 0) he1 (fun e he => (hei e).mp he)).1
  have he21 := (nodup_subset_bounds (fun _ => 0) he2 (fun e he => (hei e).mpr he)).1
  dsimp only
  omega

private theorem checkEntryLive_eq_ok_of_active {snap : Snapshot} {u : Anchor}
    (hAct : entryLiveActive snap u = true) :
    checkEntryLive snap u = .ok (entryBodyBytes snap u) := by
  unfold entryLiveActive at hAct
  unfold checkEntryLive entryBodyBytes at *
  cases hp : snap.findEntry? u with
  | none => simp [hp] at hAct
  | some pinned =>
    simp only [hp] at hAct ⊢
    cases hh : snap.headRev? u.doc with
    | none => simp [hh] at hAct
    | some headRev =>
      simp only [hh] at hAct ⊢
      cases he : snap.findEntry? { doc := u.doc, rev := headRev, eid := u.eid } with
      | none => simp [he] at hAct
      | some headEntry =>
        simp only [he] at hAct ⊢
        by_cases hs : (headEntry.status == .active) = true
        · simp [hs]
        · simp [hs] at hAct

private theorem enqueueAnchor_complete {visited queue W : List Anchor} {a : Anchor} {B : Nat}
    (hNd : (visited ++ queue).Nodup)
    (hSub : ∀ x ∈ visited ++ queue, x ∈ W)
    (haW : a ∈ W)
    (hWLen : W.length ≤ B) :
    ∃ queue', enqueueAnchor visited queue a B = .ok queue' ∧
              (visited ++ queue').Nodup ∧
              (∀ x ∈ visited ++ queue', x ∈ W) := by
  unfold enqueueAnchor
  by_cases hmem : (visited.contains a || queue.contains a) = true
  · exact ⟨queue, by simp only [hmem]; rfl, hNd, hSub⟩
  · simp only [Bool.not_eq_true] at hmem
    simp only [hmem]
    have hmemProp := hmem
    simp only [Bool.or_eq_false_iff, List.contains_eq_mem, decide_eq_false_iff_not] at hmemProp
    have haNotVQ : a ∉ visited ++ queue := by
      intro hm
      rcases List.mem_append.mp hm with hv | hq
      · exact hmemProp.1 hv
      · exact hmemProp.2 hq
    have hNdNext : ((visited ++ queue) ++ [a]).Nodup := nodup_append_singleton hNd haNotVQ
    have hSubNext : ∀ x ∈ (visited ++ queue) ++ [a], x ∈ W := by
      intro x hx
      rcases List.mem_append.mp hx with hvq | hs
      · exact hSub x hvq
      · rw [List.mem_singleton.mp hs]; exact haW
    have hLenBound := (nodup_subset_bounds (fun _ => 0) hNdNext hSubNext).1
    have hLtB : visited.length + queue.length < B := by
      simp [List.length_append] at hLenBound
      omega
    have hNotGe : ¬ (visited.length + queue.length ≥ B) := by omega
    refine ⟨queue ++ [a], by simp only [hNotGe, ↓reduceIte]; rfl, ?_, ?_⟩
    · simpa [List.append_assoc] using hNdNext
    · intro x hx; apply hSubNext; simpa [List.append_assoc] using hx

private theorem addStagedEdge_complete {edges EW : List Edge} {e : Edge} {B : Nat}
    (hNd : edges.Nodup)
    (hSub : ∀ x ∈ edges, x ∈ EW)
    (heW : e ∈ EW)
    (hELen : EW.length ≤ B) :
    ∃ edges', addStagedEdge edges e B = .ok edges' ∧
              edges'.Nodup ∧
              (∀ x ∈ edges', x ∈ EW) := by
  unfold addStagedEdge
  by_cases hmem : edges.contains e = true
  · exact ⟨edges, by simp only [hmem]; rfl, hNd, hSub⟩
  · simp only [Bool.not_eq_true] at hmem
    simp only [hmem]
    have heNot : e ∉ edges := by
      have hm := hmem
      simp only [List.contains_eq_mem, decide_eq_false_iff_not] at hm
      exact hm
    have hNdNext : (edges ++ [e]).Nodup := nodup_append_singleton hNd heNot
    have hSubNext : ∀ x ∈ edges ++ [e], x ∈ EW := by
      intro x hx
      rcases List.mem_append.mp hx with he0 | hs
      · exact hSub x he0
      · rw [List.mem_singleton.mp hs]; exact heW
    have hLenBound := (nodup_subset_bounds (fun _ => 0) hNdNext hSubNext).1
    have hNotGe : ¬ (edges.length ≥ B) := by
      simp [List.length_append] at hLenBound
      omega
    exact ⟨edges ++ [e], by simp only [hNotGe, ↓reduceIte]; rfl, hNdNext, hSubNext⟩

private theorem enqueueSeeds_complete {W : List Anchor} {B : Nat} (hWLen : W.length ≤ B)
    (remSeeds q : List Anchor)
    (hSeedsW : ∀ s ∈ remSeeds, s ∈ W)
    (hqNd : q.Nodup) (hqSub : ∀ x ∈ q, x ∈ W) :
    ∃ qOut, remSeeds.foldlM (fun acc s => enqueueAnchor [] acc s B) q = .ok qOut ∧
            qOut.Nodup ∧ (∀ x ∈ qOut, x ∈ W) := by
  induction remSeeds generalizing q with
  | nil => exact ⟨q, rfl, hqNd, hqSub⟩
  | cons s ss ih =>
    simp only [List.foldlM_cons, Bind.bind, Except.bind]
    obtain ⟨q₁, hStep, hNd1, hSub1⟩ :=
      enqueueAnchor_complete (visited := []) (queue := q) (W := W)
        (by simpa using hqNd) (by simpa using hqSub)
        (hSeedsW s (List.mem_cons_self ..)) hWLen
    rw [hStep]
    exact ih q₁ (fun x hx => hSeedsW x (List.mem_cons_of_mem s hx))
      (by simpa using hNd1) (by simpa using hSub1)

private theorem stageIncidentEdges_complete {W : List Anchor} {EW : List Edge} {b : Budgets}
    (hWLen : W.length ≤ b.nodes) (hEWLen : EW.length ≤ b.edges)
    (visited q : List Anchor) (es remLocal : List Edge)
    (hLocalW : ∀ e ∈ remLocal, e ∈ EW ∧ e.src ∈ W ∧ e.dst ∈ W)
    (hvqNd : (visited ++ q).Nodup) (hvqSub : ∀ x ∈ visited ++ q, x ∈ W)
    (hesNd : es.Nodup) (hesSub : ∀ e ∈ es, e ∈ EW) :
    ∃ qOut esOut,
      stageIncidentEdges visited q es remLocal b = .ok (qOut, esOut) ∧
      (visited ++ qOut).Nodup ∧ (∀ x ∈ visited ++ qOut, x ∈ W) ∧
      esOut.Nodup ∧ (∀ e ∈ esOut, e ∈ EW) := by
  induction remLocal generalizing q es with
  | nil =>
    exact ⟨q, es, rfl, hvqNd, hvqSub, hesNd, hesSub⟩
  | cons e rest ih =>
    unfold stageIncidentEdges
    simp only [List.foldlM_cons, Bind.bind, Except.bind]
    obtain ⟨heW, hSrcW, hDstW⟩ := hLocalW e (List.mem_cons_self ..)
    obtain ⟨es₁, hAdd, hesNd1, hesSub1⟩ := addStagedEdge_complete hesNd hesSub heW hEWLen
    obtain ⟨q₁, hQ1, hvqNd1, hvqSub1⟩ := enqueueAnchor_complete hvqNd hvqSub hSrcW hWLen
    obtain ⟨q₂, hQ2, hvqNd2, hvqSub2⟩ := enqueueAnchor_complete hvqNd1 hvqSub1 hDstW hWLen
    simp only [hAdd, hQ1, hQ2, Pure.pure, Except.pure]
    exact ih q₂ es₁ (fun x hx => hLocalW x (List.mem_cons_of_mem e hx))
      hvqNd2 hvqSub2 hesNd1 hesSub1

private theorem bfsStageLoop_complete (snap : Snapshot) (seeds : List Anchor) (b : Budgets)
    (adm : ClosureWitness snap seeds b)
    (fuel : Nat) (visited queue : List Anchor) (edges : List Edge)
    (hFuel : visited.length + fuel = b.nodes)
    (hvqNd : (visited ++ queue).Nodup)
    (hvqSub : ∀ x ∈ visited ++ queue, x ∈ adm.nodesWitness)
    (hesNd : edges.Nodup)
    (hesSub : ∀ e ∈ edges, e ∈ adm.edgesWitness) :
    ∃ vOut eOut docOut,
      bfsStageLoop snap b fuel visited queue edges (sumEntryBytes snap visited) =
        .ok (vOut, eOut, docOut) ∧
      vOut.Nodup ∧ eOut.Nodup ∧ docOut = sumEntryBytes snap vOut := by
  induction fuel generalizing visited queue edges with
  | zero =>
    have hLen := (nodup_subset_bounds (fun _ => 0) hvqNd hvqSub).1
    have hq0 : queue.length = 0 := by
      have hWL := adm.nodesLe
      simp [List.length_append] at hLen
      omega
    cases queue with
    | nil =>
      have hvNd : visited.Nodup := by simpa using hvqNd
      exact ⟨visited, edges, sumEntryBytes snap visited, rfl, hvNd, hesNd, rfl⟩
    | cons u qRest => simp at hq0
  | succ f ih =>
    cases queue with
    | nil =>
      have hvNd : visited.Nodup := by simpa using hvqNd
      exact ⟨visited, edges, sumEntryBytes snap visited, rfl, hvNd, hesNd, rfl⟩
    | cons u qRest =>
      simp only [bfsStageLoop, Bind.bind, Except.bind]
      have huW : u ∈ adm.nodesWitness :=
        hvqSub u (List.mem_append_right _ (List.mem_cons_self ..))
      have huAct : entryLiveActive snap u = true := (adm.liveAndVis u huW).1
      rw [checkEntryLive_eq_ok_of_active huAct]
      simp only
      have hvNextEq : visited ++ (u :: qRest) = (visited ++ [u]) ++ qRest := by simp
      have hvqNd' : ((visited ++ [u]) ++ qRest).Nodup := hvNextEq ▸ hvqNd
      have hvqSub' : ∀ x ∈ (visited ++ [u]) ++ qRest, x ∈ adm.nodesWitness := by
        intro x hx; exact hvqSub x (hvNextEq.symm ▸ hx)
      have hvNextNd : (visited ++ [u]).Nodup := by
        -- prefix of a Nodup list is Nodup
        have hSubPref : ∀ (a b : List Anchor), (a ++ b).Nodup → a.Nodup := by
          intro a b hnd
          induction a with
          | nil => simp
          | cons x xs iha =>
            rw [List.cons_append, List.nodup_cons] at hnd
            exact List.nodup_cons.mpr ⟨fun hm => hnd.1 (List.mem_append_left _ hm), iha hnd.2⟩
        exact hSubPref (visited ++ [u]) qRest hvqNd'
      have hvNextSub : ∀ x ∈ visited ++ [u], x ∈ adm.nodesWitness :=
        fun x hx => hvqSub' x (List.mem_append_left _ hx)
      have hDocEq : sumEntryBytes snap visited + entryBodyBytes snap u =
          sumEntryBytes snap (visited ++ [u]) := by
        simp [sumEntryBytes_append, sumEntryBytes]
      have hDocBound : sumEntryBytes snap (visited ++ [u]) ≤ b.docBytes := by
        have hSumLe := (nodup_subset_bounds (entryBodyBytes snap) hvNextNd hvNextSub).2
        rw [← sumEntryBytes_eq_foldr, ← sumEntryBytes_eq_foldr] at hSumLe
        exact Nat.le_trans hSumLe adm.docBytesLe
      have hNotGtDoc : ¬ (sumEntryBytes snap visited + entryBodyBytes snap u > b.docBytes) := by
        omega
      simp only [hNotGtDoc, ↓reduceIte]
      have huCl : InClosureNodes snap seeds u := (adm.nodesExact u).mp huW
      have hLocalW : ∀ e ∈ incidentDisclosureEdges snap u,
          e ∈ adm.edgesWitness ∧ e.src ∈ adm.nodesWitness ∧ e.dst ∈ adm.nodesWitness := by
        intro e he
        exact ⟨(adm.edgesExact e).mpr (InClosureEdges.expand huCl he),
               (adm.nodesExact e.src).mpr (InClosureNodes.edgeSrc huCl he),
               (adm.nodesExact e.dst).mpr (InClosureNodes.edgeDst huCl he)⟩
      obtain ⟨qNext, edges', hStage, hvqNdNext, hvqSubNext, hesNdNext, hesSubNext⟩ :=
        stageIncidentEdges_complete adm.nodesLe adm.edgesLe
          (visited ++ [u]) qRest edges (incidentDisclosureEdges snap u)
          hLocalW hvqNd' hvqSub' hesNd hesSub
      rw [hStage]
      simp only
      rw [hDocEq]
      have hFuel' : (visited ++ [u]).length + f = b.nodes := by
        simp [List.length_append]; omega
      exact ih (visited ++ [u]) qNext edges' hFuel' hvqNdNext hvqSubNext hesNdNext hesSubNext

/-- **Reverse Completeness (`readClosure_complete` — No Spurious Withholding)**:
    Whenever `ClosureAdmissible snap seeds b` holds (under order-invariant encoding cost),
    `readClosure snap seeds b` is guaranteed to succeed and return `.ok payload`. -/
theorem readClosure_complete (snap : Snapshot) (seeds : List Anchor) (b : Budgets)
    (hCostInv : OrderInvariantCost snap.encodeCostFn)
    (hAdm : ClosureAdmissible snap seeds b) :
    ∃ payload, readClosure snap seeds b = .ok payload := by
  rcases hAdm with ⟨adm⟩
  unfold readClosure
  have hSeedsW : ∀ s ∈ seeds, s ∈ adm.nodesWitness :=
    fun s hs => (adm.nodesExact s).mpr (InClosureNodes.seed hs)
  obtain ⟨q0, hEnq, hq0Nd, hq0Sub⟩ :=
    enqueueSeeds_complete adm.nodesLe seeds [] hSeedsW List.nodup_nil (fun _ h => nomatch h)
  have hEnqEq : enqueueSeeds seeds b.nodes = .ok q0 := hEnq
  rw [hEnqEq]
  simp only
  obtain ⟨nodes, edges, docBytes, hBfs, hNodesNd, hEdgesNd, _⟩ :=
    bfsStageLoop_complete snap seeds b adm b.nodes [] q0 []
      (by simp) (by simpa using hq0Nd) (by simpa using hq0Sub)
      List.nodup_nil (fun _ h => nomatch h)
  dsimp [sumEntryBytes] at hBfs
  rw [hBfs]
  simp only
  -- Obtain exactness of `nodes` and `edges` from `bfsStageLoop_props`
  obtain ⟨hSeedsQ0, _, hQ0Sound, hQ0Len⟩ :=
    enqueueSeeds_fold_props snap seeds seeds [] b.nodes
      (fun _ hx => hx) (fun _ h => nomatch h) (Nat.zero_le _) hEnqEq
  obtain ⟨hNodesIff, hEdgesIff, _, _, _, _⟩ :=
    bfsStageLoop_props snap seeds b b.nodes [] q0 [] 0
      (fun _ h => nomatch h) hQ0Sound (fun _ h => nomatch h)
      (fun s hs => Or.inr (hSeedsQ0 s hs)) (fun _ h => nomatch h)
      (by simp [hQ0Len]) (Nat.zero_le _) (Nat.zero_le _) hBfs
  have hSameNodes : ∀ u, u ∈ nodes ↔ u ∈ adm.nodesWitness :=
    fun u => Iff.trans (hNodesIff u) (adm.nodesExact u).symm
  have hSameEdges : ∀ e, e ∈ edges ↔ e ∈ adm.edgesWitness :=
    fun e => Iff.trans (hEdgesIff e) (adm.edgesExact e).symm
  have hEncEq : snap.encodeCostFn nodes edges =
      snap.encodeCostFn adm.nodesWitness adm.edgesWitness :=
    hCostInv nodes adm.nodesWitness edges adm.edgesWitness
      hNodesNd adm.nodesNodup hEdgesNd adm.edgesNodup hSameNodes hSameEdges
  have hNotGtEnc : ¬ (snap.encodeCostFn nodes edges > b.encodedBytes) := by
    have hLe := adm.encBytesLe
    omega
  simp only [hNotGtEnc, ↓reduceIte]
  have hProveNil : proveStagedNodes snap nodes = [] := by
    rw [proveStagedNodes_empty_iff]
    intro u hu
    exact (adm.liveAndVis u ((hSameNodes u).mp hu)).2
  rw [hProveNil]
  exact ⟨_, rfl⟩

/-- Helper tracking `Nodup` and `sumEntryBytes` on successful `readClosure` runs. -/
private theorem readClosure_nodup_and_bytes (snap : Snapshot) (seeds : List Anchor) (b : Budgets)
    {payload : ClosurePayload}
    (hok : readClosure snap seeds b = .ok payload) :
    payload.nodes.Nodup ∧ payload.edges.Nodup ∧
    sumEntryBytes snap payload.nodes = payload.docBytes ∧
    snap.encodeCostFn payload.nodes payload.edges = payload.encodedBytes := by
  -- Re-use `readClosure_all_or_nothing` + `bfsStageLoop` structural preservation:
  unfold readClosure at hok
  cases hEnq : enqueueSeeds seeds b.nodes with
  | error err => cases err <;> simp [hEnq] at hok
  | ok q0 =>
    simp only [hEnq] at hok
    cases hBfs : bfsStageLoop snap b b.nodes [] q0 [] 0 with
    | error err => cases err <;> simp [hBfs] at hok
    | ok triple =>
      rcases triple with ⟨nodes, edges, docBytes⟩
      simp only [hBfs] at hok
      by_cases hEnc : snap.encodeCostFn nodes edges > b.encodedBytes
      · simp [hEnc] at hok
      · simp only [hEnc, ↓reduceIte] at hok
        cases hProve : proveStagedNodes snap nodes with
        | cons w ws => simp [hProve] at hok
        | nil =>
          simp only [hProve] at hok
          injection hok with hp; subst hp
          -- Prove `enqueueSeeds` produces `Nodup` `q0`:
          have hq0Nd : q0.Nodup := by
            suffices ∀ (rs q : List Anchor), q.Nodup →
                ∀ qOut, rs.foldlM (fun acc s => enqueueAnchor [] acc s b.nodes) q = .ok qOut →
                qOut.Nodup by
              exact this seeds [] List.nodup_nil q0 hEnq
            intro rs
            induction rs with
            | nil =>
              intro q hnd qOut hs
              simp only [List.foldlM, Pure.pure, Except.pure] at hs
              injection hs with hs'; subst hs'; exact hnd
            | cons s ss ihs =>
              intro q hnd qOut hs
              simp only [List.foldlM_cons, Bind.bind, Except.bind] at hs
              cases h1 : enqueueAnchor [] q s b.nodes with
              | error _ => simp [h1] at hs
              | ok q1 =>
                simp only [h1] at hs
                have hnd1 : q1.Nodup := by
                  unfold enqueueAnchor at h1
                  by_cases hm : (([] : List Anchor).contains s || q.contains s) = true
                  · simp only [hm] at h1; injection h1 with h1'; subst h1'; exact hnd
                  · simp only [Bool.not_eq_true] at hm; simp only [hm] at h1
                    by_cases hc : ([] : List Anchor).length + q.length ≥ b.nodes
                    · simp only [hc, ↓reduceIte] at h1; nomatch h1
                    · simp only [hc, ↓reduceIte] at h1; injection h1 with h1'; subst h1'
                      apply nodup_append_singleton hnd
                      simp only [Bool.or_eq_false_iff, List.contains_eq_mem, decide_eq_false_iff_not] at hm
                      exact hm.2
                exact ihs q1 hnd1 qOut hs
          -- Prove `bfsStageLoop` preserves `(visited ++ queue).Nodup`, `edges.Nodup`, and `docBytes = sumEntryBytes snap visited`:
          suffices ∀ (fuel : Nat) (vis q : List Anchor) (es : List Edge),
              (vis ++ q).Nodup → es.Nodup →
              bfsStageLoop snap b fuel vis q es (sumEntryBytes snap vis) = .ok (nodes, edges, docBytes) →
              nodes.Nodup ∧ edges.Nodup ∧ sumEntryBytes snap nodes = docBytes by
            obtain ⟨hn, he, hd⟩ := this b.nodes [] q0 [] (by simpa using hq0Nd) List.nodup_nil hBfs
            exact ⟨hn, he, hd, rfl⟩
          intro fuel
          induction fuel with
          | zero =>
            intro vis q es hvq hes hs
            cases q with
            | nil =>
              simp [bfsStageLoop] at hs
              obtain ⟨rfl, rfl, rfl⟩ := hs
              exact ⟨by simpa using hvq, hes, rfl⟩
            | cons u qr => simp [bfsStageLoop] at hs
          | succ f ihf =>
            intro vis q es hvq hes hs
            cases q with
            | nil =>
              simp [bfsStageLoop] at hs
              obtain ⟨rfl, rfl, rfl⟩ := hs
              exact ⟨by simpa using hvq, hes, rfl⟩
            | cons u qr =>
              simp only [bfsStageLoop, Bind.bind, Except.bind] at hs
              cases hLive : checkEntryLive snap u with
              | error _ => simp [hLive] at hs
              | ok bodySz =>
                simp only [hLive] at hs
                have hBodyEq : bodySz = entryBodyBytes snap u := by
                  unfold checkEntryLive at hLive
                  unfold entryBodyBytes
                  cases hp : snap.findEntry? u with
                  | none => simp [hp] at hLive
                  | some pinned =>
                    simp only [hp] at hLive ⊢
                    cases hh : snap.headRev? u.doc with
                    | none => simp [hh] at hLive
                    | some hr =>
                      simp only [hh] at hLive
                      cases he : snap.findEntry? { doc := u.doc, rev := hr, eid := u.eid } with
                      | none => simp [he] at hLive
                      | some heEnt =>
                        simp only [he] at hLive
                        by_cases hst : (heEnt.status == .active) = true
                        · simp only [hst, ↓reduceIte] at hLive; injection hLive with hb; exact hb.symm
                        · simp [hst] at hLive
                by_cases hDoc : sumEntryBytes snap vis + bodySz > b.docBytes
                · simp [hDoc] at hs
                · simp only [hDoc, ↓reduceIte] at hs
                  cases hStg : stageIncidentEdges (vis ++ [u]) qr es (incidentDisclosureEdges snap u) b with
                  | error _ => simp [hStg] at hs
                  | ok pair =>
                    rcases pair with ⟨qNext, esNext⟩
                    simp only [hStg] at hs
                    have hvqShift : ((vis ++ [u]) ++ qr).Nodup := by simpa using hvq
                    have hStgNd : ((vis ++ [u]) ++ qNext).Nodup ∧ esNext.Nodup := by
                      suffices ∀ (ls : List Edge) (qq : List Anchor) (ee : List Edge),
                          ((vis ++ [u]) ++ qq).Nodup → ee.Nodup →
                          stageIncidentEdges (vis ++ [u]) qq ee ls b = .ok (qNext, esNext) →
                          ((vis ++ [u]) ++ qNext).Nodup ∧ esNext.Nodup by
                        exact this (incidentDisclosureEdges snap u) qr es hvqShift hes hStg
                      intro ls
                      induction ls with
                      | nil =>
                        intro qq ee hnd1 hnd2 h0
                        simp only [stageIncidentEdges, List.foldlM, Pure.pure, Except.pure] at h0
                        injection h0 with hp; injection hp with hqEq heEq; subst hqEq; subst heEq
                        exact ⟨hnd1, hnd2⟩
                      | cons e rest ihl =>
                        intro qq ee hnd1 hnd2 h0
                        unfold stageIncidentEdges at h0
                        simp only [List.foldlM_cons, Bind.bind, Except.bind] at h0
                        cases ha : addStagedEdge ee e b.edges with
                        | error _ => simp [ha] at h0
                        | ok ee1 =>
                          simp only [ha] at h0
                          cases hq1 : enqueueAnchor (vis ++ [u]) qq e.src b.nodes with
                          | error _ => simp [hq1] at h0
                          | ok qq1 =>
                            simp only [hq1] at h0
                            cases hq2 : enqueueAnchor (vis ++ [u]) qq1 e.dst b.nodes with
                            | error _ => simp [hq2] at h0
                            | ok qq2 =>
                              simp only [hq2, Pure.pure, Except.pure] at h0
                              have enqNd : ∀ {qIn qO : List Anchor} {x : Anchor},
                                  ((vis ++ [u]) ++ qIn).Nodup →
                                  enqueueAnchor (vis ++ [u]) qIn x b.nodes = .ok qO →
                                  ((vis ++ [u]) ++ qO).Nodup := by
                                intro qIn qO x hndIn heqIn
                                unfold enqueueAnchor at heqIn
                                by_cases hm : ((vis ++ [u]).contains x || qIn.contains x) = true
                                · simp only [hm] at heqIn; injection heqIn with h'; subst h'; exact hndIn
                                · simp only [Bool.not_eq_true] at hm; simp only [hm] at heqIn
                                  by_cases hc : (vis ++ [u]).length + qIn.length ≥ b.nodes
                                  · simp only [hc, ↓reduceIte] at heqIn; nomatch heqIn
                                  · simp only [hc, ↓reduceIte] at heqIn; injection heqIn with h'; subst h'
                                    simp only [Bool.or_eq_false_iff, List.contains_eq_mem, decide_eq_false_iff_not] at hm
                                    have hxNot : x ∉ (vis ++ [u]) ++ qIn := by
                                      intro hmem
                                      rcases List.mem_append.mp hmem with hv | hq
                                      · exact hm.1 hv
                                      · exact hm.2 hq
                                    simpa [List.append_assoc] using nodup_append_singleton hndIn hxNot
                              have ee1Nd : ee1.Nodup := by
                                unfold addStagedEdge at ha
                                by_cases hm : ee.contains e = true
                                · simp only [hm] at ha; injection ha with h'; subst h'; exact hnd2
                                · simp only [Bool.not_eq_true] at hm; simp only [hm] at ha
                                  by_cases hc : ee.length ≥ b.edges
                                  · simp only [hc, ↓reduceIte] at ha; nomatch ha
                                  · simp only [hc, ↓reduceIte] at ha; injection ha with h'; subst h'
                                    apply nodup_append_singleton hnd2
                                    simp only [List.contains_eq_mem, decide_eq_false_iff_not] at hm
                                    exact hm
                              exact ihl qq2 ee1 (enqNd (enqNd hnd1 hq1) hq2) ee1Nd h0
                    have hSumVis : sumEntryBytes snap vis + bodySz = sumEntryBytes snap (vis ++ [u]) := by
                      rw [hBodyEq, sumEntryBytes_append]
                      simp [sumEntryBytes]
                    rw [hSumVis] at hs
                    exact ihf (vis ++ [u]) qNext esNext hStgNd.1 hStgNd.2 hs

/-- **Full Biconditional Characterization (`readClosure_ok_iff`)**:
    Under order-invariant serialization cost, `readClosure snap seeds b` returns `.ok payload`
    **if and only if** `ClosureAdmissible snap seeds b` holds (combining Soundness, Exactness,
    All-or-Nothing Budget/Provenance Safety, and Reverse Completeness / Zero Spurious Withholding). -/
theorem readClosure_ok_iff (snap : Snapshot) (seeds : List Anchor) (b : Budgets)
    (hCostInv : OrderInvariantCost snap.encodeCostFn) :
    (∃ payload, readClosure snap seeds b = .ok payload) ↔ ClosureAdmissible snap seeds b := by
  constructor
  · rintro ⟨payload, hok⟩
    obtain ⟨hNodesIff, hEdgesIff, hLiveVis, hNLe, hELe, hDocLe, hEncLe⟩ :=
      readClosure_all_or_nothing snap seeds b hok
    obtain ⟨hNodesNd, hEdgesNd, hBytesEq, hEncEq⟩ := readClosure_nodup_and_bytes snap seeds b hok
    exact
      ⟨{ nodesWitness := payload.nodes
       , edgesWitness := payload.edges
       , nodesNodup   := hNodesNd
       , edgesNodup   := hEdgesNd
       , nodesExact   := hNodesIff
       , edgesExact   := hEdgesIff
       , liveAndVis   := hLiveVis
       , nodesLe      := hNLe
       , edgesLe      := hELe
       , docBytesLe   := hBytesEq ▸ hDocLe
       , encBytesLe   := hEncEq ▸ hEncLe
       }⟩
  · exact readClosure_complete snap seeds b hCostInv

/-! ## 4. Multi-Seed `partial_withheld` Delivery (`ReadDelivery` in `pgstore/closure.go`) -/

structure DeliveryPayload where
  healthySeeds  : List Anchor
  nodes         : List Anchor
  edges         : List Edge
  withheldSeeds : List (Anchor × List WithheldItem)
  deriving DecidableEq, Repr

inductive DeliveryResult where
  | ok (payload : DeliveryPayload)
  | allWithheld (reasons : List WithheldItem)
  | budgetExceeded (dim : BudgetDim)
  deriving DecidableEq, Repr

/-- Multi-seed `partial_withheld` delivery (`ReadDelivery` in `pgstore/closure.go` lines 99–174):
    Isolates per-seed staleness/withholding whole-closure while failing the entire request closed
    on any budget overflow. -/
def readDelivery (snap : Snapshot) (seeds : List Anchor) (b : Budgets) : DeliveryResult :=
  let rec loop (rem : List Anchor)
      (healthySeeds : List Anchor) (mergedNodes : List Anchor) (mergedEdges : List Edge)
      (withheld : List (Anchor × List WithheldItem)) : DeliveryResult :=
    match rem with
    | [] =>
      if healthySeeds.isEmpty then
        .allWithheld (withheld.foldl (fun acc p => acc ++ p.2) [])
      else if mergedNodes.length > b.nodes then .budgetExceeded .nodes
      else if mergedEdges.length > b.edges then .budgetExceeded .edges
      else if sumEntryBytes snap mergedNodes > b.docBytes then .budgetExceeded .docBytes
      else
        let enc := snap.encodeCostFn mergedNodes mergedEdges
        if enc > b.encodedBytes then .budgetExceeded .encodedBytes
        else .ok { healthySeeds := healthySeeds, nodes := mergedNodes,
                   edges := mergedEdges, withheldSeeds := withheld }
    | s :: ss =>
      match readClosure snap [s] b with
      | .budgetExceeded dim => .budgetExceeded dim
      | .withheld ws        => loop ss healthySeeds mergedNodes mergedEdges (withheld ++ [(s, ws)])
      | .ok c               =>
        let nodes' := (mergedNodes ++ c.nodes).eraseDups
        let edges' := (mergedEdges ++ c.edges).eraseDups
        loop ss (healthySeeds ++ [s]) nodes' edges' withheld
  loop seeds [] [] [] []

private theorem mem_eraseDups_iff [BEq α] [LawfulBEq α] {xs : List α} {a : α} :
    a ∈ xs.eraseDups ↔ a ∈ xs := by
  exact List.mem_eraseDups

private theorem readDelivery_loop_props (snap : Snapshot) (b : Budgets)
    (rem healthySeeds mergedNodes : List Anchor) (mergedEdges : List Edge)
    (withheld : List (Anchor × List WithheldItem))
    (hNodesIff : ∀ u, u ∈ mergedNodes ↔ InClosureNodes snap healthySeeds u)
    (hLiveVis : ∀ u ∈ mergedNodes, entryLiveActive snap u = true ∧ revisionVisible snap u.doc u.rev = true)
    (hWithheldBad : ∀ p ∈ withheld, ∃ ws, readClosure snap [p.1] b = .withheld ws)
    {out : DeliveryPayload}
    (hok : readDelivery.loop snap b rem healthySeeds mergedNodes mergedEdges withheld = .ok out) :
    out.healthySeeds ≠ [] ∧
    (∀ u, u ∈ out.nodes ↔ InClosureNodes snap out.healthySeeds u) ∧
    (∀ u ∈ out.nodes, entryLiveActive snap u = true ∧ revisionVisible snap u.doc u.rev = true) ∧
    (∀ p ∈ out.withheldSeeds, ∃ ws, readClosure snap [p.1] b = .withheld ws) ∧
    out.nodes.length ≤ b.nodes ∧
    out.edges.length ≤ b.edges ∧
    sumEntryBytes snap out.nodes ≤ b.docBytes ∧
    snap.encodeCostFn out.nodes out.edges ≤ b.encodedBytes := by
  induction rem generalizing healthySeeds mergedNodes mergedEdges withheld with
  | nil =>
    simp only [readDelivery.loop] at hok
    by_cases hEmpty : healthySeeds.isEmpty = true
    · simp [hEmpty] at hok
    · simp only [Bool.not_eq_true] at hEmpty
      simp only [hEmpty] at hok
      by_cases hN : mergedNodes.length > b.nodes
      · simp [hN] at hok
      · simp only [hN, ↓reduceIte] at hok
        by_cases hE : mergedEdges.length > b.edges
        · simp [hE] at hok
        · simp only [hE, ↓reduceIte] at hok
          by_cases hDoc : sumEntryBytes snap mergedNodes > b.docBytes
          · simp [hDoc] at hok
          · simp only [hDoc, ↓reduceIte] at hok
            by_cases hEnc : snap.encodeCostFn mergedNodes mergedEdges > b.encodedBytes
            · simp [hEnc] at hok
            · simp [hEnc] at hok
              subst hok
              have hNe : healthySeeds ≠ [] := by
                intro hNil; subst hNil; simp at hEmpty
              exact ⟨hNe, hNodesIff, hLiveVis, hWithheldBad,
                     Nat.le_of_not_lt hN, Nat.le_of_not_lt hE,
                     Nat.le_of_not_lt hDoc, Nat.le_of_not_lt hEnc⟩
  | cons s ss ih =>
    simp only [readDelivery.loop] at hok
    cases hRc : readClosure snap [s] b with
    | budgetExceeded dim => simp [hRc] at hok
    | withheld ws =>
      simp only [hRc] at hok
      apply ih healthySeeds mergedNodes mergedEdges (withheld ++ [(s, ws)]) hNodesIff hLiveVis _ hok
      intro p hp
      rcases List.mem_append.mp hp with hw | hs
      · exact hWithheldBad p hw
      · rw [List.mem_singleton.mp hs]
        exact ⟨ws, hRc⟩
    | ok c =>
      simp only [hRc] at hok
      obtain ⟨hcNodes, _, hcLiveVis, _, _, _, _⟩ := readClosure_all_or_nothing snap [s] b hRc
      have hNodesIff' : ∀ u, u ∈ (mergedNodes ++ c.nodes).eraseDups ↔
          InClosureNodes snap (healthySeeds ++ [s]) u := by
        intro u
        rw [List.mem_eraseDups, List.mem_append, hNodesIff u, hcNodes u,
            closure_union_additive snap healthySeeds [s] u]
      have hLiveVis' : ∀ u ∈ (mergedNodes ++ c.nodes).eraseDups,
          entryLiveActive snap u = true ∧ revisionVisible snap u.doc u.rev = true := by
        intro u hu
        rw [List.mem_eraseDups, List.mem_append] at hu
        rcases hu with hm | hc
        · exact hLiveVis u hm
        · exact hcLiveVis u hc
      exact ih (healthySeeds ++ [s]) (mergedNodes ++ c.nodes).eraseDups
        (mergedEdges ++ c.edges).eraseDups withheld hNodesIff' hLiveVis' hWithheldBad hok

/-- Theorem (`readDelivery` Soundness & Closure Completeness under `partial_withheld`):
    Whenever `readDelivery` succeeds with `out`, `out.nodes` equals the **exact** required-disclosure
    closure `Cl_T(out.healthySeeds)` (transitively closed, zero missing prerequisites/corrections),
    every delivered node is active and provenance-verified at `T`, every withheld seed genuinely
    failed `readClosure`, and the merged union obeys all four budgets `(B_V, B_E, B_doc, B_bytes)`. -/
theorem readDelivery_sound_and_closed (snap : Snapshot) (seeds : List Anchor) (b : Budgets)
    {out : DeliveryPayload}
    (hok : readDelivery snap seeds b = .ok out) :
    out.healthySeeds ≠ [] ∧
    (∀ u, u ∈ out.nodes ↔ InClosureNodes snap out.healthySeeds u) ∧
    (∀ u ∈ out.nodes, entryLiveActive snap u = true ∧ revisionVisible snap u.doc u.rev = true) ∧
    (∀ p ∈ out.withheldSeeds, ∃ ws, readClosure snap [p.1] b = .withheld ws) ∧
    out.nodes.length ≤ b.nodes ∧
    out.edges.length ≤ b.edges ∧
    sumEntryBytes snap out.nodes ≤ b.docBytes ∧
    snap.encodeCostFn out.nodes out.edges ≤ b.encodedBytes := by
  unfold readDelivery at hok
  apply readDelivery_loop_props snap b seeds [] [] [] [] _ _ _ hok
  · intro u
    constructor
    · intro h; nomatch h
    · intro h
      have hFalse : False := by
        have hLFP := closure_least_fixed_point (snap := snap) (seeds := [])
          (PV := fun _ => False) (PE := fun _ => False)
          (fun _ hs => nomatch hs)
          (fun _ hf _ _ => nomatch hf)
        exact hLFP.1 u h
      exact False.elim hFalse
  · intro _ h; nomatch h
  · intro _ h; nomatch h

/-! ## 5. Concrete Executable Fixtures (Cyclic/Diamond Closure, Drift, Budget, Depth-16) -/

def defaultTestBudgets : Budgets :=
  { nodes := 32, edges := 64, docBytes := 16384, encodedBytes := 16384 }

/-- Running example from `core/guard/guard_test.go` augmented with a diamond + cycle `(e2 <-> e3)`
    and weak `related` link from `x1 -> e1`. -/
def mkRunningSnapshot (driftE4 : Bool) : Snapshot :=
  let a (doc : String) (eid : String) : Anchor := { doc := doc, rev := 1, eid := eid }
  { sources :=
      [ { sourceId := "s_ok", content := "valid-bytes" }
      , { sourceId := "s_e4", content := if driftE4 then "tampered-bytes" else "snap-0419-bytes" }
      ]
  , projections :=
      [ { projectionId := "p_ok", sourceId := "s_ok", sliceText := "valid", digest := "H:valid" }
      , { projectionId := "p_e4", sourceId := "s_e4", sliceText := "snap-0419", digest := "H:snap-0419" }
      ]
  , manifests :=
      [ { doc := "d1", rev := 1, projectionId := "p_ok" }
      , { doc := "d_e4", rev := 1, projectionId := "p_e4" }
      ]
  , heads := [ { doc := "d1", headRev := 1 }, { doc := "d_e4", headRev := 1 } ]
  , entries :=
      [ { anchor := a "d1" "e1", bodyBytes := 60, status := .active }
      , { anchor := a "d1" "e2", bodyBytes := 60, status := .active }
      , { anchor := a "d1" "e3", bodyBytes := 60, status := .active }
      , { anchor := a "d_e4" "e4", bodyBytes := 50, status := .active }
      , { anchor := a "d1" "e5", bodyBytes := 40, status := .active }
      , { anchor := a "d1" "x1", bodyBytes := 40, status := .active }
      ]
  , links :=
      [ { kind := .requires, src := a "d1" "e1", dst := a "d1" "e2" }
      , { kind := .requires, src := a "d1" "e2", dst := a "d1" "e3" }
      , { kind := .requires, src := a "d1" "e3", dst := a "d1" "e2" } -- cycle between e2 and e3
      , { kind := .corrects, src := a "d_e4" "e4", dst := a "d1" "e1" } -- head incoming correction
      , { kind := .supplements, src := a "d1" "e5", dst := a "d1" "e1" }
      , { kind := .related, src := a "d1" "x1", dst := a "d1" "e1" } -- weak link (must NOT enter Cl)
      ]
  , hashFn := fun s => "H:" ++ s
  }

def sampleHealthyClosureCount : Nat :=
  match readClosure (mkRunningSnapshot false) [{ doc := "d1", rev := 1, eid := "e1" }] defaultTestBudgets with
  | .ok c => c.nodes.length
  | _     => 0

def sampleDriftedClosureIsWithheld : Bool :=
  match readClosure (mkRunningSnapshot true) [{ doc := "d1", rev := 1, eid := "e1" }] defaultTestBudgets with
  | .withheld _ => true
  | _           => false

def sampleTightBudgetIsExceeded : Bool :=
  let tight := { defaultTestBudgets with nodes := 3 }
  match readClosure (mkRunningSnapshot false) [{ doc := "d1", rev := 1, eid := "e1" }] tight with
  | .budgetExceeded .nodes => true
  | _                      => false

def samplePartialDeliveryNodes : List Anchor :=
  let seeds := [{ doc := "d1", rev := 1, eid := "e1" }, { doc := "d1", rev := 1, eid := "x1" }]
  match readDelivery (mkRunningSnapshot true) seeds defaultTestBudgets with
  | .ok d => d.nodes
  | _     => []

/-- Build a projection chain `p_0 -> p_1 -> ... -> p_n` (`n` parent hops). -/
def mkLineageChainSnapshot (maxIdx : Nat) : Snapshot :=
  let projs := (List.range (maxIdx + 1)).map fun i =>
    { projectionId := s!"p_{i}"
    , sourceId := "s0"
    , parentId := if i == maxIdx then none else some s!"p_{i + 1}"
    , sliceText := "ok"
    , digest := "H:ok" : ProjectionRecord }
  { sources := [{ sourceId := "s0", content := "ok-source" }]
  , projections := projs
  , manifests := []
  , heads := []
  , entries := []
  , links := []
  , hashFn := fun s => "H:" ++ s
  }

def sampleDepth15And16Vis : Bool × Bool :=
  ( projectionVisible (mkLineageChainSnapshot 15) "p_0"
  , projectionVisible (mkLineageChainSnapshot 16) "p_0" )

end SmashFormal.Closure
