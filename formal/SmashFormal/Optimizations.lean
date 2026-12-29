/-
  SmashFormal.Optimizations
  =========================
  Mechanized Lean 4 formalization of four theoretical & architectural optimizations
  derived from the boundary analysis of SMASH's core invariants:

  1. Polarized Directed Closure (`PolarizedClosure`):
     Separates `.rule` polarity from `.modifier` polarity so shared `supplements`/`corrects`
     records never bridge unrelated rules into a single fault-contagion component, while still
     delivering every rule's modifiers, prerequisites, and standalone modifier host rules.
  2. Entry-Granularity Provenance Manifests (`EntryManifest`):
     Refines `pm_manifest` from document-revision `(doc, rev)` granularity to entry
     `(doc, rev, eid)` granularity, eliminating same-day co-tenancy false drops (`rem:granularity`).
  3. Closure-Safe Supersession Quotient (`SupersessionQuotient`):
     Collapses self-contained `supersedes` chains to their active maximal frontier, proving
     universal `O(1)` (`length = 1`) payload size across arbitrary `days : Nat` (resolving the
     57-day 16 kB linear correction chain cliff).
  4. Proof-Carrying Hybrid Guard (`Lexical ∪ Cite-to-Act`):
     Combines lexical and cited attributions with mandatory verified citations on `.destructive`
     calls, strictly subsuming both `Lexical` and `Cited` `Task` guards while closing parameter-
     aliasing bypasses.
-/

import SmashFormal.Closure
import SmashFormal.Gate
import SmashFormal.Guard

namespace SmashFormal.Optimizations

open SmashFormal.Closure
open SmashFormal.Gate
open SmashFormal.Guard

/-! ## 1. Polarized Directed Closure (`PolarizedClosure`) -/

/-- Polarity of a node inside a closure expansion:
    - `.rule`: primary rules (seeds, host rules of seed modifiers, and `requires` targets)
    - `.modifier`: qualifying `corrects`/`supplements` records pulled in backward onto a node. -/
inductive Polarity where
  | rule
  | modifier
  deriving DecidableEq, Repr

/-- Polarized directed expansion step from `(pol, u)`:
    - Outgoing `requires` in `u`'s revision always enter as `.rule`.
    - Local or current-head incoming `corrects`/`supplements` targeting `u` enter as `.modifier`.
    - Outgoing `corrects`/`supplements` `(u -> r)` are followed ONLY when `pol == .rule` and
      `u ∈ seeds` (so retrieving a standalone modifier seed still pulls in its host rule `r`,
      whereas a modifier `m` pulled in backward from `r_1` NEVER spreads sideways to unrelated `r_2`). -/
def polarizedStep (snap : Snapshot) (seeds : List Anchor)
    (pol : Polarity) (u : Anchor) : List (Polarity × Anchor) :=
  let outReq := (snap.links.filter fun l =>
    l.src == u && l.kind == .requires).map (fun l => (.rule, l.dst))
  let localInMod := (snap.links.filter fun l =>
    l.src.doc == u.doc && l.src.rev == u.rev &&
    l.kind.isBidirectionalDisclosure && l.dst == u).map (fun l => (.modifier, l.src))
  let headInMod := (snap.links.filter fun l =>
    l.kind.isBidirectionalDisclosure &&
    snap.headRev? l.src.doc == some l.src.rev &&
    l.dst.doc == u.doc && l.dst.eid == u.eid).map (fun l => (.modifier, l.src))
  let seedOutHost :=
    if pol == .rule && seeds.contains u then
      (snap.links.filter fun l =>
        l.src == u && l.kind.isBidirectionalDisclosure).map (fun l => (.rule, l.dst))
    else []
  outReq ++ localInMod ++ headInMod ++ seedOutHost

/-- Inductive polarized closure membership. -/
inductive InPolarizedClosure (snap : Snapshot) (seeds : List Anchor) :
    Polarity → Anchor → Prop where
  | seed {s : Anchor} : s ∈ seeds → InPolarizedClosure snap seeds .rule s
  | expand {p₁ p₂ : Polarity} {u v : Anchor} :
      InPolarizedClosure snap seeds p₁ u →
      (p₂, v) ∈ polarizedStep snap seeds p₁ u →
      InPolarizedClosure snap seeds p₂ v

private theorem polarizedStep_in_incident (snap : Snapshot) (seeds : List Anchor)
    (p₁ p₂ : Polarity) (u v : Anchor)
    (hstep : (p₂, v) ∈ polarizedStep snap seeds p₁ u) :
    ∃ e ∈ incidentDisclosureEdges snap u, v = e.src ∨ v = e.dst := by
  unfold polarizedStep at hstep
  simp only [List.append_assoc, List.mem_append, List.mem_map, List.mem_filter] at hstep
  rcases hstep with ⟨l, ⟨hlMem, hCond⟩, hPair⟩ |
                    ⟨l, ⟨hlMem, hCond⟩, hPair⟩ |
                    ⟨l, ⟨hlMem, hCond⟩, hPair⟩ |
                    hSeedOut
  · -- outgoing requires
    injection hPair with _ hvEq
    simp only [Bool.and_eq_true, beq_iff_eq] at hCond
    refine ⟨l, ?_, Or.inr hvEq.symm⟩
    unfold incidentDisclosureEdges
    apply List.mem_append_left
    rw [List.mem_filter]
    refine ⟨hlMem, ?_⟩
    rcases hCond with ⟨rfl, hKind⟩
    simp [hKind, LinkKind.isRequiredDisclosure]
  · -- local incoming modifier
    injection hPair with _ hvEq
    simp only [Bool.and_eq_true, beq_iff_eq] at hCond
    refine ⟨l, ?_, Or.inl hvEq.symm⟩
    unfold incidentDisclosureEdges
    apply List.mem_append_left
    rw [List.mem_filter]
    refine ⟨hlMem, ?_⟩
    rcases hCond with ⟨⟨⟨hd, hr⟩, hbi⟩, hdst⟩
    simp [hd, hr, hbi, hdst]
  · -- head incoming modifier
    injection hPair with _ hvEq
    refine ⟨l, ?_, Or.inl hvEq.symm⟩
    unfold incidentDisclosureEdges
    apply List.mem_append_right
    rw [List.mem_filter]
    exact ⟨hlMem, hCond⟩
  · -- seed outgoing host rule
    split at hSeedOut
    · simp only [List.mem_map, List.mem_filter] at hSeedOut
      obtain ⟨l, ⟨hlMem, hCond⟩, hPair⟩ := hSeedOut
      injection hPair with _ hvEq
      simp only [Bool.and_eq_true, beq_iff_eq] at hCond
      refine ⟨l, ?_, Or.inr hvEq.symm⟩
      unfold incidentDisclosureEdges
      apply List.mem_append_left
      rw [List.mem_filter]
      refine ⟨hlMem, ?_⟩
      rcases hCond with ⟨rfl, hbi⟩
      have hreq : l.kind.isRequiredDisclosure = true := by
        cases hk : l.kind <;> simp [hk, LinkKind.isBidirectionalDisclosure, LinkKind.isRequiredDisclosure] at hbi ⊢
      simp [hreq]
    · nomatch hSeedOut

/-- **Theorem 1a (`polarized_subset_unpolarized`)**:
    Polarized closure never adds any node outside standard `InClosureNodes` (strictly tighter or
    equal blast radius). -/
theorem polarized_subset_unpolarized {snap : Snapshot} {seeds : List Anchor}
    {pol : Polarity} {u : Anchor}
    (hp : InPolarizedClosure snap seeds pol u) :
    InClosureNodes snap seeds u := by
  induction hp with
  | seed hs => exact InClosureNodes.seed hs
  | expand _ hstep ih =>
    obtain ⟨e, heInc, hEnd⟩ := polarizedStep_in_incident snap seeds _ _ _ _ hstep
    rcases hEnd with rfl | rfl
    · exact InClosureNodes.edgeSrc ih heInc
    · exact InClosureNodes.edgeDst ih heInc

/-- **Theorem 1b (`polarized_preserves_modifiers_and_prereqs`)**:
    Polarized closure retains:
    (1) every seed `s ∈ seeds` as `.rule`,
    (2) every outgoing `requires` target of any included node `(pol, u)`,
    (3) every current-head incoming `corrects`/`supplements` modifier of any included node `(pol, u)`,
    (4) every host rule modified by a seed `s ∈ seeds` in `s`'s revision. -/
theorem polarized_preserves_modifiers_and_prereqs (snap : Snapshot) (seeds : List Anchor) :
    (∀ s ∈ seeds, InPolarizedClosure snap seeds .rule s) ∧
    (∀ pol u l, InPolarizedClosure snap seeds pol u →
      l ∈ snap.links → l.src = u → l.kind = .requires →
      InPolarizedClosure snap seeds .rule l.dst) ∧
    (∀ pol u l, InPolarizedClosure snap seeds pol u →
      l ∈ snap.links → l.kind.isBidirectionalDisclosure = true →
      snap.headRev? l.src.doc = some l.src.rev →
      l.dst.doc = u.doc → l.dst.eid = u.eid →
      InPolarizedClosure snap seeds .modifier l.src) ∧
    (∀ s l, s ∈ seeds → l ∈ snap.links → l.src = s →
      l.kind.isBidirectionalDisclosure = true →
      InPolarizedClosure snap seeds .rule l.dst) := by
  refine ⟨fun _ hs => InPolarizedClosure.seed hs, ?_, ?_, ?_⟩
  · intro pol u l hu hl hsrc hkind
    apply InPolarizedClosure.expand hu
    unfold polarizedStep
    simp only [List.append_assoc, List.mem_append]
    apply Or.inl
    rw [List.mem_map]
    refine ⟨l, List.mem_filter.mpr ⟨hl, ?_⟩, rfl⟩
    simp [hsrc, hkind]
  · intro pol u l hu hl hbi hhead hdoc heid
    apply InPolarizedClosure.expand hu
    unfold polarizedStep
    simp only [List.append_assoc, List.mem_append]
    apply Or.inr; apply Or.inr; apply Or.inl
    rw [List.mem_map]
    refine ⟨l, List.mem_filter.mpr ⟨hl, ?_⟩, rfl⟩
    simp [hbi, hhead, hdoc, heid]
  · intro s l hs hl hsrc hbi
    have hsRule : InPolarizedClosure snap seeds .rule s := InPolarizedClosure.seed hs
    apply InPolarizedClosure.expand hsRule
    unfold polarizedStep
    simp only [List.append_assoc, List.mem_append]
    apply Or.inr; apply Or.inr; apply Or.inr
    have hCond : (Polarity.rule == .rule && seeds.contains s) = true := by
      simp [List.contains_eq_mem, hs]
    simp only [hCond, ↓reduceIte, List.mem_map]
    refine ⟨l, List.mem_filter.mpr ⟨hl, ?_⟩, rfl⟩
    simp [hsrc, hbi]

/-- Executable bounded deduplicating BFS for polarized closure (`readPolarizedClosure`). -/
def readPolarizedClosure (snap : Snapshot) (seeds : List Anchor) (b : Budgets) :
    Option (List Anchor) :=
  let initQueue : List (Polarity × Anchor) := (seeds.map (fun s => (.rule, s))).eraseDups
  let rec loop : Nat → List (Polarity × Anchor) → List (Polarity × Anchor) →
      Option (List (Polarity × Anchor))
    | _, visited, [] => some visited
    | 0, _, _ :: _ => none
    | fuel + 1, visited, (pol, u) :: qRest =>
      if !entryLiveActive snap u then none
      else
        let visited' := visited ++ [(pol, u)]
        let nexts := (polarizedStep snap seeds pol u).filter fun pa =>
          !(visited'.contains pa || qRest.contains pa)
        let qNext := qRest ++ nexts.eraseDups
        if visited'.length + qNext.length > b.nodes then none
        else loop fuel visited' qNext
  match loop (b.nodes * 2 + 1) [] initQueue with
  | none => none
  | some pairs =>
    let nodes := (pairs.map (·.2)).eraseDups
    if (proveStagedNodes snap nodes).isEmpty then some nodes else none

/-- Bridge-modifier fixture: `m` supplements both `r1` and `r2`, while `r2` has drifted `e_bad`. -/
def mkBridgeSnapshot : Snapshot :=
  let a (doc eid : String) : Anchor := { doc := doc, rev := 1, eid := eid }
  { sources :=
      [ { sourceId := "s_ok", content := "valid-bytes" }
      , { sourceId := "s_bad", content := "tampered-bytes" }
      ]
  , projections :=
      [ { projectionId := "p_ok", sourceId := "s_ok", sliceText := "valid", digest := "H:valid" }
      , { projectionId := "p_bad", sourceId := "s_bad", sliceText := "expected", digest := "H:expected" }
      ]
  , manifests :=
      [ { doc := "d1", rev := 1, projectionId := "p_ok" }
      , { doc := "d_bad", rev := 1, projectionId := "p_bad" }
      ]
  , heads := [ { doc := "d1", headRev := 1 }, { doc := "d_bad", headRev := 1 } ]
  , entries :=
      [ { anchor := a "d1" "r1", bodyBytes := 40, status := .active }
      , { anchor := a "d1" "r2", bodyBytes := 40, status := .active }
      , { anchor := a "d1" "m",  bodyBytes := 40, status := .active }
      , { anchor := a "d_bad" "e_bad", bodyBytes := 40, status := .active }
      ]
  , links :=
      [ { kind := .supplements, src := a "d1" "m", dst := a "d1" "r1" }
      , { kind := .supplements, src := a "d1" "m", dst := a "d1" "r2" }
      , { kind := .corrects, src := a "d_bad" "e_bad", dst := a "d1" "r2" }
      ]
  , hashFn := fun s => "H:" ++ s
  }

def sampleBridgeStandardVsPolarized : Bool × Bool :=
  let r1 : Anchor := { doc := "d1", rev := 1, eid := "r1" }
  let m  : Anchor := { doc := "d1", rev := 1, eid := "m" }
  let stdOk := match readClosure mkBridgeSnapshot [r1] defaultTestBudgets with
    | .ok _ => true | _ => false
  let polOk := readPolarizedClosure mkBridgeSnapshot [r1] defaultTestBudgets == some [r1, m]
  (stdOk, polOk)

/-- **Theorem 1c (`polarized_eliminates_bridge_contagion`)**:
    On `mkBridgeSnapshot`, standard symmetric `readClosure` on `[r1]` fails (withheld due to
    sideways contagion `r1 <- m -> r2 <- e_bad`), whereas `readPolarizedClosure` succeeds and
    delivers exact `[r1, m]`. -/
theorem polarized_eliminates_bridge_contagion :
    sampleBridgeStandardVsPolarized = (false, true) := by
  decide

/-! ## 2. Entry-Granularity Provenance Manifests (`EntryManifest`) -/

/-- Fine-grained manifest item binding `(doc, rev, eid)` directly to `projectionId`. -/
structure EntryManifestItem where
  doc          : String
  rev          : Nat
  eid          : String
  projectionId : String
  deriving DecidableEq, Repr

/-- Entry-granularity `Visible_T` check (`pm_entry_reason`). -/
def entryRevisionReason (snap : Snapshot) (emanifests : List EntryManifestItem)
    (u : Anchor) : Option WithheldReason :=
  let items := emanifests.filter (fun m => m.doc == u.doc && m.rev == u.rev && m.eid == u.eid)
  if items.isEmpty then some .missingRevision
  else items.findSome? (fun m => projectionReason snap m.projectionId)

def entryRevisionVisible (snap : Snapshot) (emanifests : List EntryManifestItem) (u : Anchor) : Bool :=
  (entryRevisionReason snap emanifests u).isNone

/-- Active head entries whose OWN `(doc, headRev, eid)` manifest cites any backing key of `c`. -/
def entryCitingEntries (snap : Snapshot) (emanifests : List EntryManifestItem)
    (c : Candidate) : List Anchor :=
  let keys := backingKeys snap c
  let entries := snap.entries.filter fun e =>
    e.status == .active &&
    snap.heads.any (fun hd => e.anchor.doc == hd.doc && e.anchor.rev == hd.headRev) &&
    emanifests.any (fun m =>
      m.doc == e.anchor.doc && m.rev == e.anchor.rev && m.eid == e.anchor.eid &&
      match snap.findProjection? m.projectionId with
      | none   => false
      | some p => keys.contains p.projectionId || keys.contains p.sourceId)
  (entries.map (·.anchor)).eraseDups

/-- Entry-granularity closure health: stages `Cl_T({e})` via `bfsStageLoop` and checks
    `entryRevisionVisible` per staged anchor rather than whole-document-revision `revisionVisible`. -/
def entryClosureHealthy (snap : Snapshot) (emanifests : List EntryManifestItem)
    (e : Anchor) (b : Budgets) : Bool :=
  match enqueueSeeds [e] b.nodes with
  | .error _ => false
  | .ok q0 =>
    match bfsStageLoop snap b b.nodes [] q0 [] 0 with
    | .error _ => false
    | .ok (nodes, edges, _) =>
      snap.encodeCostFn nodes edges ≤ b.encodedBytes &&
      nodes.all (fun u => entryRevisionVisible snap emanifests u)

def inEntryWithheldStar (snap : Snapshot) (emanifests : List EntryManifestItem)
    (b : Budgets) (c : Candidate) : Prop :=
  ∃ e ∈ entryCitingEntries snap emanifests c, entryClosureHealthy snap emanifests e b = false

def distinctEntryCited (snap : Snapshot) (emanifests : List EntryManifestItem)
    (cands : List Candidate) : List Anchor :=
  let vis := cands.filter (fun c => projectionVisible snap c.projectionId)
  (vis.foldl (fun acc c => acc ++ entryCitingEntries snap emanifests c) []).eraseDups

def entryGateEval (snap : Snapshot) (emanifests : List EntryManifestItem)
    (cands : List Candidate) (lim : GateLimits) : Except GateError (List Bool) :=
  if cands.length > lim.maxCandidates then .error .capExceeded
  else if (distinctEntryCited snap emanifests cands).length > lim.maxEntries then .error .capExceeded
  else
    .ok <| cands.map fun c =>
      projectionVisible snap c.projectionId &&
      (entryCitingEntries snap emanifests c).all
        (fun e => entryClosureHealthy snap emanifests e lim.closure)

/-- **Theorem 2a (`entryGate_sound_and_complete`)**:
    Entry-granularity `entryGateEval` achieves exact entry-level zero-leakage and zero-false-drops
    within gate caps, completely removing the document-revision co-tenancy caveat (`rem:granularity`). -/
theorem entryGate_sound_and_complete (snap : Snapshot) (emanifests : List EntryManifestItem)
    (cands : List Candidate) (lim : GateLimits) {mask : List Bool}
    (hok : entryGateEval snap emanifests cands lim = .ok mask) :
    mask.length = cands.length ∧
    ∀ p ∈ cands.zip mask,
      (p.2 = true ↔ (projectionVisible snap p.1.projectionId = true ∧
                     ¬ inEntryWithheldStar snap emanifests lim.closure p.1)) := by
  unfold entryGateEval at hok
  by_cases hc : cands.length > lim.maxCandidates
  · simp [hc] at hok
  · simp only [hc, ↓reduceIte] at hok
    by_cases he : (distinctEntryCited snap emanifests cands).length > lim.maxEntries
    · simp [he] at hok
    · simp only [he, ↓reduceIte] at hok
      injection hok with hm; subst hm
      refine ⟨List.length_map .., ?_⟩
      intro p hp
      have zipMap : ∀ (xs : List Candidate) (f : Candidate → Bool) (q : Candidate × Bool),
          q ∈ xs.zip (xs.map f) → q.2 = f q.1 := by
        intro xs f
        induction xs with
        | nil => intro _ h; nomatch h
        | cons x xs ih =>
          intro q hq
          rcases List.mem_cons.mp hq with rfl | hr
          · rfl
          · exact ih q hr
      rw [zipMap cands _ p hp]
      simp only [Bool.and_eq_true, List.all_eq_true, inEntryWithheldStar, not_exists, not_and]
      constructor
      · intro ⟨hv, hall⟩
        refine ⟨hv, fun e heMem hBad => ?_⟩
        rw [hall e heMem] at hBad; nomatch hBad
      · intro ⟨hv, hNoBad⟩
        refine ⟨hv, fun e heMem => ?_⟩
        cases hch : entryClosureHealthy snap emanifests e lim.closure with
        | true  => rfl
        | false => exact False.elim (hNoBad e heMem hch)

def mkSameDayCoTenancyFixture : Snapshot × List EntryManifestItem :=
  let eOk  : Anchor := { doc := "d1", rev := 1, eid := "e_ok" }
  let eBad : Anchor := { doc := "d1", rev := 1, eid := "e_bad" }
  let snap : Snapshot :=
    { sources :=
        [ { sourceId := "s_ok", content := "intact-bytes" }
        , { sourceId := "s_bad", content := "drifted-bytes" }
        ]
    , projections :=
        [ { projectionId := "p_ok", sourceId := "s_ok", sliceText := "intact", digest := "H:intact" }
        , { projectionId := "p_bad", sourceId := "s_bad", sliceText := "orig", digest := "H:orig" }
        ]
    , manifests :=
        [ { doc := "d1", rev := 1, projectionId := "p_ok" }
        , { doc := "d1", rev := 1, projectionId := "p_bad" }
        ]
    , heads := [{ doc := "d1", headRev := 1 }]
    , entries :=
        [ { anchor := eOk, bodyBytes := 32, status := .active }
        , { anchor := eBad, bodyBytes := 32, status := .active }
        ]
    , links := []
    , hashFn := fun s => "H:" ++ s
    }
  let eman : List EntryManifestItem :=
    [ { doc := "d1", rev := 1, eid := "e_ok", projectionId := "p_ok" }
    , { doc := "d1", rev := 1, eid := "e_bad", projectionId := "p_bad" }
    ]
  (snap, eman)

def sampleSameDayRevVsEntryVis : Bool × Bool :=
  let (snap, eman) := mkSameDayCoTenancyFixture
  let eOk : Anchor := { doc := "d1", rev := 1, eid := "e_ok" }
  ( revisionVisible snap "d1" 1
  , entryClosureHealthy snap eman eOk defaultTestBudgets )

/-- **Theorem 2b (`entryManifest_eliminates_same_day_false_drop`)**:
    When `e_ok` and `e_bad` share daily document `(d1, rev=1)` and `p_bad` drifts, document-level
    `revisionVisible` rejects `(d1, 1)` (`false`), whereas entry-level `entryClosureHealthy` keeps
    `e_ok` healthy (`true`) while rejecting `e_bad` (`false`). -/
theorem entryManifest_eliminates_same_day_false_drop :
    sampleSameDayRevVsEntryVis = (false, true) ∧
    entryClosureHealthy mkSameDayCoTenancyFixture.1 mkSameDayCoTenancyFixture.2
      { doc := "d1", rev := 1, eid := "e_bad" } defaultTestBudgets = false := by
  decide

/-! ## 3. Closure-Safe Supersession Quotient (`SupersessionQuotient`) -/

/-- Whether `u` is superseded by at least one active peer `newer ∈ closureNodes` via `supEdges`. -/
def isSupersededIn (closureNodes : List Anchor) (supEdges : List (Anchor × Anchor))
    (u : Anchor) : Bool :=
  supEdges.any (fun p => closureNodes.contains p.1 && p.2 == u)

/-- Active Frontier Quotient: filters `closureNodes` to maximal elements not superseded by any
    active member of `closureNodes`. -/
def frontierQuotient (closureNodes : List Anchor) (supEdges : List (Anchor × Anchor)) :
    List Anchor :=
  closureNodes.filter (fun u => !(isSupersededIn closureNodes supEdges u))

/-- **Theorem 3a (`supersessionQuotient_preserves_maximal_active`)**:
    An anchor `u` belongs to `frontierQuotient closureNodes supEdges` iff `u ∈ closureNodes` and
    no `newer ∈ closureNodes` supersedes `u`. -/
theorem supersessionQuotient_preserves_maximal_active
    (closureNodes : List Anchor) (supEdges : List (Anchor × Anchor)) (u : Anchor) :
    u ∈ frontierQuotient closureNodes supEdges ↔
      (u ∈ closureNodes ∧ ∀ newer ∈ closureNodes, (newer, u) ∉ supEdges) := by
  unfold frontierQuotient isSupersededIn
  rw [List.mem_filter]
  simp only [Bool.not_eq_true', List.any_eq_false]
  constructor
  · rintro ⟨hu, hNo⟩
    refine ⟨hu, ?_⟩
    intro newer hNewer hEdge
    have hf := hNo (newer, u) hEdge
    simp [List.contains_eq_mem, hNewer] at hf
  · rintro ⟨hu, hNo⟩
    refine ⟨hu, ?_⟩
    rintro ⟨n, target⟩ hEdge
    by_cases htu : target = u
    · subst htu
      by_cases hn : n ∈ closureNodes
      · exact False.elim (hNo n hn hEdge)
      · simp [List.contains_eq_mem, hn]
    · simp [beq_eq_false_iff_ne.mpr htu]

/-- Day `d` revision anchor in a daily self-contained supersession chain. -/
def mkDayAnchor (d : Nat) : Anchor :=
  { doc := "ops", rev := d + 1, eid := "rule" }

/-- Uncompacted closure nodes across `days` consecutive revisions (`days + 1` nodes total). -/
def chainNodes : Nat → List Anchor
  | 0     => [mkDayAnchor 0]
  | d + 1 => mkDayAnchor (d + 1) :: chainNodes d

/-- Daily total-supersession links `(e_{k+1} supersedes e_k)` for `0 <= k < days`. -/
def chainSupEdges : Nat → List (Anchor × Anchor)
  | 0     => []
  | d + 1 => (mkDayAnchor (d + 1), mkDayAnchor d) :: chainSupEdges d

private theorem chainNodes_length (days : Nat) : (chainNodes days).length = days + 1 := by
  induction days with
  | zero => rfl
  | succ d ih => simp [chainNodes, ih]

private theorem chainSupEdges_snd_rev_le {days : Nat} {p : Anchor × Anchor}
    (hp : p ∈ chainSupEdges days) : p.2.rev ≤ days := by
  induction days with
  | zero => nomatch hp
  | succ d ih =>
    simp only [chainSupEdges, List.mem_cons] at hp
    rcases hp with rfl | hr
    · simp [mkDayAnchor]
    · have := ih hr; omega

private theorem chainNodes_mem_pred {d : Nat} {u : Anchor}
    (hu : u ∈ chainNodes d) :
    ∃ k ≤ d, u = mkDayAnchor k := by
  induction d with
  | zero =>
    simp only [chainNodes, List.mem_singleton] at hu
    exact ⟨0, Nat.le_refl 0, hu⟩
  | succ d' ih =>
    simp only [chainNodes, List.mem_cons] at hu
    rcases hu with rfl | hr
    · exact ⟨d' + 1, Nat.le_refl _, rfl⟩
    · obtain ⟨k, hkLe, rfl⟩ := ih hr
      exact ⟨k, Nat.le_succ_of_le hkLe, rfl⟩

private theorem chainNodes_contains_le {days k : Nat} (hk : k ≤ days) :
    mkDayAnchor k ∈ chainNodes days := by
  induction days with
  | zero =>
    have hk0 : k = 0 := by omega
    subst hk0; exact List.mem_singleton.mpr rfl
  | succ d ih =>
    by_cases hEq : k = d + 1
    · subst hEq; exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem _ (ih (by omega))

private theorem chainSupEdges_contains_lt {days k : Nat} (hk : k < days) :
    (mkDayAnchor (k + 1), mkDayAnchor k) ∈ chainSupEdges days := by
  induction days with
  | zero => omega
  | succ d ih =>
    by_cases hEq : k = d
    · subst hEq; exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem _ (ih (by omega))

/-- **Theorem 3b (`supersessionChain_constant_one_for_all_days`)**:
    For **EVERY** horizon `days : Nat` (`0, 1, ..., 57, 100, 10000, ...`):
    - The uncompacted closure `chainNodes days` grows linearly (`days + 1` nodes),
    - Whereas `frontierQuotient (chainNodes days) (chainSupEdges days)` equals the **exact**
      singleton `[mkDayAnchor days]` of constant size `1`! -/
theorem supersessionChain_constant_one_for_all_days (days : Nat) :
    (chainNodes days).length = days + 1 ∧
    frontierQuotient (chainNodes days) (chainSupEdges days) = [mkDayAnchor days] ∧
    (frontierQuotient (chainNodes days) (chainSupEdges days)).length = 1 := by
  refine ⟨chainNodes_length days, ?_⟩
  have hEq : frontierQuotient (chainNodes days) (chainSupEdges days) = [mkDayAnchor days] := by
    cases days with
    | zero => rfl
    | succ d =>
      simp only [frontierQuotient, chainNodes, List.filter_cons]
      have hHeadNotSup : isSupersededIn (mkDayAnchor (d + 1) :: chainNodes d)
          (chainSupEdges (d + 1)) (mkDayAnchor (d + 1)) = false := by
        unfold isSupersededIn
        rw [List.any_eq_false]
        intro p hp
        have hRevLe := chainSupEdges_snd_rev_le hp
        have hNe : p.2 ≠ mkDayAnchor (d + 1) := by
          intro hEqP
          rw [hEqP] at hRevLe
          simp [mkDayAnchor] at hRevLe
          omega
        simp [beq_eq_false_iff_ne.mpr hNe]
      have hTailNil : List.filter
          (fun u => !isSupersededIn (mkDayAnchor (d + 1) :: chainNodes d) (chainSupEdges (d + 1)) u)
          (chainNodes d) = [] := by
        rw [List.filter_eq_nil_iff]
        intro u hu
        obtain ⟨k, hkLe, rfl⟩ := chainNodes_mem_pred hu
        have hEdge : (mkDayAnchor (k + 1), mkDayAnchor k) ∈ chainSupEdges (d + 1) :=
          chainSupEdges_contains_lt (by omega)
        have hNewerMem : mkDayAnchor (k + 1) ∈ mkDayAnchor (d + 1) :: chainNodes d :=
          chainNodes_contains_le (days := d + 1) (by omega)
        have hSupTrue : isSupersededIn (mkDayAnchor (d + 1) :: chainNodes d)
            (chainSupEdges (d + 1)) (mkDayAnchor k) = true := by
          unfold isSupersededIn
          rw [List.any_eq_true]
          have hCont : (mkDayAnchor (d + 1) :: chainNodes d).contains (mkDayAnchor (k + 1)) = true :=
            List.contains_iff_mem.mpr hNewerMem
          exact ⟨(mkDayAnchor (k + 1), mkDayAnchor k), hEdge, by simp only [hCont, beq_self_eq_true, Bool.and_self]⟩
        simp [hSupTrue]
      simp [hHeadNotSup, hTailNil]
  exact ⟨hEq, by rw [hEq]; rfl⟩

def sample100DayFullVsFrontier : Nat × Nat :=
  ( (chainNodes 100).length
  , (frontierQuotient (chainNodes 100) (chainSupEdges 100)).length )

/-! ## 4. Proof-Carrying Hybrid Guard (`Lexical ∪ Cite-to-Act`) -/

def lexicalPrescribing (s : GuardStore) (call : Call) : List String :=
  prescribing s { kind := .task, attribution := .lexical, tools := [] } call

def citedPrescribing (s : GuardStore) (call : Call) : List String :=
  prescribing s { kind := .task, attribution := .cited, tools := [] } call

/-- Combined `Lexical ∪ Cited` prescribing set. -/
def hybridPrescribing (s : GuardStore) (call : Call) : List String :=
  (lexicalPrescribing s call ++ citedPrescribing s call).eraseDups

/-- Proof-carrying requirement for `.destructive` calls: at least one declared citation must
    resolve to a valid store record whose task closure is healthy (`∉ withheldSet s`). -/
def hasVerifiedHealthyCitation (s : GuardStore) (call : Call) : Bool :=
  let w := withheldSet s
  (citedPrescribing s call).any (fun id => recordValid s id && !(w.contains id))

/-- Hybrid task-scoped guard check (`Lexical ∪ Cite-to-Act` + Destructive Proof Obligation). -/
def isHybridTaskBlocked (s : GuardStore) (tools : List (String × ToolMode)) (call : Call) : Bool :=
  if call.tool == "abstain" then false
  else
    let cfg : GuardConfig := { kind := .task, tools := tools }
    match cfg.toolMode? call.tool with
    | none      => false
    | some mode =>
      if !mode.isMutating then false
      else
        let w := withheldSet s
        let hitW := (hybridPrescribing s call).any (fun p => w.contains p)
        match mode with
        | .read        => false
        | .write       => hitW
        | .destructive => hitW || !(hasVerifiedHealthyCitation s call)

/-- **Theorem 4a (`hybridGuard_subsumes_lexical_and_cited`)**:
    Every call blocked by the `Task` guard under `.lexical` attribution OR under `.cited`
    attribution is ALSO blocked by `isHybridTaskBlocked` (monotone safety superset). -/
theorem hybridGuard_subsumes_lexical_and_cited (s : GuardStore)
    (tools : List (String × ToolMode)) (call : Call) :
    (isBlockedMutatingCall s { kind := .task, attribution := .lexical, tools := tools } call = true ∨
     isBlockedMutatingCall s { kind := .task, attribution := .cited, tools := tools } call = true) →
    isHybridTaskBlocked s tools call = true := by
  intro hOr
  by_cases hAbs : (call.tool == "abstain") = true
  · rcases hOr with hL | hC
    · simp [isBlockedMutatingCall, hAbs] at hL
    · simp [isBlockedMutatingCall, hAbs] at hC
  · simp only [Bool.not_eq_true] at hAbs
    unfold isHybridTaskBlocked
    unfold isBlockedMutatingCall at hOr
    unfold GuardConfig.toolMode? at hOr ⊢
    simp only [hAbs, Bool.false_eq_true, ↓reduceIte] at hOr ⊢
    cases hMode : (tools.find? (fun p => p.1 == call.tool)).map (·.2) with
    | none =>
      rcases hOr with hL | hC
      · simp [hMode] at hL
      · simp [hMode] at hC
    | some mode =>
      simp only [hMode] at hOr ⊢
      cases mode with
      | read =>
        rcases hOr with hL | hC
        · simp [ToolMode.isMutating] at hL
        · simp [ToolMode.isMutating] at hC
      | write =>
        simp only [ToolMode.isMutating, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
                   Bool.true_and, Bool.not_eq_true'] at hOr ⊢
        rw [List.any_eq_true]
        rcases hOr with hL | hC
        · simp only [callTriggers, sortStrings_isEmpty_eq] at hL
          have hLexEq : prescribing s { kind := .task, attribution := .lexical, tools := tools } call =
              lexicalPrescribing s call := rfl
          rw [hLexEq] at hL
          cases hf : List.filter (fun p => (withheldSet s).contains p) (lexicalPrescribing s call) with
          | nil => rw [hf] at hL; simp [sortStrings] at hL
          | cons p ps =>
            have hpMem : p ∈ List.filter (fun q => (withheldSet s).contains q) (lexicalPrescribing s call) := by
              rw [hf]; exact List.mem_cons_self ..
            obtain ⟨hpLex, hpW⟩ := List.mem_filter.mp hpMem
            refine ⟨p, ?_, hpW⟩
            unfold hybridPrescribing; rw [List.mem_eraseDups]; exact List.mem_append_left _ hpLex
        · simp only [callTriggers, sortStrings_isEmpty_eq] at hC
          have hCitEq : prescribing s { kind := .task, attribution := .cited, tools := tools } call =
              citedPrescribing s call := rfl
          rw [hCitEq] at hC
          cases hf : List.filter (fun p => (withheldSet s).contains p) (citedPrescribing s call) with
          | nil => rw [hf] at hC; simp [sortStrings] at hC
          | cons p ps =>
            have hpMem : p ∈ List.filter (fun q => (withheldSet s).contains q) (citedPrescribing s call) := by
              rw [hf]; exact List.mem_cons_self ..
            obtain ⟨hpCit, hpW⟩ := List.mem_filter.mp hpMem
            refine ⟨p, ?_, hpW⟩
            unfold hybridPrescribing; rw [List.mem_eraseDups]; exact List.mem_append_right _ hpCit
      | destructive =>
        simp only [ToolMode.isMutating, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
                   Bool.true_and, Bool.not_eq_true', Bool.or_eq_true] at hOr ⊢
        apply Or.inl
        rw [List.any_eq_true]
        rcases hOr with hL | hC
        · simp only [callTriggers, sortStrings_isEmpty_eq] at hL
          have hLexEq : prescribing s { kind := .task, attribution := .lexical, tools := tools } call =
              lexicalPrescribing s call := rfl
          rw [hLexEq] at hL
          cases hf : List.filter (fun p => (withheldSet s).contains p) (lexicalPrescribing s call) with
          | nil => rw [hf] at hL; simp [sortStrings] at hL
          | cons p ps =>
            have hpMem : p ∈ List.filter (fun q => (withheldSet s).contains q) (lexicalPrescribing s call) := by
              rw [hf]; exact List.mem_cons_self ..
            obtain ⟨hpLex, hpW⟩ := List.mem_filter.mp hpMem
            refine ⟨p, ?_, hpW⟩
            unfold hybridPrescribing; rw [List.mem_eraseDups]; exact List.mem_append_left _ hpLex
        · simp only [callTriggers, sortStrings_isEmpty_eq] at hC
          have hCitEq : prescribing s { kind := .task, attribution := .cited, tools := tools } call =
              citedPrescribing s call := rfl
          rw [hCitEq] at hC
          cases hf : List.filter (fun p => (withheldSet s).contains p) (citedPrescribing s call) with
          | nil => rw [hf] at hC; simp [sortStrings] at hC
          | cons p ps =>
            have hpMem : p ∈ List.filter (fun q => (withheldSet s).contains q) (citedPrescribing s call) := by
              rw [hf]; exact List.mem_cons_self ..
            obtain ⟨hpCit, hpW⟩ := List.mem_filter.mp hpMem
            refine ⟨p, ?_, hpW⟩
            unfold hybridPrescribing; rw [List.mem_eraseDups]; exact List.mem_append_right _ hpCit

/-- **Theorem 4b (`hybridGuard_blocks_uncited_or_faulted_destructive`)**:
    Any `.destructive` call allowed by `isHybridTaskBlocked` (`= false`) is guaranteed BOTH:
    (1) to have zero lexical or cited prescribing records in `withheldSet s`, AND
    (2) to carry at least one declared citation `cid ∈ citedPrescribing s call` that is `valid`
        and outside `withheldSet s` (closing the parameter-aliasing bypass on destructive tools). -/
theorem hybridGuard_blocks_uncited_or_faulted_destructive (s : GuardStore)
    (tools : List (String × ToolMode)) (call : Call)
    (hNotAbs : (call.tool == "abstain") = false)
    (hDest : ({ kind := .task, tools := tools } : GuardConfig).toolMode? call.tool = some .destructive)
    (hAllow : isHybridTaskBlocked s tools call = false) :
    (∀ p ∈ hybridPrescribing s call, p ∉ withheldSet s) ∧
    (∃ cid ∈ citedPrescribing s call, recordValid s cid = true ∧ cid ∉ withheldSet s) := by
  unfold isHybridTaskBlocked at hAllow
  simp only [hNotAbs, hDest, ToolMode.isMutating, Bool.not_true, Bool.false_eq_true,
             ↓reduceIte, Bool.or_eq_false_iff, Bool.not_eq_false'] at hAllow
  obtain ⟨hNoHit, hHasVer⟩ := hAllow
  refine ⟨?_, ?_⟩
  · intro p hp hpW
    rw [List.any_eq_false] at hNoHit
    exact hNoHit p hp (List.contains_iff_mem.mpr hpW)
  · unfold hasVerifiedHealthyCitation at hHasVer
    rw [List.any_eq_true] at hHasVer
    obtain ⟨cid, hCidMem, hCond⟩ := hHasVer
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.contains_eq_mem,
               decide_eq_false_iff_not] at hCond
    exact ⟨cid, hCidMem, hCond.1, hCond.2⟩

def sampleHybridAliasedBlockedVsCitedAllowed : Bool × Bool :=
  -- Aliased destructive call (`inv-us-alias` evades lexical token `"inventory-db-us"` of `e1`) without citations:
  let aliasedUncited : Call :=
    { tool := "restore_snapshot", identVals := some ["inv-us-alias"], cites := [] }
  -- Healthy destructive tool (`clean_archive` backed by intact `x1`) carrying verified citation `["x1"]`:
  let tools := (runningConfig .task).tools ++ [("clean_archive", .destructive)]
  let store := { runningStore with records := runningStore.records ++
      [{ id := "x2", tokens := ["clean_archive", "inventory-db-us"], valid := true }] }
  let citedHealthy : Call :=
    { tool := "clean_archive", identVals := some ["inventory-db-us"], cites := ["x2"] }
  ( isHybridTaskBlocked store tools aliasedUncited
  , isHybridTaskBlocked store tools citedHealthy )

/-! ## 5. Anchor-Union Supplement Compaction Soundness (`CompactSupplementCluster`) -/

/-- Entry-manifest items of a compacted successor `merged` inheriting the union of all
    `projectionId`s bound to any folded constituent anchor `u ∈ cluster`. -/
def compactClusterManifests (emanifests : List EntryManifestItem)
    (cluster : List Anchor) (merged : Anchor) : List EntryManifestItem :=
  (emanifests.filter fun m =>
    cluster.any (fun u => m.doc == u.doc && m.rev == u.rev && m.eid == u.eid)).map
    fun m => { doc := merged.doc, rev := merged.rev, eid := merged.eid, projectionId := m.projectionId }

/-- **Theorem 5 (`anchorUnionCompaction_preserves_entryVisibility`)**:
    When a non-empty supplement cluster `cluster` (every member having at least one entry-manifest
    row) is folded into a fresh compacted entry `merged` carrying `compactClusterManifests`,
    `merged` passes `entryRevisionVisible` under ANY underlying `M0` snapshot `snap` **if and only if**
    every folded constituent entry `u ∈ cluster` passes `entryRevisionVisible` (`0` false deliveries
    upon any constituent source drift, and `0` false drops when all constituents remain intact). -/
theorem anchorUnionCompaction_preserves_entryVisibility
    (snap : Snapshot) (emanifests : List EntryManifestItem)
    (cluster : List Anchor) (merged : Anchor)
    (hNonEmpty : cluster ≠ [])
    (hFresh : ∀ m ∈ emanifests, ¬(m.doc == merged.doc && m.rev == merged.rev && m.eid == merged.eid) = true)
    (hAnchored : ∀ u ∈ cluster, ∃ m ∈ emanifests,
      (m.doc == u.doc && m.rev == u.rev && m.eid == u.eid) = true) :
    entryRevisionVisible snap (emanifests ++ compactClusterManifests emanifests cluster merged) merged = true ↔
      ∀ u ∈ cluster, entryRevisionVisible snap emanifests u = true := by
  have hFilterOld :
      emanifests.filter (fun m => m.doc == merged.doc && m.rev == merged.rev && m.eid == merged.eid) = [] := by
    rw [List.filter_eq_nil_iff]
    exact hFresh
  have hFilterNew :
      (compactClusterManifests emanifests cluster merged).filter
        (fun m => m.doc == merged.doc && m.rev == merged.rev && m.eid == merged.eid) =
      compactClusterManifests emanifests cluster merged := by
    rw [List.filter_eq_self]
    intro m hm
    unfold compactClusterManifests at hm
    rw [List.mem_map] at hm
    obtain ⟨_, _, rfl⟩ := hm
    simp
  have hItemsEq :
      (emanifests ++ compactClusterManifests emanifests cluster merged).filter
        (fun m => m.doc == merged.doc && m.rev == merged.rev && m.eid == merged.eid) =
      compactClusterManifests emanifests cluster merged := by
    rw [List.filter_append, hFilterOld, List.nil_append, hFilterNew]
  have hCompNonEmpty : (compactClusterManifests emanifests cluster merged).isEmpty = false := by
    cases hc : cluster with
    | nil => exact False.elim (hNonEmpty hc)
    | cons u0 rest =>
      rw [← hc]
      obtain ⟨m0, hm0Mem, hm0Eq⟩ := hAnchored u0 (by simp [hc])
      have hInComp :
          { doc := merged.doc, rev := merged.rev, eid := merged.eid, projectionId := m0.projectionId } ∈
          compactClusterManifests emanifests cluster merged := by
        unfold compactClusterManifests
        rw [List.mem_map]
        refine ⟨m0, ?_, rfl⟩
        rw [List.mem_filter]
        refine ⟨hm0Mem, ?_⟩
        rw [List.any_eq_true]
        exact ⟨u0, by simp [hc], hm0Eq⟩
      cases hList : compactClusterManifests emanifests cluster merged with
      | nil => rw [hList] at hInComp; nomatch hInComp
      | cons _ _ => rfl
  constructor
  · intro hMergedVis u huMem
    unfold entryRevisionVisible entryRevisionReason at hMergedVis
    dsimp only at hMergedVis
    rw [hItemsEq, hCompNonEmpty] at hMergedVis
    simp only [Bool.false_eq_true, ↓reduceIte, Option.isNone_iff_eq_none,
               List.findSome?_eq_none_iff] at hMergedVis
    obtain ⟨m0, hm0Mem, hm0U⟩ := hAnchored u huMem
    have hUFilterNonEmpty :
        (emanifests.filter (fun m => m.doc == u.doc && m.rev == u.rev && m.eid == u.eid)).isEmpty = false := by
      have hm0In : m0 ∈ emanifests.filter (fun m => m.doc == u.doc && m.rev == u.rev && m.eid == u.eid) :=
        List.mem_filter.mpr ⟨hm0Mem, hm0U⟩
      cases hf : emanifests.filter (fun m => m.doc == u.doc && m.rev == u.rev && m.eid == u.eid) with
      | nil => rw [hf] at hm0In; nomatch hm0In
      | cons _ _ => rfl
    unfold entryRevisionVisible entryRevisionReason
    dsimp only
    rw [hUFilterNonEmpty]
    simp only [Bool.false_eq_true, ↓reduceIte, Option.isNone_iff_eq_none, List.findSome?_eq_none_iff]
    intro m hmIn
    obtain ⟨hmMem, hmU⟩ := List.mem_filter.mp hmIn
    have hMappedIn :
        { doc := merged.doc, rev := merged.rev, eid := merged.eid, projectionId := m.projectionId } ∈
        compactClusterManifests emanifests cluster merged := by
      unfold compactClusterManifests
      rw [List.mem_map]
      refine ⟨m, List.mem_filter.mpr ⟨hmMem, ?_⟩, rfl⟩
      rw [List.any_eq_true]
      exact ⟨u, huMem, hmU⟩
    exact hMergedVis { doc := merged.doc, rev := merged.rev, eid := merged.eid, projectionId := m.projectionId } hMappedIn
  · intro hAllVis
    unfold entryRevisionVisible entryRevisionReason
    dsimp only
    rw [hItemsEq, hCompNonEmpty]
    simp only [Bool.false_eq_true, ↓reduceIte, Option.isNone_iff_eq_none, List.findSome?_eq_none_iff]
    intro mMapped hmMapped
    unfold compactClusterManifests at hmMapped
    rw [List.mem_map] at hmMapped
    obtain ⟨mOrig, hmFilter, hEqMap⟩ := hmMapped
    obtain ⟨hmOrigMem, hAnyU⟩ := List.mem_filter.mp hmFilter
    rw [List.any_eq_true] at hAnyU
    obtain ⟨u, huMem, hmU⟩ := hAnyU
    have hUVis := hAllVis u huMem
    unfold entryRevisionVisible entryRevisionReason at hUVis
    dsimp only at hUVis
    have hmOrigInU : mOrig ∈ emanifests.filter (fun m => m.doc == u.doc && m.rev == u.rev && m.eid == u.eid) :=
      List.mem_filter.mpr ⟨hmOrigMem, hmU⟩
    have hUNonEmpty :
        (emanifests.filter (fun m => m.doc == u.doc && m.rev == u.rev && m.eid == u.eid)).isEmpty = false := by
      cases hf : emanifests.filter (fun m => m.doc == u.doc && m.rev == u.rev && m.eid == u.eid) with
      | nil => rw [hf] at hmOrigInU; nomatch hmOrigInU
      | cons _ _ => rfl
    rw [hUNonEmpty] at hUVis
    simp only [Bool.false_eq_true, ↓reduceIte, Option.isNone_iff_eq_none,
               List.findSome?_eq_none_iff] at hUVis
    have hReasonNone := hUVis mOrig hmOrigInU
    rw [← hEqMap]
    exact hReasonNone

def sampleCompactedHealthyVsDrifted : Bool × Bool :=
  let (snapDrifted, eman) := mkSameDayCoTenancyFixture
  let eOk : Anchor := { doc := "d1", rev := 1, eid := "e_ok" }
  let eBad : Anchor := { doc := "d1", rev := 1, eid := "e_bad" }
  let eMergedOk : Anchor := { doc := "d1", rev := 2, eid := "e_merged_ok" }
  let eMergedMix : Anchor := { doc := "d1", rev := 2, eid := "e_merged_mix" }
  let eman1 := eman ++ compactClusterManifests eman [eOk] eMergedOk
  let eman2 := eman1 ++ compactClusterManifests eman [eOk, eBad] eMergedMix
  ( entryRevisionVisible snapDrifted eman2 eMergedOk
  , entryRevisionVisible snapDrifted eman2 eMergedMix )

end SmashFormal.Optimizations
