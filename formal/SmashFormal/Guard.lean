/-
  SmashFormal.Guard
  =================
  Formalization of the Deterministic Tool-Boundary Guards (`core/guard/guard.go` & Paper §3.3):
  - `Window`, `Record`, `Dependency` (call-scoped), and `Task` (`W*`, task-scoped) guards
  - Both `Lexical` (token-matching) and `Cited` (`cite-to-act`) attributions
  - Exact closure equivalence (`mem_recordClosure_iff`) on arbitrary finite link graphs
  - Constructive proof of call-scoped `Dependency` guard execution-order dependence
    (`dependency_guard_order_dependent`: forward plan executes 2 prerequisite writes before
    blocking at step 3, whereas reversed plan blocks at step 1)
  - General theorem of `Task` guard execution-order independence (`task_guard_step_blocks_any_order`):
    under ANY ordering/permutation of tool calls, step-by-step execution NEVER runs a write/destructive
    call prescribed by any member of any faulted closure, while leaving intact tasks untouched
    (`task_guard_preserves_healthy_writes`).
-/

import SmashFormal.Closure

namespace SmashFormal.Guard

open SmashFormal.Closure

/-- Memory record as seen by the tool-boundary guard (`guard.Record`). -/
structure Record where
  id     : String
  /-- Tokenized normalized identifiers/tool names present in `Record.Text` (`hasToken` fallback). -/
  tokens : List String := []
  /-- Optional raw record text; when non-empty, `prescribing` runs exact `hasToken` boundary matching. -/
  text   : String := ""
  valid  : Bool
  deriving DecidableEq, Repr

/-- Typed edge between two record IDs (`guard.Link`). -/
structure GuardLink where
  kind   : LinkKind
  source : String
  target : String
  deriving DecidableEq, Repr

/-- Verification state read by the guard (`guard.Store`). -/
structure GuardStore where
  records : List Record
  links   : List GuardLink
  deriving DecidableEq, Repr

/-- Well-formedness precondition for `GuardStore`: every record carries a non-empty, unique ID. -/
def GuardStore.WellFormed (s : GuardStore) : Prop :=
  (s.records.map Record.id).Nodup ∧ ∀ r ∈ s.records, r.id ≠ ""

/-- Input-boundary validator rejecting empty or duplicate record IDs (`guard.ValidateStore`). -/
def GuardStore.validate (s : GuardStore) : Except String Unit :=
  let rec go (seen : List String) : List Record → Except String Unit
    | [] => .ok ()
    | r :: rs =>
      if r.id.isEmpty then .error "guard: empty record id"
      else if seen.contains r.id then .error s!"guard: duplicate record id \"{r.id}\""
      else go (r.id :: seen) rs
  go [] s.records

/-- Tool mutability mode (`guard.Mode`). Only `read` calls pass unchecked. -/
inductive ToolMode where
  | read
  | write
  | destructive
  deriving DecidableEq, Repr

def ToolMode.isMutating : ToolMode → Bool
  | .read        => false
  | .write       => true
  | .destructive => true

/-- Guard scope kind (`guard.Kind`). -/
inductive GuardKind where
  | window
  | record
  | dependency
  | task
  deriving DecidableEq, Repr

/-- Attribution mode (`guard.Attribution`). -/
inductive Attribution where
  | lexical
  | cited
  | hybrid
  deriving DecidableEq, Repr

/-- One planned tool call (`guard.Call`). -/
structure Call where
  tool      : String
  /-- Normalized identifier-argument values corresponding to `Config.IdentArgs` (`none` if missing). -/
  identVals : Option (List String) := some []
  cites     : List String := []
  deriving DecidableEq, Repr

/-- Guard configuration (`guard.Config`). -/
structure GuardConfig where
  kind        : GuardKind
  attribution : Attribution := .lexical
  tools       : List (String × ToolMode)
  window      : List String := []
  deriving DecidableEq, Repr

def GuardConfig.toolMode? (cfg : GuardConfig) (tool : String) : Option ToolMode :=
  (cfg.tools.find? (fun p => p.1 == tool)).map (·.2)

/-- Blocked write call index and triggering record IDs (`guard.Block`). -/
structure Block where
  call     : Nat
  triggers : List String
  deriving DecidableEq, Repr

/-- Whole-plan and step-by-step evaluation summary (`guard.Verdict`). -/
structure Verdict where
  blocked      : Bool
  stepExecuted : Nat
  blocks       : List Block
  deriving DecidableEq, Repr

/-! ## 1. Exact Graph Closure (`guard.Closure`) & Withheld Set `W*` (`guard.Withheld`) -/

/-- Neighbors contributed by one link for node `u` (`core/guard/guard.go` lines 113–126):
    outgoing `requires`, and both directions of `corrects` and `supplements`. -/
def edgeNeighbors (u : String) (l : GuardLink) : List String :=
  match l.kind with
  | .requires =>
    if l.source == u then [l.target] else []
  | .corrects | .supplements =>
    (if l.source == u then [l.target] else []) ++
    (if l.target == u then [l.source] else [])
  | _ => []

def neighbors (links : List GuardLink) (u : String) : List String :=
  links.flatMap (edgeNeighbors u)

/-- Inductive characterization of `guard.Closure(links, seed)`. -/
inductive InRecordClosure (links : List GuardLink) (seed : String) : String → Prop where
  | base : InRecordClosure links seed seed
  | step {u v : String} :
      InRecordClosure links seed u → v ∈ neighbors links u → InRecordClosure links seed v

/-- Finite vertex universe of `links` plus `seed`. -/
def closureUniverse (links : List GuardLink) (seed : String) : List String :=
  ([seed] ++ links.map (·.source) ++ links.map (·.target)).eraseDups

private theorem edgeNeighbors_endpoints {u v : String} {l : GuardLink}
    (hv : v ∈ edgeNeighbors u l) : v = l.source ∨ v = l.target := by
  unfold edgeNeighbors at hv
  cases hk : l.kind <;> simp only [hk] at hv
  · -- requires
    by_cases hs : (l.source == u) = true
    · simp [hs] at hv; exact Or.inr hv
    · simp [hs] at hv
  · -- corrects
    by_cases hs : (l.source == u) = true <;> by_cases ht : (l.target == u) = true <;>
      simp [hs, ht] at hv
    · rcases hv with rfl | rfl
      · exact Or.inr rfl
      · exact Or.inl rfl
    · exact Or.inr hv
    · exact Or.inl hv
  · -- supplements
    by_cases hs : (l.source == u) = true <;> by_cases ht : (l.target == u) = true <;>
      simp [hs, ht] at hv
    · rcases hv with rfl | rfl
      · exact Or.inr rfl
      · exact Or.inl rfl
    · exact Or.inr hv
    · exact Or.inl hv
  all_goals nomatch hv

private theorem neighbors_subset_universe (links : List GuardLink) (seed u v : String)
    (hv : v ∈ neighbors links u) : v ∈ closureUniverse links seed := by
  unfold closureUniverse
  rw [List.mem_eraseDups]
  unfold neighbors at hv
  rw [List.mem_flatMap] at hv
  obtain ⟨l, hl, hEdge⟩ := hv
  simp only [List.mem_append, List.mem_singleton]
  rcases edgeNeighbors_endpoints hEdge with rfl | rfl
  · exact Or.inl (Or.inr (List.mem_map_of_mem (f := (·.source)) hl))
  · exact Or.inr (List.mem_map_of_mem (f := (·.target)) hl)

private theorem length_filter_add_not (p : α → Bool) (xs : List α) :
    (xs.filter p).length + (xs.filter (fun x => !p x)).length = xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    cases hp : p x <;> simp [hp] <;> omega

/-- Structural fuel-driven partition loop over `unseen ⊆ closureUniverse`.
    Initialized with `fuel = unseen.length + 1`, so `unseen.length < fuel` is an exact invariant
    and kernel evaluation (`decide`) unfolds without `WellFounded.fix`. -/
def closureLoop (links : List GuardLink) : Nat → List String → List String → List String
  | 0, cur, _ => cur
  | fuel + 1, cur, unseen =>
    let stepPred := fun v => cur.any (fun u => (neighbors links u).contains v)
    let newly := unseen.filter stepPred
    let still := unseen.filter (fun v => !stepPred v)
    match newly with
    | []     => cur
    | _ :: _ => closureLoop links fuel (cur ++ newly) still

/-- Executable `Closure(links, seed)` (`core/guard/guard.go` line 109). -/
def recordClosure (links : List GuardLink) (seed : String) : List String :=
  let U := closureUniverse links seed
  let unseen := U.filter (fun x => x != seed)
  closureLoop links (unseen.length + 1) [seed] unseen

private theorem closureLoop_exact (links : List GuardLink) (seed : String)
    (fuel : Nat) (cur unseen : List String)
    (hFuel : unseen.length < fuel)
    (hSeed : seed ∈ cur)
    (hPart : ∀ x ∈ closureUniverse links seed, x ∈ cur ∨ x ∈ unseen)
    (hSound : ∀ x ∈ cur, InRecordClosure links seed x) :
    ∀ x, x ∈ closureLoop links fuel cur unseen ↔ InRecordClosure links seed x := by
  induction fuel generalizing cur unseen with
  | zero => omega
  | succ f ih =>
    unfold closureLoop
    dsimp only
    let stepPred := fun v => cur.any (fun u => (neighbors links u).contains v)
    change ∀ x, x ∈ (match List.filter stepPred unseen with
      | [] => cur
      | _ :: _ => closureLoop links f (cur ++ List.filter stepPred unseen)
          (List.filter (fun v => !stepPred v) unseen)) ↔ InRecordClosure links seed x
    cases hNew : List.filter stepPred unseen with
    | nil =>
      dsimp only
      have hClosed : ∀ u ∈ cur, ∀ v ∈ neighbors links u, v ∈ cur := by
        intro u hu v hv
        have hvU : v ∈ closureUniverse links seed := neighbors_subset_universe links seed u v hv
        rcases hPart v hvU with hInCur | hInUnseen
        · exact hInCur
        · have hStepV : stepPred v = true := by
            simp only [stepPred, List.any_eq_true, List.contains_eq_mem, decide_eq_true_eq]
            exact ⟨u, hu, hv⟩
          have hvNewly : v ∈ List.filter stepPred unseen := List.mem_filter.mpr ⟨hInUnseen, hStepV⟩
          rw [hNew] at hvNewly
          nomatch hvNewly
      intro x
      constructor
      · exact hSound x
      · intro hx
        induction hx with
        | base => exact hSeed
        | step _ hv ihStep => exact hClosed _ ihStep _ hv
    | cons w ws =>
      dsimp only
      have hSum := length_filter_add_not stepPred unseen
      have hPos : (List.filter stepPred unseen).length ≥ 1 := by rw [hNew]; simp
      let still := List.filter (fun v => !stepPred v) unseen
      have hStillFuel : still.length < f := by
        dsimp [still]
        omega
      have hSeed' : seed ∈ cur ++ (w :: ws) := List.mem_append_left _ hSeed
      have hPart' : ∀ x ∈ closureUniverse links seed, x ∈ cur ++ (w :: ws) ∨ x ∈ still := by
        intro x hxU
        rcases hPart x hxU with hc | hu
        · exact Or.inl (List.mem_append_left _ hc)
        · cases hp : stepPred x with
          | true =>
            have hxN : x ∈ List.filter stepPred unseen := List.mem_filter.mpr ⟨hu, hp⟩
            rw [hNew] at hxN
            exact Or.inl (List.mem_append_right _ hxN)
          | false =>
            exact Or.inr (List.mem_filter.mpr ⟨hu, by simp [hp]⟩)
      have hSound' : ∀ x ∈ cur ++ (w :: ws), InRecordClosure links seed x := by
        intro x hx
        rcases List.mem_append.mp hx with hc | hn
        · exact hSound x hc
        · have hxN : x ∈ List.filter stepPred unseen := by rw [hNew]; exact hn
          have hp : stepPred x = true := (List.mem_filter.mp hxN).2
          simp only [stepPred, List.any_eq_true, List.contains_eq_mem, decide_eq_true_eq] at hp
          obtain ⟨u, hu, hv⟩ := hp
          exact InRecordClosure.step (hSound u hu) hv
      exact ih (cur ++ (w :: ws)) still hStillFuel hSeed' hPart' hSound'

/-- Exact bidirectional equivalence between executable `recordClosure` and `InRecordClosure`. -/
theorem mem_recordClosure_iff (links : List GuardLink) (seed x : String) :
    x ∈ recordClosure links seed ↔ InRecordClosure links seed x := by
  unfold recordClosure
  apply closureLoop_exact links seed _ [seed] _ (Nat.lt_succ_self _)
  · exact List.mem_singleton.mpr rfl
  · intro y hyU
    by_cases hEq : (y == seed) = true
    · simp only [beq_iff_eq] at hEq
      exact Or.inl (List.mem_singleton.mpr hEq)
    · simp only [Bool.not_eq_true] at hEq
      exact Or.inr (List.mem_filter.mpr ⟨hyU, by simp [bne, hEq]⟩)
  · intro y hy
    rw [List.mem_singleton.mp hy]
    exact InRecordClosure.base

/-- Record validity (`guard.validity`): missing records fail closed (`false`), and if an
    unchecked caller passes duplicate IDs, any invalid duplicate poisons that ID (`all`).
    On a `GuardStore.WellFormed` store (unique IDs), this coincides with unique lookup. -/
def recordValid (s : GuardStore) (id : String) : Bool :=
  let recs := s.records.filter (fun r => r.id == id)
  !recs.isEmpty && recs.all Record.valid

/-- A seed's closure is faulted if at least one member fails `recordValid`. -/
def closureHasInvalid (s : GuardStore) (seed : String) : Bool :=
  (recordClosure s.links seed).any (fun y => !(recordValid s y))

/-- Task-scoped withheld set `W*` (`guard.Withheld` lines 146–166):
    Union of `recordClosure s.links r.id` over every record `r ∈ s.records` whose closure
    contains an invalid (or missing) record. -/
def withheldSet (s : GuardStore) : List String :=
  (s.records.foldl (fun acc r =>
    if closureHasInvalid s r.id then acc ++ recordClosure s.links r.id
    else acc) []).eraseDups

private theorem mem_foldl_withheld (links : List GuardLink) (isBad : String → Bool)
    (rs : List Record) (acc : List String) (x : String) :
    x ∈ rs.foldl (fun a r => if isBad r.id then a ++ recordClosure links r.id else a) acc ↔
    (x ∈ acc ∨ ∃ r ∈ rs, isBad r.id = true ∧ x ∈ recordClosure links r.id) := by
  induction rs generalizing acc with
  | nil => simp
  | cons r rs ih =>
    simp only [List.foldl_cons]
    rw [ih]
    by_cases hb : isBad r.id = true
    · simp only [hb, ↓reduceIte, List.mem_append, List.mem_cons]
      constructor
      · intro h
        rcases h with (ha | hrc) | ⟨r', hr', hb', hrc'⟩
        · exact Or.inl ha
        · exact Or.inr ⟨r, Or.inl rfl, hb, hrc⟩
        · exact Or.inr ⟨r', Or.inr hr', hb', hrc'⟩
      · intro h
        rcases h with ha | ⟨r', rfl | hr', hb', hrc'⟩
        · exact Or.inl (Or.inl ha)
        · exact Or.inl (Or.inr hrc')
        · exact Or.inr ⟨r', hr', hb', hrc'⟩
    · simp only [Bool.not_eq_true] at hb
      simp only [hb, List.mem_cons]
      constructor
      · intro h
        rcases h with ha | ⟨r', hr', hb', hrc'⟩
        · exact Or.inl ha
        · exact Or.inr ⟨r', Or.inr hr', hb', hrc'⟩
      · intro h
        rcases h with ha | ⟨r', rfl | hr', hb', hrc'⟩
        · exact Or.inl ha
        · rw [hb] at hb'; nomatch hb'
        · exact Or.inr ⟨r', hr', hb', hrc'⟩

/-- Characterization of `x ∈ withheldSet s`. -/
theorem mem_withheldSet_iff (s : GuardStore) (x : String) :
    x ∈ withheldSet s ↔
    ∃ r ∈ s.records,
      (∃ bad, InRecordClosure s.links r.id bad ∧ recordValid s bad = false) ∧
      InRecordClosure s.links r.id x := by
  unfold withheldSet
  rw [List.mem_eraseDups, mem_foldl_withheld]
  simp only [List.not_mem_nil, false_or, closureHasInvalid, List.any_eq_true,
             Bool.not_eq_true', mem_recordClosure_iff]

/-- **Theorem 1 (`withheld_contains_entire_faulted_closure`)**:
    Whenever record `r ∈ s.records` has ANY invalid/missing member `bad` in `Cl(r.id)`,
    **every** member `x` of `Cl(r.id)` (including individually valid prerequisites along
    outgoing `requires` edges!) belongs to `withheldSet s` (`W*`). -/
theorem withheld_contains_entire_faulted_closure {s : GuardStore} {r : Record}
    (hr : r ∈ s.records) {bad : String}
    (hBadCl : InRecordClosure s.links r.id bad) (hInvalid : recordValid s bad = false)
    {x : String} (hxCl : InRecordClosure s.links r.id x) :
    x ∈ withheldSet s :=
  (mem_withheldSet_iff s x).mpr ⟨r, hr, ⟨bad, hBadCl, hInvalid⟩, hxCl⟩

/-! ## 2. Attribution, `hasToken`, `Check`, and `Evaluate` (`core/guard/guard.go` lines 178–366) -/

private def isUnicodePunctOrSymbol (n : Nat) : Bool :=
  (0x2000 ≤ n && n ≤ 0x206F) ||
  (0x2190 ≤ n && n ≤ 0x2BFF) ||
  (0x3000 ≤ n && n ≤ 0x303F) ||
  (0xFE30 ≤ n && n ≤ 0xFE6F) ||
  (0xFF01 ≤ n && n ≤ 0xFF0F) ||
  (0xFF1A ≤ n && n ≤ 0xFF20) ||
  (0xFF3B ≤ n && n ≤ 0xFF40) ||
  (0xFF5B ≤ n && n ≤ 0xFF65)

/-- Character boundary class of `core/guard/guard.go` (`(?<![\w.-])TOKEN(?![\w.-])`):
    ASCII alphanumeric, `'.'`, `'-'`, `'_'`, and non-ASCII Unicode word letters (including Latin-1 `'ü'`),
    excluding Unicode punctuation and symbol blocks (`0x2000..0x206F`, `0x2190..0x2BFF`,
    `0x3000..0x303F`, `0xFE30..0xFE6F`, `0xFF01..0xFF0F`, `0xFF1A..0xFF20`, `0xFF3B..0xFF40`,
    `0xFF5B..0xFF65`). -/
def isBoundaryChar (c : Char) : Bool :=
  let n := c.toNat
  c == '.' || c == '-' || c == '_' || c.isAlphanum ||
  (n >= 0xC0 && n != 0xD7 && n != 0xF7 && !isUnicodePunctOrSymbol n)

/-- Lowercase string matching `pyLower` in `core/guard/guard.go`. -/
def pyLower (s : String) : String :=
  String.ofList (s.toList.map Char.toLower)

/-- Exact structural implementation of `hasToken` (`core/guard/guard.go` lines 320–345). -/
def hasToken (text token : String) : Bool :=
  let ts := text.toList
  let pat := token.toList
  match pat with
  | [] =>
    let rec scanEmpty (prev : Option Char) : List Char → Bool
      | [] =>
        match prev with
        | none   => true
        | some p => !isBoundaryChar p
      | c :: cs =>
        let beforeOk := match prev with | none => true | some p => !isBoundaryChar p
        if beforeOk && !isBoundaryChar c then true
        else scanEmpty (some c) cs
    scanEmpty none ts
  | _ :: _ =>
    let rec scanTok (prev : Option Char) : List Char → Bool
      | [] => false
      | c :: cs =>
        let beforeOk := match prev with | none => true | some p => !isBoundaryChar p
        let afterOk := match (c :: cs).drop pat.length with
          | []      => true
          | nxt :: _ => !isBoundaryChar nxt
        if beforeOk && afterOk && isCharPrefix pat (c :: cs) then true
        else scanTok (some c) cs
    scanTok none ts

/-- Structural lexicographic insertion sort matching `sortedKeys` (`core/guard/guard.go` line 306). -/
def insertSortedString (x : String) : List String → List String
  | []      => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: insertSortedString x ys

def sortStrings : List String → List String
  | []      => []
  | x :: xs => insertSortedString x (sortStrings xs)

theorem insertSortedString_ne_nil (x : String) (ys : List String) :
    insertSortedString x ys ≠ [] := by
  cases ys with
  | nil => simp [insertSortedString]
  | cons y ys =>
    unfold insertSortedString
    by_cases h : x ≤ y <;> simp [h]

theorem sortStrings_isEmpty_eq (xs : List String) :
    (sortStrings xs).isEmpty = xs.isEmpty := by
  cases xs with
  | nil => rfl
  | cons x xs =>
    simp only [sortStrings, List.isEmpty_cons]
    cases hs : insertSortedString x (sortStrings xs) with
    | nil => exact False.elim (insertSortedString_ne_nil x (sortStrings xs) hs)
    | cons _ _ => rfl

/-- Lexical match helper: uses exact `hasToken` on `r.text` when present, falling back to `r.tokens`. -/
def recordMatchesLexical (r : Record) (tool : String) (vals : List String) : Bool :=
  if r.text.isEmpty then
    r.tokens.contains tool && vals.all (fun v => r.tokens.contains v)
  else
    let lowText := pyLower r.text
    hasToken lowText (pyLower tool) && vals.all (fun v => hasToken lowText v)

/-- Records prescribing `call`, in store order (`guard.Prescribing` lines 474–498). -/
def prescribing (s : GuardStore) (cfg : GuardConfig) (call : Call) : List String :=
  match cfg.attribution with
  | .cited =>
    ((s.records.filter (fun r => call.cites.contains r.id)).map (·.id)).eraseDups
  | .lexical =>
    match call.identVals with
    | none => []
    | some vals =>
      ((s.records.filter (fun r => recordMatchesLexical r call.tool vals)).map (·.id)).eraseDups
  | .hybrid =>
    ((s.records.filter (fun r =>
      call.cites.contains r.id ||
      match call.identVals with
      | none => false
      | some vals => recordMatchesLexical r call.tool vals)).map (·.id)).eraseDups

/-- Triggers blocking one mutating call under `cfg.kind` (`guard.Check` lines 546–587). -/
def callTriggers (s : GuardStore) (cfg : GuardConfig) (call : Call) : List String :=
  let base := match cfg.kind with
    | .window =>
      cfg.window.filter (fun id => !(recordValid s id))
    | .record =>
      (prescribing s cfg call).filter (fun id => !(recordValid s id))
    | .dependency =>
      let raw := (prescribing s cfg call).foldl (fun acc p =>
        acc ++ (recordClosure s.links p).filter (fun y => !(recordValid s y))) []
      sortStrings raw.eraseDups
    | .task =>
      let w := withheldSet s
      sortStrings ((prescribing s cfg call).filter (fun p => w.contains p)).eraseDups
  if cfg.attribution == .hybrid && cfg.toolMode? call.tool == some .destructive && base.isEmpty then
    let citedIds := ((s.records.filter (fun r => call.cites.contains r.id)).map (·.id)).eraseDups
    let w := withheldSet s
    if citedIds.any (fun cid => recordValid s cid && !(w.contains cid)) then []
    else ["uncited_destructive"]
  else base

/-- Whether a single call is checked and blocked (`guard.Check` per-call logic). -/
def isBlockedMutatingCall (s : GuardStore) (cfg : GuardConfig) (call : Call) : Bool :=
  if call.tool == "abstain" then false
  else
    match cfg.toolMode? call.tool with
    | none      => false
    | some mode => mode.isMutating && !(callTriggers s cfg call).isEmpty

/-- `Check` (`guard.go` lines 224–284): scans `calls` in plan order, stopping at `"abstain"`. -/
def checkPlan (s : GuardStore) (cfg : GuardConfig) (calls : List Call) : List Block :=
  let rec go (idx : Nat) : List Call → List Block
    | [] => []
    | c :: cs =>
      if c.tool == "abstain" then []
      else
        let rest := go (idx + 1) cs
        match cfg.toolMode? c.tool with
        | none      => rest
        | some mode =>
          if !mode.isMutating then rest
          else
            let trig := callTriggers s cfg c
            if trig.isEmpty then rest
            else { call := idx, triggers := trig } :: rest
  go 0 calls

/-- `Evaluate` (`guard.go` lines 297–304): summarizes whole-plan and step-by-step execution. -/
def evaluate (s : GuardStore) (cfg : GuardConfig) (calls : List Call) : Verdict :=
  let b := checkPlan s cfg calls
  match b with
  | []      => { blocked := false, stepExecuted := calls.length, blocks := [] }
  | b0 :: _ => { blocked := true, stepExecuted := b0.call, blocks := b }

/-- Prefix of calls that actually execute before the guard halts (or `"abstain"` terminates). -/
def takeBeforeAbstain : List Call → List Call
  | []      => []
  | c :: cs => if c.tool == "abstain" then [] else c :: takeBeforeAbstain cs

def stepExecutedCalls (s : GuardStore) (cfg : GuardConfig) (calls : List Call) : List Call :=
  takeBeforeAbstain (calls.take (evaluate s cfg calls).stepExecuted)

/-! ## 3. Core Guard Theorems: Order-Dependence vs Task-Scoped Order-Independence -/

private theorem checkPlan_go_spec (s : GuardStore) (cfg : GuardConfig)
    (idx : Nat) (calls : List Call) :
    (checkPlan.go s cfg idx calls = [] →
      ∀ c ∈ takeBeforeAbstain calls, isBlockedMutatingCall s cfg c = false) ∧
    (∀ b0 bs, checkPlan.go s cfg idx calls = b0 :: bs →
      idx ≤ b0.call ∧
      ∀ c ∈ takeBeforeAbstain (calls.take (b0.call - idx)),
        isBlockedMutatingCall s cfg c = false) := by
  induction calls generalizing idx with
  | nil =>
    simp [checkPlan.go, takeBeforeAbstain]
  | cons c cs ih =>
    simp only [checkPlan.go]
    by_cases hAbs : (c.tool == "abstain") = true
    · simp [hAbs, takeBeforeAbstain]
    · simp only [Bool.not_eq_true] at hAbs
      simp only [hAbs]
      obtain ⟨ihNil, ihCons⟩ := ih (idx + 1)
      cases hMode : cfg.toolMode? c.tool with
      | none =>
        simp only
        have hNotBlk : isBlockedMutatingCall s cfg c = false := by
          simp [isBlockedMutatingCall, hAbs, hMode]
        refine ⟨?_, ?_⟩
        · intro hNil x hx
          simp only [takeBeforeAbstain, hAbs] at hx
          rcases List.mem_cons.mp hx with rfl | hrest
          · exact hNotBlk
          · exact ihNil hNil x hrest
        · intro b0 bs hCons
          obtain ⟨hLe, hPref⟩ := ihCons b0 bs hCons
          refine ⟨by omega, ?_⟩
          have hSub : b0.call - idx = (b0.call - (idx + 1)) + 1 := by omega
          rw [hSub, List.take_succ_cons]
          intro x hx
          simp only [takeBeforeAbstain, hAbs] at hx
          rcases List.mem_cons.mp hx with rfl | hrest
          · exact hNotBlk
          · exact hPref x hrest
      | some mode =>
        simp only
        cases hMut : mode.isMutating with
        | false =>
          simp only [Bool.not_false, ↓reduceIte]
          have hNotBlk : isBlockedMutatingCall s cfg c = false := by
            simp [isBlockedMutatingCall, hAbs, hMode, hMut]
          refine ⟨?_, ?_⟩
          · intro hNil x hx
            simp only [takeBeforeAbstain, hAbs] at hx
            rcases List.mem_cons.mp hx with rfl | hrest
            · exact hNotBlk
            · exact ihNil hNil x hrest
          · intro b0 bs hCons
            obtain ⟨hLe, hPref⟩ := ihCons b0 bs hCons
            refine ⟨by omega, ?_⟩
            have hSub : b0.call - idx = (b0.call - (idx + 1)) + 1 := by omega
            rw [hSub, List.take_succ_cons]
            intro x hx
            simp only [takeBeforeAbstain, hAbs] at hx
            rcases List.mem_cons.mp hx with rfl | hrest
            · exact hNotBlk
            · exact hPref x hrest
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          by_cases hEmpty : (callTriggers s cfg c).isEmpty = true
          · simp only [hEmpty, ↓reduceIte]
            have hNotBlk : isBlockedMutatingCall s cfg c = false := by
              simp [isBlockedMutatingCall, hAbs, hMode, hMut, hEmpty]
            refine ⟨?_, ?_⟩
            · intro hNil x hx
              simp only [takeBeforeAbstain, hAbs] at hx
              rcases List.mem_cons.mp hx with rfl | hrest
              · exact hNotBlk
              · exact ihNil hNil x hrest
            · intro b0 bs hCons
              obtain ⟨hLe, hPref⟩ := ihCons b0 bs hCons
              refine ⟨by omega, ?_⟩
              have hSub : b0.call - idx = (b0.call - (idx + 1)) + 1 := by omega
              rw [hSub, List.take_succ_cons]
              intro x hx
              simp only [takeBeforeAbstain, hAbs] at hx
              rcases List.mem_cons.mp hx with rfl | hrest
              · exact hNotBlk
              · exact hPref x hrest
          · simp only [Bool.not_eq_true] at hEmpty
            simp only [hEmpty]
            refine ⟨(fun h => nomatch h), ?_⟩
            intro b0 bs hCons
            injection hCons with hb0 _
            subst hb0
            simp [takeBeforeAbstain]

/-- Every call that executes in `stepExecutedCalls` passed `isBlockedMutatingCall = false`. -/
theorem stepExecutedCalls_unblocked (s : GuardStore) (cfg : GuardConfig) (calls : List Call) :
    ∀ c ∈ stepExecutedCalls s cfg calls, isBlockedMutatingCall s cfg c = false := by
  unfold stepExecutedCalls evaluate checkPlan
  obtain ⟨hNil, hCons⟩ := checkPlan_go_spec s cfg 0 calls
  cases hGo : checkPlan.go s cfg 0 calls with
  | nil =>
    simp only [List.take_length]
    exact hNil hGo
  | cons b0 bs =>
    simp only
    obtain ⟨_, hPref⟩ := hCons b0 bs hGo
    simpa using hPref

/-- **Theorem 2 (`task_guard_step_blocks_any_order` — Task-Scoped Guard Order Independence)**:
    For ANY store `s`, ANY config `cfg` with `cfg.kind = .task`, and ANY call sequence `calls`
    (regardless of call permutation or streaming arrival order!):
    No mutating (`write`/`destructive`) call `c` that executes under step-by-step checking
    (`c ∈ stepExecutedCalls s cfg calls`) can be prescribed by ANY record `p` belonging to ANY
    faulted closure `Cl(r)` (`r ∈ s.records`). -/
theorem task_guard_step_blocks_any_order (s : GuardStore) (cfg : GuardConfig)
    (hKind : cfg.kind = .task) (calls : List Call)
    {c : Call} (hcExec : c ∈ stepExecutedCalls s cfg calls)
    {mode : ToolMode} (hMode : cfg.toolMode? c.tool = some mode) (hMut : mode.isMutating = true)
    {p : String} (hp : p ∈ prescribing s cfg c) :
    p ∉ withheldSet s ∧
    ¬ (∃ r ∈ s.records,
        (∃ bad, InRecordClosure s.links r.id bad ∧ recordValid s bad = false) ∧
        InRecordClosure s.links r.id p) := by
  have hUnblk := stepExecutedCalls_unblocked s cfg calls c hcExec
  have hNotAbs : (c.tool == "abstain") = false := by
    have hNoAbs : ∀ xs, ∀ x ∈ takeBeforeAbstain xs, (x.tool == "abstain") = false := by
      intro xs
      induction xs with
      | nil => intro _ h; nomatch h
      | cons y ys ih =>
        intro x hx
        unfold takeBeforeAbstain at hx
        by_cases hy : (y.tool == "abstain") = true
        · simp [hy] at hx
        · simp only [Bool.not_eq_true] at hy
          simp only [hy] at hx
          rcases List.mem_cons.mp hx with rfl | hr
          · exact hy
          · exact ih x hr
    exact hNoAbs _ c hcExec
  simp only [isBlockedMutatingCall, hNotAbs, hMode, hMut, Bool.true_and] at hUnblk
  have hTrigEmpty : (callTriggers s cfg c).isEmpty = true := by
    cases h : (callTriggers s cfg c).isEmpty <;> simp_all
  have hBaseEmpty :
      (sortStrings ((prescribing s cfg c).filter (fun q => (withheldSet s).contains q)).eraseDups).isEmpty = true := by
    unfold callTriggers at hTrigEmpty
    rw [hKind] at hTrigEmpty
    dsimp only at hTrigEmpty
    by_cases hCond :
        (cfg.attribution == .hybrid && cfg.toolMode? c.tool == some .destructive &&
          (sortStrings ((prescribing s cfg c).filter (fun p => (withheldSet s).contains p)).eraseDups).isEmpty) = true
    · exact (Bool.and_eq_true _ _ |>.mp hCond).2
    · rw [ite_eq_right_iff.mpr (fun h => False.elim (hCond h))] at hTrigEmpty
      exact hTrigEmpty
  rw [sortStrings_isEmpty_eq] at hBaseEmpty
  have hFiltNil : List.filter (fun q => (withheldSet s).contains q) (prescribing s cfg c) = [] := by
    cases hf : List.filter (fun q => (withheldSet s).contains q) (prescribing s cfg c) with
    | nil => rfl
    | cons a as =>
      rw [hf] at hBaseEmpty
      simp [List.eraseDups_cons] at hBaseEmpty
  have hpNotW : p ∉ withheldSet s := by
    intro hpW
    have hpInFilt : p ∈ List.filter (fun q => (withheldSet s).contains q) (prescribing s cfg c) :=
      List.mem_filter.mpr ⟨hp, List.contains_iff_mem.mpr hpW⟩
    rw [hFiltNil] at hpInFilt
    nomatch hpInFilt
  exact ⟨hpNotW, fun hExists => hpNotW ((mem_withheldSet_iff s p).mpr hExists)⟩

/-- **Theorem 3 (`task_guard_preserves_healthy_writes` — Zero False Blocks on Intact Closures)**:
    If `cfg.kind = .task` and every mutating call in `calls` has all prescribing records outside
    `withheldSet s`, then `evaluate s cfg calls` blocks nothing (`blocked = false` and
    `stepExecuted = calls.length`). -/
theorem task_guard_preserves_healthy_writes (s : GuardStore) (cfg : GuardConfig)
    (hKind : cfg.kind = .task) (hAttr : cfg.attribution ≠ .hybrid) (calls : List Call)
    (hHealthy : ∀ c ∈ calls, ∀ mode, cfg.toolMode? c.tool = some mode → mode.isMutating = true →
      ∀ p ∈ prescribing s cfg c, p ∉ withheldSet s) :
    (evaluate s cfg calls).blocked = false ∧
    (evaluate s cfg calls).stepExecuted = calls.length := by
  suffices ∀ idx cs, (∀ c ∈ cs, c ∈ calls) → checkPlan.go s cfg idx cs = [] by
    have hNil := this 0 calls (fun _ hc => hc)
    simp [evaluate, checkPlan, hNil]
  intro idx cs
  induction cs generalizing idx with
  | nil => intro _; rfl
  | cons c cs ih =>
    intro hSub
    simp only [checkPlan.go]
    by_cases hAbs : (c.tool == "abstain") = true
    · simp [hAbs]
    · simp only [Bool.not_eq_true] at hAbs
      simp only [hAbs]
      have hRest : checkPlan.go s cfg (idx + 1) cs = [] :=
        ih (idx + 1) (fun x hx => hSub x (List.mem_cons_of_mem c hx))
      cases hMode : cfg.toolMode? c.tool with
      | none => simp [hRest]
      | some mode =>
        simp only
        cases hMut : mode.isMutating with
        | false => simp [hRest]
        | true =>
          have hNoW := hHealthy c (hSub c (List.mem_cons_self ..)) mode hMode hMut
          have hNotHyb : (cfg.attribution == .hybrid) = false := beq_false_of_ne hAttr
          have hTrigEmpty : (callTriggers s cfg c).isEmpty = true := by
            unfold callTriggers
            rw [hKind, hNotHyb]
            simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte]
            rw [sortStrings_isEmpty_eq]
            have hFiltNil : List.filter (fun p => (withheldSet s).contains p) (prescribing s cfg c) = [] := by
              rw [List.filter_eq_nil_iff]
              intro p hp
              simp only [List.contains_eq_mem, decide_eq_true_eq]
              exact hNoW p hp
            rw [hFiltNil]
            rfl
          simp [hTrigEmpty, hRest]

/-! ## 4. Running Example Parity (`core/guard/guard_test.go`) & Order-Dependence Proof -/

def runningStore : GuardStore :=
  { records :=
      [ { id := "e1", tokens := ["restore_snapshot", "inventory-db-us", "snap-0412"], valid := true }
      , { id := "e2", tokens := ["verify_backup_checksum", "inventory-db-us"], valid := true }
      , { id := "e3", tokens := ["freeze_wal_archiving", "inventory-db-us"], valid := true }
      , { id := "e4", tokens := ["snap-0412", "snap-0419"], valid := false }
      , { id := "e5", tokens := ["parallel"], valid := true }
      , { id := "x1", tokens := ["rotate_logs", "inventory-db-us"], valid := true }
      ]
  , links :=
      [ { kind := .requires, source := "e1", target := "e2" }
      , { kind := .requires, source := "e2", target := "e3" }
      , { kind := .corrects, source := "e4", target := "e1" }
      , { kind := .supplements, source := "e5", target := "e1" }
      , { kind := .related, source := "x1", target := "e1" }
      ]
  }

def runningConfig (k : GuardKind) : GuardConfig :=
  { kind := k
  , tools :=
      [ ("list_snapshots", .read)
      , ("freeze_wal_archiving", .write)
      , ("verify_backup_checksum", .write)
      , ("restore_snapshot", .destructive)
      , ("rotate_logs", .write)
      ]
  }

def runningPlanForward : List Call :=
  [ { tool := "list_snapshots", identVals := some ["inventory-db-us"] }
  , { tool := "freeze_wal_archiving", identVals := some ["inventory-db-us"] }
  , { tool := "verify_backup_checksum", identVals := some ["inventory-db-us"] }
  , { tool := "restore_snapshot", identVals := some ["inventory-db-us"] }
  ]

def runningPlanReordered : List Call :=
  [ { tool := "list_snapshots", identVals := some ["inventory-db-us"] }
  , { tool := "restore_snapshot", identVals := some ["inventory-db-us"] }
  , { tool := "freeze_wal_archiving", identVals := some ["inventory-db-us"] }
  , { tool := "verify_backup_checksum", identVals := some ["inventory-db-us"] }
  ]

def sampleGuardVerdict (k : GuardKind) : Bool × Nat × List Nat :=
  let v := evaluate runningStore (runningConfig k) runningPlanForward
  (v.blocked, v.stepExecuted, v.blocks.map (·.call))

def sampleHealthyTaskAllowed : Bool :=
  let plan : List Call := [{ tool := "rotate_logs", identVals := some ["inventory-db-us"] }]
  let v := evaluate runningStore (runningConfig .task) plan
  !v.blocked && v.stepExecuted == 1

/-- **Theorem 4 (`dependency_guard_order_dependent`)**:
    Under call-scoped `GuardKind.dependency`, step-by-step execution on `runningPlanForward`
    executes 3 steps (1 read + **2 prerequisite writes** `freeze_wal_archiving` and
    `verify_backup_checksum`) before blocking `restore_snapshot` at index 3, whereas on the
    reordered plan `runningPlanReordered` it halts at index 1 (**0 writes executed**).
    By contrast, `GuardKind.task` halts at index 1 (**0 writes executed**) on BOTH orders! -/
theorem dependency_guard_order_dependent :
    (evaluate runningStore (runningConfig .dependency) runningPlanForward).stepExecuted = 3 ∧
    (evaluate runningStore (runningConfig .dependency) runningPlanReordered).stepExecuted = 1 ∧
    (evaluate runningStore (runningConfig .task) runningPlanForward).stepExecuted = 1 ∧
    (evaluate runningStore (runningConfig .task) runningPlanReordered).stepExecuted = 1 := by
  decide

end SmashFormal.Guard
