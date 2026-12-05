/-
  SmashFormal.Primitives
  ======================
  Formalization of SMASH's structured read primitives in `pgstore/primitives.go`:
  - Invariant 2(d): Pre-`LIMIT` timeline range scan (`ScanProjectionsTimeline` /
    `ScanEntriesRange`): strictly-ordered, zero stale/invisible leak, zero false empty pages.
  - Invariant 2(e): Closure-aware gated aggregation (`CountClosureAware` vs `CountRowLevel`):
    naive row-level `COUNT(*)` leaks faulted-closure siblings (side channel), whereas
    closure-aware counting is exact, non-leaking, and partition-additive across
    per-document/session buckets (`GroupCountByDocClosureAware`, `multi_session_reasoning`).
-/

import SmashFormal.Closure
import SmashFormal.Gate

namespace SmashFormal.Primitives

open SmashFormal.Closure
open SmashFormal.Gate

/-! ## 1. Invariant 2(d): Structured Timeline Range Scan (`ScanProjectionsTimeline`/`ScanEntriesRange`) -/

/-- A sequence-indexed timeline row (projection/entry) in insertion order,
    matching `pgstore`'s monotonically assigned `seq` column. -/
structure TimelineItem where
  seq     : Nat
  visible : Bool
  eid     : String
  deriving DecidableEq, Repr

/-- Strictly ascending chronological order predicate on the `seq` column. -/
def SeqOrdered (a b : TimelineItem) : Prop := a.seq < b.seq

/-- `inRangeVisible` (`pgstore/primitives.go` `WHERE seq >= lo AND seq <= hi AND visible`):
    an item passes iff it lies inside the closed range `[lo, hi]` and is visible at snapshot `T`. -/
def inRangeVisible (lo hi : Nat) (it : TimelineItem) : Bool :=
  lo ≤ it.seq && it.seq ≤ hi && it.visible

/-- Pre-`LIMIT` timeline scan (`ScanProjectionsTimeline`/`ScanEntriesRange`):
    the range-and-visibility predicate is applied strictly **before** `LIMIT`,
    so pagination can neither leak invisible/out-of-range rows nor emit false empty pages. -/
def scanTimelinePreLimit (items : List TimelineItem) (lo hi limit : Nat) : List TimelineItem :=
  (items.filter (inRangeVisible lo hi)).take limit

/-- **Theorem 1 (`timelineRangeScan_strict_order_and_visible`)** — Invariant 2(d):
    For any item stream `items` whose `seq` column is strictly increasing
    (`List.Pairwise SeqOrdered items`), the pre-`LIMIT` scan satisfies:
    1. **Zero leakage / exact range**: every returned item lies in `[lo, hi]` and is visible;
    2. **Order preservation**: the returned page preserves strict chronological order; and
    3. **No false empty pages**: if `limit > 0` and at least one visible in-range item exists,
       the returned page is non-empty. -/
theorem timelineRangeScan_strict_order_and_visible
    (items : List TimelineItem) (lo hi limit : Nat)
    (hSorted : items.Pairwise SeqOrdered) :
    (∀ it ∈ scanTimelinePreLimit items lo hi limit,
        lo ≤ it.seq ∧ it.seq ≤ hi ∧ it.visible = true) ∧
    (scanTimelinePreLimit items lo hi limit).Pairwise SeqOrdered ∧
    (0 < limit →
      (∃ it ∈ items, inRangeVisible lo hi it = true) →
      scanTimelinePreLimit items lo hi limit ≠ []) := by
  refine ⟨?_, ?_, ?_⟩
  · intro it hit
    unfold scanTimelinePreLimit at hit
    have hmem : it ∈ items.filter (inRangeVisible lo hi) := List.mem_of_mem_take hit
    obtain ⟨_, hpred⟩ := List.mem_filter.mp hmem
    unfold inRangeVisible at hpred
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hpred
    exact ⟨hpred.1.1, hpred.1.2, hpred.2⟩
  · unfold scanTimelinePreLimit
    exact (hSorted.filter _).take
  · intro hLim ⟨it, hitMem, hitVis⟩
    unfold scanTimelinePreLimit
    have hitFilt : it ∈ items.filter (inRangeVisible lo hi) := List.mem_filter.mpr ⟨hitMem, hitVis⟩
    cases hList : items.filter (inRangeVisible lo hi) with
    | nil =>
      rw [hList] at hitFilt
      nomatch hitFilt
    | cons y ys =>
      cases limit with
      | zero => omega
      | succ k =>
        simp

/-- Concrete ordered timeline fixture: an invisible row `s1` inside `[lo, hi]` is dropped,
    visible rows `s2`/`s4` form the exact ordered page, and no visible rows exist in `[5, 9]`. -/
def sampleTimelineItems : List TimelineItem :=
  [ { seq := 1, visible := false, eid := "s1" }
  , { seq := 2, visible := true, eid := "s2" }
  , { seq := 3, visible := false, eid := "s3" }
  , { seq := 4, visible := true, eid := "s4" } ]

/-- Pre-`LIMIT` page over `[2, 4]` with generous limit: exact ordered `[s2, s4]`. -/
def sampleTimelineScanPage : List String :=
  (scanTimelinePreLimit sampleTimelineItems 2 4 10).map (·.eid)

/-- Paginated (`limit = 1`) and out-of-range scans: `[s2]` and `[]` respectively —
    the empty result is a **true** empty (no visible in-range rows), never a false one. -/
def sampleTimelineScanPaginated : List String × List String :=
  ( (scanTimelinePreLimit sampleTimelineItems 2 4 1).map (·.eid)
  , (scanTimelinePreLimit sampleTimelineItems 5 9 10).map (·.eid) )

/-! ## 2. Row-Level vs Closure-Aware Aggregation (`CountRowLevel` / `CountClosureAware`) -/

/-- Naive row-level count (`CountRowLevel`): SQL `COUNT(*)` over rows satisfying the query
    predicate `q` and row-level visibility `entryVisible` alone, never re-checking whether the
    entry's mandatory required-disclosure closure is healthy at snapshot `T`. -/
def countRowLevel (q entryVisible : α → Bool) (entries : List α) : Nat :=
  entries.countP fun e => q e && entryVisible e

/-- Closure-aware count (`CountClosureAware`): counts rows satisfying `q` whose entry
    additionally passes the mandatory-closure validity check `validClosure`,
    i.e. the entry is provably outside the faulted-closure set `W*_T`. -/
def countClosureAware (q validClosure : α → Bool) (entries : List α) : Nat :=
  entries.countP fun e => q e && validClosure e

/-- Per-bucket closure-aware count (`GroupCountByDocClosureAware` over bucket key `b`,
    e.g. a document or session id): restricts the counting predicate to rows of bucket `b`. -/
def countClosureAwareBucket [DecidableEq β] (q validClosure : α → Bool) (bucketOf : α → β)
    (entries : List α) (b : β) : Nat :=
  entries.countP fun e => q e && validClosure e && bucketOf e = b

/-! ### 2.1 Constructive Leakage Witness: `e1` requires withdrawn `e2` -/

/-- Valid-state witness snapshot: active entry `e1` in document `d1` carrying a mandatory
    `requires` link to sibling `e2`, which has been withdrawn (`entryRetired`) at the head
    revision. Hence `Cl_T({e1})` is faulted (`e1 ∈ W*_T`) even though `e1`'s own backing
    projection `p_ok` is byte-intact and row-visible. -/
def mkWithdrawnRequireSnapshot : Snapshot :=
  let a (eid : String) : Anchor := { doc := "d1", rev := 1, eid := eid }
  { sources := [{ sourceId := "s_ok", content := "valid-bytes" }]
  , projections :=
      [{ projectionId := "p_ok", sourceId := "s_ok", sliceText := "valid", digest := "H:valid" }]
  , manifests := [{ doc := "d1", rev := 1, projectionId := "p_ok" }]
  , heads := [{ doc := "d1", headRev := 1 }]
  , entries :=
      [ { anchor := a "e1", bodyBytes := 32, status := .active }
      , { anchor := a "e2", bodyBytes := 32, status := .withdrawn }
      ]
  , links := [{ kind := .requires, src := a "e1", dst := a "e2" }]
  , hashFn := fun s => "H:" ++ s
  }

/-- Entries of the witness snapshot (`e1` active, `e2` withdrawn at head). -/
def withdrawnFixtureEntries : List Anchor :=
  [ { doc := "d1", rev := 1, eid := "e1" }
  , { doc := "d1", rev := 1, eid := "e2" } ]

/-- Query predicate selecting the visible row `e1` (e.g. a full-text/tag match). -/
def withdrawnFixtureQuery : Anchor → Bool := fun e => e.eid == "e1"

/-- Row visibility test: entry exists at head and is `active` (`entryVisible` in `primitives.go`). -/
def rowVisibleAt (snap : Snapshot) (e : Anchor) : Bool :=
  entryLiveActive snap e

/-- Closure-validity test: the entry's full mandatory closure survives `readClosure`
    (`closureHealthy`, `pgstore/gate.go`); `false` places the entry in `W*_T`. -/
def validClosureAt (snap : Snapshot) (e : Anchor) : Bool :=
  closureHealthy snap e defaultTestBudgets

/-- **Theorem 2 (`rowLevelCount_leaks_faulted_closure_siblings`)**:
    There exist a concrete valid snapshot, query predicate, and entry list — namely the witness
    where active `e1` mandatorily `requires` withdrawn sibling `e2` — such that:
    1. every counted entry's closure is faulted (`validClosure = false`, i.e. inside `W*_T`), yet
    2. naive row-level `COUNT(*)` still reports `countRowLevel > 0` (leaking the faulted-closure
       side channel and polluting cross-session totals), while
    3. closure-aware counting reports exactly `countClosureAware = 0`. -/
theorem rowLevelCount_leaks_faulted_closure_siblings :
    ∃ (snap : Snapshot) (q : Anchor → Bool) (entries : List Anchor),
      (∀ e ∈ entries, validClosureAt snap e = false) ∧
      countRowLevel q (rowVisibleAt snap) entries > 0 ∧
      countClosureAware q (validClosureAt snap) entries = 0 := by
  refine ⟨mkWithdrawnRequireSnapshot, withdrawnFixtureQuery, withdrawnFixtureEntries,
          ?_, by decide, by decide⟩
  intro e he
  rcases List.mem_cons.mp he with rfl | he2
  · decide
  · rcases List.mem_cons.mp he2 with rfl | hnil
    · decide
    · nomatch hnil

/-- `(countRowLevel, countClosureAware)` on the withdrawn-sibling witness fixture:
    expected `(1, 0)` — the row-level count leaks `e1` while the closure-aware count is exact. -/
def sampleWithdrawnRowVsClosureAware : Nat × Nat :=
  let snap := mkWithdrawnRequireSnapshot
  ( countRowLevel withdrawnFixtureQuery (rowVisibleAt snap) withdrawnFixtureEntries
  , countClosureAware withdrawnFixtureQuery (validClosureAt snap) withdrawnFixtureEntries )

/-! ## 3. Invariant 2(e): Closure-Aware Counting Is Exact and Non-Leaking -/

/-- **Theorem 3 (`closureAwareCount_non_leakage_and_exact`)**:
    For any query predicate `q`, closure-validity predicate `validClosure`, and entry list `entries`:
    1. **Zero side-channel count leakage (append invariance)**: appending any list `faulted` of
       entries belonging to `W*_T` (`validClosure = false`) leaves the count invariant — faulted
       entries contribute strictly `0`;
    2. **Mutation invariance**: `countClosureAware` depends on `entries` only through the
       subsequence of healthy closures `entries.filter validClosure`, so inserting, deleting, or
       mutating any faulted-closure entries cannot move the count at all; and
    3. **Exactness over healthy closures (zero false drops)**: the count equals exactly the length
       of the `q`-matching healthy-closure subsequence
       `(entries.filter (fun e => q e && validClosure e)).length`. -/
theorem closureAwareCount_non_leakage_and_exact
    (q validClosure : α → Bool) (entries : List α) :
    (∀ faulted : List α, (∀ e ∈ faulted, validClosure e = false) →
      countClosureAware q validClosure (entries ++ faulted) = countClosureAware q validClosure entries) ∧
    countClosureAware q validClosure entries =
      countClosureAware q validClosure (entries.filter validClosure) ∧
    countClosureAware q validClosure entries =
      (entries.filter (fun e => q e && validClosure e)).length := by
  refine ⟨?_, ?_, ?_⟩
  · intro faulted hFault
    unfold countClosureAware
    rw [List.countP_append]
    have hZero : faulted.countP (fun e => q e && validClosure e) = 0 := by
      rw [List.countP_eq_zero]
      intro e he
      cases hq : q e
      · simp
      · rw [Bool.true_and]
        rw [hFault e he]
        exact Bool.false_ne_true
    omega
  · unfold countClosureAware
    rw [List.countP_filter]
    apply List.countP_congr
    intro x _
    cases hq : q x <;> cases hv : validClosure x <;> rfl
  · unfold countClosureAware
    exact List.countP_eq_length_filter

/-! ## 4. Invariant 2(e′): Partition-Additive Cross-Session Aggregation (`GroupCountByDocClosureAware`) -/

/-- Splitting any list by membership in bucket `b` decomposes its length into the
    `= b` part and the `≠ b` part. -/
private theorem length_eq_countP_bucket_split [DecidableEq β]
    (bucketOf : α → β) (l : List α) (b : β) :
    l.length = l.countP (fun x => bucketOf x = b) + l.countP (fun x => !(decide (bucketOf x = b))) := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [List.length_cons, List.countP_cons, List.countP_cons]
    cases hd : decide (bucketOf x = b) <;> simp <;> omega

/-- Core partition lemma: for a covering list of distinct buckets, per-bucket row counts
    sum exactly to the total length of the row stream. -/
private theorem countP_bucket_partition [DecidableEq β]
    (bucketOf : α → β) :
    ∀ (buckets : List β) (l : List α),
      buckets.Nodup →
      (∀ e ∈ l, bucketOf e ∈ buckets) →
      (buckets.map (fun b => l.countP (fun x => bucketOf x = b))).sum = l.length := by
  intro buckets
  induction buckets with
  | nil =>
    intro l _ hCover
    cases l with
    | nil => rfl
    | cons x xs =>
      have hx : bucketOf x ∈ ([] : List β) := hCover x (List.mem_cons_self ..)
      nomatch hx
  | cons b rest ih =>
    intro l hNodup hCover
    rw [List.nodup_cons] at hNodup
    obtain ⟨hbNotIn, hRestNodup⟩ := hNodup
    rw [List.map_cons, List.sum_cons]
    -- IH applied to the sublist of rows outside bucket `b`
    have hCoverRest : ∀ e ∈ l.filter (fun x => !(decide (bucketOf x = b))), bucketOf e ∈ rest := by
      intro e he
      obtain ⟨heL, hne⟩ := List.mem_filter.mp he
      rcases List.mem_cons.mp (hCover e heL) with heq | hr
      · rw [heq, decide_eq_true rfl] at hne
        exact absurd hne (by decide)
      · exact hr
    have hIH := ih (l.filter (fun x => !(decide (bucketOf x = b)))) hRestNodup hCoverRest
    -- Bridge 1: for `b' ∈ rest` (`b' ≠ b`), counting `= b'` over the filtered sublist
    -- equals counting `= b'` over the full list.
    have hBridge : ∀ b' ∈ rest,
        (l.filter (fun x => !(decide (bucketOf x = b)))).countP (fun x => bucketOf x = b') =
          l.countP (fun x => bucketOf x = b') := by
      intro b' hb'
      rw [List.countP_filter]
      apply List.countP_congr
      intro x _
      have hbne : b' ≠ b := fun h => hbNotIn (h ▸ hb')
      constructor
      · intro h1
        -- h1 : (decide (bucketOf x = b') && !(decide (bucketOf x = b))) = true
        simp only [Bool.and_eq_true] at h1
        exact h1.1
      · intro h1
        -- h1 : decide (bucketOf x = b') = true
        have hxb' : bucketOf x = b' := of_decide_eq_true h1
        have hxnb : ¬(bucketOf x = b) := fun h => hbne (hxb' ▸ h)
        have hdec : decide (bucketOf x = b) = false := decide_eq_false hxnb
        rw [hdec]
        simp [h1]
    rw [List.map_congr_left hBridge] at hIH
    -- Bridge 2: the filtered length is exactly the `≠ b` count over the full list.
    have hLen : (l.filter (fun x => !(decide (bucketOf x = b)))).length =
        l.countP (fun x => !(decide (bucketOf x = b))) :=
      (List.countP_eq_length_filter).symm
    rw [hLen] at hIH
    -- Assemble: total = count(= b) + count(≠ b) = count(= b) + Σ rest.
    have hSplit := length_eq_countP_bucket_split bucketOf l b
    omega

/-- Exactness of the per-bucket counting predicate: membership in bucket `b` commutes with the
    healthy-closure restriction, so each `countClosureAwareBucket` equals the number of
    accepted rows in bucket `b`. -/
private theorem countClosureAwareBucket_eq_countP [DecidableEq β]
    (q validClosure : α → Bool) (bucketOf : α → β) (entries : List α) (b : β) :
    countClosureAwareBucket q validClosure bucketOf entries b =
      (entries.filter (fun e => q e && validClosure e)).countP (fun x => bucketOf x = b) := by
  unfold countClosureAwareBucket
  rw [List.countP_filter]
  apply List.countP_congr
  intro x _
  cases hq : q x <;> cases hv : validClosure x <;> cases hb : decide (bucketOf x = b) <;> rfl

/-- **Theorem 4 (`closureAwareGroupCount_partition_additive`)**:
    For any finite list `buckets` of distinct bucket keys (`buckets.Nodup`, e.g. document/session
    ids) covering every entry (`∀ e ∈ entries, bucketOf e ∈ buckets`), the sum of per-bucket
    closure-aware counts equals the global closure-aware count exactly:
    `(buckets.map (fun b => countClosureAwareBucket q validClosure bucketOf entries b)).sum
      = countClosureAware q validClosure entries`.
    Hence per-session aggregates compose exactly into the cross-session global total
    (`multi_session_reasoning`) with neither double counting nor dropped rows. -/
theorem closureAwareGroupCount_partition_additive [DecidableEq β]
    (q validClosure : α → Bool) (bucketOf : α → β)
    (entries : List α) (buckets : List β)
    (hCover : ∀ e ∈ entries, bucketOf e ∈ buckets)
    (hNodup : buckets.Nodup) :
    (buckets.map (fun b => countClosureAwareBucket q validClosure bucketOf entries b)).sum =
      countClosureAware q validClosure entries := by
  let accept : α → Bool := fun e => q e && validClosure e
  rw [List.map_congr_left (fun b _ => countClosureAwareBucket_eq_countP q validClosure bucketOf entries b)]
  have hCoverAcc : ∀ e ∈ entries.filter accept, bucketOf e ∈ buckets := by
    intro e he
    exact hCover e (List.mem_filter.mp he).1
  have hPart := countP_bucket_partition bucketOf buckets (entries.filter accept) hNodup hCoverAcc
  rw [hPart]
  exact (List.countP_eq_length_filter).symm

/-! ## 5. Concrete Executable Fixtures (Two-Document Bucket Partition) -/

/-- Snapshot with two healthy documents `d1`/`d2` (backed by intact projections) plus one
    faulted entry `f1` in `d1` that requires the withdrawn `x2`. -/
def mkTwoDocSnapshot : Snapshot :=
  let a (doc eid : String) : Anchor := { doc := doc, rev := 1, eid := eid }
  { sources := [{ sourceId := "s_ok", content := "valid-bytes" }]
  , projections :=
      [{ projectionId := "p_ok", sourceId := "s_ok", sliceText := "valid", digest := "H:valid" }]
  , manifests :=
      [ { doc := "d1", rev := 1, projectionId := "p_ok" }
      , { doc := "d2", rev := 1, projectionId := "p_ok" }
      ]
  , heads := [{ doc := "d1", headRev := 1 }, { doc := "d2", headRev := 1 }]
  , entries :=
      [ { anchor := a "d1" "h1", bodyBytes := 32, status := .active }
      , { anchor := a "d1" "f1", bodyBytes := 32, status := .active }
      , { anchor := a "d1" "x2", bodyBytes := 32, status := .withdrawn }
      , { anchor := a "d2" "h2", bodyBytes := 32, status := .active }
      ]
  , links := [{ kind := .requires, src := a "d1" "f1", dst := a "d1" "x2" }]
  , hashFn := fun s => "H:" ++ s
  }

/-- Entries of the two-document fixture. -/
def twoDocFixtureEntries : List Anchor :=
  [ { doc := "d1", rev := 1, eid := "h1" }
  , { doc := "d1", rev := 1, eid := "f1" }
  , { doc := "d2", rev := 1, eid := "h2" } ]

/-- Accept-all query over the two-document fixture. -/
def twoDocFixtureQuery : Anchor → Bool := fun _ => true

/-- Per-document bucket keys of the two-document fixture. -/
def twoDocFixtureBucketOf : Anchor → String := fun e => e.doc

/-- `(per-bucket counts for [d1, d2], bucket sum, global closure-aware count, row-level count)`:
    expected `([1, 1], 2, 2, 3)` — faulted `f1` contributes `0` closure-aware but leaks `1`
    into the row-level total. -/
def sampleTwoDocPartitionCounts : List Nat × Nat × Nat × Nat :=
  let snap := mkTwoDocSnapshot
  let entries := twoDocFixtureEntries
  let q := twoDocFixtureQuery
  let vc := validClosureAt snap
  let buckets := ["d1", "d2"]
  let perBucket := buckets.map (countClosureAwareBucket q vc twoDocFixtureBucketOf entries)
  ( perBucket
  , perBucket.sum
  , countClosureAware q vc entries
  , countRowLevel q (rowVisibleAt snap) entries )

end SmashFormal.Primitives
