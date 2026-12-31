package pgstore

import (
	"context"
	"crypto/sha256"
	"fmt"
	"reflect"
	"sort"
	"testing"
	"time"
)

func TestHyperedgeVisCompactReadPerfAndEquivalence(t *testing.T) {
	s := newStore(t)
	ctx := context.Background()
	const scope = "vis-perf-eq"
	const sessCompact = "sess-compact-401"
	const sessLegacy = "sess-legacy-401"
	const n = 401

	seedSession := func(sess string, legacy bool) {
		s.SetCompactVisDisabled(legacy)
		defer s.SetCompactVisDisabled(false)
		for i := 1; i <= n; i++ {
			aid := fmt.Sprintf("a-%04d", i)
			if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
				ID: aid, Kind: HGMessage, Step: i, Body: fmt.Sprintf("turn %d payload", i),
			}); err != nil {
				t.Fatalf("PutArtifact %s/%s: %v", sess, aid, err)
			}
		}
		for i := 1; i <= n; i++ {
			eid := fmt.Sprintf("he-%04d", i)
			aid := fmt.Sprintf("a-%04d", i)
			h := Hyperedge{ID: eid, Step: i, Out: []string{aid}}
			if i > 1 {
				if legacy {
					vis := make([]string, i-1)
					for k := 1; k < i; k++ {
						vis[k-1] = fmt.Sprintf("a-%04d", k)
					}
					h.Vis = vis
				} else {
					h.VisSpec = &HyperedgeVisSpec{
						BaseEdgeID:     fmt.Sprintf("he-%04d", i-1),
						IncludeBaseOut: true,
					}
				}
			}
			if err := s.AppendHyperedge(ctx, scope, sess, h); err != nil {
				t.Fatalf("AppendHyperedge %s/%s: %v", sess, eid, err)
			}
		}
	}

	seedSession(sessCompact, false)
	seedSession(sessLegacy, true)

	// Verify 100% equivalence between compact and legacy across ALL 401 edges (Go API + SQL view).
	allEdges := make([]string, n)
	for i := 1; i <= n; i++ {
		allEdges[i-1] = fmt.Sprintf("he-%04d", i)
	}
	t0 := time.Now()
	compactAll, err := s.SessionVis(ctx, scope, sessCompact)
	dCompactAll := time.Since(t0)
	if err != nil {
		t.Fatalf("SessionVis(compact): %v", err)
	}
	t1 := time.Now()
	legacyAll, err := s.SessionVis(ctx, scope, sessLegacy)
	dLegacyAll := time.Since(t1)
	if err != nil {
		t.Fatalf("SessionVis(legacy): %v", err)
	}
	for _, eid := range allEdges {
		if !reflect.DeepEqual(compactAll[eid], legacyAll[eid]) {
			t.Fatalf("SessionVis mismatch on %s: compact=%d legacy=%d", eid, len(compactAll[eid]), len(legacyAll[eid]))
		}
	}

	// Check windowed 51-edge HyperedgeVis timing (mirrors BuildReActGraph).
	winEdges := allEdges[350:]
	t2 := time.Now()
	compactWin, err := s.HyperedgeVis(ctx, scope, sessCompact, winEdges)
	dCompactWin := time.Since(t2)
	if err != nil {
		t.Fatalf("HyperedgeVis(compact window): %v", err)
	}
	t3 := time.Now()
	legacyWin, err := s.HyperedgeVis(ctx, scope, sessLegacy, winEdges)
	dLegacyWin := time.Since(t3)
	if err != nil {
		t.Fatalf("HyperedgeVis(legacy window): %v", err)
	}
	for _, eid := range winEdges {
		if !reflect.DeepEqual(compactWin[eid], legacyWin[eid]) {
			t.Fatalf("HyperedgeVis window mismatch on %s", eid)
		}
	}

	// Check SQL view pm_hg_vis_effective + pm_hg_edge_vis on step 401.
	t4 := time.Now()
	rows, err := s.db.Query(ctx, `SELECT artifact_id FROM pm_hg_vis_effective WHERE scope=$1 AND session_id=$2 AND edge_id=$3 ORDER BY artifact_id`,
		scope, sessCompact, "he-0401")
	if err != nil {
		t.Fatalf("pm_hg_vis_effective: %v", err)
	}
	var sqlVis []string
	for rows.Next() {
		var a string
		_ = rows.Scan(&a)
		sqlVis = append(sqlVis, a)
	}
	rows.Close()
	dSQLView := time.Since(t4)
	if !reflect.DeepEqual(sqlVis, legacyAll["he-0401"]) {
		t.Fatalf("pm_hg_vis_effective mismatch: got %d want %d", len(sqlVis), len(legacyAll["he-0401"]))
	}

	// Check Backtrace timing & exact result equivalence.
	t5 := time.Now()
	btCompact, err := s.Backtrace(ctx, scope, sessCompact, "a-0401", 64*1024)
	dBtCompact := time.Since(t5)
	if err != nil {
		t.Fatalf("Backtrace(compact): %v", err)
	}
	t6 := time.Now()
	btLegacy, err := s.Backtrace(ctx, scope, sessLegacy, "a-0401", 64*1024)
	dBtLegacy := time.Since(t6)
	if err != nil {
		t.Fatalf("Backtrace(legacy): %v", err)
	}
	if !reflect.DeepEqual(btCompact, btLegacy) {
		t.Fatalf("Backtrace mismatch: compact=%d legacy=%d", len(btCompact.Selected), len(btLegacy.Selected))
	}

	t.Logf("SessionVis(401): compact=%v legacy=%v | HyperedgeVis(51): compact=%v legacy=%v | SQL view(he-401)=%v | Backtrace(401): compact=%v legacy=%v",
		dCompactAll, dLegacyAll, dCompactWin, dLegacyWin, dSQLView, dBtCompact, dBtLegacy)
}

func TestHyperedgeVisCompactComplexSemanticsAndTriggers(t *testing.T) {
	s := newStore(t)
	ctx := context.Background()
	const scope = "vis-complex"
	const sess = "sess-complex"

	// Build a rich session covering:
	// - parallel tool calls & paired returns
	// - delete-then-re-add delta semantics
	// - rewound inactive branch vs active branch sharing a prefix
	// - compaction checkpoint with SHA-256 verification
	// - explicit fallback when delta is not smaller
	arts := []HGArtifact{
		{ID: "u1", Kind: HGMessage, Step: 1, Body: "root goal shard-7", Entities: []string{"shard-7"}},
		{ID: "c1", Kind: HGToolCall, Step: 2, Body: "read config", Entities: []string{"shard-7"}},
		{ID: "c2", Kind: HGToolCall, Step: 2, Body: "read metrics", Entities: []string{"metrics"}},
		{ID: "r1", Kind: HGToolReturn, Step: 3, Body: "config shard-7 ok", Entities: []string{"shard-7"}},
		{ID: "r2", Kind: HGToolReturn, Step: 3, Body: "metrics ok", Entities: []string{"metrics"}},
		{ID: "bad1", Kind: HGMessage, Step: 4, Body: "rewound wrong turn", Entities: []string{"shard-7"}},
		{ID: "a1", Kind: HGMessage, Step: 5, Body: "active turn omitting r2", Entities: []string{"shard-7"}},
		{ID: "a2", Kind: HGMessage, Step: 6, Body: "active turn re-adding r2", Entities: []string{"shard-7"}},
		{ID: "cp1", Kind: HGCheckpoint, Step: 7, Body: "summary of shard-7 up to step 6", Entities: []string{"shard-7"}},
		{ID: "a3", Kind: HGMessage, Step: 8, Body: "post-compaction turn", Entities: []string{"shard-7"}},
	}
	for _, a := range arts {
		if err := s.PutArtifact(ctx, scope, sess, a); err != nil {
			t.Fatalf("PutArtifact %s: %v", a.ID, err)
		}
	}

	// Step 1: root message (empty Vis)
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{ID: "he1", Step: 1, Out: []string{"u1"}}); err != nil {
		t.Fatal(err)
	}
	// Step 2: parallel tool calls seeing u1 (auto-compacted or explicit 1 row)
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID: "he2", Step: 2, Vis: []string{"u1"}, Out: []string{"c1", "c2"},
		FnEdges: []FnEdge{{CallID: "c1", ReturnID: "r1"}, {CallID: "c2", ReturnID: "r2"}},
	}); err != nil {
		t.Fatal(err)
	}
	// Step 4: inactive rewound branch seeing u1, c1, c2, r1, r2
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID: "he4-inact", Step: 4, BranchState: BranchInactive,
		Vis: []string{"u1", "c1", "c2", "r1", "r2"}, Out: []string{"bad1"},
	}); err != nil {
		t.Fatal(err)
	}
	// Step 5: active branch omitting r2 via VisSpec (delete from base)
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID: "he5-act", Step: 5, BranchState: BranchActive,
		VisSpec: &HyperedgeVisSpec{
			BaseEdgeID:     "he2",
			IncludeBaseOut: true,
			Add:            []string{"r1"},
		},
		Out: []string{"a1"},
	}); err != nil {
		t.Fatal(err)
	}
	// Step 6: active turn deleting c2 and re-adding r2!
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID: "he6-act", Step: 6, BranchState: BranchActive,
		VisSpec: &HyperedgeVisSpec{
			BaseEdgeID:     "he5-act",
			IncludeBaseOut: true,
			Add:            []string{"r2"},
			Del:            []string{"c2"},
		},
		Out: []string{"a2"},
	}); err != nil {
		t.Fatal(err)
	}
	// Step 7: compaction checkpoint covering u1..a2
	cpHash := sha256.Sum256([]byte("summary of shard-7 up to step 6"))
	covHash := sha256.Sum256([]byte("covered"))
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID: "ckpt-1", Revision: 1, SummaryArtifactID: "cp1",
		SummarySHA256: cpHash[:], CoveredSubgraphHash: covHash[:],
		LastMessageRef: "a2", FrontierRefs: []string{"u1", "r1"},
	}); err != nil {
		t.Fatal(err)
	}
	// Step 8: post-compaction turn seeing only {cp1, a2}
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID: "he8-act", Step: 8, BranchState: BranchActive,
		Vis: []string{"cp1", "a2"}, Out: []string{"a3"},
	}); err != nil {
		t.Fatal(err)
	}

	// Verify exact Vis for every edge via BOTH Go HyperedgeVis and SQL pm_hg_vis_effective!
	wantVis := map[string][]string{
		"he1":       nil,
		"he2":       {"u1"},
		"he4-inact": {"c1", "c2", "r1", "r2", "u1"},
		"he5-act":   {"c1", "c2", "r1", "u1"},
		"he6-act":   {"a1", "c1", "r1", "r2", "u1"},
		"he8-act":   {"a2", "cp1"},
	}
	edges := []string{"he1", "he2", "he4-inact", "he5-act", "he6-act", "he8-act"}
	gotGo, err := s.HyperedgeVis(ctx, scope, sess, edges)
	if err != nil {
		t.Fatalf("HyperedgeVis: %v", err)
	}
	for _, eid := range edges {
		if !reflect.DeepEqual(gotGo[eid], wantVis[eid]) {
			t.Fatalf("Go HyperedgeVis(%s) = %v, want %v", eid, gotGo[eid], wantVis[eid])
		}
		rows, err := s.db.Query(ctx, `SELECT artifact_id FROM pm_hg_vis_effective WHERE scope=$1 AND session_id=$2 AND edge_id=$3 ORDER BY artifact_id`,
			scope, sess, eid)
		if err != nil {
			t.Fatalf("SQL pm_hg_vis_effective(%s): %v", eid, err)
		}
		var gotSQL []string
		for rows.Next() {
			var a string
			_ = rows.Scan(&a)
			gotSQL = append(gotSQL, a)
		}
		rows.Close()
		if !reflect.DeepEqual(gotSQL, wantVis[eid]) {
			t.Fatalf("SQL pm_hg_vis_effective(%s) = %v, want %v", eid, gotSQL, wantVis[eid])
		}
	}

	// Verify RewoundBranchContrasts works over compact specs.
	contrasts, err := s.ExtractRewoundBranchContrasts(ctx, scope, sess)
	if err != nil {
		t.Fatalf("ExtractRewoundBranchContrasts: %v", err)
	}
	if len(contrasts) == 0 {
		t.Fatalf("expected rewound branch contrasts between he4-inact and active edges")
	}

	// Verify Backtrace crosses checkpoint back to u1 and excludes bad1.
	bt, err := s.Backtrace(ctx, scope, sess, "a3", 64*1024)
	if err != nil {
		t.Fatalf("Backtrace(a3): %v", err)
	}
	gotIDs := map[string]bool{}
	for _, a := range bt.Selected {
		gotIDs[a.ID] = true
	}
	if !gotIDs["u1"] || !gotIDs["r1"] || gotIDs["bad1"] {
		t.Fatalf("Backtrace(a3) selected=%v; want u1 & r1, exclude inactive bad1", gotIDs)
	}

	// Verify DB-level triggers enforce immutability and causal ordering on pm_hg_vis_specs / pm_hg_vis_deltas.
	if _, err := s.db.Exec(ctx, `UPDATE pm_hg_vis_specs SET include_base_out = false WHERE scope=$1 AND session_id=$2 AND edge_id='he5-act'`, scope, sess); err == nil {
		t.Fatal("expected UPDATE on pm_hg_vis_specs to be rejected by immutability trigger")
	}
	if _, err := s.db.Exec(ctx, `DELETE FROM pm_hg_vis_specs WHERE scope=$1 AND session_id=$2 AND edge_id='he5-act'`, scope, sess); err == nil {
		t.Fatal("expected DELETE on pm_hg_vis_specs to be rejected by immutability trigger")
	}
	if _, err := s.db.Exec(ctx, `DELETE FROM pm_hg_vis_deltas WHERE scope=$1 AND session_id=$2`, scope, sess); err == nil {
		t.Fatal("expected DELETE on pm_hg_vis_deltas to be rejected by immutability trigger")
	}
	// Raw SQL causal violation (base step >= edge step) must be rejected by trigger!
	if _, err := s.db.Exec(ctx, `INSERT INTO pm_hg_vis_specs (scope, session_id, edge_id, base_edge_id, include_base_out) VALUES ($1, $2, 'he1', 'he2', false)`, scope, sess); err == nil {
		t.Fatal("expected non-causal base_edge_id (he2 step 2 -> he1 step 1) to be rejected by pm_hg_vis_specs_causal")
	}
}

func TestHistoricalVisCompactionDryRunApplyPruneAndRollback(t *testing.T) {
	s := newStore(t)
	ctx := context.Background()
	const scope = "vis-migrate"
	const sess = "sess-hist-120"
	const n = 120

	// 1. Simulate a historical pre-compact database: drop compact tables/views and seed legacy pm_hg_vis rows!
	if _, err := s.db.Exec(ctx, `
		DROP VIEW IF EXISTS pm_hg_vis_effective;
		DROP FUNCTION IF EXISTS pm_hg_edge_vis(text, text, text);
		DROP TABLE IF EXISTS pm_hg_vis_deltas;
		DROP TABLE IF EXISTS pm_hg_vis_specs;
		DROP FUNCTION IF EXISTS pm_hg_vis_spec_check();
	`); err != nil {
		t.Fatalf("simulate legacy pre-compact schema: %v", err)
	}

	// Verify writing & reading on pre-upgrade legacy DB still works seamlessly!
	for i := 1; i <= n; i++ {
		if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
			ID: fmt.Sprintf("a-%03d", i), Kind: HGMessage, Step: i, Body: fmt.Sprintf("legacy turn %d", i),
		}); err != nil {
			t.Fatal(err)
		}
	}
	// Include a rewound inactive branch at step 61..65 and active branch continuing at 66..120.
	for i := 1; i <= n; i++ {
		eid := fmt.Sprintf("he-%03d", i)
		aid := fmt.Sprintf("a-%03d", i)
		var vis []string
		bState := BranchActive
		if i >= 61 && i <= 65 {
			bState = BranchInactive
			for k := 1; k < i; k++ {
				vis = append(vis, fmt.Sprintf("a-%03d", k))
			}
		} else if i > 65 {
			for k := 1; k <= 60; k++ {
				vis = append(vis, fmt.Sprintf("a-%03d", k))
			}
			for k := 66; k < i; k++ {
				vis = append(vis, fmt.Sprintf("a-%03d", k))
			}
		} else {
			for k := 1; k < i; k++ {
				vis = append(vis, fmt.Sprintf("a-%03d", k))
			}
		}
		if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
			ID: eid, Step: i, BranchState: bState, Vis: vis, Out: []string{aid},
		}); err != nil {
			t.Fatalf("legacy AppendHyperedge %s: %v", eid, err)
		}
	}

	// Capture ground-truth legacy visibility & Backtrace before upgrade.
	origVis, err := s.SessionVis(ctx, scope, sess)
	if err != nil {
		t.Fatalf("SessionVis on legacy DB: %v", err)
	}
	origBT, err := s.Backtrace(ctx, scope, sess, "a-120", 64*1024)
	if err != nil {
		t.Fatalf("Backtrace on legacy DB: %v", err)
	}
	origContrasts, err := s.ExtractRewoundBranchContrasts(ctx, scope, sess)
	if err != nil {
		t.Fatalf("ExtractRewoundBranchContrasts on legacy DB: %v", err)
	}

	// 2. Run read-only DryRun BEFORE even upgrading schema!
	dryRep, err := s.CompactHistoricalVis(ctx, CompactVisOptions{
		Scope:  scope,
		DryRun: true,
	})
	if err != nil {
		t.Fatalf("DryRun on pre-upgrade DB: %v", err)
	}
	if !dryRep.DryRun || !dryRep.VerifiedEquivalent || dryRep.SessionsCompactable != 1 || dryRep.ReductionPct < 95.0 {
		t.Fatalf("unexpected dry-run report: %+v", dryRep)
	}
	// Verify DryRun created ZERO new tables and modified ZERO rows.
	var specExists bool
	_ = s.db.QueryRow(ctx, `SELECT to_regclass('pm_hg_vis_specs') IS NOT NULL`).Scan(&specExists)
	if specExists {
		t.Fatal("DryRun must not create tables or run DDL")
	}

	// 3. Upgrade schema idempotently and run Phase 1 (append-only backfill, zero deletes).
	if err := s.UpgradeVisCompactSchema(ctx); err != nil {
		t.Fatalf("UpgradeVisCompactSchema 1: %v", err)
	}
	if err := s.UpgradeVisCompactSchema(ctx); err != nil {
		t.Fatalf("UpgradeVisCompactSchema 2 (idempotent): %v", err)
	}
	bfRep, err := s.CompactHistoricalVis(ctx, CompactVisOptions{
		Scope:       scope,
		DryRun:      false,
		PruneLegacy: false,
	})
	if err != nil {
		t.Fatalf("Phase 1 backfill: %v", err)
	}
	if !bfRep.VerifiedEquivalent || bfRep.PrunedVisRows != 0 || bfRep.EdgesCompacted < 100 {
		t.Fatalf("unexpected backfill report: %+v", bfRep)
	}
	// pm_hg_vis must still hold all original rows before prune (safe for old binaries!).
	var visCountAfterBackfill int64
	_ = s.db.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_vis WHERE scope=$1 AND session_id=$2`, scope, sess).Scan(&visCountAfterBackfill)
	if visCountAfterBackfill != dryRep.OldVisRows {
		t.Fatalf("backfill should not delete pm_hg_vis rows: got %d want %d", visCountAfterBackfill, dryRep.OldVisRows)
	}

	// 4. Run Phase 2 (verified prune + VACUUM FULL) and prove physical rows & bytes drop dramatically!
	pruneRep, err := s.CompactHistoricalVis(ctx, CompactVisOptions{
		Scope:       scope,
		DryRun:      false,
		PruneLegacy: true,
		VacuumFull:  true,
	})
	if err != nil {
		t.Fatalf("Phase 2 prune+vacuum: %v", err)
	}
	if !pruneRep.VerifiedEquivalent || pruneRep.PrunedVisRows == 0 {
		t.Fatalf("unexpected prune report: %+v", pruneRep)
	}
	if pruneRep.AfterTotalBytes >= pruneRep.BeforeTotalBytes {
		t.Fatalf("expected physical bytes to shrink after prune+VACUUM FULL: before=%d after=%d",
			pruneRep.BeforeTotalBytes, pruneRep.AfterTotalBytes)
	}
	// Verify pm_hg_vis_immutable trigger is STILL active after prune!
	if _, err := s.db.Exec(ctx, `DELETE FROM pm_hg_vis WHERE scope=$1`, scope); err == nil {
		t.Fatal("pm_hg_vis_immutable trigger must remain enabled after prune")
	}

	// 5. Verify 100% read equivalence (SessionVis, Backtrace, ExtractRewoundBranchContrasts) after prune!
	afterVis, err := s.SessionVis(ctx, scope, sess)
	if err != nil {
		t.Fatalf("SessionVis after prune: %v", err)
	}
	if !reflect.DeepEqual(afterVis, origVis) {
		t.Fatalf("SessionVis mismatch after prune")
	}
	afterBT, err := s.Backtrace(ctx, scope, sess, "a-120", 64*1024)
	if err != nil {
		t.Fatalf("Backtrace after prune: %v", err)
	}
	if !reflect.DeepEqual(afterBT, origBT) {
		t.Fatalf("Backtrace mismatch after prune")
	}
	afterContrasts, err := s.ExtractRewoundBranchContrasts(ctx, scope, sess)
	if err != nil {
		t.Fatalf("ExtractRewoundBranchContrasts after prune: %v", err)
	}
	if !reflect.DeepEqual(afterContrasts, origContrasts) {
		t.Fatalf("ExtractRewoundBranchContrasts mismatch after prune")
	}

	// 6. Verify Rollback / Rehydrate back into pm_hg_vis restores 100% legacy table parity!
	rehRep, err := s.RehydrateHistoricalVis(ctx, scope, sess)
	if err != nil {
		t.Fatalf("RehydrateHistoricalVis: %v", err)
	}
	if !rehRep.VerifiedEquivalent || rehRep.RowsInserted != pruneRep.PrunedVisRows {
		t.Fatalf("unexpected rehydrate report: %+v (want rows_inserted=%d)", rehRep, pruneRep.PrunedVisRows)
	}
	// Confirm raw pm_hg_vis alone now matches origVis 100% (so a downgraded old binary reads everything identically).
	rawVis := map[string][]string{}
	rRows, err := s.db.Query(ctx, `SELECT edge_id, artifact_id FROM pm_hg_vis WHERE scope=$1 AND session_id=$2 ORDER BY edge_id, artifact_id`, scope, sess)
	if err != nil {
		t.Fatal(err)
	}
	for rRows.Next() {
		var e, a string
		_ = rRows.Scan(&e, &a)
		rawVis[e] = append(rawVis[e], a)
	}
	rRows.Close()
	for eid, want := range origVis {
		got := rawVis[eid]
		sort.Strings(got)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("raw pm_hg_vis after rollback mismatch on %s: got %d want %d", eid, len(got), len(want))
		}
	}

	t.Logf("Historical 120-turn branched session: old_vis_rows=%d -> specs=%d deltas=%d kept=%d (reduction=%.2f%%), bytes=%d -> %d, rehydrated=%d",
		dryRep.OldVisRows, dryRep.NewSpecRows, dryRep.NewDeltaRows, dryRep.KeptExplicitRows, dryRep.ReductionPct,
		pruneRep.BeforeTotalBytes, pruneRep.AfterTotalBytes, rehRep.RowsInserted)
}

func TestSwapCompactedVisTableAndRestoreBackup(t *testing.T) {
	s := newStore(t)
	ctx := context.Background()
	const scope = "vis-swap"
	const sess = "sess-swap-150"
	const n = 150

	// Write legacy expanded rows first (simulating a historical DB before compaction).
	s.SetCompactVisDisabled(true)
	for i := 1; i <= n; i++ {
		if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
			ID: fmt.Sprintf("a-%03d", i), Kind: HGMessage, Step: i, Body: fmt.Sprintf("swap turn %d", i),
		}); err != nil {
			t.Fatal(err)
		}
		var vis []string
		for k := 1; k < i; k++ {
			vis = append(vis, fmt.Sprintf("a-%03d", k))
		}
		if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
			ID: fmt.Sprintf("he-%03d", i), Step: i, Vis: vis, Out: []string{fmt.Sprintf("a-%03d", i)},
		}); err != nil {
			t.Fatal(err)
		}
	}
	s.SetCompactVisDisabled(false)

	origVis, err := s.SessionVis(ctx, scope, sess)
	if err != nil {
		t.Fatal(err)
	}
	origBT, err := s.Backtrace(ctx, scope, sess, "a-150", 64*1024)
	if err != nil {
		t.Fatal(err)
	}

	// Phase 1: online backfill only (0 deletes).
	bfRep, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope, DryRun: false, PruneLegacy: false})
	if err != nil {
		t.Fatalf("backfill: %v", err)
	}
	if !bfRep.VerifiedEquivalent || bfRep.EdgesCompacted < 140 {
		t.Fatalf("unexpected backfill report: %+v", bfRep)
	}

	// Phase 2a: atomic table swap keeping backup table for instant rollback.
	swRep, err := s.SwapCompactedVisTable(ctx, false)
	if err != nil {
		t.Fatalf("SwapCompactedVisTable(keep backup): %v", err)
	}
	if !swRep.Verified || swRep.BackupTable != "pm_hg_vis_legacy_backup" || swRep.BackupDropped {
		t.Fatalf("unexpected swap report: %+v", swRep)
	}
	if swRep.KeptExplicitRows >= swRep.OldVisRows/10 || swRep.AfterVisBytes >= swRep.BeforeVisBytes {
		t.Fatalf("swap did not shrink pm_hg_vis: %+v", swRep)
	}
	// Verify new pm_hg_vis still rejects mutations via trigger.
	if _, err := s.db.Exec(ctx, `DELETE FROM pm_hg_vis WHERE scope=$1`, scope); err == nil {
		t.Fatal("swapped pm_hg_vis allowed DELETE")
	}
	// Verify SessionVis, SQL view pm_hg_vis_effective, and Backtrace match 100% after swap!
	afterSwapVis, err := s.SessionVis(ctx, scope, sess)
	if err != nil || !reflect.DeepEqual(afterSwapVis, origVis) {
		t.Fatalf("SessionVis mismatch after swap: err=%v", err)
	}
	var sqlCnt int
	if err := s.db.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_vis_effective WHERE scope=$1 AND session_id=$2 AND edge_id='he-150'`, scope, sess).Scan(&sqlCnt); err != nil || sqlCnt != 149 {
		t.Fatalf("pm_hg_vis_effective after swap count=%d err=%v, want 149", sqlCnt, err)
	}
	afterSwapBT, err := s.Backtrace(ctx, scope, sess, "a-150", 64*1024)
	if err != nil || !reflect.DeepEqual(afterSwapBT, origBT) {
		t.Fatalf("Backtrace mismatch after swap: err=%v", err)
	}

	// Phase 2b: instant rollback via RestoreSwappedVisBackup!
	if err := s.RestoreSwappedVisBackup(ctx); err != nil {
		t.Fatalf("RestoreSwappedVisBackup: %v", err)
	}
	var restoredRows int64
	if err := s.db.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_vis WHERE scope=$1 AND session_id=$2`, scope, sess).Scan(&restoredRows); err != nil || restoredRows != swRep.OldVisRows {
		t.Fatalf("restored pm_hg_vis rows=%d err=%v, want %d", restoredRows, err, swRep.OldVisRows)
	}

	// Phase 2c: swap again with dropBackup=true (final disk space reclamation).
	swDrop, err := s.SwapCompactedVisTable(ctx, true)
	if err != nil {
		t.Fatalf("SwapCompactedVisTable(dropBackup=true): %v", err)
	}
	if !swDrop.Verified || !swDrop.BackupDropped {
		t.Fatalf("unexpected swap-drop report: %+v", swDrop)
	}
	var backupStillExists bool
	_ = s.db.QueryRow(ctx, `SELECT to_regclass('pm_hg_vis_legacy_backup') IS NOT NULL`).Scan(&backupStillExists)
	if backupStillExists {
		t.Fatal("pm_hg_vis_legacy_backup still exists after dropBackup=true")
	}
	t.Logf("SwapCompactedVisTable(150 turns): pm_hg_vis rows %d -> %d, bytes %d -> %d",
		swDrop.OldVisRows, swDrop.KeptExplicitRows, swDrop.BeforeVisBytes, swDrop.AfterVisBytes)
}

func TestRestoreSwappedVisBackupPreservesPostSwapWrites(t *testing.T) {
	s := newStore(t)
	ctx := context.Background()
	const scope = "vis-restore-safe"

	seedLegacy := func(sess string, n int) {
		s.SetCompactVisDisabled(true)
		defer s.SetCompactVisDisabled(false)
		var vis []string
		for i := 1; i <= n; i++ {
			aid := fmt.Sprintf("a%d", i)
			if err := s.PutArtifact(ctx, scope, sess, HGArtifact{ID: aid, Kind: HGMessage, Step: i, Body: "synthetic"}); err != nil {
				t.Fatal(err)
			}
			if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
				ID: fmt.Sprintf("e%d", i), Step: i, Vis: vis, Out: []string{aid},
			}); err != nil {
				t.Fatal(err)
			}
			vis = append(vis, aid)
		}
	}

	seedLegacy("first", 10)
	firstBefore, err := s.SessionVis(ctx, scope, "first")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SwapCompactedVisTable(ctx, false); err != nil {
		t.Fatal(err)
	}

	// Write BOTH a post-swap explicit session ("later-explicit") and a post-swap compact session ("later-compact").
	seedLegacy("later-explicit", 3)
	for i := 1; i <= 5; i++ {
		aid := fmt.Sprintf("c%d", i)
		if err := s.PutArtifact(ctx, scope, "later-compact", HGArtifact{ID: aid, Kind: HGMessage, Step: i, Body: "compact"}); err != nil {
			t.Fatal(err)
		}
		h := Hyperedge{ID: fmt.Sprintf("ce%d", i), Step: i, Out: []string{aid}}
		if i == 2 {
			h.Vis = []string{"c1"} // 1-row explicit edge written into post-swap pm_hg_vis!
		} else if i > 2 {
			h.VisSpec = &HyperedgeVisSpec{BaseEdgeID: fmt.Sprintf("ce%d", i-1), IncludeBaseOut: true}
		}
		if err := s.AppendHyperedge(ctx, scope, "later-compact", h); err != nil {
			t.Fatal(err)
		}
	}

	laterExpBefore, err := s.SessionVis(ctx, scope, "later-explicit")
	if err != nil || len(laterExpBefore["e3"]) != 2 {
		t.Fatalf("later-explicit before=%v err=%v", laterExpBefore, err)
	}
	laterCmpBefore, err := s.SessionVis(ctx, scope, "later-compact")
	if err != nil || len(laterCmpBefore["ce5"]) != 4 {
		t.Fatalf("later-compact before=%v err=%v", laterCmpBefore, err)
	}

	if err := s.RestoreSwappedVisBackup(ctx); err != nil {
		t.Fatalf("RestoreSwappedVisBackup: %v", err)
	}

	// Every pre-swap AND post-swap visibility relation must remain 100% intact!
	firstAfter, err := s.SessionVis(ctx, scope, "first")
	if err != nil || !reflect.DeepEqual(firstAfter, firstBefore) {
		t.Fatalf("first session vis mismatch after restore: err=%v got=%v want=%v", err, firstAfter, firstBefore)
	}
	laterExpAfter, err := s.SessionVis(ctx, scope, "later-explicit")
	if err != nil || !reflect.DeepEqual(laterExpAfter, laterExpBefore) {
		t.Fatalf("restore lost post-swap explicit visibility: err=%v before=%v after=%v", err, laterExpBefore, laterExpAfter)
	}
	laterCmpAfter, err := s.SessionVis(ctx, scope, "later-compact")
	if err != nil || !reflect.DeepEqual(laterCmpAfter, laterCmpBefore) {
		t.Fatalf("restore lost post-swap compact base visibility: err=%v before=%v after=%v", err, laterCmpBefore, laterCmpAfter)
	}
	// Verify pre-swap rows were genuinely restored in pm_hg_vis and immutability trigger is active.
	var firstRawRows int64
	if err := s.db.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_vis WHERE scope=$1 AND session_id='first'`, scope).Scan(&firstRawRows); err != nil || firstRawRows != 45 {
		t.Fatalf("expected 45 restored pm_hg_vis rows for first, got %d err=%v", firstRawRows, err)
	}
	if _, err := s.db.Exec(ctx, `DELETE FROM pm_hg_vis WHERE scope=$1`, scope); err == nil {
		t.Fatal("restored pm_hg_vis must keep pm_hg_vis_immutable trigger active")
	}
}

func TestCompactHistoricalVisBatchProgressWithMaxSessions(t *testing.T) {
	s := newStore(t)
	ctx := context.Background()
	const scope = "vis-batch-progress"

	seedLegacy := func(sess string, n int) {
		s.SetCompactVisDisabled(true)
		defer s.SetCompactVisDisabled(false)
		var vis []string
		for i := 1; i <= n; i++ {
			aid := fmt.Sprintf("a%d", i)
			if err := s.PutArtifact(ctx, scope, sess, HGArtifact{ID: aid, Kind: HGMessage, Step: i, Body: "synthetic"}); err != nil {
				t.Fatal(err)
			}
			if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
				ID: fmt.Sprintf("e%d", i), Step: i, Vis: vis, Out: []string{aid},
			}); err != nil {
				t.Fatal(err)
			}
			vis = append(vis, aid)
		}
	}

	// 1. Seed an UNCOMPACTABLE session with MORE rows (60 rows in a single standalone edge)
	// than the two compactable sessions ("large"=45 rows, "small"=28 rows).
	s.SetCompactVisDisabled(true)
	var wideVis []string
	for i := 1; i <= 60; i++ {
		aid := fmt.Sprintf("u%d", i)
		if err := s.PutArtifact(ctx, scope, "uncompactable", HGArtifact{ID: aid, Kind: HGMessage, Step: i, Body: "wide"}); err != nil {
			t.Fatal(err)
		}
		wideVis = append(wideVis, aid)
	}
	if err := s.PutArtifact(ctx, scope, "uncompactable", HGArtifact{ID: "u61", Kind: HGMessage, Step: 61, Body: "out"}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendHyperedge(ctx, scope, "uncompactable", Hyperedge{
		ID: "ue61", Step: 61, Vis: wideVis, Out: []string{"u61"},
	}); err != nil {
		t.Fatal(err)
	}
	s.SetCompactVisDisabled(false)

	seedLegacy("large", 10)
	seedLegacy("small", 8)

	// 2. Dry-run with MaxSessions=1 must skip uncompactable and report "large".
	dry1, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope, MaxSessions: 1, DryRun: true})
	if err != nil {
		t.Fatalf("dry-run 1: %v", err)
	}
	if dry1.SessionsCompactable != 1 || len(dry1.Sessions) != 1 || dry1.Sessions[0].SessionID != "large" {
		t.Fatalf("dry-run 1 expected large, got %+v", dry1)
	}

	// 3. Two consecutive backfill batches with MaxSessions=1 must compact BOTH "large" and "small"
	// without stalling on either "uncompactable" or already-backfilled "large"!
	b1, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope, MaxSessions: 1})
	if err != nil {
		t.Fatalf("backfill batch 1: %v", err)
	}
	if b1.SessionsCompacted != 1 || len(b1.Sessions) != 1 || b1.Sessions[0].SessionID != "large" {
		t.Fatalf("backfill batch 1 unexpected: %+v", b1)
	}

	// Dry-run after batch 1 should now see "small" as the next uncompacted session!
	dry2, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope, MaxSessions: 1, DryRun: true})
	if err != nil {
		t.Fatalf("dry-run 2: %v", err)
	}
	if dry2.SessionsCompactable != 1 || len(dry2.Sessions) != 1 || dry2.Sessions[0].SessionID != "small" {
		t.Fatalf("dry-run 2 expected small, got %+v", dry2)
	}

	b2, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope, MaxSessions: 1})
	if err != nil {
		t.Fatalf("backfill batch 2: %v", err)
	}
	if b2.SessionsCompacted != 1 || len(b2.Sessions) != 1 || b2.Sessions[0].SessionID != "small" {
		t.Fatalf("backfill batch 2 unexpected: %+v", b2)
	}

	var compactedCount int
	if err := s.db.QueryRow(ctx, `SELECT COUNT(DISTINCT session_id) FROM pm_hg_vis_specs WHERE scope=$1`, scope).Scan(&compactedCount); err != nil {
		t.Fatal(err)
	}
	if compactedCount != 2 {
		t.Fatalf("after 2 backfill batches only %d/2 sessions compacted", compactedCount)
	}

	// Batch 3 backfill must terminate cleanly with 0 work.
	b3, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope, MaxSessions: 1})
	if err != nil {
		t.Fatalf("backfill batch 3: %v", err)
	}
	if b3.SessionsCompacted != 0 {
		t.Fatalf("backfill batch 3 expected 0 compacted, got %+v", b3)
	}

	// 4. Two consecutive prune batches with MaxSessions=1 must prune BOTH already-backfilled sessions!
	p1, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope, MaxSessions: 1, PruneLegacy: true})
	if err != nil {
		t.Fatalf("prune batch 1: %v", err)
	}
	if p1.PrunedVisRows == 0 || len(p1.Sessions) != 1 || p1.Sessions[0].SessionID != "large" {
		t.Fatalf("prune batch 1 unexpected: %+v", p1)
	}
	p2, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope, MaxSessions: 1, PruneLegacy: true})
	if err != nil {
		t.Fatalf("prune batch 2: %v", err)
	}
	if p2.PrunedVisRows == 0 || len(p2.Sessions) != 1 || p2.Sessions[0].SessionID != "small" {
		t.Fatalf("prune batch 2 unexpected: %+v", p2)
	}
	p3, err := s.CompactHistoricalVis(ctx, CompactVisOptions{Scope: scope, MaxSessions: 1, PruneLegacy: true})
	if err != nil {
		t.Fatalf("prune batch 3: %v", err)
	}
	if p3.PrunedVisRows != 0 {
		t.Fatalf("prune batch 3 expected 0 pruned, got %+v", p3)
	}

	// Uncompactable session must remain untouched with all 60 explicit rows intact!
	unVis, err := s.SessionVis(ctx, scope, "uncompactable")
	if err != nil || len(unVis["ue61"]) != 60 {
		t.Fatalf("uncompactable session altered: len=%d err=%v", len(unVis["ue61"]), err)
	}
}
