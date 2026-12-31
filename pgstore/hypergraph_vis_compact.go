package pgstore

import (
	"context"
	"fmt"
	"reflect"
	"sort"

	"github.com/jackc/pgx/v5"
)

// CompactVisOptions controls historical pm_hg_vis compaction and verifiable dry-run analysis.
type CompactVisOptions struct {
	Scope       string // optional: restrict to one scope (empty = all scopes)
	SessionID   string // optional: restrict to one session (empty = all sessions)
	MinVisRows  int    // minimum explicit pm_hg_vis rows per session to consider (default 2)
	MaxSessions int    // optional per-run session batch cap (0 = unlimited)
	DryRun      bool   // analyze & prove exact equivalence without writing any rows or DDL
	PruneLegacy bool   // after verifying compact representation 100%, delete redundant pm_hg_vis rows
	VacuumFull  bool   // after PruneLegacy, run VACUUM FULL pm_hg_vis to reclaim OS disk space
}

// CompactVisSessionReport captures exact before/after metrics for one historical session.
type CompactVisSessionReport struct {
	Scope              string `json:"scope"`
	SessionID          string `json:"session_id"`
	EdgesTotal         int    `json:"edges_total"`
	EdgesCompacted     int    `json:"edges_compacted"`
	OldVisRows         int64  `json:"old_vis_rows"`
	NewSpecRows        int64  `json:"new_spec_rows"`
	NewDeltaRows       int64  `json:"new_delta_rows"`
	KeptExplicitRows   int64  `json:"kept_explicit_rows"`
	ReclaimableVisRows int64  `json:"reclaimable_vis_rows"`
	PrunedVisRows      int64  `json:"pruned_vis_rows"`
	VerifiedEquivalent bool   `json:"verified_equivalent"`
}

// CompactVisReport summarizes a dry-run or applied historical pm_hg_vis compaction.
type CompactVisReport struct {
	DryRun              bool                      `json:"dry_run"`
	PruneLegacy         bool                      `json:"prune_legacy"`
	VacuumFull          bool                      `json:"vacuum_full"`
	SessionsScanned     int                       `json:"sessions_scanned"`
	SessionsSkipped     int                       `json:"sessions_skipped,omitempty"`
	SessionsCompactable int                       `json:"sessions_compactable"`
	SessionsCompacted   int                       `json:"sessions_compacted"`
	EdgesTotal          int                       `json:"edges_total"`
	EdgesCompacted      int                       `json:"edges_compacted"`
	OldVisRows          int64                     `json:"old_vis_rows"`
	NewSpecRows         int64                     `json:"new_spec_rows"`
	NewDeltaRows        int64                     `json:"new_delta_rows"`
	KeptExplicitRows    int64                     `json:"kept_explicit_rows"`
	ReclaimableVisRows  int64                     `json:"reclaimable_vis_rows"`
	PrunedVisRows       int64                     `json:"pruned_vis_rows"`
	ReductionPct        float64                   `json:"reduction_pct"`
	BeforeTotalBytes    int64                     `json:"before_total_bytes"`
	AfterTotalBytes     int64                     `json:"after_total_bytes"`
	VerifiedEquivalent  bool                      `json:"verified_equivalent"`
	Sessions            []CompactVisSessionReport `json:"sessions,omitempty"`
}

// RehydrateVisReport summarizes a verified rollback/rehydration of compact specs back into pm_hg_vis.
type RehydrateVisReport struct {
	Scope              string `json:"scope,omitempty"`
	SessionID          string `json:"session_id,omitempty"`
	SessionsProcessed  int    `json:"sessions_processed"`
	EdgesRehydrated    int    `json:"edges_rehydrated"`
	RowsInserted       int64  `json:"rows_inserted"`
	VerifiedEquivalent bool   `json:"verified_equivalent"`
}

func (s *Store) measureVisTablesBytes(ctx context.Context) (int64, error) {
	var total int64
	for _, tbl := range []string{"pm_hg_vis", "pm_hg_vis_specs", "pm_hg_vis_deltas"} {
		var exists bool
		if err := s.db.QueryRow(ctx, `SELECT to_regclass($1) IS NOT NULL`, tbl).Scan(&exists); err != nil {
			return 0, err
		}
		if !exists {
			continue
		}
		var sz int64
		if err := s.db.QueryRow(ctx, `SELECT pg_total_relation_size($1)`, tbl).Scan(&sz); err != nil {
			return 0, err
		}
		total += sz
	}
	return total, nil
}

type plannedCompactEdge struct {
	edgeID string
	spec   HyperedgeVisSpec
}

// planSessionVisCompaction computes an exact compact plan for a session's legacy pm_hg_vis rows
// and proves in memory that expanding the plan reproduces 100% of original Vis(e) sets identically.
func planSessionVisCompaction(
	edges []struct {
		id          string
		step        int
		branchState string
	},
	origVis map[string][]string,
	outByEdge map[string][]string,
	producerOf map[string]string,
	existingSpecs map[string]bool,
) (planned []plannedCompactEdge, keptExplicitRows int64, reclaimableRows int64, err error) {
	// Track materialized Vis sets for all earlier edges (exact).
	visSets := make(map[string]map[string]struct{}, len(edges))
	for _, e := range edges {
		orig := origVis[e.id]
		s := make(map[string]struct{}, len(orig))
		for _, a := range orig {
			s[a] = struct{}{}
		}
		visSets[e.id] = s
	}

	stepOf := make(map[string]int, len(edges))
	for _, e := range edges {
		stepOf[e.id] = e.step
	}

	recentByState := map[string][]string{}
	var recentAll []string

	planGraph := newVisGraph()
	for _, e := range edges {
		orig := origVis[e.id]
		if existingSpecs[e.id] {
			// Already compacted in a prior run; still counts as reclaimable if legacy rows linger.
			reclaimableRows += int64(len(orig))
			recentByState[e.branchState] = append(recentByState[e.branchState], e.id)
			recentAll = append(recentAll, e.id)
			continue
		}

		// Collect candidate base edges strictly preceding e.step.
		candSeen := map[string]bool{}
		var cands []string
		addCand := func(cid string) {
			if cid == "" || cid == e.id || candSeen[cid] {
				return
			}
			if stepOf[cid] >= e.step {
				return
			}
			candSeen[cid] = true
			cands = append(cands, cid)
		}

		// 1. Producer edges of the highest-step artifacts in orig (exact fork parent on branches!).
		bestProdStep := -1
		secondProdStep := -1
		bestProd, secondProd := "", ""
		for _, aid := range orig {
			prod := producerOf[aid]
			if prod == "" || prod == e.id {
				continue
			}
			ps := stepOf[prod]
			if ps >= e.step {
				continue
			}
			if ps > bestProdStep {
				if prod != bestProd {
					secondProdStep = bestProdStep
					secondProd = bestProd
				}
				bestProdStep = ps
				bestProd = prod
			} else if ps > secondProdStep && prod != bestProd {
				secondProdStep = ps
				secondProd = prod
			}
		}
		addCand(bestProd)
		addCand(secondProd)

		// 2. Last 3 edges of same branch_state and last 2 overall.
		stList := recentByState[e.branchState]
		for i := len(stList) - 1; i >= 0 && len(cands) < 6; i-- {
			addCand(stList[i])
		}
		for i := len(recentAll) - 1; i >= 0 && len(cands) < 8; i-- {
			addCand(recentAll[i])
		}

		bestCost := len(orig)
		var bestSpec *HyperedgeVisSpec
		if len(orig) > 1 {
			target := visSets[e.id]
			for _, cand := range cands {
				baseVis := origVis[cand]
				outs := outByEdge[cand]
				for _, includeOut := range []bool{true, false} {
					if includeOut && len(outs) == 0 {
						continue
					}
					baseSet := make(map[string]struct{}, len(baseVis)+len(outs))
					for _, v := range baseVis {
						baseSet[v] = struct{}{}
					}
					if includeOut {
						for _, o := range outs {
							baseSet[o] = struct{}{}
						}
					}
					var adds, dels []string
					for _, v := range orig {
						if _, ok := baseSet[v]; !ok {
							adds = append(adds, v)
						}
					}
					for v := range baseSet {
						if _, ok := target[v]; !ok {
							dels = append(dels, v)
						}
					}
					cost := 1 + len(adds) + len(dels)
					if cost < bestCost {
						sort.Strings(adds)
						sort.Strings(dels)
						bestCost = cost
						bestSpec = &HyperedgeVisSpec{
							BaseEdgeID:     cand,
							IncludeBaseOut: includeOut,
							Add:            adds,
							Del:            dels,
						}
						if bestCost == 1 {
							break
						}
					}
				}
				if bestCost == 1 {
					break
				}
			}
		}

		n := planGraph.ensure(e.id)
		if bestSpec != nil {
			n.hasSpec = true
			n.baseEdgeID = bestSpec.BaseEdgeID
			n.includeBaseOut = bestSpec.IncludeBaseOut
			n.adds = bestSpec.Add
			n.dels = bestSpec.Del
			if bestSpec.IncludeBaseOut {
				planGraph.baseOut[bestSpec.BaseEdgeID] = outByEdge[bestSpec.BaseEdgeID]
			}
			planned = append(planned, plannedCompactEdge{edgeID: e.id, spec: *bestSpec})
			reclaimableRows += int64(len(orig))
		} else {
			n.explicit = append([]string(nil), orig...)
			keptExplicitRows += int64(len(orig))
		}

		recentByState[e.branchState] = append(recentByState[e.branchState], e.id)
		recentAll = append(recentAll, e.id)
	}

	// Prove 100% exact equivalence in memory for every edge not already externally compacted.
	// For sessions with pre-existing specs, fill their exact Vis into planGraph as explicit base.
	for _, e := range edges {
		if existingSpecs[e.id] {
			n := planGraph.ensure(e.id)
			n.hasSpec = false
			n.explicit = append([]string(nil), origVis[e.id]...)
		}
	}
	memo := make(map[string]map[string]struct{}, len(edges))
	visiting := map[string]bool{}
	for _, e := range edges {
		if existingSpecs[e.id] {
			continue
		}
		gotSet, rErr := planGraph.resolveSet(e.id, memo, visiting)
		if rErr != nil {
			return nil, 0, 0, fmt.Errorf("verify plan %s: %w", e.id, rErr)
		}
		got := make([]string, 0, len(gotSet))
		for a := range gotSet {
			got = append(got, a)
		}
		sort.Strings(got)
		want := origVis[e.id]
		if len(got) == 0 && len(want) == 0 {
			continue
		}
		if !reflect.DeepEqual(got, want) {
			return nil, 0, 0, fmt.Errorf("compaction equivalence proof failed for edge %s: got %d items, want %d items", e.id, len(got), len(want))
		}
	}
	return planned, keptExplicitRows, reclaimableRows, nil
}

// CompactHistoricalVis analyzes and optionally migrates historical pm_hg_vis rows to compact
// pm_hg_vis_specs + pm_hg_vis_deltas storage with full per-session equivalence proofs.
//
// Safe operational lifecycle:
//   - DryRun=true: read-only analysis & in-memory equivalence proof (works even before schema upgrade!).
//   - DryRun=false, PruneLegacy=false: append-only online backfill of pm_hg_vis_specs + pm_hg_vis_deltas
//     with in-transaction DB read equivalence verification; zero rows deleted from pm_hg_vis.
//   - DryRun=false, PruneLegacy=true: after verifying 100% equivalence, deletes ONLY verified compacted
//     edge rows from pm_hg_vis inside a single transaction (atomically toggling pm_hg_vis_immutable),
//     re-verifies post-delete equivalence before commit, and optionally runs VACUUM FULL pm_hg_vis.
func (s *Store) CompactHistoricalVis(ctx context.Context, opts CompactVisOptions) (CompactVisReport, error) {
	if opts.MinVisRows <= 0 {
		opts.MinVisRows = 2
	}
	rep := CompactVisReport{
		DryRun:             opts.DryRun,
		PruneLegacy:        opts.PruneLegacy,
		VacuumFull:         opts.VacuumFull,
		VerifiedEquivalent: true,
	}

	var err error
	rep.BeforeTotalBytes, err = s.measureVisTablesBytes(ctx)
	if err != nil {
		return rep, err
	}

	if !opts.DryRun {
		if err := s.UpgradeVisCompactSchema(ctx); err != nil {
			return rep, fmt.Errorf("pgstore: upgrade compact vis schema: %w", err)
		}
	}

	var hasCompactSpecs bool
	if err := s.db.QueryRow(ctx, `SELECT to_regclass('pm_hg_vis_specs') IS NOT NULL`).Scan(&hasCompactSpecs); err != nil {
		return rep, err
	}

	type sessTarget struct {
		scope     string
		sessionID string
	}
	var (
		sRows pgx.Rows
	)
	if hasCompactSpecs {
		sRows, err = s.db.Query(ctx, `
			SELECT v.scope, v.session_id
			FROM pm_hg_vis v
			LEFT JOIN pm_hg_vis_specs s
			  ON s.scope = v.scope AND s.session_id = v.session_id AND s.edge_id = v.edge_id
			WHERE ($1 = '' OR v.scope = $1)
			  AND ($2 = '' OR v.session_id = $2)
			GROUP BY v.scope, v.session_id
			HAVING ($4 AND COUNT(*) FILTER (WHERE s.edge_id IS NOT NULL) > 0)
			    OR COUNT(*) FILTER (WHERE s.edge_id IS NULL) >= $3
			ORDER BY (CASE WHEN $4 THEN COUNT(*) ELSE COUNT(*) FILTER (WHERE s.edge_id IS NULL) END) DESC,
			         v.scope ASC, v.session_id ASC`,
			opts.Scope, opts.SessionID, opts.MinVisRows, opts.PruneLegacy)
	} else {
		sRows, err = s.db.Query(ctx, `
			SELECT scope, session_id
			FROM pm_hg_vis
			WHERE ($1 = '' OR scope = $1)
			  AND ($2 = '' OR session_id = $2)
			GROUP BY scope, session_id
			HAVING COUNT(*) >= $3
			ORDER BY COUNT(*) DESC, scope ASC, session_id ASC`,
			opts.Scope, opts.SessionID, opts.MinVisRows)
	}
	if err != nil {
		return rep, err
	}
	var targets []sessTarget
	for sRows.Next() {
		var t sessTarget
		if err := sRows.Scan(&t.scope, &t.sessionID); err != nil {
			sRows.Close()
			return rep, err
		}
		targets = append(targets, t)
	}
	sRows.Close()
	if err := sRows.Err(); err != nil {
		return rep, err
	}

	actionableCount := 0
	for _, tgt := range targets {
		rep.SessionsScanned++
		sr, err := s.compactOneHistoricalSession(ctx, tgt.scope, tgt.sessionID, opts)
		if err != nil {
			rep.VerifiedEquivalent = false
			return rep, fmt.Errorf("compact session %s/%s: %w", tgt.scope, tgt.sessionID, err)
		}
		if !sr.VerifiedEquivalent {
			rep.VerifiedEquivalent = false
		}

		hasCompactWork := sr.EdgesCompacted > 0
		hasPruneWork := opts.PruneLegacy && (sr.PrunedVisRows > 0 || (opts.DryRun && sr.ReclaimableVisRows > 0))
		actionable := hasCompactWork || hasPruneWork

		// Skip uncompactable / already-processed sessions without consuming MaxSessions so
		// batched runs always make forward progress across remaining compactable sessions.
		if !actionable && opts.SessionID == "" {
			rep.SessionsSkipped++
			continue
		}

		rep.Sessions = append(rep.Sessions, sr)
		rep.EdgesTotal += sr.EdgesTotal
		rep.EdgesCompacted += sr.EdgesCompacted
		rep.OldVisRows += sr.OldVisRows
		rep.NewSpecRows += sr.NewSpecRows
		rep.NewDeltaRows += sr.NewDeltaRows
		rep.KeptExplicitRows += sr.KeptExplicitRows
		rep.ReclaimableVisRows += sr.ReclaimableVisRows
		rep.PrunedVisRows += sr.PrunedVisRows
		if actionable {
			rep.SessionsCompactable++
			if !opts.DryRun {
				rep.SessionsCompacted++
			}
			actionableCount++
			if opts.MaxSessions > 0 && actionableCount >= opts.MaxSessions {
				break
			}
		}
	}

	if !opts.DryRun && opts.PruneLegacy && opts.VacuumFull && rep.PrunedVisRows > 0 {
		if _, err := s.db.Exec(ctx, `VACUUM FULL pm_hg_vis`); err != nil {
			return rep, fmt.Errorf("pgstore: VACUUM FULL pm_hg_vis: %w", err)
		}
	}

	rep.AfterTotalBytes, err = s.measureVisTablesBytes(ctx)
	if err != nil {
		return rep, err
	}

	if rep.OldVisRows > 0 {
		newTotal := rep.NewSpecRows + rep.NewDeltaRows + rep.KeptExplicitRows
		rep.ReductionPct = (1.0 - float64(newTotal)/float64(rep.OldVisRows)) * 100.0
	}
	return rep, nil
}

func (s *Store) compactOneHistoricalSession(ctx context.Context, scope, session string, opts CompactVisOptions) (CompactVisSessionReport, error) {
	sr := CompactVisSessionReport{
		Scope:     scope,
		SessionID: session,
	}

	txOpts := pgx.TxOptions{IsoLevel: pgx.RepeatableRead}
	if opts.DryRun {
		txOpts.AccessMode = pgx.ReadOnly
	}
	tx, err := s.db.BeginTx(ctx, txOpts)
	if err != nil {
		return sr, err
	}
	defer tx.Rollback(ctx)

	type edgeRow struct {
		id          string
		step        int
		branchState string
	}
	var edges []struct {
		id          string
		step        int
		branchState string
	}
	eRows, err := tx.Query(ctx, `SELECT edge_id, step_idx, branch_state FROM pm_hg_hyperedges
		WHERE scope = $1 AND session_id = $2 ORDER BY step_idx ASC, edge_id ASC`, scope, session)
	if err != nil {
		return sr, err
	}
	for eRows.Next() {
		var er edgeRow
		if err := eRows.Scan(&er.id, &er.step, &er.branchState); err != nil {
			eRows.Close()
			return sr, err
		}
		edges = append(edges, struct {
			id          string
			step        int
			branchState string
		}{id: er.id, step: er.step, branchState: er.branchState})
	}
	eRows.Close()
	if err := eRows.Err(); err != nil {
		return sr, err
	}
	sr.EdgesTotal = len(edges)
	if len(edges) == 0 {
		sr.VerifiedEquivalent = true
		return sr, nil
	}

	outByEdge := map[string][]string{}
	producerOf := map[string]string{}
	oRows, err := tx.Query(ctx, `SELECT edge_id, artifact_id FROM pm_hg_out
		WHERE scope = $1 AND session_id = $2 ORDER BY edge_id, artifact_id`, scope, session)
	if err != nil {
		return sr, err
	}
	for oRows.Next() {
		var eid, aid string
		if err := oRows.Scan(&eid, &aid); err != nil {
			oRows.Close()
			return sr, err
		}
		outByEdge[eid] = append(outByEdge[eid], aid)
		producerOf[aid] = eid
	}
	oRows.Close()
	if err := oRows.Err(); err != nil {
		return sr, err
	}

	fRows, err := tx.Query(ctx, `SELECT call_id, return_id FROM pm_hg_fn_edges
		WHERE scope = $1 AND session_id = $2`, scope, session)
	if err != nil {
		return sr, err
	}
	for fRows.Next() {
		var cid, rid string
		if err := fRows.Scan(&cid, &rid); err != nil {
			fRows.Close()
			return sr, err
		}
		if prod, ok := producerOf[cid]; ok {
			producerOf[rid] = prod
		}
	}
	fRows.Close()
	if err := fRows.Err(); err != nil {
		return sr, err
	}

	origVis := map[string][]string{}
	legacyRowCountByEdge := map[string]int{}
	vRows, err := tx.Query(ctx, `SELECT edge_id, artifact_id FROM pm_hg_vis
		WHERE scope = $1 AND session_id = $2 ORDER BY edge_id, artifact_id`, scope, session)
	if err != nil {
		return sr, err
	}
	for vRows.Next() {
		var eid, aid string
		if err := vRows.Scan(&eid, &aid); err != nil {
			vRows.Close()
			return sr, err
		}
		origVis[eid] = append(origVis[eid], aid)
		legacyRowCountByEdge[eid]++
		sr.OldVisRows++
	}
	vRows.Close()
	if err := vRows.Err(); err != nil {
		return sr, err
	}

	existingSpecs := map[string]bool{}
	hasCompact, err := hasCompactVisTablesTx(ctx, tx)
	if err != nil {
		return sr, err
	}
	if hasCompact {
		spRows, err := tx.Query(ctx, `SELECT edge_id FROM pm_hg_vis_specs WHERE scope = $1 AND session_id = $2`, scope, session)
		if err != nil {
			return sr, err
		}
		var existingSpecIDs []string
		for spRows.Next() {
			var eid string
			if err := spRows.Scan(&eid); err != nil {
				spRows.Close()
				return sr, err
			}
			existingSpecs[eid] = true
			existingSpecIDs = append(existingSpecIDs, eid)
		}
		spRows.Close()
		if err := spRows.Err(); err != nil {
			return sr, err
		}
		if len(existingSpecIDs) > 0 {
			// Ensure pre-existing compacted edges whose legacy pm_hg_vis rows were already pruned
			// still carry their exact effective Vis(e) during planning for any remaining legacy edges.
			effExisting, err := loadHyperedgeVisTx(ctx, tx, scope, session, existingSpecIDs)
			if err != nil {
				return sr, err
			}
			for _, eid := range existingSpecIDs {
				if len(origVis[eid]) == 0 && len(effExisting[eid]) > 0 {
					origVis[eid] = effExisting[eid]
				}
			}
		}
	}

	planned, keptExplicit, reclaimable, err := planSessionVisCompaction(edges, origVis, outByEdge, producerOf, existingSpecs)
	if err != nil {
		return sr, err
	}

	sr.EdgesCompacted = len(planned)
	sr.NewSpecRows = int64(len(planned))
	for _, p := range planned {
		sr.NewDeltaRows += int64(len(p.spec.Add) + len(p.spec.Del))
	}
	sr.KeptExplicitRows = keptExplicit
	// ReclaimableVisRows counts ONLY actual remaining rows in pm_hg_vis belonging to compacted edges.
	var actualReclaimable int64
	for _, p := range planned {
		actualReclaimable += int64(legacyRowCountByEdge[p.edgeID])
	}
	for eid := range existingSpecs {
		actualReclaimable += int64(legacyRowCountByEdge[eid])
	}
	sr.ReclaimableVisRows = actualReclaimable
	_ = reclaimable
	sr.VerifiedEquivalent = true

	if opts.DryRun {
		return sr, nil
	}

	// Phase 1: append-only insert of compact specs and deltas.
	if len(planned) > 0 {
		specEdges := make([]string, len(planned))
		specBases := make([]string, len(planned))
		specIncOut := make([]bool, len(planned))
		var deltaEdges, deltaArts, deltaOps []string
		for i, p := range planned {
			specEdges[i] = p.edgeID
			specBases[i] = p.spec.BaseEdgeID
			specIncOut[i] = p.spec.IncludeBaseOut
			for _, a := range p.spec.Add {
				deltaEdges = append(deltaEdges, p.edgeID)
				deltaArts = append(deltaArts, a)
				deltaOps = append(deltaOps, "add")
			}
			for _, d := range p.spec.Del {
				deltaEdges = append(deltaEdges, p.edgeID)
				deltaArts = append(deltaArts, d)
				deltaOps = append(deltaOps, "del")
			}
		}
		if _, err := tx.Exec(ctx, `
			INSERT INTO pm_hg_vis_specs (scope, session_id, edge_id, base_edge_id, include_base_out)
			SELECT $1, $2, e, b, inc
			FROM unnest($3::text[], $4::text[], $5::boolean[]) AS t(e, b, inc)
			ON CONFLICT (scope, session_id, edge_id) DO NOTHING`,
			scope, session, specEdges, specBases, specIncOut); err != nil {
			return sr, fmt.Errorf("insert pm_hg_vis_specs: %w", err)
		}
		if len(deltaEdges) > 0 {
			if _, err := tx.Exec(ctx, `
				INSERT INTO pm_hg_vis_deltas (scope, session_id, edge_id, artifact_id, op)
				SELECT $1, $2, e, a, op
				FROM unnest($3::text[], $4::text[], $5::text[]) AS t(e, a, op)
				ON CONFLICT (scope, session_id, edge_id, artifact_id) DO NOTHING`,
				scope, session, deltaEdges, deltaArts, deltaOps); err != nil {
				return sr, fmt.Errorf("insert pm_hg_vis_deltas: %w", err)
			}
		}
	}

	// Verify DB-level read equivalence BEFORE any pruning.
	allEdgeIDs := make([]string, len(edges))
	for i, e := range edges {
		allEdgeIDs[i] = e.id
	}
	verifyDB := func(stage string) error {
		gotMap, err := loadHyperedgeVisTx(ctx, tx, scope, session, allEdgeIDs)
		if err != nil {
			return fmt.Errorf("%s loadHyperedgeVisTx: %w", stage, err)
		}
		for _, eid := range allEdgeIDs {
			want := origVis[eid]
			got := gotMap[eid]
			// For edges that were already compacted in an earlier run with 0 remaining pm_hg_vis rows,
			// origVis[eid] is empty because legacy rows were already pruned.
			if existingSpecs[eid] && len(want) == 0 {
				continue
			}
			if len(got) == 0 && len(want) == 0 {
				continue
			}
			if !reflect.DeepEqual(got, want) {
				return fmt.Errorf("%s DB equivalence mismatch on edge %s: got %d items, want %d items", stage, eid, len(got), len(want))
			}
		}
		return nil
	}
	if err := verifyDB("post-backfill"); err != nil {
		sr.VerifiedEquivalent = false
		return sr, err
	}

	// Phase 2: optional verified prune of redundant pm_hg_vis rows for compacted edges only.
	if opts.PruneLegacy {
		var pruneEdges []string
		for _, p := range planned {
			if legacyRowCountByEdge[p.edgeID] > 0 {
				pruneEdges = append(pruneEdges, p.edgeID)
			}
		}
		for eid := range existingSpecs {
			if legacyRowCountByEdge[eid] > 0 {
				pruneEdges = append(pruneEdges, eid)
			}
		}
		if len(pruneEdges) > 0 {
			if _, err := tx.Exec(ctx, `ALTER TABLE pm_hg_vis DISABLE TRIGGER pm_hg_vis_immutable`); err != nil {
				return sr, fmt.Errorf("disable pm_hg_vis_immutable: %w", err)
			}
			tag, delErr := tx.Exec(ctx, `DELETE FROM pm_hg_vis WHERE scope = $1 AND session_id = $2 AND edge_id = ANY($3)`,
				scope, session, pruneEdges)
			_, enErr := tx.Exec(ctx, `ALTER TABLE pm_hg_vis ENABLE TRIGGER pm_hg_vis_immutable`)
			if delErr != nil {
				return sr, fmt.Errorf("prune pm_hg_vis: %w", delErr)
			}
			if enErr != nil {
				return sr, fmt.Errorf("re-enable pm_hg_vis_immutable: %w", enErr)
			}
			sr.PrunedVisRows = tag.RowsAffected()

			if err := verifyDB("post-prune"); err != nil {
				sr.VerifiedEquivalent = false
				return sr, err
			}
		}
	}

	if err := tx.Commit(ctx); err != nil {
		return sr, err
	}
	return sr, nil
}

// SwapVisTableReport summarizes an atomic table-swap rewrite of pm_hg_vis that avoids
// multi-hundred-GiB DELETE WAL amplification on large historical databases.
type SwapVisTableReport struct {
	OldVisRows       int64  `json:"old_vis_rows"`
	KeptExplicitRows int64  `json:"kept_explicit_rows"`
	CompactedEdges   int64  `json:"compacted_edges"`
	BackupTable      string `json:"backup_table,omitempty"`
	BackupDropped    bool   `json:"backup_dropped"`
	BeforeVisBytes   int64  `json:"before_vis_bytes"`
	AfterVisBytes    int64  `json:"after_vis_bytes"`
	Verified         bool   `json:"verified"`
}

// SwapCompactedVisTable atomically replaces pm_hg_vis with a freshly built table containing ONLY
// rows whose (scope, session_id, edge_id) do NOT have a verified compact entry in pm_hg_vis_specs.
// This avoids generating massive DELETE WAL on multi-hundred-GiB tables.
//
// Prerequisites:
//   - Run CompactHistoricalVis(DryRun=false, PruneLegacy=false) first so pm_hg_vis_specs and
//     pm_hg_vis_deltas are populated and verified for all target sessions.
//   - Run during a maintenance window with writers paused (takes ACCESS EXCLUSIVE lock on pm_hg_vis).
//
// When dropBackup is false, the original table is preserved as pm_hg_vis_legacy_backup so
// RestoreSwappedVisBackup can restore it instantaneously if needed.
func (s *Store) SwapCompactedVisTable(ctx context.Context, dropBackup bool) (SwapVisTableReport, error) {
	rep := SwapVisTableReport{}
	if err := s.UpgradeVisCompactSchema(ctx); err != nil {
		return rep, err
	}
	if err := s.db.QueryRow(ctx, `SELECT pg_total_relation_size('pm_hg_vis')`).Scan(&rep.BeforeVisBytes); err != nil {
		return rep, err
	}

	tx, err := s.db.Begin(ctx)
	if err != nil {
		return rep, err
	}
	defer tx.Rollback(ctx)

	var backupExists bool
	if err := tx.QueryRow(ctx, `SELECT to_regclass('pm_hg_vis_legacy_backup') IS NOT NULL`).Scan(&backupExists); err != nil {
		return rep, err
	}
	if backupExists {
		return rep, fmt.Errorf("pgstore: pm_hg_vis_legacy_backup already exists; verify and drop or restore it before swapping again")
	}

	if _, err := tx.Exec(ctx, `LOCK TABLE pm_hg_vis IN ACCESS EXCLUSIVE MODE`); err != nil {
		return rep, err
	}
	if err := tx.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_vis`).Scan(&rep.OldVisRows); err != nil {
		return rep, err
	}
	if err := tx.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_vis_specs`).Scan(&rep.CompactedEdges); err != nil {
		return rep, err
	}
	if rep.CompactedEdges == 0 {
		return rep, fmt.Errorf("pgstore: pm_hg_vis_specs is empty; run backfill compaction before table swap")
	}

	// Verify every session that has BOTH pm_hg_vis rows and pm_hg_vis_specs rows resolves identically
	// before performing the atomic table swap.
	type sk struct{ scope, sess string }
	var checkSessions []sk
	sRows, err := tx.Query(ctx, `
		SELECT DISTINCT s.scope, s.session_id
		FROM pm_hg_vis_specs s
		WHERE EXISTS (
			SELECT 1 FROM pm_hg_vis v
			WHERE v.scope = s.scope AND v.session_id = s.session_id AND v.edge_id = s.edge_id
		)
		ORDER BY s.scope, s.session_id`)
	if err != nil {
		return rep, err
	}
	for sRows.Next() {
		var item sk
		if err := sRows.Scan(&item.scope, &item.sess); err != nil {
			sRows.Close()
			return rep, err
		}
		checkSessions = append(checkSessions, item)
	}
	sRows.Close()
	if err := sRows.Err(); err != nil {
		return rep, err
	}

	for _, item := range checkSessions {
		var specEdges []string
		eRows, err := tx.Query(ctx, `SELECT edge_id FROM pm_hg_vis_specs WHERE scope=$1 AND session_id=$2 ORDER BY edge_id`,
			item.scope, item.sess)
		if err != nil {
			return rep, err
		}
		for eRows.Next() {
			var eid string
			if err := eRows.Scan(&eid); err != nil {
				eRows.Close()
				return rep, err
			}
			specEdges = append(specEdges, eid)
		}
		eRows.Close()
		if err := eRows.Err(); err != nil {
			return rep, err
		}

		compactVis, err := loadHyperedgeVisTx(ctx, tx, item.scope, item.sess, specEdges)
		if err != nil {
			return rep, fmt.Errorf("verify swap session %s/%s: %w", item.scope, item.sess, err)
		}
		legacyVis := make(map[string][]string, len(specEdges))
		vRows, err := tx.Query(ctx, `SELECT edge_id, artifact_id FROM pm_hg_vis
			WHERE scope=$1 AND session_id=$2 AND edge_id = ANY($3)
			ORDER BY edge_id, artifact_id`, item.scope, item.sess, specEdges)
		if err != nil {
			return rep, err
		}
		for vRows.Next() {
			var eid, aid string
			if err := vRows.Scan(&eid, &aid); err != nil {
				vRows.Close()
				return rep, err
			}
			legacyVis[eid] = append(legacyVis[eid], aid)
		}
		vRows.Close()
		if err := vRows.Err(); err != nil {
			return rep, err
		}
		for _, eid := range specEdges {
			if len(legacyVis[eid]) == 0 {
				continue // already pruned in an earlier step
			}
			if !reflect.DeepEqual(compactVis[eid], legacyVis[eid]) {
				return rep, fmt.Errorf("swap pre-flight mismatch on %s/%s edge %s: compact=%d legacy=%d",
					item.scope, item.sess, eid, len(compactVis[eid]), len(legacyVis[eid]))
			}
		}
	}

	// Build compact replacement table holding ONLY uncompacted fallback rows.
	if _, err := tx.Exec(ctx, `
		CREATE TABLE pm_hg_vis_swap_new (
			scope       text NOT NULL,
			session_id  text NOT NULL,
			edge_id     text NOT NULL,
			artifact_id text NOT NULL,
			PRIMARY KEY (scope, session_id, edge_id, artifact_id),
			FOREIGN KEY (scope, session_id, edge_id) REFERENCES pm_hg_hyperedges (scope, session_id, edge_id),
			FOREIGN KEY (scope, session_id, artifact_id) REFERENCES pm_hg_artifacts (scope, session_id, artifact_id)
		)`); err != nil {
		return rep, fmt.Errorf("create pm_hg_vis_swap_new: %w", err)
	}
	if _, err := tx.Exec(ctx, `
		INSERT INTO pm_hg_vis_swap_new (scope, session_id, edge_id, artifact_id)
		SELECT v.scope, v.session_id, v.edge_id, v.artifact_id
		FROM pm_hg_vis v
		WHERE NOT EXISTS (
			SELECT 1 FROM pm_hg_vis_specs s
			WHERE s.scope = v.scope AND s.session_id = v.session_id AND s.edge_id = v.edge_id
		)`); err != nil {
		return rep, fmt.Errorf("populate pm_hg_vis_swap_new: %w", err)
	}
	if err := tx.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_vis_swap_new`).Scan(&rep.KeptExplicitRows); err != nil {
		return rep, err
	}

	// Atomic rename + constraint rename + trigger attach + view/function refresh so OIDs bind to new pm_hg_vis!
	swapDDL := `
		ALTER TABLE pm_hg_vis RENAME TO pm_hg_vis_legacy_backup;
		ALTER TABLE pm_hg_vis_legacy_backup RENAME CONSTRAINT pm_hg_vis_pkey TO pm_hg_vis_legacy_backup_pkey;
		ALTER TABLE pm_hg_vis_swap_new RENAME TO pm_hg_vis;
		ALTER TABLE pm_hg_vis RENAME CONSTRAINT pm_hg_vis_swap_new_pkey TO pm_hg_vis_pkey;
		CREATE TRIGGER pm_hg_vis_immutable
			BEFORE UPDATE OR DELETE ON pm_hg_vis
			FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
	`
	if _, err := tx.Exec(ctx, swapDDL); err != nil {
		return rep, fmt.Errorf("swap pm_hg_vis tables: %w", err)
	}
	// Re-bind pm_hg_edge_vis() and pm_hg_vis_effective to the new pm_hg_vis OID!
	if _, err := tx.Exec(ctx, VisCompactUpgradeSQL); err != nil {
		return rep, fmt.Errorf("refresh views/functions after swap: %w", err)
	}

	if dropBackup {
		if _, err := tx.Exec(ctx, `DROP TABLE pm_hg_vis_legacy_backup`); err != nil {
			return rep, fmt.Errorf("drop pm_hg_vis_legacy_backup: %w", err)
		}
		rep.BackupDropped = true
	} else {
		rep.BackupTable = "pm_hg_vis_legacy_backup"
	}

	if err := tx.Commit(ctx); err != nil {
		return rep, err
	}
	if err := s.db.QueryRow(ctx, `SELECT pg_total_relation_size('pm_hg_vis')`).Scan(&rep.AfterVisBytes); err != nil {
		return rep, err
	}
	rep.Verified = true
	return rep, nil
}

// RestoreSwappedVisBackup atomically merges any post-swap explicit pm_hg_vis rows into
// pm_hg_vis_legacy_backup under ACCESS EXCLUSIVE locks, verifies zero rows are lost, and
// swaps pm_hg_vis_legacy_backup back into pm_hg_vis (undoing SwapCompactedVisTable safely).
func (s *Store) RestoreSwappedVisBackup(ctx context.Context) error {
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)

	var backupExists bool
	if err := tx.QueryRow(ctx, `SELECT to_regclass('pm_hg_vis_legacy_backup') IS NOT NULL`).Scan(&backupExists); err != nil {
		return err
	}
	if !backupExists {
		return fmt.Errorf("pgstore: pm_hg_vis_legacy_backup does not exist")
	}
	if _, err := tx.Exec(ctx, `LOCK TABLE pm_hg_vis, pm_hg_vis_legacy_backup IN ACCESS EXCLUSIVE MODE`); err != nil {
		return err
	}

	// Preserve any explicit visibility rows written into pm_hg_vis AFTER the swap!
	if _, err := tx.Exec(ctx, `
		INSERT INTO pm_hg_vis_legacy_backup (scope, session_id, edge_id, artifact_id)
		SELECT scope, session_id, edge_id, artifact_id
		FROM pm_hg_vis
		ON CONFLICT (scope, session_id, edge_id, artifact_id) DO NOTHING`); err != nil {
		return fmt.Errorf("pgstore: merge post-swap pm_hg_vis rows into backup: %w", err)
	}
	var missingPostSwap bool
	if err := tx.QueryRow(ctx, `
		SELECT EXISTS (
			SELECT 1 FROM pm_hg_vis v
			WHERE NOT EXISTS (
				SELECT 1 FROM pm_hg_vis_legacy_backup b
				WHERE b.scope = v.scope AND b.session_id = v.session_id
				  AND b.edge_id = v.edge_id AND b.artifact_id = v.artifact_id
			)
		)`).Scan(&missingPostSwap); err != nil {
		return err
	}
	if missingPostSwap {
		return fmt.Errorf("pgstore: post-swap pm_hg_vis rows failed to merge into backup; aborting restore")
	}

	restoreDDL := `
		DROP TABLE pm_hg_vis;
		ALTER TABLE pm_hg_vis_legacy_backup RENAME TO pm_hg_vis;
		ALTER TABLE pm_hg_vis RENAME CONSTRAINT pm_hg_vis_legacy_backup_pkey TO pm_hg_vis_pkey;
		DO $$
		BEGIN
			IF NOT EXISTS (
				SELECT 1 FROM pg_trigger
				WHERE tgname = 'pm_hg_vis_immutable'
				  AND tgrelid = 'pm_hg_vis'::regclass
			) THEN
				CREATE TRIGGER pm_hg_vis_immutable
					BEFORE UPDATE OR DELETE ON pm_hg_vis
					FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
			END IF;
		END $$;
	`
	if _, err := tx.Exec(ctx, restoreDDL); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, VisCompactUpgradeSQL); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

// RehydrateHistoricalVis expands compact pm_hg_vis_specs + pm_hg_vis_deltas rows back into
// explicit pm_hg_vis rows (idempotently with ON CONFLICT DO NOTHING) and verifies 100% parity
// between pm_hg_vis and effective visibility. This provides a non-destructive rollback path
// before downgrading to an older binary that reads pm_hg_vis directly.
func (s *Store) RehydrateHistoricalVis(ctx context.Context, scope, sessionID string) (RehydrateVisReport, error) {
	rep := RehydrateVisReport{
		Scope:              scope,
		SessionID:          sessionID,
		VerifiedEquivalent: true,
	}
	var hasCompact bool
	if err := s.db.QueryRow(ctx, `SELECT to_regclass('pm_hg_vis_specs') IS NOT NULL`).Scan(&hasCompact); err != nil {
		return rep, err
	}
	if !hasCompact {
		return rep, nil
	}

	type sessKey struct{ scope, session string }
	rows, err := s.db.Query(ctx, `
		SELECT DISTINCT scope, session_id
		FROM pm_hg_vis_specs
		WHERE ($1 = '' OR scope = $1)
		  AND ($2 = '' OR session_id = $2)
		ORDER BY scope, session_id`, scope, sessionID)
	if err != nil {
		return rep, err
	}
	var sessions []sessKey
	for rows.Next() {
		var sk sessKey
		if err := rows.Scan(&sk.scope, &sk.session); err != nil {
			rows.Close()
			return rep, err
		}
		sessions = append(sessions, sk)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return rep, err
	}

	for _, sk := range sessions {
		tx, err := s.db.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.RepeatableRead})
		if err != nil {
			return rep, err
		}
		var edgeIDs []string
		eRows, err := tx.Query(ctx, `SELECT edge_id FROM pm_hg_vis_specs WHERE scope = $1 AND session_id = $2 ORDER BY edge_id`,
			sk.scope, sk.session)
		if err != nil {
			tx.Rollback(ctx)
			return rep, err
		}
		for eRows.Next() {
			var eid string
			if err := eRows.Scan(&eid); err != nil {
				eRows.Close()
				tx.Rollback(ctx)
				return rep, err
			}
			edgeIDs = append(edgeIDs, eid)
		}
		eRows.Close()
		if err := eRows.Err(); err != nil {
			tx.Rollback(ctx)
			return rep, err
		}

		visMap, err := loadHyperedgeVisTx(ctx, tx, sk.scope, sk.session, edgeIDs)
		if err != nil {
			tx.Rollback(ctx)
			return rep, err
		}

		var insEdges, insArts []string
		for _, eid := range edgeIDs {
			for _, aid := range visMap[eid] {
				insEdges = append(insEdges, eid)
				insArts = append(insArts, aid)
			}
		}
		if len(insEdges) > 0 {
			tag, err := tx.Exec(ctx, `
				INSERT INTO pm_hg_vis (scope, session_id, edge_id, artifact_id)
				SELECT $1, $2, e, a
				FROM unnest($3::text[], $4::text[]) AS t(e, a)
				ON CONFLICT (scope, session_id, edge_id, artifact_id) DO NOTHING`,
				sk.scope, sk.session, insEdges, insArts)
			if err != nil {
				tx.Rollback(ctx)
				return rep, fmt.Errorf("rehydrate %s/%s: %w", sk.scope, sk.session, err)
			}
			rep.RowsInserted += tag.RowsAffected()
		}

		// Verify pm_hg_vis now matches effective Vis 100% for every rehydrated edge.
		gotMap := make(map[string][]string, len(edgeIDs))
		vRows, err := tx.Query(ctx, `SELECT edge_id, artifact_id FROM pm_hg_vis
			WHERE scope = $1 AND session_id = $2 AND edge_id = ANY($3)
			ORDER BY edge_id, artifact_id`, sk.scope, sk.session, edgeIDs)
		if err != nil {
			tx.Rollback(ctx)
			return rep, err
		}
		for vRows.Next() {
			var eid, aid string
			if err := vRows.Scan(&eid, &aid); err != nil {
				vRows.Close()
				tx.Rollback(ctx)
				return rep, err
			}
			gotMap[eid] = append(gotMap[eid], aid)
		}
		vRows.Close()
		if err := vRows.Err(); err != nil {
			tx.Rollback(ctx)
			return rep, err
		}
		for _, eid := range edgeIDs {
			if len(gotMap[eid]) == 0 && len(visMap[eid]) == 0 {
				continue
			}
			if !reflect.DeepEqual(gotMap[eid], visMap[eid]) {
				tx.Rollback(ctx)
				rep.VerifiedEquivalent = false
				return rep, fmt.Errorf("rehydrate verification mismatch on %s/%s edge %s: pm_hg_vis=%d effective=%d",
					sk.scope, sk.session, eid, len(gotMap[eid]), len(visMap[eid]))
			}
		}

		if err := tx.Commit(ctx); err != nil {
			return rep, err
		}
		rep.SessionsProcessed++
		rep.EdgesRehydrated += len(edgeIDs)
	}

	return rep, nil
}
