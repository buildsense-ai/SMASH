package pgstore

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/jackc/pgx/v5"
)

// ContrastResult holds the provenance-verified, sibling-isolated symmetric
// difference between two execution-hyperedge ancestries inside one snapshot.
type ContrastResult struct {
	OnlyInSucceeded  []HGArtifact `json:"only_in_succeeded"`
	OnlyInFailed     []HGArtifact `json:"only_in_failed"`
	Shared           []HGArtifact `json:"shared"`
	UnionProjections []string     `json:"union_projections"`
}

// ContrastBacktrace traces both succeededOutID and failedOutID backward across
// Vis(m) -> Out(m), FnEdges, and SHA-256 compaction checkpoints inside one
// read-only REPEATABLE READ snapshot. Parallel siblings co-emitted in the same
// invocation batch and W^up_T-tainted projections (GateEntryAware) are excluded
// before partitioning ancestors into OnlyInSucceeded, OnlyInFailed, and Shared.
func (s *Store) ContrastBacktrace(ctx context.Context, scope, session, succeededOutID, failedOutID string, byteBudget int) (ContrastResult, error) {
	if err := checkScope(scope); err != nil {
		return ContrastResult{}, err
	}
	if session == "" || succeededOutID == "" || failedOutID == "" {
		return ContrastResult{}, errors.New("pgstore: ContrastBacktrace requires non-empty session and output artifact ids")
	}
	if byteBudget <= 0 {
		byteBudget = 4096
	}

	var out ContrastResult
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		lim := DefaultGateLimits()
		candCount := 0
		memo := map[Anchor]bool{}
		extraGate := func(a HGArtifact) (bool, error) {
			candCount++
			if candCount > lim.MaxCandidates {
				return false, fmt.Errorf("%w: %d candidates", ErrGateCap, candCount)
			}
			return projectionAdmitted(ctx, tx, scope, a.ProjectionID, GateEntryAware, lim, memo)
		}

		btOK, err := backtraceTx(ctx, tx, scope, session, succeededOutID, byteBudget, extraGate)
		if err != nil {
			return err
		}
		btFail, err := backtraceTx(ctx, tx, scope, session, failedOutID, byteBudget, extraGate)
		if err != nil {
			return err
		}

		okByID := make(map[string]HGArtifact, len(btOK.Selected))
		for _, a := range btOK.Selected {
			okByID[a.ID] = a
		}
		failByID := make(map[string]HGArtifact, len(btFail.Selected))
		for _, a := range btFail.Selected {
			failByID[a.ID] = a
		}

		projSet := map[string]bool{}
		recordProj := func(a HGArtifact) {
			if a.ProjectionID != "" {
				projSet[a.ProjectionID] = true
			}
		}

		out = ContrastResult{
			OnlyInSucceeded:  []HGArtifact{},
			OnlyInFailed:     []HGArtifact{},
			Shared:           []HGArtifact{},
			UnionProjections: []string{},
		}
		for _, a := range btOK.Selected {
			recordProj(a)
			if _, shared := failByID[a.ID]; shared {
				out.Shared = append(out.Shared, a)
			} else {
				out.OnlyInSucceeded = append(out.OnlyInSucceeded, a)
			}
		}
		for _, a := range btFail.Selected {
			recordProj(a)
			if _, shared := okByID[a.ID]; !shared {
				out.OnlyInFailed = append(out.OnlyInFailed, a)
			}
		}
		for p := range projSet {
			out.UnionProjections = append(out.UnionProjections, p)
		}
		sort.Strings(out.UnionProjections)
		return nil
	})
	if err != nil {
		return ContrastResult{}, err
	}
	return out, nil
}

// SupplementChainCompaction parameterizes bounded frontier compaction of an
// active transitive supplements tree rooted at Target.
type SupplementChainCompaction struct {
	Target         Anchor
	CompactedDoc   string
	CompactedEID   string
	CompactedBody  string
	MaxSupplements int
	MaxTotalBytes  int
}

// SupplementChainCompactionResult reports whether compaction committed and
// describes the resulting frontier revision and union manifest.
type SupplementChainCompactionResult struct {
	Compacted        bool     `json:"compacted"`
	Revision         int      `json:"revision,omitempty"`
	CompactedAnchor  Anchor   `json:"compacted_anchor,omitempty"`
	FoldedAnchors    []Anchor `json:"folded_anchors"`
	UnionProjections []string `json:"union_projections"`
}

// CompactSupplementChain folds an oversized active supplements tree rooted at
// spec.Target into a single frontier entry (CompactedDoc@rev#CompactedEID) that:
//  1. carries the exact union of entry-level provenance projections across
//     Target and every folded supplement (so ReadClosureFrontier,
//     ReadEntryClosure, and GateEntryAware continue to fail closed if any
//     constituent raw source drifts or is withdrawn),
//  2. emits Supersedes links to Target and every folded supplement (so
//     ReadClosureFrontier collapses the N-node supplements chain to O(1)), and
//  3. carries forward external outgoing Requires links from folded nodes.
func (s *Store) CompactSupplementChain(ctx context.Context, scope string, spec SupplementChainCompaction) (SupplementChainCompactionResult, error) {
	if err := checkScope(scope); err != nil {
		return SupplementChainCompactionResult{}, err
	}
	if spec.Target.Doc == "" || spec.Target.Revision < 1 || spec.Target.EID == "" {
		return SupplementChainCompactionResult{}, errors.New("pgstore: CompactSupplementChain requires a pinned target anchor")
	}
	if spec.CompactedDoc == "" || spec.CompactedEID == "" || strings.TrimSpace(spec.CompactedBody) == "" {
		return SupplementChainCompactionResult{}, errors.New("pgstore: CompactSupplementChain requires non-empty compacted doc, eid, and body")
	}

	tx, err := s.db.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.RepeatableRead})
	if err != nil {
		return SupplementChainCompactionResult{}, err
	}
	defer tx.Rollback(ctx)

	// Collect transitive active head supplements targeting spec.Target (BFS).
	visited := map[Anchor]bool{spec.Target: true}
	queue := []Anchor{spec.Target}
	var ordered []Anchor
	totalBytes := 0

	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]

		var body string
		err := tx.QueryRow(ctx, `SELECT body FROM pm_entries WHERE scope = $1 AND doc_id = $2 AND revision = $3 AND eid = $4`,
			scope, u.Doc, u.Revision, u.EID).Scan(&body)
		if errors.Is(err, pgx.ErrNoRows) {
			return SupplementChainCompactionResult{}, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: u.Revision, EID: u.EID, Reason: ReasonMissing}}}
		} else if err != nil {
			return SupplementChainCompactionResult{}, err
		}

		var headStatus *string
		err = tx.QueryRow(ctx, `SELECT e.status FROM pm_documents d
			LEFT JOIN pm_entries e ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision AND e.eid = $3
			WHERE d.scope = $1 AND d.doc_id = $2`, scope, u.Doc, u.EID).Scan(&headStatus)
		if err != nil {
			return SupplementChainCompactionResult{}, err
		}
		switch {
		case headStatus == nil:
			return SupplementChainCompactionResult{}, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: u.Revision, EID: u.EID, Reason: ReasonEntryRemoved}}}
		case *headStatus != "active":
			return SupplementChainCompactionResult{}, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: u.Revision, EID: u.EID, Reason: ReasonEntryRetired}}}
		}

		ordered = append(ordered, u)
		totalBytes += len(body)

		rows, err := tx.Query(ctx, `
			SELECT l.doc_id, l.revision, l.src_eid
			FROM pm_links l
			JOIN pm_documents d ON d.scope = l.scope AND d.doc_id = l.doc_id AND d.head_revision = l.revision
			JOIN pm_entries e ON e.scope = l.scope AND e.doc_id = l.doc_id AND e.revision = l.revision AND e.eid = l.src_eid AND e.status = 'active'
			WHERE l.scope = $1 AND l.kind = 'supplements' AND l.dst_doc = $2 AND l.dst_eid = $3
			ORDER BY l.doc_id, l.revision, l.src_eid`, scope, u.Doc, u.EID)
		if err != nil {
			return SupplementChainCompactionResult{}, err
		}
		var sups []Anchor
		for rows.Next() {
			var sup Anchor
			if err := rows.Scan(&sup.Doc, &sup.Revision, &sup.EID); err != nil {
				rows.Close()
				return SupplementChainCompactionResult{}, err
			}
			sups = append(sups, sup)
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return SupplementChainCompactionResult{}, err
		}
		for _, sup := range sups {
			if !visited[sup] {
				visited[sup] = true
				queue = append(queue, sup)
			}
		}
	}

	sort.Slice(ordered, func(i, j int) bool { return less(ordered[i], ordered[j]) })

	// Never compact entries that already fail provenance re-proof.
	if bad, err := proveEntries(ctx, tx, scope, ordered); err != nil {
		return SupplementChainCompactionResult{}, err
	} else if len(bad) > 0 {
		return SupplementChainCompactionResult{}, &WithheldError{Withheld: bad}
	}

	// Gather exact union of constituent provenance projections across all folded entries.
	projSet := map[string]bool{}
	reqTargets := map[Anchor]bool{}
	for _, a := range ordered {
		pRows, err := tx.Query(ctx, `
			SELECT projection_id FROM pm_entry_manifest
			WHERE scope = $1 AND doc_id = $2 AND revision = $3 AND eid = $4
			UNION
			SELECT dm.projection_id FROM pm_manifest dm
			WHERE dm.scope = $1 AND dm.doc_id = $2 AND dm.revision = $3
			  AND NOT EXISTS (
			      SELECT 1 FROM pm_entry_manifest em
			      WHERE em.scope = $1 AND em.doc_id = $2 AND em.revision = $3
			  )`, scope, a.Doc, a.Revision, a.EID)
		if err != nil {
			return SupplementChainCompactionResult{}, err
		}
		for pRows.Next() {
			var pid string
			if err := pRows.Scan(&pid); err != nil {
				pRows.Close()
				return SupplementChainCompactionResult{}, err
			}
			projSet[pid] = true
		}
		pRows.Close()
		if err := pRows.Err(); err != nil {
			return SupplementChainCompactionResult{}, err
		}

		rRows, err := tx.Query(ctx, `
			SELECT dst_doc, dst_revision, dst_eid
			FROM pm_links
			WHERE scope = $1 AND doc_id = $2 AND revision = $3 AND src_eid = $4 AND kind = 'requires'`,
			scope, a.Doc, a.Revision, a.EID)
		if err != nil {
			return SupplementChainCompactionResult{}, err
		}
		for rRows.Next() {
			var dst Anchor
			if err := rRows.Scan(&dst.Doc, &dst.Revision, &dst.EID); err != nil {
				rRows.Close()
				return SupplementChainCompactionResult{}, err
			}
			if !visited[dst] {
				reqTargets[dst] = true
			}
		}
		rRows.Close()
		if err := rRows.Err(); err != nil {
			return SupplementChainCompactionResult{}, err
		}
	}

	var unionProjs []string
	for p := range projSet {
		unionProjs = append(unionProjs, p)
	}
	sort.Strings(unionProjs)

	supplementCount := len(ordered) - 1
	overCount := spec.MaxSupplements > 0 && supplementCount > spec.MaxSupplements
	overBytes := spec.MaxTotalBytes > 0 && totalBytes > spec.MaxTotalBytes
	if !overCount && !overBytes {
		return SupplementChainCompactionResult{
			Compacted:        false,
			FoldedAnchors:    []Anchor{},
			UnionProjections: unionProjs,
		}, nil
	}
	if len(unionProjs) == 0 {
		return SupplementChainCompactionResult{}, errors.New("pgstore: folded supplement cluster has empty provenance manifest")
	}

	var head int
	err = tx.QueryRow(ctx, `SELECT head_revision FROM pm_documents WHERE scope = $1 AND doc_id = $2 FOR UPDATE`, scope, spec.CompactedDoc).Scan(&head)
	switch {
	case errors.Is(err, pgx.ErrNoRows):
		head = 0
	case err != nil:
		return SupplementChainCompactionResult{}, err
	}
	rev := head + 1

	// When appending to an existing document (e.g., in-place daily document compaction),
	// carry forward unrelated co-tenant entries, their entry-level manifests, and their links.
	type carriedEntry struct {
		eid      string
		body     string
		status   string
		manifest []string
	}
	var carried []carriedEntry
	var carriedLinks []Link
	docUnionProjs := map[string]bool{}
	for _, p := range unionProjs {
		docUnionProjs[p] = true
	}

	if head > 0 {
		eRows, err := tx.Query(ctx, `SELECT eid, body, status FROM pm_entries
			WHERE scope = $1 AND doc_id = $2 AND revision = $3 ORDER BY eid`,
			scope, spec.CompactedDoc, head)
		if err != nil {
			return SupplementChainCompactionResult{}, err
		}
		var prevEntries []carriedEntry
		for eRows.Next() {
			var ce carriedEntry
			if err := eRows.Scan(&ce.eid, &ce.body, &ce.status); err != nil {
				eRows.Close()
				return SupplementChainCompactionResult{}, err
			}
			if ce.eid == spec.CompactedEID {
				eRows.Close()
				return SupplementChainCompactionResult{}, fmt.Errorf("pgstore: compacted eid %q already exists in %s@%d", spec.CompactedEID, spec.CompactedDoc, head)
			}
			if visited[Anchor{Doc: spec.CompactedDoc, Revision: head, EID: ce.eid}] {
				continue
			}
			prevEntries = append(prevEntries, ce)
		}
		eRows.Close()
		if err := eRows.Err(); err != nil {
			return SupplementChainCompactionResult{}, err
		}

		for i := range prevEntries {
			pRows, err := tx.Query(ctx, `
				SELECT projection_id FROM pm_entry_manifest
				WHERE scope = $1 AND doc_id = $2 AND revision = $3 AND eid = $4
				UNION
				SELECT dm.projection_id FROM pm_manifest dm
				WHERE dm.scope = $1 AND dm.doc_id = $2 AND dm.revision = $3
				  AND NOT EXISTS (
				      SELECT 1 FROM pm_entry_manifest em
				      WHERE em.scope = $1 AND em.doc_id = $2 AND em.revision = $3
				  )
				ORDER BY 1`, scope, spec.CompactedDoc, head, prevEntries[i].eid)
			if err != nil {
				return SupplementChainCompactionResult{}, err
			}
			for pRows.Next() {
				var pid string
				if err := pRows.Scan(&pid); err != nil {
					pRows.Close()
					return SupplementChainCompactionResult{}, err
				}
				prevEntries[i].manifest = append(prevEntries[i].manifest, pid)
				docUnionProjs[pid] = true
			}
			pRows.Close()
			if err := pRows.Err(); err != nil {
				return SupplementChainCompactionResult{}, err
			}
		}
		carried = prevEntries

		lRows, err := tx.Query(ctx, `SELECT src_eid, kind, dst_doc, dst_revision, dst_eid FROM pm_links
			WHERE scope = $1 AND doc_id = $2 AND revision = $3
			ORDER BY src_eid, kind, dst_doc, dst_revision, dst_eid`, scope, spec.CompactedDoc, head)
		if err != nil {
			return SupplementChainCompactionResult{}, err
		}
		for lRows.Next() {
			var l Link
			if err := lRows.Scan(&l.Src, &l.Kind, &l.Dst.Doc, &l.Dst.Revision, &l.Dst.EID); err != nil {
				lRows.Close()
				return SupplementChainCompactionResult{}, err
			}
			if visited[Anchor{Doc: spec.CompactedDoc, Revision: head, EID: l.Src}] {
				continue
			}
			if l.Dst.Doc == spec.CompactedDoc && l.Dst.Revision == head && !visited[l.Dst] {
				l.Dst.Revision = rev
			}
			carriedLinks = append(carriedLinks, l)
		}
		lRows.Close()
		if err := lRows.Err(); err != nil {
			return SupplementChainCompactionResult{}, err
		}
	}

	var allDocProjs []string
	for p := range docUnionProjs {
		allDocProjs = append(allDocProjs, p)
	}
	sort.Strings(allDocProjs)

	if _, err := tx.Exec(ctx, `INSERT INTO pm_revisions (scope, doc_id, revision) VALUES ($1, $2, $3)`, scope, spec.CompactedDoc, rev); err != nil {
		return SupplementChainCompactionResult{}, err
	}
	for _, pid := range allDocProjs {
		if _, err := tx.Exec(ctx, `INSERT INTO pm_manifest (scope, doc_id, revision, projection_id) VALUES ($1, $2, $3, $4)`,
			scope, spec.CompactedDoc, rev, pid); err != nil {
			return SupplementChainCompactionResult{}, err
		}
	}
	for _, ce := range carried {
		if _, err := tx.Exec(ctx, `INSERT INTO pm_entries (scope, doc_id, revision, eid, body, status) VALUES ($1, $2, $3, $4, $5, $6)`,
			scope, spec.CompactedDoc, rev, ce.eid, ce.body, ce.status); err != nil {
			return SupplementChainCompactionResult{}, err
		}
		for _, pid := range ce.manifest {
			if _, err := tx.Exec(ctx, `INSERT INTO pm_entry_manifest (scope, doc_id, revision, eid, projection_id) VALUES ($1, $2, $3, $4, $5)`,
				scope, spec.CompactedDoc, rev, ce.eid, pid); err != nil {
				return SupplementChainCompactionResult{}, err
			}
		}
	}
	if _, err := tx.Exec(ctx, `INSERT INTO pm_entries (scope, doc_id, revision, eid, body, status) VALUES ($1, $2, $3, $4, $5, 'active')`,
		scope, spec.CompactedDoc, rev, spec.CompactedEID, spec.CompactedBody); err != nil {
		return SupplementChainCompactionResult{}, err
	}
	for _, pid := range unionProjs {
		if _, err := tx.Exec(ctx, `INSERT INTO pm_entry_manifest (scope, doc_id, revision, eid, projection_id) VALUES ($1, $2, $3, $4, $5)`,
			scope, spec.CompactedDoc, rev, spec.CompactedEID, pid); err != nil {
			return SupplementChainCompactionResult{}, err
		}
	}
	for _, cl := range carriedLinks {
		if _, err := tx.Exec(ctx, `INSERT INTO pm_links (scope, doc_id, revision, src_eid, kind, dst_doc, dst_revision, dst_eid)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8)`,
			scope, spec.CompactedDoc, rev, cl.Src, cl.Kind, cl.Dst.Doc, cl.Dst.Revision, cl.Dst.EID); err != nil {
			return SupplementChainCompactionResult{}, err
		}
	}

	compactedAnchor := Anchor{Doc: spec.CompactedDoc, Revision: rev, EID: spec.CompactedEID}
	for _, folded := range ordered {
		if folded == compactedAnchor {
			continue
		}
		if _, err := tx.Exec(ctx, `INSERT INTO pm_links (scope, doc_id, revision, src_eid, kind, dst_doc, dst_revision, dst_eid)
			VALUES ($1, $2, $3, $4, 'supersedes', $5, $6, $7)`,
			scope, spec.CompactedDoc, rev, spec.CompactedEID, folded.Doc, folded.Revision, folded.EID); err != nil {
			return SupplementChainCompactionResult{}, err
		}
	}

	var reqList []Anchor
	for r := range reqTargets {
		reqList = append(reqList, r)
	}
	sort.Slice(reqList, func(i, j int) bool { return less(reqList[i], reqList[j]) })
	for _, r := range reqList {
		if _, err := tx.Exec(ctx, `INSERT INTO pm_links (scope, doc_id, revision, src_eid, kind, dst_doc, dst_revision, dst_eid)
			VALUES ($1, $2, $3, $4, 'requires', $5, $6, $7)`,
			scope, spec.CompactedDoc, rev, spec.CompactedEID, r.Doc, r.Revision, r.EID); err != nil {
			return SupplementChainCompactionResult{}, err
		}
	}

	if head == 0 {
		_, err = tx.Exec(ctx, `INSERT INTO pm_documents (scope, doc_id, head_revision) VALUES ($1, $2, $3)`, scope, spec.CompactedDoc, rev)
	} else {
		_, err = tx.Exec(ctx, `UPDATE pm_documents SET head_revision = $3 WHERE scope = $1 AND doc_id = $2`, scope, spec.CompactedDoc, rev)
	}
	if err != nil {
		return SupplementChainCompactionResult{}, err
	}
	if err := tx.Commit(ctx); err != nil {
		return SupplementChainCompactionResult{}, err
	}

	return SupplementChainCompactionResult{
		Compacted:        true,
		Revision:         rev,
		CompactedAnchor:  compactedAnchor,
		FoldedAnchors:    ordered,
		UnionProjections: unionProjs,
	}, nil
}
