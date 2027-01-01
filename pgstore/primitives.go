package pgstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/jackc/pgx/v5"
)

// primitives.go: the minimal sufficient read primitives for zero-embedding structured retrieval,
// chronological timeline scans and closure-aware gated aggregation. Every primitive runs inside
// one read-only REPEATABLE READ snapshot (the same snapshot helper as ReadClosure, Search and
// Gate) and applies Visible_T before LIMIT (Invariant 2b) or withholds faulted closures whole
// (Invariant 2c). Full-text search uses PostgreSQL's built-in tsvector/tsquery machinery, so no
// external embedding API is ever involved.

// SearchFTS returns the next page of active head entries whose body matches query as a
// PostgreSQL websearch query (exact "phrase", OR, and -negation), ordered by (doc, eid), at one
// snapshot. Matching is pure full-text search over the generated body_tsv column: zero
// embeddings, zero external API. As in Search, only entries whose head revision re-proves are
// returned, and Visible_T is applied before LIMIT when f is FilterBeforeLimit (Invariant 2b).
//
// Cursors are domain-separated: they are sealed with HMAC over (scope, "fts\x00"+query,
// position), so a cursor issued by Search cannot be replayed against SearchFTS nor vice versa.
func (s *Store) SearchFTS(ctx context.Context, scope, query string, limit int, after string, f SearchFilter) (Page, error) {
	if err := checkScope(scope); err != nil {
		return Page{}, err
	}
	if err := checkSearchFilter(f); err != nil {
		return Page{}, err
	}
	if limit < 1 || limit > 1000 {
		return Page{}, fmt.Errorf("pgstore: search limit %d out of range 1..1000", limit)
	}
	domain := "fts\x00" + query
	pos := cursor{}
	if after != "" {
		var err error
		if pos, err = s.openCursor(scope, domain, after); err != nil {
			return Page{}, err
		}
	}
	visible := `pm_revision_reason(e.scope, e.doc_id, e.revision) IS NULL`
	sql := `SELECT e.doc_id, e.revision, e.eid, e.body FROM pm_documents d
		JOIN pm_entries e ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision
		WHERE d.scope = $1 AND e.status = 'active' AND e.body_tsv @@ websearch_to_tsquery('simple', $2)
		  AND (e.doc_id, e.eid) > ($3, $4)`
	switch f {
	case FilterBeforeLimit:
		sql += ` AND ` + visible + ` ORDER BY e.doc_id, e.eid LIMIT $5`
	case FilterAfterLimit:
		sql += ` ORDER BY e.doc_id, e.eid LIMIT $5`
		sql = `SELECT doc_id, revision, eid, body FROM (` + sql + `) e WHERE pm_revision_reason($1, doc_id, revision) IS NULL ORDER BY doc_id, eid`
	}
	var out Page
	var last cursor
	n := 0
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		rows, err := tx.Query(ctx, sql, scope, query, pos.Doc, pos.EID, limit+1)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var h Hit
			if err := rows.Scan(&h.Anchor.Doc, &h.Anchor.Revision, &h.Anchor.EID, &h.Body); err != nil {
				return err
			}
			n++
			if len(out.Hits) < limit {
				out.Hits = append(out.Hits, h)
				last = cursor{h.Anchor.Doc, h.Anchor.EID}
			}
		}
		return rows.Err()
	})
	if err != nil {
		return Page{}, err
	}
	if n > limit && len(out.Hits) > 0 {
		out.Next = s.sealCursor(scope, domain, last)
	}
	return out, nil
}

// ScanEntriesRange returns the next page of active head entries with doc_id in [fromDoc, toDoc]
// (either bound inclusive when non-empty, unbounded when empty), ordered by (doc_id, eid), at one
// snapshot. This is the exact chronological event_ordering scan across Event-Day documents: every
// returned entry's head revision re-proves at the snapshot (Visible_T before LIMIT, Invariant
// 2b), so drifted or withdrawn documents are excluded immediately rather than leaving holes in a
// page. The keyset cursor is domain-separated with HMAC over (scope, "scan\x00"+bounds, position).
func (s *Store) ScanEntriesRange(ctx context.Context, scope, fromDoc, toDoc string, limit int, after string) (Page, error) {
	if err := checkScope(scope); err != nil {
		return Page{}, err
	}
	if limit < 1 || limit > 1000 {
		return Page{}, fmt.Errorf("pgstore: scan limit %d out of range 1..1000", limit)
	}
	if fromDoc != "" && toDoc != "" && fromDoc > toDoc {
		return Page{}, fmt.Errorf("pgstore: empty range [%s, %s]", fromDoc, toDoc)
	}
	domain := "scan\x00" + fromDoc + "\x00" + toDoc
	pos := cursor{}
	if after != "" {
		var err error
		if pos, err = s.openCursor(scope, domain, after); err != nil {
			return Page{}, err
		}
	}
	sql := `SELECT e.doc_id, e.revision, e.eid, e.body FROM pm_documents d
		JOIN pm_entries e ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision
		WHERE d.scope = $1 AND e.status = 'active'
		  AND ($2 = '' OR e.doc_id >= $2) AND ($3 = '' OR e.doc_id <= $3)
		  AND (e.doc_id, e.eid) > ($4, $5)
		  AND pm_revision_reason(e.scope, e.doc_id, e.revision) IS NULL
		ORDER BY e.doc_id, e.eid LIMIT $6`
	var out Page
	var last cursor
	n := 0
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		rows, err := tx.Query(ctx, sql, scope, fromDoc, toDoc, pos.Doc, pos.EID, limit+1)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var h Hit
			if err := rows.Scan(&h.Anchor.Doc, &h.Anchor.Revision, &h.Anchor.EID, &h.Body); err != nil {
				return err
			}
			n++
			if len(out.Hits) < limit {
				out.Hits = append(out.Hits, h)
				last = cursor{h.Anchor.Doc, h.Anchor.EID}
			}
		}
		return rows.Err()
	})
	if err != nil {
		return Page{}, err
	}
	if n > limit && len(out.Hits) > 0 {
		out.Next = s.sealCursor(scope, domain, last)
	}
	return out, nil
}

// ProjectionHit is one M-layer projection on the append-order timeline.
type ProjectionHit struct {
	ProjectionID string `json:"projection_id"`
	SourceID     string `json:"source_id"`
	Seq          int64  `json:"seq"`
	Body         string `json:"body"`
	IsMeta       bool   `json:"is_meta"`
	BranchState  string `json:"branch_state"`
}

// ProjectionFilterOpts configures M_0 pre-LIMIT gating across control-plane metadata (is_meta),
// rewound execution branches (branch_state), and live self-session exclusion (ExcludeSourceID).
type ProjectionFilterOpts struct {
	IncludeMeta     bool
	IncludeInactive bool
	ExcludeSourceID string
}

type projDomainSpec struct {
	Op              string       `json:"op"`
	Query           string       `json:"q,omitempty"`
	FromSeq         int64        `json:"from,omitempty"`
	ToSeq           int64        `json:"to,omitempty"`
	Filter          SearchFilter `json:"f"`
	IncludeMeta     bool         `json:"m"`
	IncludeInactive bool         `json:"i"`
	ExcludeSourceID string       `json:"x,omitempty"`
}

func encodeProjDomain(spec projDomainSpec) string {
	b, err := json.Marshal(spec)
	if err != nil {
		panic(err)
	}
	return spec.Op + "\x00" + string(b)
}

// ScanProjectionsTimeline returns projections of scope with seq in [fromSeq, toSeq] (0 means
// unbounded on either side) in strict monotonic append order, at one snapshot. seq is the
// bigserial assigned at insertion, so the order is the exact append-order timeline coordinate of
// the scope. pm_projection_reason IS NULL, NOT is_meta, and branch_state = 'active' are applied
// before ORDER BY seq ASC LIMIT: a projection whose source drifted, was withdrawn or went missing
// — anywhere on its parent chain — never appears, and no drifted or withdrawn projection leaks
// into the timeline.
func (s *Store) ScanProjectionsTimeline(ctx context.Context, scope string, fromSeq, toSeq int64, limit int) ([]ProjectionHit, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	if limit < 1 || limit > 10000 {
		return nil, fmt.Errorf("pgstore: timeline limit %d out of range 1..10000", limit)
	}
	if fromSeq < 0 || toSeq < 0 {
		return nil, errors.New("pgstore: negative sequence bound")
	}
	if fromSeq != 0 && toSeq != 0 && fromSeq > toSeq {
		return nil, fmt.Errorf("pgstore: empty sequence range [%d, %d]", fromSeq, toSeq)
	}
	var out []ProjectionHit
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		projTbl := "pm_projections"
		if hasReuse, err := hasContentReuseSchemaQuerier(ctx, tx); err != nil {
			return err
		} else if hasReuse {
			projTbl = "pm_projections_effective"
		}
		rows, err := tx.Query(ctx, `SELECT p.projection_id, p.source_id, p.seq, p.body, p.is_meta, p.branch_state FROM `+projTbl+` p
			WHERE p.scope = $1
			  AND ($2 = 0 OR p.seq >= $2) AND ($3 = 0 OR p.seq <= $3)
			  AND NOT p.is_meta
			  AND p.branch_state = 'active'
			  AND pm_projection_reason(p.scope, p.projection_id) IS NULL
			ORDER BY p.seq ASC LIMIT $4`, scope, fromSeq, toSeq, limit)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var h ProjectionHit
			if err := rows.Scan(&h.ProjectionID, &h.SourceID, &h.Seq, &h.Body, &h.IsMeta, &h.BranchState); err != nil {
				return err
			}
			out = append(out, h)
		}
		return rows.Err()
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// ScanProjectionsTimelineWithOpts returns a keyset-paginated page of M-layer projections in
// [fromSeq, toSeq] (0 means unbounded) at one snapshot, enforcing Visible_T, is_meta, branch_state,
// and ExcludeSourceID strictly before ORDER BY seq ASC LIMIT, with opts bound into the HMAC cursor.
func (s *Store) ScanProjectionsTimelineWithOpts(ctx context.Context, scope string, fromSeq, toSeq int64, limit int, after string, opts ProjectionFilterOpts) (ProjectionPage, error) {
	if err := checkScope(scope); err != nil {
		return ProjectionPage{}, err
	}
	if limit < 1 || limit > 10000 {
		return ProjectionPage{}, fmt.Errorf("pgstore: timeline limit %d out of range 1..10000", limit)
	}
	if fromSeq < 0 || toSeq < 0 {
		return ProjectionPage{}, errors.New("pgstore: negative sequence bound")
	}
	if fromSeq != 0 && toSeq != 0 && fromSeq > toSeq {
		return ProjectionPage{}, fmt.Errorf("pgstore: empty sequence range [%d, %d]", fromSeq, toSeq)
	}
	domain := encodeProjDomain(projDomainSpec{
		Op:              "proj_timeline",
		FromSeq:         fromSeq,
		ToSeq:           toSeq,
		IncludeMeta:     opts.IncludeMeta,
		IncludeInactive: opts.IncludeInactive,
		ExcludeSourceID: opts.ExcludeSourceID,
	})
	var pos projCursor
	if after != "" {
		if err := s.openToken(scope, domain, after, &pos); err != nil {
			return ProjectionPage{}, err
		}
	}
	var out ProjectionPage
	var last projCursor
	n := 0
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		projTbl := "pm_projections"
		if hasReuse, err := hasContentReuseSchemaQuerier(ctx, tx); err != nil {
			return err
		} else if hasReuse {
			projTbl = "pm_projections_effective"
		}
		rows, err := tx.Query(ctx, `SELECT p.projection_id, p.source_id, p.seq, p.body, p.is_meta, p.branch_state
			FROM `+projTbl+` p
			WHERE p.scope = $1
			  AND ($2 = 0 OR p.seq >= $2) AND ($3 = 0 OR p.seq <= $3)
			  AND p.seq > $4
			  AND ($5::bool OR NOT p.is_meta)
			  AND ($6::bool OR p.branch_state = 'active')
			  AND ($7 = '' OR p.source_id <> $7)
			  AND pm_projection_reason(p.scope, p.projection_id) IS NULL
			ORDER BY p.seq ASC
			LIMIT $8`,
			scope, fromSeq, toSeq, pos.Seq, opts.IncludeMeta, opts.IncludeInactive, opts.ExcludeSourceID, limit+1)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var h ProjectionHit
			if err := rows.Scan(&h.ProjectionID, &h.SourceID, &h.Seq, &h.Body, &h.IsMeta, &h.BranchState); err != nil {
				return err
			}
			n++
			if len(out.Hits) < limit {
				out.Hits = append(out.Hits, h)
				last = projCursor{Seq: h.Seq}
			}
		}
		return rows.Err()
	})
	if err != nil {
		return ProjectionPage{}, err
	}
	if n > limit && len(out.Hits) > 0 {
		out.Next = s.sealToken(scope, domain, last)
	}
	return out, nil
}

type projCursor struct {
	Seq int64 `json:"s"`
}

// ProjectionPage is one page of M-layer projection search results. Next is empty on the last page.
type ProjectionPage struct {
	Hits []ProjectionHit `json:"hits"`
	Next string          `json:"next,omitempty"`
}

// SearchProjectionsFTS returns the next page of active, non-meta M-layer projections whose body
// matches query as a PostgreSQL websearch query (exact "phrase", OR, and -negation), ordered by
// seq ASC, at one snapshot. Visible_T (pm_projection_reason IS NULL) is applied strictly before
// LIMIT (Invariant 2b) using the pm_projections_body_tsv GIN index and domain-separated HMAC
// keyset cursors.
func (s *Store) SearchProjectionsFTS(ctx context.Context, scope, query string, limit int, after string) (ProjectionPage, error) {
	return s.SearchProjectionsFTSWithOpts(ctx, scope, query, limit, after, FilterBeforeLimit, ProjectionFilterOpts{})
}

// SearchProjectionsFTSWithOpts returns the next page of M-layer projections matching query at one
// snapshot, enforcing Visible_T, is_meta, branch_state, and ExcludeSourceID according to f and opts,
// and binding both f and opts into the HMAC keyset cursor domain.
func (s *Store) SearchProjectionsFTSWithOpts(ctx context.Context, scope, query string, limit int, after string, f SearchFilter, opts ProjectionFilterOpts) (ProjectionPage, error) {
	if err := checkScope(scope); err != nil {
		return ProjectionPage{}, err
	}
	if err := checkSearchFilter(f); err != nil {
		return ProjectionPage{}, err
	}
	if limit < 1 || limit > 1000 {
		return ProjectionPage{}, fmt.Errorf("pgstore: search limit %d out of range 1..1000", limit)
	}
	domain := encodeProjDomain(projDomainSpec{
		Op:              "proj_fts",
		Query:           query,
		Filter:          f,
		IncludeMeta:     opts.IncludeMeta,
		IncludeInactive: opts.IncludeInactive,
		ExcludeSourceID: opts.ExcludeSourceID,
	})
	var pos projCursor
	if after != "" {
		if err := s.openToken(scope, domain, after, &pos); err != nil {
			return ProjectionPage{}, err
		}
	}
	var out ProjectionPage
	var last projCursor
	n := 0
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		hasReuse, err := hasContentReuseSchemaQuerier(ctx, tx)
		if err != nil {
			return err
		}
		var sql string
		if hasReuse {
			// Disjoint UNION ALL preserves direct GIN index usage on both shared
			// pm_projection_bodies_tsv (once per unique body) and legacy inline pm_projections_body_tsv.
			switch f {
			case FilterBeforeLimit:
				sql = `WITH matched AS (
					SELECT p.projection_id, p.source_id, p.seq, pb.body, p.is_meta, p.branch_state
					FROM pm_projection_bodies pb
					JOIN pm_projections p ON p.scope = pb.scope AND p.body_sha256 = pb.body_sha256
					WHERE pb.scope = $1
					  AND pb.body_tsv @@ websearch_to_tsquery('simple', $2)
					  AND p.seq > $3
					  AND ($4::bool OR NOT p.is_meta)
					  AND ($5::bool OR p.branch_state = 'active')
					  AND ($6 = '' OR p.source_id <> $6)
					UNION ALL
					SELECT p.projection_id, p.source_id, p.seq, p.body, p.is_meta, p.branch_state
					FROM pm_projections p
					WHERE p.scope = $1
					  AND p.body_sha256 IS NULL
					  AND p.body_tsv @@ websearch_to_tsquery('simple', $2)
					  AND p.seq > $3
					  AND ($4::bool OR NOT p.is_meta)
					  AND ($5::bool OR p.branch_state = 'active')
					  AND ($6 = '' OR p.source_id <> $6)
				)
				SELECT m.projection_id, m.source_id, m.seq, m.body, m.is_meta, m.branch_state
				FROM matched m
				WHERE pm_projection_reason($1, m.projection_id) IS NULL
				ORDER BY m.seq ASC
				LIMIT $7`
			case FilterAfterLimit:
				sql = `WITH matched AS (
					SELECT p.projection_id, p.source_id, p.seq, pb.body, p.is_meta, p.branch_state
					FROM pm_projection_bodies pb
					JOIN pm_projections p ON p.scope = pb.scope AND p.body_sha256 = pb.body_sha256
					WHERE pb.scope = $1
					  AND pb.body_tsv @@ websearch_to_tsquery('simple', $2)
					  AND p.seq > $3
					UNION ALL
					SELECT p.projection_id, p.source_id, p.seq, p.body, p.is_meta, p.branch_state
					FROM pm_projections p
					WHERE p.scope = $1
					  AND p.body_sha256 IS NULL
					  AND p.body_tsv @@ websearch_to_tsquery('simple', $2)
					  AND p.seq > $3
				)
				SELECT projection_id, source_id, seq, body, is_meta, branch_state
				FROM (
					SELECT projection_id, source_id, seq, body, is_meta, branch_state
					FROM matched
					ORDER BY seq ASC
					LIMIT $7
				) p
				WHERE ($4::bool OR NOT p.is_meta)
				  AND ($5::bool OR p.branch_state = 'active')
				  AND ($6 = '' OR p.source_id <> $6)
				  AND pm_projection_reason($1, p.projection_id) IS NULL
				ORDER BY p.seq ASC`
			}
		} else {
			switch f {
			case FilterBeforeLimit:
				sql = `SELECT p.projection_id, p.source_id, p.seq, p.body, p.is_meta, p.branch_state
					FROM pm_projections p
					WHERE p.scope = $1
					  AND p.body_tsv @@ websearch_to_tsquery('simple', $2)
					  AND p.seq > $3
					  AND ($4::bool OR NOT p.is_meta)
					  AND ($5::bool OR p.branch_state = 'active')
					  AND ($6 = '' OR p.source_id <> $6)
					  AND pm_projection_reason(p.scope, p.projection_id) IS NULL
					ORDER BY p.seq ASC
					LIMIT $7`
			case FilterAfterLimit:
				sql = `SELECT projection_id, source_id, seq, body, is_meta, branch_state
					FROM (
						SELECT p.projection_id, p.source_id, p.seq, p.body, p.is_meta, p.branch_state
						FROM pm_projections p
						WHERE p.scope = $1
						  AND p.body_tsv @@ websearch_to_tsquery('simple', $2)
						  AND p.seq > $3
						ORDER BY p.seq ASC
						LIMIT $7
					) p
					WHERE ($4::bool OR NOT p.is_meta)
					  AND ($5::bool OR p.branch_state = 'active')
					  AND ($6 = '' OR p.source_id <> $6)
					  AND pm_projection_reason($1, p.projection_id) IS NULL
					ORDER BY p.seq ASC`
			}
		}
		rows, err := tx.Query(ctx, sql, scope, query, pos.Seq, opts.IncludeMeta, opts.IncludeInactive, opts.ExcludeSourceID, limit+1)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var h ProjectionHit
			if err := rows.Scan(&h.ProjectionID, &h.SourceID, &h.Seq, &h.Body, &h.IsMeta, &h.BranchState); err != nil {
				return err
			}
			n++
			if len(out.Hits) < limit {
				out.Hits = append(out.Hits, h)
				last = projCursor{Seq: h.Seq}
			}
		}
		return rows.Err()
	})
	if err != nil {
		return ProjectionPage{}, err
	}
	if n > limit && len(out.Hits) > 0 {
		out.Next = s.sealToken(scope, domain, last)
	}
	return out, nil
}

// headAnchors returns the active entries of current head revisions matching ftsQuery as a
// websearch query (all active head entries when ftsQuery is empty), in (doc, eid) order, at the
// transaction's snapshot. It is the shared candidate enumerator of the aggregation primitives.
func headAnchors(ctx context.Context, tx pgx.Tx, scope, ftsQuery string) ([]Anchor, error) {
	ftsQuery = strings.TrimSpace(ftsQuery)
	rows, err := tx.Query(ctx, `SELECT e.doc_id, e.revision, e.eid FROM pm_documents d
		JOIN pm_entries e ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision
		WHERE d.scope = $1 AND e.status = 'active'
		  AND ($2 = '' OR e.body_tsv @@ websearch_to_tsquery('simple', $2))
		ORDER BY e.doc_id, e.eid`, scope, ftsQuery)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Anchor
	for rows.Next() {
		var a Anchor
		if err := rows.Scan(&a.Doc, &a.Revision, &a.EID); err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	return out, rows.Err()
}

// CountRowLevel counts active head entries matching ftsQuery (all of them when ftsQuery is
// empty) whose own head revision re-proves — row-level Visible_T only, with no closure check.
// This is the ablation control for the multi-session aggregation side channel: entries inside a
// faulted requires/corrects closure whose own rows still re-prove are counted, so faulted-closure
// state leaks into global totals.
func (s *Store) CountRowLevel(ctx context.Context, scope, ftsQuery string) (int, error) {
	if err := checkScope(scope); err != nil {
		return 0, err
	}
	n := 0
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		entries, err := headAnchors(ctx, tx, scope, ftsQuery)
		if err != nil {
			return err
		}
		for _, a := range entries {
			var reason *string
			if err := tx.QueryRow(ctx, `SELECT pm_entry_reason($1, $2, $3, $4)`, scope, a.Doc, a.Revision, a.EID).Scan(&reason); err != nil {
				return err
			}
			if reason == nil {
				n++
			}
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	return n, nil
}

// closureCountable reports whether entry e may contribute to a closure-aware aggregate inside the
// aggregation's snapshot: its mandatory closure Cl_T({e}) stages without error, re-proves and
// fits the budgets — e ∉ W*_T. Entry-granularity re-proof (pm_entry_reason, falling back to
// revision granularity for revisions committed without pm_entry_manifest rows) matches the
// Gate/stage semantics of ReadEntryClosure inside the same snapshot transaction. Withholding and
// budget overflow both mean not countable; any other error is returned.
func closureCountable(ctx context.Context, tx pgx.Tx, scope string, e Anchor, b Budgets) (bool, error) {
	st, err := stage(ctx, tx, scope, []Anchor{e}, b)
	var we *WithheldError
	switch {
	case errors.As(err, &we), errors.Is(err, ErrBudget):
		return false, nil
	case err != nil:
		return false, err
	}
	var anchors []Anchor
	for a := range st.nodes {
		anchors = append(anchors, a)
	}
	bad, err := proveEntries(ctx, tx, scope, anchors)
	if err != nil {
		return false, err
	}
	if len(bad) > 0 {
		return false, nil
	}
	if _, err := st.closure([]Anchor{e}, b); err != nil {
		if errors.Is(err, ErrBudget) {
			return false, nil
		}
		return false, err
	}
	return true, nil
}

// CountClosureAware counts active head entries matching ftsQuery (all of them when ftsQuery is
// empty) that are Visible_T and whose mandatory closure succeeds whole at the snapshot. Entries
// inside a faulted requires/corrects closure are withheld from the count even when their own rows
// still re-prove, so no faulted-closure state leaks into cross-session totals. Everything is
// evaluated in one read-only REPEATABLE READ transaction with DefaultBudgets.
func (s *Store) CountClosureAware(ctx context.Context, scope, ftsQuery string) (int, error) {
	if err := checkScope(scope); err != nil {
		return 0, err
	}
	n := 0
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		entries, err := headAnchors(ctx, tx, scope, ftsQuery)
		if err != nil {
			return err
		}
		for _, a := range entries {
			ok, err := closureCountable(ctx, tx, scope, a, DefaultBudgets())
			if err != nil {
				return err
			}
			if ok {
				n++
			}
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	return n, nil
}

// GroupCountByDocClosureAware is CountClosureAware partitioned by document: the count of
// closure-healthy active head entries matching ftsQuery per doc_id, at one snapshot. Documents
// with no countable entry are absent from the map. The partition is additive: the sum of its
// values equals CountClosureAware for the same scope and query.
func (s *Store) GroupCountByDocClosureAware(ctx context.Context, scope, ftsQuery string) (map[string]int, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	out := map[string]int{}
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		entries, err := headAnchors(ctx, tx, scope, ftsQuery)
		if err != nil {
			return err
		}
		for _, a := range entries {
			ok, err := closureCountable(ctx, tx, scope, a, DefaultBudgets())
			if err != nil {
				return err
			}
			if ok {
				out[a.Doc]++
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}
