package pgstore

import (
	"context"
	"errors"
	"fmt"
	"sort"

	"github.com/jackc/pgx/v5"
)

// EntrySpec writes an entry with its own entry-granularity provenance manifest (SmashFormal.Optimizations EntryManifest).
type EntrySpec struct {
	EID      string
	Body     string
	Status   string
	Manifest []string
}

// CommitEntries appends the next revision of doc with per-entry manifests in pm_entry_manifest,
// while also writing the union manifest to pm_manifest for backward compatibility.
func (s *Store) CommitEntries(ctx context.Context, scope, doc string, entries []EntrySpec, links []Link) (int, error) {
	if err := checkScope(scope); err != nil {
		return 0, err
	}
	if len(entries) == 0 {
		return 0, errors.New("pgstore: CommitEntries needs at least one entry")
	}
	unionSet := map[string]bool{}
	for _, e := range entries {
		if len(e.Manifest) == 0 {
			return 0, fmt.Errorf("pgstore: entry %s needs a non-empty manifest", e.EID)
		}
		for _, p := range e.Manifest {
			unionSet[p] = true
		}
	}
	union := make([]string, 0, len(unionSet))
	for p := range unionSet {
		union = append(union, p)
	}
	sort.Strings(union)

	tx, err := s.db.Begin(ctx)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback(ctx)
	var head int
	err = tx.QueryRow(ctx, `SELECT head_revision FROM pm_documents WHERE scope = $1 AND doc_id = $2 FOR UPDATE`, scope, doc).Scan(&head)
	switch {
	case errors.Is(err, pgx.ErrNoRows):
		head = 0
	case err != nil:
		return 0, err
	}
	rev := head + 1
	if _, err := tx.Exec(ctx, `INSERT INTO pm_revisions (scope, doc_id, revision) VALUES ($1, $2, $3)`, scope, doc, rev); err != nil {
		return 0, err
	}
	for _, p := range union {
		if _, err := tx.Exec(ctx, `INSERT INTO pm_manifest (scope, doc_id, revision, projection_id) VALUES ($1, $2, $3, $4)`, scope, doc, rev, p); err != nil {
			return 0, err
		}
	}
	for _, e := range entries {
		st := e.Status
		if st == "" {
			st = "active"
		}
		if _, err := tx.Exec(ctx, `INSERT INTO pm_entries (scope, doc_id, revision, eid, body, status) VALUES ($1, $2, $3, $4, $5, $6)`,
			scope, doc, rev, e.EID, e.Body, st); err != nil {
			return 0, err
		}
		seen := map[string]bool{}
		for _, p := range e.Manifest {
			if seen[p] {
				continue
			}
			seen[p] = true
			if _, err := tx.Exec(ctx, `INSERT INTO pm_entry_manifest (scope, doc_id, revision, eid, projection_id) VALUES ($1, $2, $3, $4, $5)`,
				scope, doc, rev, e.EID, p); err != nil {
				return 0, err
			}
		}
	}
	for _, l := range links {
		dst := l.Dst
		if dst.Doc == doc && dst.Revision == 0 {
			dst.Revision = rev
		}
		if dst.Revision < 1 || dst.Doc == "" || dst.EID == "" {
			return 0, fmt.Errorf("pgstore: link %s -> %s is not pinned", l.Src, dst)
		}
		if _, err := tx.Exec(ctx, `INSERT INTO pm_links (scope, doc_id, revision, src_eid, kind, dst_doc, dst_revision, dst_eid)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8)`, scope, doc, rev, l.Src, l.Kind, dst.Doc, dst.Revision, dst.EID); err != nil {
			return 0, err
		}
	}
	if head == 0 {
		_, err = tx.Exec(ctx, `INSERT INTO pm_documents (scope, doc_id, head_revision) VALUES ($1, $2, $3)`, scope, doc, rev)
	} else {
		_, err = tx.Exec(ctx, `UPDATE pm_documents SET head_revision = $3 WHERE scope = $1 AND doc_id = $2`, scope, doc, rev)
	}
	if err != nil {
		return 0, err
	}
	return rev, tx.Commit(ctx)
}

// ReadEntryClosure computes Cl_T(seeds) and re-proves each staged entry at (doc, rev, eid)
// granularity via pm_entry_reason (eliminating same-day document co-tenancy false drops).
func (s *Store) ReadEntryClosure(ctx context.Context, scope string, seeds []Anchor, b Budgets) (Closure, error) {
	if err := checkSeeds(scope, seeds); err != nil {
		return Closure{}, err
	}
	var out Closure
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		st, err := stage(ctx, tx, scope, seeds, b)
		if err != nil {
			return err
		}
		var anchors []Anchor
		for a := range st.nodes {
			anchors = append(anchors, a)
		}
		sort.Slice(anchors, func(i, j int) bool { return less(anchors[i], anchors[j]) })
		if w, err := proveEntries(ctx, tx, scope, anchors); err != nil {
			return err
		} else if len(w) > 0 {
			return &WithheldError{Withheld: w}
		}
		c, err := st.closure(seeds, b)
		out = c
		return err
	})
	if err != nil {
		return Closure{}, err
	}
	return out, nil
}

func proveEntries(ctx context.Context, tx pgx.Tx, scope string, anchors []Anchor) ([]Withheld, error) {
	if len(anchors) == 0 {
		return nil, nil
	}
	docs := make([]string, len(anchors))
	revs := make([]int32, len(anchors))
	eids := make([]string, len(anchors))
	for i, a := range anchors {
		docs[i], revs[i], eids[i] = a.Doc, int32(a.Revision), a.EID
	}
	rows, err := tx.Query(ctx, `SELECT d, r, e, reason FROM (
			SELECT d, r, e, pm_entry_reason($1, d, r, e) AS reason
			FROM unnest($2::text[], $3::int[], $4::text[]) AS t(d, r, e)
		) x WHERE reason IS NOT NULL ORDER BY d, r, e`, scope, docs, revs, eids)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Withheld
	for rows.Next() {
		var w Withheld
		var rev int32
		if err := rows.Scan(&w.Doc, &rev, &w.EID, &w.Reason); err != nil {
			return nil, err
		}
		w.Revision = int(rev)
		out = append(out, w)
	}
	return out, rows.Err()
}

func entryCitingEntries(ctx context.Context, tx pgx.Tx, scope, projection string) ([]Anchor, error) {
	rows, err := tx.Query(ctx, `
		WITH RECURSIVE chain(projection_id, source_id, parent, depth) AS (
			SELECT projection_id, source_id, parent_projection_id, 0 FROM pm_projections
			WHERE scope = $1 AND projection_id = $2
			UNION ALL
			SELECT p.projection_id, p.source_id, p.parent_projection_id, c.depth + 1
			FROM pm_projections p JOIN chain c ON p.scope = $1 AND p.projection_id = c.parent
			WHERE c.depth < 16
		), keys AS (
			SELECT projection_id AS k FROM chain UNION SELECT source_id FROM chain
		)
		SELECT DISTINCT e.doc_id, e.revision, e.eid
		FROM pm_documents d
		JOIN pm_entries e ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision AND e.status = 'active'
		LEFT JOIN pm_entry_manifest em ON em.scope = e.scope AND em.doc_id = e.doc_id AND em.revision = e.revision AND em.eid = e.eid
		LEFT JOIN pm_manifest dm ON em.projection_id IS NULL
		                        AND NOT EXISTS (SELECT 1 FROM pm_entry_manifest x WHERE x.scope = e.scope AND x.doc_id = e.doc_id AND x.revision = e.revision)
		                        AND dm.scope = e.scope AND dm.doc_id = e.doc_id AND dm.revision = e.revision
		JOIN pm_projections p ON p.scope = e.scope AND p.projection_id = COALESCE(em.projection_id, dm.projection_id)
		WHERE d.scope = $1 AND (p.projection_id IN (SELECT k FROM keys) OR p.source_id IN (SELECT k FROM keys))
		ORDER BY 1, 2, 3`, scope, projection)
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

func entryClosureHealthy(ctx context.Context, tx pgx.Tx, scope string, e Anchor, b Budgets) (bool, error) {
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

// polarity distinguishes primary rules from incoming modifiers in ReadPolarizedClosure
// (SmashFormal.Optimizations PolarizedClosure).
type polarity uint8

const (
	polRule polarity = iota
	polModifier
)

type polAnchor struct {
	pol polarity
	anc Anchor
}

// ReadPolarizedClosure computes the polarized directed disclosure closure of seeds inside one
// read-only REPEATABLE READ snapshot. Incoming corrects/supplements/supersedes pull in modifiers
// as polModifier without re-expanding outward from those modifiers to other unrelated host rules,
// eliminating shared-modifier bridge contagion while preserving every seed's modifiers,
// prerequisites, and (when a seed is itself a modifier) its direct host rules.
func (s *Store) ReadPolarizedClosure(ctx context.Context, scope string, seeds []Anchor, b Budgets) (Closure, error) {
	if err := checkSeeds(scope, seeds); err != nil {
		return Closure{}, err
	}
	var out Closure
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		st, err := stagePolarized(ctx, tx, scope, seeds, b)
		if err != nil {
			return err
		}
		if w, err := prove(ctx, tx, scope, st.revisions()); err != nil {
			return err
		} else if len(w) > 0 {
			return &WithheldError{Withheld: w}
		}
		c, err := st.closure(seeds, b)
		out = c
		return err
	})
	if err != nil {
		return Closure{}, err
	}
	return out, nil
}

func stagePolarized(ctx context.Context, tx pgx.Tx, scope string, seeds []Anchor, b Budgets) (*staging, error) {
	st := newStaging()
	seedSet := map[Anchor]bool{}
	for _, sd := range seeds {
		seedSet[sd] = true
	}
	seenPol := map[polAnchor]bool{}
	distinctNodes := map[Anchor]bool{}
	var queue []polAnchor

	enqueue := func(p polarity, a Anchor) error {
		pa := polAnchor{pol: p, anc: a}
		if seenPol[pa] {
			return nil
		}
		if !distinctNodes[a] && len(distinctNodes) >= b.Nodes {
			return fmt.Errorf("%w: nodes", ErrBudget)
		}
		distinctNodes[a] = true
		seenPol[pa] = true
		queue = append(queue, pa)
		return nil
	}
	addEdge := func(e Edge) error {
		if st.edges[e] {
			return nil
		}
		if len(st.edges) >= b.Edges {
			return fmt.Errorf("%w: edges", ErrBudget)
		}
		st.edges[e] = true
		return nil
	}
	for _, sd := range seeds {
		if err := enqueue(polRule, sd); err != nil {
			return nil, err
		}
	}

	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		u := cur.anc
		if _, alreadyLoaded := st.nodes[u]; !alreadyLoaded {
			var body string
			err := tx.QueryRow(ctx, `SELECT body FROM pm_entries WHERE scope = $1 AND doc_id = $2 AND revision = $3 AND eid = $4`,
				scope, u.Doc, u.Revision, u.EID).Scan(&body)
			if errors.Is(err, pgx.ErrNoRows) {
				return nil, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: u.Revision, EID: u.EID, Reason: ReasonMissing}}}
			} else if err != nil {
				return nil, err
			}
			var head int
			var headStatus *string
			err = tx.QueryRow(ctx, `SELECT d.head_revision, e.status FROM pm_documents d
				LEFT JOIN pm_entries e ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision AND e.eid = $3
				WHERE d.scope = $1 AND d.doc_id = $2`, scope, u.Doc, u.EID).Scan(&head, &headStatus)
			if err != nil {
				return nil, err
			}
			switch {
			case headStatus == nil:
				return nil, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: u.Revision, EID: u.EID, Reason: ReasonEntryRemoved}}}
			case *headStatus != "active":
				return nil, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: u.Revision, EID: u.EID, Reason: ReasonEntryRetired}}}
			}
			st.docBytes += len(body)
			if st.docBytes > b.DocumentBytes {
				return nil, fmt.Errorf("%w: document bytes", ErrBudget)
			}
			st.nodes[u] = Node{Anchor: u, Body: body, HeadRevision: head, HeadStatus: *headStatus}
		}

		// 1. Outgoing requires from u (-> polRule), local incoming modifiers (-> polModifier),
		//    and if cur.pol == polRule && seedSet[u], outgoing modifiers to host rules (-> polRule).
		allowOutMod := cur.pol == polRule && seedSet[u]
		rows, err := tx.Query(ctx, `SELECT src_eid, kind, dst_doc, dst_revision, dst_eid FROM pm_links
			WHERE scope = $1 AND doc_id = $2 AND revision = $3
			  AND ((src_eid = $4 AND kind = 'requires')
			    OR ($5::bool AND src_eid = $4 AND kind IN ('corrects', 'supplements', 'supersedes'))
			    OR (kind IN ('corrects', 'supplements', 'supersedes') AND dst_doc = $2 AND dst_revision = $3 AND dst_eid = $4))
			ORDER BY src_eid, kind, dst_doc, dst_revision, dst_eid`, scope, u.Doc, u.Revision, u.EID, allowOutMod)
		if err != nil {
			return nil, err
		}
		type stepItem struct {
			edge    Edge
			nextPol polarity
			nextAnc Anchor
		}
		var steps []stepItem
		for rows.Next() {
			var src, kind string
			var dst Anchor
			if err := rows.Scan(&src, &kind, &dst.Doc, &dst.Revision, &dst.EID); err != nil {
				rows.Close()
				return nil, err
			}
			srcAnc := Anchor{Doc: u.Doc, Revision: u.Revision, EID: src}
			e := Edge{Kind: kind, Src: srcAnc, Dst: dst}
			switch {
			case srcAnc == u && kind == Requires:
				steps = append(steps, stepItem{edge: e, nextPol: polRule, nextAnc: dst})
			case dst == u && (kind == Corrects || kind == Supplements || kind == Supersedes):
				steps = append(steps, stepItem{edge: e, nextPol: polModifier, nextAnc: srcAnc})
			case allowOutMod && srcAnc == u:
				steps = append(steps, stepItem{edge: e, nextPol: polRule, nextAnc: dst})
			}
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return nil, err
		}

		// 2. Head incoming modifiers targeting any revision of eid(u) (-> polModifier).
		rows, err = tx.Query(ctx, `SELECT l.doc_id, l.revision, l.src_eid, l.kind, l.dst_revision, (dst_e.eid IS NOT NULL)
			FROM pm_links l
			JOIN pm_documents d ON d.scope = l.scope AND d.doc_id = l.doc_id AND d.head_revision = l.revision
			LEFT JOIN pm_entries dst_e ON dst_e.scope = l.scope AND dst_e.doc_id = l.dst_doc AND dst_e.revision = l.dst_revision AND dst_e.eid = l.dst_eid
			WHERE l.scope = $1 AND l.kind IN ('corrects', 'supplements', 'supersedes') AND l.dst_doc = $2 AND l.dst_eid = $3
			ORDER BY l.doc_id, l.revision, l.src_eid, l.kind, l.dst_revision`, scope, u.Doc, u.EID)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var w Anchor
			var kind string
			var dstRev int
			var dstExists bool
			if err := rows.Scan(&w.Doc, &w.Revision, &w.EID, &kind, &dstRev, &dstExists); err != nil {
				rows.Close()
				return nil, err
			}
			if !dstExists {
				rows.Close()
				return nil, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: dstRev, EID: u.EID, Reason: ReasonMissing}}}
			}
			// Bind the edge onto u's staged anchor when targeting u's stable EID so closure endpoints stay self-contained.
			// Record any pinned older dstRev so provenance reproof checks it too.
			if dstRev != u.Revision {
				st.extraRevs[revKey{Doc: u.Doc, Rev: dstRev}] = true
			}
			steps = append(steps, stepItem{
				edge:    Edge{Kind: kind, Src: w, Dst: u},
				nextPol: polModifier,
				nextAnc: w,
			})
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return nil, err
		}

		for _, s := range steps {
			if err := addEdge(s.edge); err != nil {
				return nil, err
			}
			if err := enqueue(s.nextPol, s.nextAnc); err != nil {
				return nil, err
			}
		}
	}
	return st, nil
}

// ReadClosureFrontier implements the Closure-Safe Supersession Quotient
// (SmashFormal.Optimizations SupersessionQuotient): self-contained supersedes chains are advanced
// in SQL to their maximal active frontier before staging remaining requires/corrects/supplements
// obligations, keeping linear supersession chains O(1) in size across arbitrary multi-month
// horizons while still failing closed if any active frontier revision fails provenance re-proof.
func (s *Store) ReadClosureFrontier(ctx context.Context, scope string, seeds []Anchor, b Budgets) (Closure, error) {
	if err := checkSeeds(scope, seeds); err != nil {
		return Closure{}, err
	}
	var out Closure
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		supMemo := map[Anchor][]Anchor{}
		frontierSeeds, err := resolveSupersedesFrontier(ctx, tx, scope, seeds, supMemo)
		if err != nil {
			return err
		}
		st, err := stageFrontier(ctx, tx, scope, frontierSeeds, b, supMemo)
		if err != nil {
			return err
		}
		if w, err := prove(ctx, tx, scope, st.revisions()); err != nil {
			return err
		} else if len(w) > 0 {
			return &WithheldError{Withheld: w}
		}
		c, err := st.closure(frontierSeeds, b)
		out = c
		return err
	})
	if err != nil {
		return Closure{}, err
	}
	return out, nil
}

// ErrSupersedesCycle is returned when ReadClosureFrontier encounters a cycle in active supersedes links.
var ErrSupersedesCycle = errors.New("pgstore: supersedes cycle")

func resolveSupersedesFrontier(ctx context.Context, tx pgx.Tx, scope string, seeds []Anchor, memo map[Anchor][]Anchor) ([]Anchor, error) {
	seen := map[Anchor]bool{}
	var frontier []Anchor
	for _, sd := range seeds {
		var resolved []Anchor
		if memo != nil {
			resolved = memo[sd]
		}
		if resolved == nil {
			var err error
			resolved, err = resolveOneSupersedesFrontier(ctx, tx, scope, sd)
			if err != nil {
				return nil, err
			}
			if memo != nil {
				memo[sd] = resolved
			}
		}
		for _, a := range resolved {
			if !seen[a] {
				seen[a] = true
				frontier = append(frontier, a)
			}
		}
	}
	return frontier, nil
}

func resolveOneSupersedesFrontier(ctx context.Context, tx pgx.Tx, scope string, sd Anchor) ([]Anchor, error) {
	var exists bool
	if err := tx.QueryRow(ctx, `SELECT EXISTS (
			SELECT 1 FROM pm_entries WHERE scope = $1 AND doc_id = $2 AND revision = $3 AND eid = $4
		)`, scope, sd.Doc, sd.Revision, sd.EID).Scan(&exists); err != nil {
		return nil, err
	}
	if !exists {
		return nil, &WithheldError{Withheld: []Withheld{{Doc: sd.Doc, Revision: sd.Revision, EID: sd.EID, Reason: ReasonMissing}}}
	}
	rows, err := tx.Query(ctx, `
		WITH RECURSIVE sup_cand(doc_id, revision, eid) AS (
			SELECT $2::text, $3::int, $4::text
			UNION
			SELECT l.doc_id, l.revision, l.src_eid
			FROM sup_cand s
			JOIN pm_links l
			  ON l.scope = $1
			 AND l.kind = 'supersedes'
			 AND l.dst_doc = s.doc_id
			 AND l.dst_revision = s.revision
			 AND l.dst_eid = s.eid
			JOIN pm_entries e
			  ON e.scope = l.scope AND e.doc_id = l.doc_id AND e.revision = l.revision AND e.eid = l.src_eid AND e.status = 'active'
			JOIN pm_documents d
			  ON d.scope = l.scope AND d.doc_id = l.doc_id
			WHERE d.head_revision = l.revision OR l.doc_id = s.doc_id
		)
		SELECT DISTINCT l.doc_id, l.revision, l.src_eid,
		       l.dst_doc, l.dst_revision, l.dst_eid,
		       (d.head_revision = l.revision) AS src_is_head
		FROM sup_cand s
		JOIN pm_links l
		  ON l.scope = $1
		 AND l.kind = 'supersedes'
		 AND l.dst_doc = s.doc_id
		 AND l.dst_revision = s.revision
		 AND l.dst_eid = s.eid
		JOIN pm_entries e
		  ON e.scope = l.scope AND e.doc_id = l.doc_id AND e.revision = l.revision AND e.eid = l.src_eid AND e.status = 'active'
		JOIN pm_documents d
		  ON d.scope = l.scope AND d.doc_id = l.doc_id
		WHERE d.head_revision = l.revision OR l.doc_id = s.doc_id`, scope, sd.Doc, sd.Revision, sd.EID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	type supEdge struct {
		src Anchor
		dst Anchor
	}
	var edges []supEdge
	isHead := map[Anchor]bool{}
	revAdj := map[Anchor][]Anchor{}
	for rows.Next() {
		var src, dst Anchor
		var srcIsHead bool
		if err := rows.Scan(&src.Doc, &src.Revision, &src.EID, &dst.Doc, &dst.Revision, &dst.EID, &srcIsHead); err != nil {
			return nil, err
		}
		edges = append(edges, supEdge{src: src, dst: dst})
		if srcIsHead {
			isHead[src] = true
		}
		revAdj[src] = append(revAdj[src], dst)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	// Prune non-head same-doc dead-ends that cannot reach any active head revision
	// (either in the same document or via a cross-document head superseder).
	canReachHead := map[Anchor]bool{}
	var revQueue []Anchor
	for h := range isHead {
		canReachHead[h] = true
		revQueue = append(revQueue, h)
	}
	for len(revQueue) > 0 {
		cur := revQueue[0]
		revQueue = revQueue[1:]
		for _, prev := range revAdj[cur] {
			if !canReachHead[prev] {
				canReachHead[prev] = true
				revQueue = append(revQueue, prev)
			}
		}
	}

	fwd := map[Anchor][]Anchor{}
	for _, e := range edges {
		if !canReachHead[e.src] {
			continue
		}
		fwd[e.dst] = append(fwd[e.dst], e.src)
	}
	for k, nexts := range fwd {
		sort.Slice(nexts, func(i, j int) bool { return less(nexts[i], nexts[j]) })
		fwd[k] = nexts
	}

	// 3-color DFS across all valid reachable supersedes edges detects any reachable cycle
	// (including Y-shaped branches alongside healthy terminals) and collects maximal frontiers.
	const (
		unvisited uint8 = 0
		visiting  uint8 = 1
		done      uint8 = 2
	)
	color := map[Anchor]uint8{}
	var frontier []Anchor
	var dfs func(u Anchor) error
	dfs = func(u Anchor) error {
		color[u] = visiting
		nexts := fwd[u]
		if len(nexts) == 0 {
			frontier = append(frontier, u)
		}
		for _, v := range nexts {
			switch color[v] {
			case visiting:
				return fmt.Errorf("%w: %s", ErrSupersedesCycle, sd)
			case unvisited:
				if err := dfs(v); err != nil {
					return err
				}
			}
		}
		color[u] = done
		return nil
	}
	if err := dfs(sd); err != nil {
		return nil, err
	}
	sort.Slice(frontier, func(i, j int) bool { return less(frontier[i], frontier[j]) })
	return frontier, nil
}

// stageFrontier stages requires/corrects/supplements from maximal active frontier anchors without
// dragging superseded historical ancestors back into the delivered payload.
func stageFrontier(ctx context.Context, tx pgx.Tx, scope string, frontierSeeds []Anchor, b Budgets, supMemo map[Anchor][]Anchor) (*staging, error) {
	st := newStaging()
	queued := map[Anchor]bool{}
	var queue []Anchor
	enqueue := func(a Anchor) error {
		if queued[a] {
			return nil
		}
		if len(queued) >= b.Nodes {
			return fmt.Errorf("%w: nodes", ErrBudget)
		}
		queued[a] = true
		queue = append(queue, a)
		return nil
	}
	addEdge := func(e Edge) error {
		if st.edges[e] {
			return nil
		}
		if len(st.edges) >= b.Edges {
			return fmt.Errorf("%w: edges", ErrBudget)
		}
		st.edges[e] = true
		return nil
	}
	for _, sd := range frontierSeeds {
		if err := enqueue(sd); err != nil {
			return nil, err
		}
	}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		var body string
		err := tx.QueryRow(ctx, `SELECT body FROM pm_entries WHERE scope = $1 AND doc_id = $2 AND revision = $3 AND eid = $4`,
			scope, u.Doc, u.Revision, u.EID).Scan(&body)
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: u.Revision, EID: u.EID, Reason: ReasonMissing}}}
		} else if err != nil {
			return nil, err
		}
		var head int
		var headStatus *string
		err = tx.QueryRow(ctx, `SELECT d.head_revision, e.status FROM pm_documents d
			LEFT JOIN pm_entries e ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision AND e.eid = $3
			WHERE d.scope = $1 AND d.doc_id = $2`, scope, u.Doc, u.EID).Scan(&head, &headStatus)
		if err != nil {
			return nil, err
		}
		switch {
		case headStatus == nil:
			return nil, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: u.Revision, EID: u.EID, Reason: ReasonEntryRemoved}}}
		case *headStatus != "active":
			return nil, &WithheldError{Withheld: []Withheld{{Doc: u.Doc, Revision: u.Revision, EID: u.EID, Reason: ReasonEntryRetired}}}
		}
		st.docBytes += len(body)
		if st.docBytes > b.DocumentBytes {
			return nil, fmt.Errorf("%w: document bytes", ErrBudget)
		}
		st.nodes[u] = Node{Anchor: u, Body: body, HeadRevision: head, HeadStatus: *headStatus}

		rows, err := tx.Query(ctx, `SELECT src_eid, kind, dst_doc, dst_revision, dst_eid FROM pm_links
			WHERE scope = $1 AND doc_id = $2 AND revision = $3
			  AND ((src_eid = $4 AND kind IN ('requires', 'corrects', 'supplements'))
			    OR (kind IN ('corrects', 'supplements') AND dst_doc = $2 AND dst_revision = $3 AND dst_eid = $4))
			ORDER BY src_eid, kind, dst_doc, dst_revision, dst_eid`, scope, u.Doc, u.Revision, u.EID)
		if err != nil {
			return nil, err
		}
		var local []Edge
		for rows.Next() {
			var src, kind string
			var dst Anchor
			if err := rows.Scan(&src, &kind, &dst.Doc, &dst.Revision, &dst.EID); err != nil {
				rows.Close()
				return nil, err
			}
			local = append(local, Edge{Kind: kind, Src: Anchor{Doc: u.Doc, Revision: u.Revision, EID: src}, Dst: dst})
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return nil, err
		}
		rows, err = tx.Query(ctx, `SELECT l.doc_id, l.revision, l.src_eid, l.kind, l.dst_revision FROM pm_links l
			JOIN pm_documents d ON d.scope = l.scope AND d.doc_id = l.doc_id AND d.head_revision = l.revision
			WHERE l.scope = $1 AND l.kind IN ('corrects', 'supplements') AND l.dst_doc = $2 AND l.dst_eid = $3
			ORDER BY l.doc_id, l.revision, l.src_eid, l.kind, l.dst_revision`, scope, u.Doc, u.EID)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var w Anchor
			var kind string
			var dstRev int
			if err := rows.Scan(&w.Doc, &w.Revision, &w.EID, &kind, &dstRev); err != nil {
				rows.Close()
				return nil, err
			}
			local = append(local, Edge{Kind: kind, Src: w, Dst: Anchor{Doc: u.Doc, Revision: dstRev, EID: u.EID}})
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return nil, err
		}
		for _, e := range local {
			srcResolved, err := resolveSupersedesFrontier(ctx, tx, scope, []Anchor{e.Src}, supMemo)
			if err != nil {
				return nil, err
			}
			dstResolved, err := resolveSupersedesFrontier(ctx, tx, scope, []Anchor{e.Dst}, supMemo)
			if err != nil {
				return nil, err
			}
			for _, r := range srcResolved {
				if err := enqueue(r); err != nil {
					return nil, err
				}
			}
			for _, r := range dstResolved {
				if err := enqueue(r); err != nil {
					return nil, err
				}
			}
			for _, src := range srcResolved {
				for _, dst := range dstResolved {
					if src == dst && e.Src != e.Dst {
						continue
					}
					if err := addEdge(Edge{Kind: e.Kind, Src: src, Dst: dst}); err != nil {
						return nil, err
					}
				}
			}
		}
	}
	return st, nil
}
