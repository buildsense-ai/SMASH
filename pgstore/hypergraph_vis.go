package pgstore

import (
	"context"
	"errors"
	"fmt"
	"sort"

	"github.com/jackc/pgx/v5"
)

// HyperedgeVisSpec encodes Vis(m) incrementally relative to an earlier hyperedge in the same session:
//
//	Vis(m) = ((Vis(BaseEdgeID) U (Out(BaseEdgeID) if IncludeBaseOut)) \ Del) U Add
//
// BaseEdgeID must reference an already-committed hyperedge in the same (scope, session_id) with
// strictly smaller step_idx. When Hyperedge.VisSpec is non-nil, Hyperedge.Vis must be empty.
type HyperedgeVisSpec struct {
	BaseEdgeID     string   `json:"base_edge_id"`
	IncludeBaseOut bool     `json:"include_base_out,omitempty"`
	Add            []string `json:"add,omitempty"`
	Del            []string `json:"del,omitempty"`
}

// VisCompactUpgradeSQL idempotently upgrades an existing pre-compact pm_* schema in place,
// adding pm_hg_vis_specs, pm_hg_vis_deltas, immutability/causal triggers, pm_hg_edge_vis(),
// and pm_hg_vis_effective without locking or mutating pm_hg_vis or pm_hg_artifacts.
const VisCompactUpgradeSQL = `
CREATE TABLE IF NOT EXISTS pm_hg_vis_specs (
    scope            text    NOT NULL,
    session_id       text    NOT NULL,
    edge_id          text    NOT NULL,
    base_edge_id     text    NOT NULL,
    include_base_out boolean NOT NULL DEFAULT false,
    PRIMARY KEY (scope, session_id, edge_id),
    CHECK (base_edge_id <> edge_id),
    FOREIGN KEY (scope, session_id, edge_id) REFERENCES pm_hg_hyperedges (scope, session_id, edge_id),
    FOREIGN KEY (scope, session_id, base_edge_id) REFERENCES pm_hg_hyperedges (scope, session_id, edge_id)
);

CREATE TABLE IF NOT EXISTS pm_hg_vis_deltas (
    scope       text NOT NULL,
    session_id  text NOT NULL,
    edge_id     text NOT NULL,
    artifact_id text NOT NULL,
    op          text NOT NULL CHECK (op IN ('add', 'del')),
    PRIMARY KEY (scope, session_id, edge_id, artifact_id),
    FOREIGN KEY (scope, session_id, edge_id) REFERENCES pm_hg_vis_specs (scope, session_id, edge_id),
    FOREIGN KEY (scope, session_id, artifact_id) REFERENCES pm_hg_artifacts (scope, session_id, artifact_id)
);

CREATE OR REPLACE FUNCTION pm_hg_vis_spec_check() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    edge_step int;
    base_step int;
BEGIN
    SELECT step_idx INTO edge_step FROM pm_hg_hyperedges
    WHERE scope = NEW.scope AND session_id = NEW.session_id AND edge_id = NEW.edge_id;
    SELECT step_idx INTO base_step FROM pm_hg_hyperedges
    WHERE scope = NEW.scope AND session_id = NEW.session_id AND edge_id = NEW.base_edge_id;
    IF base_step IS NULL OR edge_step IS NULL OR base_step >= edge_step THEN
        RAISE EXCEPTION 'pledgemem: vis spec base_edge_id % (step %) must precede edge_id % (step %)',
            NEW.base_edge_id, base_step, NEW.edge_id, edge_step
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_trigger
        WHERE tgname = 'pm_hg_vis_specs_immutable'
          AND tgrelid = 'pm_hg_vis_specs'::regclass
    ) THEN
        CREATE TRIGGER pm_hg_vis_specs_immutable
            BEFORE UPDATE OR DELETE ON pm_hg_vis_specs
            FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_trigger
        WHERE tgname = 'pm_hg_vis_deltas_immutable'
          AND tgrelid = 'pm_hg_vis_deltas'::regclass
    ) THEN
        CREATE TRIGGER pm_hg_vis_deltas_immutable
            BEFORE UPDATE OR DELETE ON pm_hg_vis_deltas
            FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_trigger
        WHERE tgname = 'pm_hg_vis_specs_causal'
          AND tgrelid = 'pm_hg_vis_specs'::regclass
    ) THEN
        CREATE TRIGGER pm_hg_vis_specs_causal
            BEFORE INSERT ON pm_hg_vis_specs
            FOR EACH ROW EXECUTE FUNCTION pm_hg_vis_spec_check();
    END IF;
END $$;

CREATE OR REPLACE FUNCTION pm_hg_edge_vis(p_scope text, p_session text, p_edge text)
RETURNS TABLE (artifact_id text) LANGUAGE sql STABLE AS $$
    WITH RECURSIVE chain AS (
        SELECT p_edge AS cur_edge_id,
               s.base_edge_id,
               COALESCE(s.include_base_out, false) AS include_base_out,
               (s.edge_id IS NOT NULL) AS has_spec,
               0 AS depth
        FROM (SELECT 1) _seed
        LEFT JOIN pm_hg_vis_specs s
          ON s.scope = p_scope AND s.session_id = p_session AND s.edge_id = p_edge
        UNION ALL
        SELECT c.base_edge_id AS cur_edge_id,
               s.base_edge_id,
               COALESCE(s.include_base_out, false) AS include_base_out,
               (s.edge_id IS NOT NULL) AS has_spec,
               c.depth + 1
        FROM chain c
        LEFT JOIN pm_hg_vis_specs s
          ON s.scope = p_scope AND s.session_id = p_session AND s.edge_id = c.base_edge_id
        WHERE c.base_edge_id IS NOT NULL
    ),
    events AS (
        SELECT v.artifact_id, 'add'::text AS op, c.depth, 0 AS prio
        FROM chain c
        JOIN pm_hg_vis v
          ON v.scope = p_scope AND v.session_id = p_session AND v.edge_id = c.cur_edge_id
        WHERE NOT c.has_spec
        UNION ALL
        SELECT d.artifact_id, d.op, c.depth,
               CASE WHEN d.op = 'add' THEN 0 ELSE 1 END AS prio
        FROM chain c
        JOIN pm_hg_vis_deltas d
          ON d.scope = p_scope AND d.session_id = p_session AND d.edge_id = c.cur_edge_id
        WHERE c.has_spec
        UNION ALL
        SELECT o.artifact_id, 'add'::text AS op, c.depth, 2 AS prio
        FROM chain c
        JOIN pm_hg_out o
          ON o.scope = p_scope AND o.session_id = p_session AND o.edge_id = c.base_edge_id
        WHERE c.has_spec AND c.include_base_out AND c.base_edge_id IS NOT NULL
    ),
    latest AS (
        SELECT DISTINCT ON (artifact_id) artifact_id, op
        FROM events
        ORDER BY artifact_id, depth ASC, prio ASC
    )
    SELECT artifact_id
    FROM latest
    WHERE op = 'add'
    ORDER BY artifact_id;
$$;

CREATE OR REPLACE VIEW pm_hg_vis_effective AS
SELECT h.scope, h.session_id, h.edge_id, v.artifact_id
FROM pm_hg_hyperedges h
CROSS JOIN LATERAL pm_hg_edge_vis(h.scope, h.session_id, h.edge_id) v;
`

// UpgradeVisCompactSchema idempotently adds the compact visibility schema objects to an existing DB.
func (s *Store) UpgradeVisCompactSchema(ctx context.Context) error {
	_, err := s.db.Exec(ctx, VisCompactUpgradeSQL)
	return err
}

func hasCompactVisTablesTx(ctx context.Context, tx pgx.Tx) (bool, error) {
	var ok bool
	err := tx.QueryRow(ctx, `SELECT to_regclass('pm_hg_vis_specs') IS NOT NULL AND to_regclass('pm_hg_vis_deltas') IS NOT NULL`).Scan(&ok)
	return ok, err
}

type visSpecNode struct {
	hasSpec        bool
	baseEdgeID     string
	includeBaseOut bool
	explicit       []string
	adds           []string
	dels           []string
}

// visGraph holds the compact + explicit visibility definitions for a subset of edges (or a whole session)
// and resolves exact Vis(edge) sets in topological order without redundant DB round-trips.
type visGraph struct {
	nodes   map[string]*visSpecNode
	baseOut map[string][]string
}

func newVisGraph() *visGraph {
	return &visGraph{
		nodes:   map[string]*visSpecNode{},
		baseOut: map[string][]string{},
	}
}

func (g *visGraph) ensure(edgeID string) *visSpecNode {
	n := g.nodes[edgeID]
	if n == nil {
		n = &visSpecNode{}
		g.nodes[edgeID] = n
	}
	return n
}

// resolveRequested computes exact sorted Vis(eid) for each requested edgeID.
// For unshared linear ancestors (referenced by only one child and not directly requested),
// it transfers map ownership in place instead of cloning O(N) maps along deep chains.
func (g *visGraph) resolveRequested(edgeIDs []string) (map[string][]string, error) {
	reqSet := make(map[string]bool, len(edgeIDs))
	for _, eid := range edgeIDs {
		reqSet[eid] = true
	}
	useCount := make(map[string]int, len(g.nodes))
	for _, eid := range edgeIDs {
		useCount[eid]++
	}
	// Count child references only for nodes reachable from edgeIDs.
	reachable := make(map[string]bool, len(g.nodes))
	var mark func(eid string)
	mark = func(eid string) {
		if reachable[eid] {
			return
		}
		reachable[eid] = true
		n := g.nodes[eid]
		if n != nil && n.hasSpec && n.baseEdgeID != "" {
			useCount[n.baseEdgeID]++
			mark(n.baseEdgeID)
		}
	}
	for _, eid := range edgeIDs {
		mark(eid)
	}

	memo := make(map[string]map[string]struct{}, len(edgeIDs))
	visiting := map[string]bool{}
	var eval func(eid string) (map[string]struct{}, error)
	eval = func(eid string) (map[string]struct{}, error) {
		if s, ok := memo[eid]; ok {
			return s, nil
		}
		if visiting[eid] {
			return nil, fmt.Errorf("pgstore: vis spec cycle detected at edge %s", eid)
		}
		n := g.nodes[eid]
		if n == nil {
			res := map[string]struct{}{}
			if useCount[eid] > 1 || reqSet[eid] {
				memo[eid] = res
			}
			return res, nil
		}
		if !n.hasSpec {
			res := make(map[string]struct{}, len(n.explicit))
			for _, a := range n.explicit {
				res[a] = struct{}{}
			}
			if useCount[eid] > 1 || reqSet[eid] {
				memo[eid] = res
			}
			return res, nil
		}
		visiting[eid] = true
		baseSet, err := eval(n.baseEdgeID)
		delete(visiting, eid)
		if err != nil {
			return nil, err
		}
		var res map[string]struct{}
		if useCount[n.baseEdgeID] == 1 && !reqSet[n.baseEdgeID] {
			// Transfer map ownership directly — zero copy!
			res = baseSet
		} else {
			extra := len(n.adds)
			if n.includeBaseOut {
				extra += len(g.baseOut[n.baseEdgeID])
			}
			res = make(map[string]struct{}, len(baseSet)+extra)
			for a := range baseSet {
				res[a] = struct{}{}
			}
		}
		if n.includeBaseOut {
			for _, a := range g.baseOut[n.baseEdgeID] {
				res[a] = struct{}{}
			}
		}
		for _, a := range n.dels {
			delete(res, a)
		}
		for _, a := range n.adds {
			res[a] = struct{}{}
		}
		if useCount[eid] > 1 || reqSet[eid] {
			memo[eid] = res
		}
		return res, nil
	}

	out := make(map[string][]string, len(edgeIDs))
	for _, eid := range edgeIDs {
		if _, done := out[eid]; done {
			continue
		}
		set, err := eval(eid)
		if err != nil {
			return nil, err
		}
		if len(set) == 0 {
			out[eid] = nil
			continue
		}
		list := make([]string, 0, len(set))
		for a := range set {
			list = append(list, a)
		}
		sort.Strings(list)
		out[eid] = list
	}
	return out, nil
}
func (g *visGraph) resolveSet(edgeID string, memo map[string]map[string]struct{}, visiting map[string]bool) (map[string]struct{}, error) {
	if s, ok := memo[edgeID]; ok {
		return s, nil
	}
	if visiting[edgeID] {
		return nil, fmt.Errorf("pgstore: vis spec cycle detected at edge %s", edgeID)
	}
	n := g.nodes[edgeID]
	if n == nil {
		empty := map[string]struct{}{}
		memo[edgeID] = empty
		return empty, nil
	}
	if !n.hasSpec {
		res := make(map[string]struct{}, len(n.explicit))
		for _, a := range n.explicit {
			res[a] = struct{}{}
		}
		memo[edgeID] = res
		return res, nil
	}
	visiting[edgeID] = true
	baseSet, err := g.resolveSet(n.baseEdgeID, memo, visiting)
	delete(visiting, edgeID)
	if err != nil {
		return nil, err
	}
	extra := len(n.adds)
	if n.includeBaseOut {
		extra += len(g.baseOut[n.baseEdgeID])
	}
	res := make(map[string]struct{}, len(baseSet)+extra)
	for a := range baseSet {
		res[a] = struct{}{}
	}
	if n.includeBaseOut {
		for _, a := range g.baseOut[n.baseEdgeID] {
			res[a] = struct{}{}
		}
	}
	for _, a := range n.dels {
		delete(res, a)
	}
	for _, a := range n.adds {
		res[a] = struct{}{}
	}
	memo[edgeID] = res
	return res, nil
}

// walkEdgeVis invokes visit for every artifact in Vis(edgeID) \ blocked.
// Because cleanEdge tracks edges whose ENTIRE Vis(e) has already been visited,
// traversing a linear chain of N edges during Backtrace takes O(N) total work instead of O(N^2).
func (g *visGraph) walkEdgeVis(edgeID string, blocked map[string]struct{}, cleanEdge map[string]bool, visit func(string) error) error {
	if cleanEdge[edgeID] {
		return nil
	}
	n := g.nodes[edgeID]
	if n == nil {
		if len(blocked) == 0 {
			cleanEdge[edgeID] = true
		}
		return nil
	}
	if len(blocked) == 0 {
		cleanEdge[edgeID] = true
	}
	if !n.hasSpec {
		for _, a := range n.explicit {
			if _, skip := blocked[a]; skip {
				continue
			}
			if err := visit(a); err != nil {
				return err
			}
		}
		return nil
	}
	for _, a := range n.adds {
		if _, skip := blocked[a]; skip {
			continue
		}
		if err := visit(a); err != nil {
			return err
		}
	}
	nextBlocked := blocked
	if len(n.dels) > 0 {
		nextBlocked = make(map[string]struct{}, len(blocked)+len(n.dels))
		for k := range blocked {
			nextBlocked[k] = struct{}{}
		}
		for _, d := range n.dels {
			nextBlocked[d] = struct{}{}
		}
	}
	if n.includeBaseOut {
		for _, a := range g.baseOut[n.baseEdgeID] {
			if _, skip := nextBlocked[a]; skip {
				continue
			}
			if err := visit(a); err != nil {
				return err
			}
		}
	}
	if n.baseEdgeID != "" {
		return g.walkEdgeVis(n.baseEdgeID, nextBlocked, cleanEdge, visit)
	}
	return nil
}

// loadHyperedgeVisGraphTx loads the minimal ancestor visGraph needed to expand edgeIDs in one SQL round-trip.
func loadHyperedgeVisGraphTx(ctx context.Context, tx pgx.Tx, scope, session string, edgeIDs []string) (*visGraph, error) {
	g := newVisGraph()
	if len(edgeIDs) == 0 {
		return g, nil
	}
	hasCompact, err := hasCompactVisTablesTx(ctx, tx)
	if err != nil {
		return nil, err
	}
	if !hasCompact {
		rows, err := tx.Query(ctx, `SELECT edge_id, artifact_id FROM pm_hg_vis
			WHERE scope = $1 AND session_id = $2 AND edge_id = ANY($3)
			ORDER BY edge_id, artifact_id`, scope, session, edgeIDs)
		if err != nil {
			return nil, err
		}
		defer rows.Close()
		for rows.Next() {
			var eid, aid string
			if err := rows.Scan(&eid, &aid); err != nil {
				return nil, err
			}
			n := g.ensure(eid)
			n.explicit = append(n.explicit, aid)
		}
		return g, rows.Err()
	}

	rows, err := tx.Query(ctx, `
		WITH RECURSIVE req(edge_id) AS (
			SELECT DISTINCT unnest($3::text[])
		),
		chain AS (
			SELECT r.edge_id,
			       s.base_edge_id,
			       COALESCE(s.include_base_out, false) AS include_base_out,
			       (s.edge_id IS NOT NULL) AS has_spec
			FROM req r
			LEFT JOIN pm_hg_vis_specs s
			  ON s.scope = $1 AND s.session_id = $2 AND s.edge_id = r.edge_id
			UNION
			SELECT c.base_edge_id AS edge_id,
			       s.base_edge_id,
			       COALESCE(s.include_base_out, false) AS include_base_out,
			       (s.edge_id IS NOT NULL) AS has_spec
			FROM chain c
			LEFT JOIN pm_hg_vis_specs s
			  ON s.scope = $1 AND s.session_id = $2 AND s.edge_id = c.base_edge_id
			WHERE c.base_edge_id IS NOT NULL
		)
		SELECT 0 AS kind, c.edge_id, COALESCE(c.base_edge_id, '') AS ref_id,
		       CASE WHEN c.has_spec AND c.include_base_out THEN '1'
		            WHEN c.has_spec THEN '0'
		            ELSE 'legacy' END AS flag
		FROM chain c
		UNION ALL
		SELECT 1 AS kind, v.edge_id, v.artifact_id AS ref_id, 'add' AS flag
		FROM pm_hg_vis v
		JOIN chain c ON c.edge_id = v.edge_id AND NOT c.has_spec
		WHERE v.scope = $1 AND v.session_id = $2
		UNION ALL
		SELECT 2 AS kind, d.edge_id, d.artifact_id AS ref_id, d.op AS flag
		FROM pm_hg_vis_deltas d
		JOIN chain c ON c.edge_id = d.edge_id AND c.has_spec
		WHERE d.scope = $1 AND d.session_id = $2
		UNION ALL
		SELECT 3 AS kind, o.edge_id, o.artifact_id AS ref_id, 'out' AS flag
		FROM pm_hg_out o
		WHERE o.scope = $1 AND o.session_id = $2
		  AND o.edge_id IN (SELECT DISTINCT base_edge_id FROM chain WHERE has_spec AND include_base_out AND base_edge_id IS NOT NULL)`,
		scope, session, edgeIDs)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var kind int
		var eid, refID, flag string
		if err := rows.Scan(&kind, &eid, &refID, &flag); err != nil {
			return nil, err
		}
		switch kind {
		case 0:
			n := g.ensure(eid)
			if flag != "legacy" {
				n.hasSpec = true
				n.baseEdgeID = refID
				n.includeBaseOut = (flag == "1")
			}
		case 1:
			n := g.ensure(eid)
			n.explicit = append(n.explicit, refID)
		case 2:
			n := g.ensure(eid)
			if flag == "del" {
				n.dels = append(n.dels, refID)
			} else {
				n.adds = append(n.adds, refID)
			}
		case 3:
			g.baseOut[eid] = append(g.baseOut[eid], refID)
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return g, nil
}

// loadSessionVisGraphTx loads the complete visibility graph for one session in one SQL round-trip.
// Returns (nil, false, nil) if the session has zero compact specs and caller prefers lazy legacy reads.
func loadSessionVisGraphTx(ctx context.Context, tx pgx.Tx, scope, session string, requireCompact bool) (*visGraph, bool, error) {
	hasCompactTables, err := hasCompactVisTablesTx(ctx, tx)
	if err != nil {
		return nil, false, err
	}
	if !hasCompactTables {
		if requireCompact {
			return nil, false, nil
		}
		g := newVisGraph()
		rows, err := tx.Query(ctx, `SELECT edge_id, artifact_id FROM pm_hg_vis
			WHERE scope = $1 AND session_id = $2 ORDER BY edge_id, artifact_id`, scope, session)
		if err != nil {
			return nil, false, err
		}
		defer rows.Close()
		for rows.Next() {
			var eid, aid string
			if err := rows.Scan(&eid, &aid); err != nil {
				return nil, false, err
			}
			n := g.ensure(eid)
			n.explicit = append(n.explicit, aid)
		}
		return g, false, rows.Err()
	}

	if requireCompact {
		var hasSessionSpecs bool
		if err := tx.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM pm_hg_vis_specs WHERE scope = $1 AND session_id = $2)`,
			scope, session).Scan(&hasSessionSpecs); err != nil {
			return nil, false, err
		}
		if !hasSessionSpecs {
			return nil, false, nil
		}
	}

	g := newVisGraph()
	rows, err := tx.Query(ctx, `
		WITH specs AS (
			SELECT edge_id, base_edge_id, include_base_out
			FROM pm_hg_vis_specs
			WHERE scope = $1 AND session_id = $2
		)
		SELECT 0 AS kind, s.edge_id, s.base_edge_id AS ref_id,
		       CASE WHEN s.include_base_out THEN '1' ELSE '0' END AS flag
		FROM specs s
		UNION ALL
		SELECT 1 AS kind, v.edge_id, v.artifact_id AS ref_id, 'add' AS flag
		FROM pm_hg_vis v
		WHERE v.scope = $1 AND v.session_id = $2
		  AND NOT EXISTS (SELECT 1 FROM specs s WHERE s.edge_id = v.edge_id)
		UNION ALL
		SELECT 2 AS kind, d.edge_id, d.artifact_id AS ref_id, d.op AS flag
		FROM pm_hg_vis_deltas d
		WHERE d.scope = $1 AND d.session_id = $2
		UNION ALL
		SELECT 3 AS kind, o.edge_id, o.artifact_id AS ref_id, 'out' AS flag
		FROM pm_hg_out o
		WHERE o.scope = $1 AND o.session_id = $2
		  AND o.edge_id IN (SELECT DISTINCT base_edge_id FROM specs WHERE include_base_out)`,
		scope, session)
	if err != nil {
		return nil, false, err
	}
	defer rows.Close()
	hasSpecs := false
	for rows.Next() {
		var kind int
		var eid, refID, flag string
		if err := rows.Scan(&kind, &eid, &refID, &flag); err != nil {
			return nil, false, err
		}
		switch kind {
		case 0:
			hasSpecs = true
			n := g.ensure(eid)
			n.hasSpec = true
			n.baseEdgeID = refID
			n.includeBaseOut = (flag == "1")
		case 1:
			n := g.ensure(eid)
			n.explicit = append(n.explicit, refID)
		case 2:
			n := g.ensure(eid)
			if flag == "del" {
				n.dels = append(n.dels, refID)
			} else {
				n.adds = append(n.adds, refID)
			}
		case 3:
			g.baseOut[eid] = append(g.baseOut[eid], refID)
		}
	}
	if err := rows.Err(); err != nil {
		return nil, false, err
	}
	for _, n := range g.nodes {
		if len(n.explicit) > 1 {
			sort.Strings(n.explicit)
		}
		if len(n.adds) > 1 {
			sort.Strings(n.adds)
		}
		if len(n.dels) > 1 {
			sort.Strings(n.dels)
		}
	}
	for eid, outs := range g.baseOut {
		if len(outs) > 1 {
			sort.Strings(outs)
			g.baseOut[eid] = outs
		}
	}
	return g, hasSpecs, nil
}

func loadHyperedgeVisTx(ctx context.Context, tx pgx.Tx, scope, session string, edgeIDs []string) (map[string][]string, error) {
	if len(edgeIDs) == 0 {
		return map[string][]string{}, nil
	}
	g, err := loadHyperedgeVisGraphTx(ctx, tx, scope, session, edgeIDs)
	if err != nil {
		return nil, err
	}
	return g.resolveRequested(edgeIDs)
}

// HyperedgeVis resolves the exact effective Vis(m) artifact IDs (sorted lexicographically)
// for each requested edgeID in (scope, session), transparently supporting both compact
// (pm_hg_vis_specs + pm_hg_vis_deltas) and legacy/explicit (pm_hg_vis) storage.
func (s *Store) HyperedgeVis(ctx context.Context, scope, session string, edgeIDs []string) (map[string][]string, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	if session == "" {
		return nil, errors.New("pgstore: empty session")
	}
	if len(edgeIDs) == 0 {
		return map[string][]string{}, nil
	}
	var res map[string][]string
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		var err error
		res, err = loadHyperedgeVisTx(ctx, tx, scope, session, edgeIDs)
		return err
	})
	if err != nil {
		return nil, err
	}
	return res, nil
}

// SessionVis resolves the exact effective Vis(m) artifact IDs (sorted lexicographically)
// for all hyperedges in (scope, session) inside one REPEATABLE READ snapshot.
func (s *Store) SessionVis(ctx context.Context, scope, session string) (map[string][]string, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	if session == "" {
		return nil, errors.New("pgstore: empty session")
	}
	var res map[string][]string
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		g, _, err := loadSessionVisGraphTx(ctx, tx, scope, session, false)
		if err != nil {
			return err
		}
		res = make(map[string][]string, len(g.nodes))
		memo := make(map[string]map[string]struct{}, len(g.nodes))
		visiting := map[string]bool{}
		for eid := range g.nodes {
			set, err := g.resolveSet(eid, memo, visiting)
			if err != nil {
				return err
			}
			if len(set) == 0 {
				continue
			}
			list := make([]string, 0, len(set))
			for a := range set {
				list = append(list, a)
			}
			sort.Strings(list)
			res[eid] = list
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return res, nil
}

// chooseBestCompactSpecTx searches recent earlier hyperedges in (scope, session) and selects the
// compact representation with strictly fewer physical rows than explicit len(visList).
// Returns (nil, nil) when explicit pm_hg_vis storage is already optimal (safe fallback).
func chooseBestCompactSpecTx(ctx context.Context, tx pgx.Tx, scope, session string, step int, branchState string, visList []string) (*HyperedgeVisSpec, error) {
	if len(visList) <= 1 {
		return nil, nil
	}
	// Find up to 4 candidate bases: prioritize latest matching branch_state, plus latest overall,
	// and also include the producer hyperedge of the highest-step artifact in visList (which finds
	// the exact fork parent across interleaved branches!).
	rows, err := tx.Query(ctx, `
		WITH vis_prod AS (
			SELECT o.edge_id, h.step_idx, h.branch_state, 0 AS prio
			FROM pm_hg_out o
			JOIN pm_hg_hyperedges h ON h.scope = o.scope AND h.session_id = o.session_id AND h.edge_id = o.edge_id
			WHERE o.scope = $1 AND o.session_id = $2 AND h.step_idx < $3
			  AND (
			      o.artifact_id = ANY($5)
			      OR EXISTS (
			          SELECT 1 FROM pm_hg_fn_edges f
			          WHERE f.scope = o.scope AND f.session_id = o.session_id
			            AND f.call_id = o.artifact_id AND f.return_id = ANY($5)
			      )
			  )
			ORDER BY h.step_idx DESC, o.edge_id DESC
			LIMIT 2
		),
		recent AS (
			SELECT edge_id, step_idx, branch_state, 1 AS prio
			FROM pm_hg_hyperedges
			WHERE scope = $1 AND session_id = $2 AND step_idx < $3
			ORDER BY (branch_state = $4) DESC, step_idx DESC, edge_id DESC
			LIMIT 4
		),
		combined AS (
			SELECT DISTINCT ON (edge_id) edge_id, step_idx, branch_state, prio
			FROM (SELECT * FROM vis_prod UNION ALL SELECT * FROM recent) u
			ORDER BY edge_id, prio ASC
		)
		SELECT edge_id FROM combined
		ORDER BY prio ASC, (branch_state = $4) DESC, step_idx DESC, edge_id DESC
		LIMIT 6`,
		scope, session, step, branchState, visList)
	if err != nil {
		return nil, err
	}
	var cands []string
	for rows.Next() {
		var eid string
		if err := rows.Scan(&eid); err != nil {
			rows.Close()
			return nil, err
		}
		cands = append(cands, eid)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if len(cands) == 0 {
		return nil, nil
	}

	candVis, err := loadHyperedgeVisTx(ctx, tx, scope, session, cands)
	if err != nil {
		return nil, err
	}
	candOut := make(map[string][]string, len(cands))
	oRows, err := tx.Query(ctx, `SELECT edge_id, artifact_id FROM pm_hg_out
		WHERE scope = $1 AND session_id = $2 AND edge_id = ANY($3)`,
		scope, session, cands)
	if err != nil {
		return nil, err
	}
	for oRows.Next() {
		var eid, aid string
		if err := oRows.Scan(&eid, &aid); err != nil {
			oRows.Close()
			return nil, err
		}
		candOut[eid] = append(candOut[eid], aid)
	}
	oRows.Close()
	if err := oRows.Err(); err != nil {
		return nil, err
	}

	target := make(map[string]struct{}, len(visList))
	for _, v := range visList {
		target[v] = struct{}{}
	}

	bestCost := len(visList) // strict improvement required: 1 + len(add) + len(del) < len(visList)
	var best *HyperedgeVisSpec

	for _, cand := range cands {
		baseVis := candVis[cand]
		outs := candOut[cand]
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
			for _, v := range visList {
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
				best = &HyperedgeVisSpec{
					BaseEdgeID:     cand,
					IncludeBaseOut: includeOut,
					Add:            adds,
					Del:            dels,
				}
				if bestCost == 1 {
					return best, nil
				}
			}
		}
	}
	return best, nil
}
