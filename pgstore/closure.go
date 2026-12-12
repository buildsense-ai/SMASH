package pgstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"

	"github.com/jackc/pgx/v5"
)

// Budgets bound one closure read (Algorithm 1, B_V, B_E, B_doc, B_bytes).
type Budgets struct {
	Nodes         int // distinct pinned entries staged
	Edges         int // distinct edges staged
	DocumentBytes int // entry bytes fetched while staging
	EncodedBytes  int // the serialized closure
}

// DefaultBudgets match the reference encoder's defaults (core/knowledge DefaultGraph*Budget).
func DefaultBudgets() Budgets {
	return Budgets{Nodes: 256, Edges: 2048, DocumentBytes: 8 << 20, EncodedBytes: 2 << 20}
}

// Node is one staged entry with its pinned body and the live status of its stable entry ID.
type Node struct {
	Anchor       Anchor `json:"anchor"`
	Body         string `json:"body"`
	HeadRevision int    `json:"head_revision"`
	HeadStatus   string `json:"head_status"`
}

// Edge is one staged required-disclosure edge between pinned anchors.
type Edge struct {
	Kind string `json:"kind"`
	Src  Anchor `json:"src"`
	Dst  Anchor `json:"dst"`
}

// Closure is Cl_T(S) as delivered: complete, sorted, read at one snapshot.
type Closure struct {
	Seeds []Anchor `json:"seeds"`
	Nodes []Node   `json:"nodes"`
	Edges []Edge   `json:"edges"`
}

// ReadClosure returns the complete required-disclosure closure of seeds, or an error and nothing:
// *WithheldError when any staged entry or revision fails re-proof, ErrBudget (wrapped with the
// exhausted dimension) when a budget is exceeded.
func (s *Store) ReadClosure(ctx context.Context, scope string, seeds []Anchor, b Budgets) (Closure, error) {
	if err := checkSeeds(scope, seeds); err != nil {
		return Closure{}, err
	}
	var out Closure
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		st, err := stage(ctx, tx, scope, seeds, b)
		if err != nil {
			return err
		}
		if afterStage != nil {
			afterStage()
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

// WithheldSeed is a seed whose closure was withheld whole, and why.
type WithheldSeed struct {
	Seed     Anchor     `json:"seed"`
	Withheld []Withheld `json:"withheld"`
}

// Delivery is a multi-seed read: the union of every healthy seed's closure, and a reason for every
// seed whose closure was withheld.
type Delivery struct {
	Closure  Closure        `json:"closure"`
	Withheld []WithheldSeed `json:"withheld,omitempty"`
}

// ReadDelivery reads each seed's closure at one snapshot. A seed whose closure fails is withheld
// whole and reported by identifier and reason code only. The delivered closure is the union of the
// healthy seeds' closures. An entry may belong both to a withheld closure and to a healthy one;
// it is then delivered, which is sound because closures are transitive: its own closure is a
// subset of the healthy one and passed re-proof. The withheld seed itself, and every edge
// staged only from it, are not delivered. A budget overflow fails the whole request. If every
// seed is withheld the result is a *WithheldError.
const maxDeliverySeeds = 512

func (s *Store) ReadDelivery(ctx context.Context, scope string, seeds []Anchor, b Budgets) (Delivery, error) {
	if err := checkSeeds(scope, seeds); err != nil {
		return Delivery{}, err
	}
	if len(seeds) > maxDeliverySeeds {
		return Delivery{}, fmt.Errorf("%w: seeds", ErrBudget)
	}
	maxCumStaged := maxDeliverySeeds
	if scaled := b.Nodes * 16; scaled > maxCumStaged {
		maxCumStaged = scaled
	}
	var out Delivery
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		staged := make([]*staging, len(seeds))
		entryWithheld := make([][]Withheld, len(seeds))
		type cachedSeed struct {
			st       *staging
			withheld []Withheld
		}
		memo := make(map[Anchor]cachedSeed, len(seeds))
		cumStagedNodes := 0
		var all []revKey
		for i, seed := range seeds {
			if prev, ok := memo[seed]; ok {
				if prev.st == nil {
					entryWithheld[i] = prev.withheld
				} else {
					staged[i] = prev.st
				}
				continue
			}
			st, err := stage(ctx, tx, scope, []Anchor{seed}, b)
			var we *WithheldError
			switch {
			case errors.As(err, &we):
				entryWithheld[i] = we.Withheld
				memo[seed] = cachedSeed{withheld: we.Withheld}
				continue
			case err != nil:
				return err
			}
			cumStagedNodes += len(st.nodes)
			if cumStagedNodes > maxCumStaged {
				return fmt.Errorf("%w: cumulative staged nodes", ErrBudget)
			}
			memo[seed] = cachedSeed{st: st}
			staged[i] = st
			all = append(all, st.revisions()...)
		}
		bad, err := prove(ctx, tx, scope, dedupRevs(all))
		if err != nil {
			return err
		}
		badRev := map[revKey]Withheld{}
		for _, w := range bad {
			badRev[revKey{w.Doc, w.Revision}] = w
		}
		var healthy []*staging
		var healthySeeds []Anchor
		seenHealthySeed := map[Anchor]bool{}
		for i, seed := range seeds {
			var ws []Withheld
			if staged[i] == nil {
				ws = entryWithheld[i]
			} else {
				for _, r := range staged[i].revisions() {
					if w, ok := badRev[r]; ok {
						ws = append(ws, w)
					}
				}
			}
			if len(ws) > 0 {
				sortWithheld(ws)
				out.Withheld = append(out.Withheld, WithheldSeed{Seed: seed, Withheld: ws})
				continue
			}
			healthy = append(healthy, staged[i])
			if !seenHealthySeed[seed] {
				seenHealthySeed[seed] = true
				healthySeeds = append(healthySeeds, seed)
			}
		}
		if len(healthy) == 0 {
			var ws []Withheld
			for _, x := range out.Withheld {
				ws = append(ws, x.Withheld...)
			}
			return &WithheldError{Withheld: ws}
		}
		merged := newStaging()
		for _, st := range healthy {
			for a, n := range st.nodes {
				merged.nodes[a] = n
			}
			for e := range st.edges {
				merged.edges[e] = true
			}
		}
		c, err := merged.closure(healthySeeds, b)
		out.Closure = c
		return err
	})
	if err != nil {
		return Delivery{}, err
	}
	return out, nil
}

func checkSeeds(scope string, seeds []Anchor) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	if len(seeds) == 0 {
		return errors.New("pgstore: no seeds")
	}
	for _, a := range seeds {
		if a.Doc == "" || a.EID == "" || a.Revision < 1 {
			return fmt.Errorf("pgstore: seed %s is not pinned", a)
		}
	}
	return nil
}

// afterStage, when set by a test, runs between staging and re-proof, so tests can commit concurrent
// writes inside that window.
var afterStage func()

func (s *Store) snapshot(ctx context.Context, fn func(pgx.Tx) error) error {
	tx, err := s.db.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.RepeatableRead, AccessMode: pgx.ReadOnly})
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)
	if err := fn(tx); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

type revKey struct {
	Doc string
	Rev int
}

type staging struct {
	nodes     map[Anchor]Node
	edges     map[Edge]bool
	extraRevs map[revKey]bool
	docBytes  int
}

func newStaging() *staging {
	return &staging{
		nodes:     map[Anchor]Node{},
		edges:     map[Edge]bool{},
		extraRevs: map[revKey]bool{},
	}
}

func (st *staging) revisions() []revKey {
	var r []revKey
	for a := range st.nodes {
		r = append(r, revKey{a.Doc, a.Revision})
	}
	for rv := range st.extraRevs {
		r = append(r, rv)
	}
	return dedupRevs(r)
}

func dedupRevs(in []revKey) []revKey {
	seen := map[revKey]bool{}
	var out []revKey
	for _, r := range in {
		if !seen[r] {
			seen[r] = true
			out = append(out, r)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Doc != out[j].Doc {
			return out[i].Doc < out[j].Doc
		}
		return out[i].Rev < out[j].Rev
	})
	return out
}

func (st *staging) closure(seeds []Anchor, b Budgets) (Closure, error) {
	if len(st.nodes) > b.Nodes {
		return Closure{}, fmt.Errorf("%w: nodes", ErrBudget)
	}
	if len(st.edges) > b.Edges {
		return Closure{}, fmt.Errorf("%w: edges", ErrBudget)
	}
	c := Closure{Seeds: append([]Anchor(nil), seeds...), Nodes: make([]Node, 0, len(st.nodes)), Edges: make([]Edge, 0, len(st.edges))}
	docBytes := 0
	for _, n := range st.nodes {
		docBytes += len(n.Body)
		c.Nodes = append(c.Nodes, n)
	}
	if docBytes > b.DocumentBytes {
		return Closure{}, fmt.Errorf("%w: document bytes", ErrBudget)
	}
	for e := range st.edges {
		c.Edges = append(c.Edges, e)
	}
	sort.Slice(c.Seeds, func(i, j int) bool { return less(c.Seeds[i], c.Seeds[j]) })
	sort.Slice(c.Nodes, func(i, j int) bool { return less(c.Nodes[i].Anchor, c.Nodes[j].Anchor) })
	sort.Slice(c.Edges, func(i, j int) bool {
		a, b := c.Edges[i], c.Edges[j]
		if a.Src != b.Src {
			return less(a.Src, b.Src)
		}
		if a.Dst != b.Dst {
			return less(a.Dst, b.Dst)
		}
		return a.Kind < b.Kind
	})
	enc, err := json.Marshal(c)
	if err != nil {
		return Closure{}, err
	}
	if len(enc) > b.EncodedBytes {
		return Closure{}, fmt.Errorf("%w: encoded bytes", ErrBudget)
	}
	return c, nil
}

// stage is the breadth-first part of Algorithm 1 (lines 2-8). It follows, for each staged anchor
// u: outgoing requires edges in u's pinned revision; supplements/corrects edges incident on u in
// u's pinned revision; and incoming supplements/corrects edges in the current head revision of
// any document whose pinned target has u's stable entry ID (Definition 1, rules 2, 3a, 3b). It
// checks the live head status of every staged entry and enforces the node, edge and fetched-byte
// budgets. Weak links are never followed.
func stage(ctx context.Context, tx pgx.Tx, scope string, seeds []Anchor, b Budgets) (*staging, error) {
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
	for _, sd := range seeds {
		if err := enqueue(sd); err != nil {
			return nil, err
		}
	}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		// line 4: stage u from its pinned revision and check the live head status of eid(u)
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

		// line 5: outgoing requires/supplements/corrects/supersedes of u, and supplements/corrects/supersedes into u, in u's revision
		rows, err := tx.Query(ctx, `SELECT src_eid, kind, dst_doc, dst_revision, dst_eid FROM pm_links
			WHERE scope = $1 AND doc_id = $2 AND revision = $3
			  AND ((src_eid = $4 AND kind IN ('requires', 'corrects', 'supplements', 'supersedes'))
			    OR (kind IN ('corrects', 'supplements', 'supersedes') AND dst_doc = $2 AND dst_revision = $3 AND dst_eid = $4))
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
		// line 6: incoming supplements/corrects/supersedes from current head revisions, pinned to any revision of eid(u)
		rows, err = tx.Query(ctx, `SELECT l.doc_id, l.revision, l.src_eid, l.kind, l.dst_revision FROM pm_links l
			JOIN pm_documents d ON d.scope = l.scope AND d.doc_id = l.doc_id AND d.head_revision = l.revision
			WHERE l.scope = $1 AND l.kind IN ('corrects', 'supplements', 'supersedes') AND l.dst_doc = $2 AND l.dst_eid = $3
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
		// line 7-8: stage distinct edges, enqueue exact endpoints
		for _, e := range local {
			if err := addEdge(e); err != nil {
				return nil, err
			}
			for _, a := range []Anchor{e.Src, e.Dst} {
				if err := enqueue(a); err != nil {
					return nil, err
				}
			}
		}
	}
	return st, nil
}

// prove is Algorithm 1 line 10: re-prove the distinct union of staged revisions' source manifests
// at the transaction's snapshot, in one SQL statement. It returns every failing revision.
func prove(ctx context.Context, tx pgx.Tx, scope string, revs []revKey) ([]Withheld, error) {
	if len(revs) == 0 {
		return nil, nil
	}
	docs := make([]string, len(revs))
	nums := make([]int32, len(revs))
	for i, r := range revs {
		docs[i], nums[i] = r.Doc, int32(r.Rev)
	}
	rows, err := tx.Query(ctx, `SELECT d, r, reason FROM (
			SELECT d, r, pm_revision_reason($1, d, r) AS reason FROM unnest($2::text[], $3::int[]) AS t(d, r)
		) x WHERE reason IS NOT NULL ORDER BY d, r`, scope, docs, nums)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Withheld
	for rows.Next() {
		var w Withheld
		var rev int32
		if err := rows.Scan(&w.Doc, &rev, &w.Reason); err != nil {
			return nil, err
		}
		w.Revision = int(rev)
		out = append(out, w)
	}
	return out, rows.Err()
}
