package pgstore

import (
	"context"
	"errors"
	"fmt"

	"github.com/jackc/pgx/v5"
)

// GateMode selects how auxiliary recall candidates are filtered.
type GateMode int

const (
	// GateRowLevel admits a candidate when it alone re-proves (Visible_T). This is the
	// configuration whose leaks the paper measures: it re-injects readable evidence behind
	// entries whose closures are withheld.
	GateRowLevel GateMode = iota
	// GateClosureAware additionally drops every candidate in W*_T (Invariant 2c): one that backs
	// an active head entry whose closure fails staging or re-proof.
	GateClosureAware
	// GateEntryAware refines GateClosureAware to entry-granularity manifests (pm_entry_manifest),
	// eliminating false drops when healthy and faulted entries share a daily document revision.
	GateEntryAware
)

func (m GateMode) String() string {
	switch m {
	case GateClosureAware:
		return "closure_aware"
	case GateEntryAware:
		return "entry_aware"
	default:
		return "row_level_only"
	}
}

// Candidate is an auxiliary recall candidate (a Memory Branch hit) over the M or E layer, named by
// the projection that carries it.
type Candidate struct {
	Projection string `json:"projection"`
}

// GateLimits caps one gate call. Exceeding a cap fails the whole call closed.
type GateLimits struct {
	MaxCandidates int     // candidates per call
	MaxEntries    int     // distinct backed active head entries whose closures are re-proved
	Closure       Budgets // budgets for each backed entry's closure; overflow counts as failing
}

// DefaultGateLimits returns caps sized for one Branch page.
func DefaultGateLimits() GateLimits {
	return GateLimits{MaxCandidates: 256, MaxEntries: 512, Closure: DefaultBudgets()}
}

// ErrGateCap is returned when a gate call exceeds its candidate or entry cap; the caller must then
// admit nothing.
var ErrGateCap = errors.New("pgstore: gate cap exceeded")

// Gate returns, for each candidate, whether it may be injected. Everything is evaluated in one
// read-only REPEATABLE READ snapshot T_gate.
//
// Backing keys K(c) are derived server-side: the candidate's projection, every projection on its
// parent chain, and their sources. An active head entry cites a key when its document's head
// revision lists, in its source manifest, a projection that is the key or sits on that source
// (manifests have document-revision granularity, paper Remark 1). In GateClosureAware mode a
// candidate is admitted iff Visible_T(c) and no cited entry's closure fails staging or re-proof;
// a closure that overflows its budget counts as failing.
//
// The result carries booleans only: a dropped candidate is honest absence, with no reason, count
// or error text that could describe the withheld record. On any error the caller must inject
// nothing.
func (s *Store) Gate(ctx context.Context, scope string, cands []Candidate, mode GateMode, lim GateLimits) ([]bool, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	switch mode {
	case GateRowLevel, GateClosureAware, GateEntryAware:
	default:
		return nil, fmt.Errorf("pgstore: unknown gate mode %d", mode)
	}
	if len(cands) > lim.MaxCandidates {
		return nil, fmt.Errorf("%w: %d candidates", ErrGateCap, len(cands))
	}
	out := make([]bool, len(cands))
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		memo := map[Anchor]bool{} // entry -> closure healthy
		for i, c := range cands {
			ok, err := projectionAdmitted(ctx, tx, scope, c.Projection, mode, lim, memo)
			if err != nil {
				return err
			}
			out[i] = ok
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// projectionAdmitted evaluates Visible_T and (outside GateRowLevel) W^up_T for one projection ID
// inside the caller's read-only snapshot, caching backed-entry closure checks in memo.
func projectionAdmitted(ctx context.Context, tx pgx.Tx, scope, projID string, mode GateMode, lim GateLimits, memo map[Anchor]bool) (bool, error) {
	var reason *string
	if err := tx.QueryRow(ctx, `SELECT pm_projection_reason($1, $2)`, scope, projID).Scan(&reason); err != nil {
		return false, err
	}
	if reason != nil {
		return false, nil
	}
	if mode == GateRowLevel {
		return true, nil
	}
	var entries []Anchor
	var err error
	if mode == GateEntryAware {
		entries, err = entryCitingEntries(ctx, tx, scope, projID)
	} else {
		entries, err = citingEntries(ctx, tx, scope, projID)
	}
	if err != nil {
		return false, err
	}
	for _, e := range entries {
		healthy, seen := memo[e]
		if !seen {
			if len(memo) >= lim.MaxEntries {
				return false, fmt.Errorf("%w: %d backed entries", ErrGateCap, len(memo)+1)
			}
			if mode == GateEntryAware {
				healthy, err = entryClosureHealthy(ctx, tx, scope, e, lim.Closure)
			} else {
				healthy, err = closureHealthy(ctx, tx, scope, e, lim.Closure)
			}
			if err != nil {
				return false, err
			}
			memo[e] = healthy
		}
		if !healthy {
			return false, nil
		}
	}
	return true, nil
}

// citingEntries returns A_T(sigma, c): the active entries of current head revisions whose source
// manifest cites any backing key of the candidate projection.
func citingEntries(ctx context.Context, tx pgx.Tx, scope, projection string) ([]Anchor, error) {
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
		JOIN pm_manifest m ON m.scope = d.scope AND m.doc_id = d.doc_id AND m.revision = d.head_revision
		JOIN pm_projections p ON p.scope = m.scope AND p.projection_id = m.projection_id
		JOIN pm_entries e ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision AND e.status = 'active'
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

// closureHealthy stages and re-proves Cl_T({e}) inside the gate's snapshot. Withholding and budget
// overflow both mean unhealthy; any other error is returned.
func closureHealthy(ctx context.Context, tx pgx.Tx, scope string, e Anchor, b Budgets) (bool, error) {
	st, err := stage(ctx, tx, scope, []Anchor{e}, b)
	var we *WithheldError
	switch {
	case errors.As(err, &we), errors.Is(err, ErrBudget):
		return false, nil
	case err != nil:
		return false, err
	}
	bad, err := prove(ctx, tx, scope, st.revisions())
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
