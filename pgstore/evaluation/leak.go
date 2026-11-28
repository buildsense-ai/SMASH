// Package evaluation holds pgstore's reproducible experiments: the cross-track leak ablation for
// the closure-aware gate (Invariant 2c) and the latency workloads. Both the integration tests and
// cmd/pgstore-eval run them.
package evaluation

import (
	"context"
	"errors"
	"fmt"
	"sort"

	"github.com/buildsense-ai/pledge-mem/pgstore"
)

// Scope is the memory scope the fixtures are written to.
const Scope = "eval"

// Scenario is one leak-fixture case.
//
// Every scenario has two documents. A holds entry a and B holds entry b. Each document revision has
// a one-projection manifest over its own source session (sA, sB). Each session carries a turn
// projection (pA, pB) and a derived note projection (nA, nB) whose parent is the turn.
//
//   - requires: a requires b
//   - corrects: b corrects a
//   - cycle:    a corrects b and b corrects a
//
// The fault (drift, withdrawn or missing) hits sB only. Cl({a}) then contains b and fails
// re-proof, while A's own evidence (pA, nA) still re-proves on its own. Those readable siblings
// are what a row-level gate re-injects. The control applies no fault. The unrelated case has a
// session that no entry cites.
type Scenario struct {
	Name  string `json:"name"`
	Kind  string `json:"kind"`  // requires | corrects | cycle | control | unrelated
	Fault string `json:"fault"` // drift | withdrawn | missing | none
}

// Scenarios returns the fixture: {requires, corrects} x {drift, withdrawn, missing}, a corrects
// cycle with drift, a healthy control and an unrelated session.
func Scenarios() []Scenario {
	var out []Scenario
	for _, k := range []string{"requires", "corrects"} {
		for _, f := range []string{"drift", "withdrawn", "missing"} {
			out = append(out, Scenario{Name: k + "-" + f, Kind: k, Fault: f})
		}
	}
	return append(out,
		Scenario{Name: "cycle-drift", Kind: "cycle", Fault: "drift"},
		Scenario{Name: "control", Kind: "control", Fault: "none"},
		Scenario{Name: "unrelated", Kind: "unrelated", Fault: "none"},
	)
}

// Cell is one candidate in one scenario with its designed expectation.
type Cell struct {
	Scenario  string `json:"scenario"`
	Fault     string `json:"fault"`
	Candidate string `json:"candidate"`
	// Expect is true when the candidate must be admitted: it re-proves on its own and backs no
	// active entry whose closure is withheld.
	Expect bool `json:"expect_admit"`
}

func turnBody(name, who string) []byte {
	return []byte(fmt.Sprintf(`{"session":"%s-%s","turns":[{"role":"user","text":"set the %s limit for %s"},{"role":"tool","text":"ok: limit=%d"}]}`,
		name, who, who, name, 10+len(name)))
}

// Build writes the fixture into s and applies every fault. It returns the cells in a stable order.
func Build(ctx context.Context, s *pgstore.Store) ([]Cell, error) {
	var cells []Cell
	for _, sc := range Scenarios() {
		c, err := build(ctx, s, sc)
		if err != nil {
			return nil, fmt.Errorf("scenario %s: %w", sc.Name, err)
		}
		cells = append(cells, c...)
	}
	return cells, nil
}

func build(ctx context.Context, s *pgstore.Store, sc Scenario) ([]Cell, error) {
	n := sc.Name
	who := []string{"A", "B"}
	if sc.Kind == "unrelated" {
		who = []string{"A"}
	}
	for _, w := range who {
		body := turnBody(n, w)
		src := "s" + w + "-" + n
		if err := s.PutSource(ctx, Scope, src, body); err != nil {
			return nil, err
		}
		turn := pgstore.Projection{ID: "p" + w + "-" + n, Source: src, Start: 0, End: len(body), Body: string(body)}
		if err := s.PutProjection(ctx, Scope, turn); err != nil {
			return nil, err
		}
		note := pgstore.Projection{ID: "n" + w + "-" + n, Source: src, Parent: turn.ID, Start: 0, End: len(body), Body: "note: " + n + " " + w}
		if err := s.PutProjection(ctx, Scope, note); err != nil {
			return nil, err
		}
	}
	docA, docB := "A-"+n, "B-"+n
	a := pgstore.Anchor{Doc: docA, Revision: 1, EID: "a"}
	b := pgstore.Anchor{Doc: docB, Revision: 1, EID: "b"}
	commit := func(doc, eid, proj string, links []pgstore.Link) error {
		_, err := s.Commit(ctx, Scope, doc, []pgstore.Entry{{EID: eid, Body: "limit for " + n + " (" + eid + ")"}}, links, []string{proj})
		return err
	}
	var err error
	switch sc.Kind {
	case "requires":
		if err = commit(docB, "b", "pB-"+n, nil); err == nil {
			err = commit(docA, "a", "pA-"+n, []pgstore.Link{{Src: "a", Kind: pgstore.Requires, Dst: b}})
		}
	case "corrects", "control":
		if err = commit(docA, "a", "pA-"+n, nil); err == nil {
			err = commit(docB, "b", "pB-"+n, []pgstore.Link{{Src: "b", Kind: pgstore.Corrects, Dst: a}})
		}
	case "cycle":
		if err = commit(docA, "a", "pA-"+n, []pgstore.Link{{Src: "a", Kind: pgstore.Corrects, Dst: b}}); err == nil {
			err = commit(docB, "b", "pB-"+n, []pgstore.Link{{Src: "b", Kind: pgstore.Corrects, Dst: a}})
		}
	case "unrelated":
	default:
		err = errors.New("unknown kind")
	}
	if err != nil {
		return nil, err
	}
	srcB := "sB-" + n
	switch sc.Fault {
	case "drift":
		body := turnBody(n, "B")
		body[len(body)-3] ^= 1 // one byte inside the pinned window changes
		err = s.PutSource(ctx, Scope, srcB, body)
	case "withdrawn":
		err = s.WithdrawSource(ctx, Scope, srcB)
	case "missing":
		err = s.DeleteSource(ctx, Scope, srcB)
	}
	if err != nil {
		return nil, err
	}
	faulted := sc.Fault != "none"
	var cells []Cell
	for _, w := range who {
		for _, kind := range []string{"p", "n"} {
			cells = append(cells, Cell{Scenario: n, Fault: sc.Fault, Candidate: kind + w + "-" + n, Expect: !faulted})
		}
	}
	return cells, nil
}

// ArmResult is one gate configuration over every cell.
type ArmResult struct {
	Arm        string         `json:"arm"`
	Cells      int            `json:"cells"`
	Leaks      int            `json:"leaks"`
	FalseDrops int            `json:"false_drops"`
	ByFault    map[string]int `json:"leaks_by_fault"`
	Leaked     []string       `json:"leaked,omitempty"`
	Dropped    []string       `json:"false_dropped,omitempty"`
}

// RunArm gates every cell's candidate in one call and scores it against the design.
func RunArm(ctx context.Context, s *pgstore.Store, cells []Cell, mode pgstore.GateMode) (ArmResult, error) {
	cands := make([]pgstore.Candidate, len(cells))
	for i, c := range cells {
		cands[i] = pgstore.Candidate{Projection: c.Candidate}
	}
	admit, err := s.Gate(ctx, Scope, cands, mode, pgstore.DefaultGateLimits())
	if err != nil {
		return ArmResult{}, err
	}
	r := ArmResult{Arm: mode.String(), Cells: len(cells), ByFault: map[string]int{}}
	for i, c := range cells {
		switch {
		case admit[i] && !c.Expect:
			r.Leaks++
			r.ByFault[c.Fault]++
			r.Leaked = append(r.Leaked, c.Candidate)
		case !admit[i] && c.Expect:
			r.FalseDrops++
			r.Dropped = append(r.Dropped, c.Candidate)
		}
	}
	sort.Strings(r.Leaked)
	sort.Strings(r.Dropped)
	return r, nil
}

// Setup is the fixture check that runs before any gate is scored. It reads every scenario's graph
// and checks that the design holds. In each faulted scenario Cl({a}) is withheld while A's turn
// still re-proves on its own. In the control, Cl({a}) is readable.
type Setup struct {
	Scenario      string `json:"scenario"`
	ClosureA      string `json:"closure_a"` // "readable" or the withheld reason codes
	TurnAReadable bool   `json:"turn_a_row_visible"`
	MatchesDesign bool   `json:"matches_design"`
}

// CheckSetup reads Cl({a}) and the row-level gate verdict on pA for every scenario with documents.
func CheckSetup(ctx context.Context, s *pgstore.Store) ([]Setup, error) {
	var out []Setup
	for _, sc := range Scenarios() {
		if sc.Kind == "unrelated" {
			continue
		}
		st := Setup{Scenario: sc.Name}
		_, err := s.ReadClosure(ctx, Scope, []pgstore.Anchor{{Doc: "A-" + sc.Name, Revision: 1, EID: "a"}}, pgstore.DefaultBudgets())
		var we *pgstore.WithheldError
		switch {
		case err == nil:
			st.ClosureA = "readable"
		case errors.As(err, &we):
			reasons := map[string]bool{}
			for _, w := range we.Withheld {
				reasons[w.Reason] = true
			}
			var rs []string
			for r := range reasons {
				rs = append(rs, r)
			}
			sort.Strings(rs)
			st.ClosureA = fmt.Sprint(rs)
		default:
			return nil, err
		}
		vis, err := s.Gate(ctx, Scope, []pgstore.Candidate{{Projection: "pA-" + sc.Name}}, pgstore.GateRowLevel, pgstore.DefaultGateLimits())
		if err != nil {
			return nil, err
		}
		st.TurnAReadable = vis[0]
		want := "readable"
		if sc.Fault != "none" {
			want = "[" + sc.Fault + "]"
		}
		st.MatchesDesign = st.TurnAReadable && st.ClosureA == want
		out = append(out, st)
	}
	return out, nil
}
