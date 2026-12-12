package pgstore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/buildsense-ai/pledge-mem/pgstore/pgtest"
)

var server *pgtest.Server

func TestMain(m *testing.M) {
	var err error
	server, err = pgtest.Start()
	if err != nil {
		fmt.Fprintln(os.Stderr, "pgstore tests:", err)
		if errors.Is(err, pgtest.ErrNoPostgres) && os.Getenv("PGSTORE_REQUIRE_PG") == "" {
			fmt.Fprintln(os.Stderr, "skipping PostgreSQL integration tests")
			os.Exit(0)
		}
		os.Exit(1)
	}
	code := m.Run()
	server.Stop()
	os.Exit(code)
}

const scope = "t"

func newStore(t *testing.T) *Store {
	t.Helper()
	ctx := context.Background()
	pool, cleanup, err := server.Schema(ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(cleanup)
	s := New(pool)
	if err := s.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	return s
}

// doc writes a source, a turn projection over all of it, and one revision of doc with one entry per
// eid. It returns the source body.
func doc(t *testing.T, s *Store, name string, eids []string, links []Link) []byte {
	t.Helper()
	ctx := context.Background()
	body := []byte(`{"session":"` + name + `","turns":[{"role":"tool","text":"value for ` + name + `"}]}`)
	if err := s.PutSource(ctx, scope, "s-"+name, body); err != nil {
		t.Fatal(err)
	}
	pid := fmt.Sprintf("p-%s-%d", name, len(links))
	if err := s.PutProjection(ctx, scope, Projection{ID: pid, Source: "s-" + name, End: len(body), Body: string(body)}); err != nil && !strings.Contains(err.Error(), "duplicate") {
		t.Fatal(err)
	}
	var es []Entry
	for _, e := range eids {
		es = append(es, Entry{EID: e, Body: "entry " + e + " of " + name})
	}
	if _, err := s.Commit(ctx, scope, name, es, links, []string{pid}); err != nil {
		t.Fatal(err)
	}
	return body
}

func drift(t *testing.T, s *Store, name string, body []byte) {
	t.Helper()
	b := append([]byte(nil), body...)
	b[len(b)-4] ^= 1
	if err := s.PutSource(context.Background(), scope, "s-"+name, b); err != nil {
		t.Fatal(err)
	}
}

func at(d, e string) Anchor { return Anchor{Doc: d, Revision: 1, EID: e} }

func withheldReasons(t *testing.T, err error) []string {
	t.Helper()
	var we *WithheldError
	if !errors.As(err, &we) {
		t.Fatalf("want *WithheldError, got %v", err)
	}
	var r []string
	for _, w := range we.Withheld {
		r = append(r, w.Doc+":"+w.Reason)
	}
	return r
}

// The paper's running example: e1 requires e2 and e3, e4 corrects e3, e5 supplements e4. A fault on
// e4's source withholds the whole closure of e1; nothing partial is returned.
func TestRunningExampleAllOrNothing(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	doc(t, s, "D2", []string{"e2"}, nil)
	doc(t, s, "D3", []string{"e3"}, nil)
	b4 := doc(t, s, "D4", []string{"e4"}, []Link{{Src: "e4", Kind: Corrects, Dst: at("D3", "e3")}})
	doc(t, s, "D5", []string{"e5"}, []Link{{Src: "e5", Kind: Supplements, Dst: at("D4", "e4")}})
	doc(t, s, "D1", []string{"e1"}, []Link{{Src: "e1", Kind: Requires, Dst: at("D2", "e2")}, {Src: "e1", Kind: Requires, Dst: at("D3", "e3")}})

	c, err := s.ReadClosure(ctx, scope, []Anchor{at("D1", "e1")}, DefaultBudgets())
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, n := range c.Nodes {
		got = append(got, n.Anchor.EID)
	}
	if strings.Join(got, ",") != "e1,e2,e3,e4,e5" || len(c.Edges) != 4 {
		t.Fatalf("closure nodes %v, %d edges", got, len(c.Edges))
	}

	drift(t, s, "D4", b4)
	c, err = s.ReadClosure(ctx, scope, []Anchor{at("D1", "e1")}, DefaultBudgets())
	if r := withheldReasons(t, err); strings.Join(r, ",") != "D4:drift" {
		t.Fatalf("reasons %v", r)
	}
	if len(c.Nodes) != 0 || len(c.Edges) != 0 {
		t.Fatalf("partial closure returned: %+v", c)
	}
	// e2's own closure does not contain e4 and stays readable.
	if _, err := s.ReadClosure(ctx, scope, []Anchor{at("D2", "e2")}, DefaultBudgets()); err != nil {
		t.Fatal(err)
	}
}

func TestWeakLinksAreNotFollowed(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	b := doc(t, s, "W", []string{"w"}, nil)
	doc(t, s, "R", []string{"r"}, []Link{{Src: "r", Kind: Related, Dst: at("W", "w")}, {Src: "r", Kind: "continues", Dst: at("W", "w")}})
	drift(t, s, "W", b)
	c, err := s.ReadClosure(ctx, scope, []Anchor{at("R", "r")}, DefaultBudgets())
	if err != nil || len(c.Nodes) != 1 || len(c.Edges) != 0 {
		t.Fatalf("closure %+v, err %v", c, err)
	}
}

func TestCycleAndDiamondTerminate(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	// diamond: top requires l and r, both require bottom; plus a corrects cycle between l and r.
	doc(t, s, "B", []string{"bottom"}, nil)
	doc(t, s, "L", []string{"l"}, []Link{{Src: "l", Kind: Requires, Dst: at("B", "bottom")}, {Src: "l", Kind: Corrects, Dst: at("R", "r")}})
	doc(t, s, "R", []string{"r"}, []Link{{Src: "r", Kind: Requires, Dst: at("B", "bottom")}, {Src: "r", Kind: Corrects, Dst: at("L", "l")}})
	doc(t, s, "T", []string{"top"}, []Link{{Src: "top", Kind: Requires, Dst: at("L", "l")}, {Src: "top", Kind: Requires, Dst: at("R", "r")}})
	c, err := s.ReadClosure(ctx, scope, []Anchor{at("T", "top")}, DefaultBudgets())
	if err != nil || len(c.Nodes) != 4 || len(c.Edges) != 6 {
		t.Fatalf("nodes %d edges %d err %v", len(c.Nodes), len(c.Edges), err)
	}
}

func TestBudgetsFailWhole(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	doc(t, s, "X3", []string{"x"}, nil)
	doc(t, s, "X2", []string{"x"}, []Link{{Src: "x", Kind: Requires, Dst: at("X3", "x")}})
	doc(t, s, "X1", []string{"x"}, []Link{{Src: "x", Kind: Requires, Dst: at("X2", "x")}})
	seed := []Anchor{at("X1", "x")}
	for name, b := range map[string]Budgets{
		"nodes":          {Nodes: 2, Edges: 10, DocumentBytes: 1 << 20, EncodedBytes: 1 << 20},
		"edges":          {Nodes: 10, Edges: 1, DocumentBytes: 1 << 20, EncodedBytes: 1 << 20},
		"document bytes": {Nodes: 10, Edges: 10, DocumentBytes: 20, EncodedBytes: 1 << 20},
		"encoded bytes":  {Nodes: 10, Edges: 10, DocumentBytes: 1 << 20, EncodedBytes: 300},
	} {
		c, err := s.ReadClosure(ctx, scope, seed, b)
		if !errors.Is(err, ErrBudget) || !strings.HasSuffix(err.Error(), name) || len(c.Nodes) != 0 {
			t.Errorf("%s: err %v, %d nodes", name, err, len(c.Nodes))
		}
	}
	if _, err := s.ReadClosure(ctx, scope, seed, Budgets{Nodes: 3, Edges: 2, DocumentBytes: 1 << 20, EncodedBytes: 1 << 20}); err != nil {
		t.Fatalf("exact budgets: %v", err)
	}
}

func TestFaultClasses(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	doc(t, s, "W", []string{"w"}, nil)
	doc(t, s, "M", []string{"m"}, nil)
	if err := s.WithdrawSource(ctx, scope, "s-W"); err != nil {
		t.Fatal(err)
	}
	if err := s.DeleteSource(ctx, scope, "s-M"); err != nil {
		t.Fatal(err)
	}
	_, err := s.ReadClosure(ctx, scope, []Anchor{at("W", "w")}, DefaultBudgets())
	if r := withheldReasons(t, err); r[0] != "W:withdrawn" {
		t.Fatal(r)
	}
	_, err = s.ReadClosure(ctx, scope, []Anchor{at("M", "m")}, DefaultBudgets())
	if r := withheldReasons(t, err); r[0] != "M:missing" {
		t.Fatal(r)
	}
	_, err = s.ReadClosure(ctx, scope, []Anchor{at("nope", "x")}, DefaultBudgets())
	if r := withheldReasons(t, err); r[0] != "nope:missing" {
		t.Fatal(r)
	}
	if _, err := s.ReadClosure(ctx, "", []Anchor{at("W", "w")}, DefaultBudgets()); !errors.Is(err, ErrScope) {
		t.Fatal(err)
	}
	if err := s.PutSource(ctx, "", "s", []byte("x")); !errors.Is(err, ErrScope) {
		t.Fatalf("PutSource empty scope: %v", err)
	}
	if err := s.WithdrawSource(ctx, "", "s"); !errors.Is(err, ErrScope) {
		t.Fatalf("WithdrawSource empty scope: %v", err)
	}
	if err := s.DeleteSource(ctx, "", "s"); !errors.Is(err, ErrScope) {
		t.Fatalf("DeleteSource empty scope: %v", err)
	}
	if err := s.PutProjection(ctx, "", Projection{ID: "p", Source: "s", End: 1}); !errors.Is(err, ErrScope) {
		t.Fatalf("PutProjection empty scope: %v", err)
	}
	if _, err := s.Commit(ctx, "", "d", []Entry{{EID: "e", Body: "b"}}, nil, []string{"p"}); !errors.Is(err, ErrScope) {
		t.Fatalf("Commit empty scope: %v", err)
	}
}

func TestHeadStatus(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	doc(t, s, "H", []string{"keep", "gone", "retire"}, nil)
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-H-r2", Source: "s-H", End: 10, Body: "x"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "H", []Entry{{EID: "keep", Body: "k"}, {EID: "retire", Body: "r", Status: "withdrawn"}}, nil, []string{"p-H-r2"}); err != nil {
		t.Fatal(err)
	}
	for eid, want := range map[string]string{"gone": ReasonEntryRemoved, "retire": ReasonEntryRetired} {
		_, err := s.ReadClosure(ctx, scope, []Anchor{at("H", eid)}, DefaultBudgets())
		if r := withheldReasons(t, err); r[0] != "H:"+want {
			t.Errorf("%s: %v", eid, r)
		}
	}
	c, err := s.ReadClosure(ctx, scope, []Anchor{at("H", "keep")}, DefaultBudgets())
	if err != nil || c.Nodes[0].HeadRevision != 2 {
		t.Fatalf("%+v %v", c, err)
	}
}

func TestProjectionDepthBound(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	body := []byte("0123456789")
	if err := s.PutSource(ctx, scope, "s", body); err != nil {
		t.Fatal(err)
	}
	parent := ""
	for i := 0; i < 18; i++ {
		id := fmt.Sprintf("p%02d", i)
		if err := s.PutProjection(ctx, scope, Projection{ID: id, Source: "s", Parent: parent, End: 10}); err != nil {
			t.Fatal(err)
		}
		parent = id
	}
	for id, want := range map[string]string{"p15": "", "p16": ReasonDepth, "p17": ReasonDepth} {
		ok, err := s.Gate(ctx, scope, []Candidate{{Projection: id}}, GateRowLevel, DefaultGateLimits())
		if err != nil || ok[0] != (want == "") {
			t.Errorf("%s: admitted=%v err=%v", id, ok, err)
		}
	}
}

func TestAppendOnly(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	doc(t, s, "A", []string{"a"}, nil)
	for _, q := range []string{
		`UPDATE pm_entries SET body = 'x'`,
		`DELETE FROM pm_entries`,
		`UPDATE pm_projections SET byte_end = 2`,
		`DELETE FROM pm_manifest`,
		`DELETE FROM pm_revisions`,
		`UPDATE pm_documents SET head_revision = 1`,
		`DELETE FROM pm_documents`,
	} {
		if _, err := s.db.Exec(ctx, q); err == nil || !strings.Contains(err.Error(), "pledgemem:") {
			t.Errorf("%s: %v", q, err)
		}
	}
	if _, err := s.Commit(ctx, scope, "A", nil, nil, nil); err == nil {
		t.Error("empty manifest accepted")
	}
	if _, err := s.Commit(ctx, scope, "A", []Entry{{EID: "a", Body: "b"}}, []Link{{Src: "a", Kind: Requires, Dst: Anchor{Doc: "Z", EID: "z"}}}, []string{"p-A-0"}); err == nil {
		t.Error("unpinned link accepted")
	}
	// Duplicate projection IDs in manifest are deduplicated.
	if rev, err := s.Commit(ctx, scope, "A", []Entry{{EID: "a", Body: "b2"}}, nil, []string{"p-A-0", "p-A-0"}); err != nil || rev != 2 {
		t.Fatalf("Commit with duplicate manifest failed: rev=%d err=%v", rev, err)
	}
}

// Invariant 2a: a source drifting after staging but before re-proof does not change the result,
// because both phases read one REPEATABLE READ snapshot; the next read sees the drift.
func TestSnapshotIsolation(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	b := doc(t, s, "S", []string{"s"}, nil)
	afterStage = func() {
		afterStage = nil
		drift(t, s, "S", b)
	}
	defer func() { afterStage = nil }()
	if _, err := s.ReadClosure(ctx, scope, []Anchor{at("S", "s")}, DefaultBudgets()); err != nil {
		t.Fatalf("read at the pre-drift snapshot: %v", err)
	}
	_, err := s.ReadClosure(ctx, scope, []Anchor{at("S", "s")}, DefaultBudgets())
	if r := withheldReasons(t, err); r[0] != "S:drift" {
		t.Fatal(r)
	}
}

func TestMultiSeedDelivery(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	doc(t, s, "shared", []string{"x"}, nil)
	bad := doc(t, s, "bad", []string{"b"}, nil)
	doc(t, s, "F", []string{"f"}, []Link{{Src: "f", Kind: Requires, Dst: at("shared", "x")}, {Src: "f", Kind: Requires, Dst: at("bad", "b")}})
	doc(t, s, "G", []string{"g"}, []Link{{Src: "g", Kind: Requires, Dst: at("shared", "x")}})
	drift(t, s, "bad", bad)

	d, err := s.ReadDelivery(ctx, scope, []Anchor{at("F", "f"), at("G", "g")}, DefaultBudgets())
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, n := range d.Closure.Nodes {
		got = append(got, n.Anchor.Doc)
	}
	if strings.Join(got, ",") != "G,shared" || len(d.Withheld) != 1 || d.Withheld[0].Seed != at("F", "f") || d.Withheld[0].Withheld[0].Reason != ReasonDrift {
		t.Fatalf("delivered %v, withheld %+v", got, d.Withheld)
	}
	for _, e := range d.Closure.Edges {
		if e.Src.Doc == "F" {
			t.Fatalf("edge of the withheld closure delivered: %+v", e)
		}
	}
	if _, err := s.ReadDelivery(ctx, scope, []Anchor{at("F", "f")}, DefaultBudgets()); err == nil {
		t.Fatal("all-withheld delivery succeeded")
	}
}

func TestSearchVisibleBeforeLimit(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	// docs a0..a9, each with 3 matching entries; the first 6 documents are faulted.
	for i := 0; i < 10; i++ {
		name := fmt.Sprintf("a%d", i)
		b := doc(t, s, name, []string{"x1", "x2", "x3"}, nil)
		if i < 6 {
			drift(t, s, name, b)
		}
	}
	walk := func(f SearchFilter) (pages []int, docs map[string]bool) {
		docs = map[string]bool{}
		next := ""
		for {
			p, err := s.Search(ctx, scope, "ENTRY", 4, next, f)
			if err != nil {
				t.Fatal(err)
			}
			pages = append(pages, len(p.Hits))
			for _, h := range p.Hits {
				docs[h.Anchor.Doc] = true
			}
			if p.Next == "" {
				return
			}
			next = p.Next
		}
	}
	pages, docs := walk(FilterBeforeLimit)
	if fmt.Sprint(pages) != "[4 4 4]" || len(docs) != 4 || docs["a0"] {
		t.Fatalf("before LIMIT: pages %v docs %v", pages, docs)
	}
	pages, _ = walk(FilterAfterLimit)
	if fmt.Sprint(pages) != "[0]" {
		t.Fatalf("after LIMIT should show the false empty page: %v", pages)
	}

	p, err := s.Search(ctx, scope, "entry", 4, "", FilterBeforeLimit)
	if err != nil || p.Next == "" {
		t.Fatal(err)
	}
	for _, c := range []struct{ scope, query, cur string }{
		{scope, "entry x", p.Next},
		{"other", "entry", p.Next},
		{scope, "entry", p.Next[:len(p.Next)-2] + "AA"},
		{scope, "entry", "!!"},
	} {
		if _, err := s.Search(ctx, c.scope, c.query, 4, c.cur, FilterBeforeLimit); !errors.Is(err, ErrCursor) {
			t.Errorf("cursor replay %+v: %v", c, err)
		}
	}
	if p, err := s.Search(ctx, scope, "100%_", 4, "", FilterBeforeLimit); err != nil || len(p.Hits) != 0 {
		t.Fatalf("LIKE metacharacters not escaped: %+v %v", p, err)
	}
	// Cross-primitive cursor replay rejection (even with crafted "fts\x00" prefix).
	if _, err := s.SearchFTS(ctx, scope, "entry", 4, p.Next, FilterBeforeLimit); !errors.Is(err, ErrCursor) {
		t.Fatalf("Search cursor replayed into SearchFTS: %v", err)
	}
	ftsPage, err := s.SearchFTS(ctx, scope, "entry", 4, "", FilterBeforeLimit)
	if err != nil || ftsPage.Next == "" {
		t.Fatalf("SearchFTS first page: %+v err=%v", ftsPage, err)
	}
	if _, err := s.Search(ctx, scope, "fts\x00entry", 4, ftsPage.Next, FilterBeforeLimit); !errors.Is(err, ErrCursor) {
		t.Fatalf("SearchFTS cursor replayed into Search with fts\\x00 prefix: %v", err)
	}
}

func TestGateCapsFailClosed(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	doc(t, s, "A", []string{"a1", "a2"}, nil)
	lim := DefaultGateLimits()
	lim.MaxCandidates = 1
	if _, err := s.Gate(ctx, scope, []Candidate{{"p-A-0"}, {"p-A-0"}}, GateClosureAware, lim); !errors.Is(err, ErrGateCap) {
		t.Fatal(err)
	}
	lim = DefaultGateLimits()
	lim.MaxEntries = 1
	if _, err := s.Gate(ctx, scope, []Candidate{{"p-A-0"}}, GateClosureAware, lim); !errors.Is(err, ErrGateCap) {
		t.Fatal(err)
	}
	lim = DefaultGateLimits()
	lim.Closure.Nodes = 0 // every backed closure overflows: fail closed per candidate
	if ok, err := s.Gate(ctx, scope, []Candidate{{"p-A-0"}}, GateClosureAware, lim); err != nil || ok[0] {
		t.Fatal(ok, err)
	}
	if _, err := s.Gate(ctx, "", []Candidate{{"p-A-0"}}, GateClosureAware, DefaultGateLimits()); !errors.Is(err, ErrScope) {
		t.Fatal(err)
	}
	if _, err := s.Gate(ctx, scope, []Candidate{{"p-A-0"}}, GateMode(99), DefaultGateLimits()); err == nil {
		t.Fatal("Gate accepted undefined GateMode(99)")
	}
}

func TestSearchRejectsInvalidFilter(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	doc(t, s, "healthy", []string{"e1"}, nil)
	doc(t, s, "revoked", []string{"e1"}, nil)
	if err := s.WithdrawSource(ctx, scope, "s-revoked"); err != nil {
		t.Fatal(err)
	}
	for _, badFilter := range []SearchFilter{SearchFilter(-1), SearchFilter(99)} {
		if p, err := s.Search(ctx, scope, "entry", 10, "", badFilter); err == nil || len(p.Hits) != 0 {
			t.Fatalf("Search(%d) = %+v, err=%v; want error and zero hits", badFilter, p, err)
		}
		if p, err := s.SearchFTS(ctx, scope, "entry", 10, "", badFilter); err == nil || len(p.Hits) != 0 {
			t.Fatalf("SearchFTS(%d) = %+v, err=%v; want error and zero hits", badFilter, p, err)
		}
	}
}

func TestReadDeliveryMergedBudgets(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	doc(t, s, "A2", []string{"a2"}, nil)
	doc(t, s, "A1", []string{"a1"}, []Link{{Src: "a1", Kind: Requires, Dst: at("A2", "a2")}})
	doc(t, s, "B2", []string{"b2"}, nil)
	doc(t, s, "B1", []string{"b1"}, []Link{{Src: "b1", Kind: Requires, Dst: at("B2", "b2")}})

	// Each seed alone has 2 nodes, 1 edge, and 28 bytes of entry body ("entry a1 of A1" + "entry a2 of A2").
	// Their merged union has 4 nodes, 2 edges, and 56 bytes of entry body.
	twoSeeds := []Anchor{at("A1", "a1"), at("B1", "b1")}
	for name, b := range map[string]Budgets{
		"nodes":          {Nodes: 2, Edges: 10, DocumentBytes: 1 << 20, EncodedBytes: 1 << 20},
		"edges":          {Nodes: 10, Edges: 1, DocumentBytes: 1 << 20, EncodedBytes: 1 << 20},
		"document bytes": {Nodes: 10, Edges: 10, DocumentBytes: 40, EncodedBytes: 1 << 20},
		"encoded bytes":  {Nodes: 10, Edges: 10, DocumentBytes: 1 << 20, EncodedBytes: 300},
	} {
		d, err := s.ReadDelivery(ctx, scope, twoSeeds, b)
		if !errors.Is(err, ErrBudget) || !strings.HasSuffix(err.Error(), name) || len(d.Closure.Nodes) != 0 {
			t.Errorf("ReadDelivery(%s): got %d nodes, err=%v; want ErrBudget (%s)", name, len(d.Closure.Nodes), err, name)
		}
	}

	// Exact union budget succeeds.
	d, err := s.ReadDelivery(ctx, scope, twoSeeds, Budgets{Nodes: 4, Edges: 2, DocumentBytes: 56, EncodedBytes: 1 << 20})
	if err != nil || len(d.Closure.Nodes) != 4 || len(d.Closure.Edges) != 2 {
		t.Fatalf("exact merged budget: nodes=%d edges=%d err=%v", len(d.Closure.Nodes), len(d.Closure.Edges), err)
	}

	// Shared prerequisite is counted once after deduplication (3 distinct nodes, 42 doc bytes).
	doc(t, s, "S0", []string{"s0"}, nil)
	doc(t, s, "S1", []string{"s1"}, []Link{{Src: "s1", Kind: Requires, Dst: at("S0", "s0")}})
	doc(t, s, "S2", []string{"s2"}, []Link{{Src: "s2", Kind: Requires, Dst: at("S0", "s0")}})
	d, err = s.ReadDelivery(ctx, scope, []Anchor{at("S1", "s1"), at("S2", "s2")}, Budgets{Nodes: 3, Edges: 2, DocumentBytes: 42, EncodedBytes: 1 << 20})
	if err != nil || len(d.Closure.Nodes) != 3 {
		t.Fatalf("deduplicated shared node budget: nodes=%d err=%v", len(d.Closure.Nodes), err)
	}

	// Cumulative read-amplification cap: flooding ReadDelivery with excessive seeds fails closed with ErrBudget.
	many := make([]Anchor, 600)
	for i := range many {
		many[i] = at("S0", "s0")
	}
	if _, err := s.ReadDelivery(ctx, scope, many, Budgets{Nodes: 4, Edges: 4, DocumentBytes: 1 << 20, EncodedBytes: 1 << 20}); !errors.Is(err, ErrBudget) {
		t.Fatalf("excessive seed amplification: got err=%v, want ErrBudget", err)
	}
}
