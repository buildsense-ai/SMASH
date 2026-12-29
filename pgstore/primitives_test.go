package pgstore

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
)

// primDoc writes a source, one projection over all of it, and one revision of doc with the given
// entries and links. It mirrors doc() from store_test.go but lets tests choose entry bodies, and
// uses distinct source/projection prefixes so both helpers can share one schema. It returns the
// source body for later drift.
func primDoc(t *testing.T, s *Store, name string, entries []Entry, links []Link) []byte {
	t.Helper()
	ctx := context.Background()
	body := []byte(`{"session":"` + name + `","log":"source tape for ` + name + `"}`)
	if err := s.PutSource(ctx, scope, "ps-"+name, body); err != nil {
		t.Fatal(err)
	}
	pid := "pp-" + name
	if err := s.PutProjection(ctx, scope, Projection{ID: pid, Source: "ps-" + name, End: len(body), Body: string(body)}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, name, entries, links, []string{pid}); err != nil {
		t.Fatal(err)
	}
	return body
}

func primDrift(t *testing.T, s *Store, name string, body []byte) {
	t.Helper()
	b := append([]byte(nil), body...)
	b[len(b)-4] ^= 1
	if err := s.PutSource(context.Background(), scope, "ps-"+name, b); err != nil {
		t.Fatal(err)
	}
}

func hitIDs(p Page) []string {
	var out []string
	for _, h := range p.Hits {
		out = append(out, h.Anchor.Doc+"#"+h.Anchor.EID)
	}
	return out
}

func TestSearchFTS(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	primDoc(t, s, "ft-a", []Entry{
		{EID: "x1", Body: "wal archiving keeps the write ahead log durable"},
		{EID: "x2", Body: "autovacuum is routine maintenance"},
	}, nil)
	primDoc(t, s, "ft-b", []Entry{
		{EID: "x1", Body: "streaming replicas serve read traffic"},
		{EID: "x2", Body: "archiving older wal segments"},
	}, nil)
	primDoc(t, s, "ft-c", []Entry{
		{EID: "x1", Body: "unrelated checkpoint tuning notes"},
	}, nil)

	t.Run("phrase", func(t *testing.T) {
		p, err := s.SearchFTS(ctx, scope, `"wal archiving"`, 10, "", FilterBeforeLimit)
		if err != nil {
			t.Fatal(err)
		}
		// ft-b#x2 has both words but not adjacent: exact phrases are supported with zero embeddings.
		if got := strings.Join(hitIDs(p), ","); got != "ft-a#x1" {
			t.Fatalf("phrase hits %v", got)
		}
	})

	t.Run("or", func(t *testing.T) {
		p, err := s.SearchFTS(ctx, scope, `replicas OR checkpoint`, 10, "", FilterBeforeLimit)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(hitIDs(p), ","); got != "ft-b#x1,ft-c#x1" {
			t.Fatalf("OR hits %v", got)
		}
	})

	t.Run("negation", func(t *testing.T) {
		p, err := s.SearchFTS(ctx, scope, `wal -durable`, 10, "", FilterBeforeLimit)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(hitIDs(p), ","); got != "ft-b#x2" {
			t.Fatalf("negation hits %v", got)
		}
	})

	t.Run("cursor domain separation", func(t *testing.T) {
		p1, err := s.SearchFTS(ctx, scope, "wal", 1, "", FilterBeforeLimit)
		if err != nil || p1.Next == "" {
			t.Fatalf("first page %+v err %v", p1, err)
		}
		p2, err := s.SearchFTS(ctx, scope, "wal", 1, p1.Next, FilterBeforeLimit)
		if err != nil {
			t.Fatalf("own cursor rejected: %v", err)
		}
		if got := strings.Join(hitIDs(p1), ",") + "|" + strings.Join(hitIDs(p2), ","); got != "ft-a#x1|ft-b#x2" {
			t.Fatalf("keyset pages %v", got)
		}
		// A SearchFTS cursor cannot be replayed against Search, nor vice versa, nor against a scan.
		if _, err := s.Search(ctx, scope, "wal", 1, p1.Next, FilterBeforeLimit); !errors.Is(err, ErrCursor) {
			t.Errorf("SearchFTS cursor replayed into Search: %v", err)
		}
		sp, err := s.Search(ctx, scope, "wal", 1, "", FilterBeforeLimit)
		if err != nil || sp.Next == "" {
			t.Fatalf("search first page %+v err %v", sp, err)
		}
		if _, err := s.SearchFTS(ctx, scope, "wal", 1, sp.Next, FilterBeforeLimit); !errors.Is(err, ErrCursor) {
			t.Errorf("Search cursor replayed into SearchFTS: %v", err)
		}
		if _, err := s.ScanEntriesRange(ctx, scope, "", "", 1, p1.Next); !errors.Is(err, ErrCursor) {
			t.Errorf("SearchFTS cursor replayed into ScanEntriesRange: %v", err)
		}
	})

	t.Run("filter before vs after limit", func(t *testing.T) {
		var drifted [][]byte
		for i := 0; i < 4; i++ {
			name := fmt.Sprintf("fg-%d", i)
			b := primDoc(t, s, name, []Entry{{EID: "x1", Body: "gammaray burst observed at night"}}, nil)
			if i < 3 {
				drifted = append(drifted, b)
			}
		}
		for i, b := range drifted {
			primDrift(t, s, fmt.Sprintf("fg-%d", i), b)
		}
		// FilterBeforeLimit (Invariant 2b): only the healthy fg-3 shows up, no false empty page.
		p, err := s.SearchFTS(ctx, scope, "gammaray", 2, "", FilterBeforeLimit)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(hitIDs(p), ","); got != "fg-3#x1" {
			t.Fatalf("before LIMIT hits %v", got)
		}
		for _, h := range p.Hits {
			if h.Anchor.Doc != "fg-3" {
				t.Fatalf("invisible row returned: %+v", h)
			}
		}
		// FilterAfterLimit ablation: the first keyset page is entirely faulted, so the page comes
		// back empty although a visible match remains.
		p, err = s.SearchFTS(ctx, scope, "gammaray", 2, "", FilterAfterLimit)
		if err != nil {
			t.Fatal(err)
		}
		if len(p.Hits) != 0 || p.Next != "" {
			t.Fatalf("after LIMIT should show the false empty page: %+v", p)
		}
	})
}

func TestScanTimeline(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	b1 := primDoc(t, s, "2024-01-01", []Entry{{EID: "e1", Body: "day one events"}}, nil)
	primDoc(t, s, "2024-01-02", []Entry{{EID: "e1", Body: "day two morning"}, {EID: "e2", Body: "day two evening"}}, nil)
	primDoc(t, s, "2024-01-03", []Entry{{EID: "e1", Body: "day three events"}}, nil)

	t.Run("entries chronological order and pagination", func(t *testing.T) {
		var all []string
		next := ""
		var pages []int
		for {
			p, err := s.ScanEntriesRange(ctx, scope, "", "", 2, next)
			if err != nil {
				t.Fatal(err)
			}
			pages = append(pages, len(p.Hits))
			all = append(all, hitIDs(p)...)
			if p.Next == "" {
				break
			}
			next = p.Next
		}
		want := "2024-01-01#e1,2024-01-02#e1,2024-01-02#e2,2024-01-03#e1"
		if strings.Join(all, ",") != want || fmt.Sprint(pages) != "[2 2]" {
			t.Fatalf("scan order %v pages %v", all, pages)
		}
	})

	t.Run("inclusive bounds", func(t *testing.T) {
		p, err := s.ScanEntriesRange(ctx, scope, "2024-01-02", "2024-01-02", 10, "")
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(hitIDs(p), ","); got != "2024-01-02#e1,2024-01-02#e2" {
			t.Fatalf("inclusive single-doc range %v", got)
		}
		p, err = s.ScanEntriesRange(ctx, scope, "2024-01-02", "", 10, "")
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(hitIDs(p), ","); got != "2024-01-02#e1,2024-01-02#e2,2024-01-03#e1" {
			t.Fatalf("lower-bounded range %v", got)
		}
		p, err = s.ScanEntriesRange(ctx, scope, "", "2024-01-01", 10, "")
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(hitIDs(p), ","); got != "2024-01-01#e1" {
			t.Fatalf("upper-bounded range %v", got)
		}
	})

	t.Run("projections timeline strict monotonic seq", func(t *testing.T) {
		hits, err := s.ScanProjectionsTimeline(ctx, scope, 0, 0, 100)
		if err != nil {
			t.Fatal(err)
		}
		if len(hits) != 3 {
			t.Fatalf("timeline hits %+v", hits)
		}
		for i := 1; i < len(hits); i++ {
			if hits[i].Seq <= hits[i-1].Seq {
				t.Fatalf("seq not strictly increasing: %+v", hits)
			}
		}
		if hits[0].ProjectionID != "pp-2024-01-01" || hits[0].SourceID != "ps-2024-01-01" || hits[0].Body == "" {
			t.Fatalf("first timeline hit %+v", hits[0])
		}
		// Inclusive sequence bounds.
		mid, err := s.ScanProjectionsTimeline(ctx, scope, hits[1].Seq, hits[1].Seq, 100)
		if err != nil {
			t.Fatal(err)
		}
		if len(mid) != 1 || mid[0].ProjectionID != "pp-2024-01-02" {
			t.Fatalf("single-seq range %+v", mid)
		}
		tail, err := s.ScanProjectionsTimeline(ctx, scope, hits[1].Seq, 0, 100)
		if err != nil {
			t.Fatal(err)
		}
		if len(tail) != 2 || tail[0].Seq != hits[1].Seq || tail[1].Seq != hits[2].Seq {
			t.Fatalf("lower-bounded seq range %+v", tail)
		}
		// LIMIT truncates in append order.
		lim, err := s.ScanProjectionsTimeline(ctx, scope, 0, 0, 2)
		if err != nil {
			t.Fatal(err)
		}
		if len(lim) != 2 || lim[0].Seq != hits[0].Seq || lim[1].Seq != hits[1].Seq {
			t.Fatalf("limited timeline %+v", lim)
		}
	})

	t.Run("drift exclusion is immediate", func(t *testing.T) {
		primDrift(t, s, "2024-01-01", b1)
		// The drifted document's entries vanish from the scan; order of the survivors is preserved.
		p, err := s.ScanEntriesRange(ctx, scope, "", "", 10, "")
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(hitIDs(p), ","); got != "2024-01-02#e1,2024-01-02#e2,2024-01-03#e1" {
			t.Fatalf("scan after drift %v", got)
		}
		// And its projection vanishes from the timeline, with no gap in monotonicity.
		hits, err := s.ScanProjectionsTimeline(ctx, scope, 0, 0, 100)
		if err != nil {
			t.Fatal(err)
		}
		if len(hits) != 2 || hits[0].ProjectionID != "pp-2024-01-02" || hits[1].ProjectionID != "pp-2024-01-03" {
			t.Fatalf("timeline after drift %+v", hits)
		}
		for i := 1; i < len(hits); i++ {
			if hits[i].Seq <= hits[i-1].Seq {
				t.Fatalf("seq not strictly increasing after drift: %+v", hits)
			}
		}
	})
}

func TestClosureAwareAggregation(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	// The paper's running example: e1 requires e2 and e3, e4 corrects e3, e5 supplements e4.
	primDoc(t, s, "D2", []Entry{{EID: "e2", Body: "faultdata alpha e2"}}, nil)
	primDoc(t, s, "D3", []Entry{{EID: "e3", Body: "faultdata alpha e3"}}, nil)
	b4 := primDoc(t, s, "D4", []Entry{{EID: "e4", Body: "faultdata alpha e4"}}, []Link{{Src: "e4", Kind: Corrects, Dst: at("D3", "e3")}})
	primDoc(t, s, "D5", []Entry{{EID: "e5", Body: "faultdata alpha e5"}}, []Link{{Src: "e5", Kind: Supplements, Dst: at("D4", "e4")}})
	primDoc(t, s, "D1", []Entry{{EID: "e1", Body: "faultdata alpha e1"}}, []Link{
		{Src: "e1", Kind: Requires, Dst: at("D2", "e2")},
		{Src: "e1", Kind: Requires, Dst: at("D3", "e3")},
	})
	// Healthy multi-document sessions sharing the query token.
	primDoc(t, s, "H1", []Entry{{EID: "h1", Body: "faultdata beta h1"}}, nil)
	primDoc(t, s, "H2", []Entry{{EID: "h2", Body: "faultdata beta h2"}}, []Link{{Src: "h2", Kind: Requires, Dst: at("H1", "h1")}})
	// An unrelated healthy document outside the query token.
	primDoc(t, s, "H3", []Entry{{EID: "h3", Body: "unrelated gamma notes"}}, nil)

	// Sanity: before the fault the two counts agree.
	if n, err := s.CountRowLevel(ctx, scope, "faultdata"); err != nil || n != 7 {
		t.Fatalf("pre-drift row-level count %d err %v", n, err)
	}
	if n, err := s.CountClosureAware(ctx, scope, "faultdata"); err != nil || n != 7 {
		t.Fatalf("pre-drift closure-aware count %d err %v", n, err)
	}

	// e4's source drifts: the closure of e1 (and of e3, e4, e5) is now faulted, while e1, e2, e3
	// and e5 still re-prove at row level.
	primDrift(t, s, "D4", b4)

	row, err := s.CountRowLevel(ctx, scope, "faultdata")
	if err != nil {
		t.Fatal(err)
	}
	// Row-level Visible_T counting leaks the readable siblings of the faulted closure: e1, e2, e3
	// and e5 are still counted, plus healthy h1, h2.
	if row != 6 {
		t.Fatalf("row-level count %d, want 6 (leak of faulted-closure siblings)", row)
	}

	ca, err := s.CountClosureAware(ctx, scope, "faultdata")
	if err != nil {
		t.Fatal(err)
	}
	// Closure-aware counting withholds every entry whose own closure is faulted: e1, e3, e4, e5
	// contribute nothing. Only e2 (closure {e2} alone is intact) and the healthy sessions count.
	if ca != 3 {
		t.Fatalf("closure-aware count %d, want 3", ca)
	}
	if ca >= row {
		t.Fatalf("closure-aware count %d must be strictly below the leaking row-level count %d", ca, row)
	}

	// Exact count on healthy closures only.
	if n, err := s.CountClosureAware(ctx, scope, "beta"); err != nil || n != 2 {
		t.Fatalf("healthy-closure count %d err %v, want 2", n, err)
	}

	// Partition additivity over the whole scope, empty query included.
	g, err := s.GroupCountByDocClosureAware(ctx, scope, "faultdata")
	if err != nil {
		t.Fatal(err)
	}
	sum := 0
	for d, n := range g {
		sum += n
		// No faulted closure contributes to any per-document count.
		if d == "D1" || d == "D3" || d == "D4" || d == "D5" {
			t.Fatalf("faulted document %s contributes %d to the partition", d, n)
		}
	}
	if sum != ca {
		t.Fatalf("partition sum %d != closure-aware count %d (groups %v)", sum, ca, g)
	}
	want := map[string]int{"D2": 1, "H1": 1, "H2": 1}
	if fmt.Sprint(g) != fmt.Sprint(want) {
		t.Fatalf("groups %v, want %v", g, want)
	}

	// Empty query aggregates every active head entry, and stays additive.
	allRow, err := s.CountRowLevel(ctx, scope, "")
	if err != nil || allRow != 7 {
		t.Fatalf("empty-query row-level count %d err %v, want 7", allRow, err)
	}
	allCA, err := s.CountClosureAware(ctx, scope, "")
	if err != nil || allCA != 4 {
		t.Fatalf("empty-query closure-aware count %d err %v, want 4", allCA, err)
	}
	gall, err := s.GroupCountByDocClosureAware(ctx, scope, "")
	if err != nil {
		t.Fatal(err)
	}
	sum = 0
	for _, n := range gall {
		sum += n
	}
	if sum != allCA || gall["H3"] != 1 {
		t.Fatalf("empty-query partition %v sum %d count %d", gall, sum, allCA)
	}

	// Empty scope fails closed everywhere.
	for _, err := range []error{
		func() error { _, err := s.CountRowLevel(ctx, "", ""); return err }(),
		func() error { _, err := s.CountClosureAware(ctx, "", ""); return err }(),
		func() error { _, err := s.GroupCountByDocClosureAware(ctx, "", ""); return err }(),
		func() error { _, err := s.ScanProjectionsTimeline(ctx, "", 0, 0, 1); return err }(),
		func() error { _, err := s.ScanEntriesRange(ctx, "", "", "", 1, ""); return err }(),
		func() error { _, err := s.SearchFTS(ctx, "", "x", 1, "", FilterBeforeLimit); return err }(),
		func() error { _, err := s.SearchProjectionsFTS(ctx, "", "x", 1, ""); return err }(),
	} {
		if !errors.Is(err, ErrScope) {
			t.Errorf("empty scope: %v", err)
		}
	}
}

func TestCountRowLevelEntryManifestNoInversion(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	bodyOK := []byte(`{"session":"s-ok","turn":"intact"}`)
	bodyBad := []byte(`{"session":"s-bad","turn":"will-drift"}`)
	if err := s.PutSource(ctx, scope, "s-ok", bodyOK); err != nil {
		t.Fatal(err)
	}
	if err := s.PutSource(ctx, scope, "s-bad", bodyBad); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-ok", Source: "s-ok", End: len(bodyOK), Body: string(bodyOK)}); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-bad", Source: "s-bad", End: len(bodyBad), Body: string(bodyBad)}); err != nil {
		t.Fatal(err)
	}

	if _, err := s.CommitEntries(ctx, scope, "daily-1", []EntrySpec{
		{EID: "e_ok", Body: "sharedtoken healthy entry", Manifest: []string{"p-ok"}},
		{EID: "e_bad", Body: "sharedtoken faulted entry", Manifest: []string{"p-bad"}},
	}, nil); err != nil {
		t.Fatal(err)
	}
	primDoc(t, s, "dep-1", []Entry{{EID: "e_dep", Body: "sharedtoken depends on fault"}}, []Link{
		{Src: "e_dep", Kind: Requires, Dst: Anchor{Doc: "daily-1", Revision: 1, EID: "e_bad"}},
	})

	// Drift s-bad only:
	// - e_ok still re-proves at entry granularity; e_dep still re-proves its own row -> CountRowLevel = 2.
	// - e_dep's closure fails because it requires e_bad -> CountClosureAware = 1 (e_ok only).
	tampered := append([]byte(nil), bodyBad...)
	tampered[len(tampered)-2] ^= 1
	if err := s.PutSource(ctx, scope, "s-bad", tampered); err != nil {
		t.Fatal(err)
	}

	row, err := s.CountRowLevel(ctx, scope, "sharedtoken")
	if err != nil {
		t.Fatal(err)
	}
	ca, err := s.CountClosureAware(ctx, scope, "sharedtoken")
	if err != nil {
		t.Fatal(err)
	}
	if row != 2 || ca != 1 || ca > row {
		t.Fatalf("CountRowLevel=%d (want 2), CountClosureAware=%d (want 1); CountClosureAware <= CountRowLevel must hold", row, ca)
	}
}

func TestSearchProjectionsFTS(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	sources := []struct {
		sid, pid, body string
		drift, revoke  bool
	}{
		{"sp-0", "pp-0", "wal archiving corrupted tape segment zero", true, false},
		{"sp-1", "pp-1", "wal archiving withdrawn tape segment one", false, true},
		{"sp-2", "pp-2", "wal archiving keeps write ahead log durable", false, false},
		{"sp-3", "pp-3", "streaming replicas serve read traffic", false, false},
		{"sp-4", "pp-4", "archiving older wal segments safely", false, false},
	}
	raw := map[string][]byte{}
	for _, x := range sources {
		b := []byte(x.body)
		raw[x.sid] = b
		if err := s.PutSource(ctx, scope, x.sid, b); err != nil {
			t.Fatal(err)
		}
		if err := s.PutProjection(ctx, scope, Projection{ID: x.pid, Source: x.sid, End: len(b), Body: x.body}); err != nil {
			t.Fatal(err)
		}
		if x.drift {
			tampered := append([]byte(nil), b...)
			tampered[0] ^= 1
			if err := s.PutSource(ctx, scope, x.sid, tampered); err != nil {
				t.Fatal(err)
			}
		}
		if x.revoke {
			if err := s.WithdrawSource(ctx, scope, x.sid); err != nil {
				t.Fatal(err)
			}
		}
	}

	// Exact phrase + pre-LIMIT filtering: pp-0 (drifted) and pp-1 (withdrawn) are excluded before LIMIT=1.
	p1, err := s.SearchProjectionsFTS(ctx, scope, `"wal archiving"`, 1, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(p1.Hits) != 1 || p1.Hits[0].ProjectionID != "pp-2" || p1.Next != "" {
		t.Fatalf("phrase page = %+v, want single hit pp-2 with empty Next", p1)
	}

	// Negation + keyset pagination across all pages.
	p1, err = s.SearchProjectionsFTS(ctx, scope, `wal -corrupted`, 1, "")
	if err != nil || len(p1.Hits) != 1 || p1.Hits[0].ProjectionID != "pp-2" || p1.Next == "" {
		t.Fatalf("negation page 1 = %+v, err=%v", p1, err)
	}
	p2, err := s.SearchProjectionsFTS(ctx, scope, `wal -corrupted`, 1, p1.Next)
	if err != nil || len(p2.Hits) != 1 || p2.Hits[0].ProjectionID != "pp-4" || p2.Next != "" {
		t.Fatalf("negation page 2 = %+v, err=%v", p2, err)
	}

	// OR query.
	pOr, err := s.SearchProjectionsFTS(ctx, scope, `replicas OR durable`, 10, "")
	if err != nil || len(pOr.Hits) != 2 || pOr.Hits[0].ProjectionID != "pp-2" || pOr.Hits[1].ProjectionID != "pp-3" {
		t.Fatalf("OR page = %+v, err=%v", pOr, err)
	}

	// Cursor domain separation: SearchProjectionsFTS cursor cannot be replayed across queries, scopes, or SearchFTS.
	if _, err := s.SearchProjectionsFTS(ctx, scope, "wal", 1, p1.Next); !errors.Is(err, ErrCursor) {
		t.Errorf("wrong query replay: %v", err)
	}
	if _, err := s.SearchProjectionsFTS(ctx, "other", `wal -corrupted`, 1, p1.Next); !errors.Is(err, ErrCursor) {
		t.Errorf("wrong scope replay: %v", err)
	}
	if _, err := s.SearchFTS(ctx, scope, `wal -corrupted`, 1, p1.Next, FilterBeforeLimit); !errors.Is(err, ErrCursor) {
		t.Errorf("replay into SearchFTS: %v", err)
	}
	if _, err := s.SearchProjectionsFTS(ctx, scope, `wal -corrupted`, 1, "!!"); !errors.Is(err, ErrCursor) {
		t.Errorf("malformed cursor: %v", err)
	}
}

func TestProjectionFilterOptsPreLimitAndCursorDomain(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// Invalid BranchState must be rejected at write time.
	rawCheck := []byte("quorum check payload")
	if err := s.PutSource(ctx, scope, "src-invalid-bs", rawCheck); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{
		ID:          "p-invalid-bs",
		Source:      "src-invalid-bs",
		End:         len(rawCheck),
		Body:        string(rawCheck),
		BranchState: "rewound_typo",
	}); err == nil {
		t.Fatal("PutProjection accepted invalid BranchState")
	}

	const selfSession = "live-self-session"
	if err := s.PutSource(ctx, scope, selfSession, []byte("deployment quorum self session live buffer")); err != nil {
		t.Fatal(err)
	}

	// Insert 40 gated projections at the head of the append timeline:
	// - 14 control-plane meta projections (is_meta=true)
	// - 13 rewound branch projections (branch_state='inactive')
	// - 13 self-session projections (source_id='live-self-session')
	for i := 0; i < 40; i++ {
		pid := fmt.Sprintf("p-head-%02d", i)
		body := fmt.Sprintf("deployment quorum trace event %02d", i)
		switch {
		case i < 14:
			sid := fmt.Sprintf("src-meta-%02d", i)
			raw := []byte(body)
			if err := s.PutSource(ctx, scope, sid, raw); err != nil {
				t.Fatal(err)
			}
			if err := s.PutProjection(ctx, scope, Projection{
				ID:     pid,
				Source: sid,
				End:    len(raw),
				Body:   body,
				IsMeta: true,
			}); err != nil {
				t.Fatal(err)
			}
		case i < 27:
			sid := fmt.Sprintf("src-inact-%02d", i)
			raw := []byte(body)
			if err := s.PutSource(ctx, scope, sid, raw); err != nil {
				t.Fatal(err)
			}
			if err := s.PutProjection(ctx, scope, Projection{
				ID:          pid,
				Source:      sid,
				End:         len(raw),
				Body:        body,
				BranchState: "inactive",
			}); err != nil {
				t.Fatal(err)
			}
		default:
			if err := s.PutProjection(ctx, scope, Projection{
				ID:     pid,
				Source: selfSession,
				End:    len("deployment quorum self session live buffer"),
				Body:   body,
			}); err != nil {
				t.Fatal(err)
			}
		}
	}

	// Append 5 active evidence projections at the tail of the timeline.
	var wantIDs []string
	for i := 0; i < 5; i++ {
		sid := fmt.Sprintf("src-tail-%02d", i)
		pid := fmt.Sprintf("p-tail-%02d", i)
		body := fmt.Sprintf("deployment quorum committed evidence %02d", i)
		raw := []byte(body)
		if err := s.PutSource(ctx, scope, sid, raw); err != nil {
			t.Fatal(err)
		}
		if err := s.PutProjection(ctx, scope, Projection{
			ID:     pid,
			Source: sid,
			End:    len(raw),
			Body:   body,
		}); err != nil {
			t.Fatal(err)
		}
		wantIDs = append(wantIDs, pid)
	}

	strictOpts := ProjectionFilterOpts{ExcludeSourceID: selfSession}

	// 1. SearchProjectionsFTSWithOpts (FilterBeforeLimit, page size 3):
	// First page must be full (3 hits), zero short pages, zero meta/inactive/self-session leaks.
	p1, err := s.SearchProjectionsFTSWithOpts(ctx, scope, `"deployment quorum"`, 3, "", FilterBeforeLimit, strictOpts)
	if err != nil {
		t.Fatalf("SearchProjectionsFTSWithOpts page 1: %v", err)
	}
	if len(p1.Hits) != 3 || p1.Next == "" {
		t.Fatalf("SearchProjectionsFTSWithOpts page 1 expected 3 hits and non-empty Next, got %+v", p1)
	}
	p2, err := s.SearchProjectionsFTSWithOpts(ctx, scope, `"deployment quorum"`, 3, p1.Next, FilterBeforeLimit, strictOpts)
	if err != nil {
		t.Fatalf("SearchProjectionsFTSWithOpts page 2: %v", err)
	}
	if len(p2.Hits) != 2 || p2.Next != "" {
		t.Fatalf("SearchProjectionsFTSWithOpts page 2 expected 2 hits and empty Next, got %+v", p2)
	}

	var gotFTS []string
	for _, h := range append(append([]ProjectionHit(nil), p1.Hits...), p2.Hits...) {
		if h.IsMeta || h.BranchState != "active" || h.SourceID == selfSession {
			t.Fatalf("gated projection leaked into active FTS results: %+v", h)
		}
		gotFTS = append(gotFTS, h.ProjectionID)
	}
	if strings.Join(gotFTS, ",") != strings.Join(wantIDs, ",") {
		t.Fatalf("FTS tail IDs = %v, want %v", gotFTS, wantIDs)
	}

	// Ablation: FilterAfterLimit suffers a false empty page because the first 40 matches are gated.
	pAfter, err := s.SearchProjectionsFTSWithOpts(ctx, scope, `"deployment quorum"`, 3, "", FilterAfterLimit, strictOpts)
	if err != nil {
		t.Fatalf("SearchProjectionsFTSWithOpts(FilterAfterLimit): %v", err)
	}
	if len(pAfter.Hits) != 0 {
		t.Fatalf("FilterAfterLimit expected 0 hits behind 40 gated rows, got %+v", pAfter)
	}

	// 2. ScanProjectionsTimelineWithOpts (page size 3):
	tp1, err := s.ScanProjectionsTimelineWithOpts(ctx, scope, 0, 0, 3, "", strictOpts)
	if err != nil {
		t.Fatalf("ScanProjectionsTimelineWithOpts page 1: %v", err)
	}
	if len(tp1.Hits) != 3 || tp1.Next == "" {
		t.Fatalf("ScanProjectionsTimelineWithOpts page 1 expected 3 hits and non-empty Next, got %+v", tp1)
	}
	tp2, err := s.ScanProjectionsTimelineWithOpts(ctx, scope, 0, 0, 3, tp1.Next, strictOpts)
	if err != nil {
		t.Fatalf("ScanProjectionsTimelineWithOpts page 2: %v", err)
	}
	if len(tp2.Hits) != 2 || tp2.Next != "" {
		t.Fatalf("ScanProjectionsTimelineWithOpts page 2 expected 2 hits and empty Next, got %+v", tp2)
	}
	var gotTimeline []string
	for _, h := range append(append([]ProjectionHit(nil), tp1.Hits...), tp2.Hits...) {
		if h.IsMeta || h.BranchState != "active" || h.SourceID == selfSession {
			t.Fatalf("gated projection leaked into timeline results: %+v", h)
		}
		gotTimeline = append(gotTimeline, h.ProjectionID)
	}
	if strings.Join(gotTimeline, ",") != strings.Join(wantIDs, ",") {
		t.Fatalf("timeline tail IDs = %v, want %v", gotTimeline, wantIDs)
	}

	// 3. Opt-in flags surface meta and inactive rows accurately, and HMAC cursor replay across
	// ANY option change is strictly rejected with ErrCursor.
	pInact, err := s.SearchProjectionsFTSWithOpts(ctx, scope, `"deployment quorum"`, 3, "", FilterBeforeLimit, ProjectionFilterOpts{
		IncludeInactive: true,
		ExcludeSourceID: selfSession,
	})
	if err != nil || len(pInact.Hits) != 3 || pInact.Next == "" {
		t.Fatalf("IncludeInactive page 1 = %+v, err=%v", pInact, err)
	}
	if pInact.Hits[0].BranchState != "inactive" {
		t.Fatalf("expected inactive head hit when IncludeInactive=true, got %+v", pInact.Hits[0])
	}

	// Cross-option cursor replay checks (SearchProjectionsFTSWithOpts):
	for name, badOpts := range map[string]ProjectionFilterOpts{
		"IncludeInactive=true -> false": {IncludeInactive: false, ExcludeSourceID: selfSession},
		"IncludeMeta flipped":           {IncludeMeta: true, IncludeInactive: true, ExcludeSourceID: selfSession},
		"ExcludeSourceID cleared":       {IncludeInactive: true, ExcludeSourceID: ""},
		"ExcludeSourceID changed":       {IncludeInactive: true, ExcludeSourceID: "another-session"},
	} {
		if _, err := s.SearchProjectionsFTSWithOpts(ctx, scope, `"deployment quorum"`, 3, pInact.Next, FilterBeforeLimit, badOpts); !errors.Is(err, ErrCursor) {
			t.Errorf("FTS cursor replay (%s) err = %v, want ErrCursor", name, err)
		}
	}
	if _, err := s.SearchProjectionsFTSWithOpts(ctx, scope, `"deployment quorum"`, 3, pInact.Next, FilterAfterLimit, ProjectionFilterOpts{
		IncludeInactive: true,
		ExcludeSourceID: selfSession,
	}); !errors.Is(err, ErrCursor) {
		t.Errorf("FTS cursor replay across SearchFilter err = %v, want ErrCursor", err)
	}

	// Cross-option & cross-primitive cursor replay checks (ScanProjectionsTimelineWithOpts):
	tInact, err := s.ScanProjectionsTimelineWithOpts(ctx, scope, 0, 0, 3, "", ProjectionFilterOpts{
		IncludeInactive: true,
		ExcludeSourceID: selfSession,
	})
	if err != nil || tInact.Next == "" {
		t.Fatalf("timeline IncludeInactive page 1 = %+v, err=%v", tInact, err)
	}
	if _, err := s.ScanProjectionsTimelineWithOpts(ctx, scope, 0, 0, 3, tInact.Next, strictOpts); !errors.Is(err, ErrCursor) {
		t.Errorf("timeline cursor replay IncludeInactive=true -> false: %v", err)
	}
	if _, err := s.ScanProjectionsTimelineWithOpts(ctx, scope, 1, 0, 3, tInact.Next, ProjectionFilterOpts{
		IncludeInactive: true,
		ExcludeSourceID: selfSession,
	}); !errors.Is(err, ErrCursor) {
		t.Errorf("timeline cursor replay across fromSeq: %v", err)
	}
	if _, err := s.SearchProjectionsFTSWithOpts(ctx, scope, `"deployment quorum"`, 3, tInact.Next, FilterBeforeLimit, ProjectionFilterOpts{
		IncludeInactive: true,
		ExcludeSourceID: selfSession,
	}); !errors.Is(err, ErrCursor) {
		t.Errorf("timeline cursor replayed into FTS: %v", err)
	}
}
