package pgstore

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
)

func TestExecReadOnlyClosureSQLGatingAndLeastPrivilegeRole(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// Empty scope fails closed.
	if _, err := s.ExecReadOnlyClosureSQL(ctx, "", "SELECT count(*) FROM v_active_d"); !errors.Is(err, ErrScope) {
		t.Fatalf("empty scope err = %v, want ErrScope", err)
	}

	// Build fixture in target scope:
	// 1. Healthy standalone document H1 ("alpha healthy safe")
	// 2. Drifted source document F_drift ("alpha drifted secret")
	// 3. Withdrawn source document F_withdrawn ("alpha withdrawn secret")
	// 4. Transitive W^up_T dependent T_dep1 ("alpha transitive dep1") -> requires F_drift
	//    and T_dep2 ("alpha transitive dep2") -> requires T_dep1 (2-hop W^up_T taint!)
	//    while T_dep1 and T_dep2 have completely intact own sources/projections (p-tdep1, p-tdep2)!
	// 5. Co-tenant daily document via CommitEntries with healthy e_cotenant_ok ("alpha cotenant ok")
	//    and faulted e_cotenant_bad ("alpha cotenant bad" backed by drifted source).
	// 6. Control-plane (is_meta=true) and rewound (branch_state='inactive') M_0 projections,
	//    plus another tenant scope "other-scope" that must stay isolated.

	primDoc(t, s, "H1", []Entry{{EID: "h1", Body: "alpha healthy safe"}}, nil)
	bDrift := primDoc(t, s, "F_drift", []Entry{{EID: "fd", Body: "alpha drifted secret"}}, nil)
	primDoc(t, s, "F_withdrawn", []Entry{{EID: "fw", Body: "alpha withdrawn secret"}}, nil)
	primDoc(t, s, "T_dep1", []Entry{{EID: "td1", Body: "alpha transitive dep1"}}, []Link{
		{Src: "td1", Kind: Requires, Dst: at("F_drift", "fd")},
	})
	primDoc(t, s, "T_dep2", []Entry{{EID: "td2", Body: "alpha transitive dep2"}}, []Link{
		{Src: "td2", Kind: Requires, Dst: at("T_dep1", "td1")},
	})

	rawCoOK := []byte(`{"turn":"cotenant-ok"}`)
	if err := s.PutSource(ctx, scope, "src-co-ok", rawCoOK); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-co-ok", Source: "src-co-ok", End: len(rawCoOK), Body: "cotenant ok projection"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.CommitEntries(ctx, scope, "DailyCo", []EntrySpec{
		{EID: "e_co_ok", Body: "alpha cotenant ok", Manifest: []string{"p-co-ok"}},
		{EID: "e_co_bad", Body: "alpha cotenant bad", Manifest: []string{"pp-F_drift"}},
	}, nil); err != nil {
		t.Fatal(err)
	}

	// Extra M_0 projections: meta, inactive, and standalone unreferenced active projection.
	rawM0 := []byte("m0 auxiliary source tape")
	if err := s.PutSource(ctx, scope, "src-m0-aux", rawM0); err != nil {
		t.Fatal(err)
	}
	for _, p := range []Projection{
		{ID: "p-m0-meta", Source: "src-m0-aux", End: len(rawM0), Body: "meta control plane", IsMeta: true},
		{ID: "p-m0-inactive", Source: "src-m0-aux", End: len(rawM0), Body: "inactive rewound turn", BranchState: "inactive"},
		{ID: "p-m0-clean", Source: "src-m0-aux", End: len(rawM0), Body: "clean standalone projection"},
	} {
		if err := s.PutProjection(ctx, scope, p); err != nil {
			t.Fatal(err)
		}
	}

	// Other scope row that must never appear in scope "t".
	if err := s.PutSource(ctx, "other-scope", "src-other", rawM0); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, "other-scope", Projection{ID: "p-other", Source: "src-other", End: len(rawM0), Body: "other scope projection"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, "other-scope", "OtherDoc", []Entry{{EID: "o1", Body: "alpha other tenant"}}, nil, []string{"p-other"}); err != nil {
		t.Fatal(err)
	}

	// Inject drift on F_drift and withdrawal on F_withdrawn.
	primDrift(t, s, "F_drift", bDrift)
	if err := s.WithdrawSource(ctx, scope, "ps-F_withdrawn"); err != nil {
		t.Fatal(err)
	}

	// (a) Closure-gated v_active_d query allowing scalar replace(...) and quoted alias AS "update":
	// Only H1 ("alpha healthy safe") and DailyCo#e_co_ok ("alpha cotenant ok") survive!
	// F_drift, F_withdrawn, T_dep1 (1-hop W^up_T), T_dep2 (2-hop W^up_T), DailyCo#e_co_bad, and OtherDoc are all excluded!
	rows, err := s.ExecReadOnlyClosureSQL(ctx, scope,
		`SELECT count(*), replace(body, 'a', 'b') AS "update" FROM v_active_d GROUP BY body ORDER BY "update"`)
	if err != nil {
		t.Fatalf("ExecReadOnlyClosureSQL(v_active_d) failed: %v", err)
	}
	if len(rows) != 2 {
		t.Fatalf("expected 2 healthy rows in v_active_d, got %d: %+v", len(rows), rows)
	}
	gotUpdates := []string{rows[0]["update"].(string), rows[1]["update"].(string)}
	wantUpdates := []string{"blphb cotenbnt ok", "blphb heblthy sbfe"}
	if strings.Join(gotUpdates, "|") != strings.Join(wantUpdates, "|") {
		t.Fatalf("v_active_d replace/alias values = %v, want %v", gotUpdates, wantUpdates)
	}
	for i, r := range rows {
		if r["count"] != int64(1) {
			t.Fatalf("row %d count = %v (%T), want int64(1)", i, r["count"], r["count"])
		}
	}

	// Verify active SQL role inside execution is smash_closure_reader.
	roleRows, err := s.ExecReadOnlyClosureSQL(ctx, scope, `SELECT current_user AS role FROM v_active_d LIMIT 1`)
	if err != nil || len(roleRows) != 1 || roleRows[0]["role"] != "smash_closure_reader" {
		t.Fatalf("expected current_user=smash_closure_reader, got rows=%+v err=%v", roleRows, err)
	}

	// Verify v_visible_m0 excludes drifted (pp-F_drift), withdrawn (pp-F_withdrawn),
	// W^up_T-backing projections (pp-T_dep1, pp-T_dep2!), is_meta (p-m0-meta),
	// branch_state='inactive' (p-m0-inactive), and other-scope (p-other),
	// leaving ONLY pp-H1, p-co-ok, and p-m0-clean!
	m0Rows, err := s.ExecReadOnlyClosureSQL(ctx, scope,
		`SELECT projection_id FROM pg_temp.v_visible_m0 ORDER BY projection_id`)
	if err != nil {
		t.Fatalf("ExecReadOnlyClosureSQL(v_visible_m0) failed: %v", err)
	}
	var gotProjs []string
	for _, r := range m0Rows {
		gotProjs = append(gotProjs, r["projection_id"].(string))
	}
	if want := "p-co-ok,p-m0-clean,pp-H1"; strings.Join(gotProjs, ",") != want {
		t.Fatalf("v_visible_m0 projections = %v, want %s", gotProjs, want)
	}

	// Explicit JOIN and CTE over v_active_d and v_visible_m0 must succeed.
	cteRows, err := s.ExecReadOnlyClosureSQL(ctx, scope, `
		WITH d AS (SELECT doc_id, eid FROM v_active_d),
		     m AS (SELECT projection_id FROM v_visible_m0)
		SELECT count(*) AS pairs FROM d JOIN m ON m.projection_id = 'pp-' || d.doc_id`)
	if err != nil || len(cteRows) != 1 || cteRows[0]["pairs"] != int64(1) {
		t.Fatalf("CTE + explicit JOIN failed: rows=%+v err=%v", cteRows, err)
	}

	// Pre-validator security test matrix: every forbidden construct must fail closed before execution.
	blockedQueries := map[string]string{
		"comma join with raw table": `SELECT * FROM v_active_d, pm_entries`,
		"comma join two views":      `SELECT * FROM v_active_d, v_visible_m0`,
		"raw pm_entries":            `SELECT * FROM pm_entries`,
		"quoted raw pm_entries":     `SELECT * FROM "pm_entries"`,
		"raw pm_projections":        `SELECT * FROM pm_projections`,
		"raw pm_sources":            `SELECT * FROM pm_sources`,
		"raw pm_source_chunks":      `SELECT * FROM pm_source_chunks`,
		"raw pm_source_chunk_refs":  `SELECT * FROM pm_source_chunk_refs`,
		"raw pm_source_body":        `SELECT pm_source_body('t', 's1') FROM v_active_d`,
		"raw pm function call":      `SELECT pm_projection_reason('t', 'pp-H1') FROM v_active_d`,
		"pg_catalog access":         `SELECT * FROM pg_catalog.pg_tables`,
		"pg_tables direct":          `SELECT * FROM pg_tables`,
		"information_schema access": `SELECT * FROM information_schema.tables`,
		"dollar quotes":             `SELECT $$alpha$$ FROM v_active_d`,
		"tagged dollar quotes":      `SELECT $tag$alpha$tag$ FROM v_active_d`,
		"select into":               `SELECT * INTO leaked_copy FROM v_active_d`,
		"for update":                `SELECT * FROM v_active_d FOR UPDATE`,
		"for share":                 `SELECT * FROM v_active_d FOR SHARE`,
		"for no key update":         `SELECT * FROM v_active_d FOR NO KEY UPDATE`,
		"multi statement":           `SELECT count(*) FROM v_active_d; SELECT * FROM pm_entries`,
		"update mutation":           `UPDATE pm_entries SET body = 'x'`,
		"delete in cte":             `WITH x AS (DELETE FROM pm_entries RETURNING *) SELECT * FROM x`,
		"insert mutation":           `INSERT INTO pm_sources (scope, source_id, body) VALUES ('t', 'x', '')`,
		"set role Reset":            `RESET ROLE`,
		"set config":                `SELECT set_config('role', 'pledgemem', true) FROM v_active_d`,
		"current_setting leak":      `SELECT current_setting('smash.active_d_json', true) FROM v_active_d`,
		"unicode ident escape":      `SELECT * FROM U&"\0070\006d_entries"`,
	}
	for name, q := range blockedQueries {
		if res, err := s.ExecReadOnlyClosureSQL(ctx, scope, q); err == nil {
			t.Errorf("pre-validator failed to block %s (%q); got rows=%+v", name, q, res)
		}
	}

	// (b) Whitebox PostgreSQL engine test: even if a caller bypasses the Go pre-validator and runs
	// raw SQL directly inside the SET LOCAL ROLE smash_closure_reader snapshot, PostgreSQL itself
	// rejects base-table access with "permission denied for table pm_entries"!
	for _, tbl := range []string{"pm_entries", "pm_projections", "pm_sources", "pm_source_chunks", "pm_source_chunk_refs"} {
		_, err := s.execClosureSQLUnchecked(ctx, scope, "SELECT * FROM "+tbl)
		if err == nil {
			t.Fatalf("whitebox engine bypass on %s succeeded; expected PostgreSQL permission denied", tbl)
		}
		wantMsg := "permission denied for table " + tbl
		if !strings.Contains(err.Error(), wantMsg) {
			t.Fatalf("whitebox engine bypass on %s err = %q, want substring %q", tbl, err.Error(), wantMsg)
		}
	}
}

func TestExecReadOnlyClosureSQLConcurrentIsolation(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	for _, sc := range []struct {
		scope string
		count int
	}{
		{"tenant-a", 2},
		{"tenant-b", 3},
	} {
		for i := 0; i < sc.count; i++ {
			raw := []byte("source for " + sc.scope)
			sid := sc.scope + "-s" + string(rune('0'+i))
			pid := sc.scope + "-p" + string(rune('0'+i))
			did := sc.scope + "-d" + string(rune('0'+i))
			if err := s.PutSource(ctx, sc.scope, sid, raw); err != nil {
				t.Fatal(err)
			}
			if err := s.PutProjection(ctx, sc.scope, Projection{ID: pid, Source: sid, End: len(raw), Body: string(raw)}); err != nil {
				t.Fatal(err)
			}
			if _, err := s.Commit(ctx, sc.scope, did, []Entry{{EID: "e1", Body: sc.scope + " body"}}, nil, []string{pid}); err != nil {
				t.Fatal(err)
			}
		}
	}

	var wg sync.WaitGroup
	errs := make(chan error, 16)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			sc := "tenant-a"
			want := int64(2)
			if idx%2 == 1 {
				sc = "tenant-b"
				want = int64(3)
			}
			for iter := 0; iter < 5; iter++ {
				rows, err := s.ExecReadOnlyClosureSQL(ctx, sc, `SELECT count(*) AS n FROM v_active_d`)
				if err != nil {
					errs <- err
					return
				}
				if len(rows) != 1 || rows[0]["n"] != want {
					errs <- errors.New("unexpected concurrent scope count")
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}
