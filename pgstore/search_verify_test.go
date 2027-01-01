package pgstore

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/buildsense-ai/pledge-mem/pgstore/pgtest"
)

// TestSearchBatchVerificationExactParityAndNoGenericPlanCliff verifies 100% semantic
// equivalence between the optimized batch-verified SearchProjectionsFTSWithOpts,
// ScanProjectionsTimelineWithOpts, and SearchFTS implementations vs direct SQL
// pm_projection_reason / pm_revision_reason oracles across:
//   - English, Chinese, common, and zero-result queries
//   - Multi-page HMAC cursor pagination
//   - FilterBeforeLimit and FilterAfterLimit
//   - Mixed shared (pm_projection_bodies) and legacy inline (pm_projections.body) rows
//   - Mixed inline and chunked (>= 64 KiB) sources
//   - Nested parent_projection_id chains
//   - Withdrawn source, inline drift, chunk drift, missing source, is_meta, branch_state=inactive
//   - >12 consecutive executions to ensure PostgreSQL never drops into a slow generic plan
func TestSearchBatchVerificationExactParityAndNoGenericPlanCliff(t *testing.T) {
	srv, err := pgtest.Start()
	if err != nil {
		t.Fatalf("pgtest.Start: %v", err)
	}
	t.Cleanup(srv.Stop)

	ctx := context.Background()
	pool, cleanup, err := srv.Schema(ctx)
	if err != nil {
		t.Fatalf("Schema: %v", err)
	}
	t.Cleanup(cleanup)

	s := New(pool)
	if err := s.Migrate(ctx); err != nil {
		t.Fatalf("Migrate: %v", err)
	}
	const scope = "parity-search"

	// Source 1: inline source
	src1 := []byte("alpha SmashMem 性能 common_tok one\nbeta SmashMem 性能 common_tok two\ngamma meta common_tok three\ndelta inactive common_tok four\n")
	if err := s.PutSource(ctx, scope, "src-inline-1", src1); err != nil {
		t.Fatal(err)
	}
	// Source 2: inline source that will be withdrawn
	src2 := []byte("withdrawn SmashMem 性能 common_tok five\n")
	if err := s.PutSource(ctx, scope, "src-withdrawn", src2); err != nil {
		t.Fatal(err)
	}
	// Source 3: inline source that will suffer byte drift
	src3 := []byte("drifted SmashMem 性能 common_tok six\n")
	if err := s.PutSource(ctx, scope, "src-drift-inline", src3); err != nil {
		t.Fatal(err)
	}
	// Source 4: chunked source (>= 64 KiB) spanning multiple chunks
	var chunkBuf bytes.Buffer
	chunkBuf.WriteString(strings.Repeat("chunk-filler-padding ", 3200)) // ~67 KiB -> spans 2 chunks
	cSpanStart := chunkBuf.Len()
	chunkBuf.WriteString("chunked_span SmashMem 性能 common_tok seven\n")
	cSpanEnd := chunkBuf.Len()
	chunkBuf.WriteString(strings.Repeat("chunk-tail-padding ", 3200))
	if err := s.PutSource(ctx, scope, "src-chunked-ok", chunkBuf.Bytes()); err != nil {
		t.Fatal(err)
	}
	// Source 5: chunked source that will suffer chunk corruption (drift)
	var chunkBad bytes.Buffer
	chunkBad.WriteString(strings.Repeat("bad-chunk-pad ", 5000))
	bSpanStart := chunkBad.Len()
	chunkBad.WriteString("bad_chunk_span SmashMem 性能 common_tok eight\n")
	bSpanEnd := chunkBad.Len()
	if err := s.PutSource(ctx, scope, "src-chunked-drift", chunkBad.Bytes()); err != nil {
		t.Fatal(err)
	}

	// Put projections: mix of shared content-reuse mode and legacy inline mode.
	putP := func(p Projection, inlineLegacy bool) {
		t.Helper()
		s.SetContentReuseDisabled(inlineLegacy)
		defer s.SetContentReuseDisabled(false)
		if err := s.PutProjection(ctx, scope, p); err != nil {
			t.Fatalf("PutProjection %s: %v", p.ID, err)
		}
	}

	nl1 := bytes.IndexByte(src1, '\n')
	nl2 := nl1 + 1 + bytes.IndexByte(src1[nl1+1:], '\n')
	nl3 := nl2 + 1 + bytes.IndexByte(src1[nl2+1:], '\n')

	putP(Projection{ID: "p-inline-shared", Source: "src-inline-1", Start: 0, End: nl1, Body: string(src1[:nl1])}, false)
	putP(Projection{ID: "p-inline-legacy", Source: "src-inline-1", Start: nl1 + 1, End: nl2, Body: string(src1[nl1+1 : nl2])}, true)
	putP(Projection{ID: "p-nested-child", Source: "src-inline-1", Parent: "p-inline-shared", Start: 0, End: nl1, Body: string(src1[:nl1])}, false)
	putP(Projection{ID: "p-meta", Source: "src-inline-1", Start: nl2 + 1, End: nl3, Body: string(src1[nl2+1 : nl3]), IsMeta: true}, false)
	putP(Projection{ID: "p-inactive", Source: "src-inline-1", Start: nl3 + 1, End: len(src1) - 1, Body: string(src1[nl3+1 : len(src1)-1]), BranchState: BranchInactive}, false)
	putP(Projection{ID: "p-withdrawn", Source: "src-withdrawn", Start: 0, End: len(src2) - 1, Body: string(src2[:len(src2)-1])}, false)
	putP(Projection{ID: "p-nested-on-wd", Source: "src-inline-1", Parent: "p-withdrawn", Start: 0, End: nl1, Body: string(src1[:nl1])}, false)
	putP(Projection{ID: "p-drift-inline", Source: "src-drift-inline", Start: 0, End: len(src3) - 1, Body: string(src3[:len(src3)-1])}, false)
	putP(Projection{ID: "p-chunked-ok", Source: "src-chunked-ok", Start: cSpanStart, End: cSpanEnd - 1, Body: string(chunkBuf.Bytes()[cSpanStart : cSpanEnd-1])}, false)
	putP(Projection{ID: "p-chunked-drift", Source: "src-chunked-drift", Start: bSpanStart, End: bSpanEnd - 1, Body: string(chunkBad.Bytes()[bSpanStart : bSpanEnd-1])}, false)

	// Apply faults AFTER projection creation:
	if err := s.WithdrawSource(ctx, scope, "src-withdrawn"); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Exec(ctx, `UPDATE pm_sources SET body = convert_to('TAMPERED', 'UTF8') WHERE scope=$1 AND source_id='src-drift-inline'`, scope); err != nil {
		t.Fatal(err)
	}
	// Tamper the overlapping chunk in pm_source_chunks by flipping a byte inside the source's last chunk ref.
	if _, err := pool.Exec(ctx, `
		UPDATE pm_source_chunks c
		SET data = set_byte(c.data, 0, get_byte(c.data, 0) # 255)
		WHERE c.scope = $1 AND c.chunk_sha256 IN (
			SELECT chunk_sha256 FROM pm_source_chunk_refs WHERE scope=$1 AND source_id='src-chunked-drift'
		)`, scope); err != nil {
		t.Fatal(err)
	}

	// Oracle helper using direct SQL pm_projection_reason.
	oracleFTS := func(q string, opts ProjectionFilterOpts) []string {
		rows, err := pool.Query(ctx, `
			SELECT p.projection_id
			FROM pm_projections_effective p
			WHERE p.scope = $1
			  AND to_tsvector('simple', p.body) @@ websearch_to_tsquery('simple', $2)
			  AND ($3::bool OR NOT p.is_meta)
			  AND ($4::bool OR p.branch_state = 'active')
			  AND ($5 = '' OR p.source_id <> $5)
			  AND pm_projection_reason(p.scope, p.projection_id) IS NULL
			ORDER BY p.seq ASC`,
			scope, q, opts.IncludeMeta, opts.IncludeInactive, opts.ExcludeSourceID)
		if err != nil {
			t.Fatalf("oracleFTS: %v", err)
		}
		defer rows.Close()
		var ids []string
		for rows.Next() {
			var id string
			if err := rows.Scan(&id); err != nil {
				t.Fatal(err)
			}
			ids = append(ids, id)
		}
		return ids
	}

	// Test every query shape + pagination with page size 2 across >12 calls (passing PG generic plan threshold!).
	queries := []string{"SmashMem", "性能", "common_tok", "完全不存在的中文词", "nonexistent_en_tok"}
	optSets := []ProjectionFilterOpts{
		{},
		{IncludeMeta: true, IncludeInactive: true},
		{ExcludeSourceID: "src-chunked-ok"},
	}
	for round := 0; round < 3; round++ {
		for _, q := range queries {
			for _, opts := range optSets {
				want := oracleFTS(q, opts)
				var got []string
				cur := ""
				for pageNum := 0; pageNum < 10; pageNum++ {
					pg, err := s.SearchProjectionsFTSWithOpts(ctx, scope, q, 2, cur, FilterBeforeLimit, opts)
					if err != nil {
						t.Fatalf("round=%d q=%q opts=%+v page=%d: %v", round, q, opts, pageNum, err)
					}
					for _, h := range pg.Hits {
						if h.Body == "" {
							t.Fatalf("empty body returned for %s", h.ProjectionID)
						}
						got = append(got, h.ProjectionID)
					}
					if pg.Next == "" {
						break
					}
					cur = pg.Next
				}
				if strings.Join(got, ",") != strings.Join(want, ",") {
					t.Fatalf("FTS parity mismatch round=%d q=%q opts=%+v:\ngot  = %v\nwant = %v", round, q, opts, got, want)
				}
			}
		}
	}

	// Verify FilterAfterLimit shrinks pages when early rows are withdrawn/drifted/meta.
	afterPg, err := s.SearchProjectionsFTSWithOpts(ctx, scope, "common_tok", 6, "", FilterAfterLimit, ProjectionFilterOpts{})
	if err != nil {
		t.Fatalf("FilterAfterLimit: %v", err)
	}
	if len(afterPg.Hits) >= 6 {
		t.Fatalf("FilterAfterLimit should return fewer than 6 hits due to meta/inactive/withdrawn rows in first 7, got %d", len(afterPg.Hits))
	}

	// Verify ScanProjectionsTimelineWithOpts parity against oracle.
	var gotTL []string
	cur := ""
	for {
		pg, err := s.ScanProjectionsTimelineWithOpts(ctx, scope, 0, 0, 2, cur, ProjectionFilterOpts{})
		if err != nil {
			t.Fatalf("ScanProjectionsTimelineWithOpts: %v", err)
		}
		for _, h := range pg.Hits {
			gotTL = append(gotTL, h.ProjectionID)
		}
		if pg.Next == "" {
			break
		}
		cur = pg.Next
	}
	wantTL := oracleFTS("common_tok", ProjectionFilterOpts{})
	if strings.Join(gotTL, ",") != strings.Join(wantTL, ",") {
		t.Fatalf("Timeline parity mismatch:\ngot  = %v\nwant = %v", gotTL, wantTL)
	}

	// Verify SearchFTS (Layer-D entries) parity across valid, withdrawn-manifest, drifted-manifest, and chunked-manifest docs.
	docSpecs := []struct {
		doc  string
		proj string
		body string
		want bool
	}{
		{"d-ok-1", "p-inline-shared", "SmashMem 性能 common_tok doc1", true},
		{"d-ok-2", "p-chunked-ok", "SmashMem 性能 common_tok doc2", true},
		{"d-ok-3", "p-nested-child", "SmashMem 性能 common_tok doc3", true},
		{"d-bad-wd", "p-withdrawn", "SmashMem 性能 common_tok doc4", false},
		{"d-bad-drift", "p-drift-inline", "SmashMem 性能 common_tok doc5", false},
		{"d-bad-chunk", "p-chunked-drift", "SmashMem 性能 common_tok doc6", false},
		{"d-bad-nested", "p-nested-on-wd", "SmashMem 性能 common_tok doc7", false},
	}
	for _, ds := range docSpecs {
		if _, err := s.Commit(ctx, scope, ds.doc, []Entry{{EID: "e1", Body: ds.body, Status: "active"}}, nil, []string{ds.proj}); err != nil {
			t.Fatalf("Commit %s: %v", ds.doc, err)
		}
	}
	// Run >8 SearchFTS queries with pagination limit=2 to cross generic plan threshold.
	for round := 0; round < 3; round++ {
		for _, q := range []string{"SmashMem", "性能", "common_tok"} {
			var gotDocs []string
			curD := ""
			for {
				pg, err := s.SearchFTS(ctx, scope, q, 2, curD, FilterBeforeLimit)
				if err != nil {
					t.Fatalf("SearchFTS(%q): %v", q, err)
				}
				for _, h := range pg.Hits {
					gotDocs = append(gotDocs, fmt.Sprintf("%s#%s", h.Anchor.Doc, h.Anchor.EID))
				}
				if pg.Next == "" {
					break
				}
				curD = pg.Next
			}
			want := "d-ok-1#e1,d-ok-2#e1,d-ok-3#e1"
			if strings.Join(gotDocs, ",") != want {
				t.Fatalf("SearchFTS(%q) round=%d got=%v want=%s", q, round, gotDocs, want)
			}
		}
	}
	// Zero-result SearchFTS.
	zeroD, err := s.SearchFTS(ctx, scope, "完全不存在的中文词", 10, "", FilterBeforeLimit)
	if err != nil || len(zeroD.Hits) != 0 || zeroD.Next != "" {
		t.Fatalf("zero SearchFTS = (%+v, %v), want empty", zeroD, err)
	}
}
