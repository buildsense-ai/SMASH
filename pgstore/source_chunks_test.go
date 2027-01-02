package pgstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

func syntheticAppendVersions(t *testing.T, baseBytes, appendBytes, versions int) [][]byte {
	t.Helper()
	// Use incompressible-ish deterministic pseudo-random ASCII chunks so PostgreSQL TOAST
	// compression does not artificially mask physical deduplication savings.
	const alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
	makeBlock := func(seed uint64, n int) []byte {
		out := make([]byte, n)
		x := seed*6364136223846793005 + 1442695040888963407
		for i := 0; i < n; i++ {
			x = x*6364136223846793005 + 1442695040888963407
			out[i] = alphabet[(x>>32)&63]
		}
		return out
	}

	cur := makeBlock(1, baseBytes)
	out := make([][]byte, 0, versions)
	for v := 0; v < versions; v++ {
		if v > 0 {
			turnHeader := []byte(fmt.Sprintf("\n[turn-%04d] ", v))
			cur = append(cur, turnHeader...)
			cur = append(cur, makeBlock(uint64(v+2), appendBytes)...)
		}
		snap := append([]byte(nil), cur...)
		out = append(out, snap)
	}
	return out
}

func sourceStorageBytes(t *testing.T, ctx context.Context, db *pgxpool.Pool) int64 {
	t.Helper()
	var total int64
	for _, tbl := range []string{"pm_sources", "pm_source_chunks", "pm_source_chunk_refs"} {
		var reg *string
		if err := db.QueryRow(ctx, `SELECT to_regclass($1)::text`, tbl).Scan(&reg); err != nil {
			t.Fatalf("to_regclass(%s): %v", tbl, err)
		}
		if reg == nil {
			continue
		}
		var sz int64
		if err := db.QueryRow(ctx, `SELECT pg_total_relation_size($1::regclass)`, tbl).Scan(&sz); err != nil {
			t.Fatalf("pg_total_relation_size(%s): %v", tbl, err)
		}
		total += sz
	}
	return total
}

func TestSourceChunkDedupRepeatedAppendsRealStorageAndReconstruction(t *testing.T) {
	ctx := context.Background()
	// 40 versions growing from 256 KiB by +8 KiB each -> 256 KiB .. 568 KiB (~16.5 MiB logical).
	versions := syntheticAppendVersions(t, 256*1024, 8*1024, 40)

	// A: Legacy inline storage.
	sLegacy := newStore(t)
	sLegacy.SetChunkedSourcesDisabled(true)
	t0 := time.Now()
	for i, body := range versions {
		sid := fmt.Sprintf("src-sess-v%03d", i+1)
		if err := sLegacy.PutSource(ctx, "bench", sid, body); err != nil {
			t.Fatalf("legacy PutSource %s: %v", sid, err)
		}
	}
	legacyWriteDur := time.Since(t0)
	legacyBytes := sourceStorageBytes(t, ctx, sLegacy.db)

	// B: Chunked 64 KiB content-addressed storage.
	sChunk := newStore(t)
	t1 := time.Now()
	for i, body := range versions {
		sid := fmt.Sprintf("src-sess-v%03d", i+1)
		if err := sChunk.PutSource(ctx, "bench", sid, body); err != nil {
			t.Fatalf("chunked PutSource %s: %v", sid, err)
		}
	}
	chunkWriteDur := time.Since(t1)
	chunkBytes := sourceStorageBytes(t, ctx, sChunk.db)

	// Must genuinely reduce physical table + index + TOAST bytes (not retain duplicate body).
	var nonNullBodies int
	if err := sChunk.db.QueryRow(ctx, `SELECT COUNT(*) FROM pm_sources WHERE scope='bench' AND body IS NOT NULL`).Scan(&nonNullBodies); err != nil {
		t.Fatalf("check pm_sources.body IS NULL: %v", err)
	}
	if nonNullBodies != 0 {
		t.Fatalf("expected 0 inline bodies for >=64KiB chunked sources, got %d", nonNullBodies)
	}

	reduction := 1.0 - float64(chunkBytes)/float64(legacyBytes)
	t.Logf("M0 40-version append A/B: legacy=%d B (%v) -> chunked=%d B (%v), reduction=%.2f%%",
		legacyBytes, legacyWriteDur, chunkBytes, chunkWriteDur, reduction*100)
	if reduction < 0.70 {
		t.Fatalf("expected >=70%% physical storage reduction, got %.2f%% (legacy=%d B, chunked=%d B)",
			reduction*100, legacyBytes, chunkBytes)
	}

	// Verify every single version reconstructs byte-for-byte identically via Go API and SQL helper.
	tRead := time.Now()
	for i, want := range versions {
		sid := fmt.Sprintf("src-sess-v%03d", i+1)
		got, wd, err := sChunk.GetSourceBody(ctx, "bench", sid)
		if err != nil {
			t.Fatalf("GetSourceBody(%s): %v", sid, err)
		}
		if wd {
			t.Fatalf("%s unexpectedly withdrawn", sid)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("GetSourceBody(%s) mismatch: got %d B, want %d B", sid, len(got), len(want))
		}
		var sqlBody []byte
		if err := sChunk.db.QueryRow(ctx, `SELECT pm_source_body($1, $2)`, "bench", sid).Scan(&sqlBody); err != nil {
			t.Fatalf("pm_source_body(%s): %v", sid, err)
		}
		if !bytes.Equal(sqlBody, want) {
			t.Fatalf("pm_source_body(%s) mismatch: got %d B, want %d B", sid, len(sqlBody), len(want))
		}
	}
	t.Logf("Reconstructed all %d versions in %v", len(versions), time.Since(tRead))
}

func TestSourceChunkCrossBoundaryProjectionsWithdrawalAndScopeIsolation(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	versions := syntheticAppendVersions(t, 130*1024, 4*1024, 2)
	v1, v2 := versions[0], versions[1]

	// Put identical v1 in two scopes and v2 in scope-a.
	if err := s.PutSource(ctx, "scope-a", "src-v1", v1); err != nil {
		t.Fatal(err)
	}
	if err := s.PutSource(ctx, "scope-a", "src-v2", v2); err != nil {
		t.Fatal(err)
	}
	if err := s.PutSource(ctx, "scope-b", "src-v1", v1); err != nil {
		t.Fatal(err)
	}

	// Cross-64KiB-boundary projection [65500, 65620) + tail projection on both versions and scopes.
	const spanStart = DefaultSourceChunkSize - 36
	const spanEnd = DefaultSourceChunkSize + 84
	for _, tc := range []struct {
		scope, sid, pid, doc string
		body                 []byte
	}{
		{"scope-a", "src-v1", "p-a1", "doc-a1", v1},
		{"scope-a", "src-v2", "p-a2", "doc-a2", v2},
		{"scope-b", "src-v1", "p-b1", "doc-b1", v1},
	} {
		if err := s.PutProjection(ctx, tc.scope, Projection{
			ID:     tc.pid,
			Source: tc.sid,
			Start:  spanStart,
			End:    spanEnd,
			Body:   "cross-boundary token " + tc.pid,
		}); err != nil {
			t.Fatalf("PutProjection %s/%s: %v", tc.scope, tc.pid, err)
		}
		if _, err := s.Commit(ctx, tc.scope, tc.doc, []Entry{{EID: "e1", Body: "entry " + tc.doc}}, nil, []string{tc.pid}); err != nil {
			t.Fatalf("Commit %s/%s: %v", tc.scope, tc.doc, err)
		}
		if _, err := s.ReadClosure(ctx, tc.scope, []Anchor{{Doc: tc.doc, Revision: 1, EID: "e1"}}, DefaultBudgets()); err != nil {
			t.Fatalf("ReadClosure(%s/%s) failed: %v", tc.scope, tc.doc, err)
		}
	}

	// Verify FTS search over chunk-backed projections works cleanly.
	page, err := s.SearchProjectionsFTS(ctx, "scope-a", "cross-boundary", 10, "")
	if err != nil || len(page.Hits) != 2 {
		t.Fatalf("SearchProjectionsFTS(scope-a) = %+v, err=%v; want 2 hits", page.Hits, err)
	}

	// Withdraw src-v1 in scope-a: doc-a1 MUST be withheld (withdrawn), while doc-a2 (sharing chunk 0 & 1!)
	// and scope-b/doc-b1 MUST remain visible.
	if err := s.WithdrawSource(ctx, "scope-a", "src-v1"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.ReadClosure(ctx, "scope-a", []Anchor{{Doc: "doc-a1", Revision: 1, EID: "e1"}}, DefaultBudgets()); err == nil {
		t.Fatalf("expected scope-a/doc-a1 withheld after WithdrawSource(src-v1)")
	} else {
		var we *WithheldError
		if !errors.As(err, &we) || len(we.Withheld) == 0 || we.Withheld[0].Reason != ReasonWithdrawn {
			t.Fatalf("unexpected error for withdrawn doc-a1: %v", err)
		}
	}
	if _, err := s.ReadClosure(ctx, "scope-a", []Anchor{{Doc: "doc-a2", Revision: 1, EID: "e1"}}, DefaultBudgets()); err != nil {
		t.Fatalf("scope-a/doc-a2 must stay visible after withdrawing src-v1: %v", err)
	}
	if _, err := s.ReadClosure(ctx, "scope-b", []Anchor{{Doc: "doc-b1", Revision: 1, EID: "e1"}}, DefaultBudgets()); err != nil {
		t.Fatalf("scope-b/doc-b1 must stay isolated from scope-a withdrawal: %v", err)
	}

	// Tamper chunk 0 ONLY in scope-a -> scope-a/doc-a2 MUST fail closed with drift,
	// while scope-b/doc-b1 (identical content, separate scope chunk row) MUST remain visible!
	chunk0Sum := sha256.Sum256(v1[:DefaultSourceChunkSize])
	if _, err := s.db.Exec(ctx, `
		UPDATE pm_source_chunks
		SET data = set_byte(data, 0, get_byte(data, 0) # 1)
		WHERE scope = 'scope-a' AND chunk_sha256 = $1`, chunk0Sum[:]); err != nil {
		t.Fatalf("tamper scope-a chunk 0: %v", err)
	}
	if _, err := s.ReadClosure(ctx, "scope-a", []Anchor{{Doc: "doc-a2", Revision: 1, EID: "e1"}}, DefaultBudgets()); err == nil {
		t.Fatalf("expected scope-a/doc-a2 withheld after chunk 0 corruption")
	} else {
		var we *WithheldError
		if !errors.As(err, &we) || len(we.Withheld) == 0 || we.Withheld[0].Reason != ReasonDrift {
			t.Fatalf("expected drift for corrupted chunk, got: %v", err)
		}
	}
	if _, _, err := s.GetSourceBody(ctx, "scope-a", "src-v2"); !errors.Is(err, ErrSourceCorrupt) {
		t.Fatalf("GetSourceBody(scope-a, src-v2) err = %v, want ErrSourceCorrupt", err)
	}
	if _, err := s.ReadClosure(ctx, "scope-b", []Anchor{{Doc: "doc-b1", Revision: 1, EID: "e1"}}, DefaultBudgets()); err != nil {
		t.Fatalf("scope-b/doc-b1 must stay isolated from scope-a chunk corruption: %v", err)
	}
}

func TestSourceChunkFaultProtectionMissingRefAndLegacyCompatibility(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// 1. Simulate a pre-upgrade legacy DB (drop chunk tables & extra columns, restore body NOT NULL).
	if _, err := s.db.Exec(ctx, `
		DROP TABLE pm_source_chunk_refs;
		DROP TABLE pm_source_chunks;
		ALTER TABLE pm_sources DROP CONSTRAINT IF EXISTS pm_sources_storage_check;
		ALTER TABLE pm_sources DROP COLUMN storage_mode, DROP COLUMN body_bytes, DROP COLUMN body_sha256;
		ALTER TABLE pm_sources ALTER COLUMN body SET NOT NULL;
	`); err != nil {
		t.Fatalf("simulate legacy schema: %v", err)
	}
	// Reset cached schema capability by creating a fresh Store handle on the same pool.
	sLegacy := New(s.db)
	versions := syntheticAppendVersions(t, 140*1024, 4*1024, 3)
	for i, body := range versions {
		sid := fmt.Sprintf("legacy-v%d", i+1)
		if err := sLegacy.PutSource(ctx, "mig", sid, body); err != nil {
			t.Fatalf("legacy PutSource %s: %v", sid, err)
		}
		if err := sLegacy.PutProjection(ctx, "mig", Projection{
			ID: fmt.Sprintf("p-v%d", i+1), Source: sid, Start: 65500, End: 65600, Body: "legacy proj",
		}); err != nil {
			t.Fatalf("legacy PutProjection %s: %v", sid, err)
		}
	}
	// New Store reading legacy DB without upgrading MUST read verbatim bytes safely.
	gotLegacy, _, err := sLegacy.GetSourceBody(ctx, "mig", "legacy-v1")
	if err != nil || !bytes.Equal(gotLegacy, versions[0]) {
		t.Fatalf("GetSourceBody on unupgraded legacy DB failed: len=%d err=%v", len(gotLegacy), err)
	}

	// 2. Upgrade schema -> existing rows MUST remain inline untouched (no automatic destructive mutation).
	if err := sLegacy.UpgradeSourceChunkSchema(ctx); err != nil {
		t.Fatalf("UpgradeSourceChunkSchema: %v", err)
	}
	var inlineCount int
	if err := sLegacy.db.QueryRow(ctx, `SELECT COUNT(*) FROM pm_sources WHERE scope='mig' AND storage_mode='inline' AND body IS NOT NULL`).Scan(&inlineCount); err != nil {
		t.Fatal(err)
	}
	if inlineCount != 3 {
		t.Fatalf("UpgradeSourceChunkSchema must not auto-mutate existing inline rows; got inline=%d, want 3", inlineCount)
	}

	// 3. Dry-run compaction must report savings and NOT mutate rows.
	dryRep, err := sLegacy.CompactHistoricalSources(ctx, CompactSourcesOptions{Scope: "mig", DryRun: true})
	if err != nil {
		t.Fatalf("CompactHistoricalSources(DryRun): %v", err)
	}
	if dryRep.CandidateSources != 3 || dryRep.CompactedSources != 0 || dryRep.SavedLogicalBytes <= 0 {
		t.Fatalf("unexpected dry-run report: %+v", dryRep)
	}
	if err := sLegacy.db.QueryRow(ctx, `SELECT COUNT(*) FROM pm_sources WHERE scope='mig' AND storage_mode='inline'`).Scan(&inlineCount); err != nil {
		t.Fatal(err)
	}
	if inlineCount != 3 {
		t.Fatalf("DryRun mutated pm_sources: inline=%d", inlineCount)
	}

	// 4. Batched compaction with MaxSources=1 MUST make forward progress across consecutive batches.
	for step := 1; step <= 3; step++ {
		rep, err := sLegacy.CompactHistoricalSources(ctx, CompactSourcesOptions{Scope: "mig", MaxSources: 1})
		if err != nil {
			t.Fatalf("CompactHistoricalSources batch %d: %v", step, err)
		}
		if rep.CompactedSources != 1 {
			t.Fatalf("batch %d CompactedSources = %d, want 1 (stalled?)", step, rep.CompactedSources)
		}
	}
	var chunkedCount int
	if err := sLegacy.db.QueryRow(ctx, `SELECT COUNT(*) FROM pm_sources WHERE scope='mig' AND storage_mode='chunked' AND body IS NULL`).Scan(&chunkedCount); err != nil {
		t.Fatal(err)
	}
	if chunkedCount != 3 {
		t.Fatalf("expected all 3 sources compacted with body IS NULL, got %d", chunkedCount)
	}

	// Verify all projections still re-prove after compaction.
	for i := 1; i <= 3; i++ {
		var reason *string
		if err := sLegacy.db.QueryRow(ctx, `SELECT pm_projection_reason('mig', $1)`, fmt.Sprintf("p-v%d", i)).Scan(&reason); err != nil {
			t.Fatal(err)
		}
		if reason != nil {
			t.Fatalf("p-v%d failed pm_projection_reason after compaction: %s", i, *reason)
		}
	}

	// 5. Rehydrate rollback restores exact inline bytes and safely prunes only unreferenced chunks.
	reh1, err := sLegacy.RehydrateHistoricalSources(ctx, RehydrateSourcesOptions{Scope: "mig", SourceID: "legacy-v1", PruneOrphanChunks: true})
	if err != nil || reh1.RehydratedSources != 1 {
		t.Fatalf("Rehydrate(legacy-v1): rep=%+v err=%v", reh1, err)
	}
	// legacy-v2 and legacy-v3 still share chunk 0 & 1 -> must remain intact and verifiable!
	for i, sid := range []string{"legacy-v1", "legacy-v2", "legacy-v3"} {
		got, _, err := sLegacy.GetSourceBody(ctx, "mig", sid)
		if err != nil || !bytes.Equal(got, versions[i]) {
			t.Fatalf("after partial rehydrate, GetSourceBody(%s) failed: err=%v", sid, err)
		}
	}

	// 6. Fault protection: delete chunk_idx=1 ref from legacy-v2 -> projection crossing chunk 0/1 MUST drift
	//    and Rehydrate(legacy-v2) MUST fail closed without writing corrupt inline body!
	if _, err := sLegacy.db.Exec(ctx, `DELETE FROM pm_source_chunk_refs WHERE scope='mig' AND source_id='legacy-v2' AND chunk_idx=1`); err != nil {
		t.Fatal(err)
	}
	var reason *string
	if err := sLegacy.db.QueryRow(ctx, `SELECT pm_projection_reason('mig', 'p-v2')`).Scan(&reason); err != nil {
		t.Fatal(err)
	}
	if reason == nil || *reason != ReasonDrift {
		t.Fatalf("expected drift after deleting chunk_idx=1 ref, got %v", reason)
	}
	if _, err := sLegacy.RehydrateHistoricalSources(ctx, RehydrateSourcesOptions{Scope: "mig", SourceID: "legacy-v2"}); err == nil {
		t.Fatalf("expected RehydrateHistoricalSources to fail closed on missing chunk ref")
	} else if !strings.Contains(err.Error(), "integrity") && !errors.Is(err, ErrSourceCorrupt) {
		t.Fatalf("unexpected rehydrate corruption error: %v", err)
	}
	// Ensure legacy-v2 remained chunked (body still NULL, not overwritten with partial bytes).
	var mode string
	var bodyNil bool
	if err := sLegacy.db.QueryRow(ctx, `SELECT storage_mode, body IS NULL FROM pm_sources WHERE scope='mig' AND source_id='legacy-v2'`).Scan(&mode, &bodyNil); err != nil {
		t.Fatal(err)
	}
	if mode != "chunked" || !bodyNil {
		t.Fatalf("failed rehydrate mutated legacy-v2: mode=%q bodyNil=%v", mode, bodyNil)
	}

	// 7. Compacting and rehydrating a withdrawn inline source MUST preserve withdrawn=true.
	if err := sLegacy.WithdrawSource(ctx, "mig", "legacy-v1"); err != nil {
		t.Fatal(err)
	}
	if rep, err := sLegacy.CompactHistoricalSources(ctx, CompactSourcesOptions{Scope: "mig", SourceID: "legacy-v1"}); err != nil || rep.CompactedSources != 1 {
		t.Fatalf("compact withdrawn legacy-v1: rep=%+v err=%v", rep, err)
	}
	_, wdAfterCompact, err := sLegacy.GetSourceBody(ctx, "mig", "legacy-v1")
	if err != nil || !wdAfterCompact {
		t.Fatalf("compacting withdrawn source lost withdrawn flag: wd=%v err=%v", wdAfterCompact, err)
	}
	if rep, err := sLegacy.RehydrateHistoricalSources(ctx, RehydrateSourcesOptions{Scope: "mig", SourceID: "legacy-v1"}); err != nil || rep.RehydratedSources != 1 {
		t.Fatalf("rehydrate withdrawn legacy-v1: rep=%+v err=%v", rep, err)
	}
	_, wdAfterRehydrate, err := sLegacy.GetSourceBody(ctx, "mig", "legacy-v1")
	if err != nil || !wdAfterRehydrate {
		t.Fatalf("rehydrating withdrawn source lost withdrawn flag: wd=%v err=%v", wdAfterRehydrate, err)
	}
}
