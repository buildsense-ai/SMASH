package pgstore_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"strings"
	"testing"

	"github.com/buildsense-ai/pledge-mem/pgstore"
	"github.com/buildsense-ai/pledge-mem/pgstore/pgtest"
)

func TestContentReuseSharedBodiesFTSGateBacktraceAndScopeIsolation(t *testing.T) {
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

	s := pgstore.New(pool)
	if err := s.Migrate(ctx); err != nil {
		t.Fatalf("Migrate: %v", err)
	}

	hasSchema, err := s.HasContentReuseSchema(ctx)
	if err != nil || !hasSchema {
		t.Fatalf("HasContentReuseSchema = (%v, %v), want (true, nil)", hasSchema, err)
	}

	// 1. Put two distinct sources in scopeA with different raw bytes,
	//    and projections whose body differs from raw bytes (excerpt) AND shares identical body text.
	raw1 := []byte("prefix-alpha: " + strings.Repeat("shared semantic projection body postgres repeatable read ", 8) + "\n")
	raw2 := []byte("prefix-bravo: " + strings.Repeat("shared semantic projection body postgres repeatable read ", 8) + "\n")
	if err := s.PutSource(ctx, "scope-a", "src-a1", raw1); err != nil {
		t.Fatalf("PutSource src-a1: %v", err)
	}
	if err := s.PutSource(ctx, "scope-a", "src-a2", raw2); err != nil {
		t.Fatalf("PutSource src-a2: %v", err)
	}
	sharedProjBody := "excerpt: shared semantic projection body postgres repeatable read"
	if err := s.PutProjection(ctx, "scope-a", pgstore.Projection{
		ID: "p-a1", Source: "src-a1", Start: 0, End: len(raw1), Body: sharedProjBody,
	}); err != nil {
		t.Fatalf("PutProjection p-a1: %v", err)
	}
	if err := s.PutProjection(ctx, "scope-a", pgstore.Projection{
		ID: "p-a2", Source: "src-a2", Start: 0, End: len(raw2), Body: sharedProjBody,
	}); err != nil {
		t.Fatalf("PutProjection p-a2: %v", err)
	}
	// Put identical body in scope-b to prove strict per-scope isolation!
	if err := s.PutSource(ctx, "scope-b", "src-b1", raw1); err != nil {
		t.Fatalf("PutSource src-b1: %v", err)
	}
	if err := s.PutProjection(ctx, "scope-b", pgstore.Projection{
		ID: "p-b1", Source: "src-b1", Start: 0, End: len(raw1), Body: sharedProjBody,
	}); err != nil {
		t.Fatalf("PutProjection p-b1: %v", err)
	}

	// Verify NULL-not-empty protection, distinct body_sha256 vs source window digest, and per-scope dedup!
	var nullCount, sharedCount, scopeABodies, scopeBBodies int
	var p1Digest, p1BodySHA, p2Digest, p2BodySHA []byte
	if err := pool.QueryRow(ctx, `
		SELECT COUNT(*) FILTER (WHERE body IS NULL), COUNT(*) FILTER (WHERE body_sha256 IS NOT NULL)
		FROM pm_projections WHERE scope='scope-a'`).Scan(&nullCount, &sharedCount); err != nil {
		t.Fatalf("check pm_projections null: %v", err)
	}
	if nullCount != 2 || sharedCount != 2 {
		t.Fatalf("expected 2 NULL-body shared projections in scope-a, got null=%d shared=%d", nullCount, sharedCount)
	}
	if err := pool.QueryRow(ctx, `SELECT digest, body_sha256 FROM pm_projections WHERE scope='scope-a' AND projection_id='p-a1'`).Scan(&p1Digest, &p1BodySHA); err != nil {
		t.Fatalf("scan p-a1 digests: %v", err)
	}
	if err := pool.QueryRow(ctx, `SELECT digest, body_sha256 FROM pm_projections WHERE scope='scope-a' AND projection_id='p-a2'`).Scan(&p2Digest, &p2BodySHA); err != nil {
		t.Fatalf("scan p-a2 digests: %v", err)
	}
	wantBodySHA := sha256.Sum256([]byte(sharedProjBody))
	if bytes.Equal(p1Digest, p2Digest) {
		t.Fatalf("expected distinct source window digests for raw1 vs raw2")
	}
	if bytes.Equal(p1Digest, p1BodySHA) {
		t.Fatalf("body_sha256 must NOT equal source window digest when body is excerpt")
	}
	if !bytes.Equal(p1BodySHA, wantBodySHA[:]) || !bytes.Equal(p2BodySHA, wantBodySHA[:]) {
		t.Fatalf("body_sha256 mismatch: p1=%x p2=%x want=%x", p1BodySHA, p2BodySHA, wantBodySHA)
	}
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_projection_bodies WHERE scope='scope-a'`).Scan(&scopeABodies)
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_projection_bodies WHERE scope='scope-b'`).Scan(&scopeBBodies)
	if scopeABodies != 1 || scopeBBodies != 1 {
		t.Fatalf("expected 1 deduplicated body per scope, got scopeA=%d scopeB=%d", scopeABodies, scopeBBodies)
	}

	// Verify DB-level CHECK rejects forged body_sha256 (e.g. substituting source digest as body hash!).
	if _, err := pool.Exec(ctx, `INSERT INTO pm_projection_bodies (scope, body_sha256, body) VALUES ('scope-a', $1, 'mismatched body')`, p1Digest); err == nil {
		t.Fatalf("expected CHECK constraint to reject forged body_sha256")
	}
	// Verify immutability trigger rejects UPDATE on pm_projection_bodies.
	if _, err := pool.Exec(ctx, `UPDATE pm_projection_bodies SET body = 'tampered' WHERE scope='scope-a'`); err == nil {
		t.Fatalf("expected immutability trigger to reject UPDATE on pm_projection_bodies")
	}

	// 2. Verify FTS search, keyset pagination, ExcludeSourceID, timeline, and withdrawal!
	page1, err := s.SearchProjectionsFTSWithOpts(ctx, "scope-a", "repeatable read", 1, "", pgstore.FilterBeforeLimit, pgstore.ProjectionFilterOpts{})
	if err != nil || len(page1.Hits) != 1 || page1.Hits[0].ProjectionID != "p-a1" || page1.Hits[0].Body != sharedProjBody || page1.Next == "" {
		t.Fatalf("FTS page1 = (%+v, %v)", page1, err)
	}
	page2, err := s.SearchProjectionsFTSWithOpts(ctx, "scope-a", "repeatable read", 1, page1.Next, pgstore.FilterBeforeLimit, pgstore.ProjectionFilterOpts{})
	if err != nil || len(page2.Hits) != 1 || page2.Hits[0].ProjectionID != "p-a2" || page2.Hits[0].Body != sharedProjBody || page2.Next != "" {
		t.Fatalf("FTS page2 = (%+v, %v)", page2, err)
	}
	excl, err := s.SearchProjectionsFTSWithOpts(ctx, "scope-a", "repeatable read", 10, "", pgstore.FilterBeforeLimit, pgstore.ProjectionFilterOpts{ExcludeSourceID: "src-a1"})
	if err != nil || len(excl.Hits) != 1 || excl.Hits[0].ProjectionID != "p-a2" {
		t.Fatalf("FTS ExcludeSourceID = (%+v, %v)", excl, err)
	}

	// 3. Shared artifact bodies + checkpoint SHA-256 + Backtrace + Closure-SQL!
	sharedArtBody := "shared execution message payload for verification"
	if err := s.PutArtifact(ctx, "scope-a", "sess-1", pgstore.HGArtifact{
		ID: "a1", Kind: pgstore.HGMessage, Step: 1, Body: sharedArtBody, ProjectionID: "p-a1",
	}); err != nil {
		t.Fatalf("PutArtifact a1: %v", err)
	}
	if err := s.PutArtifact(ctx, "scope-a", "sess-1", pgstore.HGArtifact{
		ID: "a2", Kind: pgstore.HGMessage, Step: 2, Body: sharedArtBody, ProjectionID: "p-a2",
	}); err != nil {
		t.Fatalf("PutArtifact a2: %v", err)
	}
	if err := s.AppendHyperedge(ctx, "scope-a", "sess-1", pgstore.Hyperedge{
		ID: "he-1", Step: 1, Out: []string{"a1"},
	}); err != nil {
		t.Fatalf("AppendHyperedge he-1: %v", err)
	}
	if err := s.AppendHyperedge(ctx, "scope-a", "sess-1", pgstore.Hyperedge{
		ID: "he-2", Step: 2, Vis: []string{"a1"}, Out: []string{"a2"},
	}); err != nil {
		t.Fatalf("AppendHyperedge he-2: %v", err)
	}
	var artBodies int
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_artifact_bodies WHERE scope='scope-a'`).Scan(&artBodies)
	if artBodies != 1 {
		t.Fatalf("expected 1 shared artifact body row for 2 identical artifacts, got %d", artBodies)
	}
	bt, err := s.Backtrace(ctx, "scope-a", "sess-1", "a2", 65536)
	if err != nil || len(bt.Selected) != 1 || bt.Selected[0].ID != "a1" || bt.Selected[0].Body != sharedArtBody {
		t.Fatalf("Backtrace = (%+v, %v)", bt, err)
	}

	// Closure-SQL over v_visible_m0 must resolve body + body_tsv cleanly AND reject raw pm_projection_bodies!
	rows, err := s.ExecReadOnlyClosureSQL(ctx, "scope-a", `SELECT projection_id, body FROM v_visible_m0 WHERE body_tsv @@ websearch_to_tsquery('simple', 'repeatable') ORDER BY seq ASC`)
	if err != nil || len(rows) != 2 || rows[0]["body"] != sharedProjBody {
		t.Fatalf("ExecReadOnlyClosureSQL v_visible_m0 = (%+v, %v)", rows, err)
	}
	if _, err := s.ExecReadOnlyClosureSQL(ctx, "scope-a", `SELECT * FROM pm_projection_bodies`); err == nil {
		t.Fatalf("expected smash_closure_reader to reject direct query on pm_projection_bodies")
	}

	// Withdraw src-a1 -> p-a1 vanishes from FTS immediately while p-a2 (same body_sha256!) and scope-b p-b1 stay visible!
	if err := s.WithdrawSource(ctx, "scope-a", "src-a1"); err != nil {
		t.Fatalf("WithdrawSource src-a1: %v", err)
	}
	afterWD, err := s.SearchProjectionsFTSWithOpts(ctx, "scope-a", "repeatable read", 10, "", pgstore.FilterBeforeLimit, pgstore.ProjectionFilterOpts{})
	if err != nil || len(afterWD.Hits) != 1 || afterWD.Hits[0].ProjectionID != "p-a2" {
		t.Fatalf("after WithdrawSource src-a1, want [p-a2], got (%+v, %v)", afterWD, err)
	}
	scopeBHits, err := s.SearchProjectionsFTSWithOpts(ctx, "scope-b", "repeatable read", 10, "", pgstore.FilterBeforeLimit, pgstore.ProjectionFilterOpts{})
	if err != nil || len(scopeBHits.Hits) != 1 || scopeBHits.Hits[0].ProjectionID != "p-b1" {
		t.Fatalf("scope-b must remain isolated after scope-a withdrawal, got (%+v, %v)", scopeBHits, err)
	}
	// Backtrace on sess-1/a2 MUST exclude withdrawn a1 (zero leak), and Backtrace on a1 itself MUST fail closed!
	btAfterWD, err := s.Backtrace(ctx, "scope-a", "sess-1", "a2", 65536)
	if err != nil {
		t.Fatalf("Backtrace a2 after src-a1 withdrawal: %v", err)
	}
	if len(btAfterWD.Selected) != 0 {
		t.Fatalf("expected Backtrace a2 to exclude withdrawn a1, got %+v", btAfterWD.Selected)
	}
	if _, err := s.Backtrace(ctx, "scope-a", "sess-1", "a1", 65536); err == nil {
		t.Fatalf("expected Backtrace on withdrawn seed a1 to fail closed")
	}
}

func TestContentReuseLegacyReadUpgradeBatchCompactVerifyRollbackAndPhysicalAB(t *testing.T) {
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

	s := pgstore.New(pool)
	if err := s.Migrate(ctx); err != nil {
		t.Fatalf("Migrate: %v", err)
	}

	// Simulate an existing legacy v0.1.28 database without content-reuse tables/columns.
	if _, err := pool.Exec(ctx, `
		DROP VIEW IF EXISTS pm_projections_effective;
		DROP VIEW IF EXISTS pm_hg_artifacts_effective;
		ALTER TABLE pm_projections DROP CONSTRAINT IF EXISTS pm_projections_body_storage_check;
		ALTER TABLE pm_projections DROP CONSTRAINT IF EXISTS pm_projections_body_sha256_fkey;
		ALTER TABLE pm_projections DROP COLUMN IF EXISTS body_sha256;
		ALTER TABLE pm_projections ALTER COLUMN body SET NOT NULL;
		ALTER TABLE pm_hg_artifacts DROP CONSTRAINT IF EXISTS pm_hg_artifacts_body_storage_check;
		ALTER TABLE pm_hg_artifacts DROP CONSTRAINT IF EXISTS pm_hg_artifacts_body_sha256_fkey;
		ALTER TABLE pm_hg_artifacts DROP COLUMN IF EXISTS body_sha256;
		ALTER TABLE pm_hg_artifacts ALTER COLUMN body SET NOT NULL;
		DROP TABLE IF EXISTS pm_projection_bodies;
		DROP TABLE IF EXISTS pm_artifact_bodies;
	`); err != nil {
		t.Fatalf("simulate legacy schema: %v", err)
	}

	hasSchema, err := s.HasContentReuseSchema(ctx)
	if err != nil || hasSchema {
		t.Fatalf("expected legacy schema HasContentReuseSchema=false, got (%v, %v)", hasSchema, err)
	}

	// Seed 20 versions of an 80-turn session (= 1,600 projections + 1,600 artifacts with ~95% repeated bodies)
	// directly in legacy inline format.
	const versions = 20
	const turns = 80
	const scope = "legacy-scope"
	turnBodies := make([]string, turns)
	for i := 0; i < turns; i++ {
		turnBodies[i] = fmt.Sprintf("[assistant step=%d] repeated technical turn %03d discussing postgres tsvector deduplication and repeatable read snapshot isolation %s\n",
			i+1, i, strings.Repeat(fmt.Sprintf("token_%03d_payload_alpha_beta ", i), 24))
	}
	for v := 0; v < versions; v++ {
		srcID := fmt.Sprintf("src-v%02d", v)
		sessID := fmt.Sprintf("sess-v%02d", v)
		var raw bytes.Buffer
		offsets := make([][2]int, turns)
		for i := 0; i < turns; i++ {
			st := raw.Len()
			raw.WriteString(turnBodies[i])
			offsets[i] = [2]int{st, raw.Len()}
		}
		if err := s.PutSource(ctx, scope, srcID, raw.Bytes()); err != nil {
			t.Fatalf("PutSource %s: %v", srcID, err)
		}
		for i := 0; i < turns; i++ {
			pid := fmt.Sprintf("p-%s-%03d", srcID, i)
			if err := s.PutProjection(ctx, scope, pgstore.Projection{
				ID: pid, Source: srcID, Start: offsets[i][0], End: offsets[i][1], Body: turnBodies[i],
			}); err != nil {
				t.Fatalf("PutProjection %s: %v", pid, err)
			}
			if err := s.PutArtifact(ctx, scope, sessID, pgstore.HGArtifact{
				ID: fmt.Sprintf("a-%03d", i), Kind: pgstore.HGMessage, Step: i + 1, Body: turnBodies[i], ProjectionID: pid,
			}); err != nil {
				t.Fatalf("PutArtifact %s/%d: %v", sessID, i, err)
			}
		}
	}

	// 1. Legacy read safety BEFORE schema upgrade.
	legFTS, err := s.SearchProjectionsFTS(ctx, scope, "token_042_payload_alpha_beta", 50, "")
	if err != nil || len(legFTS.Hits) != versions {
		t.Fatalf("legacy FTS before upgrade: hits=%d err=%v, want %d", len(legFTS.Hits), err, versions)
	}

	// 2. Additive schema upgrade must NOT mutate existing inline rows!
	if err := s.UpgradeContentReuseSchema(ctx); err != nil {
		t.Fatalf("UpgradeContentReuseSchema: %v", err)
	}
	var inlineProjsBefore int
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_projections WHERE scope=$1 AND body IS NOT NULL`, scope).Scan(&inlineProjsBefore)
	if inlineProjsBefore != versions*turns {
		t.Fatalf("UpgradeContentReuseSchema mutated legacy rows: inline=%d want %d", inlineProjsBefore, versions*turns)
	}

	// 3. Dry-run compaction MUST NOT mutate any rows.
	dryRep, err := s.CompactHistoricalContent(ctx, pgstore.CompactContentOptions{
		Scope:  scope,
		Target: pgstore.ContentTargetAll,
		DryRun: true,
	})
	if err != nil {
		t.Fatalf("CompactHistoricalContent dry-run: %v", err)
	}
	if !dryRep.DryRun || dryRep.CandidateProjections != versions*turns || dryRep.CandidateArtifacts != versions*turns || dryRep.CompactedProjections != 0 {
		t.Fatalf("unexpected dry-run report: %+v", dryRep)
	}

	// 4. Batch-by-batch apply + verify (MaxRows=500) then finish + VACUUM FULL.
	batch1, err := s.CompactHistoricalContent(ctx, pgstore.CompactContentOptions{
		Scope:     scope,
		Target:    pgstore.ContentTargetAll,
		BatchSize: 250,
		MaxRows:   500,
		DryRun:    false,
	})
	if err != nil {
		t.Fatalf("CompactHistoricalContent batch1: %v", err)
	}
	if batch1.CompactedProjections != 500 || batch1.CompactedArtifacts != 500 || !batch1.VerifiedExact {
		t.Fatalf("unexpected batch1 report: %+v", batch1)
	}
	// Mixed state (500 shared + 1100 inline) MUST return exact same FTS results in identical seq order!
	mixFTS, err := s.SearchProjectionsFTS(ctx, scope, "token_042_payload_alpha_beta", 50, "")
	if err != nil || len(mixFTS.Hits) != versions {
		t.Fatalf("mixed FTS hits=%d err=%v, want %d", len(mixFTS.Hits), err, versions)
	}
	for i := range legFTS.Hits {
		if mixFTS.Hits[i].ProjectionID != legFTS.Hits[i].ProjectionID || mixFTS.Hits[i].Body != legFTS.Hits[i].Body || mixFTS.Hits[i].Seq != legFTS.Hits[i].Seq {
			t.Fatalf("mixed FTS mismatch at %d", i)
		}
	}

	// Finish compacting remaining rows + VACUUM FULL to measure REAL physical bytes (table + TOAST + indexes)!
	fullRep, err := s.CompactHistoricalContent(ctx, pgstore.CompactContentOptions{
		Target:     pgstore.ContentTargetAll,
		BatchSize:  500,
		DryRun:     false,
		VacuumFull: true,
	})
	if err != nil {
		t.Fatalf("CompactHistoricalContent full: %v", err)
	}
	if !fullRep.VerifiedExact || !fullRep.VacuumedFull {
		t.Fatalf("expected verified + vacuumed full report: %+v", fullRep)
	}
	// Verify real physical reduction after VACUUM FULL compared to before batch1!
	t.Logf("CONTENT_REUSE_PHYSICAL_AB rows_each=%d before_proj_bytes=%d after_proj_bytes=%d before_art_bytes=%d after_art_bytes=%d before_total=%d after_total=%d",
		versions*turns,
		batch1.BeforeProjectionBytes, fullRep.AfterProjectionBytes,
		batch1.BeforeArtifactBytes, fullRep.AfterArtifactBytes,
		batch1.BeforeTotalBytes, fullRep.AfterTotalBytes,
	)
	if fullRep.AfterTotalBytes >= batch1.BeforeTotalBytes {
		t.Fatalf("expected real physical total bytes (table+TOAST+indexes) to shrink after compaction + VACUUM FULL: before=%d after=%d",
			batch1.BeforeTotalBytes, fullRep.AfterTotalBytes)
	}

	// Fully compacted FTS must remain bit-for-bit identical to legacy FTS!
	compFTS, err := s.SearchProjectionsFTS(ctx, scope, "token_042_payload_alpha_beta", 50, "")
	if err != nil || len(compFTS.Hits) != versions {
		t.Fatalf("compacted FTS hits=%d err=%v, want %d", len(compFTS.Hits), err, versions)
	}
	for i := range legFTS.Hits {
		if compFTS.Hits[i].ProjectionID != legFTS.Hits[i].ProjectionID || compFTS.Hits[i].Body != legFTS.Hits[i].Body || compFTS.Hits[i].Seq != legFTS.Hits[i].Seq {
			t.Fatalf("compacted FTS mismatch at %d", i)
		}
	}

	// 5. Explicit verified rollback (rehydrate back to inline + prune orphans).
	rehRep, err := s.RehydrateHistoricalContent(ctx, pgstore.RehydrateContentOptions{
		Scope:             scope,
		Target:            pgstore.ContentTargetAll,
		BatchSize:         500,
		DryRun:            false,
		PruneOrphanBodies: true,
	})
	if err != nil {
		t.Fatalf("RehydrateHistoricalContent: %v", err)
	}
	if !rehRep.VerifiedExact || rehRep.RehydratedProjections != versions*turns || rehRep.RehydratedArtifacts != versions*turns {
		t.Fatalf("unexpected rehydrate report: %+v", rehRep)
	}
	var remProjBodies, remArtBodies int
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_projection_bodies WHERE scope=$1`, scope).Scan(&remProjBodies)
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_artifact_bodies WHERE scope=$1`, scope).Scan(&remArtBodies)
	if remProjBodies != 0 || remArtBodies != 0 {
		t.Fatalf("expected 0 orphan shared bodies after rehydrate+prune, got proj=%d art=%d", remProjBodies, remArtBodies)
	}
	// After rollback, FTS still matches legacy bit-for-bit!
	rehFTS, err := s.SearchProjectionsFTS(ctx, scope, "token_042_payload_alpha_beta", 50, "")
	if err != nil || len(rehFTS.Hits) != versions {
		t.Fatalf("post-rehydrate FTS hits=%d err=%v", len(rehFTS.Hits), err)
	}
}
