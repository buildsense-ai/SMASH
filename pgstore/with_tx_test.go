package pgstore

import (
	"context"
	"strings"
	"testing"

	"github.com/buildsense-ai/pledge-mem/pgstore/pgtest"
)

func TestWithTxAtomicCommitAndRollbackAcrossM0AndE(t *testing.T) {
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
	const scope = "tx-atomic"

	// 1. Rollback discards PutSource (chunked), PutProjection, PutArtifact, and AppendHyperedge cleanly.
	tx, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	txS := s.WithTx(tx)
	bigBody := []byte(strings.Repeat("atomic chunked source payload line\n", 3000)) // > 64 KiB
	if err := txS.PutSource(ctx, scope, "src-rb", bigBody); err != nil {
		t.Fatalf("PutSource in tx: %v", err)
	}
	if err := txS.PutProjection(ctx, scope, Projection{ID: "p-rb", Source: "src-rb", Start: 0, End: 35, Body: string(bigBody[:35])}); err != nil {
		t.Fatalf("PutProjection in tx: %v", err)
	}
	if err := txS.PutArtifact(ctx, scope, "sess-rb", HGArtifact{ID: "a-rb", Kind: HGMessage, Step: 1, Body: "hello", ProjectionID: "p-rb"}); err != nil {
		t.Fatalf("PutArtifact in tx: %v", err)
	}
	if err := txS.AppendHyperedge(ctx, scope, "sess-rb", Hyperedge{ID: "he-rb", Step: 1, Out: []string{"a-rb"}}); err != nil {
		t.Fatalf("AppendHyperedge in tx: %v", err)
	}
	if err := tx.Rollback(ctx); err != nil {
		t.Fatalf("Rollback: %v", err)
	}

	var srcCnt, projCnt, artCnt, heCnt int
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_sources WHERE scope=$1`, scope).Scan(&srcCnt)
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_projections WHERE scope=$1`, scope).Scan(&projCnt)
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_artifacts WHERE scope=$1`, scope).Scan(&artCnt)
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_hyperedges WHERE scope=$1`, scope).Scan(&heCnt)
	if srcCnt != 0 || projCnt != 0 || artCnt != 0 || heCnt != 0 {
		t.Fatalf("rollback leaked rows: src=%d proj=%d art=%d he=%d", srcCnt, projCnt, artCnt, heCnt)
	}

	// 2. Commit persists all layers atomically.
	tx2, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	txS2 := s.WithTx(tx2)
	if err := txS2.PutSource(ctx, scope, "src-ok", bigBody); err != nil {
		t.Fatal(err)
	}
	if err := txS2.PutProjection(ctx, scope, Projection{ID: "p-ok", Source: "src-ok", Start: 0, End: 35, Body: string(bigBody[:35])}); err != nil {
		t.Fatal(err)
	}
	if err := txS2.PutArtifact(ctx, scope, "sess-ok", HGArtifact{ID: "a-ok", Kind: HGMessage, Step: 1, Body: "hello", ProjectionID: "p-ok"}); err != nil {
		t.Fatal(err)
	}
	if err := txS2.AppendHyperedge(ctx, scope, "sess-ok", Hyperedge{ID: "he-ok", Step: 1, Out: []string{"a-ok"}}); err != nil {
		t.Fatal(err)
	}
	if err := tx2.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	_ = pool.QueryRow(ctx, `SELECT COUNT(*) FROM pm_hg_artifacts WHERE scope=$1 AND session_id='sess-ok'`, scope).Scan(&artCnt)
	if artCnt != 1 {
		t.Fatalf("expected 1 committed artifact, got %d", artCnt)
	}
}
