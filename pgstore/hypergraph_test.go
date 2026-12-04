package pgstore

import (
	"context"
	"crypto/sha256"
	"reflect"
	"testing"
)

func TestSessionHypergraphCompactionAndParallelSiblings(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	const sess = "sess-01"

	// Pre-compaction step 1: tool call c_pre -> tool return r_pre carrying entity "inv-db-us" (the critical precondition)
	// and an unrelated return r_noise carrying entity "billing-eu".
	for _, a := range []HGArtifact{
		{ID: "u1", Kind: HGMessage, Step: 0, Body: "prepare restore", Entities: []string{"inv-db-us"}},
		{ID: "c_pre", Kind: HGToolCall, Step: 1, Body: "check_freeze(inv-db-us)", Entities: []string{"inv-db-us"}},
		{ID: "r_pre", Kind: HGToolReturn, Step: 1, Body: "wal_frozen=true on inv-db-us", Entities: []string{"inv-db-us"}},
		{ID: "c_noise", Kind: HGToolCall, Step: 2, Body: "list_quotas(billing-eu)", Entities: []string{"billing-eu"}},
		{ID: "r_noise", Kind: HGToolReturn, Step: 2, Body: "quota=ok on billing-eu", Entities: []string{"billing-eu"}},
	} {
		if err := s.PutArtifact(ctx, scope, sess, a); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "h1",
		Step:    1,
		Vis:     []string{"u1"},
		Out:     []string{"c_pre"},
		FnEdges: []FnEdge{{CallID: "c_pre", ReturnID: "r_pre"}},
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "h2",
		Step:    2,
		Vis:     []string{"u1", "c_pre", "r_pre"},
		Out:     []string{"c_noise"},
		FnEdges: []FnEdge{{CallID: "c_noise", ReturnID: "r_noise"}},
	}); err != nil {
		t.Fatal(err)
	}

	// Compaction checkpoint cp1 summarizing steps 1..2, anchoring frontier ["r_pre", "r_noise"].
	sumBody := "Summary: checked quotas and db state."
	if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
		ID: "cp1_sum", Kind: HGCheckpoint, Step: 3, Body: sumBody,
	}); err != nil {
		t.Fatal(err)
	}
	sumHash := sha256.Sum256([]byte(sumBody))
	covHash := sha256.Sum256([]byte("h1,h2"))
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp1",
		Revision:            1,
		SummaryArtifactID:   "cp1_sum",
		SummarySHA256:       sumHash[:],
		CoveredSubgraphHash: covHash[:],
		LastMessageRef:      "r_noise",
		FrontierRefs:        []string{"r_pre", "r_noise"},
	}); err != nil {
		t.Fatal(err)
	}

	// Post-compaction step 4: model sees ONLY [cp1_sum] in Vis(h4), and emits TWO parallel sibling calls
	// Out(h4) = [c_target, c_sibling] with paired returns r_target and r_sibling!
	for _, a := range []HGArtifact{
		{ID: "c_target", Kind: HGToolCall, Step: 4, Body: "restore(inv-db-us)", Entities: []string{"inv-db-us"}},
		{ID: "r_target", Kind: HGToolReturn, Step: 4, Body: "restored inv-db-us", Entities: []string{"inv-db-us"}},
		{ID: "c_sibling", Kind: HGToolCall, Step: 4, Body: "notify_slack(inv-db-us)", Entities: []string{"inv-db-us"}},
		{ID: "r_sibling", Kind: HGToolReturn, Step: 4, Body: "notified slack inv-db-us", Entities: []string{"inv-db-us"}},
	} {
		if err := s.PutArtifact(ctx, scope, sess, a); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h4",
		Step: 4,
		Vis:  []string{"cp1_sum"},
		Out:  []string{"c_target", "c_sibling"},
		FnEdges: []FnEdge{
			{CallID: "c_target", ReturnID: "r_target"},
			{CallID: "c_sibling", ReturnID: "r_sibling"},
		},
	}); err != nil {
		t.Fatal(err)
	}

	// Backtrace from c_target:
	// - Signal 3 (checkpoint ancestry): traverses cp1_sum -> FrontierRefs -> recovers pre-compaction r_pre and r_noise!
	// - Signal 2 (parallel sibling isolation): MUST NOT include c_sibling or r_sibling even though they share step 4 and entity "inv-db-us"!
	// - Signal 1 (entity dataflow): ranks r_pre (shares "inv-db-us") ahead of more recent r_noise ("billing-eu")!
	bt, err := s.Backtrace(ctx, scope, sess, "c_target", 4096)
	if err != nil {
		t.Fatalf("Backtrace failed: %v", err)
	}
	var ids []string
	for _, item := range bt.Selected {
		ids = append(ids, item.ID)
	}
	for _, id := range ids {
		if id == "c_sibling" || id == "r_sibling" {
			t.Fatalf("parallel sibling leaked into Backtrace: %v", ids)
		}
	}
	if len(ids) < 2 || ids[0] != "r_pre" {
		t.Fatalf("Signal 1+3 must rank pre-compaction entity-matched r_pre first; got %v", ids)
	}

	// Tight byte budget keeps only top-ranked r_pre!
	btTight, err := s.Backtrace(ctx, scope, sess, "c_target", len("wal_frozen=true on inv-db-us")+4)
	if err != nil {
		t.Fatalf("Backtrace tight failed: %v", err)
	}
	var tightIDs []string
	for _, item := range btTight.Selected {
		tightIDs = append(tightIDs, item.ID)
	}
	if !reflect.DeepEqual(tightIDs, []string{"r_pre"}) {
		t.Fatalf("tight budget selected %v, want [r_pre]", tightIDs)
	}

	// Forged checkpoint summary SHA-256 is rejected at write time.
	badHash := make([]byte, 32)
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp_forged",
		Revision:            2,
		SummaryArtifactID:   "cp1_sum",
		SummarySHA256:       badHash,
		CoveredSubgraphHash: covHash[:],
		LastMessageRef:      "r_target",
	}); err == nil {
		t.Fatal("AppendCheckpoint must reject mismatched summary SHA-256")
	}
}
