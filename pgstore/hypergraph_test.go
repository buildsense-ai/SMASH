package pgstore

import (
	"context"
	"crypto/sha256"
	"errors"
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

func putAnchoredProjection(t *testing.T, s *Store, sid, pid, body string) []byte {
	t.Helper()
	ctx := context.Background()
	raw := []byte(body)
	if err := s.PutSource(ctx, scope, sid, raw); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: pid, Source: sid, End: len(raw), Body: body}); err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestBacktraceProvenanceVisibleT(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	const sess = "sess-prov"

	bMsgOK := putAnchoredProjection(t, s, "src-msg-ok", "proj-msg-ok", "healthy user instruction")
	_ = bMsgOK
	bCandBad := putAnchoredProjection(t, s, "src-cand-bad", "proj-cand-bad", "faulted tool return")
	bCp := putAnchoredProjection(t, s, "src-cp", "proj-cp", "checkpoint summary text")
	bOut := putAnchoredProjection(t, s, "src-out", "proj-out", "call_deploy(prod)")

	for _, a := range []HGArtifact{
		{ID: "u_ok", Kind: HGMessage, Step: 0, Body: "healthy user instruction", Entities: []string{"prod"}, ProjectionID: "proj-msg-ok"},
		{ID: "c_bad", Kind: HGToolCall, Step: 1, Body: "probe(prod)", Entities: []string{"prod"}},
		{ID: "r_bad", Kind: HGToolReturn, Step: 1, Body: "faulted tool return", Entities: []string{"prod"}, ProjectionID: "proj-cand-bad"},
		{ID: "cp1_sum", Kind: HGCheckpoint, Step: 2, Body: "checkpoint summary text", ProjectionID: "proj-cp"},
		{ID: "c_out", Kind: HGToolCall, Step: 3, Body: "call_deploy(prod)", Entities: []string{"prod"}, ProjectionID: "proj-out"},
	} {
		if err := s.PutArtifact(ctx, scope, sess, a); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "e1",
		Step:    1,
		Vis:     []string{"u_ok"},
		Out:     []string{"c_bad"},
		FnEdges: []FnEdge{{CallID: "c_bad", ReturnID: "r_bad"}},
	}); err != nil {
		t.Fatal(err)
	}
	sumHash := sha256.Sum256(bCp)
	covHash := sha256.Sum256([]byte("e1"))
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp1",
		Revision:            1,
		SummaryArtifactID:   "cp1_sum",
		SummarySHA256:       sumHash[:],
		CoveredSubgraphHash: covHash[:],
		LastMessageRef:      "r_bad",
		FrontierRefs:        []string{"u_ok", "r_bad"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "e3",
		Step: 3,
		Vis:  []string{"cp1_sum"},
		Out:  []string{"c_out"},
	}); err != nil {
		t.Fatal(err)
	}

	// 1. Healthy baseline returns both r_bad and u_ok (with ProjectionID populated).
	bt, err := s.Backtrace(ctx, scope, sess, "c_out", 4096)
	if err != nil {
		t.Fatalf("healthy Backtrace failed: %v", err)
	}
	if len(bt.Selected) != 2 || bt.Selected[0].ID != "r_bad" || bt.Selected[0].ProjectionID != "proj-cand-bad" || bt.Selected[1].ID != "u_ok" {
		t.Fatalf("healthy selected = %+v", bt.Selected)
	}

	// 2. If candidate input r_bad's backing source drifts, Backtrace excludes r_bad and keeps u_ok.
	tamper := append([]byte(nil), bCandBad...)
	tamper[0] ^= 1
	if err := s.PutSource(ctx, scope, "src-cand-bad", tamper); err != nil {
		t.Fatal(err)
	}
	bt, err = s.Backtrace(ctx, scope, sess, "c_out", 4096)
	if err != nil {
		t.Fatalf("Backtrace with drifted candidate failed: %v", err)
	}
	if len(bt.Selected) != 1 || bt.Selected[0].ID != "u_ok" {
		t.Fatalf("expected only u_ok after candidate drift, got %+v", bt.Selected)
	}

	// 3. If encountered checkpoint cp1_sum fails Visible_T (source withdrawn), Backtrace fails closed with *WithheldError.
	if err := s.WithdrawSource(ctx, scope, "src-cp"); err != nil {
		t.Fatal(err)
	}
	var we *WithheldError
	if _, err := s.Backtrace(ctx, scope, sess, "c_out", 4096); !errors.As(err, &we) || we.Withheld[0].Reason != ReasonWithdrawn {
		t.Fatalf("checkpoint withdrawn must fail closed with *WithheldError(withdrawn), got %v", err)
	}
	// Restore src-cp so we can test seed output drift.
	if err := s.PutSource(ctx, scope, "src-cp", bCp); err != nil {
		t.Fatal(err)
	}

	// 4. If seed output c_out fails Visible_T (source deleted), Backtrace fails closed with *WithheldError(missing).
	if err := s.DeleteSource(ctx, scope, "src-out"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Backtrace(ctx, scope, sess, "c_out", 4096); !errors.As(err, &we) || we.Withheld[0].Reason != ReasonMissing {
		t.Fatalf("seed output missing must fail closed with *WithheldError(missing), got %v", err)
	}
	_ = bOut
}

func TestBacktraceFromEntryEndToEnd(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// Layer M_0 sources and projections.
	putAnchoredProjection(t, s, "src-good", "p-good", "verified snapshot prod-db ok")
	putAnchoredProjection(t, s, "src-leak", "p-leak", "leaking return from faulted closure sibling")
	bFault := putAnchoredProjection(t, s, "src-fault", "p-fault", "prerequisite rule that will drift")
	putAnchoredProjection(t, s, "src-out-a", "p-out-a", "restore(prod-db) output step 2")
	putAnchoredProjection(t, s, "src-out-b", "p-out-b", "verify(prod-db) output step 3")

	// Layer D diary documents:
	// - faultDoc@1#f1 backed by p-fault (will drift).
	// - siblingDoc@1#s1 backed by p-leak, with `s1 requires faultDoc@1#f1` -> p-leak is in W^up_T!
	// - daily@1 has two entries via CommitEntries:
	//   - e_ok backed by p-out-a and p-out-b (healthy!)
	//   - e_bad backed by p-fault (faulted, co-resident in daily@1!)
	if _, err := s.Commit(ctx, scope, "faultDoc", []Entry{{EID: "f1", Body: "prereq"}}, nil, []string{"p-fault"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "siblingDoc", []Entry{{EID: "s1", Body: "sibling rule"}}, []Link{
		{Src: "s1", Kind: Requires, Dst: at("faultDoc", "f1")},
	}, []string{"p-leak"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.CommitEntries(ctx, scope, "daily", []EntrySpec{
		{EID: "e_ok", Body: "healthy runbook decision", Manifest: []string{"p-out-a", "p-out-b"}},
		{EID: "e_bad", Body: "faulted sibling in same day", Manifest: []string{"p-fault"}},
	}, nil); err != nil {
		t.Fatal(err)
	}

	// Layer E execution hypergraph across two sessions (sess-a, sess-b):
	// In sess-a: Vis(h2) contains r_leak (higher entity overlap? same overlap, later step) and r_good.
	for _, a := range []HGArtifact{
		{ID: "r_good", Kind: HGToolReturn, Step: 0, Body: "verified snapshot prod-db ok", Entities: []string{"prod-db"}, ProjectionID: "p-good"},
		{ID: "r_leak", Kind: HGToolReturn, Step: 1, Body: "leaking return from faulted closure sibling", Entities: []string{"prod-db"}, ProjectionID: "p-leak"},
		{ID: "c_out_a", Kind: HGToolCall, Step: 2, Body: "restore(prod-db)", Entities: []string{"prod-db"}, ProjectionID: "p-out-a"},
		{ID: "r_out_a", Kind: HGToolReturn, Step: 2, Body: "restored prod-db", Entities: []string{"prod-db"}},
	} {
		if err := s.PutArtifact(ctx, scope, "sess-a", a); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AppendHyperedge(ctx, scope, "sess-a", Hyperedge{
		ID:      "ha2",
		Step:    2,
		Vis:     []string{"r_good", "r_leak"},
		Out:     []string{"c_out_a"},
		FnEdges: []FnEdge{{CallID: "c_out_a", ReturnID: "r_out_a"}},
	}); err != nil {
		t.Fatal(err)
	}

	// In sess-b: paired tool_return r_out_b is anchored to p-out-b.
	for _, a := range []HGArtifact{
		{ID: "u_b", Kind: HGMessage, Step: 0, Body: "check prod-db", Entities: []string{"prod-db"}, ProjectionID: "p-good"},
		{ID: "c_out_b", Kind: HGToolCall, Step: 3, Body: "verify(prod-db)", Entities: []string{"prod-db"}},
		{ID: "r_out_b", Kind: HGToolReturn, Step: 3, Body: "verify(prod-db) output step 3", Entities: []string{"prod-db"}, ProjectionID: "p-out-b"},
	} {
		if err := s.PutArtifact(ctx, scope, "sess-b", a); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AppendHyperedge(ctx, scope, "sess-b", Hyperedge{
		ID:      "hb3",
		Step:    3,
		Vis:     []string{"u_b"},
		Out:     []string{"c_out_b"},
		FnEdges: []FnEdge{{CallID: "c_out_b", ReturnID: "r_out_b"}},
	}); err != nil {
		t.Fatal(err)
	}

	// Drift src-fault:
	// - faultDoc@1#f1 drifts
	// - siblingDoc@1#s1 enters W^up_T (so p-leak is blocked by closure-aware gate!)
	// - daily@1#e_bad fails, while daily@1#e_ok stays healthy (entry-level manifest!)
	tamper := append([]byte(nil), bFault...)
	tamper[0] ^= 1
	if err := s.PutSource(ctx, scope, "src-fault", tamper); err != nil {
		t.Fatal(err)
	}

	// 1. BacktraceFromEntry on faulted entry e_bad fails closed with *WithheldError.
	var we *WithheldError
	if _, err := s.BacktraceFromEntry(ctx, scope, at("daily", "e_bad"), 4096, DefaultGateLimits()); !errors.As(err, &we) {
		t.Fatalf("BacktraceFromEntry(e_bad) must fail closed with *WithheldError, got %v", err)
	}

	// 2. BacktraceFromEntry on healthy co-resident entry e_ok succeeds across both sess-a and sess-b
	//    in deterministic order (sess-a step 2 c_out_a, then sess-b step 3 r_out_b),
	//    and EXCLUDES r_leak (in W^up_T due to siblingDoc@1#s1's faulted closure) while keeping r_good!
	results, err := s.BacktraceFromEntry(ctx, scope, at("daily", "e_ok"), len("verified snapshot prod-db ok")+4, DefaultGateLimits())
	if err != nil {
		t.Fatalf("BacktraceFromEntry(e_ok) failed: %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("got %d results, want 2: %+v", len(results), results)
	}
	if results[0].OutputArtifactID != "c_out_a" || results[1].OutputArtifactID != "r_out_b" {
		t.Fatalf("unexpected deterministic ordering: %+v", results)
	}
	if len(results[0].Selected) != 1 || results[0].Selected[0].ID != "r_good" {
		t.Fatalf("sess-a selected = %+v, want [r_good] (r_leak must be filtered by W^up_T before byteBudget)", results[0].Selected)
	}
	if len(results[1].Selected) != 1 || results[1].Selected[0].ID != "u_b" {
		t.Fatalf("sess-b selected = %+v, want [u_b]", results[1].Selected)
	}

	// 3. GateLimits.MaxCandidates must fail closed with ErrGateCap when projection-backed candidates exceed the cap.
	tinyLim := DefaultGateLimits()
	tinyLim.MaxCandidates = 1
	if _, err := s.BacktraceFromEntry(ctx, scope, at("daily", "e_ok"), 4096, tinyLim); !errors.Is(err, ErrGateCap) {
		t.Fatalf("BacktraceFromEntry with MaxCandidates=1 err = %v, want ErrGateCap", err)
	}
}

func TestNestedCompactionCheckpoints(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	const sess = "sess-nested-cp"

	bCp1 := putAnchoredProjection(t, s, "src-cp1", "proj-cp1", "wave 1 compaction summary")

	for _, a := range []HGArtifact{
		{ID: "u1", Kind: HGMessage, Step: 0, Body: "user asks to check prod-db", Entities: []string{"prod-db"}},
		{ID: "c1", Kind: HGToolCall, Step: 1, Body: "inspect(prod-db)", Entities: []string{"prod-db"}},
		{ID: "r1", Kind: HGToolReturn, Step: 1, Body: "prod-db snapshot verified", Entities: []string{"prod-db"}},
		{ID: "cp1_sum", Kind: HGCheckpoint, Step: 2, Body: "wave 1 compaction summary", ProjectionID: "proj-cp1"},
		{ID: "m2", Kind: HGMessage, Step: 3, Body: "wave 2 follow-up", Entities: []string{"staging"}},
		{ID: "c2", Kind: HGToolCall, Step: 4, Body: "check_quota(staging)", Entities: []string{"staging"}},
		{ID: "r2", Kind: HGToolReturn, Step: 4, Body: "staging quota ok", Entities: []string{"staging"}},
		{ID: "cp2_sum", Kind: HGCheckpoint, Step: 5, Body: "wave 2 compaction summary"},
		{ID: "c3", Kind: HGToolCall, Step: 6, Body: "restore(prod-db)", Entities: []string{"prod-db"}},
	} {
		if err := s.PutArtifact(ctx, scope, sess, a); err != nil {
			t.Fatal(err)
		}
	}

	// Wave 1: e1 produces c1 -> r1.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "e1",
		Step:    1,
		Vis:     []string{"u1"},
		Out:     []string{"c1"},
		FnEdges: []FnEdge{{CallID: "c1", ReturnID: "r1"}},
	}); err != nil {
		t.Fatal(err)
	}
	cov1 := sha256.Sum256([]byte("e1"))
	sum1 := sha256.Sum256(bCp1)

	// Non-checkpoint SummaryArtifactID must be rejected by AppendCheckpoint.
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp_bad_kind",
		Revision:            1,
		SummaryArtifactID:   "r1",
		SummarySHA256:       sum1[:],
		CoveredSubgraphHash: cov1[:],
		LastMessageRef:      "u1",
	}); err == nil {
		t.Fatal("AppendCheckpoint must reject non-checkpoint SummaryArtifactID")
	}

	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp1",
		Revision:            1,
		SummaryArtifactID:   "cp1_sum",
		SummarySHA256:       sum1[:],
		CoveredSubgraphHash: cov1[:],
		LastMessageRef:      "r1",
		FrontierRefs:        []string{"u1", "r1"},
	}); err != nil {
		t.Fatal(err)
	}

	// Wave 2: e2 does NOT put cp1_sum in Vis(e2), so cp1_sum is only reachable through cp2.FrontierRefs.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "e2",
		Step:    4,
		Vis:     []string{"m2"},
		Out:     []string{"c2"},
		FnEdges: []FnEdge{{CallID: "c2", ReturnID: "r2"}},
	}); err != nil {
		t.Fatal(err)
	}
	cov2 := sha256.Sum256([]byte("e2"))
	sum2 := sha256.Sum256([]byte("wave 2 compaction summary"))
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp2",
		Revision:            1,
		PrevCheckpointID:    "cp1",
		SummaryArtifactID:   "cp2_sum",
		SummarySHA256:       sum2[:],
		CoveredSubgraphHash: cov2[:],
		LastMessageRef:      "r2",
		FrontierRefs:        []string{"cp1_sum", "r2"},
	}); err != nil {
		t.Fatal(err)
	}

	// Post-wave-2: e3 sees only cp2_sum and emits c3.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "e3",
		Step: 6,
		Vis:  []string{"cp2_sum"},
		Out:  []string{"c3"},
	}); err != nil {
		t.Fatal(err)
	}

	// 1. Healthy cross-2-compaction recall reaches r1 and u1 via cp2 -> cp1 -> e1.
	bt, err := s.Backtrace(ctx, scope, sess, "c3", 4096)
	if err != nil {
		t.Fatalf("healthy nested Backtrace failed: %v", err)
	}
	gotIDs := make([]string, len(bt.Selected))
	for i, a := range bt.Selected {
		gotIDs[i] = a.ID
	}
	if want := []string{"r1", "u1", "r2", "m2"}; !reflect.DeepEqual(gotIDs, want) {
		t.Fatalf("nested Backtrace selected = %v, want %v", gotIDs, want)
	}

	// 2. Withdrawing nested checkpoint cp1's backing source fails closed with *WithheldError.
	if err := s.WithdrawSource(ctx, scope, "src-cp1"); err != nil {
		t.Fatal(err)
	}
	var we *WithheldError
	if _, err := s.Backtrace(ctx, scope, sess, "c3", 4096); !errors.As(err, &we) || we.Withheld[0].Reason != ReasonWithdrawn {
		t.Fatalf("withdrawn nested checkpoint must fail closed with *WithheldError(withdrawn), got %v", err)
	}
	if err := s.PutSource(ctx, scope, "src-cp1", bCp1); err != nil {
		t.Fatal(err)
	}

	// 3. Tampered nested checkpoint cp1 digest fails closed with ErrCheckpointIntegrity.
	badDigest := make([]byte, 32)
	if _, err := s.db.Exec(ctx, `INSERT INTO pm_hg_checkpoints
		(scope, session_id, checkpoint_id, revision, summary_artifact_id, summary_sha256, covered_subgraph_sha256, last_message_ref, frontier_refs)
		VALUES ($1, $2, 'cp1_tampered', 2, 'cp1_sum', $3, $4, 'r1', $5)`,
		scope, sess, badDigest, cov1[:], []string{"u1", "r1"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Backtrace(ctx, scope, sess, "c3", 4096); !errors.Is(err, ErrCheckpointIntegrity) {
		t.Fatalf("tampered nested checkpoint must fail closed with ErrCheckpointIntegrity, got %v", err)
	}
}

func TestHypergraphCausalAndProducerInvariants(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	const sess = "sess-causal"

	for _, a := range []HGArtifact{
		{ID: "u0", Kind: HGMessage, Step: 0, Body: "initial prompt"},
		{ID: "r_early", Kind: HGToolReturn, Step: 1, Body: "too-early return"},
		{ID: "c2", Kind: HGToolCall, Step: 2, Body: "run_step2()"},
		{ID: "r2", Kind: HGToolReturn, Step: 2, Body: "step2 result"},
		{ID: "c2_dup", Kind: HGToolCall, Step: 2, Body: "dup_call()"},
		{ID: "r2_dup", Kind: HGToolReturn, Step: 2, Body: "dup_return"},
		{ID: "m2_in", Kind: HGMessage, Step: 2, Body: "same-step message"},
		{ID: "cp3", Kind: HGCheckpoint, Step: 3, Body: "checkpoint at step 3"},
		{ID: "c4", Kind: HGToolCall, Step: 4, Body: "step4 call"},
		{ID: "m10", Kind: HGMessage, Step: 10, Body: "future step 10 message"},
	} {
		if err := s.PutArtifact(ctx, scope, sess, a); err != nil {
			t.Fatal(err)
		}
	}

	// 1. Future input in Vis(m): Step 2 hyperedge cannot cite Step 10 message.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h_future_vis",
		Step: 2,
		Vis:  []string{"u0", "m10"},
		Out:  []string{"c2"},
	}); err == nil {
		t.Fatal("AppendHyperedge accepted future Step 10 input in Step 2 Vis")
	}

	// 2. Same-step input or self-citation in Vis(m) must be rejected (vis_before_emit: pos(v) < emitPos).
	for _, badVis := range [][]string{{"c2"}, {"r2"}, {"m2_in"}} {
		if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
			ID:   "h_samestep_vis",
			Step: 2,
			Vis:  badVis,
			Out:  []string{"c2"},
		}); err == nil {
			t.Fatalf("AppendHyperedge accepted same-step Vis %v at Step 2", badVis)
		}
	}

	// 3. Out(m) step mismatch or non-emittable kind (tool_return / checkpoint) must be rejected.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h_wrong_out_step",
		Step: 2,
		Vis:  []string{"u0"},
		Out:  []string{"c4"},
	}); err == nil {
		t.Fatal("AppendHyperedge accepted Out artifact with step_idx != h.Step")
	}
	for _, badOut := range []string{"r2", "cp3"} {
		if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
			ID:   "h_wrong_out_kind",
			Step: 2,
			Vis:  []string{"u0"},
			Out:  []string{badOut},
		}); err == nil {
			t.Fatalf("AppendHyperedge accepted non-output artifact %q in Out", badOut)
		}
	}

	// 4. FnEdge type, membership, and temporal checks.
	for name, fe := range map[string]FnEdge{
		"call not tool_call":     {CallID: "m2_in", ReturnID: "r2"},
		"return not tool_return": {CallID: "c2", ReturnID: "c2_dup"},
		"return before call":     {CallID: "c2", ReturnID: "r_early"},
		"call not in Out(m)":     {CallID: "c2_dup", ReturnID: "r2"},
	} {
		out := []string{"c2"}
		if name == "call not tool_call" {
			out = []string{"m2_in"}
		}
		if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
			ID:      "h_bad_fn",
			Step:    2,
			Vis:     []string{"u0"},
			Out:     out,
			FnEdges: []FnEdge{fe},
		}); err == nil {
			t.Fatalf("AppendHyperedge accepted invalid FnEdge (%s): %+v", name, fe)
		}
	}

	// 5. Valid Step 2 hyperedge with same-step paired tool_return succeeds!
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "h2_ok",
		Step:    2,
		Vis:     []string{"u0"},
		Out:     []string{"c2"},
		FnEdges: []FnEdge{{CallID: "c2", ReturnID: "r2"}},
	}); err != nil {
		t.Fatalf("valid Step 2 hyperedge with same-step tool return rejected: %v", err)
	}

	// 6. Unique producer: c2 cannot belong to a second producing hyperedge, and r2 cannot be paired twice.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h2_second_producer",
		Step: 2,
		Vis:  []string{"u0"},
		Out:  []string{"c2"},
	}); err == nil {
		t.Fatal("AppendHyperedge accepted duplicate producing hyperedge for c2")
	}
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "h2_reuse_return",
		Step:    2,
		Vis:     []string{"u0"},
		Out:     []string{"c2_dup"},
		FnEdges: []FnEdge{{CallID: "c2_dup", ReturnID: "r2"}},
	}); err == nil {
		t.Fatal("AppendHyperedge accepted duplicate pairing for tool_return r2")
	}
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h2_dup_call_edges",
		Step: 2,
		Vis:  []string{"u0"},
		Out:  []string{"c2_dup"},
		FnEdges: []FnEdge{
			{CallID: "c2_dup", ReturnID: "r2_dup"},
			{CallID: "c2_dup", ReturnID: "r_early"},
		},
	}); err == nil {
		t.Fatal("AppendHyperedge accepted multiple returns for single call")
	}

	// 7. Checkpoint causal ordering: cannot anchor to future Step 10 or same-step cp3.
	sumHash := sha256.Sum256([]byte("checkpoint at step 3"))
	covHash := sha256.Sum256([]byte("h2_ok"))
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp_future_ref",
		Revision:            1,
		SummaryArtifactID:   "cp3",
		SummarySHA256:       sumHash[:],
		CoveredSubgraphHash: covHash[:],
		LastMessageRef:      "r2",
		FrontierRefs:        []string{"m10"},
	}); err == nil {
		t.Fatal("AppendCheckpoint accepted future Step 10 frontier_ref")
	}
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp_self_ref",
		Revision:            1,
		SummaryArtifactID:   "cp3",
		SummarySHA256:       sumHash[:],
		CoveredSubgraphHash: covHash[:],
		LastMessageRef:      "cp3",
	}); err == nil {
		t.Fatal("AppendCheckpoint accepted same-step last_message_ref")
	}
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp3_rev1_a",
		Revision:            1,
		SummaryArtifactID:   "cp3",
		SummarySHA256:       sumHash[:],
		CoveredSubgraphHash: covHash[:],
		LastMessageRef:      "r2",
		FrontierRefs:        []string{"u0", "r2"},
	}); err != nil {
		t.Fatalf("valid AppendCheckpoint failed: %v", err)
	}
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp3_rev1_b_ambiguous",
		Revision:            1,
		SummaryArtifactID:   "cp3",
		SummarySHA256:       sumHash[:],
		CoveredSubgraphHash: covHash[:],
		LastMessageRef:      "u0",
	}); err == nil {
		t.Fatal("AppendCheckpoint accepted duplicate (summary_artifact_id, revision) causing ambiguous Backtrace resolution")
	}

	// Valid Step 4 hyperedge citing Step 2's tool_return r2 succeeds and Backtrace never sees m10.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h4_ok",
		Step: 4,
		Vis:  []string{"u0", "c2", "r2"},
		Out:  []string{"c4"},
	}); err != nil {
		t.Fatalf("valid Step 4 hyperedge citing Step 2 return rejected: %v", err)
	}
	bt, err := s.Backtrace(ctx, scope, sess, "c4", 4096)
	if err != nil {
		t.Fatalf("Backtrace(c4) failed: %v", err)
	}
	for _, a := range bt.Selected {
		if a.ID == "m10" {
			t.Fatalf("future Step 10 artifact leaked into Backtrace: %+v", bt.Selected)
		}
	}
}

func TestHypergraphRewoundBranchIsolationAndContrast(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	const sess = "sess-rewind-contrast"

	bU0 := putAnchoredProjection(t, s, "src-rw-u0", "p-rw-u0", "migrate inv-db-us primary")
	_ = bU0
	putAnchoredProjection(t, s, "src-rw-r1", "p-rw-r1", "preflight replica check ok")
	bCBad := putAnchoredProjection(t, s, "src-rw-cbad", "p-rw-cbad", "promote_unsafe(inv-db-us)")
	putAnchoredProjection(t, s, "src-rw-rbad", "p-rw-rbad", "error: split brain risk")
	bRDiag := putAnchoredProjection(t, s, "src-rw-rdiag", "p-rw-rdiag", "fencing token acquired on inv-db-us")
	bCOk := putAnchoredProjection(t, s, "src-rw-cok", "p-rw-cok", "promote_fenced(inv-db-us)")
	bCp := putAnchoredProjection(t, s, "src-rw-cp", "p-rw-cp", "compacted prefix and diagnostics")

	for _, a := range []HGArtifact{
		{ID: "u0", Kind: HGMessage, Step: 0, Body: "migrate inv-db-us primary", Entities: []string{"inv-db-us"}, ProjectionID: "p-rw-u0"},
		{ID: "c1", Kind: HGToolCall, Step: 1, Body: "preflight(inv-db-us)", Entities: []string{"inv-db-us"}},
		{ID: "r1", Kind: HGToolReturn, Step: 1, Body: "preflight replica check ok", Entities: []string{"inv-db-us"}, ProjectionID: "p-rw-r1"},
		{ID: "c_bad", Kind: HGToolCall, Step: 2, Body: "promote_unsafe(inv-db-us)", Entities: []string{"inv-db-us"}, ProjectionID: "p-rw-cbad"},
		{ID: "r_bad", Kind: HGToolReturn, Step: 2, Body: "error: split brain risk", Entities: []string{"inv-db-us"}, ProjectionID: "p-rw-rbad"},
		{ID: "m_diag_prompt", Kind: HGMessage, Step: 2, Body: "acquire fencing token first", Entities: []string{"inv-db-us"}},
		{ID: "c_diag", Kind: HGToolCall, Step: 3, Body: "acquire_fence(inv-db-us)", Entities: []string{"inv-db-us"}},
		{ID: "r_diag", Kind: HGToolReturn, Step: 3, Body: "fencing token acquired on inv-db-us", Entities: []string{"inv-db-us"}, ProjectionID: "p-rw-rdiag"},
		{ID: "c_sib_slack", Kind: HGToolCall, Step: 3, Body: "ping_slack(ops-room)", Entities: []string{"ops-room"}},
		{ID: "r_sib_slack", Kind: HGToolReturn, Step: 3, Body: "slack pong", Entities: []string{"ops-room"}},
		{ID: "cp4", Kind: HGCheckpoint, Step: 4, Body: "compacted prefix and diagnostics", ProjectionID: "p-rw-cp"},
		{ID: "c_ok", Kind: HGToolCall, Step: 5, Body: "promote_fenced(inv-db-us)", Entities: []string{"inv-db-us"}, ProjectionID: "p-rw-cok"},
		{ID: "c_after_cp", Kind: HGToolCall, Step: 6, Body: "verify_fenced(inv-db-us)", Entities: []string{"inv-db-us"}},
	} {
		if err := s.PutArtifact(ctx, scope, sess, a); err != nil {
			t.Fatal(err)
		}
	}

	// Invalid BranchState on Hyperedge must be rejected.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:          "h_bad_state",
		Step:        1,
		BranchState: "bogus",
		Vis:         []string{"u0"},
		Out:         []string{"c1"},
	}); err == nil {
		t.Fatal("AppendHyperedge accepted invalid BranchState")
	}

	// Step 1: shared pre-fork active ancestor h1.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "h1",
		Step:    1,
		Vis:     []string{"u0"},
		Out:     []string{"c1"},
		FnEdges: []FnEdge{{CallID: "c1", ReturnID: "r1"}},
	}); err != nil {
		t.Fatal(err)
	}

	// Step 2: rewound inactive branch h2_rewound sharing prefix [u0, r1].
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:          "h2_rewound",
		Step:        2,
		BranchState: "inactive",
		Vis:         []string{"u0", "r1"},
		Out:         []string{"c_bad"},
		FnEdges:     []FnEdge{{CallID: "c_bad", ReturnID: "r_bad"}},
	}); err != nil {
		t.Fatal(err)
	}

	// Step 3: diagnostic batch co-emitting c_diag (inv-db-us) and parallel sibling c_sib_slack (ops-room).
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h3_diag",
		Step: 3,
		Vis:  []string{"m_diag_prompt"},
		Out:  []string{"c_diag", "c_sib_slack"},
		FnEdges: []FnEdge{
			{CallID: "c_diag", ReturnID: "r_diag"},
			{CallID: "c_sib_slack", ReturnID: "r_sib_slack"},
		},
	}); err != nil {
		t.Fatal(err)
	}

	// Step 5: active replacement branch h5_ok sharing prefix [u0, r1] with h2_rewound,
	// with both r_diag and parallel sibling r_sib_slack in Vis.
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h5_ok",
		Step: 5,
		Vis:  []string{"u0", "r1", "r_diag", "r_sib_slack"},
		Out:  []string{"c_ok"},
	}); err != nil {
		t.Fatal(err)
	}

	// Step 4/6: checkpoint cp4 whose FrontierRefs includes rewound r_bad alongside healthy r_diag and r1,
	// followed by active h6_verify seeing only cp4.
	cpHash := sha256.Sum256(bCp)
	covHash := sha256.Sum256([]byte("h1,h3_diag"))
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "cp_meta_4",
		Revision:            1,
		SummaryArtifactID:   "cp4",
		SummarySHA256:       cpHash[:],
		CoveredSubgraphHash: covHash[:],
		LastMessageRef:      "r_diag",
		FrontierRefs:        []string{"u0", "r1", "r_bad", "r_diag"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h6_verify",
		Step: 6,
		Vis:  []string{"cp4"},
		Out:  []string{"c_after_cp"},
	}); err != nil {
		t.Fatal(err)
	}

	// 1. Active Backtrace from c_after_cp skips inactive h2_rewound / r_bad while traversing cp4 -> active ancestors.
	bt, err := s.Backtrace(ctx, scope, sess, "c_after_cp", 4096)
	if err != nil {
		t.Fatalf("Backtrace(c_after_cp) failed: %v", err)
	}
	for _, a := range bt.Selected {
		if a.ID == "r_bad" || a.ID == "c_bad" {
			t.Fatalf("inactive rewound branch artifact leaked into active Backtrace: %+v", bt.Selected)
		}
	}

	// BacktraceFromEntry on a diary entry whose revision manifest cites both p-rw-cok and p-rw-cbad
	// must skip inactive target c_bad and only trace active c_ok!
	if _, err := s.Commit(ctx, scope, "rw-diary", []Entry{{EID: "e1", Body: "promoted primary"}}, nil, []string{"p-rw-cok", "p-rw-cbad"}); err != nil {
		t.Fatal(err)
	}
	fromEntry, err := s.BacktraceFromEntry(ctx, scope, at("rw-diary", "e1"), 4096, DefaultGateLimits())
	if err != nil {
		t.Fatalf("BacktraceFromEntry failed: %v", err)
	}
	if len(fromEntry) != 1 || fromEntry[0].OutputArtifactID != "c_ok" {
		t.Fatalf("BacktraceFromEntry must skip inactive c_bad and return only c_ok, got %+v", fromEntry)
	}

	// Active Backtrace must STILL fail closed when an active Visible_T anchor (seed or checkpoint) drifts!
	tamperCp := append([]byte(nil), bCp...)
	tamperCp[0] ^= 1
	if err := s.PutSource(ctx, scope, "src-rw-cp", tamperCp); err != nil {
		t.Fatal(err)
	}
	var we *WithheldError
	if _, err := s.Backtrace(ctx, scope, sess, "c_after_cp", 4096); !errors.As(err, &we) {
		t.Fatalf("Backtrace must reject drifted checkpoint anchor with *WithheldError, got %v", err)
	}
	if err := s.PutSource(ctx, scope, "src-rw-cp", bCp); err != nil {
		t.Fatal(err)
	}
	tamperOut := append([]byte(nil), bCOk...)
	tamperOut[0] ^= 1
	if err := s.PutSource(ctx, scope, "src-rw-cok", tamperOut); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Backtrace(ctx, scope, sess, "c_ok", 4096); !errors.As(err, &we) {
		t.Fatalf("Backtrace must reject drifted seed output anchor with *WithheldError, got %v", err)
	}
	if err := s.PutSource(ctx, scope, "src-rw-cok", bCOk); err != nil {
		t.Fatal(err)
	}

	// 2. ExtractRewoundBranchContrasts finds (h2_rewound, h5_ok) (and (h2_rewound, h6_verify) across cp4),
	// excludes pre-fork ancestor h1, and strictly excludes parallel sibling r_sib_slack from ActiveOnlyVisIDs!
	contrasts, err := s.ExtractRewoundBranchContrasts(ctx, scope, sess)
	if err != nil {
		t.Fatalf("ExtractRewoundBranchContrasts failed: %v", err)
	}
	var foundH5 *RewoundBranchContrast
	for i := range contrasts {
		c := &contrasts[i]
		if c.ActiveEdgeID == "h1" {
			t.Fatalf("pre-fork ancestor h1 must not be paired as a rewound contrast: %+v", c)
		}
		if c.InactiveEdgeID == "h2_rewound" && c.ActiveEdgeID == "h5_ok" {
			foundH5 = c
		}
	}
	if foundH5 == nil {
		t.Fatalf("expected contrast pair (h2_rewound, h5_ok), got %+v", contrasts)
	}
	if !reflect.DeepEqual(foundH5.SharedVisIDs, []string{"u0", "r1"}) {
		t.Fatalf("SharedVisIDs = %v, want [u0 r1]", foundH5.SharedVisIDs)
	}
	if !reflect.DeepEqual(foundH5.ActiveOnlyVisIDs, []string{"r_diag"}) {
		t.Fatalf("ActiveOnlyVisIDs = %v, want [r_diag] (parallel sibling r_sib_slack must be excluded)", foundH5.ActiveOnlyVisIDs)
	}
	if !reflect.DeepEqual(foundH5.InactiveOutIDs, []string{"c_bad"}) || !reflect.DeepEqual(foundH5.ActiveOutIDs, []string{"c_ok"}) {
		t.Fatalf("unexpected outs: inactive=%v active=%v", foundH5.InactiveOutIDs, foundH5.ActiveOutIDs)
	}

	// 3. Visible_T gating on ExtractRewoundBranchContrasts: drifting inactive output's source or
	// withdrawing active diagnostic's source withholds/skips any affected contrast pair!
	tamperBad := append([]byte(nil), bCBad...)
	tamperBad[0] ^= 1
	if err := s.PutSource(ctx, scope, "src-rw-cbad", tamperBad); err != nil {
		t.Fatal(err)
	}
	contrastsAfterDrift, err := s.ExtractRewoundBranchContrasts(ctx, scope, sess)
	if err != nil {
		t.Fatalf("ExtractRewoundBranchContrasts after drift failed: %v", err)
	}
	if len(contrastsAfterDrift) != 0 {
		t.Fatalf("expected 0 pairs when inactive M0-anchored output drifted, got %+v", contrastsAfterDrift)
	}
	if err := s.PutSource(ctx, scope, "src-rw-cbad", bCBad); err != nil {
		t.Fatal(err)
	}

	if err := s.WithdrawSource(ctx, scope, "src-rw-rdiag"); err != nil {
		t.Fatal(err)
	}
	contrastsAfterWithdraw, err := s.ExtractRewoundBranchContrasts(ctx, scope, sess)
	if err != nil {
		t.Fatalf("ExtractRewoundBranchContrasts after withdraw failed: %v", err)
	}
	for _, c := range contrastsAfterWithdraw {
		if c.ActiveEdgeID == "h5_ok" || c.ActiveEdgeID == "h6_verify" {
			t.Fatalf("pair using withdrawn r_diag leaked: %+v", c)
		}
	}
	_ = bRDiag
}

func TestHierarchicalSubagentDelegation(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	const (
		parentSess = "sess-parent"
		childSess  = "sess-child"
		grandSess  = "sess-grand"
	)

	bParentOut := putAnchoredProjection(t, s, "src-del-pout", "p-del-pout", "cutover(shard-7)")
	_ = bParentOut
	bChildMid := putAnchoredProjection(t, s, "src-del-cmid", "p-del-cmid", "child verified quorum=3 on shard-7")
	bGrandRaw := putAnchoredProjection(t, s, "src-del-graw", "p-del-graw", "grandchild measured replica_lag=0ms on shard-7")

	// Parent session: u_p0 -> (c_sub1 -> r_sub1, plus parallel sibling c_psib -> r_psib) -> c_pfinal.
	// Note r_sub1 omits entity "shard-7" in its summary!
	for _, a := range []HGArtifact{
		{ID: "u_p0", Kind: HGMessage, Step: 0, Body: "orchestrate database cutover", Entities: []string{"cluster-main"}},
		{ID: "c_sub1", Kind: HGToolCall, Step: 1, Body: "invoke_subagent(db-verifier)", Entities: []string{"cluster-main"}},
		{ID: "r_sub1", Kind: HGToolReturn, Step: 1, Body: "subagent: verification passed", Entities: []string{"cluster-main"}},
		{ID: "c_psib", Kind: HGToolCall, Step: 1, Body: "log_audit(cluster-main)", Entities: []string{"cluster-main"}},
		{ID: "r_psib", Kind: HGToolReturn, Step: 1, Body: "audit logged", Entities: []string{"cluster-main"}},
		{ID: "c_unpaired", Kind: HGToolCall, Step: 2, Body: "noop()", Entities: []string{"cluster-main"}},
		{ID: "r_unpaired", Kind: HGToolReturn, Step: 2, Body: "noop ok", Entities: []string{"cluster-main"}},
		{ID: "c_pfinal", Kind: HGToolCall, Step: 3, Body: "cutover(shard-7)", Entities: []string{"shard-7"}, ProjectionID: "p-del-pout"},
	} {
		if err := s.PutArtifact(ctx, scope, parentSess, a); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AppendHyperedge(ctx, scope, parentSess, Hyperedge{
		ID:   "hp1",
		Step: 1,
		Vis:  []string{"u_p0"},
		Out:  []string{"c_sub1", "c_psib"},
		FnEdges: []FnEdge{
			{CallID: "c_sub1", ReturnID: "r_sub1"},
			{CallID: "c_psib", ReturnID: "r_psib"},
		},
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendHyperedge(ctx, scope, parentSess, Hyperedge{
		ID:   "hp3",
		Step: 3,
		Vis:  []string{"u_p0", "c_sub1", "r_sub1"},
		Out:  []string{"c_pfinal"},
	}); err != nil {
		t.Fatal(err)
	}

	// Child session: u_c0 -> c_cmid -> r_cmid (shard-7) + c_sub2 -> r_sub2 -> terminal m_cdone.
	for _, a := range []HGArtifact{
		{ID: "u_c0", Kind: HGMessage, Step: 0, Body: "verify shard readiness", Entities: []string{"shard-7"}},
		{ID: "c_cmid", Kind: HGToolCall, Step: 1, Body: "check_quorum(shard-7)", Entities: []string{"shard-7"}},
		{ID: "r_cmid", Kind: HGToolReturn, Step: 1, Body: "child verified quorum=3 on shard-7", Entities: []string{"shard-7"}, ProjectionID: "p-del-cmid"},
		{ID: "c_sub2", Kind: HGToolCall, Step: 2, Body: "invoke_subagent(lag-probe)", Entities: []string{"cluster-main"}},
		{ID: "r_sub2", Kind: HGToolReturn, Step: 2, Body: "lag probe ok", Entities: []string{"cluster-main"}},
		{ID: "m_cdone", Kind: HGMessage, Step: 3, Body: "all shard checks green", Entities: []string{"cluster-main"}},
	} {
		if err := s.PutArtifact(ctx, scope, childSess, a); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AppendHyperedge(ctx, scope, childSess, Hyperedge{
		ID:      "hc1",
		Step:    1,
		Vis:     []string{"u_c0"},
		Out:     []string{"c_cmid"},
		FnEdges: []FnEdge{{CallID: "c_cmid", ReturnID: "r_cmid"}},
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendHyperedge(ctx, scope, childSess, Hyperedge{
		ID:      "hc2",
		Step:    2,
		Vis:     []string{"u_c0", "r_cmid"},
		Out:     []string{"c_sub2"},
		FnEdges: []FnEdge{{CallID: "c_sub2", ReturnID: "r_sub2"}},
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendHyperedge(ctx, scope, childSess, Hyperedge{
		ID:   "hc3",
		Step: 3,
		Vis:  []string{"u_c0", "r_cmid", "r_sub2"},
		Out:  []string{"m_cdone"},
	}); err != nil {
		t.Fatal(err)
	}

	// Grandchild session: u_g0 -> c_graw -> r_graw (shard-7, p-del-graw) -> terminal m_gdone.
	for _, a := range []HGArtifact{
		{ID: "u_g0", Kind: HGMessage, Step: 0, Body: "measure lag on shard-7", Entities: []string{"shard-7"}},
		{ID: "c_graw", Kind: HGToolCall, Step: 1, Body: "probe_lag(shard-7)", Entities: []string{"shard-7"}},
		{ID: "r_graw", Kind: HGToolReturn, Step: 1, Body: "grandchild measured replica_lag=0ms on shard-7", Entities: []string{"shard-7"}, ProjectionID: "p-del-graw"},
		{ID: "m_gdone", Kind: HGMessage, Step: 2, Body: "lag is zero", Entities: []string{"shard-7"}},
	} {
		if err := s.PutArtifact(ctx, scope, grandSess, a); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AppendHyperedge(ctx, scope, grandSess, Hyperedge{
		ID:      "hg1",
		Step:    1,
		Vis:     []string{"u_g0"},
		Out:     []string{"c_graw"},
		FnEdges: []FnEdge{{CallID: "c_graw", ReturnID: "r_graw"}},
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendHyperedge(ctx, scope, grandSess, Hyperedge{
		ID:   "hg2",
		Step: 2,
		Vis:  []string{"u_g0", "r_graw"},
		Out:  []string{"m_gdone"},
	}); err != nil {
		t.Fatal(err)
	}

	// 1. AppendDelegation validation checks:
	for name, bad := range map[string]Delegation{
		"self delegation": {
			ParentSessionID: parentSess, ParentCallID: "c_sub1", ParentReturnID: "r_sub1",
			ChildSessionID: parentSess, ChildTerminalID: "c_pfinal",
		},
		"call not tool_call": {
			ParentSessionID: parentSess, ParentCallID: "u_p0", ParentReturnID: "r_sub1",
			ChildSessionID: childSess, ChildTerminalID: "m_cdone",
		},
		"return not tool_return": {
			ParentSessionID: parentSess, ParentCallID: "c_sub1", ParentReturnID: "u_p0",
			ChildSessionID: childSess, ChildTerminalID: "m_cdone",
		},
		"unpaired fn_edge": {
			ParentSessionID: parentSess, ParentCallID: "c_unpaired", ParentReturnID: "r_unpaired",
			ChildSessionID: childSess, ChildTerminalID: "m_cdone",
		},
		"wrong fn_edge pairing": {
			ParentSessionID: parentSess, ParentCallID: "c_sub1", ParentReturnID: "r_psib",
			ChildSessionID: childSess, ChildTerminalID: "m_cdone",
		},
	} {
		if err := s.AppendDelegation(ctx, scope, bad); err == nil {
			t.Fatalf("AppendDelegation accepted invalid delegation (%s): %+v", name, bad)
		}
	}

	if err := s.AppendDelegation(ctx, scope, Delegation{
		ParentSessionID: parentSess,
		ParentCallID:    "c_sub1",
		ParentReturnID:  "r_sub1",
		ChildSessionID:  childSess,
		ChildTerminalID: "m_cdone",
	}); err != nil {
		t.Fatalf("AppendDelegation(parent->child) failed: %v", err)
	}
	if err := s.AppendDelegation(ctx, scope, Delegation{
		ParentSessionID: childSess,
		ParentCallID:    "c_sub2",
		ParentReturnID:  "r_sub2",
		ChildSessionID:  grandSess,
		ChildTerminalID: "m_gdone",
	}); err != nil {
		t.Fatalf("AppendDelegation(child->grand) failed: %v", err)
	}

	// Verify pm_hg_delegations is immutable (append-only trigger).
	if _, err := s.db.Exec(ctx, `DELETE FROM pm_hg_delegations WHERE scope = $1`, scope); err == nil {
		t.Fatal("pm_hg_delegations allowed DELETE")
	}

	// 2. Parent Vis(m) isolation: single-session Backtrace on parentSess must NEVER leak child or grandchild artifacts.
	parentOnlyBT, err := s.Backtrace(ctx, scope, parentSess, "c_pfinal", 4096)
	if err != nil {
		t.Fatalf("single-session parent Backtrace failed: %v", err)
	}
	for _, a := range parentOnlyBT.Selected {
		if a.ID == "r_cmid" || a.ID == "u_c0" || a.ID == "r_graw" || a.ID == "u_g0" {
			t.Fatalf("intermediate child artifact leaked into parent Backtrace: %+v", parentOnlyBT.Selected)
		}
	}

	// 3. Depth 0 stays in parent; Depth 1 reaches child only; Depth 2 reaches grandchild and ranks shard-7 returns first!
	resD0, err := s.BacktraceHierarchical(ctx, scope, parentSess, "c_pfinal", []string{"shard-7"}, 4096, 0)
	if err != nil {
		t.Fatalf("BacktraceHierarchical(depth=0): %v", err)
	}
	if len(resD0.Children) != 0 {
		t.Fatalf("depth=0 expected 0 children, got %+v", resD0.Children)
	}

	resD1, err := s.BacktraceHierarchical(ctx, scope, parentSess, "c_pfinal", []string{"shard-7"}, 4096, 1)
	if err != nil {
		t.Fatalf("BacktraceHierarchical(depth=1): %v", err)
	}
	if len(resD1.Children) != 1 || resD1.Children[0].ChildSessionID != childSess {
		t.Fatalf("depth=1 expected only childSess, got %+v", resD1.Children)
	}
	for _, a := range resD1.ParentSelected {
		if a.ID == "r_cmid" || a.ID == "r_graw" {
			t.Fatalf("child artifact leaked into ParentSelected: %+v", resD1.ParentSelected)
		}
	}

	resD2, err := s.BacktraceHierarchical(ctx, scope, parentSess, "c_pfinal", []string{"shard-7"}, 4096, 2)
	if err != nil {
		t.Fatalf("BacktraceHierarchical(depth=2): %v", err)
	}
	if len(resD2.Children) != 2 {
		t.Fatalf("depth=2 expected 2 child traces, got %+v", resD2.Children)
	}
	// Top-2 ranked items across the hierarchy must be the two entity-matched tool_returns (r_cmid and r_graw).
	if len(resD2.Selected) < 2 {
		t.Fatalf("depth=2 selected too few items: %+v", resD2.Selected)
	}
	topTwo := map[string]string{
		resD2.Selected[0].Artifact.ID: resD2.Selected[0].SessionID,
		resD2.Selected[1].Artifact.ID: resD2.Selected[1].SessionID,
	}
	if topTwo["r_cmid"] != childSess || topTwo["r_graw"] != grandSess {
		t.Fatalf("expected r_cmid (child) and r_graw (grand) ranked first, got %+v", resD2.Selected[:2])
	}

	// 4. Child Visible_T fail-closed: drifting grandchild or withdrawing child source MUST fail closed with *WithheldError
	// rather than silently returning stale parent conclusions (r_sub1)!
	tamperGrand := append([]byte(nil), bGrandRaw...)
	tamperGrand[0] ^= 1
	if err := s.PutSource(ctx, scope, "src-del-graw", tamperGrand); err != nil {
		t.Fatal(err)
	}
	var we *WithheldError
	if _, err := s.BacktraceHierarchical(ctx, scope, parentSess, "c_pfinal", []string{"shard-7"}, 4096, 2); !errors.As(err, &we) {
		t.Fatalf("drifted grandchild M0 source must fail closed with *WithheldError, got %v", err)
	}
	if err := s.PutSource(ctx, scope, "src-del-graw", bGrandRaw); err != nil {
		t.Fatal(err)
	}

	if err := s.WithdrawSource(ctx, scope, "src-del-cmid"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.BacktraceHierarchical(ctx, scope, parentSess, "c_pfinal", []string{"shard-7"}, 4096, 2); !errors.As(err, &we) || we.Withheld[0].Reason != ReasonWithdrawn {
		t.Fatalf("withdrawn child M0 source must fail closed with *WithheldError(withdrawn), got %v", err)
	}
	if err := s.PutSource(ctx, scope, "src-del-cmid", bChildMid); err != nil {
		t.Fatal(err)
	}

	// 5. Delegation cycle detection (sess-cyc-a -> sess-cyc-b -> sess-cyc-a) fails closed with ErrDelegationCycle.
	for _, sID := range []string{"sess-cyc-a", "sess-cyc-b"} {
		for _, a := range []HGArtifact{
			{ID: "u0", Kind: HGMessage, Step: 0, Body: "start"},
			{ID: "c1", Kind: HGToolCall, Step: 1, Body: "delegate()"},
			{ID: "r1", Kind: HGToolReturn, Step: 1, Body: "delegated"},
			{ID: "m2", Kind: HGMessage, Step: 2, Body: "done"},
		} {
			if err := s.PutArtifact(ctx, scope, sID, a); err != nil {
				t.Fatal(err)
			}
		}
		if err := s.AppendHyperedge(ctx, scope, sID, Hyperedge{
			ID: "h1", Step: 1, Vis: []string{"u0"}, Out: []string{"c1"},
			FnEdges: []FnEdge{{CallID: "c1", ReturnID: "r1"}},
		}); err != nil {
			t.Fatal(err)
		}
		if err := s.AppendHyperedge(ctx, scope, sID, Hyperedge{
			ID: "h2", Step: 2, Vis: []string{"u0", "r1"}, Out: []string{"m2"},
		}); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AppendDelegation(ctx, scope, Delegation{
		ParentSessionID: "sess-cyc-a", ParentCallID: "c1", ParentReturnID: "r1",
		ChildSessionID: "sess-cyc-b", ChildTerminalID: "m2",
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendDelegation(ctx, scope, Delegation{
		ParentSessionID: "sess-cyc-b", ParentCallID: "c1", ParentReturnID: "r1",
		ChildSessionID: "sess-cyc-a", ChildTerminalID: "m2",
	}); err != nil {
		t.Fatal(err)
	}
	for _, depth := range []int{1, 4} {
		if _, err := s.BacktraceHierarchical(ctx, scope, "sess-cyc-a", "m2", nil, 4096, depth); !errors.Is(err, ErrDelegationCycle) {
			t.Fatalf("delegation cycle at depth=%d err = %v, want ErrDelegationCycle", depth, err)
		}
	}
}
