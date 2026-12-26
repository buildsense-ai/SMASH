package pgstore

import (
	"context"
	"crypto/sha256"
	"errors"
	"reflect"
	"testing"
)

func putAnchoredArtifact(t *testing.T, s *Store, session, srcID, projID string, art HGArtifact) []byte {
	t.Helper()
	ctx := context.Background()
	raw := []byte(art.Body)
	if srcID != "" && projID != "" {
		if err := s.PutSource(ctx, scope, srcID, raw); err != nil {
			t.Fatal(err)
		}
		if err := s.PutProjection(ctx, scope, Projection{
			ID:     projID,
			Source: srcID,
			End:    len(raw),
			Body:   art.Body,
		}); err != nil {
			t.Fatal(err)
		}
		art.ProjectionID = projID
	}
	if err := s.PutArtifact(ctx, scope, session, art); err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestContrastBacktraceRecoversPreCompactionDistinctionAndIsolatesSiblings(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)
	sess := "sess-contrast-ops"

	// Shared task prompt + failed branch observation (WAL frozen).
	putAnchoredArtifact(t, s, sess, "s-q", "p-q", HGArtifact{
		ID: "q_task", Kind: HGMessage, Step: 1, Body: "restore inventory-db-us", Entities: []string{"inventory-db-us"},
	})
	putAnchoredArtifact(t, s, sess, "s-wal-frozen", "p-wal-frozen", HGArtifact{
		ID: "r_wal_frozen", Kind: HGToolReturn, Step: 2, Body: "WAL archiving: frozen", Entities: []string{"inventory-db-us"},
	})
	putAnchoredArtifact(t, s, sess, "", "", HGArtifact{
		ID: "c_restore_fail", Kind: HGToolCall, Step: 3, Body: "restore_snapshot snap-1029 (failed)", Entities: []string{"inventory-db-us"},
	})
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h_fail",
		Step: 3,
		Vis:  []string{"q_task", "r_wal_frozen"},
		Out:  []string{"c_restore_fail"},
	}); err != nil {
		t.Fatal(err)
	}

	// Tainted distractor observation backed by p-tainted, whose D-layer prerequisite drifted (in W↑).
	putAnchoredArtifact(t, s, sess, "s-tainted", "p-tainted", HGArtifact{
		ID: "r_tainted", Kind: HGToolReturn, Step: 4, Body: "stale bypassed check", Entities: []string{"inventory-db-us"},
	})
	badPrereq := doc(t, s, "d_prereq_bad", []string{"prereq"}, nil)
	if _, err := s.CommitEntries(ctx, scope, "d_tainted_rule", []EntrySpec{
		{EID: "rule", Body: "rule depending on drifted prereq", Manifest: []string{"p-tainted"}},
	}, []Link{
		{Src: "rule", Kind: Requires, Dst: at("d_prereq_bad", "prereq")},
	}); err != nil {
		t.Fatal(err)
	}
	drift(t, s, "d_prereq_bad", badPrereq)

	// Pre-compaction healthy precondition (WAL active) produced by an earlier check hyperedge.
	putAnchoredArtifact(t, s, sess, "", "", HGArtifact{
		ID: "c_check_wal", Kind: HGToolCall, Step: 5, Body: "check_wal inventory-db-us", Entities: []string{"inventory-db-us"},
	})
	putAnchoredArtifact(t, s, sess, "s-wal-active", "p-wal-active", HGArtifact{
		ID: "r_wal_active", Kind: HGToolReturn, Step: 6, Body: "WAL archiving: active (lag 12ms)", Entities: []string{"inventory-db-us"},
	})
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "h_pre_check",
		Step:    5,
		Vis:     []string{"q_task", "r_tainted"},
		Out:     []string{"c_check_wal"},
		FnEdges: []FnEdge{{CallID: "c_check_wal", ReturnID: "r_wal_active"}},
	}); err != nil {
		t.Fatal(err)
	}

	// Context compaction summarizes steps 1..6, omitting WAL details in prose while linking frontier_refs.
	cpBody := "Compacted summary: inspected inventory-db-us."
	cpSum := sha256.Sum256([]byte(cpBody))
	covSum := sha256.Sum256([]byte("subgraph-1..6"))
	putAnchoredArtifact(t, s, sess, "", "", HGArtifact{
		ID: "cp_1", Kind: HGCheckpoint, Step: 7, Body: cpBody,
	})
	if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
		ID:                  "ckpt_meta_1",
		Revision:            1,
		SummaryArtifactID:   "cp_1",
		SummarySHA256:       cpSum[:],
		CoveredSubgraphHash: covSum[:],
		LastMessageRef:      "r_wal_active",
		FrontierRefs:        []string{"q_task"},
	}); err != nil {
		t.Fatal(err)
	}

	// Post-compaction succeeded restore co-emits a parallel sibling tool call (c_sib -> r_sib) that must be isolated.
	putAnchoredArtifact(t, s, sess, "", "", HGArtifact{
		ID: "c_restore_ok", Kind: HGToolCall, Step: 8, Body: "restore_snapshot snap-1029 (ok)", Entities: []string{"inventory-db-us"},
	})
	putAnchoredArtifact(t, s, sess, "", "", HGArtifact{
		ID: "c_notify_sib", Kind: HGToolCall, Step: 8, Body: "post_slack_notice", Entities: []string{"inventory-db-us"},
	})
	putAnchoredArtifact(t, s, sess, "s-sib", "p-sib", HGArtifact{
		ID: "r_notify_sib", Kind: HGToolReturn, Step: 9, Body: "slack 200 ok", Entities: []string{"inventory-db-us"},
	})
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "h_ok",
		Step:    8,
		Vis:     []string{"cp_1"},
		Out:     []string{"c_restore_ok", "c_notify_sib"},
		FnEdges: []FnEdge{{CallID: "c_notify_sib", ReturnID: "r_notify_sib"}},
	}); err != nil {
		t.Fatal(err)
	}

	diff, err := s.ContrastBacktrace(ctx, scope, sess, "c_restore_ok", "c_restore_fail", 4096)
	if err != nil {
		t.Fatalf("ContrastBacktrace failed: %v", err)
	}

	idsOf := func(arts []HGArtifact) []string {
		out := make([]string, 0, len(arts))
		for _, a := range arts {
			out = append(out, a.ID)
		}
		return out
	}

	if got, want := idsOf(diff.OnlyInSucceeded), []string{"r_wal_active"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("OnlyInSucceeded = %v, want %v (must cross checkpoint, isolate sibling r_notify_sib, and drop W↑-tainted r_tainted)", got, want)
	}
	if got, want := idsOf(diff.OnlyInFailed), []string{"r_wal_frozen"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("OnlyInFailed = %v, want %v", got, want)
	}
	if got, want := idsOf(diff.Shared), []string{"q_task"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Shared = %v, want %v", got, want)
	}
	if wantProj := []string{"p-q", "p-wal-active", "p-wal-frozen"}; !reflect.DeepEqual(diff.UnionProjections, wantProj) {
		t.Fatalf("UnionProjections = %v, want %v", diff.UnionProjections, wantProj)
	}
}

func TestCompactSupplementChainCollapsesToO1FrontierAndPreservesCascadeWithholding(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	doc(t, s, "d_prereq", []string{"prereq"}, nil)
	doc(t, s, "d_root", []string{"root"}, []Link{
		{Src: "root", Kind: Requires, Dst: at("d_prereq", "prereq")},
	})
	doc(t, s, "d_sup1", []string{"s1"}, []Link{
		{Src: "s1", Kind: Supplements, Dst: at("d_root", "root")},
	})
	bodySup2 := doc(t, s, "d_sup2", []string{"s2"}, []Link{
		{Src: "s2", Kind: Supplements, Dst: at("d_root", "root")},
	})
	doc(t, s, "d_sup3", []string{"s3"}, []Link{
		{Src: "s3", Kind: Supplements, Dst: at("d_sup2", "s2")},
	})

	// Before compaction: ReadClosureFrontier on d_root@1#root stages all 5 nodes (root + prereq + 3 supplements).
	before, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("d_root", "root")}, DefaultBudgets())
	if err != nil {
		t.Fatalf("ReadClosureFrontier(before): %v", err)
	}
	if len(before.Nodes) != 5 {
		t.Fatalf("len(before.Nodes) = %d, want 5", len(before.Nodes))
	}

	// 1. Below threshold (3 supplements <= MaxSupplements=5): must not compact.
	noop, err := s.CompactSupplementChain(ctx, scope, SupplementChainCompaction{
		Target:         at("d_root", "root"),
		CompactedDoc:   "d_compacted",
		CompactedEID:   "merged_policy",
		CompactedBody:  "Compacted deploy policy with all 3 supplement qualifiers.",
		MaxSupplements: 5,
		MaxTotalBytes:  4096,
	})
	if err != nil {
		t.Fatalf("CompactSupplementChain(noop): %v", err)
	}
	if noop.Compacted {
		t.Fatalf("expected Compacted=false below threshold")
	}

	// 2. Above threshold (3 supplements > MaxSupplements=2): compacts into d_compacted@1#merged_policy.
	res, err := s.CompactSupplementChain(ctx, scope, SupplementChainCompaction{
		Target:         at("d_root", "root"),
		CompactedDoc:   "d_compacted",
		CompactedEID:   "merged_policy",
		CompactedBody:  "Compacted deploy policy with all 3 supplement qualifiers.",
		MaxSupplements: 2,
		MaxTotalBytes:  4096,
	})
	if err != nil {
		t.Fatalf("CompactSupplementChain(active): %v", err)
	}
	if !res.Compacted || res.Revision != 1 || len(res.FoldedAnchors) != 4 || len(res.UnionProjections) != 4 {
		t.Fatalf("unexpected compaction result: %+v", res)
	}

	// ReadClosureFrontier seeded on ANY folded node (d_root@1#root or d_sup3@1#s3) now collapses to 2 nodes:
	// [d_compacted@1#merged_policy, d_prereq@1#prereq]!
	for _, seed := range []Anchor{at("d_root", "root"), at("d_sup3", "s3"), res.CompactedAnchor} {
		after, err := s.ReadClosureFrontier(ctx, scope, []Anchor{seed}, DefaultBudgets())
		if err != nil {
			t.Fatalf("ReadClosureFrontier(%s after compaction): %v", seed, err)
		}
		var got []Anchor
		for _, n := range after.Nodes {
			got = append(got, n.Anchor)
		}
		want := []Anchor{res.CompactedAnchor, at("d_prereq", "prereq")}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("ReadClosureFrontier(%s) nodes = %+v, want %+v", seed, got, want)
		}
	}

	// 3. Provenance invariant: drift ONE middle folded supplement's backing source (d_sup2).
	// Because d_compacted@1#merged_policy carries the exact union manifest [p-d_root-0, p-d_sup1-0, p-d_sup2-0, p-d_sup3-0],
	// ReadClosureFrontier, ReadEntryClosure, and cross-track GateEntryAware MUST all fail closed!
	drift(t, s, "d_sup2", bodySup2)

	var we *WithheldError
	if _, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("d_root", "root")}, DefaultBudgets()); !errors.As(err, &we) {
		t.Fatalf("ReadClosureFrontier must fail closed with WithheldError after constituent supplement drift, got %v", err)
	}
	if _, err := s.ReadEntryClosure(ctx, scope, []Anchor{res.CompactedAnchor}, DefaultBudgets()); !errors.As(err, &we) {
		t.Fatalf("ReadEntryClosure must fail closed with WithheldError after constituent supplement drift, got %v", err)
	}
	mask, err := s.Gate(ctx, scope, []Candidate{{Projection: "p-d_root-0"}}, GateEntryAware, DefaultGateLimits())
	if err != nil {
		t.Fatalf("GateEntryAware: %v", err)
	}
	if !reflect.DeepEqual(mask, []bool{false}) {
		t.Fatalf("GateEntryAware mask = %v, want [false] (constituent projection must be gated by W↑ after supplement drift)", mask)
	}

	// 4. Pre-compaction drift guard: attempting another compaction on the now-drifted cluster must fail closed without writing.
	if _, err := s.CompactSupplementChain(ctx, scope, SupplementChainCompaction{
		Target:         at("d_root", "root"),
		CompactedDoc:   "d_never_written",
		CompactedEID:   "merged_v2",
		CompactedBody:  "Should never commit",
		MaxSupplements: 1,
	}); !errors.As(err, &we) {
		t.Fatalf("expected WithheldError when compacting already-drifted cluster, got %v", err)
	}
}

func TestCompactSupplementChainInPlacePreservesUnrelatedCoTenantEntries(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	putProj := func(name string) []byte {
		raw := []byte(`{"src":"` + name + `"}`)
		if err := s.PutSource(ctx, scope, "s-"+name, raw); err != nil {
			t.Fatal(err)
		}
		if err := s.PutProjection(ctx, scope, Projection{ID: "p-" + name, Source: "s-" + name, End: len(raw), Body: string(raw)}); err != nil {
			t.Fatal(err)
		}
		return raw
	}
	putProj("root")
	putProj("keep")
	putProj("s1")
	rawS2 := putProj("s2")

	// Same daily document holds both "root" (to be compacted in-place) and unrelated "keep".
	if _, err := s.CommitEntries(ctx, scope, "diary_day1", []EntrySpec{
		{EID: "root", Body: "base rule", Manifest: []string{"p-root"}},
		{EID: "keep", Body: "unrelated healthy sibling", Manifest: []string{"p-keep"}},
	}, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := s.CommitEntries(ctx, scope, "diary_day2", []EntrySpec{
		{EID: "s1", Body: "supplement 1", Manifest: []string{"p-s1"}},
	}, []Link{{Src: "s1", Kind: Supplements, Dst: Anchor{Doc: "diary_day1", Revision: 1, EID: "root"}}}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.CommitEntries(ctx, scope, "diary_day3", []EntrySpec{
		{EID: "s2", Body: "supplement 2", Manifest: []string{"p-s2"}},
	}, []Link{{Src: "s2", Kind: Supplements, Dst: Anchor{Doc: "diary_day1", Revision: 1, EID: "root"}}}); err != nil {
		t.Fatal(err)
	}

	// Compact in-place into diary_day1 (producing revision 2).
	res, err := s.CompactSupplementChain(ctx, scope, SupplementChainCompaction{
		Target:         Anchor{Doc: "diary_day1", Revision: 1, EID: "root"},
		CompactedDoc:   "diary_day1",
		CompactedEID:   "root_merged",
		CompactedBody:  "base rule + s1 + s2",
		MaxSupplements: 1,
	})
	if err != nil {
		t.Fatalf("in-place CompactSupplementChain failed: %v", err)
	}
	if !res.Compacted || res.Revision != 2 {
		t.Fatalf("expected revision 2 in-place compaction, got %+v", res)
	}

	// Before drift, ReadClosureFrontier on historical diary_day1@1#root resolves directly to diary_day1@2#root_merged.
	fr, err := s.ReadClosureFrontier(ctx, scope, []Anchor{{Doc: "diary_day1", Revision: 1, EID: "root"}}, DefaultBudgets())
	if err != nil || len(fr.Nodes) != 1 || fr.Nodes[0].Anchor != res.CompactedAnchor {
		t.Fatalf("in-place frontier resolution = %+v, err=%v; want [%s]", fr.Nodes, err, res.CompactedAnchor)
	}

	// Unrelated co-tenant entry "keep" must survive active in diary_day1@2 and remain readable even after s2 drifts!
	tampered := append([]byte(nil), rawS2...)
	tampered[len(tampered)-2] ^= 1
	if err := s.PutSource(ctx, scope, "s-s2", tampered); err != nil {
		t.Fatal(err)
	}

	keepClosure, err := s.ReadEntryClosure(ctx, scope, []Anchor{{Doc: "diary_day1", Revision: 2, EID: "keep"}}, DefaultBudgets())
	if err != nil || len(keepClosure.Nodes) != 1 || keepClosure.Nodes[0].Anchor.EID != "keep" {
		t.Fatalf("unrelated co-tenant entry 'keep' broken by in-place compaction: closure=%+v err=%v", keepClosure, err)
	}
	var we *WithheldError
	if _, err := s.ReadEntryClosure(ctx, scope, []Anchor{res.CompactedAnchor}, DefaultBudgets()); !errors.As(err, &we) {
		t.Fatalf("compacted entry must still fail closed on s2 drift, got %v", err)
	}
}
