package pgstore

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"
)

func percentileMS(samples []time.Duration, pct float64) float64 {
	if len(samples) == 0 {
		return 0
	}
	cp := append([]time.Duration(nil), samples...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	idx := int(float64(len(cp)-1) * pct)
	return float64(cp[idx].Microseconds()) / 1000.0
}

func build128SupplementFixture(tb testing.TB, s *Store) (rawMid []byte) {
	tb.Helper()
	ctx := context.Background()

	put := func(docName, eid, body string, links []Link) []byte {
		raw := []byte(body)
		srcID := "s-" + docName
		projID := "p-" + docName
		if err := s.PutSource(ctx, scope, srcID, raw); err != nil {
			tb.Fatal(err)
		}
		if err := s.PutProjection(ctx, scope, Projection{
			ID:     projID,
			Source: srcID,
			End:    len(raw),
			Body:   body,
		}); err != nil {
			tb.Fatal(err)
		}
		if _, err := s.CommitEntries(ctx, scope, docName, []EntrySpec{
			{EID: eid, Body: body, Manifest: []string{projID}},
		}, links); err != nil {
			tb.Fatal(err)
		}
		return raw
	}

	put("bench_prereq", "prereq", "Prerequisite: cluster replication health verified.", nil)
	put("bench_root", "root", "Base operational policy for inventory-db-us.", []Link{
		{Src: "root", Kind: Requires, Dst: Anchor{Doc: "bench_prereq", Revision: 1, EID: "prereq"}},
	})

	prevDoc, prevEID := "bench_root", "root"
	for i := 1; i <= 128; i++ {
		dName := fmt.Sprintf("bench_sup_%03d", i)
		eName := fmt.Sprintf("s%03d", i)
		body := fmt.Sprintf("Supplement #%03d: condition_slot_%03d == healthy (%s)", i, i, strings.Repeat("x", 80))
		target := Anchor{Doc: "bench_root", Revision: 1, EID: "root"}
		if i%4 == 0 {
			// Mix multi-hop supplement chains with star-shaped supplements.
			target = Anchor{Doc: prevDoc, Revision: 1, EID: prevEID}
		}
		raw := put(dName, eName, body, []Link{
			{Src: eName, Kind: Supplements, Dst: target},
		})
		if i == 64 {
			rawMid = raw
		}
		prevDoc, prevEID = dName, eName
	}
	return rawMid
}

func build4CheckpointContrastFixture(tb testing.TB, s *Store, sess string) {
	tb.Helper()
	ctx := context.Background()

	putArt := func(srcID, projID string, a HGArtifact) {
		if srcID != "" && projID != "" {
			raw := []byte(a.Body)
			if err := s.PutSource(ctx, scope, srcID, raw); err != nil {
				tb.Fatal(err)
			}
			if err := s.PutProjection(ctx, scope, Projection{
				ID:     projID,
				Source: srcID,
				End:    len(raw),
				Body:   a.Body,
			}); err != nil {
				tb.Fatal(err)
			}
			a.ProjectionID = projID
		}
		if err := s.PutArtifact(ctx, scope, sess, a); err != nil {
			tb.Fatal(err)
		}
	}

	putArt("s-cb-q", "p-cb-q", HGArtifact{
		ID: "q0", Kind: HGMessage, Step: 0, Body: "restore inventory-db-us safely", Entities: []string{"inventory-db-us"},
	})
	putArt("s-cb-pos0", "p-cb-pos0", HGArtifact{
		ID: "r_pos_precond", Kind: HGToolReturn, Step: 1, Body: "WAL archiving: active; standby synced", Entities: []string{"inventory-db-us"},
	})
	putArt("s-cb-neg0", "p-cb-neg0", HGArtifact{
		ID: "r_neg_hazard", Kind: HGToolReturn, Step: 2, Body: "WAL archiving: frozen; lag 9400ms", Entities: []string{"inventory-db-us"},
	})

	// Failed attempt sees q0 + r_neg_hazard directly.
	putArt("", "", HGArtifact{
		ID: "c_fail_terminal", Kind: HGToolCall, Step: 3, Body: "restore_snapshot snap-1029 (aborted)", Entities: []string{"inventory-db-us"},
	})
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:   "h_neg_0",
		Step: 3,
		Vis:  []string{"q0", "r_neg_hazard"},
		Out:  []string{"c_fail_terminal"},
	}); err != nil {
		tb.Fatal(err)
	}

	// Succeeded lineage passes through 4 chained SHA-256 compaction checkpoints with parallel siblings at each wave.
	prevRef := "r_pos_precond"
	step := 4
	for w := 1; w <= 4; w++ {
		callID := fmt.Sprintf("c_wave_%d", w)
		retID := fmt.Sprintf("r_wave_%d", w)
		sibCall := fmt.Sprintf("c_sib_%d", w)
		sibRet := fmt.Sprintf("r_sib_%d", w)
		putArt("", "", HGArtifact{ID: callID, Kind: HGToolCall, Step: step, Body: "verify_wave", Entities: []string{"inventory-db-us"}})
		putArt(fmt.Sprintf("s-cb-w%d", w), fmt.Sprintf("p-cb-w%d", w), HGArtifact{
			ID: retID, Kind: HGToolReturn, Step: step + 1, Body: fmt.Sprintf("wave_%d_check_ok", w), Entities: []string{"inventory-db-us"},
		})
		putArt("", "", HGArtifact{ID: sibCall, Kind: HGToolCall, Step: step, Body: "parallel_telemetry", Entities: []string{"inventory-db-us"}})
		putArt(fmt.Sprintf("s-cb-sib%d", w), fmt.Sprintf("p-cb-sib%d", w), HGArtifact{
			ID: sibRet, Kind: HGToolReturn, Step: step + 1, Body: "sibling_noise", Entities: []string{"inventory-db-us"},
		})
		vis := []string{prevRef}
		if w == 1 {
			vis = []string{"q0", prevRef}
		}
		if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
			ID:   fmt.Sprintf("h_wave_%d", w),
			Step: step,
			Vis:  vis,
			Out:  []string{callID, sibCall},
			FnEdges: []FnEdge{
				{CallID: callID, ReturnID: retID},
				{CallID: sibCall, ReturnID: sibRet},
			},
		}); err != nil {
			tb.Fatal(err)
		}

		cpID := fmt.Sprintf("cp_wave_%d", w)
		cpBody := fmt.Sprintf("Compacted checkpoint #%d summary", w)
		sumH := sha256.Sum256([]byte(cpBody))
		covH := sha256.Sum256([]byte(fmt.Sprintf("cov_%d", w)))
		putArt("", "", HGArtifact{ID: cpID, Kind: HGCheckpoint, Step: step + 2, Body: cpBody})
		if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
			ID:                  fmt.Sprintf("ckpt_rec_%d", w),
			Revision:            1,
			SummaryArtifactID:   cpID,
			SummarySHA256:       sumH[:],
			CoveredSubgraphHash: covH[:],
			LastMessageRef:      retID,
			FrontierRefs:        []string{"q0"},
		}); err != nil {
			tb.Fatal(err)
		}
		prevRef = cpID
		step += 3
	}

	putArt("", "", HGArtifact{
		ID: "c_ok_terminal", Kind: HGToolCall, Step: step, Body: "restore_snapshot snap-1029 (committed)", Entities: []string{"inventory-db-us"},
	})
	putArt("", "", HGArtifact{
		ID: "c_ok_final_sib", Kind: HGToolCall, Step: step, Body: "emit_audit_ping", Entities: []string{"inventory-db-us"},
	})
	putArt("s-cb-fsib", "p-cb-fsib", HGArtifact{
		ID: "r_ok_final_sib", Kind: HGToolReturn, Step: step + 1, Body: "final_sibling_noise", Entities: []string{"inventory-db-us"},
	})
	if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
		ID:      "h_ok_terminal",
		Step:    step,
		Vis:     []string{prevRef},
		Out:     []string{"c_ok_terminal", "c_ok_final_sib"},
		FnEdges: []FnEdge{{CallID: "c_ok_final_sib", ReturnID: "r_ok_final_sib"}},
	}); err != nil {
		tb.Fatal(err)
	}
}

func TestDiscriminativeScalingAndSafetyMetrics(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// Part A: 128-supplement chain before vs. after CompactSupplementChain.
	rawMid := build128SupplementFixture(t, s)
	budgets := DefaultBudgets()
	seed := Anchor{Doc: "bench_root", Revision: 1, EID: "root"}

	const timedRuns = 25
	beforeSamples := make([]time.Duration, timedRuns)
	var beforeClosure Closure
	for i := 0; i < timedRuns; i++ {
		t0 := time.Now()
		c, err := s.ReadClosureFrontier(ctx, scope, []Anchor{seed}, budgets)
		beforeSamples[i] = time.Since(t0)
		if err != nil {
			t.Fatalf("ReadClosureFrontier(before): %v", err)
		}
		beforeClosure = c
	}
	if len(beforeClosure.Nodes) != 130 {
		t.Fatalf("before nodes = %d, want 130", len(beforeClosure.Nodes))
	}
	beforeBytes := 0
	for _, n := range beforeClosure.Nodes {
		beforeBytes += len(n.Body)
	}

	tCompact0 := time.Now()
	compRes, err := s.CompactSupplementChain(ctx, scope, SupplementChainCompaction{
		Target:         seed,
		CompactedDoc:   "bench_compacted",
		CompactedEID:   "policy_frontier",
		CompactedBody:  "Consolidated inventory-db-us policy across 128 verified supplement conditions.",
		MaxSupplements: 4,
	})
	compactMS := float64(time.Since(tCompact0).Microseconds()) / 1000.0
	if err != nil || !compRes.Compacted || len(compRes.UnionProjections) != 129 {
		t.Fatalf("CompactSupplementChain128: res=%+v err=%v", compRes, err)
	}

	afterSamples := make([]time.Duration, timedRuns)
	var afterClosure Closure
	for i := 0; i < timedRuns; i++ {
		t0 := time.Now()
		c, err := s.ReadClosureFrontier(ctx, scope, []Anchor{seed}, budgets)
		afterSamples[i] = time.Since(t0)
		if err != nil {
			t.Fatalf("ReadClosureFrontier(after): %v", err)
		}
		afterClosure = c
	}
	if len(afterClosure.Nodes) != 2 {
		t.Fatalf("after nodes = %d, want 2 (compacted frontier + prereq)", len(afterClosure.Nodes))
	}
	afterBytes := 0
	for _, n := range afterClosure.Nodes {
		afterBytes += len(n.Body)
	}

	// Drift middle supplement #64 and verify 0 provenance leaks across all read/gate paths.
	tampered := append([]byte(nil), rawMid...)
	tampered[len(tampered)-2] ^= 1
	if err := s.PutSource(ctx, scope, "s-bench_sup_064", tampered); err != nil {
		t.Fatal(err)
	}
	var we *WithheldError
	if _, err := s.ReadClosureFrontier(ctx, scope, []Anchor{seed}, budgets); !errors.As(err, &we) {
		t.Fatalf("expected WithheldError on ReadClosureFrontier after supplement #64 drift, got %v", err)
	}
	if _, err := s.ReadEntryClosure(ctx, scope, []Anchor{compRes.CompactedAnchor}, budgets); !errors.As(err, &we) {
		t.Fatalf("expected WithheldError on ReadEntryClosure after supplement #64 drift, got %v", err)
	}
	mask, err := s.Gate(ctx, scope, []Candidate{{Projection: "p-bench_root"}, {Projection: "p-bench_sup_001"}}, GateEntryAware, DefaultGateLimits())
	if err != nil || !reflect.DeepEqual(mask, []bool{false, false}) {
		t.Fatalf("GateEntryAware mask = %v, err=%v; want [false false]", mask, err)
	}

	// Part B: 4-checkpoint ContrastBacktrace latency and sibling isolation.
	sess := "sess-bench-4cp"
	build4CheckpointContrastFixture(t, s, sess)
	cbSamples := make([]time.Duration, timedRuns)
	var diff ContrastResult
	for i := 0; i < timedRuns; i++ {
		t0 := time.Now()
		d, err := s.ContrastBacktrace(ctx, scope, sess, "c_ok_terminal", "c_fail_terminal", 4096)
		cbSamples[i] = time.Since(t0)
		if err != nil {
			t.Fatalf("ContrastBacktrace: %v", err)
		}
		diff = d
	}
	foundPrecond := false
	for _, a := range diff.OnlyInSucceeded {
		if a.ID == "r_pos_precond" {
			foundPrecond = true
		}
		if strings.Contains(a.ID, "sib") {
			t.Fatalf("parallel sibling %s leaked into OnlyInSucceeded", a.ID)
		}
	}
	if !foundPrecond || len(diff.OnlyInFailed) != 1 || diff.OnlyInFailed[0].ID != "r_neg_hazard" {
		t.Fatalf("unexpected 4-checkpoint contrast diff: %+v", diff)
	}

	t.Logf("BENCHMARK_SUMMARY 128-supplements: nodes %d -> %d | body_bytes %d -> %d (%.1fx reduction) | ReadClosureFrontier P50 %.2f ms -> %.2f ms (P95 %.2f ms -> %.2f ms) | CompactSupplementChain %.2f ms | 0/2 cross-track leaks",
		len(beforeClosure.Nodes), len(afterClosure.Nodes),
		beforeBytes, afterBytes, float64(beforeBytes)/float64(afterBytes),
		percentileMS(beforeSamples, 0.50), percentileMS(afterSamples, 0.50),
		percentileMS(beforeSamples, 0.95), percentileMS(afterSamples, 0.95),
		compactMS)
	t.Logf("BENCHMARK_SUMMARY 4-checkpoint ContrastBacktrace: P50 %.2f ms / P95 %.2f ms | OnlyInSucceeded=%d OnlyInFailed=%d Shared=%d | 0 sibling leaks",
		percentileMS(cbSamples, 0.50), percentileMS(cbSamples, 0.95),
		len(diff.OnlyInSucceeded), len(diff.OnlyInFailed), len(diff.Shared))
}
