package pgstore

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

func TestIssue46ScalingAndSafetyBenchmarks(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// =========================================================================
	// Benchmark 1: M0 Pre-LIMIT vs Unfiltered vs Post-LIMIT Projection FTS
	// 6,000 projections matching wild coding-agent noise distribution:
	//   - First 1,800 (30%): is_meta = true (harness <SYSTEM_MESSAGE> / skill blocks)
	//   - Next    900 (15%): branch_state = 'inactive' (rewound / abandoned forks)
	//   - Next    600 (10%): source_id = 'live-invoking-session' (self-session)
	//   - Next    600 (10%): drifted source bytes (Visible_T failure)
	//   - Final 2,100 (35%): healthy active historical evidence projections
	// All 6,000 match FTS token "checkpoint_token".
	// =========================================================================
	const totalM0 = 6000
	const pageSize = 20

	cleanSrc := []byte(strings.Repeat("checkpoint_token healthy active historical turn payload\n", 4))
	if err := s.PutSource(ctx, scope, "s-m0-clean", cleanSrc); err != nil {
		t.Fatal(err)
	}
	selfSrc := []byte(strings.Repeat("checkpoint_token live invoking session unverified turn\n", 4))
	if err := s.PutSource(ctx, scope, "s-m0-live-self", selfSrc); err != nil {
		t.Fatal(err)
	}
	driftOrig := []byte(strings.Repeat("checkpoint_token soon to drift turn payload\n", 4))
	if err := s.PutSource(ctx, scope, "s-m0-drifted", driftOrig); err != nil {
		t.Fatal(err)
	}

	// Batch-insert 6,000 projections cleanly via PutProjection to exercise real triggers & tsvector.
	bodyClean := string(cleanSrc[:64])
	bodySelf := string(selfSrc[:64])
	bodyDrift := string(driftOrig[:64])
	for i := 0; i < totalM0; i++ {
		pid := fmt.Sprintf("p-bench46-%05d", i)
		switch {
		case i < 1800:
			if err := s.PutProjection(ctx, scope, Projection{
				ID: pid, Source: "s-m0-clean", Start: 0, End: 64, Body: bodyClean,
				IsMeta: true, BranchState: BranchActive,
			}); err != nil {
				t.Fatal(err)
			}
		case i < 2700:
			if err := s.PutProjection(ctx, scope, Projection{
				ID: pid, Source: "s-m0-clean", Start: 0, End: 64, Body: bodyClean,
				IsMeta: false, BranchState: BranchInactive,
			}); err != nil {
				t.Fatal(err)
			}
		case i < 3300:
			if err := s.PutProjection(ctx, scope, Projection{
				ID: pid, Source: "s-m0-live-self", Start: 0, End: 64, Body: bodySelf,
				IsMeta: false, BranchState: BranchActive,
			}); err != nil {
				t.Fatal(err)
			}
		case i < 3900:
			if err := s.PutProjection(ctx, scope, Projection{
				ID: pid, Source: "s-m0-drifted", Start: 0, End: 64, Body: bodyDrift,
				IsMeta: false, BranchState: BranchActive,
			}); err != nil {
				t.Fatal(err)
			}
		default:
			if err := s.PutProjection(ctx, scope, Projection{
				ID: pid, Source: "s-m0-clean", Start: 0, End: 64, Body: bodyClean,
				IsMeta: false, BranchState: BranchActive,
			}); err != nil {
				t.Fatal(err)
			}
		}
	}
	// Mutate s-m0-drifted so rows [3300, 3900) fail Visible_T.
	driftMut := append([]byte(nil), driftOrig...)
	driftMut[0] ^= 0xff
	if err := s.PutSource(ctx, scope, "s-m0-drifted", driftMut); err != nil {
		t.Fatal(err)
	}

	opts := ProjectionFilterOpts{
		IncludeMeta:     false,
		IncludeInactive: false,
		ExcludeSourceID: "s-m0-live-self",
	}

	// Arm A: Unfiltered SearchProjectionsFTS (no meta/inactive/self-session filter).
	unfilteredPage, err := s.SearchProjectionsFTSWithOpts(ctx, scope, "checkpoint_token", pageSize, "", FilterBeforeLimit, ProjectionFilterOpts{
		IncludeMeta:     true,
		IncludeInactive: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	unfilteredNoiseInTop20 := 0
	for _, h := range unfilteredPage.Hits {
		if h.IsMeta || h.BranchState == BranchInactive || h.SourceID == "s-m0-live-self" {
			unfilteredNoiseInTop20++
		}
	}
	if unfilteredNoiseInTop20 != pageSize {
		t.Fatalf("expected all %d top hits in unfiltered FTS to be meta/inactive/self noise, got %d", pageSize, unfilteredNoiseInTop20)
	}

	// Arm B: Post-LIMIT filtering (FilterAfterLimit) — first LIMIT=20 hits are all is_meta, so page 1 comes back EMPTY!
	postLimitSamples := make([]time.Duration, 20)
	var postPage ProjectionPage
	for r := 0; r < 20; r++ {
		t0 := time.Now()
		p, err := s.SearchProjectionsFTSWithOpts(ctx, scope, "checkpoint_token", pageSize, "", FilterAfterLimit, opts)
		postLimitSamples[r] = time.Since(t0)
		if err != nil {
			t.Fatal(err)
		}
		postPage = p
	}
	if len(postPage.Hits) != 0 {
		t.Fatalf("expected FilterAfterLimit first page to starve to 0 hits behind 3,900 noise/drifted prefix rows, got %d", len(postPage.Hits))
	}

	// Arm C: Pre-LIMIT filtering (FilterBeforeLimit + ProjectionFilterOpts).
	preLimitSamples := make([]time.Duration, 20)
	for r := 0; r < 20; r++ {
		t0 := time.Now()
		p, err := s.SearchProjectionsFTSWithOpts(ctx, scope, "checkpoint_token", pageSize, "", FilterBeforeLimit, opts)
		preLimitSamples[r] = time.Since(t0)
		if err != nil {
			t.Fatal(err)
		}
		if len(p.Hits) != pageSize {
			t.Fatalf("FilterBeforeLimit first page returned %d hits, want full %d", len(p.Hits), pageSize)
		}
	}
	// Walk all pages to exhaustion and verify 2,100/2,100 clean hits, 0 short non-final pages, 0 leaks.
	totalWalked := 0
	pagesWalked := 0
	shortPages := 0
	leaks := 0
	cur := ""
	for {
		p, err := s.SearchProjectionsFTSWithOpts(ctx, scope, "checkpoint_token", pageSize, cur, FilterBeforeLimit, opts)
		if err != nil {
			t.Fatal(err)
		}
		pagesWalked++
		if p.Next != "" && len(p.Hits) < pageSize {
			shortPages++
		}
		for _, h := range p.Hits {
			totalWalked++
			if h.IsMeta || h.BranchState != BranchActive || h.SourceID != "s-m0-clean" {
				leaks++
			}
		}
		if p.Next == "" {
			break
		}
		cur = p.Next
	}
	if totalWalked != 2100 || shortPages != 0 || leaks != 0 {
		t.Fatalf("Pre-LIMIT walk mismatch: total=%d (want 2100) shortPages=%d leaks=%d", totalWalked, shortPages, leaks)
	}

	// =========================================================================
	// Benchmark 2: Hierarchical Subagent Delegation Backtrace (1-hop, 2-hop, 4-hop)
	// Each session level has 3 parallel sibling tool calls + 1 compaction checkpoint;
	// only the leaf subagent holds the root M0-anchored prerequisite `r_leaf_root`.
	// =========================================================================
	buildDelegatedChain := func(prefix string, depth int) (rootSess, terminalOut, leafSourceID, leafPrereqID string) {
		rootSess = fmt.Sprintf("%s_d0", prefix)
		leafSourceID = fmt.Sprintf("s-%s-leaf", prefix)
		leafPrereqID = "r_leaf_prereq"

		for lvl := depth; lvl >= 0; lvl-- {
			sess := fmt.Sprintf("%s_d%d", prefix, lvl)
			if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
				ID: "q_init", Kind: HGMessage, Step: 0, Body: "investigate cluster_shard_9", Entities: []string{"cluster_shard_9"},
			}); err != nil {
				t.Fatal(err)
			}

			var wave1OutRef string
			if lvl == depth {
				// Leaf subagent reads M0-anchored prerequisite + 2 parallel sibling calls, then compacts!
				leafRaw := []byte("LEAF_PREREQ: cluster_shard_9 epoch=42 quorum=healthy")
				leafProj := fmt.Sprintf("p-%s-leaf", prefix)
				if err := s.PutSource(ctx, scope, leafSourceID, leafRaw); err != nil {
					t.Fatal(err)
				}
				if err := s.PutProjection(ctx, scope, Projection{
					ID: leafProj, Source: leafSourceID, End: len(leafRaw), Body: string(leafRaw),
				}); err != nil {
					t.Fatal(err)
				}
				if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
					ID: "c_leaf", Kind: HGToolCall, Step: 1, Body: "read_quorum cluster_shard_9", Entities: []string{"cluster_shard_9"},
				}); err != nil {
					t.Fatal(err)
				}
				if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
					ID: leafPrereqID, Kind: HGToolReturn, Step: 1, Body: string(leafRaw), Entities: []string{"cluster_shard_9"}, ProjectionID: leafProj,
				}); err != nil {
					t.Fatal(err)
				}
				// Two parallel sibling calls in Out(h1)
				for sib := 1; sib <= 2; sib++ {
					sc := fmt.Sprintf("c_sib_%d", sib)
					sr := fmt.Sprintf("r_sib_%d", sib)
					if err := s.PutArtifact(ctx, scope, sess, HGArtifact{ID: sc, Kind: HGToolCall, Step: 1, Body: "noise", Entities: []string{"cluster_shard_9"}}); err != nil {
						t.Fatal(err)
					}
					if err := s.PutArtifact(ctx, scope, sess, HGArtifact{ID: sr, Kind: HGToolReturn, Step: 1, Body: "sibling_noise", Entities: []string{"cluster_shard_9"}}); err != nil {
						t.Fatal(err)
					}
				}
				if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
					ID:   "h_w1",
					Step: 1,
					Vis:  []string{"q_init"},
					Out:  []string{"c_leaf", "c_sib_1", "c_sib_2"},
					FnEdges: []FnEdge{
						{CallID: "c_leaf", ReturnID: leafPrereqID},
						{CallID: "c_sib_1", ReturnID: "r_sib_1"},
						{CallID: "c_sib_2", ReturnID: "r_sib_2"},
					},
				}); err != nil {
					t.Fatal(err)
				}
				wave1OutRef = leafPrereqID
			} else {
				// Parent level invokes delegated child subagent + 2 parallel sibling tool calls.
				if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
					ID: "c_deleg", Kind: HGToolCall, Step: 1, Body: "invoke_subagent cluster_shard_9", Entities: []string{"cluster_shard_9"},
				}); err != nil {
					t.Fatal(err)
				}
				if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
					ID: "r_deleg", Kind: HGToolReturn, Step: 1, Body: "subagent summary ok", Entities: []string{"cluster_shard_9"},
				}); err != nil {
					t.Fatal(err)
				}
				for sib := 1; sib <= 2; sib++ {
					sc := fmt.Sprintf("c_psib_%d", sib)
					sr := fmt.Sprintf("r_psib_%d", sib)
					if err := s.PutArtifact(ctx, scope, sess, HGArtifact{ID: sc, Kind: HGToolCall, Step: 1, Body: "parent_sib", Entities: []string{"cluster_shard_9"}}); err != nil {
						t.Fatal(err)
					}
					if err := s.PutArtifact(ctx, scope, sess, HGArtifact{ID: sr, Kind: HGToolReturn, Step: 1, Body: "parent_sibling_noise", Entities: []string{"cluster_shard_9"}}); err != nil {
						t.Fatal(err)
					}
				}
				if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
					ID:   "h_deleg",
					Step: 1,
					Vis:  []string{"q_init"},
					Out:  []string{"c_deleg", "c_psib_1", "c_psib_2"},
					FnEdges: []FnEdge{
						{CallID: "c_deleg", ReturnID: "r_deleg"},
						{CallID: "c_psib_1", ReturnID: "r_psib_1"},
						{CallID: "c_psib_2", ReturnID: "r_psib_2"},
					},
				}); err != nil {
					t.Fatal(err)
				}
				childSess := fmt.Sprintf("%s_d%d", prefix, lvl+1)
				if err := s.AppendDelegation(ctx, scope, Delegation{
					ParentSessionID: sess,
					ParentCallID:    "c_deleg",
					ParentReturnID:  "r_deleg",
					ChildSessionID:  childSess,
					ChildTerminalID: "m_term",
				}); err != nil {
					t.Fatal(err)
				}
				wave1OutRef = "r_deleg"
			}

			// Compaction checkpoint before terminal conclusion at every level!
			cpBody := fmt.Sprintf("compacted summary at level %d", lvl)
			sumH := sha256.Sum256([]byte(cpBody))
			covH := sha256.Sum256([]byte(fmt.Sprintf("cov_%s_%d", prefix, lvl)))
			if err := s.PutArtifact(ctx, scope, sess, HGArtifact{ID: "cp_1", Kind: HGCheckpoint, Step: 2, Body: cpBody}); err != nil {
				t.Fatal(err)
			}
			if err := s.AppendCheckpoint(ctx, scope, sess, Checkpoint{
				ID:                  "ckpt_1",
				Revision:            1,
				SummaryArtifactID:   "cp_1",
				SummarySHA256:       sumH[:],
				CoveredSubgraphHash: covH[:],
				LastMessageRef:      wave1OutRef,
				FrontierRefs:        []string{"q_init"},
			}); err != nil {
				t.Fatal(err)
			}
			// Also add an inactive rewound branch at step 3 to verify 0 inactive leakage!
			if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
				ID: "m_rewound_bad", Kind: HGMessage, Step: 3, Body: "rewound wrong shard epoch=99", Entities: []string{"cluster_shard_9"},
			}); err != nil {
				t.Fatal(err)
			}
			if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
				ID: "h_rewound", Step: 3, Vis: []string{"cp_1"}, Out: []string{"m_rewound_bad"}, BranchState: BranchInactive,
			}); err != nil {
				t.Fatal(err)
			}

			// Terminal active output + parallel sibling call
			if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
				ID: "m_term", Kind: HGMessage, Step: 4, Body: "conclude cluster_shard_9", Entities: []string{"cluster_shard_9"},
			}); err != nil {
				t.Fatal(err)
			}
			if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
				ID: "c_term_sib", Kind: HGToolCall, Step: 4, Body: "log_telemetry", Entities: []string{"cluster_shard_9"},
			}); err != nil {
				t.Fatal(err)
			}
			if err := s.PutArtifact(ctx, scope, sess, HGArtifact{
				ID: "r_term_sib", Kind: HGToolReturn, Step: 4, Body: "term_sibling_noise", Entities: []string{"cluster_shard_9"},
			}); err != nil {
				t.Fatal(err)
			}
			if err := s.AppendHyperedge(ctx, scope, sess, Hyperedge{
				ID:      "h_term",
				Step:    4,
				Vis:     []string{"cp_1"},
				Out:     []string{"m_term", "c_term_sib"},
				FnEdges: []FnEdge{{CallID: "c_term_sib", ReturnID: "r_term_sib"}},
			}); err != nil {
				t.Fatal(err)
			}
		}
		return rootSess, "m_term", leafSourceID, leafPrereqID
	}

	for _, hops := range []int{1, 2, 4} {
		prefix := fmt.Sprintf("hier_%dhop", hops)
		rootSess, termOut, leafSrc, leafPrereq := buildDelegatedChain(prefix, hops)

		// Flat single-session Backtrace misses the delegated leaf prerequisite 100% of the time.
		flatRes, err := s.Backtrace(ctx, scope, rootSess, termOut, 16384)
		if err != nil {
			t.Fatal(err)
		}
		for _, a := range flatRes.Selected {
			if a.ID == leafPrereq {
				t.Fatalf("flat single-session Backtrace unexpectedly saw child %s", leafPrereq)
			}
		}

		// Hierarchical Backtrace across hops + compaction checkpoints.
		samples := make([]time.Duration, 25)
		var hRes HierarchicalBacktraceResult
		for r := 0; r < 25; r++ {
			t0 := time.Now()
			res, err := s.BacktraceHierarchical(ctx, scope, rootSess, termOut, []string{"cluster_shard_9"}, 16384, hops+1)
			samples[r] = time.Since(t0)
			if err != nil {
				t.Fatalf("BacktraceHierarchical(%d-hop): %v", hops, err)
			}
			hRes = res
		}
		foundLeaf := false
		for _, sa := range hRes.Selected {
			if sa.Artifact.ID == leafPrereq {
				foundLeaf = true
			}
			if strings.Contains(sa.Artifact.ID, "term_sib") || strings.Contains(sa.Artifact.ID, "rewound") {
				t.Fatalf("%d-hop BacktraceHierarchical leaked sibling or inactive artifact %+v", hops, sa)
			}
		}
		if !foundLeaf {
			t.Fatalf("%d-hop BacktraceHierarchical failed to recover leaf prerequisite %s", hops, leafPrereq)
		}

		t.Logf("BENCHMARK_ISSUE46 BacktraceHierarchical (%d-hop + %d compactions): P50 %.2f ms / P95 %.2f ms | flat_leaf_recall=0/1 -> hier_leaf_recall=1/1 | selected=%d | 0 sibling/inactive leaks",
			hops, hops+1, percentileMS(samples, 0.50), percentileMS(samples, 0.95), len(hRes.Selected))

		// On the 4-hop chain, drift the depth-4 leaf M0 source by 1 byte and verify fail-closed withholding!
		if hops == 4 {
			if err := s.PutSource(ctx, scope, leafSrc, []byte("TAMPERED_LEAF_SOURCE")); err != nil {
				t.Fatal(err)
			}
			var we *WithheldError
			if _, err := s.BacktraceHierarchical(ctx, scope, rootSess, termOut, []string{"cluster_shard_9"}, 16384, 5); !errors.As(err, &we) {
				t.Fatalf("4-hop BacktraceHierarchical failed to withhold after depth-4 leaf source drift: got %v", err)
			}
		}
	}

	// =========================================================================
	// Benchmark 3: Least-Privilege Closure-Gated SQL (ExecReadOnlyClosureSQL)
	// 300 D-layer documents: 240 healthy + 30 directly drifted + 30 1-hop dependents (60 in W^up_T).
	// =========================================================================
	healthySQLSrc := []byte("closure_sql_metric region=us-east status=healthy")
	if err := s.PutSource(ctx, scope, "s-csql-ok", healthySQLSrc); err != nil {
		t.Fatal(err)
	}
	badSQLSrc := []byte("closure_sql_metric region=eu-west status=stale")
	if err := s.PutSource(ctx, scope, "s-csql-bad", badSQLSrc); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{
		ID: "p-csql-ok", Source: "s-csql-ok", End: len(healthySQLSrc), Body: string(healthySQLSrc),
	}); err != nil {
		t.Fatal(err)
	}
	indepSQLSrc := []byte("closure_sql_metric region=ap-northeast status=healthy_indep")
	if err := s.PutSource(ctx, scope, "s-csql-indep", indepSQLSrc); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{
		ID: "p-csql-indep", Source: "s-csql-indep", End: len(indepSQLSrc), Body: string(indepSQLSrc),
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{
		ID: "p-csql-bad", Source: "s-csql-bad", End: len(badSQLSrc), Body: string(badSQLSrc),
	}); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < 240; i++ {
		doc := fmt.Sprintf("csql_ok_%03d", i)
		if _, err := s.CommitEntries(ctx, scope, doc, []EntrySpec{
			{EID: "e1", Body: "metric_bucket_alpha=1", Manifest: []string{"p-csql-indep"}},
		}, nil); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < 30; i++ {
		baseDoc := fmt.Sprintf("csql_bad_base_%03d", i)
		depDoc := fmt.Sprintf("csql_bad_dep_%03d", i)
		if _, err := s.CommitEntries(ctx, scope, baseDoc, []EntrySpec{
			{EID: "e1", Body: "metric_bucket_alpha=1", Manifest: []string{"p-csql-bad"}},
		}, nil); err != nil {
			t.Fatal(err)
		}
		// Dependent cites healthy projection p-csql-ok directly, so row-level SQL leaks it,
		// whereas closure-gated v_active_d withholds it via requires -> baseDoc!
		if _, err := s.CommitEntries(ctx, scope, depDoc, []EntrySpec{
			{EID: "e1", Body: "metric_bucket_alpha=1", Manifest: []string{"p-csql-ok"}},
		}, []Link{
			{Src: "e1", Kind: Requires, Dst: Anchor{Doc: baseDoc, Revision: 1, EID: "e1"}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	// Drift s-csql-bad so all 30 base + 30 transitive dependent entries enter W^up_T.
	if err := s.PutSource(ctx, scope, "s-csql-bad", []byte("DRIFTED_BYTES")); err != nil {
		t.Fatal(err)
	}

	query := `SELECT count(*) AS "update", replace(min(body), 'alpha', 'verified') AS sample_label
		FROM v_active_d WHERE body LIKE 'metric_bucket_alpha%'`
	sqlSamples := make([]time.Duration, 20)
	var rows []map[string]any
	for r := 0; r < 20; r++ {
		t0 := time.Now()
		res, err := s.ExecReadOnlyClosureSQL(ctx, scope, query)
		sqlSamples[r] = time.Since(t0)
		if err != nil {
			t.Fatalf("ExecReadOnlyClosureSQL: %v", err)
		}
		rows = res
	}
	if len(rows) != 1 || rows[0]["update"] != int64(240) || rows[0]["sample_label"] != "metric_bucket_verified=1" {
		t.Fatalf("ExecReadOnlyClosureSQL unexpected result (expected 240 healthy, 0/60 W^up_T leaks): %+v", rows)
	}

	// p-csql-ok is cited by faulted dependents csql_bad_dep_*, so W^*_T withholds it from v_visible_m0 (count == 0)!
	sharedCheck, err := s.ExecReadOnlyClosureSQL(ctx, scope, `SELECT count(*) AS cnt FROM v_visible_m0 WHERE projection_id = 'p-csql-ok'`)
	if err != nil || len(sharedCheck) != 1 || sharedCheck[0]["cnt"] != int64(0) {
		t.Fatalf("expected W^*_T-backed p-csql-ok to be withheld from v_visible_m0, got %+v err=%v", sharedCheck, err)
	}

	joinQuery := `SELECT count(*) AS "update"
		FROM v_active_d AS d
		INNER JOIN v_visible_m0 AS m ON m.projection_id = 'p-csql-indep'
		WHERE d.body LIKE 'metric_bucket_alpha%'`
	joinSamples := make([]time.Duration, 20)
	var joinRows []map[string]any
	for r := 0; r < 20; r++ {
		t0 := time.Now()
		res, err := s.ExecReadOnlyClosureSQL(ctx, scope, joinQuery)
		joinSamples[r] = time.Since(t0)
		if err != nil {
			t.Fatalf("ExecReadOnlyClosureSQL(join): %v", err)
		}
		joinRows = res
	}
	if len(joinRows) != 1 || joinRows[0]["update"] != int64(240) {
		t.Fatalf("ExecReadOnlyClosureSQL(join) unexpected result: %+v", joinRows)
	}

	t.Logf("BENCHMARK_ISSUE46 M0 Pre-LIMIT Gating (6,000 projs: 30%% meta, 15%% inactive, 10%% self, 10%% drifted, 35%% active): Unfiltered top-20 noise=%d/20 | Post-LIMIT page1=%d/20 (P50 %.2f ms) | Pre-LIMIT page1=%d/20 (P50 %.2f ms / P95 %.2f ms) | Exhaustive walk=%d/2100 across %d pages, 0 leaks, 0 short pages",
		unfilteredNoiseInTop20, len(postPage.Hits), percentileMS(postLimitSamples, 0.50),
		pageSize, percentileMS(preLimitSamples, 0.50), percentileMS(preLimitSamples, 0.95),
		totalWalked, pagesWalked)
	t.Logf("BENCHMARK_ISSUE46 ExecReadOnlyClosureSQL (300 D-docs [60 in W^up_T] + 6,002 M0-projs, SET LOCAL ROLE smash_closure_reader): D-only P50 %.2f ms / P95 %.2f ms | D+M0-JOIN P50 %.2f ms / P95 %.2f ms | count=%v (0/60 W^up_T leaks, replace() + quoted alias OK)",
		percentileMS(sqlSamples, 0.50), percentileMS(sqlSamples, 0.95),
		percentileMS(joinSamples, 0.50), percentileMS(joinSamples, 0.95),
		rows[0]["update"])
}
