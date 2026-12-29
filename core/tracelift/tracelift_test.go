package tracelift_test

import (
	"bytes"
	"crypto/sha256"
	"strings"
	"testing"
	"time"

	"github.com/buildsense-ai/pledge-mem/core/knowledge"
	"github.com/buildsense-ai/pledge-mem/core/tracelift"
)

func TestATIFLift_ProvenanceHyperedgesDelegationsAndCompaction(t *testing.T) {
	raw := []byte(`{
  "schema_version": "ATIF-v1.8",
  "session_id": "atif_sess_46",
  "agent": {
    "name": "harbor-coder",
    "version": "1.8.0",
    "model_name": "gemini-2.5-pro"
  },
  "steps": [
    {
      "step_id": 1,
      "source": "system",
      "message": "System preamble: strict deterministic mode."
    },
    {
      "step_id": 2,
      "source": "user",
      "message": "Audit auth.yaml and cache.yaml, plus delegate sub-check."
    },
    {
      "step_id": 3,
      "source": "agent",
      "message": "Inspecting both configs and spawning subagent in parallel.",
      "tool_calls": [
        {
          "tool_call_id": "call_auth_1",
          "function_name": "read_file",
          "arguments": {"path": "auth.yaml"}
        },
        {
          "tool_call_id": "call_cache_2",
          "function_name": "read_file",
          "arguments": {"path": "cache.yaml"}
        },
        {
          "tool_call_id": "call_sub_3",
          "function_name": "delegate_task",
          "arguments": {"target": "tls_audit"}
        }
      ],
      "observation": {
        "results": [
          {
            "source_call_id": "call_auth_1",
            "content": "jwt_issuer: smash-prod-v4\ntoken_clock_skew_sec: 45"
          },
          {
            "source_call_id": "call_cache_2",
            "content": "redis_cluster: cache-east-9\nmax_ttl_sec: 900"
          },
          {
            "source_call_id": "call_sub_3",
            "content": "subagent completed tls check",
            "subagent_trajectory_ref": [
              {
                "session_id": "child_sess_tls_99",
                "trajectory_path": "subagents/child_sess_tls_99.atif.json"
              }
            ]
          }
        ]
      }
    },
    {
      "step_id": 4,
      "source": "user",
      "message": "hemeral debug ping",
      "extra": {
        "is_meta": true
      }
    },
    {
      "step_id": 5,
      "source": "agent",
      "message": "Wave-1 audit gathered issuer and cache parameters."
    },
    {
      "step_id": 6,
      "source": "system",
      "message": "Compacted summary: Wave-1 inspected auth and cache configs.",
      "extra": {
        "compaction_summary": true,
        "last_step_id": 5,
        "frontier_step_ids": [5]
      }
    },
    {
      "step_id": 7,
      "source": "user",
      "message": "Now configure verifier skew using token_clock_skew_sec from earlier."
    },
    {
      "step_id": 8,
      "source": "agent",
      "message": "Applying verifier skew and logging telemetry.",
      "tool_calls": [
        {
          "tool_call_id": "call_apply_8a",
          "function_name": "write_config",
          "arguments": {"skew_sec": 45}
        },
        {
          "tool_call_id": "call_log_8b",
          "function_name": "emit_metric",
          "arguments": {"note": "token_clock_skew_sec=45"}
        }
      ],
      "observation": {
        "results": [
          {
            "source_call_id": "call_apply_8a",
            "content": "applied skew_sec=45"
          },
          {
            "source_call_id": "call_log_8b",
            "content": "metric logged token_clock_skew_sec=45"
          }
        ]
      }
    }
  ]
}`)

	traj, err := tracelift.LiftATIF("atif_sess_46", raw)
	if err != nil {
		t.Fatalf("LiftATIF failed: %v", err)
	}

	if len(traj.Projections) != 8 {
		t.Fatalf("expected 8 step projections, got %d", len(traj.Projections))
	}

	// 1. Verify exact byte-span provenance [ByteStart, ByteEnd) on unmodified raw.
	if err := tracelift.VerifyProjections(raw, traj.Projections); err != nil {
		t.Fatalf("VerifyProjections failed on unmodified raw: %v", err)
	}
	for i, p := range traj.Projections {
		if p.ByteStart < 0 || p.ByteEnd <= p.ByteStart || p.ByteEnd > len(raw) {
			t.Fatalf("proj[%d] invalid bounds [%d, %d) for len %d", i, p.ByteStart, p.ByteEnd, len(raw))
		}
		slice := raw[p.ByteStart:p.ByteEnd]
		if slice[0] != '{' || slice[len(slice)-1] != '}' {
			t.Fatalf("proj[%d] span does not bound exact JSON step object: %q", i, string(slice))
		}
		sum := sha256.Sum256(slice)
		if sum != p.SHA256 {
			t.Fatalf("proj[%d] sha256 mismatch", i)
		}
		if len(p.SHA256Hex()) != 64 {
			t.Fatalf("proj[%d] expected 64-char hex digest, got %q", i, p.SHA256Hex())
		}
		if p.BranchState != tracelift.BranchActive {
			t.Fatalf("proj[%d] expected active branch state, got %q", i, p.BranchState)
		}
	}
	if !traj.Projections[0].IsMeta {
		t.Fatalf("step 1 (source=system) must be IsMeta=true")
	}
	if !traj.Projections[3].IsMeta {
		t.Fatalf("step 4 (extra.is_meta=true) must be IsMeta=true")
	}
	if traj.Projections[1].IsMeta || traj.Projections[2].IsMeta {
		t.Fatalf("steps 2 and 3 must be non-meta organic projections")
	}

	// 2. Verify multi-way hyperedges and sibling isolation.
	if len(traj.Hyperedges) != 3 {
		t.Fatalf("expected 3 agent hyperedges (steps 3, 5, 8), got %d", len(traj.Hyperedges))
	}
	artByID := make(map[string]tracelift.LiftedArtifact, len(traj.Artifacts))
	for _, a := range traj.Artifacts {
		artByID[a.ArtifactID] = a
	}

	h3 := traj.Hyperedges[0]
	// Step 3 Out(m) must have 1 agent message + 3 parallel tool_calls = 4 outputs.
	if len(h3.Out) != 4 {
		t.Fatalf("step 3 Out(m) expected 4 artifacts (1 msg + 3 tool_calls), got %d: %v", len(h3.Out), h3.Out)
	}
	outSet3 := map[string]bool{}
	for _, oid := range h3.Out {
		outSet3[oid] = true
	}
	// Vis(step 3) must contain ONLY step 2 user message (not step 1 system meta, not step 3 outputs, not step 3 tool_returns).
	if len(h3.Vis) != 1 {
		t.Fatalf("step 3 Vis(m) expected 1 artifact (step 2 user message), got %d: %v", len(h3.Vis), h3.Vis)
	}
	for _, vid := range h3.Vis {
		if outSet3[vid] {
			t.Fatalf("step 3 Vis(m) must never contain its own Out(m) artifact %s", vid)
		}
		if artByID[vid].Kind == tracelift.ArtifactToolReturn {
			t.Fatalf("step 3 Vis(m) must never contain parallel tool_return %s", vid)
		}
	}

	// Step 5 Vis(m) must include step 2 user msg + step 3 Out(m) (4) + step 3 tool_returns (3) = 8, excluding step 4 meta!
	h5 := traj.Hyperedges[1]
	if len(h5.Vis) != 8 {
		t.Fatalf("step 5 Vis(m) expected 8 artifacts (excluding step 4 meta), got %d: %v", len(h5.Vis), h5.Vis)
	}
	for _, vid := range h5.Vis {
		if artByID[vid].IsMeta {
			t.Fatalf("step 5 Vis(m) leaked IsMeta artifact %s", vid)
		}
	}

	// 3. Verify FnEdges and subagent Delegations.
	if len(traj.FnEdges) != 5 {
		t.Fatalf("expected 5 FnEdges (3 in step 3 + 2 in step 8), got %d", len(traj.FnEdges))
	}
	if len(traj.Delegations) != 1 {
		t.Fatalf("expected 1 Delegation, got %d", len(traj.Delegations))
	}
	del := traj.Delegations[0]
	if del.ParentCallID != "call_sub_3" || del.ChildSessionID != "child_sess_tls_99" || del.TrajectoryPath != "subagents/child_sess_tls_99.atif.json" {
		t.Fatalf("unexpected delegation record: %+v", del)
	}
	if del.ParentReturnID == "" || artByID[del.ParentReturnID].Kind != tracelift.ArtifactToolReturn {
		t.Fatalf("delegation ParentReturnID %q did not bind to tool_return artifact", del.ParentReturnID)
	}

	// 4. Verify organic compaction checkpoint and post-compaction window compaction.
	if len(traj.Checkpoints) != 1 {
		t.Fatalf("expected 1 LiftedCheckpoint, got %d", len(traj.Checkpoints))
	}
	cp := traj.Checkpoints[0]
	if cp.SummaryArtifactID == "" || len(cp.FrontierRefs) == 0 || cp.LastMessageRef == "" {
		t.Fatalf("incomplete checkpoint: %+v", cp)
	}
	if cp.SummarySHA256 != traj.Projections[5].SHA256 {
		t.Fatalf("checkpoint SummarySHA256 must match compaction step projection SHA256")
	}

	// Step 8 is post-compaction: Vis(step 8) must ONLY see [compaction_summary_6, user_msg_7]!
	h8 := traj.Hyperedges[2]
	if len(h8.Vis) != 2 {
		t.Fatalf("post-compaction step 8 Vis(m') expected 2 items [summary_6, user_7], got %d: %v", len(h8.Vis), h8.Vis)
	}
	if h8.Vis[0] != cp.SummaryArtifactID {
		t.Fatalf("post-compaction Vis[0] expected summary %s, got %s", cp.SummaryArtifactID, h8.Vis[0])
	}

	// 5. Backtrace from call_apply_8a for "token_clock_skew_sec" must cross Checkpoint.FrontierRefs
	// to recover Wave-1 call_auth_1's tool_return while EXCLUDING sibling call_cache_2's tool_return
	// AND EXCLUDING Wave-2 parallel sibling call_log_8b / its tool_return (even though both mention token_clock_skew_sec!).
	var callApplyID string
	for _, oid := range h8.Out {
		if artByID[oid].ToolCallID == "call_apply_8a" {
			callApplyID = oid
			break
		}
	}
	if callApplyID == "" {
		t.Fatalf("failed to locate call_apply_8a in step 8 Out")
	}

	prereqs, err := traj.Backtrace(raw, callApplyID, []string{"token_clock_skew_sec"})
	if err != nil {
		t.Fatalf("Backtrace failed: %v", err)
	}
	var foundWave1AuthReturn bool
	for _, a := range prereqs {
		if a.ToolCallID == "call_auth_1" && a.Kind == tracelift.ArtifactToolReturn {
			foundWave1AuthReturn = true
		}
		if a.ToolCallID == "call_cache_2" {
			t.Fatalf("Backtrace leaked unrelated Wave-1 parallel sibling call_cache_2: %+v", a)
		}
		if a.ToolCallID == "call_log_8b" {
			t.Fatalf("Backtrace leaked Wave-2 co-emitted parallel sibling call_log_8b: %+v", a)
		}
	}
	if !foundWave1AuthReturn {
		t.Fatalf("Backtrace did not recover pre-compaction Wave-1 tool_return for call_auth_1; got %+v", prereqs)
	}
}

func TestByteDriftAndToReadTurnsFailClosed(t *testing.T) {
	raw := []byte(`{
  "schema_version": "ATIF-v1.6",
  "session_id": "drift_sess",
  "steps": [
    {"step_id": 1, "source": "system", "message": "sys prompt"},
    {"step_id": 2, "source": "user", "message": "allow_admin=false"},
    {"step_id": 3, "source": "agent", "message": "Confirmed allow_admin=false."}
  ]
}`)
	traj, err := tracelift.LiftATIF("drift_sess", raw)
	if err != nil {
		t.Fatalf("LiftATIF failed: %v", err)
	}

	// Unmodified turns convert cleanly (system meta excluded by default).
	cleanTurns := tracelift.ToReadTurns(raw, traj.Projections, tracelift.ReadTurnOpts{})
	if len(cleanTurns) != 2 {
		t.Fatalf("expected 2 non-meta active ReadTurns, got %d", len(cleanTurns))
	}
	cleanReceipt, err := knowledge.PageTurns(cleanTurns, 4096, "")
	if err != nil {
		t.Fatalf("PageTurns failed: %v", err)
	}
	if err := knowledge.VerifyReadReceipt(cleanReceipt); err != nil {
		t.Fatalf("VerifyReadReceipt failed: %v", err)
	}
	if cleanReceipt.DeliveredCount != 2 || len(cleanReceipt.WithheldTurns) != 0 {
		t.Fatalf("expected 2 delivered and 0 withheld on unmodified raw, got %+v", cleanReceipt)
	}

	// Mutate exactly 1 byte inside step 2 ("allow_admin=false" -> "allow_admin=true ").
	mutated := bytes.Clone(raw)
	idx := bytes.Index(mutated, []byte("false"))
	if idx < 0 {
		t.Fatalf("target substring not found")
	}
	mutated[idx] = 'F' // 1-byte mutation!

	if err := tracelift.VerifyProjections(mutated, traj.Projections); err == nil {
		t.Fatalf("expected VerifyProjections to fail closed on 1-byte mutation")
	}

	// Backtrace must fail closed on 1-byte mutation.
	lastOut := traj.Hyperedges[0].Out[0]
	if _, err := traj.Backtrace(mutated, lastOut, nil); err == nil {
		t.Fatalf("expected Backtrace to fail closed on 1-byte mutation")
	}

	// Truncated raw must also fail closed.
	if err := tracelift.VerifyProjections(raw[:len(raw)-10], traj.Projections); err == nil {
		t.Fatalf("expected VerifyProjections to fail closed on truncated raw")
	}

	// ToReadTurns on mutated raw must mark step 2 as Withheld=true so PageTurns emits ReadWithheldPolicy with 0 leaked bytes!
	driftedTurns := tracelift.ToReadTurns(mutated, traj.Projections, tracelift.ReadTurnOpts{})
	if len(driftedTurns) != 2 {
		t.Fatalf("expected 2 ReadTurns, got %d", len(driftedTurns))
	}
	if !driftedTurns[0].Withheld || len(driftedTurns[0].Body) != 0 {
		t.Fatalf("expected mutated turn 0 to be Withheld=true with empty Body, got %+v", driftedTurns[0])
	}
	if driftedTurns[1].Withheld {
		t.Fatalf("expected untouched turn 1 to remain disclosable")
	}

	receipt, err := knowledge.PageTurns(driftedTurns, 4096, "")
	if err != nil {
		t.Fatalf("PageTurns failed on drifted turns: %v", err)
	}
	if err := knowledge.VerifyReadReceipt(receipt); err != nil {
		t.Fatalf("VerifyReadReceipt failed on drifted receipt: %v", err)
	}
	if len(receipt.WithheldTurns) != 1 ||
		receipt.WithheldTurns[0].Reason != knowledge.ReadWithheldPolicy ||
		receipt.WithheldTurns[0].Bytes != 0 {
		t.Fatalf("expected 1 ReadWithheldPolicy turn with 0 leaked bytes, got %+v", receipt.WithheldTurns)
	}
	rendered := knowledge.RenderReadPage(receipt)
	if strings.Contains(rendered, "allow_admin=F") {
		t.Fatalf("RenderReadPage leaked mutated bytes: %s", rendered)
	}
}

func TestOrganicTreeJSONL_RewindCompactionBacktraceAndContrasts(t *testing.T) {
	lines := []string{
		// Session header
		`{"id":"sess_hdr","type":"session","session_id":"tree_sess_46"}`,
		// Root user prompt
		`{"id":"u1","parent_id":null,"type":"message","role":"user","content":[{"type":"text","text":"Fix timeout in worker pool and check queue limits."}]}`,
		// Wave-1 active assistant turn with 2 parallel toolCalls (linear parent fallback when parent_id omitted!)
		`{"id":"a1","type":"message","role":"assistant","content":[{"type":"thinking","thinking":"Read pool.go and queue.go in parallel"},{"type":"text","text":"Reading pool and queue files."},{"type":"toolCall","id":"tc_pool","name":"read_file","arguments":{"path":"pool.go"}},{"type":"toolCall","id":"tc_queue","name":"read_file","arguments":{"path":"queue.go"}}]}`,
		`{"id":"tr_pool","parent_id":"a1","type":"message","role":"toolResult","tool_call_id":"tc_pool","content":[{"type":"text","text":"const DefaultDrainDeadlineMs = 7500"}]}`,
		`{"id":"tr_queue","parent_id":"tr_pool","type":"message","role":"toolResult","tool_call_id":"tc_queue","content":[{"type":"text","text":"const MaxPendingJobs = 4096"}]}`,
		// Meta diagnostic line on active chain
		`{"id":"meta_hook","parent_id":"tr_queue","type":"custom_message","is_meta":true,"content":"hook: lint clean"}`,

		// --- REWOUND / ABANDONED FORK 1 (diverges from parent_id = "tr_queue") ---
		`{"id":"u2_bad","parent_id":"tr_queue","type":"message","role":"user","content":[{"type":"text","text":"Just disable deadline completely."}]}`,
		`{"id":"a2_bad","parent_id":"u2_bad","type":"message","role":"assistant","content":[{"type":"toolCall","id":"tc_bad_patch","name":"apply_patch","arguments":{"deadline":0}}]}`,
		`{"id":"tr_bad_patch","parent_id":"a2_bad","type":"message","role":"toolResult","tool_call_id":"tc_bad_patch","content":[{"type":"text","text":"FAIL: DefaultDrainDeadlineMs cannot be zero (secret_rewound_marker)"}]}`,
		`{"id":"a3_bad","parent_id":"tr_bad_patch","type":"message","role":"assistant","content":[{"type":"text","text":"Patch failed due to zero deadline."}]}`,

		// --- ACTIVE BRANCH RESUMES FROM parent_id = "tr_queue" (Rewind!) ---
		`{"id":"u2_good","parent_id":"tr_queue","type":"message","role":"user","content":[{"type":"text","text":"Keep positive deadline and double DefaultDrainDeadlineMs."}]}`,
		`{"id":"a2_good","parent_id":"u2_good","type":"message","role":"assistant","content":[{"type":"toolCall","id":"tc_good_check","name":"run_test","arguments":{"target":"pool"}}]}`,
		`{"id":"tr_good_check","parent_id":"a2_good","type":"message","role":"toolResult","tool_call_id":"tc_good_check","content":[{"type":"text","text":"PASS: pool baseline ready"}]}`,
		`{"id":"a3_good","parent_id":"tr_good_check","type":"message","role":"assistant","content":[{"type":"text","text":"Baseline verified; ready to update deadline."}]}`,

		// --- ORGANIC COMPACTION on active branch ---
		// Keeps from u2_good onward; compacts u1..tr_queue behind frontier_ids: ["tr_queue"].
		`{"id":"comp_1","parent_id":"a3_good","type":"compaction","summary":"Inspected pool.go and queue.go in Wave 1.","first_kept_id":"u2_good","frontier_ids":["tr_queue"],"tokens_before":18400}`,

		// Post-compaction turn on active branch
		`{"id":"u4","parent_id":"comp_1","type":"message","role":"user","content":[{"type":"text","text":"Write updated DefaultDrainDeadlineMs config now."}]}`,
		`{"id":"a4","parent_id":"u4","type":"message","role":"assistant","content":[{"type":"toolCall","id":"tc_write_4a","name":"write_file","arguments":{"deadline_ms":15000}},{"type":"toolCall","id":"tc_audit_4b","name":"audit_log","arguments":{"key":"DefaultDrainDeadlineMs"}}]}`,
		`{"id":"tr_write_4a","parent_id":"a4","type":"message","role":"toolResult","tool_call_id":"tc_write_4a","content":[{"type":"text","text":"wrote 15000ms"}]}`,
		`{"id":"tr_audit_4b","parent_id":"tr_write_4a","type":"message","role":"toolResult","tool_call_id":"tc_audit_4b","content":[{"type":"text","text":"logged DefaultDrainDeadlineMs"}}]}`,

		// Trailing abandoned fork after a4 that is NOT the explicit leaf_id!
		`{"id":"u5_abandoned","parent_id":"u4","type":"message","role":"user","content":[{"type":"text","text":"Wait scratch that"}]}`,
		`{"id":"a5_abandoned","parent_id":"u5_abandoned","type":"message","role":"assistant","content":[{"type":"text","text":"Aborted."}]}`,

		// Explicit footer pinning active head leaf to tr_audit_4b!
		`{"id":"sess_ftr","type":"session","leaf_id":"tr_audit_4b"}`,
	}
	// Fix minor typo in tr_audit_4b JSON line above before joining:
	lines[18] = `{"id":"tr_audit_4b","parent_id":"tr_write_4a","type":"message","role":"toolResult","tool_call_id":"tc_audit_4b","content":[{"type":"text","text":"logged DefaultDrainDeadlineMs"}]}`

	raw := []byte(strings.Join(lines, "\n") + "\n")

	traj, err := tracelift.LiftOrganicTreeJSONL("tree_sess_46", raw)
	if err != nil {
		t.Fatalf("LiftOrganicTreeJSONL failed: %v", err)
	}

	// 1. Every line projection must hash-match unmodified raw[ByteStart:ByteEnd].
	if err := tracelift.VerifyProjections(raw, traj.Projections); err != nil {
		t.Fatalf("VerifyProjections failed: %v", err)
	}
	if len(traj.Projections) != len(lines) {
		t.Fatalf("expected %d line projections, got %d", len(lines), len(traj.Projections))
	}

	// 2. Check BranchState partitioning (active vs inactive rewound branches).
	branchByEvent := map[string]string{}
	for _, a := range traj.Artifacts {
		if a.EventID != "" {
			branchByEvent[a.EventID] = a.BranchState
		}
	}
	for _, activeID := range []string{"u1", "a1", "tr_pool", "tr_queue", "u2_good", "a2_good", "tr_good_check", "a3_good", "comp_1", "u4", "a4", "tr_write_4a", "tr_audit_4b"} {
		if branchByEvent[activeID] != tracelift.BranchActive {
			t.Fatalf("expected event %s to be active, got %q", activeID, branchByEvent[activeID])
		}
	}
	for _, inactiveID := range []string{"u2_bad", "a2_bad", "tr_bad_patch", "a3_bad", "u5_abandoned", "a5_abandoned"} {
		if branchByEvent[inactiveID] != tracelift.BranchInactive {
			t.Fatalf("expected rewound event %s to be inactive, got %q", inactiveID, branchByEvent[inactiveID])
		}
	}

	// 3. Check post-compaction hyperedge Vis(a4): must start at [comp_1 summary, first_kept_id (u2_good)..u4],
	// NOT directly containing Wave-1 u1 / tr_pool / tr_queue and NOT containing inactive rewound nodes!
	artByID := make(map[string]tracelift.LiftedArtifact, len(traj.Artifacts))
	for _, a := range traj.Artifacts {
		artByID[a.ArtifactID] = a
	}
	var hA4 *tracelift.LiftedHyperedge
	var hA2Bad *tracelift.LiftedHyperedge
	for i := range traj.Hyperedges {
		switch traj.Hyperedges[i].CallEventID {
		case "a4":
			hA4 = &traj.Hyperedges[i]
		case "a2_bad":
			hA2Bad = &traj.Hyperedges[i]
		}
	}
	if hA4 == nil || hA4.BranchState != tracelift.BranchActive {
		t.Fatalf("expected active hyperedge for a4, got %+v", hA4)
	}
	if hA2Bad == nil || hA2Bad.BranchState != tracelift.BranchInactive {
		t.Fatalf("expected inactive hyperedge for rewound a2_bad, got %+v", hA2Bad)
	}
	// Inactive hyperedge a2_bad must inherit pre-fork Vis prefix (u1, a1, tr_pool, tr_queue) + u2_bad!
	var sawPreForkPoolInRewound bool
	for _, vid := range hA2Bad.Vis {
		if artByID[vid].EventID == "tr_pool" {
			sawPreForkPoolInRewound = true
		}
	}
	if !sawPreForkPoolInRewound {
		t.Fatalf("inactive hyperedge a2_bad failed to inherit pre-fork visible prefix")
	}

	if len(traj.Checkpoints) != 1 {
		t.Fatalf("expected 1 compaction checkpoint, got %d", len(traj.Checkpoints))
	}
	cp := traj.Checkpoints[0]
	if len(hA4.Vis) == 0 || hA4.Vis[0] != cp.SummaryArtifactID {
		t.Fatalf("expected post-compaction Vis(a4)[0] == summary %s, got %v", cp.SummaryArtifactID, hA4.Vis)
	}
	for _, vid := range hA4.Vis {
		ev := artByID[vid].EventID
		if ev == "u1" || ev == "tr_pool" || ev == "tr_queue" {
			t.Fatalf("pre-compaction event %s should not remain directly in post-compaction Vis(a4)", ev)
		}
		if artByID[vid].BranchState != tracelift.BranchActive {
			t.Fatalf("inactive artifact %s leaked into active Vis(a4)", vid)
		}
	}

	// 4. Backtrace from tc_write_4a for "DefaultDrainDeadlineMs":
	// Must recover Wave-1 active tr_pool across comp_1 FrontierRefs, while:
	// - EXCLUDING Wave-1 sibling tr_queue ("MaxPendingJobs")
	// - EXCLUDING Wave-2 co-emitted sibling tc_audit_4b / tr_audit_4b (even though both mention DefaultDrainDeadlineMs!)
	// - EXCLUDING inactive rewound tr_bad_patch (even though it ALSO mentions DefaultDrainDeadlineMs!)
	var writeCallArtID string
	for _, oid := range hA4.Out {
		if artByID[oid].ToolCallID == "tc_write_4a" {
			writeCallArtID = oid
			break
		}
	}
	if writeCallArtID == "" {
		t.Fatalf("failed to find tc_write_4a in Out(a4)")
	}

	bt, err := traj.Backtrace(raw, writeCallArtID, []string{"DefaultDrainDeadlineMs"})
	if err != nil {
		t.Fatalf("Backtrace failed: %v", err)
	}
	var gotTrPool bool
	for _, a := range bt {
		if a.BranchState != tracelift.BranchActive {
			t.Fatalf("Backtrace returned inactive rewound artifact: %+v", a)
		}
		if a.EventID == "tr_bad_patch" {
			t.Fatalf("Backtrace leaked rewound tr_bad_patch")
		}
		if a.EventID == "tr_queue" {
			t.Fatalf("Backtrace leaked unrelated Wave-1 parallel sibling tr_queue")
		}
		if a.ToolCallID == "tc_audit_4b" {
			t.Fatalf("Backtrace leaked co-emitted Wave-2 parallel sibling tc_audit_4b")
		}
		if a.EventID == "tr_pool" && a.Kind == tracelift.ArtifactToolReturn {
			gotTrPool = true
		}
	}
	if !gotTrPool {
		t.Fatalf("Backtrace failed to recover pre-compaction Wave-1 tr_pool; got %+v", bt)
	}

	// 5. ExtractRewoundContrasts() must discover both fork points (tr_queue and u4),
	// invoke knowledge.DiffCallVisibility with valid knowledge.Anchors, and integrate cleanly
	// with knowledge.BuildContrastiveLearningDraft!
	contrasts, err := traj.ExtractRewoundContrasts()
	if err != nil {
		t.Fatalf("ExtractRewoundContrasts failed: %v", err)
	}
	if len(contrasts) != 2 {
		t.Fatalf("expected 2 rewound contrasts (fork at tr_queue and fork at u4), got %d: %+v", len(contrasts), contrasts)
	}

	var fork1 *tracelift.RewoundContrast
	for i := range contrasts {
		if contrasts[i].ForkParentID == "tr_queue" {
			fork1 = &contrasts[i]
		}
	}
	if fork1 == nil {
		t.Fatalf("missing rewound contrast at fork_parent_id=tr_queue: %+v", contrasts)
	}
	if len(fork1.Diff.SharedVisible) == 0 || len(fork1.Diff.OnlyInPositive) == 0 || len(fork1.Diff.OnlyInNegative) == 0 {
		t.Fatalf("expected non-empty SharedVisible, OnlyInPositive, and OnlyInNegative at tr_queue fork, got %+v", fork1.Diff)
	}

	// Prove anchors validate seamlessly in core/knowledge.BuildContrastiveLearningDraft!
	var offered []knowledge.OfferedSource
	addOffered := func(anchors []knowledge.Anchor) {
		for _, a := range anchors {
			if err := knowledge.ValidateAnchor(a); err != nil {
				t.Fatalf("contrast produced invalid knowledge.Anchor %+v: %v", a, err)
			}
			offered = append(offered, knowledge.OfferedSource{
				Anchor:      a,
				Role:        knowledge.SourceRoleOrganic,
				ContentHash: "sha256:" + a.Revision,
			})
		}
	}
	addOffered(fork1.Diff.OnlyInPositive)
	addOffered(fork1.Diff.OnlyInNegative)

	draft, err := knowledge.BuildContrastiveLearningDraft(knowledge.ContrastiveDraftSpec{
		DayKey: knowledge.DayKey{
			Scope: knowledge.Scope{
				PrincipalID:    "usr_1",
				AgentSubjectID: "agt_1",
				MemoryScopeID:  "scp_1",
			},
			Date:     "2026-12-29",
			Timezone: "UTC",
		},
		Title:           "Preserve positive worker pool drain deadline",
		Summary:         "Double DefaultDrainDeadlineMs after running baseline pool check instead of zeroing deadline.",
		Conditions:      []string{"DefaultDrainDeadlineMs > 0"},
		Omissions:       []string{"setting deadline to 0"},
		PositiveAnchors: fork1.Diff.OnlyInPositive[:1],
		NegativeAnchors: fork1.Diff.OnlyInNegative[:1],
		Offered:         offered,
		GeneratedAt:     time.Date(2026, 12, 29, 10, 0, 0, 0, time.UTC),
		GeneratedBy:     "tracelift-test/1",
	})
	if err != nil {
		t.Fatalf("BuildContrastiveLearningDraft rejected tracelift contrast anchors: %v", err)
	}
	if draft.Entry.Status != knowledge.EntryStatusDraft {
		t.Fatalf("expected EntryStatusDraft, got %s", draft.Entry.Status)
	}
}

func TestEdgeCases_SchemaValidationSurvivingTailAndParallelToolReturnIsolation(t *testing.T) {
	// 1. Reject unsupported ATIF schema_version.
	if _, err := tracelift.LiftATIF("bad_ver", []byte(`{"schema_version":"ATIF-v2.0","steps":[]}`)); err == nil {
		t.Fatalf("expected LiftATIF to reject non-ATIF-v1.x schema_version")
	}

	// 2. ATIF compaction with surviving tail (last_step_id=2 while step 3 survives before step 4 compaction)
	// and multimodal content parts.
	atifTail := []byte(`{
  "schema_version": "ATIF-v1.8",
  "session_id": "paths/with/slashes.atif",
  "steps": [
    {"step_id": 1, "source": "user", "message": [{"type": "text", "text": "Read alpha"}]},
    {
      "step_id": 2,
      "source": "agent",
      "message": "",
      "tool_calls": [{"tool_call_id": "c1", "function_name": "read", "arguments": {}}],
      "observation": {"results": [{"source_call_id": "c1", "content": [{"type": "text", "text": "ALPHA_KEY=919"}]}]}
    },
    {"step_id": 3, "source": "user", "message": "Keep this surviving tail prompt"},
    {
      "step_id": 4,
      "source": "system",
      "message": "Compacted steps 1..2",
      "extra": {"last_step_id": 2, "frontier_step_ids": [2]}
    },
    {"step_id": 5, "source": "agent", "message": "Using ALPHA_KEY=919 with surviving tail."}
  ]
}`)
	trajATIF, err := tracelift.LiftATIF("paths/with/slashes.atif", atifTail)
	if err != nil {
		t.Fatalf("LiftATIF tail failed: %v", err)
	}
	// Step 5 hyperedge must have [summary_step_4, surviving_user_step_3] in Vis!
	h5 := trajATIF.Hyperedges[len(trajATIF.Hyperedges)-1]
	if len(h5.Vis) != 2 {
		t.Fatalf("expected 2 items in Vis(step 5) [summary + surviving step 3], got %d: %v", len(h5.Vis), h5.Vis)
	}
	// Validate every generated knowledge.Anchor even when sourceID had '/' and '.'!
	for _, a := range trajATIF.Artifacts {
		if err := knowledge.ValidateAnchor(a.Anchor); err != nil {
			t.Fatalf("invalid Anchor on artifact %s: %v", a.ArtifactID, err)
		}
	}
	btATIF, err := trajATIF.Backtrace(atifTail, h5.Out[0], []string{"ALPHA_KEY"})
	if err != nil || len(btATIF) == 0 {
		t.Fatalf("expected Backtrace to recover ALPHA_KEY across ATIF compaction, got %v, err=%v", btATIF, err)
	}

	// 3. Tree-JSONL without explicit leaf_id (auto-picks last non-meta leaf), nested message envelope,
	// and direct Backtrace from second parallel toolResult tr_b must exclude parallel sibling tr_a!
	treeLines := strings.Join([]string{
		`{"id":"m1","parentId":null,"type":"message","message":{"role":"user","content":"Check A and B"}}`,
		`{"id":"m2","parentId":"m1","type":"message","message":{"role":"assistant","content":[{"type":"toolCall","id":"call_a","name":"read","arguments":{"f":"a"}},{"type":"toolCall","id":"call_b","name":"read","arguments":{"f":"b"}}]}}`,
		`{"id":"tr_a","parentId":"m2","type":"message","message":{"role":"toolResult","toolCallId":"call_a","content":"VAL_A"}}`,
		`{"id":"tr_b","parentId":"tr_a","type":"message","message":{"role":"toolResult","toolCallId":"call_b","content":"VAL_B"}}`,
		`{"id":"comp_root","parentId":null,"type":"compaction","summary":"Compacted","firstKeptId":"tr_b","frontierIds":["tr_a","tr_b"]}`,
		`{"id":"m3","parentId":"comp_root","type":"message","message":{"role":"assistant","content":"Done VAL_A"}}`,
		`{"id":"trailing_meta","parentId":"m1","type":"custom_message","is_meta":true,"content":"diagnostic"}`,
	}, "\n")
	rawTree := []byte(treeLines)
	trajTree, err := tracelift.LiftOrganicTreeJSONL("nested_tree", rawTree)
	if err != nil {
		t.Fatalf("LiftOrganicTreeJSONL nested failed: %v", err)
	}
	var trBID, m3OutID string
	for _, a := range trajTree.Artifacts {
		if a.EventID == "tr_b" && a.Kind == tracelift.ArtifactToolReturn {
			trBID = a.ArtifactID
		}
		if a.EventID == "m3" && a.Kind == tracelift.ArtifactMessage {
			m3OutID = a.ArtifactID
		}
	}
	if trBID == "" || m3OutID == "" {
		t.Fatalf("missing tr_b (%q) or m3 (%q) active artifacts", trBID, m3OutID)
	}
	// Backtrace from tr_b with nil queryEntities must trace tr_b -> call_b -> Vis(m2)=[m1], NEVER visiting tr_a or call_a!
	ancB, err := trajTree.Backtrace(rawTree, trBID, nil)
	if err != nil {
		t.Fatalf("Backtrace(tr_b) failed: %v", err)
	}
	for _, a := range ancB {
		if a.ToolCallID == "call_a" || a.EventID == "tr_a" {
			t.Fatalf("Backtrace(tr_b) leaked parallel sibling %+v despite serialized JSONL line parent", a)
		}
	}
	// Backtrace from m3 across parentId:null compaction bridged via frontierIds must still recover tr_a!
	ancM3, err := trajTree.Backtrace(rawTree, m3OutID, []string{"VAL_A"})
	if err != nil {
		t.Fatalf("Backtrace(m3) failed: %v", err)
	}
	var sawTrA bool
	for _, a := range ancM3 {
		if a.EventID == "tr_a" {
			sawTrA = true
		}
	}
	if !sawTrA {
		t.Fatalf("expected parentId:null compaction bridged via frontierIds to mark tr_a active and recover it; got %+v", ancM3)
	}
}

func TestAssistantFrontierFnEdgeBridgeAndMetaForkIntermediate(t *testing.T) {
	// frontier_ids points to assistant turn "a1" (tool_call emitter) rather than "tr1" directly,
	// and fork at "tr1" goes through an active is_meta intermediate event "meta_mid".
	raw := []byte(strings.Join([]string{
		`{"id":"u1","parent_id":null,"type":"message","role":"user","content":"Read secret"}`,
		`{"id":"a1","parent_id":"u1","type":"message","role":"assistant","content":[{"type":"toolCall","id":"tc1","name":"read_file","arguments":{"path":"vault.toml"}}]}`,
		`{"id":"tr1","parent_id":"a1","type":"message","role":"toolResult","tool_call_id":"tc1","content":"VAULT_EPOCH=42"}`,
		// Rewound branch from tr1
		`{"id":"u2_rew","parent_id":"tr1","type":"message","role":"user","content":"wrong prompt"}`,
		`{"id":"a2_rew","parent_id":"u2_rew","type":"message","role":"assistant","content":"wrong answer"}`,
		// Active branch from tr1 passes through an is_meta hook node before organic user/assistant turns
		`{"id":"meta_mid","parent_id":"tr1","type":"custom_message","is_meta":true,"content":"checkpoint hook"}`,
		`{"id":"u2_act","parent_id":"meta_mid","type":"message","role":"user","content":"right prompt"}`,
		`{"id":"a2_act","parent_id":"u2_act","type":"message","role":"assistant","content":"verified baseline"}`,
		// Compaction cites assistant event "a1" in frontier_ids
		`{"id":"c1","parent_id":"a2_act","type":"compaction","summary":"Wave 1 done","first_kept_id":"u2_act","frontier_ids":["a1"]}`,
		`{"id":"u3","parent_id":"c1","type":"message","role":"user","content":"Use VAULT_EPOCH"}`,
		`{"id":"a3","parent_id":"u3","type":"message","role":"assistant","content":"Using VAULT_EPOCH=42"}`,
	}, "\n"))

	traj, err := tracelift.LiftOrganicTreeJSONL("meta_fork_sess", raw)
	if err != nil {
		t.Fatalf("LiftOrganicTreeJSONL failed: %v", err)
	}

	var a3ArtID, rewArtID string
	for _, a := range traj.Artifacts {
		if a.EventID == "a3" {
			a3ArtID = a.ArtifactID
		}
		if a.EventID == "a2_rew" {
			rewArtID = a.ArtifactID
		}
	}
	// Backtrace on inactive artifact must fail closed.
	if _, err := traj.Backtrace(raw, rewArtID, nil); err == nil {
		t.Fatalf("expected Backtrace on inactive branch artifact to fail")
	}

	// Backtrace from a3 across frontier_ids:["a1"] must bridge FnEdges to recover tr1 ("VAULT_EPOCH=42")!
	bt, err := traj.Backtrace(raw, a3ArtID, []string{"VAULT_EPOCH"})
	if err != nil {
		t.Fatalf("Backtrace(a3) failed: %v", err)
	}
	var gotTr1 bool
	for _, a := range bt {
		if a.EventID == "tr1" && a.Kind == tracelift.ArtifactToolReturn {
			gotTr1 = true
		}
	}
	if !gotTr1 {
		t.Fatalf("expected Backtrace to bridge assistant frontier ref via FnEdges to tr1; got %+v", bt)
	}

	// ExtractRewoundContrasts must still detect the fork at tr1 even though active child was meta_mid -> u2_act!
	contrasts, err := traj.ExtractRewoundContrasts()
	if err != nil {
		t.Fatalf("ExtractRewoundContrasts failed: %v", err)
	}
	if len(contrasts) != 1 || contrasts[0].ForkParentID != "tr1" {
		t.Fatalf("expected 1 contrast at tr1 across intermediate meta node, got %+v", contrasts)
	}
}

func TestWildControlPlaneEvents_PassThroughTreeAndTailWithoutPollutingVis(t *testing.T) {
	// Mirrors real wild coding-agent JSONL structure:
	// - Mid-chain control-plane tree nodes (model_change, thinking_level_change, custom, context_edit, display:false custom_message)
	//   sit inside the active id -> parentId chain and must forward Vis without becoming fake user messages.
	// - A trailing detached session_info / custom event at EOF must NOT hijack ActiveLeafID away from the active conversation leaf.
	raw := []byte(strings.Join([]string{
		`{"type":"session","version":3,"id":"sess_wild_1","cwd":"/repo"}`,
		`{"type":"model_change","id":"mc1","parentId":null,"modelId":"claude"}`,
		`{"type":"thinking_level_change","id":"tl1","parentId":"mc1","thinkingLevel":"high"}`,
		`{"type":"custom_message","id":"boot1","parentId":"tl1","customType":"adeck-bootstrap","display":false,"content":"<EXTREMELY_IMPORTANT>bootstrap</EXTREMELY_IMPORTANT>"}`,
		`{"type":"message","id":"u1","parentId":"boot1","message":{"role":"user","content":[{"type":"text","text":"Check config.go"}]}}`,
		`{"type":"custom","id":"cust1","parentId":"u1","customType":"telemetry","data":{"ms":12}}`,
		`{"type":"message","id":"a1","parentId":"cust1","message":{"role":"assistant","content":[{"type":"toolCall","id":"tc1","name":"read_file","arguments":{"path":"config.go"}}]}}`,
		`{"type":"message","id":"tr1","parentId":"a1","message":{"role":"toolResult","toolCallId":"tc1","toolName":"read_file","content":[{"type":"text","text":"MAX_RETRY=7"}]}}`,
		`{"type":"context_edit","id":"ce1","parentId":"tr1","targetId":"tr1","replacement":null}`,
		// Rewound branch from tr1 followed by active branch through ce1 -> comp1 -> u2 -> a2
		`{"type":"message","id":"u_rew","parentId":"tr1","message":{"role":"user","content":[{"type":"text","text":"abandoned branch"}]}}`,
		`{"type":"message","id":"a_rew","parentId":"u_rew","message":{"role":"assistant","content":[{"type":"text","text":"wrong retry=3"}]}}`,
		`{"type":"compaction","id":"comp1","parentId":"ce1","summary":"Read config.go","firstKeptEntryId":"ce1","tokensBefore":18000}`,
		`{"type":"message","id":"u2","parentId":"comp1","message":{"role":"user","content":[{"type":"text","text":"What is MAX_RETRY?"}]}}`,
		`{"type":"message","id":"a2","parentId":"u2","message":{"role":"assistant","content":[{"type":"text","text":"MAX_RETRY is 7"}]}}`,
		// Trailing detached control-plane records at EOF (parentId: null or chained to abandoned/root)
		`{"type":"session_info","id":"si_eof","parentId":null,"title":"Config check"}`,
		`{"type":"usage","id":"us_eof","parentId":"a_rew","tokens":999}`,
	}, "\n") + "\n")

	traj, err := tracelift.LiftOrganicTreeJSONL("wild_sess_1", raw)
	if err != nil {
		t.Fatalf("LiftOrganicTreeJSONL failed: %v", err)
	}
	if err := tracelift.VerifyProjections(raw, traj.Projections); err != nil {
		t.Fatalf("VerifyProjections failed: %v", err)
	}
	if traj.ActiveLeafID != "a2" {
		t.Fatalf("ActiveLeafID hijacked by control-plane record: got %q, want %q", traj.ActiveLeafID, "a2")
	}
	for _, p := range traj.Projections {
		if strings.Contains(p.Body, `"type":"custom"`) ||
			strings.Contains(p.Body, `"type":"model_change"`) ||
			strings.Contains(p.Body, `"type":"thinking_level_change"`) ||
			strings.Contains(p.Body, `"type":"context_edit"`) ||
			strings.Contains(p.Body, `"type":"session_info"`) ||
			strings.Contains(p.Body, `"type":"usage"`) ||
			strings.Contains(p.Body, `"display":false`) {
			if !p.IsMeta {
				t.Fatalf("control-plane projection %s was not flagged IsMeta: %s", p.ProjectionID, p.Body)
			}
		}
	}
	var a2ArtID string
	for _, a := range traj.Artifacts {
		if !a.IsMeta && (a.EventID == "cust1" || a.EventID == "mc1" || a.EventID == "tl1" || a.EventID == "ce1" || a.EventID == "boot1" || a.EventID == "si_eof" || a.EventID == "us_eof") {
			t.Fatalf("control-plane event %s leaked as non-meta artifact: %+v", a.EventID, a)
		}
		if a.EventID == "a2" {
			a2ArtID = a.ArtifactID
		}
	}
	bt, err := traj.Backtrace(raw, a2ArtID, []string{"MAX_RETRY"})
	if err != nil {
		t.Fatalf("Backtrace(a2) failed: %v", err)
	}
	var foundTR1 bool
	for _, a := range bt {
		if a.EventID == "tr1" {
			foundTR1 = true
		}
	}
	if !foundTR1 {
		t.Fatalf("Backtrace(a2) across mid-chain control nodes + compaction failed to recover tr1; got %+v", bt)
	}

	// BacktraceEvictedToolReturns must return ONLY evicted pre-compaction tool_return prerequisites
	// (excluding items already present in Vis(a2) and excluding verbose assistant/user messages).
	evicted, err := traj.BacktraceEvictedToolReturns(raw, a2ArtID, []string{"MAX_RETRY"})
	if err != nil {
		t.Fatalf("BacktraceEvictedToolReturns(a2) failed: %v", err)
	}
	if len(evicted) != 1 || evicted[0].EventID != "tr1" || evicted[0].Kind != tracelift.ArtifactToolReturn {
		t.Fatalf("expected BacktraceEvictedToolReturns to isolate [tr1], got %+v", evicted)
	}
}
