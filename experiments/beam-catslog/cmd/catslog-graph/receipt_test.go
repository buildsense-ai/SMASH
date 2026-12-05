package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/buildsense-ai/pledge-mem/core/knowledge"
)

// main.go must stay byte-identical to the archived freezes (see receipt.go header).
func TestMainGoMatchesFreeze(t *testing.T) {
	src, err := os.ReadFile("main.go")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("../../freeze.json")
	if err != nil {
		t.Fatal(err)
	}
	var fz map[string]any
	if err := json.Unmarshal(raw, &fz); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(src)
	if got, want := hex.EncodeToString(sum[:]), fz["catslog_graph_go_sha256"]; got != want {
		t.Fatalf("main.go sha256 %s != beam-catslog freeze %v", got, want)
	}
}

func sameDelivery(t *testing.T, name string, a, b ClosureResult) {
	t.Helper()
	if a.Outcome != b.Outcome || a.GraphSHA256 != b.GraphSHA256 || a.ApplicabilityView != b.ApplicabilityView ||
		!reflect.DeepEqual(a.AdmittedSeeds, b.AdmittedSeeds) || !reflect.DeepEqual(a.WithheldSeeds, b.WithheldSeeds) ||
		!reflect.DeepEqual(a.ClosureNIDs, b.ClosureNIDs) {
		t.Fatalf("%s: receipt path changed delivery:\n%+v\nvs\n%+v", name, a, b)
	}
}

func statuses(rc knowledge.ClosureReceipt) map[string]knowledge.SeedStatus {
	m := map[string]knowledge.SeedStatus{}
	for _, s := range rc.Seeds {
		m[s.ID] = s.Status
	}
	return m
}

func TestReceiptLeavesDeliveryUnchanged(t *testing.T) {
	reqs := []ClosureRequest{
		{RankedSeeds: []string{"n_lat_v1"}, BudgetBytes: 16384},
		{RankedSeeds: []string{"n_rule"}, BudgetBytes: 16384},
		{RankedSeeds: []string{"n_deploy", "n_lat_v2", "n_deploy"}, BudgetBytes: 16384},
		{RankedSeeds: []string{"n_lat_v1", "n_rule", "n_deploy"}, BudgetBytes: 0},
	}
	for drift := 0; drift < 2; drift++ {
		b, err := BuildCorpus(sampleCorpus())
		if err != nil {
			t.Fatal(err)
		}
		if drift == 1 {
			b.LiveStreams["batch-2"] = strings.Replace(b.LiveStreams["batch-2"], "180ms", "999ms", 1)
		}
		for i, rq := range reqs {
			want, err := QueryClosure(b, rq)
			if err != nil {
				t.Fatal(err)
			}
			got, rc, err := QueryClosureReceipt(b, rq)
			if err != nil {
				t.Fatal(err)
			}
			sameDelivery(t, "req", got, want)
			if rc.LegacyOutcome != want.Outcome || rc.UsedBytes != len(want.ApplicabilityView) || rc.DeliveredNodes != len(want.Nodes) {
				t.Fatalf("drift=%d req %d: receipt counts disagree with delivery: %+v", drift, i, rc)
			}
			if rc.Version != knowledge.ClosureReceiptVersion || rc.Policy != knowledge.ClosurePolicyGreedySkip {
				t.Fatalf("version/policy: %+v", rc)
			}
			if rc.UnboundedNodes < rc.DeliveredNodes {
				t.Fatalf("unbounded closure smaller than delivered: %+v", rc)
			}
		}
	}
}

func TestReceiptRankOneOverflowIsBudgetExceeded(t *testing.T) {
	b, err := BuildCorpus(sampleCorpus())
	if err != nil {
		t.Fatal(err)
	}
	solo, err := QueryClosure(b, ClosureRequest{RankedSeeds: []string{"n_lat_v1"}, BudgetBytes: UnboundedBudgetBytes})
	if err != nil || solo.Outcome != "delivered" {
		t.Fatalf("solo: %v %s", err, solo.Outcome)
	}
	budget := len(solo.ApplicabilityView) // +1 newline makes it one byte too large
	req := ClosureRequest{RankedSeeds: []string{"n_lat_v1", "n_rule", "n_deploy"}, BudgetBytes: budget}
	res, rc, err := QueryClosureReceipt(b, req)
	if err != nil {
		t.Fatal(err)
	}
	if res.Outcome != "delivered" { // the legacy enum hides the skip: that is the defect receipts expose
		t.Fatalf("legacy outcome = %s, want delivered", res.Outcome)
	}
	first := rc.Seeds[0]
	if first.ID != "n_lat_v1" || first.Rank != 1 || first.Status != knowledge.SeedDroppedBudget || first.FitsAlone ||
		first.SoloBytes != len(solo.ApplicabilityView) || first.SoloNodes != len(solo.Nodes) {
		t.Fatalf("rank-1 seed receipt = %+v", first)
	}
	if rc.Outcome != knowledge.ReceiptBudgetExceeded || len(rc.DroppedSeeds) == 0 || rc.DroppedSeeds[0] != "n_lat_v1" || rc.Top5Dropped < 1 {
		t.Fatalf("receipt = %+v", rc)
	}
	st := statuses(rc)
	for _, id := range res.AdmittedSeeds {
		if st[id] != knowledge.SeedAdmitted {
			t.Fatalf("%s delivered but receipt says %s", id, st[id])
		}
	}
	for _, s := range rc.Seeds {
		if s.Status == knowledge.SeedAdmitted && !s.FitsAlone {
			t.Fatalf("admitted seed cannot exceed the budget alone: %+v", s)
		}
	}
	if rc.UsedBytes+1 > budget {
		t.Fatalf("used bytes %d exceed budget %d", rc.UsedBytes, budget)
	}
}

func TestReceiptUnknownAndDriftedSeeds(t *testing.T) {
	b, err := BuildCorpus(sampleCorpus())
	if err != nil {
		t.Fatal(err)
	}
	b.LiveStreams["batch-2"] = strings.Replace(b.LiveStreams["batch-2"], "180ms", "999ms", 1)
	_, rc, err := QueryClosureReceipt(b, ClosureRequest{RankedSeeds: []string{"n_lat_v1", "nope", "n_rule", "nope"}, BudgetBytes: 16384})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]knowledge.SeedStatus{"n_lat_v1": knowledge.SeedWithheld, "nope": knowledge.SeedUnknown, "n_rule": knowledge.SeedAdmitted}
	if got := statuses(rc); !reflect.DeepEqual(got, want) {
		t.Fatalf("statuses = %v, want %v", got, want)
	}
	if len(rc.Seeds) != 3 || rc.Seeds[2].Rank != 3 { // duplicate "nope" removed before ranking
		t.Fatalf("ranks after de-duplication: %+v", rc.Seeds)
	}
	if rc.Outcome != knowledge.ReceiptPartialWithheld || len(rc.DroppedSeeds) != 0 {
		t.Fatalf("receipt = %+v", rc)
	}
	_, rc, err = QueryClosureReceipt(b, ClosureRequest{RankedSeeds: []string{"nope"}, BudgetBytes: 16384})
	if err != nil || rc.Outcome != knowledge.ReceiptEmpty {
		t.Fatalf("unknown-only: %v %+v", err, rc)
	}
	_, rc, err = QueryClosureReceipt(b, ClosureRequest{RankedSeeds: []string{"n_lat_v1"}, BudgetBytes: 16384})
	if err != nil || rc.Outcome != knowledge.ReceiptAllWithheld {
		t.Fatalf("drifted-only: %v %+v", err, rc)
	}
}

func TestReceiptRPCJSONShape(t *testing.T) {
	resp, err := runReceiptRPC(BatchRPC{Corpus: sampleCorpus(), Closures: []ClosureRequest{{Name: "q1", RankedSeeds: []string{"n_rule"}}}})
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(resp)
	for _, key := range []string{`"closure_results"`, `"closure_receipts"`, `"version":"closure-receipt/1"`, `"policy":"greedy_skip/1"`, `"dropped_seeds":[]`, `"outcome":"delivered"`} {
		if !strings.Contains(string(raw), key) {
			t.Fatalf("missing %s in %s", key, raw)
		}
	}
	if resp.ClosureResults[0].Name != "q1" || resp.ClosureReceipts[0].BudgetBytes != 16384 {
		t.Fatalf("name/default budget: %+v", resp)
	}
}
