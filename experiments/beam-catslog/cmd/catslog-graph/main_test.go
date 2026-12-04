package main

import (
	"strings"
	"testing"

	"github.com/buildsense-ai/pledge-mem/core/knowledge"
)

func sampleCorpus() CorpusSpec {
	s1 := "user: My prototype fetch latency is 250ms on March 15.\nassistant: Good baseline."
	s2 := "user: Always include HTTP status codes when discussing API errors.\nassistant: Noted."
	s3 := "user: After caching, fetch latency dropped to 180ms on April 10.\nassistant: Nice speedup."
	s4 := "user: Next we deployed the weather app to production.\nassistant: Deployment complete."
	return CorpusSpec{
		ConvID: "conv_test_1",
		Streams: map[string]string{
			"batch-1": s1 + "\n" + s2,
			"batch-2": s3 + "\n" + s4,
		},
		Days: []DaySpec{
			{
				Date: "2024-03-15",
				Entries: []EntrySpec{
					{
						NID:     "n_rule",
						Title:   "Standing API error rule",
						Text:    "[User] Standing instruction: always include numeric HTTP status codes when discussing API errors.",
						Tags:    []string{"instruction", "api"},
						Sources: []SourceSpan{{StreamID: "batch-1", ByteOffset: int64(len(s1) + 1), ByteLength: int64(len(s2))}},
					},
					{
						NID:     "n_lat_v1",
						Title:   "Initial fetch call latency",
						Text:    "[User] Prototype fetch call latency measured at 250ms.",
						Tags:    []string{"performance", "api"},
						Sources: []SourceSpan{{StreamID: "batch-1", ByteOffset: 0, ByteLength: int64(len(s1))}},
					},
				},
				Links: []LinkSpec{
					{Kind: "requires", Source: "n_lat_v1", Target: "n_rule"},
				},
			},
			{
				Date: "2024-04-10",
				Entries: []EntrySpec{
					{
						NID:     "n_lat_v2",
						Title:   "Updated fetch call latency after caching",
						Text:    "[User] After caching optimization, fetch call latency dropped from 250ms to 180ms.",
						Tags:    []string{"performance", "api"},
						Sources: []SourceSpan{{StreamID: "batch-2", ByteOffset: 0, ByteLength: int64(len(s3))}},
					},
					{
						NID:     "n_deploy",
						Title:   "Production deployment",
						Text:    "[User] Deployed weather app to production following latency optimization.",
						Tags:    []string{"deployment"},
						Sources: []SourceSpan{{StreamID: "batch-2", ByteOffset: int64(len(s3) + 1), ByteLength: int64(len(s4))}},
					},
				},
				Links: []LinkSpec{
					{Kind: "corrects", Source: "n_lat_v2", Target: "n_lat_v1"},
					{Kind: "continues", Source: "n_lat_v2", Target: "n_lat_v1"},
					{Kind: "continues", Source: "n_deploy", Target: "n_lat_v2"},
				},
			},
		},
	}
}

func TestAdmitAndRenderOKFWithLinks(t *testing.T) {
	spec := sampleCorpus()
	built, err := BuildCorpus(spec)
	if err != nil {
		t.Fatalf("BuildCorpus failed: %v", err)
	}
	if len(built.Docs) != 2 {
		t.Fatalf("expected 2 day documents, got %d", len(built.Docs))
	}
	for day, doc := range built.Docs {
		if err := knowledge.ValidateDocument(*doc); err != nil {
			t.Fatalf("day %s ValidateDocument failed: %v", day, err)
		}
	}
	okfDay1, err := RenderDayOKFWithLinks(built, "2024-03-15")
	if err != nil {
		t.Fatalf("RenderDayOKFWithLinks failed: %v", err)
	}
	if !strings.Contains(okfDay1, "## Authorized link view (export-time)") {
		t.Fatalf("expected authorized link view section in OKF output")
	}
	if !strings.Contains(okfDay1, "corrected by") {
		t.Fatalf("expected inbound 'corrected by' backlink on 2024-03-15 OKF export, got:\n%s", okfDay1)
	}
}

func TestBidirectionalClosureAndRequires(t *testing.T) {
	built, err := BuildCorpus(sampleCorpus())
	if err != nil {
		t.Fatalf("BuildCorpus failed: %v", err)
	}
	// Seeding ONLY on Day-1 n_lat_v1 MUST pull in:
	//   - n_rule (outgoing requires)
	//   - n_lat_v2 (inbound corrects backlink from 2024-04-10!)
	// and MUST NOT pull n_deploy (continues is weak/non-closure).
	res, err := QueryClosure(built, ClosureRequest{
		RankedSeeds: []string{"n_lat_v1"},
		BudgetBytes: 16384,
	})
	if err != nil {
		t.Fatalf("QueryClosure failed: %v", err)
	}
	if res.Outcome != "delivered" {
		t.Fatalf("expected outcome delivered, got %s", res.Outcome)
	}
	got := strings.Join(res.ClosureNIDs, ",")
	for _, want := range []string{"n_lat_v1", "n_rule", "n_lat_v2"} {
		if !strings.Contains(got, want) {
			t.Fatalf("expected %s in closure NIDs, got %v", want, res.ClosureNIDs)
		}
	}
	if strings.Contains(got, "n_deploy") {
		t.Fatalf("continues target n_deploy must not be promoted into required Cl_T(S) closure: %v", res.ClosureNIDs)
	}
	if res.IndependentWitnesses != 3 {
		t.Fatalf("expected 3 independent M0 witnesses, got %d", res.IndependentWitnesses)
	}
}

func TestVisibleTDriftFailClosed(t *testing.T) {
	spec := sampleCorpus()
	built, err := BuildCorpus(spec)
	if err != nil {
		t.Fatalf("BuildCorpus failed: %v", err)
	}
	// Tamper with batch-2 bytes in M0 after Day-2 document was committed -> Visible_T SHA-256 re-proof MUST fail!
	built.LiveStreams["batch-2"] = strings.Replace(built.LiveStreams["batch-2"], "180ms", "999ms", 1)

	// n_lat_v1's closure pulls n_lat_v2 (whose manifest source in batch-2 drifted!) -> n_lat_v1 closure MUST be withheld!
	// Meanwhile n_rule alone only touches batch-1 (undrifted) -> n_rule MUST still deliver in partial_withheld mode!
	res, err := QueryClosure(built, ClosureRequest{
		RankedSeeds: []string{"n_lat_v1", "n_rule"},
		BudgetBytes: 16384,
	})
	if err != nil {
		t.Fatalf("QueryClosure failed: %v", err)
	}
	if res.Outcome != "partial" {
		t.Fatalf("expected outcome partial when one seed's closure fails Visible_T SHA-256 proof, got %s", res.Outcome)
	}
	if len(res.WithheldSeeds) != 1 || res.WithheldSeeds[0] != "n_lat_v1" {
		t.Fatalf("expected n_lat_v1 to be withheld, got %v", res.WithheldSeeds)
	}
	if len(res.ClosureNIDs) != 1 || res.ClosureNIDs[0] != "n_rule" {
		t.Fatalf("expected only healthy seed n_rule in delivered closure, got %v", res.ClosureNIDs)
	}
}

func TestContinuesTimelineExpansion(t *testing.T) {
	built, err := BuildCorpus(sampleCorpus())
	if err != nil {
		t.Fatalf("BuildCorpus failed: %v", err)
	}
	chain := ExpandContinuesChain(built, []string{"n_lat_v1"})
	// Starting at n_lat_v1 should traverse continues both backward and forward -> [n_lat_v1, n_lat_v2, n_deploy]
	want := "n_lat_v1,n_lat_v2,n_deploy"
	if got := strings.Join(chain, ","); got != want {
		t.Fatalf("expected continues chain %s, got %s", want, got)
	}
}
