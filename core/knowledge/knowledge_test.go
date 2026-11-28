package knowledge

import (
	"strings"
	"testing"
	"time"
)

func testScope() Scope {
	return Scope{PrincipalID: "prin1", AgentSubjectID: "subj_1", MemoryScopeID: "scope_private_1"}
}

func testManifest() SourceManifest {
	served := time.Date(2026, 10, 8, 3, 0, 0, 0, time.UTC)
	return SourceManifest{
		ContractVersion: ManifestContractVersion,
		Items: []Evidence{
			{
				Alias:       "E1",
				Anchor:      Anchor{Kind: AnchorKindSessionQuery, ID: "q1", SessionID: "sess1", StreamID: "streamA", ByteOffset: 128},
				Role:        SourceRoleOrganic,
				ContentHash: HashText("user asked how to recover the index"),
				Coverage:    DisclosureComplete,
				ServedAt:    served,
			},
			{
				Alias:    "E2",
				Anchor:   Anchor{Kind: AnchorKindGraphNode, ID: "node_9", SessionID: "sess1"},
				Role:     SourceRoleLearning,
				Coverage: DisclosureStructuralOnly,
				ServedAt: served,
			},
		},
	}
}

func testEntries(docID string) []Entry {
	e1, _ := DeriveEntryID(docID, 1, HashText("one"))
	e2, _ := DeriveEntryID(docID, 2, HashText("two"))
	return []Entry{
		{
			ID:     e1,
			Title:  "Index recovery procedure",
			Text:   "Stop the writer, reindex from the last checkpoint, then resume.[^E1]",
			Status: EntryStatusActive,
			SourceAnchors: []Anchor{
				{Kind: AnchorKindSessionQuery, ID: "q1", SessionID: "sess1", StreamID: "streamA", ByteOffset: 128},
			},
			Tags: []string{"ops"},
		},
		{
			ID:     e2,
			Title:  "Recovery applies only to v2 indexes",
			Text:   "The procedure above supplements the base recovery entry with its applicability condition.[^E2]",
			Status: EntryStatusActive,
			SourceAnchors: []Anchor{
				{Kind: AnchorKindGraphNode, ID: "node_9", SessionID: "sess1"},
			},
			Tags: []string{"ops"},
		},
	}
}

// buildTestDocument assembles a fully valid document containing a genuine
// local self-link (entry B supplements entry A, both local, revision-free
// endpoints) plus an external pinned-endpoint link.
func buildTestDocument(t *testing.T, previousRevision string) Document {
	t.Helper()
	scope := testScope()
	dk, err := DayKeyForTime(scope, "Asia/Shanghai", time.Date(2026, 10, 7, 20, 0, 0, 0, time.UTC))
	if err != nil {
		t.Fatalf("DayKeyForTime: %v", err)
	}
	docID, err := DeriveDocumentID(dk)
	if err != nil {
		t.Fatalf("DeriveDocumentID: %v", err)
	}
	entries := testEntries(docID)
	external := Anchor{Kind: AnchorKindKnowledgeEntry, ID: "ake-" + strings.Repeat("a", 24), DocumentID: "akd-" + strings.Repeat("b", 24), Revision: "akr-" + strings.Repeat("c", 64)}
	doc := Document{
		DayKey: dk,
		Entries: append(entries, Entry{
			ID:     func() string { id, _ := DeriveEntryID(docID, 3, "x"); return id }(),
			Title:  "Nightly reindex checklist",
			Text:   "Carried over from the previous day's checklist.",
			Status: EntryStatusActive,
		}),
		Links: []Link{
			{
				Kind:   LinkKindSupplements,
				Source: Anchor{Kind: AnchorKindKnowledgeEntry, ID: entries[1].ID, DocumentID: docID},
				Target: Anchor{Kind: AnchorKindKnowledgeEntry, ID: entries[0].ID, DocumentID: docID},
			},
			{
				Kind:   LinkKindRelated,
				Source: Anchor{Kind: AnchorKindKnowledgeEntry, ID: entries[0].ID, DocumentID: docID},
				Target: external,
			},
			{
				Kind:   LinkKindUsed,
				Source: Anchor{Kind: AnchorKindKnowledgeEntry, ID: entries[0].ID, DocumentID: docID},
				Target: Anchor{Kind: AnchorKindGraphNode, ID: "node_9", SessionID: "sess1"}, // disclosed as E2
			},
		},
		Manifest:    testManifest(),
		GeneratedAt: time.Date(2026, 10, 8, 2, 0, 0, 0, time.UTC),
		GeneratedBy: "knowledge-daily/0.1",
		Coverage: DayCoverage{
			ReceivedWatermark: time.Date(2026, 10, 8, 1, 0, 0, 0, time.UTC),
			IndexedWatermark:  time.Date(2026, 10, 8, 1, 30, 0, 0, time.UTC),
			Gaps:              []CoverageGap{{Kind: CoverageGapNotIndexed, Detail: "one segment still indexing"}},
		},
	}
	doc.PreviousRevision = previousRevision
	doc, err = FinalizeDocument(doc)
	if err != nil {
		t.Fatalf("FinalizeDocument: %v", err)
	}
	return doc
}

func TestManifestRejectsOwnEntriesAsEvidence(t *testing.T) {
	doc := buildTestDocument(t, "")
	self := doc
	self.Manifest.Items = append(self.Manifest.Items, Evidence{
		Alias:    "E3",
		Anchor:   Anchor{Kind: AnchorKindKnowledgeEntry, ID: doc.Entries[0].ID, DocumentID: doc.ID, Revision: ""},
		Role:     SourceRoleKnowledge,
		Coverage: DisclosureStructuralOnly,
		ServedAt: time.Now().UTC(),
	})
	if _, err := FinalizeDocument(self); err == nil || !strings.Contains(err.Error(), "never evidence of themselves") {
		t.Fatalf("own-entry manifest item must fail, got %v", err)
	}
}

func TestWriteRequestUsedLinkRequiresUsedTrace(t *testing.T) {
	doc := buildTestDocument(t, "")
	usedLinkTarget := doc.Links[2].Target
	offered := make([]OfferedSource, 0, len(doc.Manifest.Items))
	for _, ev := range doc.Manifest.Items {
		offered = append(offered, OfferedSource{Anchor: ev.Anchor, Role: ev.Role, InputVersion: "src-v1"})
	}
	// Without used-trace evidence the used link must be rejected.
	wr := WriteRequest{Document: doc, Offered: offered}
	if err := ValidateWriteRequest(wr); err == nil || !strings.Contains(err.Error(), "actual-use trace") {
		t.Fatalf("used link without trace must fail, got %v", err)
	}
	wr.UsedAnchors = []UsedEvidence{{Anchor: usedLinkTarget, TraceRef: "transcript/run-42"}}
	if err := ValidateWriteRequest(wr); err != nil {
		t.Fatalf("used link with trace must pass: %v", err)
	}
	// Read-set co-presence alone must NOT satisfy the used link: the trace
	// is bound to a different anchor, so the used edge stays unproven.
	wr.UsedAnchors = []UsedEvidence{{Anchor: doc.Manifest.Items[0].Anchor, TraceRef: "transcript/run-42"}}
	err := ValidateWriteRequest(wr)
	if err == nil || !strings.Contains(err.Error(), "actual-use trace") {
		t.Fatalf("used link validated against wrong anchor must still fail, got %v", err)
	}
	// CAS fields: update must carry previous == expected.
	badCAS := WriteRequest{Document: doc, ExpectedRevision: "akr-" + strings.Repeat("0", 64), Offered: offered,
		UsedAnchors: []UsedEvidence{{Anchor: usedLinkTarget, TraceRef: "t"}}}
	if err := ValidateWriteRequest(badCAS); err == nil || !IsInvalid(err) {
		t.Fatalf("CAS mismatch in write request must be invalid, got %v", err)
	}
}

func TestDayKeyTimezoneIntervals(t *testing.T) {
	scope := testScope()
	dk, err := DayKeyForTime(scope, "Asia/Shanghai", time.Date(2026, 10, 7, 17, 0, 0, 0, time.UTC)) // Oct 8 01:00 +08
	if err != nil {
		t.Fatalf("DayKeyForTime: %v", err)
	}
	if dk.Date != "2026-10-08" {
		t.Fatalf("event date = %q, want 2026-10-08", dk.Date)
	}
	start, end, err := dk.Interval()
	if err != nil {
		t.Fatalf("Interval: %v", err)
	}
	if want := time.Date(2026, 10, 8, 0, 0, 0, 0, mustLoc(t, "Asia/Shanghai")); !start.Equal(want) {
		t.Fatalf("start = %v, want %v", start, want)
	}
	if end.Sub(start) != 24*time.Hour {
		t.Fatalf("interval = %v, want 24h", end.Sub(start))
	}
	if err := ValidateDayKey(DayKey{Scope: scope, Date: "2026-10-08", Timezone: "Local"}); err == nil {
		t.Fatal("Local timezone must be rejected")
	}
	if err := ValidateDate("2026-1-8"); err == nil {
		t.Fatal("non-canonical date must be rejected")
	}
}

func mustLoc(t *testing.T, name string) *time.Location {
	t.Helper()
	loc, err := time.LoadLocation(name)
	if err != nil {
		t.Fatalf("LoadLocation: %v", err)
	}
	return loc
}
