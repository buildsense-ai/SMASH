package knowledge

import (
	"errors"
	"strings"
	"testing"
	"time"
)

func testDayKey() DayKey {
	return DayKey{
		Scope: Scope{
			PrincipalID:    "prin_1",
			AgentSubjectID: "agent_1",
			MemoryScopeID:  "scope_1",
		},
		Date:     "2026-12-26",
		Timezone: "UTC",
	}
}

func testResultAnchor(session, stream string, offset, length int64, id string) Anchor {
	return Anchor{
		Kind:       AnchorKindSessionResult,
		ID:         id,
		Revision:   "rev_1",
		SessionID:  session,
		StreamID:   stream,
		ByteOffset: offset,
		ByteLength: length,
	}
}

func TestDiffCallVisibilityIsolatesSiblingsAndFindsPreconditions(t *testing.T) {
	qShared := Anchor{
		Kind:       AnchorKindSessionQuery,
		ID:         "q_restore",
		Revision:   "rev_1",
		SessionID:  "sess_ops",
		StreamID:   "main",
		ByteOffset: 0,
		ByteLength: 64,
	}
	rSnapShared := testResultAnchor("sess_ops", "main", 64, 48, "res_snap")
	rLagOK := testResultAnchor("sess_ops", "main", 112, 52, "res_lag_ok")
	rWalFrozen := testResultAnchor("sess_ops", "main", 200, 60, "res_wal_frozen")
	cRestoreOK := testResultAnchor("sess_ops", "main", 300, 40, "call_restore_ok")
	cSiblingNotify := testResultAnchor("sess_ops", "main", 340, 32, "call_notify_sib")
	cRestoreFail := testResultAnchor("sess_ops", "main", 400, 40, "call_restore_fail")
	cSiblingMetric := testResultAnchor("sess_ops", "main", 440, 32, "call_metric_sib")

	diff, err := DiffCallVisibility(
		// Positive invocation: includes a duplicate rLagOK and a co-emitted sibling output in Vis to verify isolation.
		[]Anchor{qShared, rSnapShared, rLagOK, rLagOK, cSiblingNotify},
		[]Anchor{cRestoreOK, cSiblingNotify},
		// Negative invocation: sees rWalFrozen instead of rLagOK, plus its own co-emitted sibling output.
		[]Anchor{qShared, rWalFrozen, rSnapShared, cSiblingMetric},
		[]Anchor{cRestoreFail, cSiblingMetric},
	)
	if err != nil {
		t.Fatalf("DiffCallVisibility failed: %v", err)
	}
	if len(diff.OnlyInPositive) != 1 || !AnchorEqual(diff.OnlyInPositive[0], rLagOK) {
		t.Fatalf("OnlyInPositive = %+v, want [%+v]", diff.OnlyInPositive, rLagOK)
	}
	if len(diff.OnlyInNegative) != 1 || !AnchorEqual(diff.OnlyInNegative[0], rWalFrozen) {
		t.Fatalf("OnlyInNegative = %+v, want [%+v]", diff.OnlyInNegative, rWalFrozen)
	}
	if len(diff.SharedVisible) != 2 || !AnchorEqual(diff.SharedVisible[0], qShared) || !AnchorEqual(diff.SharedVisible[1], rSnapShared) {
		t.Fatalf("SharedVisible = %+v, want [qShared, rSnapShared]", diff.SharedVisible)
	}
}

func TestBuildContrastiveLearningDraftEnforcesOriginalDesignRedLines(t *testing.T) {
	dk := testDayKey()
	now := time.Date(2026, 12, 26, 8, 0, 0, 0, time.UTC)
	rLagOK := testResultAnchor("sess_ops", "main", 112, 52, "res_lag_ok")
	rWalFrozen := testResultAnchor("sess_ops", "main", 200, 60, "res_wal_frozen")
	learningNode := Anchor{
		Kind:      AnchorKindLearningNode,
		ID:        "learn_wal_vs_lag",
		Revision:  "rev_1",
		SessionID: "sess_ops",
	}
	unofferedHallucination := testResultAnchor("sess_ops", "main", 999, 10, "res_pretrained_guess")

	offered := []OfferedSource{
		{Anchor: rLagOK, Role: SourceRoleOrganic, ContentHash: HashText("replication_lag_ms=12")},
		{Anchor: rWalFrozen, Role: SourceRoleOrganic, ContentHash: HashText("WAL archiving: frozen")},
		{Anchor: learningNode, Role: SourceRoleLearning, ContentHash: HashText("contrastive note")},
	}

	// 1. Valid contrastive draft: status is forced/validated as draft, anchored only to offered evidence.
	res, err := BuildContrastiveLearningDraft(ContrastiveDraftSpec{
		DayKey:          dk,
		EntryID:         "ake-000000000000000000000101",
		Title:           "Restore requires healthy WAL archiving alongside low lag",
		Summary:         "Restore succeeded when lag was 12ms and WAL archiving active; failed when WAL archiving was frozen.",
		Conditions:      []string{"replication_lag_ms <= 50", "wal_archiving == active"},
		Omissions:       []string{"DO_NOT_COPY when WAL archiving is frozen"},
		PositiveAnchors: []Anchor{rLagOK},
		NegativeAnchors: []Anchor{rWalFrozen},
		LearningAnchor:  &learningNode,
		Offered:         offered,
		GeneratedAt:     now,
		GeneratedBy:     "smash-distill/1",
	})
	if err != nil {
		t.Fatalf("BuildContrastiveLearningDraft failed: %v", err)
	}
	if res.Entry.Status != EntryStatusDraft {
		t.Fatalf("Entry.Status = %q, want %q (machine distillation must never self-certify active/verified)", res.Entry.Status, EntryStatusDraft)
	}
	if len(res.Qualifiers.Conditions) != 2 || len(res.Qualifiers.Omissions) != 1 {
		t.Fatalf("unexpected qualifiers: %+v", res.Qualifiers)
	}
	if err := ValidateWriteRequest(res.WriteRequest); err != nil {
		t.Fatalf("ValidateWriteRequest failed on contrastive draft: %v", err)
	}

	// 2. Red Line 1: unoffered / pretrained hallucinated anchor must be rejected with ErrInvalid.
	_, err = BuildContrastiveLearningDraft(ContrastiveDraftSpec{
		DayKey:          dk,
		EntryID:         "ake-000000000000000000000102",
		Title:           "Unanchored rule",
		Summary:         "Rule invented from pretrained weights",
		Conditions:      []string{"some condition"},
		PositiveAnchors: []Anchor{unofferedHallucination},
		NegativeAnchors: []Anchor{rWalFrozen},
		Offered:         offered,
		GeneratedAt:     now,
		GeneratedBy:     "smash-distill/1",
	})
	if !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for unoffered source anchor, got %v", err)
	}

	// 3. Red Line 2: purely descriptive summary with zero distinguishing Conditions or Omissions must be rejected.
	_, err = BuildContrastiveLearningDraft(ContrastiveDraftSpec{
		DayKey:          dk,
		EntryID:         "ake-000000000000000000000103",
		Title:           "Descriptive narrative without boundary qualifiers",
		Summary:         "The agent ran restore commands.",
		PositiveAnchors: []Anchor{rLagOK},
		NegativeAnchors: []Anchor{rWalFrozen},
		Offered:         offered,
		GeneratedAt:     now,
		GeneratedBy:     "smash-distill/1",
	})
	if !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid when both Conditions and Omissions are empty, got %v", err)
	}
}

func TestCompactSupplementClusterPreservesAnchorsAndCollapsesMergeChains(t *testing.T) {
	dk := testDayKey()
	docID, err := DeriveDocumentID(dk)
	if err != nil {
		t.Fatalf("DeriveDocumentID: %v", err)
	}
	now := time.Date(2026, 12, 26, 9, 0, 0, 0, time.UTC)

	srcA := testResultAnchor("sess_1", "main", 0, 32, "src_a")
	srcB := testResultAnchor("sess_1", "main", 32, 32, "src_b")
	srcC := testResultAnchor("sess_1", "main", 64, 32, "src_c")
	srcD := testResultAnchor("sess_1", "main", 96, 32, "src_d")
	srcP := testResultAnchor("sess_1", "main", 128, 32, "src_prereq")

	allAnchors := []Anchor{srcA, srcB, srcC, srcD, srcP}
	var manifestItems []Evidence
	var offered []OfferedSource
	for i, a := range allAnchors {
		h := HashText(a.ID)
		manifestItems = append(manifestItems, Evidence{
			Alias:       "E" + string(rune('1'+i)),
			Anchor:      a,
			Role:        SourceRoleOrganic,
			ContentHash: h,
			Coverage:    DisclosureComplete,
			ServedAt:    now,
		})
		offered = append(offered, OfferedSource{
			Anchor:      a,
			Role:        SourceRoleOrganic,
			ContentHash: h,
		})
	}

	idRoot := "ake-000000000000000000000001"
	idSup1 := "ake-000000000000000000000002"
	idSup2 := "ake-000000000000000000000003"
	idSup3 := "ake-000000000000000000000004"
	idOld := "ake-000000000000000000000005"
	idPrereq := "ake-000000000000000000000006"
	idMerged := "ake-000000000000000000000099"

	localEntry := func(eid string) Anchor {
		return Anchor{Kind: AnchorKindKnowledgeEntry, DocumentID: docID, ID: eid}
	}

	baseDoc, err := FinalizeDocument(Document{
		DayKey:      dk,
		GeneratedAt: now,
		GeneratedBy: "smash-writer/1",
		Manifest:    SourceManifest{ContractVersion: ManifestContractVersion, Items: manifestItems},
		Entries: []Entry{
			{ID: idRoot, Title: "Deploy policy", Text: "Base deploy rule for db1.", SourceAnchors: []Anchor{srcA}, Status: EntryStatusDraft},
			{ID: idSup1, Title: "Supplement 1", Text: "Condition: drain replicas first.", SourceAnchors: []Anchor{srcB}, Status: EntryStatusDraft},
			{ID: idSup2, Title: "Supplement 2", Text: "Condition: verify lag < 50ms.", SourceAnchors: []Anchor{srcC}, Status: EntryStatusDraft},
			{ID: idSup3, Title: "Supplement 3", Text: "Omission: skip read-only standby.", SourceAnchors: []Anchor{srcD}, Status: EntryStatusDraft},
			{ID: idOld, Title: "Early note", Text: "Old note merged into sup1.", SourceAnchors: []Anchor{srcB}, Status: EntryStatusSuperseded, MergedInto: idSup1},
			{ID: idPrereq, Title: "Cluster inventory", Text: "db1 is primary.", SourceAnchors: []Anchor{srcP}, Status: EntryStatusActive},
		},
		Links: []Link{
			{Kind: LinkKindSupplements, Source: localEntry(idSup1), Target: localEntry(idRoot), Supporting: []Anchor{srcB}},
			{Kind: LinkKindSupplements, Source: localEntry(idSup2), Target: localEntry(idRoot), Supporting: []Anchor{srcC}},
			{Kind: LinkKindSupplements, Source: localEntry(idSup3), Target: localEntry(idSup2), Supporting: []Anchor{srcD}},
			{Kind: LinkKindRequires, Source: localEntry(idRoot), Target: localEntry(idPrereq), Supporting: []Anchor{srcA}},
		},
	})
	if err != nil {
		t.Fatalf("FinalizeDocument(baseDoc): %v", err)
	}

	// 1. Below envelope threshold: should be a clean no-op.
	noopRes, err := CompactSupplementCluster(SupplementCompactionSpec{
		Document:            baseDoc,
		RootEntryID:         idRoot,
		MergedEntryID:       idMerged,
		MergedTitle:         "Deploy policy (compacted)",
		MergedText:          "Deploy db1 only when replicas drained and lag < 50ms; skip standby.",
		MaxSupplements:      5,
		MaxClusterTextBytes: 4096,
		Offered:             offered,
		GeneratedAt:         now.Add(time.Minute),
		GeneratedBy:         "smash-compactor/1",
	})
	if err != nil {
		t.Fatalf("CompactSupplementCluster(noop): %v", err)
	}
	if noopRes.Compacted {
		t.Fatalf("expected Compacted=false when cluster (3 supplements) <= MaxSupplements=5")
	}

	// 2. Exceeds envelope (3 supplements > MaxSupplements=2): compacts into idMerged.
	compRes, err := CompactSupplementCluster(SupplementCompactionSpec{
		Document:            baseDoc,
		RootEntryID:         idRoot,
		MergedEntryID:       idMerged,
		MergedTitle:         "Deploy policy (compacted)",
		MergedText:          "Deploy db1 only when replicas drained and lag < 50ms; skip standby.",
		MaxSupplements:      2,
		MaxClusterTextBytes: 4096,
		Offered:             offered,
		GeneratedAt:         now.Add(time.Minute),
		GeneratedBy:         "smash-compactor/1",
	})
	if err != nil {
		t.Fatalf("CompactSupplementCluster(active): %v", err)
	}
	if !compRes.Compacted {
		t.Fatalf("expected Compacted=true")
	}
	if err := ValidateWriteRequest(compRes.WriteRequest); err != nil {
		t.Fatalf("ValidateWriteRequest on compacted revision failed: %v", err)
	}
	if compRes.WriteRequest.ExpectedRevision != baseDoc.Revision {
		t.Fatalf("ExpectedRevision = %q, want %q", compRes.WriteRequest.ExpectedRevision, baseDoc.Revision)
	}

	byID := map[string]Entry{}
	for _, e := range compRes.WriteRequest.Document.Entries {
		byID[e.ID] = e
	}
	merged := byID[idMerged]
	if merged.Status != EntryStatusDraft {
		t.Fatalf("merged.Status = %q, want %q", merged.Status, EntryStatusDraft)
	}
	// Merged entry MUST preserve the exact union of all 4 constituent organic source anchors [srcA, srcB, srcC, srcD].
	if len(merged.SourceAnchors) != 4 {
		t.Fatalf("len(merged.SourceAnchors) = %d, want 4 (%+v)", len(merged.SourceAnchors), merged.SourceAnchors)
	}
	for _, want := range []Anchor{srcA, srcB, srcC, srcD} {
		found := false
		for _, got := range merged.SourceAnchors {
			if AnchorEqual(got, want) {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("merged entry dropped constituent source anchor %+v", want)
		}
	}
	// All folded entries PLUS transitive prior superseded entry idOld must point directly to idMerged (one-hop merge collapse).
	for _, foldedID := range []string{idRoot, idSup1, idSup2, idSup3, idOld} {
		fe := byID[foldedID]
		if fe.Status != EntryStatusSuperseded || fe.MergedInto != idMerged {
			t.Fatalf("entry %s status=%q merged_into=%q, want superseded -> %s", foldedID, fe.Status, fe.MergedInto, idMerged)
		}
	}
	// Outgoing requires link must be preserved on idMerged -> idPrereq.
	hasRequires := false
	for _, l := range compRes.WriteRequest.Document.Links {
		if l.Kind == LinkKindRequires && l.Source.ID == idMerged && l.Target.ID == idPrereq {
			hasRequires = true
		}
	}
	if !hasRequires {
		t.Fatalf("expected outgoing requires link %s -> %s to be preserved, got links %+v", idMerged, idPrereq, compRes.WriteRequest.Document.Links)
	}

	// Idempotent replay with different wall-clock GeneratedAt must derive the exact same Revision.
	replayRes, err := CompactSupplementCluster(SupplementCompactionSpec{
		Document:            baseDoc,
		RootEntryID:         idRoot,
		MergedEntryID:       idMerged,
		MergedTitle:         "Deploy policy (compacted)",
		MergedText:          "Deploy db1 only when replicas drained and lag < 50ms; skip standby.",
		MaxSupplements:      2,
		MaxClusterTextBytes: 4096,
		Offered:             offered,
		GeneratedAt:         now.Add(2 * time.Hour),
		GeneratedBy:         "smash-compactor/2",
	})
	if err != nil {
		t.Fatalf("replay CompactSupplementCluster: %v", err)
	}
	if replayRes.WriteRequest.Document.Revision != compRes.WriteRequest.Document.Revision {
		t.Fatalf("non-idempotent revision: %s vs %s", replayRes.WriteRequest.Document.Revision, compRes.WriteRequest.Document.Revision)
	}

	// Dropping a constituent source from Offered must fail closed with ErrInvalid.
	_, err = CompactSupplementCluster(SupplementCompactionSpec{
		Document:            baseDoc,
		RootEntryID:         idRoot,
		MergedEntryID:       idMerged,
		MergedTitle:         "Deploy policy (compacted)",
		MergedText:          "Missing srcC in offered",
		MaxSupplements:      2,
		MaxClusterTextBytes: 4096,
		Offered:             offered[:2], // missing srcC, srcD
		GeneratedAt:         now.Add(time.Minute),
		GeneratedBy:         "smash-compactor/1",
	})
	if !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid when constituent source anchors are omitted from Offered, got %v", err)
	}
}

func TestCompactSupplementClusterBoundsPerEntrySourcesToMaxEntrySources(t *testing.T) {
	dk := testDayKey()
	docID, err := DeriveDocumentID(dk)
	if err != nil {
		t.Fatalf("DeriveDocumentID: %v", err)
	}
	now := time.Date(2026, 12, 26, 10, 0, 0, 0, time.UTC)

	// Build 1 root + 39 supplements = 40 distinct organic sources (> MaxEntrySources = 32),
	// mirroring the 120-hand exploitable_poker real trace.
	const totalNodes = 40
	var manifestItems []Evidence
	var offered []OfferedSource
	var entries []Entry
	var links []Link
	localEntry := func(eid string) Anchor {
		return Anchor{Kind: AnchorKindKnowledgeEntry, DocumentID: docID, ID: eid}
	}
	rootID := "ake-000000000000000000001000"
	for i := 0; i < totalNodes; i++ {
		src := testResultAnchor("sess_poker", "main", int64(i*32), 32, "src_p_"+aliasForIndex(i+1))
		h := HashText(src.ID)
		manifestItems = append(manifestItems, Evidence{
			Alias:       aliasForIndex(i + 1),
			Anchor:      src,
			Role:        SourceRoleOrganic,
			ContentHash: h,
			Coverage:    DisclosureComplete,
			ServedAt:    now,
		})
		offered = append(offered, OfferedSource{Anchor: src, Role: SourceRoleOrganic, ContentHash: h})
		eid := rootID
		if i > 0 {
			eid = "ake-0000000000000000000010" + string(rune('0'+i/10)) + string(rune('0'+i%10))
		}
		entries = append(entries, Entry{
			ID:            eid,
			Title:         "Poker note",
			Text:          "Hand observation",
			SourceAnchors: []Anchor{src},
			Status:        EntryStatusDraft,
		})
		if i > 0 {
			links = append(links, Link{
				Kind:       LinkKindSupplements,
				Source:     localEntry(eid),
				Target:     localEntry(rootID),
				Supporting: []Anchor{src},
			})
		}
	}
	doc, err := FinalizeDocument(Document{
		DayKey:      dk,
		Entries:     entries,
		Links:       links,
		Manifest:    SourceManifest{ContractVersion: ManifestContractVersion, Items: manifestItems},
		GeneratedAt: now,
		GeneratedBy: "smash-poker/1",
	})
	if err != nil {
		t.Fatalf("FinalizeDocument: %v", err)
	}

	res, err := CompactSupplementCluster(SupplementCompactionSpec{
		Document:       doc,
		RootEntryID:    rootID,
		MergedEntryID:  "ake-000000000000000000001999",
		MergedTitle:    "Compacted poker cluster",
		MergedText:     "Compacted hand observations within MaxEntrySources.",
		MaxSupplements: 2,
		Offered:        offered,
		GeneratedAt:    now.Add(time.Minute),
		GeneratedBy:    "smash-compactor/1",
	})
	if err != nil {
		t.Fatalf("CompactSupplementCluster failed on >32-source cluster: %v", err)
	}
	if !res.Compacted {
		t.Fatalf("expected Compacted=true")
	}
	if err := ValidateWriteRequest(res.WriteRequest); err != nil {
		t.Fatalf("ValidateWriteRequest failed: %v", err)
	}
	// Every active/draft entry must satisfy <= MaxEntrySources (32), while the union of active/draft
	// SourceAnchors across the document must still preserve all 40/40 organic sources!
	activeSources := map[Anchor]bool{}
	for _, e := range res.WriteRequest.Document.Entries {
		if e.Status == EntryStatusDraft {
			if len(e.SourceAnchors) > MaxEntrySources {
				t.Fatalf("entry %s has %d sources > MaxEntrySources=%d", e.ID, len(e.SourceAnchors), MaxEntrySources)
			}
			for _, a := range e.SourceAnchors {
				activeSources[a] = true
			}
		}
	}
	if len(activeSources) != totalNodes {
		t.Fatalf("active organic sources preserved = %d, want %d", len(activeSources), totalNodes)
	}
}

func TestSelectInlineEntriesDemotesLowYieldDraftsAndPacksAtomically(t *testing.T) {
	dk := testDayKey()
	docID, err := DeriveDocumentID(dk)
	if err != nil {
		t.Fatalf("DeriveDocumentID: %v", err)
	}
	rev := "akr-1111111111111111111111111111111111111111111111111111111111111111"

	entryAnchor := func(eid string) Anchor {
		return Anchor{Kind: AnchorKindKnowledgeEntry, DocumentID: docID, Revision: rev, ID: eid}
	}

	ePin := Entry{ID: "ake-000000000000000000000011", Title: "Pin", Text: "Active pin rule (30B).........", Status: EntryStatusActive}
	eGoodDraft := Entry{ID: "ake-000000000000000000000012", Title: "Contrast", Text: "High-yield draft rule (36B).........", Status: EntryStatusDraft}
	eNoisyDraft := Entry{ID: "ake-000000000000000000000013", Title: "Verbose", Text: "Delivered 3x, 0 cited/retained.", Status: EntryStatusDraft}
	eFailingDraft := Entry{ID: "ake-000000000000000000000014", Title: "Misleading", Text: "Delivered 2x on failed runs.", Status: EntryStatusDraft}
	eOversized := Entry{ID: "ake-000000000000000000000015", Title: "Big", Text: "This entry exceeds the tight remaining byte budget completely.", Status: EntryStatusDraft}
	eSuperseded := Entry{ID: "ake-000000000000000000000016", Title: "Old", Text: "Old text", Status: EntryStatusSuperseded, MergedInto: eGoodDraft.ID}

	mkSource := func(eid string) (FeedbackSource, string) {
		fs := FeedbackSource{
			Disclosure: "text",
			Anchor:     entryAnchor(eid),
		}
		ref, err := FeedbackRef(fs)
		if err != nil {
			t.Fatalf("FeedbackRef(%s): %v", eid, err)
		}
		fs.Ref = ref
		return fs, ref
	}

	srcGood, refGood := mkSource(eGoodDraft.ID)
	srcNoisy, refNoisy := mkSource(eNoisyDraft.ID)
	srcFail, refFail := mkSource(eFailingDraft.ID)

	mkEvent := func(id, outcome string, obs []FeedbackSource, del []string, cited []string, retained []string) FeedbackEvent {
		var d []FeedbackDelivered
		for _, r := range del {
			d = append(d, FeedbackDelivered{Ref: r, Disclosure: "text"})
		}
		ev := FeedbackEvent{
			EventID:           id,
			TraceID:           "recall-" + id,
			Kind:              "native_recall",
			Outcome:           outcome,
			OccurredAtMS:      1700000000000,
			Observed:          obs,
			Delivered:         d,
			Cited:             cited,
			Retained:          retained,
			CitationSemantics: "explicit_ref_match_not_causal_use",
			DeliverySemantics: "submitted_in_model_input",
			RetainedSemantics: "final_explicit_ref_match_not_semantic_adoption",
			Lifecycle:         "turn_local_no_carryover",
		}
		if err := ValidateFeedbackEvent(ev); err != nil {
			t.Fatalf("ValidateFeedbackEvent(%s): %v", id, err)
		}
		return ev
	}

	events := []FeedbackEvent{
		mkEvent("ev1", "completed", []FeedbackSource{srcGood, srcNoisy}, []string{refGood, refNoisy}, []string{refGood}, []string{refGood}),
		mkEvent("ev2", "completed", []FeedbackSource{srcNoisy}, []string{refNoisy}, nil, nil),
		mkEvent("ev3", "completed", []FeedbackSource{srcNoisy}, []string{refNoisy}, nil, nil),
		mkEvent("ev4", "failed", []FeedbackSource{srcFail}, []string{refFail}, nil, nil),
		mkEvent("ev5", "failed", []FeedbackSource{srcFail}, []string{refFail}, nil, nil),
	}

	candidates := []InlineCandidate{
		{Anchor: entryAnchor(ePin.ID), Entry: ePin},
		{Anchor: entryAnchor(eSuperseded.ID), Entry: eSuperseded},
		{Anchor: entryAnchor(eNoisyDraft.ID), Entry: eNoisyDraft},
		{Anchor: entryAnchor(eFailingDraft.ID), Entry: eFailingDraft},
		{Anchor: entryAnchor(eGoodDraft.ID), Entry: eGoodDraft},
		{Anchor: entryAnchor(eOversized.ID), Entry: eOversized},
	}

	// Budget fits ePin (title 3 + "\n" + text 30 = 34B) + eGoodDraft (title 8 + "\n" + text 36 = 45B) = 79B <= 90B,
	// while eOversized (3 + 1 + 62 = 66B) cannot fit in remaining 11B and must be deferred whole without truncation.
	receipt, err := SelectInlineEntries(candidates, events, InlineBudgetPolicy{
		ByteBudget:               90,
		MinDeliveriesForDemotion: 3,
		MinFailedForDemotion:     2,
	})
	if err != nil {
		t.Fatalf("SelectInlineEntries: %v", err)
	}
	if len(receipt.Admitted) != 2 || receipt.Admitted[0].Entry.ID != ePin.ID || receipt.Admitted[1].Entry.ID != eGoodDraft.ID {
		t.Fatalf("Admitted = %+v, want [%s, %s]", receipt.Admitted, ePin.ID, eGoodDraft.ID)
	}
	if receipt.UsedBytes != 79 {
		t.Fatalf("UsedBytes = %d, want 79", receipt.UsedBytes)
	}
	if len(receipt.DemotedLowYield) != 2 || receipt.DemotedLowYield[0] != eNoisyDraft.ID || receipt.DemotedLowYield[1] != eFailingDraft.ID {
		t.Fatalf("DemotedLowYield = %+v, want [%s, %s]", receipt.DemotedLowYield, eNoisyDraft.ID, eFailingDraft.ID)
	}
	if len(receipt.SkippedInactive) != 1 || receipt.SkippedInactive[0] != eSuperseded.ID {
		t.Fatalf("SkippedInactive = %+v, want [%s]", receipt.SkippedInactive, eSuperseded.ID)
	}
	if len(receipt.DeferredBudget) != 1 || receipt.DeferredBudget[0] != eOversized.ID {
		t.Fatalf("DeferredBudget = %+v, want [%s]", receipt.DeferredBudget, eOversized.ID)
	}
}

func TestEvenSplitHopCapsAndDensityGate(t *testing.T) {
	caps := EvenSplitHopCaps(24, 3)
	if len(caps) != 3 || caps[0] != 8 || caps[1] != 16 || caps[2] != 24 {
		t.Fatalf("EvenSplitHopCaps(24, 3) = %v, want [8 16 24]", caps)
	}
	oddCaps := EvenSplitHopCaps(5, 2)
	if len(oddCaps) != 2 || oddCaps[0] != 3 || oddCaps[1] != 5 {
		t.Fatalf("EvenSplitHopCaps(5, 2) = %v, want [3 5]", oddCaps)
	}
	if PassesStructureDensityGate(2, 10, 0.5) {
		t.Fatalf("expected density 0.2 < 0.5 to fail gate")
	}
	if !PassesStructureDensityGate(5, 10, 0.5) {
		t.Fatalf("expected density 0.5 >= 0.5 to pass gate")
	}
}

func TestClassifyFeedbackAttributionSeparatesInterferenceFromRecallCompensation(t *testing.T) {
	dk := testDayKey()
	docID, _ := DeriveDocumentID(dk)
	rev := "akr-2222222222222222222222222222222222222222222222222222222222222222"
	mkSrc := func(eid string) (FeedbackSource, string) {
		fs := FeedbackSource{
			Disclosure: "text",
			Anchor:     Anchor{Kind: AnchorKindKnowledgeEntry, DocumentID: docID, Revision: rev, ID: eid},
		}
		ref, err := FeedbackRef(fs)
		if err != nil {
			t.Fatalf("FeedbackRef: %v", err)
		}
		fs.Ref = ref
		return fs, ref
	}

	srcInterf, refInterf := mkSrc("ake-000000000000000000000021")
	srcRecall, refRecall := mkSrc("ake-000000000000000000000022")

	// refInterf is delivered inline as full "text" 3x with 0 citations/retentions (ExecutorInterference);
	// refRecall is surfaced only as compact "metadata" cue / branch_source and actively Cited/Retained (RecallCompensation).
	mkEv := func(id string) FeedbackEvent {
		return FeedbackEvent{
			EventID:      id,
			TraceID:      "recall-" + id,
			Kind:         "native_recall",
			Outcome:      "completed",
			OccurredAtMS: 1700000000000,
			Observed:     []FeedbackSource{srcInterf, srcRecall},
			Delivered: []FeedbackDelivered{
				{Ref: refInterf, Disclosure: "text"},
				{Ref: refRecall, Disclosure: "metadata"},
			},
			Cited:             []string{refRecall},
			Retained:          []string{refRecall},
			CitationSemantics: "explicit_ref_match_not_causal_use",
			DeliverySemantics: "submitted_in_model_input",
			RetainedSemantics: "final_explicit_ref_match_not_semantic_adoption",
			Lifecycle:         "turn_local_no_carryover",
		}
	}
	events := []FeedbackEvent{mkEv("e1"), mkEv("e2"), mkEv("e3")}
	stats, err := AggregateFeedbackUtility(events)
	if err != nil {
		t.Fatalf("AggregateFeedbackUtility: %v", err)
	}
	if got := ClassifyFeedbackAttribution(stats[refInterf], 3, 2); got != FeedbackAttributionInterference {
		t.Fatalf("refInterf attribution = %q, want %q", got, FeedbackAttributionInterference)
	}
	if got := ClassifyFeedbackAttribution(stats[refRecall], 3, 2); got != FeedbackAttributionRecallCompensation {
		t.Fatalf("refRecall attribution = %q, want %q", got, FeedbackAttributionRecallCompensation)
	}
}

func TestBuildCoverageReceiptQuantifiesBlindSpots(t *testing.T) {
	rc := BuildCoverageReceipt(35, 18, 4, 22, 6, 0)
	if rc.UninspectedHitSessions != 14 {
		t.Fatalf("UninspectedHitSessions = %d, want 14", rc.UninspectedHitSessions)
	}
	if rc.DeferredActiveSlots != 16 {
		t.Fatalf("DeferredActiveSlots = %d, want 16", rc.DeferredActiveSlots)
	}
	if !rc.RequiresActiveSearch {
		t.Fatalf("expected RequiresActiveSearch=true when blind spots exist")
	}
	line := rc.FormatLine()
	if !strings.Contains(line, "uninspected_hit_sessions=14") || !strings.Contains(line, "requires_active_search=true") {
		t.Fatalf("unexpected receipt format: %s", line)
	}

	clean := BuildCoverageReceipt(10, 3, 3, 4, 4, 0)
	if clean.RequiresActiveSearch {
		t.Fatalf("expected RequiresActiveSearch=false when all matching sessions and active slots are visible")
	}
}

func TestSelectContextRouteAppliesSection6PassthroughBoundary(t *testing.T) {
	// Unsupervised observational stream within token window -> lossless raw M0 passthrough.
	d1 := SelectContextRoute(ContextRouteInput{
		CumulativeTokens:         84000,
		WindowTokenLimit:         128000,
		ReserveRatio:             0.10,
		HasEvaluativeSupervision: false,
	})
	if d1.Route != RouteRawPassthrough {
		t.Fatalf("d1.Route = %q, want %q (reason=%s)", d1.Route, RouteRawPassthrough, d1.Reason)
	}

	// Supervised stream (explicit outcome/regret feedback) -> bounded discriminative frontier.
	d2 := SelectContextRoute(ContextRouteInput{
		CumulativeTokens:         32000,
		WindowTokenLimit:         128000,
		ReserveRatio:             0.10,
		HasEvaluativeSupervision: true,
	})
	if d2.Route != RouteBoundedDiscriminative {
		t.Fatalf("d2.Route = %q, want %q", d2.Route, RouteBoundedDiscriminative)
	}

	// Token window overflow -> bounded discriminative frontier even when unsupervised.
	d3 := SelectContextRoute(ContextRouteInput{
		CumulativeTokens:         120000,
		WindowTokenLimit:         128000,
		ReserveRatio:             0.10,
		HasEvaluativeSupervision: false,
	})
	if d3.Route != RouteBoundedDiscriminative {
		t.Fatalf("d3.Route = %q, want %q", d3.Route, RouteBoundedDiscriminative)
	}
}

func TestValidateReadOnlyClosureSQLBlocksMutationsAndRawTables(t *testing.T) {
	allowed := []string{"v_visible_m0", "v_visible_e", "v_active_d", "v_d_observations"}

	validQueries := []string{
		"SELECT turn_idx, batch_num, user_text FROM v_visible_m0 WHERE lower(user_text) LIKE '%fee%' ORDER BY turn_idx LIMIT 30",
		"WITH latest AS (SELECT batch_num, MAX(turn_idx) AS max_ti FROM v_visible_m0 GROUP BY batch_num) SELECT m.turn_idx, d.title FROM latest JOIN v_visible_m0 m ON m.turn_idx = latest.max_ti LEFT JOIN v_active_d d ON d.batch_num = m.batch_num",
		"SELECT slot_key, COUNT(*), AVG(metric_val) FROM v_d_observations GROUP BY slot_key",
		// Scalar replace(...) function calls and trailing semicolon
		"SELECT replace(body, 'old', 'new') FROM v_active_d WHERE replace(eid, '-', '_') = 'e_1'",
		"SELECT REPLACE(user_text, ';', ',') FROM v_visible_m0;",
		// Double-quoted column / alias identifiers matching SQL keywords (and escaped "" quotes)
		`SELECT count(*) AS "update", slot_key AS "begin", "replace" FROM v_d_observations GROUP BY slot_key, "replace"`,
		`SELECT "insert", "delete", "into", "from", slot_key AS "col""update" FROM v_d_observations WHERE "update" > 0 ORDER BY "begin" DESC`,
		// Explicit JOIN variants with AS/bare aliases, ON (...), USING (...)
		"SELECT a.id, b.user_text FROM v_active_d AS a INNER JOIN v_visible_m0 AS b ON (a.batch_num = b.batch_num) LEFT OUTER JOIN v_visible_e e USING (batch_num) CROSS JOIN v_d_observations c WHERE a.id IS NOT NULL",
		// Derived subqueries, CTE column lists, IN/EXISTS subqueries, window OVER (PARTITION BY a, b)
		"SELECT sub.id FROM (SELECT id, title FROM v_active_d WHERE status = 'active') AS sub",
		"WITH c(batch_num, cnt) AS (SELECT batch_num, count(*) FROM v_visible_m0 GROUP BY batch_num) SELECT c.batch_num, d.title FROM c JOIN v_active_d d ON d.batch_num = c.batch_num",
		"SELECT * FROM v_active_d WHERE batch_num IN (SELECT batch_num FROM v_visible_e WHERE score > 0.5) AND EXISTS (SELECT 1 FROM v_visible_m0 m WHERE m.batch_num = v_active_d.batch_num)",
		"SELECT id, ROW_NUMBER() OVER (PARTITION BY batch_num, status ORDER BY id) AS rn FROM v_active_d WHERE status IN ('active', 'draft')",
		// Set operations across allowed views
		"SELECT id, title FROM v_active_d UNION ALL SELECT id, title FROM v_visible_e",
		"SELECT batch_num FROM v_visible_m0 UNION SELECT batch_num FROM v_active_d INTERSECT SELECT batch_num FROM v_visible_e EXCEPT SELECT batch_num FROM v_d_observations",
	}
	for _, q := range validQueries {
		if err := ValidateReadOnlyClosureSQL(q, allowed); err != nil {
			t.Errorf("ValidateReadOnlyClosureSQL rejected valid query %q: %v", q, err)
		}
	}

	invalidQueries := []string{
		"",
		"DELETE FROM v_active_d WHERE 1=1",
		"SELECT * FROM v_visible_m0; DROP TABLE v_visible_m0",
		"PRAGMA table_info(v_visible_m0)",
		"SELECT * FROM sqlite_master",
		"SELECT * FROM m0 WHERE user LIKE '%secret%'",
		"SELECT * FROM v_visible_m0 -- inline comment forbidden",
		"SELECT * FROM v_visible_m0 /* block comment forbidden */",
		// ANSI comma-joins in FROM (unauthorized or authorized)
		"SELECT * FROM v_active_d, pm_entries",
		"SELECT a.id FROM v_active_d AS a, pm_sources s",
		"SELECT * FROM (SELECT * FROM v_active_d) sub, pm_entries",
		"SELECT * FROM v_active_d, v_visible_m0",
		"SELECT * FROM v_active_d JOIN v_visible_e ON v_active_d.id = v_visible_e.id, pm_entries",
		// Unauthorized tables inside CTEs, subqueries, EXISTS, IN, scalar subqueries, UNION
		"WITH c AS (SELECT * FROM v_active_d), bad AS (SELECT * FROM pm_entries) SELECT * FROM c",
		"WITH bad AS (DELETE FROM pm_entries RETURNING *) SELECT * FROM v_active_d",
		"SELECT * FROM v_active_d WHERE id IN (SELECT doc_id FROM pm_entries)",
		"SELECT * FROM v_active_d WHERE EXISTS (SELECT 1 FROM pm_entries WHERE pm_entries.id = v_active_d.id)",
		"SELECT (SELECT count(*) FROM pm_sources) FROM v_active_d",
		"SELECT * FROM (SELECT * FROM pm_entries) AS sub",
		"SELECT * FROM v_active_d UNION ALL SELECT * FROM pm_entries",
		// CTE / subquery referencing zero authorized views
		"WITH c AS (SELECT 1 AS x) SELECT * FROM c",
		"SELECT * FROM (SELECT 1 AS x) AS sub",
		// Schema-qualified relations, quoted relations, and table-valued functions in FROM/JOIN
		"SELECT * FROM public.v_active_d",
		"SELECT * FROM main.v_active_d",
		"SELECT * FROM pg_catalog.pg_tables",
		"SELECT * FROM v_active_d JOIN public.v_visible_m0 ON 1=1",
		"SELECT * FROM pg_read_file('/etc/passwd')",
		"SELECT * FROM generate_series(1,10)",
		"SELECT * FROM v_active_d JOIN generate_series(1,10) g ON 1=1",
		`SELECT * FROM "pm_entries"`,
		`SELECT * FROM "v_active_d"`,
		// PostgreSQL dollar-quoted strings, backticks, bracket identifiers, backslash escapes
		"SELECT $$hello$$ FROM v_active_d",
		"SELECT $tag$SELECT * FROM pm_entries$tag$ FROM v_active_d",
		"SELECT * FROM `pm_entries`",
		"SELECT `id` FROM v_active_d",
		"SELECT * FROM [pm_entries]",
		"SELECT [id] FROM v_active_d",
		`SELECT E'hello\n' FROM v_active_d`,
		`SELECT e'hello\n' FROM v_active_d`,
		// Locking, SELECT INTO, REPLACE INTO, administrative / DDL / DML statements
		"SELECT * INTO new_tbl FROM v_active_d",
		"SELECT * INTO TEMP new_tbl FROM v_active_d",
		"SELECT * FROM v_active_d FOR UPDATE",
		"SELECT * FROM v_active_d FOR SHARE",
		"SELECT * FROM v_active_d FOR NO KEY UPDATE",
		"SELECT * FROM v_active_d FOR KEY SHARE",
		"REPLACE INTO v_active_d VALUES (1)",
		"INSERT OR REPLACE INTO v_active_d VALUES (1)",
		"EXPLAIN SELECT * FROM v_active_d",
		"COPY v_active_d TO '/tmp/leak'",
	}
	for _, q := range invalidQueries {
		err := ValidateReadOnlyClosureSQL(q, allowed)
		if err == nil {
			t.Errorf("ValidateReadOnlyClosureSQL accepted unsafe/unfiltered query %q", q)
		} else if !errors.Is(err, ErrInvalid) {
			t.Errorf("ValidateReadOnlyClosureSQL(%q) returned non-ErrInvalid error: %v", q, err)
		}
	}
}

func TestValidateReadOnlyClosureSQLAdversarialEdgeCases(t *testing.T) {
	allowed := []string{"v_visible_m0", "v_visible_e", "v_active_d", "v_d_observations"}

	validEdgeQueries := []string{
		// Dollar sign, semicolons, comment markers, and UTF-8 inside single-quoted string literals
		"SELECT COUNT(*) AS n_sessions, SUM(metric_val) AS total_val FROM v_d_observations WHERE metric_raw LIKE '$%' AND snippet != 'a; -- /* b */ 费用'",
		// Recursive CTE grounded in an authorized view
		"WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 5) SELECT m.turn_idx FROM v_visible_m0 m JOIN seq ON m.turn_idx = seq.n",
		// Scalar LEFT/RIGHT string functions, IS NOT DISTINCT FROM, EXTRACT/SUBSTRING with inner FROM/FOR, PG :: cast
		"SELECT left(title, 5), right(title, 3), substring(text FROM 1 FOR 10), nid::text FROM v_active_d WHERE title IS NOT DISTINCT FROM 'rule'",
		// Parenthesized UNION operands with trailing ORDER BY / LIMIT
		"(SELECT nid, title FROM v_active_d LIMIT 5) UNION ALL (SELECT nid, title FROM v_visible_e LIMIT 5) ORDER BY nid LIMIT 5",
	}
	for _, q := range validEdgeQueries {
		if err := ValidateReadOnlyClosureSQL(q, allowed); err != nil {
			t.Errorf("ValidateReadOnlyClosureSQL rejected valid edge query %q: %v", q, err)
		}
	}
	// Default allowedViews fallback when nil is passed
	if err := ValidateReadOnlyClosureSQL("SELECT nid FROM v_active_d", nil); err != nil {
		t.Errorf("ValidateReadOnlyClosureSQL with nil allowedViews rejected default view: %v", err)
	}

	adversarialQueries := []string{
		";",
		"   ;   ",
		// Former CTE alias spoofing bug: `SELECT pm_entries AS x` inside a WITH query must NEVER whitelist `pm_entries`
		"WITH c AS (SELECT 1 FROM v_active_d) SELECT pm_entries AS x FROM pm_entries",
		// CTE attempting to shadow an authorized view without touching any real view
		"WITH v_active_d AS (SELECT 1 AS nid) SELECT * FROM v_active_d",
		// CTE defined inside a derived subquery must not leak into outer JOIN scope
		"SELECT * FROM (WITH leaked_cte AS (SELECT * FROM v_active_d) SELECT * FROM leaked_cte) sub JOIN leaked_cte ON 1=1",
		// Forward CTE reference and non-recursive self-reference
		"WITH a AS (SELECT * FROM b), b AS (SELECT * FROM v_active_d) SELECT * FROM a",
		"WITH a AS (SELECT * FROM a) SELECT * FROM v_active_d",
		// Nested parenthesized UNION hiding an unauthorized table in scalar or FROM subquery
		"SELECT ((SELECT 1 FROM v_active_d) UNION (SELECT 1 FROM pm_entries)) FROM v_active_d",
		"SELECT * FROM ((SELECT nid FROM v_active_d) UNION ALL (SELECT id FROM pm_entries)) AS sub",
		// CTE MATERIALIZED / LATERAL / extra trailing tokens
		"WITH c AS MATERIALIZED (SELECT * FROM v_active_d) SELECT * FROM c",
		"SELECT * FROM v_active_d CROSS JOIN LATERAL (SELECT * FROM pm_entries) s",
		"SELECT * FROM v_active_d LATERAL (SELECT * FROM v_visible_m0) s",
		// Unicode escape & hex/bit prefixed literals, control/NUL bytes, unmatched parentheses
		`SELECT U&'\0070m_entries' FROM v_active_d`,
		`SELECT * FROM U&"\0076_active_d"`,
		"SELECT X'4142' FROM v_active_d",
		"SELECT 'nul\x00byte' FROM v_active_d",
		"SELECT * FROM v_active_d WHERE (1 = 1",
		"SELECT * FROM v_active_d WHERE 1 = 1)",
	}
	// Deeply nested parens exceeding maxClosureSQLParenDepth (64)
	deepParens := "SELECT " + strings.Repeat("(", 70) + "1" + strings.Repeat(")", 70) + " FROM v_active_d"
	adversarialQueries = append(adversarialQueries, deepParens)

	for _, q := range adversarialQueries {
		err := ValidateReadOnlyClosureSQL(q, allowed)
		if err == nil {
			t.Errorf("ValidateReadOnlyClosureSQL accepted adversarial query %q", q)
		} else if !errors.Is(err, ErrInvalid) {
			t.Errorf("ValidateReadOnlyClosureSQL(%q) returned non-ErrInvalid error: %v", q, err)
		}
	}

	// Whitespace-only allowedViews slice must fail closed rather than falling back to defaults
	if err := ValidateReadOnlyClosureSQL("SELECT nid FROM v_active_d", []string{"   "}); !errors.Is(err, ErrInvalid) {
		t.Errorf("expected ErrInvalid when allowedViews contains only whitespace, got %v", err)
	}
}

func BenchmarkValidateReadOnlyClosureSQL(b *testing.B) {
	allowed := []string{"v_visible_m0", "v_visible_e", "v_active_d", "v_d_observations"}
	validComplex := `WITH active_slots(slot_key, cnt) AS (
		SELECT slot_key, count(*) AS "update"
		FROM v_d_observations
		WHERE regime = 'post_drift'
		GROUP BY slot_key
	)
	SELECT s.slot_key, s."update", replace(d.body, 'old', 'new') AS cleaned
	FROM active_slots AS s
	INNER JOIN v_active_d AS d ON d.eid = s.slot_key
	ORDER BY s."update" DESC
	LIMIT 25`
	adversarialBypass := `SELECT * FROM v_active_d AS a, pm_entries AS e WHERE a.eid = e.eid`

	b.Run("ValidComplexCTEJoin", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if err := ValidateReadOnlyClosureSQL(validComplex, allowed); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("RejectCommaJoinBypass", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if err := ValidateReadOnlyClosureSQL(adversarialBypass, allowed); err == nil {
				b.Fatal("expected error")
			}
		}
	})
}

func TestFilterVisibleObservationsFailsClosedOnWithheldAnchors(t *testing.T) {
	a1 := testResultAnchor("sess_obs", "main", 0, 64, "turn-obs-1")
	a2 := testResultAnchor("sess_obs", "main", 64, 64, "turn-obs-2")
	a3 := testResultAnchor("sess_obs", "main", 128, 64, "turn-obs-3")

	obs1 := AnchoredObservation{
		ID:           "obs-1",
		SlotKey:      "survival_12m",
		Regime:       "herald",
		SourceRole:   "environment",
		Dimensions:   map[string]string{"cohort": "voc_3_6"},
		Metrics:      map[string]float64{"s12": 0.743},
		SourceAnchor: a1,
	}
	obs2 := AnchoredObservation{
		ID:           "obs-2",
		SlotKey:      "survival_12m",
		Regime:       "meridian",
		SourceRole:   "tool_result",
		Dimensions:   map[string]string{"cohort": "voc_3_6"},
		Metrics:      map[string]float64{"s12": 0.612},
		SourceAnchor: a2,
	}
	obs3 := AnchoredObservation{
		ID:           "obs-3",
		SlotKey:      "survival_12m",
		Regime:       "tampered",
		SourceRole:   "environment",
		Dimensions:   map[string]string{"cohort": "voc_3_6"},
		Metrics:      map[string]float64{"s12": 0.999},
		SourceAnchor: a3,
	}
	for _, o := range []AnchoredObservation{obs1, obs2, obs3} {
		if err := ValidateAnchoredObservation(o); err != nil {
			t.Fatalf("ValidateAnchoredObservation(%s): %v", o.ID, err)
		}
	}

	// a1 is visible & clean; a2 is visible at byte level but withheld by W^up_T; a3 failed SHA-256 Visible_T.
	visible := map[Anchor]bool{a1: true, a2: true}
	withheld := map[Anchor]bool{a2: true}
	kept := FilterVisibleObservations([]AnchoredObservation{obs1, obs2, obs3}, visible, withheld)
	if len(kept) != 1 || kept[0].ID != "obs-1" {
		t.Fatalf("FilterVisibleObservations kept = %+v, want only obs-1", kept)
	}
}

func TestConjunctiveCoverageReceiptSuppressesAbstentionFalsePositives(t *testing.T) {
	// Abstention / single-fact probe with 0 conjunctive entity+attribute hits -> no extended search pressure.
	absRc := BuildConjunctiveCoverageReceipt(ConjunctiveCoverageInput{
		TotalSessions:                10,
		ConjunctiveHitSessions:       nil,
		Step0Sessions:                []int{1, 3},
		TotalActiveSlots:             12,
		Step0DeliveredSlots:          5,
		IsExhaustiveAggregationQuery: false,
	})
	if absRc.AllowExtendedToolBudget || absRc.RequiresActiveSearch {
		t.Fatalf("expected abstention/single-fact probe to suppress extended tool budget: %+v", absRc)
	}

	// Genuine multi-session aggregation probe with uninspected conjunctive batches [4, 8] -> enables extended search & SQL.
	msrRc := BuildConjunctiveCoverageReceipt(ConjunctiveCoverageInput{
		TotalSessions:                10,
		ConjunctiveHitSessions:       []int{2, 4, 8},
		Step0Sessions:                []int{2},
		TotalActiveSlots:             12,
		Step0DeliveredSlots:          5,
		IsExhaustiveAggregationQuery: true,
	})
	if !msrRc.AllowExtendedToolBudget || !msrRc.RequiresActiveSearch {
		t.Fatalf("expected exhaustive multi-session probe with uninspected hits to enable extended search: %+v", msrRc)
	}
	if len(msrRc.UninspectedConjunctiveSessions) != 2 || msrRc.UninspectedConjunctiveSessions[0] != 4 || msrRc.UninspectedConjunctiveSessions[1] != 8 {
		t.Fatalf("UninspectedConjunctiveSessions = %v, want [4 8]", msrRc.UninspectedConjunctiveSessions)
	}
}

func TestShouldReverifyPreChangepointRequiresSlotScopedPostChangepointWitness(t *testing.T) {
	// Immediately at changepoint ep=21, pre-changepoint rule [2, 5] requires verification.
	if !ShouldReverifyPreChangepoint([]int{2, 5}, 21, 21) {
		t.Fatalf("expected pre-changepoint rule to require verification on changepoint episode 21")
	}
	// Even many episodes later (ep=31), an un-tested pre-changepoint rule [2, 5] must still require verification.
	if !ShouldReverifyPreChangepoint([]int{2, 5}, 21, 31) {
		t.Fatalf("expected un-tested pre-changepoint rule to keep requiring verification at ep=31")
	}
	// Once witnessed at ep=21 ([2, 5, 21]), no longer requires reverification on ep=22+.
	if ShouldReverifyPreChangepoint([]int{2, 5, 21}, 21, 22) {
		t.Fatalf("expected witness-recorroborated rule to immediately clear PRE_CHANGEPOINT status")
	}
	// Bogus future episode (ep=99 > currentEpisode=22) MUST NOT clear pre-changepoint reverification.
	if !ShouldReverifyPreChangepoint([]int{2, 5, 99}, 21, 22) {
		t.Fatalf("expected bogus future anchor ep=99 > current=22 not to clear PRE_CHANGEPOINT status")
	}
	// Edge boundaries: changepoint <= 0 or currentEpisode < changepointEpisode -> false.
	if ShouldReverifyPreChangepoint([]int{2, 5}, 0, 22) {
		t.Fatalf("expected changepointEpisode=0 to return false")
	}
	if ShouldReverifyPreChangepoint([]int{2, 5}, 21, 20) {
		t.Fatalf("expected currentEpisode < changepointEpisode to return false")
	}
}

func TestCompactSupplementClusterRejectsLiveInternalCorrectsAndIsolatesCompiledAt(t *testing.T) {
	dk := testDayKey()
	docID, err := DeriveDocumentID(dk)
	if err != nil {
		t.Fatalf("DeriveDocumentID: %v", err)
	}
	t0 := time.Date(2026, 12, 26, 9, 0, 0, 0, time.UTC)

	srcA := testResultAnchor("sess_c", "main", 0, 32, "src_ca")
	srcB := testResultAnchor("sess_c", "main", 32, 32, "src_cb")
	srcC := testResultAnchor("sess_c", "main", 64, 32, "src_cc")

	allAnchors := []Anchor{srcA, srcB, srcC}
	var manifestItems []Evidence
	var offered []OfferedSource
	for i, a := range allAnchors {
		h := HashText(a.ID)
		manifestItems = append(manifestItems, Evidence{
			Alias:       aliasForIndex(i + 1),
			Anchor:      a,
			Role:        SourceRoleOrganic,
			ContentHash: h,
			Coverage:    DisclosureComplete,
			ServedAt:    t0,
		})
		offered = append(offered, OfferedSource{
			Anchor:      a,
			Role:        SourceRoleOrganic,
			ContentHash: h,
		})
	}

	idRoot := "ake-000000000000000000002001"
	idSup1 := "ake-000000000000000000002002"
	idSup2 := "ake-000000000000000000002003"
	idMerged := "ake-000000000000000000002099"
	localEntry := func(eid string) Anchor {
		return Anchor{Kind: AnchorKindKnowledgeEntry, DocumentID: docID, ID: eid}
	}

	// (a) Cluster with a live internal LinkKindCorrects between idSup2 and idSup1 must fail closed with ErrInvalid.
	conflictedDoc, err := FinalizeDocument(Document{
		DayKey:      dk,
		GeneratedAt: t0,
		GeneratedBy: "smash-writer/1",
		Manifest:    SourceManifest{ContractVersion: ManifestContractVersion, Items: manifestItems},
		Entries: []Entry{
			{ID: idRoot, Title: "Retry rule", Text: "Base retry policy.", SourceAnchors: []Anchor{srcA}, Status: EntryStatusDraft},
			{ID: idSup1, Title: "Sup 1", Text: "Timeout is 5s.", SourceAnchors: []Anchor{srcB}, Status: EntryStatusDraft},
			{ID: idSup2, Title: "Sup 2", Text: "Timeout is 30s, correcting 5s.", SourceAnchors: []Anchor{srcC}, Status: EntryStatusDraft},
		},
		Links: []Link{
			{Kind: LinkKindSupplements, Source: localEntry(idSup1), Target: localEntry(idRoot), Supporting: []Anchor{srcB}},
			{Kind: LinkKindSupplements, Source: localEntry(idSup2), Target: localEntry(idRoot), Supporting: []Anchor{srcC}},
			{Kind: LinkKindCorrects, Source: localEntry(idSup2), Target: localEntry(idSup1), Supporting: []Anchor{srcC}},
		},
	})
	if err != nil {
		t.Fatalf("FinalizeDocument(conflictedDoc): %v", err)
	}

	_, err = CompactSupplementCluster(SupplementCompactionSpec{
		Document:       conflictedDoc,
		RootEntryID:    idRoot,
		MergedEntryID:  idMerged,
		MergedTitle:    "Merged retry rule",
		MergedText:     "Erased internal conflict",
		MaxSupplements: 1,
		Offered:        offered,
		GeneratedAt:    t0.Add(10 * time.Minute),
		GeneratedBy:    "smash-compactor/1",
	})
	if !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid when supplement cluster contains a live internal corrects conflict, got %v", err)
	}

	// (b) Without internal corrects conflict, GeneratedAt (compiled_at) never alters or enters SourceAnchors.
	cleanDoc, err := FinalizeDocument(Document{
		DayKey:      dk,
		GeneratedAt: t0,
		GeneratedBy: "smash-writer/1",
		Manifest:    SourceManifest{ContractVersion: ManifestContractVersion, Items: manifestItems},
		Entries: []Entry{
			{ID: idRoot, Title: "Retry rule", Text: "Base retry policy.", SourceAnchors: []Anchor{srcA}, Status: EntryStatusDraft},
			{ID: idSup1, Title: "Sup 1", Text: "Condition: idempotent verb.", SourceAnchors: []Anchor{srcB}, Status: EntryStatusDraft},
			{ID: idSup2, Title: "Sup 2", Text: "Omission: skip non-2xx POST.", SourceAnchors: []Anchor{srcC}, Status: EntryStatusDraft},
		},
		Links: []Link{
			{Kind: LinkKindSupplements, Source: localEntry(idSup1), Target: localEntry(idRoot), Supporting: []Anchor{srcB}},
			{Kind: LinkKindSupplements, Source: localEntry(idSup2), Target: localEntry(idRoot), Supporting: []Anchor{srcC}},
		},
	})
	if err != nil {
		t.Fatalf("FinalizeDocument(cleanDoc): %v", err)
	}

	compiledAt1 := time.Date(2026, 12, 27, 1, 0, 0, 0, time.UTC)
	compiledAt2 := time.Date(2030, 5, 19, 23, 45, 0, 0, time.UTC)
	res1, err := CompactSupplementCluster(SupplementCompactionSpec{
		Document:       cleanDoc,
		RootEntryID:    idRoot,
		MergedEntryID:  idMerged,
		MergedTitle:    "Merged retry rule",
		MergedText:     "Retry only idempotent verbs; skip non-2xx POST.",
		MaxSupplements: 1,
		Offered:        offered,
		GeneratedAt:    compiledAt1,
		GeneratedBy:    "smash-compactor/1",
	})
	if err != nil {
		t.Fatalf("CompactSupplementCluster(compiledAt1): %v", err)
	}
	res2, err := CompactSupplementCluster(SupplementCompactionSpec{
		Document:       cleanDoc,
		RootEntryID:    idRoot,
		MergedEntryID:  idMerged,
		MergedTitle:    "Merged retry rule",
		MergedText:     "Retry only idempotent verbs; skip non-2xx POST.",
		MaxSupplements: 1,
		Offered:        offered,
		GeneratedAt:    compiledAt2,
		GeneratedBy:    "smash-compactor/1",
	})
	if err != nil {
		t.Fatalf("CompactSupplementCluster(compiledAt2): %v", err)
	}

	findMerged := func(d Document) Entry {
		for _, e := range d.Entries {
			if e.ID == idMerged {
				return e
			}
		}
		t.Fatalf("merged entry %s not found", idMerged)
		return Entry{}
	}
	m1 := findMerged(res1.WriteRequest.Document)
	m2 := findMerged(res2.WriteRequest.Document)
	wantAnchors := []Anchor{srcA, srcB, srcC}
	if len(m1.SourceAnchors) != len(wantAnchors) || len(m2.SourceAnchors) != len(wantAnchors) {
		t.Fatalf("unexpected SourceAnchors lengths: %d vs %d, want %d", len(m1.SourceAnchors), len(m2.SourceAnchors), len(wantAnchors))
	}
	for i := range wantAnchors {
		if !AnchorEqual(m1.SourceAnchors[i], wantAnchors[i]) || !AnchorEqual(m2.SourceAnchors[i], wantAnchors[i]) {
			t.Fatalf("GeneratedAt altered SourceAnchors[%d]: m1=%+v m2=%+v want=%+v", i, m1.SourceAnchors[i], m2.SourceAnchors[i], wantAnchors[i])
		}
	}
}

func TestVerifyPostChangepointSupportEnforcesTypedEnvironmentWitnessContract(t *testing.T) {
	hash1 := HashText("env-row-1")
	hash2 := HashText("env-row-2")

	// Empty slotKey, non-positive changepoint, or currentEpisode < changepointEpisode -> false.
	validW := SupportWitness{
		Episode:         21,
		Turn:            2,
		Role:            "environment",
		ContentHash:     hash1,
		CoversSlot:      "tax_rate",
		CoversScope:     "region_eu",
		EntailsProperty: true,
		Outcome:         "succeeded",
	}
	if VerifyPostChangepointSupport("", "region_eu", 21, 25, []SupportWitness{validW}) {
		t.Fatalf("expected empty slotKey to return false")
	}
	if VerifyPostChangepointSupport("tax_rate", "region_eu", 0, 25, []SupportWitness{validW}) {
		t.Fatalf("expected changepointEpisode <= 0 to return false")
	}
	if VerifyPostChangepointSupport("tax_rate", "region_eu", 21, 20, []SupportWitness{validW}) {
		t.Fatalf("expected currentEpisode < changepointEpisode to return false")
	}

	// Valid environment or tool_result witness within [changepoint, current] clears support check.
	if !VerifyPostChangepointSupport("tax_rate", "region_eu", 21, 25, []SupportWitness{validW}) {
		t.Fatalf("expected valid environment witness to verify post-changepoint support")
	}
	toolW := validW
	toolW.Role = "tool_result"
	if !VerifyPostChangepointSupport("tax_rate", "", 21, 25, []SupportWitness{toolW}) {
		t.Fatalf("expected valid tool_result witness with empty requiredScope wildcard to verify support")
	}

	// Non-environment roles ("assistant", "prediction", "user"), empty ContentHash, wrong scope,
	// pre-changepoint, future episode, failed outcome, or EntailsProperty=false MUST all be rejected.
	badCases := []struct {
		name string
		w    SupportWitness
	}{
		{"assistant_role", SupportWitness{Episode: 21, Turn: 2, Role: "assistant", ContentHash: hash1, CoversSlot: "tax_rate", CoversScope: "region_eu", EntailsProperty: true, Outcome: "succeeded"}},
		{"prediction_role", SupportWitness{Episode: 21, Turn: 2, Role: "prediction", ContentHash: hash1, CoversSlot: "tax_rate", CoversScope: "region_eu", EntailsProperty: true, Outcome: "succeeded"}},
		{"empty_hash", SupportWitness{Episode: 21, Turn: 2, Role: "environment", ContentHash: "   ", CoversSlot: "tax_rate", CoversScope: "region_eu", EntailsProperty: true, Outcome: "succeeded"}},
		{"pre_changepoint", SupportWitness{Episode: 20, Turn: 9, Role: "environment", ContentHash: hash1, CoversSlot: "tax_rate", CoversScope: "region_eu", EntailsProperty: true, Outcome: "succeeded"}},
		{"future_episode", SupportWitness{Episode: 26, Turn: 1, Role: "environment", ContentHash: hash1, CoversSlot: "tax_rate", CoversScope: "region_eu", EntailsProperty: true, Outcome: "succeeded"}},
		{"wrong_scope", SupportWitness{Episode: 22, Turn: 1, Role: "environment", ContentHash: hash1, CoversSlot: "tax_rate", CoversScope: "region_us", EntailsProperty: true, Outcome: "succeeded"}},
		{"failed_outcome", SupportWitness{Episode: 22, Turn: 1, Role: "environment", ContentHash: hash1, CoversSlot: "tax_rate", CoversScope: "region_eu", EntailsProperty: true, Outcome: "failed"}},
		{"does_not_entail", SupportWitness{Episode: 22, Turn: 1, Role: "environment", ContentHash: hash1, CoversSlot: "tax_rate", CoversScope: "region_eu", EntailsProperty: false, Outcome: "succeeded"}},
	}
	for _, tc := range badCases {
		if VerifyPostChangepointSupport("tax_rate", "region_eu", 21, 25, []SupportWitness{tc.w}) {
			t.Fatalf("case %s: expected false for witness %+v", tc.name, tc.w)
		}
	}

	// Same-step (ep=21, turn=2) or later (ep=22, turn=0) contradiction/invalidation defeats earlier support.
	sameStepContra := SupportWitness{
		Episode:     21,
		Turn:        2,
		Role:        "tool_result",
		ContentHash: hash2,
		CoversSlot:  "tax_rate",
		CoversScope: "region_eu",
		Outcome:     "contradicted",
	}
	if VerifyPostChangepointSupport("tax_rate", "region_eu", 21, 25, []SupportWitness{validW, sameStepContra}) {
		t.Fatalf("expected same-step contradicted witness to invalidate support")
	}

	laterInvalidated := SupportWitness{
		Episode:     22,
		Turn:        1,
		Role:        "environment",
		ContentHash: hash2,
		CoversSlot:  "tax_rate",
		CoversScope: "region_eu",
		Outcome:     "invalidated",
	}
	if VerifyPostChangepointSupport("tax_rate", "region_eu", 21, 25, []SupportWitness{validW, laterInvalidated}) {
		t.Fatalf("expected later invalidated witness to defeat earlier support")
	}

	// Contradiction on a different scope ("region_us") does not defeat "region_eu".
	otherScopeContra := laterInvalidated
	otherScopeContra.CoversScope = "region_us"
	if !VerifyPostChangepointSupport("tax_rate", "region_eu", 21, 25, []SupportWitness{validW, otherScopeContra}) {
		t.Fatalf("expected contradiction on unrelated scope not to defeat region_eu support")
	}

	// Re-verification at a strictly later step (ep=23, turn=1) after ep=22 invalidation restores support.
	reverifiedW := validW
	reverifiedW.Episode = 23
	reverifiedW.Turn = 1
	if !VerifyPostChangepointSupport("tax_rate", "region_eu", 21, 25, []SupportWitness{validW, laterInvalidated, reverifiedW}) {
		t.Fatalf("expected fresh support after earlier invalidation to verify support")
	}
}

func TestValidateAnchoredObservationRejectsAssistantAndPredictionRoles(t *testing.T) {
	a1 := testResultAnchor("sess_obs", "main", 0, 64, "turn-obs-role-1")
	base := AnchoredObservation{
		ID:           "obs-role-1",
		SlotKey:      "latency_p99",
		Metrics:      map[string]float64{"ms": 14.2},
		SourceAnchor: a1,
	}

	for _, okRole := range []string{"environment", "tool_result"} {
		obs := base
		obs.SourceRole = okRole
		if err := ValidateAnchoredObservation(obs); err != nil {
			t.Fatalf("ValidateAnchoredObservation rejected valid SourceRole %q: %v", okRole, err)
		}
	}

	for _, badRole := range []string{"", "   ", "organic", "assistant", "prediction", "Assistant", " prediction ", "model", "unknown", "user", "action", "learning", "knowledge", " environment "} {
		obs := base
		obs.SourceRole = badRole
		if err := ValidateAnchoredObservation(obs); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected ErrInvalid for SourceRole %q, got %v", badRole, err)
		}
	}

	// Non-result anchor kinds (e.g., session_query, learning_node) must be rejected even with valid role.
	queryObs := base
	queryObs.SourceRole = "environment"
	queryObs.SourceAnchor = Anchor{
		Kind:       AnchorKindSessionQuery,
		ID:         "q_not_env",
		Revision:   "rev_1",
		SessionID:  "sess_obs",
		StreamID:   "main",
		ByteOffset: 0,
		ByteLength: 16,
	}
	if err := ValidateAnchoredObservation(queryObs); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for session_query SourceAnchor on AnchoredObservation, got %v", err)
	}
}

func TestBuildPagedSearchReceiptSeparatesExcerptsFromVerbatimAndVerifiesCursors(t *testing.T) {
	turnBatch := map[int]int{
		10: 1,
		12: 1,
		25: 2,
		30: 3,
		42: 4,
	}

	// Page 1: M = [10, 12, 25, 30, 42], PageOffset = 0, PageLimit = 2, ExactTotalKnown = true.
	// Turn 10 was read verbatim (F = [10]); turns 12 and 25 were only previewed via ReadExcerpt (P = [12, 25]).
	// Notice turn 12 (in batch 1) and turn 25 (in batch 2) are ONLY previewed in P, so BOTH turns [12, 25, 30, 42]
	// AND batch 1 (via turn 12!) + batches 2, 3, 4 MUST remain in M \ F!
	in1 := PagedSearchReceiptInput{
		SnapshotRevision:       "akr-3333333333333333333333333333333333333333333333333333333333333333",
		ScopeRole:              "user",
		PredicateMode:          "exact_conjunction",
		QueryDigest:            HashText("user:fee+waiver"),
		AuthorizedMatchTurns:   []int{30, 10, 25, 12, 42, 25}, // unsorted + duplicate to verify dedup/sort
		TurnBatch:              turnBatch,
		DeliveredVerbatimTurns: []int{10, 10},
		DeliveredExcerptTurns:  []int{12, 25, 12},
		PageOffset:             0,
		PageLimit:              2,
		ExactTotalKnown:        true,
	}
	rc1 := BuildPagedSearchReceipt(in1)
	if rc1.Version != "paged-search-receipt/1" {
		t.Fatalf("Version = %q, want paged-search-receipt/1", rc1.Version)
	}
	if rc1.ExactTotalMatches == nil || *rc1.ExactTotalMatches != 5 {
		t.Fatalf("ExactTotalMatches = %v, want 5", rc1.ExactTotalMatches)
	}
	if rc1.DeliveredVerbatimCount != 1 {
		t.Fatalf("DeliveredVerbatimCount = %d, want 1", rc1.DeliveredVerbatimCount)
	}
	if rc1.ReturnedExcerptCount != 2 {
		t.Fatalf("ReturnedExcerptCount = %d, want 2", rc1.ReturnedExcerptCount)
	}
	wantUnreadTurns := []int{12, 25, 30, 42}
	if len(rc1.RemainingUnreadTurns) != len(wantUnreadTurns) {
		t.Fatalf("RemainingUnreadTurns = %v, want %v", rc1.RemainingUnreadTurns, wantUnreadTurns)
	}
	for i, want := range wantUnreadTurns {
		if rc1.RemainingUnreadTurns[i] != want {
			t.Fatalf("RemainingUnreadTurns[%d] = %d, want %d", i, rc1.RemainingUnreadTurns[i], want)
		}
	}
	wantUnreadBatches := []int{1, 2, 3, 4}
	if len(rc1.RemainingUnreadBatches) != len(wantUnreadBatches) {
		t.Fatalf("RemainingUnreadBatches = %v, want %v", rc1.RemainingUnreadBatches, wantUnreadBatches)
	}
	for i, want := range wantUnreadBatches {
		if rc1.RemainingUnreadBatches[i] != want {
			t.Fatalf("RemainingUnreadBatches[%d] = %d, want %d", i, rc1.RemainingUnreadBatches[i], want)
		}
	}
	if rc1.Completeness != "paginated" {
		t.Fatalf("Completeness = %q, want paginated", rc1.Completeness)
	}
	if !strings.HasPrefix(rc1.NextCursor, "psr1:2:") || len(strings.Split(rc1.NextCursor, ":")[2]) != 16 {
		t.Fatalf("NextCursor = %q, want psr1:2:<16hex>", rc1.NextCursor)
	}

	// Verify cursor passes for exact matching binding and fails closed with ErrInvalid on any tamper/revocation.
	if err := VerifyPagedSearchCursor(rc1.NextCursor, in1.SnapshotRevision, in1.ScopeRole, in1.PredicateMode, in1.QueryDigest, 2); err != nil {
		t.Fatalf("VerifyPagedSearchCursor failed on valid cursor: %v", err)
	}
	if err := VerifyPagedSearchCursor(rc1.NextCursor, "", in1.ScopeRole, in1.PredicateMode, in1.QueryDigest, 2); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid on revoked/empty snapshotRevision, got %v", err)
	}
	if err := VerifyPagedSearchCursor(rc1.NextCursor, in1.SnapshotRevision+"x", in1.ScopeRole, in1.PredicateMode, in1.QueryDigest, 2); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid on tampered snapshotRevision, got %v", err)
	}
	if err := VerifyPagedSearchCursor(rc1.NextCursor, in1.SnapshotRevision, "all", in1.PredicateMode, in1.QueryDigest, 2); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid on tampered scopeRole, got %v", err)
	}
	if err := VerifyPagedSearchCursor(rc1.NextCursor, in1.SnapshotRevision, in1.ScopeRole, "ranked", in1.QueryDigest, 2); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid on tampered predicateMode, got %v", err)
	}
	if err := VerifyPagedSearchCursor(rc1.NextCursor, in1.SnapshotRevision, in1.ScopeRole, in1.PredicateMode, HashText("tampered"), 2); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid on tampered queryDigest, got %v", err)
	}
	if err := VerifyPagedSearchCursor(rc1.NextCursor, in1.SnapshotRevision, in1.ScopeRole, in1.PredicateMode, in1.QueryDigest, 4); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid on mismatched expectedOffset, got %v", err)
	}
	if err := VerifyPagedSearchCursor("psr1:2:0000000000000000", in1.SnapshotRevision, in1.ScopeRole, in1.PredicateMode, in1.QueryDigest, 2); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid on forged cursor hash, got %v", err)
	}

	// Final page (PageOffset=4, PageLimit=2 >= remaining 1 of 5) with ExactTotalKnown=true -> Completeness="exact", NextCursor="".
	inFinal := in1
	inFinal.PageOffset = 4
	inFinal.DeliveredVerbatimTurns = []int{10, 12, 25, 30, 42}
	rcFinal := BuildPagedSearchReceipt(inFinal)
	if rcFinal.Completeness != "exact" || rcFinal.NextCursor != "" {
		t.Fatalf("final page: Completeness=%q NextCursor=%q, want exact and empty cursor", rcFinal.Completeness, rcFinal.NextCursor)
	}
	if len(rcFinal.RemainingUnreadTurns) != 0 || len(rcFinal.RemainingUnreadBatches) != 0 {
		t.Fatalf("expected 0 remaining unread turns/batches when M == F, got turns=%v batches=%v", rcFinal.RemainingUnreadTurns, rcFinal.RemainingUnreadBatches)
	}

	// Ranked / non-exact total (ExactTotalKnown=false) -> ExactTotalMatches == nil and Completeness == "partial".
	inRanked := in1
	inRanked.PredicateMode = "ranked"
	inRanked.ExactTotalKnown = false
	inRanked.PageLimit = 10
	rcRanked := BuildPagedSearchReceipt(inRanked)
	if rcRanked.ExactTotalMatches != nil {
		t.Fatalf("expected ExactTotalMatches == nil when ExactTotalKnown=false, got %v", *rcRanked.ExactTotalMatches)
	}
	if rcRanked.Completeness != "partial" {
		t.Fatalf("Completeness = %q, want partial when ExactTotalKnown=false", rcRanked.Completeness)
	}
}

func TestSignoffProbeGI8AndI9Regressions(t *testing.T) {
	// 1. Exact Astra Probe G witness attacks on VerifyPostChangepointSupport:
	//    - negative Turn (-1) and non-SHA256 ContentHash ("x") must fail closed.
	//    - unbounded claimed Turn=9999 in currentEpisode=4 must NOT override invalidation at Turn=5,
	//      even when ContentHash is a valid 64-hex SHA-256 digest!
	w := SupportWitness{
		Episode:         4,
		Turn:            -1,
		Role:            "environment",
		ContentHash:     "x",
		CoversSlot:      "k",
		CoversScope:     "s",
		Outcome:         "succeeded",
		EntailsProperty: true,
	}
	check := func(ws ...SupportWitness) bool {
		return VerifyPostChangepointSupport("k", "s", 3, 4, ws)
	}
	if check(w) {
		t.Fatalf("Probe G I8: expected false for Turn=-1 and ContentHash=\"x\"")
	}
	validHash := HashText("env-obs-ep4")
	rawHexHash := strings.TrimPrefix(validHash, "sha256:")
	wNegValidHash := w
	wNegValidHash.ContentHash = validHash
	if check(wNegValidHash) {
		t.Fatalf("Probe G I8: expected false for Turn=-1 even with valid SHA-256 hash")
	}
	wBadHashValidTurn := w
	wBadHashValidTurn.Turn = 0
	for _, badHash := range []string{"x", "sha256:x", "SHA256:" + rawHexHash, strings.ToUpper(rawHexHash), " " + rawHexHash} {
		wBadHashValidTurn.ContentHash = badHash
		if check(wBadHashValidTurn) {
			t.Fatalf("Probe G I8: expected false for malformed ContentHash %q", badHash)
		}
	}

	// Unbounded Turn=9999 overriding Turn=5 invalidation in same episode without verified turn cutoff/registry -> false.
	wUnbounded := SupportWitness{
		Episode:         4,
		Turn:            9999,
		Role:            "environment",
		ContentHash:     validHash,
		CoversSlot:      "k",
		CoversScope:     "s",
		Outcome:         "succeeded",
		EntailsProperty: true,
	}
	cInvalid := wUnbounded
	cInvalid.Turn = 5
	cInvalid.Outcome = "invalidated"
	cInvalid.ContentHash = HashText("env-invalid-ep4-t5")
	if check(wUnbounded, cInvalid) {
		t.Fatalf("Probe G I8: expected unverified Turn=9999 in same episode not to override Turn=5 invalidation")
	}

	// VerifyPostChangepointSupportAt enforces currentTurn cutoff AND authoritative verifiedDigests registry:
	// (a) Forged Turn=9999 > currentTurn=6 or missing from verifiedDigests -> false.
	// (b) Nil/empty verifiedDigests or negative currentTurn -> false.
	// (c) Authoritatively verified recovery at Turn=6 <= currentTurn=6 (present in verifiedDigests) -> true.
	hTurn2 := HashText("env-ep4-turn2")
	hTurn5 := HashText("env-ep4-turn5-err")
	hTurn6 := strings.TrimPrefix(HashText("env-ep4-turn6-ok"), "sha256:") // exercise raw 64-hex SHA-256 too
	verified := map[string]bool{
		"4:2:environment:" + hTurn2: true,
		"4:5:environment:" + hTurn5: true,
		"4:6:tool_result:" + hTurn6: true,
	}
	wTurn2 := SupportWitness{Episode: 4, Turn: 2, Role: "environment", ContentHash: hTurn2, CoversSlot: "k", CoversScope: "s", Outcome: "succeeded", EntailsProperty: true}
	cTurn5 := SupportWitness{Episode: 4, Turn: 5, Role: "environment", ContentHash: hTurn5, CoversSlot: "k", CoversScope: "s", Outcome: "invalidated"}
	wForged9999 := SupportWitness{Episode: 4, Turn: 9999, Role: "environment", ContentHash: hTurn2, CoversSlot: "k", CoversScope: "s", Outcome: "succeeded", EntailsProperty: true}
	wUnregistered6 := SupportWitness{Episode: 4, Turn: 6, Role: "environment", ContentHash: hTurn2, CoversSlot: "k", CoversScope: "s", Outcome: "succeeded", EntailsProperty: true}
	wVerified6 := SupportWitness{Episode: 4, Turn: 6, Role: "tool_result", ContentHash: hTurn6, CoversSlot: "k", CoversScope: "s", Outcome: "succeeded", EntailsProperty: true}

	if VerifyPostChangepointSupportAt("k", "s", 3, 4, 6, verified, []SupportWitness{wTurn2, cTurn5, wForged9999}) {
		t.Fatalf("VerifyPostChangepointSupportAt accepted Turn=9999 > currentTurn=6")
	}
	if VerifyPostChangepointSupportAt("k", "s", 3, 4, 6, verified, []SupportWitness{wTurn2, cTurn5, wUnregistered6}) {
		t.Fatalf("VerifyPostChangepointSupportAt accepted unregistered digest at Turn=6")
	}
	if VerifyPostChangepointSupportAt("k", "s", 3, 4, 6, nil, []SupportWitness{wVerified6}) {
		t.Fatalf("VerifyPostChangepointSupportAt accepted nil verifiedDigests")
	}
	if VerifyPostChangepointSupportAt("k", "s", 3, 4, -1, verified, []SupportWitness{wTurn2}) {
		t.Fatalf("VerifyPostChangepointSupportAt accepted negative currentTurn")
	}
	if VerifyPostChangepointSupportAt("k", "s", 3, 4, 5, verified, []SupportWitness{wTurn2, cTurn5, wVerified6}) {
		t.Fatalf("VerifyPostChangepointSupportAt accepted Turn=6 when currentTurn=5")
	}
	if !VerifyPostChangepointSupportAt("k", "s", 3, 4, 6, verified, []SupportWitness{wTurn2, cTurn5, wVerified6}) {
		t.Fatalf("VerifyPostChangepointSupportAt rejected verified Turn=6 recovery at currentTurn=6")
	}

	// 2. Exact Astra Probe G receipt scope & missing batch metadata check on BuildPagedSearchReceipt:
	//    M={1}, DeliveredVerbatimTurns={7,8}, DeliveredExcerptTurns={9}, TurnBatch=nil, ExactTotalKnown=true, PageLimit=1.
	r := BuildPagedSearchReceipt(PagedSearchReceiptInput{
		SnapshotRevision:       "s",
		AuthorizedMatchTurns:   []int{1},
		DeliveredVerbatimTurns: []int{7, 8},
		DeliveredExcerptTurns:  []int{9},
		ExactTotalKnown:        true,
		PageLimit:              1,
	})
	if r.ExactTotalMatches == nil || *r.ExactTotalMatches != 1 {
		t.Fatalf("Probe G I9: ExactTotalMatches = %v, want 1", r.ExactTotalMatches)
	}
	if r.DeliveredVerbatimCount != 0 {
		t.Fatalf("Probe G I9: DeliveredVerbatimCount = %d, want 0 ({7,8} ∩ {1} = ∅)", r.DeliveredVerbatimCount)
	}
	if r.ReturnedExcerptCount != 0 {
		t.Fatalf("Probe G I9: ReturnedExcerptCount = %d, want 0 ({9} ∩ {1} = ∅)", r.ReturnedExcerptCount)
	}
	if len(r.RemainingUnreadTurns) != 1 || r.RemainingUnreadTurns[0] != 1 {
		t.Fatalf("Probe G I9: RemainingUnreadTurns = %v, want [1]", r.RemainingUnreadTurns)
	}
	if len(r.RemainingUnreadBatches) != 0 {
		t.Fatalf("Probe G I9: RemainingUnreadBatches = %v, want []", r.RemainingUnreadBatches)
	}
	if !r.MissingBatchMetadata {
		t.Fatalf("Probe G I9: expected MissingBatchMetadata=true when unread turn 1 lacks TurnBatch entry")
	}
	if r.Completeness != "partial" {
		t.Fatalf("Probe G I9: Completeness = %q, want \"partial\" when unread turns lack batch metadata / matches undelivered", r.Completeness)
	}

	// Even when TurnBatch IS provided for M={1}, if DeliveredVerbatimTurns={7,8} and DeliveredExcerptTurns={9}
	// deliver zero turns from M, Completeness must still be "partial" (never "exact").
	rWithBatchButUndelivered := BuildPagedSearchReceipt(PagedSearchReceiptInput{
		SnapshotRevision:       "s",
		AuthorizedMatchTurns:   []int{1},
		TurnBatch:              map[int]int{1: 0},
		DeliveredVerbatimTurns: []int{7, 8},
		DeliveredExcerptTurns:  []int{9},
		ExactTotalKnown:        true,
		PageLimit:              1,
	})
	if rWithBatchButUndelivered.MissingBatchMetadata {
		t.Fatalf("expected MissingBatchMetadata=false when TurnBatch covers unread turn 1")
	}
	if rWithBatchButUndelivered.Completeness != "partial" {
		t.Fatalf("Completeness = %q, want \"partial\" when 0 of M={1} were delivered", rWithBatchButUndelivered.Completeness)
	}
}
