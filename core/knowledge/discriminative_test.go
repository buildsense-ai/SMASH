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
		DayKey:         dk,
		EntryID:        "ake-000000000000000000000101",
		Title:          "Restore requires healthy WAL archiving alongside low lag",
		Summary:        "Restore succeeded when lag was 12ms and WAL archiving active; failed when WAL archiving was frozen.",
		Conditions:     []string{"replication_lag_ms <= 50", "wal_archiving == active"},
		Omissions:      []string{"DO_NOT_COPY when WAL archiving is frozen"},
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
	}
	for _, q := range validQueries {
		if err := ValidateReadOnlyClosureSQL(q, allowed); err != nil {
			t.Fatalf("ValidateReadOnlyClosureSQL rejected valid query %q: %v", q, err)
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
	}
	for _, q := range invalidQueries {
		if err := ValidateReadOnlyClosureSQL(q, allowed); err == nil {
			t.Fatalf("ValidateReadOnlyClosureSQL accepted unsafe/unfiltered query %q", q)
		}
	}
}

func TestFilterVisibleObservationsFailsClosedOnWithheldAnchors(t *testing.T) {
	a1 := testResultAnchor("sess_obs", "main", 0, 64, "turn-obs-1")
	a2 := testResultAnchor("sess_obs", "main", 64, 64, "turn-obs-2")
	a3 := testResultAnchor("sess_obs", "main", 128, 64, "turn-obs-3")

	obs1 := AnchoredObservation{
		ID:           "obs-1",
		SlotKey:      "survival_12m",
		Regime:       "herald",
		Dimensions:   map[string]string{"cohort": "voc_3_6"},
		Metrics:      map[string]float64{"s12": 0.743},
		SourceAnchor: a1,
	}
	obs2 := AnchoredObservation{
		ID:           "obs-2",
		SlotKey:      "survival_12m",
		Regime:       "meridian",
		Dimensions:   map[string]string{"cohort": "voc_3_6"},
		Metrics:      map[string]float64{"s12": 0.612},
		SourceAnchor: a2,
	}
	obs3 := AnchoredObservation{
		ID:           "obs-3",
		SlotKey:      "survival_12m",
		Regime:       "tampered",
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
}
