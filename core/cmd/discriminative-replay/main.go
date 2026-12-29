// Command discriminative-replay evaluates core/knowledge CompactSupplementCluster
// and SelectInlineEntries over serialized multi-episode hypergraph topologies.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/buildsense-ai/pledge-mem/core/knowledge"
)

type nodeInput struct {
	NodeID     string `json:"node_id"`
	SlotKey    string `json:"slot_key"`
	Kind       string `json:"kind"`
	Status     string `json:"status"` // "VERIFIED" or "FALSIFIED"
	TitleBytes int    `json:"title_bytes"`
	BodyBytes  int    `json:"body_bytes"`
	SourceEp   int    `json:"source_ep"`
	AnchorIDs  []int  `json:"anchor_ids"`
}

type edgeInput struct {
	Kind      string   `json:"kind"`
	SourceIDs []string `json:"source_ids"`
	TargetID  string   `json:"target_id"`
}

type deliveryInput struct {
	EpisodeID        int      `json:"episode_id"`
	Outcome          string   `json:"outcome"` // "completed" or "failed"
	DeliveredNodeIDs []string `json:"delivered_node_ids"`
	CitedNodeIDs     []string `json:"cited_node_ids"`
	RetainedNodeIDs  []string `json:"retained_node_ids"`
}

type replayRequest struct {
	Task                  string          `json:"task"`
	MaxSupplements        int             `json:"max_supplements"`
	InlineByteBudget      int             `json:"inline_byte_budget"`
	MinDeliveriesDemote   int             `json:"min_deliveries_demote"`
	MinFailedDemote       int             `json:"min_failed_demote"`
	Nodes                 []nodeInput     `json:"nodes"`
	Edges                 []edgeInput     `json:"edges"`
	Deliveries            []deliveryInput `json:"deliveries"`
}

type replayResponse struct {
	Task                     string   `json:"task"`
	RawNodes                 int      `json:"raw_nodes"`
	RawEdges                 int      `json:"raw_edges"`
	ActiveNonFalsifiedBefore int      `json:"active_non_falsified_before"`
	UncompactedActiveBytes   int      `json:"uncompacted_active_bytes"`
	CompactedClusters        int      `json:"compacted_clusters"`
	FoldedFragmentNodes      int      `json:"folded_fragment_nodes"`
	ActiveAfterCompaction    int      `json:"active_after_compaction"`
	OrganicAnchorsBefore     int      `json:"organic_anchors_before"`
	OrganicAnchorsAfter      int      `json:"organic_anchors_after"`
	AnchorDropCount          int      `json:"anchor_drop_count"`
	InlineAdmittedNodes      int      `json:"inline_admitted_nodes"`
	InlineUsedBytes          int      `json:"inline_used_bytes"`
	DemotedLowYieldNodes     int      `json:"demoted_low_yield_nodes"`
	DeferredBudgetNodes      int      `json:"deferred_budget_nodes"`
	AdmittedLogicalIDs       []string `json:"admitted_logical_ids"`
	DemotedLogicalIDs        []string `json:"demoted_logical_ids"`
	ValidatedWriteRequests   int      `json:"validated_write_requests"`
}

func makeEntryID(n int) string {
	return fmt.Sprintf("ake-%024x", n)
}

func padBytes(prefix string, total int) string {
	if total <= 0 {
		return "x"
	}
	if len(prefix) >= total {
		return prefix[:total]
	}
	return prefix + strings.Repeat("x", total-len(prefix))
}

func main() {
	var req replayRequest
	if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
		fmt.Fprintf(os.Stderr, "decode: %v\n", err)
		os.Exit(1)
	}
	resp, err := runReplay(req)
	if err != nil {
		fmt.Fprintf(os.Stderr, "replay(%s): %v\n", req.Task, err)
		os.Exit(1)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(resp); err != nil {
		fmt.Fprintf(os.Stderr, "encode: %v\n", err)
		os.Exit(1)
	}
}

func runReplay(req replayRequest) (replayResponse, error) {
	dk := knowledge.DayKey{
		Scope: knowledge.Scope{
			PrincipalID:    "clbench",
			AgentSubjectID: "smash_cl",
			MemoryScopeID:  req.Task,
		},
		Date:     "2026-12-26",
		Timezone: "UTC",
	}
	docID, err := knowledge.DeriveDocumentID(dk)
	if err != nil {
		return replayResponse{}, err
	}
	now := time.Date(2026, 12, 26, 12, 0, 0, 0, time.UTC)

	// Map logical node_id (e.g. "D1") -> canonical knowledge entry ID ("ake-...").
	logicalToEID := make(map[string]string, len(req.Nodes))
	eidToLogical := make(map[string][]string, len(req.Nodes))
	falsifiedTarget := map[string]bool{}
	for _, e := range req.Edges {
		if e.Kind == "corrects" {
			falsifiedTarget[e.TargetID] = true
		}
	}

	var offered []knowledge.OfferedSource
	offeredSeen := map[knowledge.Anchor]bool{}
	var manifestItems []knowledge.Evidence
	addSource := func(anchorNum int) knowledge.Anchor {
		a := knowledge.Anchor{
			Kind:       knowledge.AnchorKindSessionResult,
			ID:         fmt.Sprintf("turn_%d", anchorNum),
			Revision:   "rev_1",
			SessionID:  "sess_" + req.Task,
			StreamID:   "main",
			ByteOffset: int64(anchorNum * 64),
			ByteLength: 64,
		}
		if !offeredSeen[a] {
			offeredSeen[a] = true
			h := knowledge.HashText(a.ID)
			offered = append(offered, knowledge.OfferedSource{
				Anchor:      a,
				Role:        knowledge.SourceRoleOrganic,
				ContentHash: h,
			})
			manifestItems = append(manifestItems, knowledge.Evidence{
				Alias:       fmt.Sprintf("E%d", len(manifestItems)+1),
				Anchor:      a,
				Role:        knowledge.SourceRoleOrganic,
				ContentHash: h,
				Coverage:    knowledge.DisclosurePartial,
				ByteOffset:  a.ByteOffset,
				ByteLength:  a.ByteLength,
				ServedAt:    now,
			})
		}
		return a
	}

	var entries []knowledge.Entry
	organicBefore := map[knowledge.Anchor]bool{}
	activeBefore := 0
	uncompactedBytes := 0

	for idx, n := range req.Nodes {
		eid := makeEntryID(idx + 1)
		logicalToEID[n.NodeID] = eid
		eidToLogical[eid] = []string{n.NodeID}

		var anchors []knowledge.Anchor
		aids := n.AnchorIDs
		if len(aids) == 0 {
			aids = []int{idx + 1}
		}
		for _, aid := range aids {
			a := addSource(aid)
			anchors = append(anchors, a)
			organicBefore[a] = true
		}

		// Machine-generated hypotheses follow okf.go's draft posture; falsified/corrected
		// nodes are retired from active positive reuse.
		status := knowledge.EntryStatusDraft
		if strings.EqualFold(n.Status, "FALSIFIED") || falsifiedTarget[n.NodeID] {
			status = knowledge.EntryStatusRetired
		}

		tBytes := n.TitleBytes
		if tBytes < 4 {
			tBytes = 4
		}
		bBytes := n.BodyBytes
		if bBytes < 8 {
			bBytes = 8
		}
		ent := knowledge.Entry{
			ID:            eid,
			Title:         padBytes(n.SlotKey, tBytes),
			Text:          padBytes(n.NodeID+":", bBytes),
			SourceAnchors: anchors,
			Status:        status,
		}
		if status == knowledge.EntryStatusDraft {
			activeBefore++
			uncompactedBytes += knowledge.InlineEntryBytes(ent)
		}
		entries = append(entries, ent)
	}

	localEntry := func(eid string) knowledge.Anchor {
		return knowledge.Anchor{
			Kind:       knowledge.AnchorKindKnowledgeEntry,
			DocumentID: docID,
			ID:         eid,
		}
	}

	statusByEID := make(map[string]knowledge.EntryStatus, len(entries))
	anchorByEID := make(map[string]knowledge.Anchor, len(entries))
	for _, e := range entries {
		statusByEID[e.ID] = e.Status
		if len(e.SourceAnchors) > 0 {
			anchorByEID[e.ID] = e.SourceAnchors[0]
		}
	}

	var links []knowledge.Link
	seenLink := map[string]bool{}
	for _, e := range req.Edges {
		var kind knowledge.LinkKind
		switch e.Kind {
		case "supplements":
			kind = knowledge.LinkKindSupplements
		case "requires":
			kind = knowledge.LinkKindRequires
		case "corrects":
			kind = knowledge.LinkKindCorrects
		default:
			continue
		}
		dstEID, ok := logicalToEID[e.TargetID]
		if !ok || statusByEID[dstEID] == knowledge.EntryStatusRetired {
			continue
		}
		for _, sid := range e.SourceIDs {
			srcEID, ok := logicalToEID[sid]
			if !ok || srcEID == dstEID || statusByEID[srcEID] == knowledge.EntryStatusRetired {
				continue
			}
			lnk := knowledge.Link{
				Kind:       kind,
				Source:     localEntry(srcEID),
				Target:     localEntry(dstEID),
				Supporting: []knowledge.Anchor{anchorByEID[srcEID]},
			}
			lid, err := knowledge.DeriveLinkID(lnk)
			if err != nil || seenLink[lid] {
				continue
			}
			seenLink[lid] = true
			lnk.ID = lid
			links = append(links, lnk)
		}
	}

	doc, err := knowledge.FinalizeDocument(knowledge.Document{
		DayKey:      dk,
		Entries:     entries,
		Links:       links,
		Manifest:    knowledge.SourceManifest{ContractVersion: knowledge.ManifestContractVersion, Items: manifestItems},
		GeneratedAt: now,
		GeneratedBy: "smash-cl-replay/1",
	})
	if err != nil {
		return replayResponse{}, fmt.Errorf("FinalizeDocument: %w", err)
	}
	validatedWrites := 1
	if err := knowledge.ValidateWriteRequest(knowledge.WriteRequest{
		Document: doc,
		Offered:  offered,
	}); err != nil {
		return replayResponse{}, fmt.Errorf("initial ValidateWriteRequest: %w", err)
	}

	// Iteratively compact root entries whose active supplements tree exceeds MaxSupplements.
	compactedClusters := 0
	foldedFragments := 0
	nextMergedNum := len(req.Nodes) + 1000

	for {
		hasIncomingSup := map[string]bool{}
		hasOutgoingSup := map[string]bool{}
		entryMap := make(map[string]knowledge.Entry, len(doc.Entries))
		for _, e := range doc.Entries {
			entryMap[e.ID] = e
		}
		for _, l := range doc.Links {
			if l.Kind != knowledge.LinkKindSupplements {
				continue
			}
			se, ok1 := entryMap[l.Source.ID]
			te, ok2 := entryMap[l.Target.ID]
			if !ok1 || !ok2 || se.Status != knowledge.EntryStatusDraft || te.Status != knowledge.EntryStatusDraft {
				continue
			}
			hasOutgoingSup[se.ID] = true
			hasIncomingSup[te.ID] = true
		}

		var candidates []string
		for _, e := range doc.Entries {
			if e.Status == knowledge.EntryStatusDraft && hasIncomingSup[e.ID] {
				candidates = append(candidates, e.ID)
			}
		}
		// Prefer pure roots (!hasOutgoingSup) first, then intermediate supplement hubs when a root hits MaxEntrySources=32.
		sort.Slice(candidates, func(i, j int) bool {
			ri, rj := !hasOutgoingSup[candidates[i]], !hasOutgoingSup[candidates[j]]
			if ri != rj {
				return ri
			}
			return candidates[i] < candidates[j]
		})

		didCompact := false
		for _, rootID := range candidates {
			re := entryMap[rootID]
			mergedID := makeEntryID(nextMergedNum)
			// Compact representation retains root prose + bounded 36-byte qualifier digest per folded supplement.
			res, err := knowledge.CompactSupplementCluster(knowledge.SupplementCompactionSpec{
				Document:       doc,
				RootEntryID:    rootID,
				MergedEntryID:  mergedID,
				MergedTitle:    re.Title,
				MergedText:     re.Text,
				MaxSupplements: req.MaxSupplements,
				Offered:        offered,
				GeneratedAt:    now.Add(time.Duration(compactedClusters+1) * time.Second),
				GeneratedBy:    "smash-cl-compactor/1",
			})
			if err != nil {
				return replayResponse{}, fmt.Errorf("CompactSupplementCluster(%s): %w", rootID, err)
			}
			if !res.Compacted {
				continue
			}
			// Resize merged body conservatively to root + 28 bytes per folded supplement (bounded qualifier summary)
			// and re-finalize through CompactSupplementCluster so hash & validation stay exact.
			targetBodyLen := len(re.Text) + 28*(len(res.FoldedEntryIDs)-1)
			res, err = knowledge.CompactSupplementCluster(knowledge.SupplementCompactionSpec{
				Document:       doc,
				RootEntryID:    rootID,
				MergedEntryID:  mergedID,
				MergedTitle:    re.Title,
				MergedText:     padBytes("compacted:", targetBodyLen),
				MaxSupplements: req.MaxSupplements,
				Offered:        offered,
				GeneratedAt:    now.Add(time.Duration(compactedClusters+1) * time.Second),
				GeneratedBy:    "smash-cl-compactor/1",
			})
			if err != nil {
				return replayResponse{}, err
			}
			if err := knowledge.ValidateWriteRequest(res.WriteRequest); err != nil {
				return replayResponse{}, fmt.Errorf("compacted ValidateWriteRequest: %w", err)
			}
			validatedWrites++

			var unionLogical []string
			for _, fid := range res.FoldedEntryIDs {
				unionLogical = append(unionLogical, eidToLogical[fid]...)
			}
			eidToLogical[mergedID] = unionLogical
			for _, lid := range unionLogical {
				logicalToEID[lid] = mergedID
			}

			doc = res.WriteRequest.Document
			compactedClusters++
			foldedFragments += len(res.FoldedEntryIDs)
			nextMergedNum++
			didCompact = true
			break
		}
		if !didCompact {
			break
		}
	}

	// Verify 100% organic source anchor preservation across all non-superseded + superseded entries,
	// AND specifically across currently active/draft entries vs. pre-compaction active/draft entries!
	activeOrganicBefore := map[knowledge.Anchor]bool{}
	for _, e := range entries {
		if e.Status == knowledge.EntryStatusDraft {
			for _, a := range e.SourceAnchors {
				activeOrganicBefore[a] = true
			}
		}
	}
	activeOrganicAfter := map[knowledge.Anchor]bool{}
	activeAfterCount := 0
	for _, e := range doc.Entries {
		if e.Status == knowledge.EntryStatusDraft {
			activeAfterCount++
			for _, a := range e.SourceAnchors {
				activeOrganicAfter[a] = true
			}
		}
	}
	dropped := 0
	for a := range activeOrganicBefore {
		if !activeOrganicAfter[a] {
			dropped++
		}
	}

	// Build FeedbackEvents mapped to the final document revision's active/draft entry anchors.
	pinnedEntryAnchor := func(eid string) knowledge.Anchor {
		return knowledge.Anchor{
			Kind:       knowledge.AnchorKindKnowledgeEntry,
			DocumentID: doc.ID,
			Revision:   doc.Revision,
			ID:         eid,
		}
	}

	var events []knowledge.FeedbackEvent
	for idx, d := range req.Deliveries {
		delSet := map[string]bool{}
		var delEIDs []string
		for _, lid := range d.DeliveredNodeIDs {
			eid, ok := logicalToEID[lid]
			if !ok || delSet[eid] {
				continue
			}
			delSet[eid] = true
			delEIDs = append(delEIDs, eid)
		}
		if len(delEIDs) == 0 {
			continue
		}
		if len(delEIDs) > knowledge.MaxFeedbackSources {
			delEIDs = delEIDs[:knowledge.MaxFeedbackSources]
		}

		citedEIDs := map[string]bool{}
		for _, lid := range d.CitedNodeIDs {
			if eid, ok := logicalToEID[lid]; ok && delSet[eid] {
				citedEIDs[eid] = true
			}
		}
		retEIDs := map[string]bool{}
		for _, lid := range d.RetainedNodeIDs {
			if eid, ok := logicalToEID[lid]; ok && delSet[eid] {
				retEIDs[eid] = true
			}
		}

		var obs []knowledge.FeedbackSource
		var del []knowledge.FeedbackDelivered
		var cited []string
		var retained []string
		for _, eid := range delEIDs {
			fs := knowledge.FeedbackSource{
				Disclosure: "text",
				Anchor:     pinnedEntryAnchor(eid),
			}
			ref, err := knowledge.FeedbackRef(fs)
			if err != nil {
				return replayResponse{}, err
			}
			fs.Ref = ref
			obs = append(obs, fs)
			del = append(del, knowledge.FeedbackDelivered{Ref: ref, Disclosure: "text"})
			if citedEIDs[eid] {
				cited = append(cited, ref)
			}
			if retEIDs[eid] {
				retained = append(retained, ref)
			}
		}
		outcome := d.Outcome
		if outcome != "completed" && outcome != "failed" && outcome != "cancelled" {
			outcome = "completed"
		}
		events = append(events, knowledge.FeedbackEvent{
			EventID:           fmt.Sprintf("ev_%s_%d", req.Task, idx+1),
			TraceID:           fmt.Sprintf("recall-%s-%d", req.Task, idx+1),
			Kind:              "native_recall",
			Outcome:           outcome,
			OccurredAtMS:      int64(1700000000000 + idx*1000),
			Observed:          obs,
			Delivered:         del,
			Cited:             cited,
			Retained:          retained,
			CitationSemantics: "explicit_ref_match_not_causal_use",
			DeliverySemantics: "submitted_in_model_input",
			RetainedSemantics: "final_explicit_ref_match_not_semantic_adoption",
			Lifecycle:         "turn_local_no_carryover",
		})
	}

	// Order candidates newest-first (recency-prioritized Step-0 packing) and run SelectInlineEntries.
	var candidates []knowledge.InlineCandidate
	for i := len(doc.Entries) - 1; i >= 0; i-- {
		e := doc.Entries[i]
		candidates = append(candidates, knowledge.InlineCandidate{
			Anchor: pinnedEntryAnchor(e.ID),
			Entry:  e,
		})
	}

	receipt, err := knowledge.SelectInlineEntries(candidates, events, knowledge.InlineBudgetPolicy{
		ByteBudget:               req.InlineByteBudget,
		MinDeliveriesForDemotion: req.MinDeliveriesDemote,
		MinFailedForDemotion:     req.MinFailedDemote,
	})
	if err != nil {
		return replayResponse{}, fmt.Errorf("SelectInlineEntries: %w", err)
	}

	admittedLogicalSet := map[string]bool{}
	for _, c := range receipt.Admitted {
		for _, lid := range eidToLogical[c.Entry.ID] {
			admittedLogicalSet[lid] = true
		}
	}
	var admittedLogical []string
	for lid := range admittedLogicalSet {
		admittedLogical = append(admittedLogical, lid)
	}
	sort.Strings(admittedLogical)

	demotedLogicalSet := map[string]bool{}
	for _, eid := range receipt.DemotedLowYield {
		for _, lid := range eidToLogical[eid] {
			demotedLogicalSet[lid] = true
		}
	}
	var demotedLogical []string
	for lid := range demotedLogicalSet {
		demotedLogical = append(demotedLogical, lid)
	}
	sort.Strings(demotedLogical)

	return replayResponse{
		Task:                     req.Task,
		RawNodes:                 len(req.Nodes),
		RawEdges:                 len(req.Edges),
		ActiveNonFalsifiedBefore: activeBefore,
		UncompactedActiveBytes:   uncompactedBytes,
		CompactedClusters:        compactedClusters,
		FoldedFragmentNodes:      foldedFragments,
		ActiveAfterCompaction:    activeAfterCount,
		OrganicAnchorsBefore:     len(activeOrganicBefore),
		OrganicAnchorsAfter:      len(activeOrganicAfter),
		AnchorDropCount:          dropped,
		InlineAdmittedNodes:      len(receipt.Admitted),
		InlineUsedBytes:          receipt.UsedBytes,
		DemotedLowYieldNodes:     len(receipt.DemotedLowYield),
		DeferredBudgetNodes:      len(receipt.DeferredBudget),
		AdmittedLogicalIDs:       admittedLogical,
		DemotedLogicalIDs:        demotedLogical,
		ValidatedWriteRequests:   validatedWrites,
	}, nil
}
