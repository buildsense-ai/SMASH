package knowledge

import (
	"crypto/sha256"
	"encoding/hex"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"
)

// DefaultInlineByteBudget caps Step-0 inline memory injection to the 16 KiB
// high-signal envelope (keeping larger descriptive L1/L2 directories behind
// on-demand search/read rather than diluting prompt attention).
const (
	DefaultInlineByteBudget            = 16 << 10
	DefaultMinDeliveriesForDraftDemote = 3
	DefaultMinFailedRunsForDraftDemote = 2
	InlineSelectionReceiptVersion      = "inline-selection/1"
	PagedSearchReceiptVersion          = "paged-search-receipt/1"
	pagedSearchCursorPrefix            = "psr1"
)

// CallVisibilityDiff partitions two execution-hyperedge visibility sets
// (e.g., a succeeded vs. failed or pre- vs. post-correction model call)
// after isolating co-emitted parallel sibling outputs.
type CallVisibilityDiff struct {
	OnlyInPositive []Anchor `json:"only_in_positive"`
	OnlyInNegative []Anchor `json:"only_in_negative"`
	SharedVisible  []Anchor `json:"shared_visible"`
}

// DiffCallVisibility computes the sibling-isolated symmetric visibility
// difference between a positive invocation (posVis -> posOut) and a negative
// invocation (negVis -> negOut). Any anchor appearing in an invocation's own
// co-emitted output batch is excluded from that invocation's visible input set.
func DiffCallVisibility(posVis, posOut, negVis, negOut []Anchor) (CallVisibilityDiff, error) {
	cleanSet := func(vis, out []Anchor) ([]Anchor, map[Anchor]bool, error) {
		excluded := make(map[Anchor]bool, len(out))
		for _, o := range out {
			if err := ValidateAnchor(o); err != nil {
				return nil, nil, err
			}
			excluded[o] = true
		}
		seen := make(map[Anchor]bool, len(vis))
		ordered := make([]Anchor, 0, len(vis))
		for _, v := range vis {
			if err := ValidateAnchor(v); err != nil {
				return nil, nil, err
			}
			if excluded[v] || seen[v] {
				continue
			}
			seen[v] = true
			ordered = append(ordered, v)
		}
		return ordered, seen, nil
	}

	posClean, posMap, err := cleanSet(posVis, posOut)
	if err != nil {
		return CallVisibilityDiff{}, err
	}
	negClean, negMap, err := cleanSet(negVis, negOut)
	if err != nil {
		return CallVisibilityDiff{}, err
	}

	out := CallVisibilityDiff{
		OnlyInPositive: []Anchor{},
		OnlyInNegative: []Anchor{},
		SharedVisible:  []Anchor{},
	}
	for _, a := range posClean {
		if negMap[a] {
			out.SharedVisible = append(out.SharedVisible, a)
		} else {
			out.OnlyInPositive = append(out.OnlyInPositive, a)
		}
	}
	for _, a := range negClean {
		if !posMap[a] {
			out.OnlyInNegative = append(out.OnlyInNegative, a)
		}
	}
	return out, nil
}

// ContrastiveDraftSpec parameterizes an original-design-compliant contrastive
// learning draft derived from paired execution outcomes.
type ContrastiveDraftSpec struct {
	DayKey           DayKey
	ExpectedRevision string
	PreviousEntries  []Entry
	PreviousLinks    []Link
	EntryID          string
	Title            string
	Summary          string
	Conditions       []string
	Omissions        []string
	ProjectionNodes  []SourceProjectionNode
	PositiveAnchors  []Anchor
	NegativeAnchors  []Anchor
	LearningAnchor   *Anchor
	Tags             []string
	Offered          []OfferedSource
	Coverage         DayCoverage
	GeneratedAt      time.Time
	GeneratedBy      string
}

// ContrastiveDraftResult holds the validated draft entry, canonical projection
// qualifiers, and ready-to-commit CAS WriteRequest.
type ContrastiveDraftResult struct {
	Entry        Entry                      `json:"entry"`
	Qualifiers   SourceProjectionQualifiers `json:"qualifiers"`
	WriteRequest WriteRequest               `json:"write_request"`
}

// BuildContrastiveLearningDraft constructs a draft Entry and CAS WriteRequest
// from paired positive/negative evidence while enforcing three core invariants:
//  1. Zero unanchored fabrication: every cited source anchor must be in Offered.
//  2. Discriminative bottleneck: at least one Condition or Omission is required.
//  3. Draft posture: machine-generated knowledge is always EntryStatusDraft.
func BuildContrastiveLearningDraft(spec ContrastiveDraftSpec) (ContrastiveDraftResult, error) {
	conds := cleanStrings(spec.Conditions)
	omits := cleanStrings(spec.Omissions)
	if len(conds) == 0 && len(omits) == 0 {
		return ContrastiveDraftResult{}, Invalidf("contrastive draft requires at least one distinguishing condition or omission")
	}
	if len(spec.PositiveAnchors) == 0 || len(spec.NegativeAnchors) == 0 {
		return ContrastiveDraftResult{}, Invalidf("contrastive draft requires both positive and negative evidence anchors")
	}
	title := strings.TrimSpace(spec.Title)
	summary := strings.TrimSpace(spec.Summary)
	if title == "" || summary == "" {
		return ContrastiveDraftResult{}, Invalidf("contrastive draft requires non-empty title and summary")
	}

	offeredByAnchor := make(map[Anchor]OfferedSource, len(spec.Offered))
	for _, o := range spec.Offered {
		if err := ValidateAnchor(o.Anchor); err != nil {
			return ContrastiveDraftResult{}, err
		}
		offeredByAnchor[o.Anchor] = o
	}

	var entryAnchors []Anchor
	seenAnchor := map[Anchor]bool{}
	addAnchor := func(a Anchor, requireRole SourceRole) error {
		if err := ValidateAnchor(a); err != nil {
			return err
		}
		off, ok := offeredByAnchor[a]
		if !ok {
			return Invalidf("contrastive draft cites unoffered source anchor %s", a.ID)
		}
		if requireRole != "" && off.Role != requireRole {
			return Invalidf("contrastive anchor %s has role %q, want %q", a.ID, off.Role, requireRole)
		}
		if !seenAnchor[a] {
			seenAnchor[a] = true
			entryAnchors = append(entryAnchors, a)
		}
		return nil
	}

	for _, a := range spec.PositiveAnchors {
		if err := addAnchor(a, ""); err != nil {
			return ContrastiveDraftResult{}, err
		}
	}
	for _, a := range spec.NegativeAnchors {
		if err := addAnchor(a, ""); err != nil {
			return ContrastiveDraftResult{}, err
		}
	}
	if spec.LearningAnchor != nil {
		if err := addAnchor(*spec.LearningAnchor, SourceRoleLearning); err != nil {
			return ContrastiveDraftResult{}, err
		}
	}

	var body strings.Builder
	body.WriteString(summary)
	if len(conds) > 0 {
		body.WriteString("\nConditions: ")
		body.WriteString(strings.Join(conds, "; "))
	}
	if len(omits) > 0 {
		body.WriteString("\nOmissions: ")
		body.WriteString(strings.Join(omits, "; "))
	}
	bodyText := body.String()

	docID, err := DeriveDocumentID(spec.DayKey)
	if err != nil {
		return ContrastiveDraftResult{}, err
	}
	eid := spec.EntryID
	if eid == "" {
		eid, err = DeriveEntryID(docID, len(spec.PreviousEntries), HashText(title+"\x00"+bodyText))
		if err != nil {
			return ContrastiveDraftResult{}, err
		}
	}

	entry := Entry{
		ID:            eid,
		Title:         title,
		Text:          bodyText,
		SourceAnchors: entryAnchors,
		Tags:          cleanStrings(spec.Tags),
		Status:        EntryStatusDraft,
	}

	entries := make([]Entry, 0, len(spec.PreviousEntries)+1)
	entries = append(entries, spec.PreviousEntries...)
	entries = append(entries, entry)

	manifest, err := buildManifestFromOffered(entries, spec.PreviousLinks, offeredByAnchor, spec.GeneratedAt)
	if err != nil {
		return ContrastiveDraftResult{}, err
	}

	doc, err := FinalizeDocument(Document{
		DayKey:           spec.DayKey,
		PreviousRevision: spec.ExpectedRevision,
		Entries:          entries,
		Links:            spec.PreviousLinks,
		Manifest:         manifest,
		GeneratedAt:      spec.GeneratedAt,
		GeneratedBy:      spec.GeneratedBy,
		Coverage:         spec.Coverage,
	})
	if err != nil {
		return ContrastiveDraftResult{}, err
	}
	wr := WriteRequest{
		Document:         doc,
		ExpectedRevision: spec.ExpectedRevision,
		Offered:          spec.Offered,
	}
	if err := ValidateWriteRequest(wr); err != nil {
		return ContrastiveDraftResult{}, err
	}
	return ContrastiveDraftResult{
		Entry:        entry,
		Qualifiers:   CanonicalProjectionQualifiers(conds, omits, spec.ProjectionNodes),
		WriteRequest: wr,
	}, nil
}

// SupplementCompactionSpec parameterizes bounded CAS compaction of a local
// supplements cluster inside a day document.
type SupplementCompactionSpec struct {
	Document            Document
	RootEntryID         string
	MergedEntryID       string
	MergedTitle         string
	MergedText          string
	MergedTags          []string
	MaxSupplements      int
	MaxClusterTextBytes int
	Offered             []OfferedSource
	UsedAnchors         []UsedEvidence
	GeneratedAt         time.Time
	GeneratedBy         string
}

// SupplementCompactionResult reports whether compaction triggered and carries
// the resulting CAS WriteRequest when Compacted is true.
type SupplementCompactionResult struct {
	Compacted            bool         `json:"compacted"`
	FoldedEntryIDs       []string     `json:"folded_entry_ids"`
	PreservedSourceCount int          `json:"preserved_source_count"`
	WriteRequest         WriteRequest `json:"write_request,omitempty"`
}

// CompactSupplementCluster folds an oversized local supplements chain into a
// single EntryStatusDraft successor while:
//  1. preserving the exact union of constituent SourceAnchors (so Visible_T,
//     WitnessLineage, Cl_T, and pledge-guard cascade withholding never weaken),
//  2. transitioning folded entries to EntryStatusSuperseded + MergedInto, and
//  3. collapsing any pre-existing superseded entries that pointed into the
//     folded cluster directly to MergedEntryID (one-hop merge-chain invariant).
func CompactSupplementCluster(spec SupplementCompactionSpec) (SupplementCompactionResult, error) {
	if err := ValidateDocument(spec.Document); err != nil {
		return SupplementCompactionResult{}, err
	}
	entryByID := make(map[string]Entry, len(spec.Document.Entries))
	for _, e := range spec.Document.Entries {
		entryByID[e.ID] = e
	}
	root, ok := entryByID[spec.RootEntryID]
	if !ok {
		return SupplementCompactionResult{}, Invalidf("supplement compaction root %q not found in document %s", spec.RootEntryID, spec.Document.ID)
	}
	if root.Status == EntryStatusSuperseded || root.Status == EntryStatusRetired {
		return SupplementCompactionResult{}, Invalidf("supplement compaction root %q has inactive status %q", spec.RootEntryID, root.Status)
	}

	cluster := map[string]bool{spec.RootEntryID: true}
	changed := true
	for changed {
		changed = false
		for _, l := range spec.Document.Links {
			if l.Kind != LinkKindSupplements {
				continue
			}
			if l.Source.Kind != AnchorKindKnowledgeEntry || l.Target.Kind != AnchorKindKnowledgeEntry {
				continue
			}
			if l.Source.DocumentID != spec.Document.ID || l.Target.DocumentID != spec.Document.ID {
				continue
			}
			if l.Source.Revision != "" || l.Target.Revision != "" {
				continue
			}
			srcEntry, ok := entryByID[l.Source.ID]
			if !ok || srcEntry.Status == EntryStatusSuperseded || srcEntry.Status == EntryStatusRetired {
				continue
			}
			if cluster[l.Target.ID] && !cluster[l.Source.ID] {
				cluster[l.Source.ID] = true
				changed = true
			}
		}
	}

	// Refuse to fold a supplement cluster that contains a live internal corrects
	// conflict so compaction never silently erases an active contradiction.
	for _, l := range spec.Document.Links {
		if l.Kind != LinkKindCorrects {
			continue
		}
		if l.Source.Kind != AnchorKindKnowledgeEntry || l.Target.Kind != AnchorKindKnowledgeEntry {
			continue
		}
		if l.Source.DocumentID != spec.Document.ID || l.Target.DocumentID != spec.Document.ID {
			continue
		}
		if (l.Source.Revision != "" && l.Source.Revision != spec.Document.Revision) ||
			(l.Target.Revision != "" && l.Target.Revision != spec.Document.Revision) {
			continue
		}
		if cluster[l.Source.ID] && cluster[l.Target.ID] {
			return SupplementCompactionResult{}, Invalidf(
				"supplement compaction refused: cluster around %q contains live internal corrects conflict (%s -> %s)",
				spec.RootEntryID, l.Source.ID, l.Target.ID,
			)
		}
	}

	var fullClusterIDs []string
	fullClusterBytes := 0
	for _, e := range spec.Document.Entries {
		if !cluster[e.ID] {
			continue
		}
		fullClusterIDs = append(fullClusterIDs, e.ID)
		fullClusterBytes += len(e.Text)
	}

	supplementCount := len(fullClusterIDs) - 1
	overCount := spec.MaxSupplements > 0 && supplementCount > spec.MaxSupplements
	overBytes := spec.MaxClusterTextBytes > 0 && fullClusterBytes > spec.MaxClusterTextBytes
	if !overCount && !overBytes {
		return SupplementCompactionResult{
			Compacted:            false,
			FoldedEntryIDs:       []string{},
			PreservedSourceCount: len(root.SourceAnchors),
		}, nil
	}

	// Greedily admit connected supplements into the folded batch up to MaxEntrySources (32)
	// so mega-clusters (>32 sources across 100+ episodes) fold cleanly without violating
	// Entry.SourceAnchors bounds while leaving overflow supplements attached to mergedID.
	foldedSet := map[string]bool{spec.RootEntryID: true}
	seenSources := map[Anchor]bool{}
	var unionSources []Anchor
	for _, a := range root.SourceAnchors {
		if !seenSources[a] {
			seenSources[a] = true
			unionSources = append(unionSources, a)
		}
	}
	admittedMore := true
	for admittedMore {
		admittedMore = false
		for _, l := range spec.Document.Links {
			if l.Kind != LinkKindSupplements {
				continue
			}
			if l.Source.Kind != AnchorKindKnowledgeEntry || l.Target.Kind != AnchorKindKnowledgeEntry {
				continue
			}
			if l.Source.DocumentID != spec.Document.ID || l.Target.DocumentID != spec.Document.ID {
				continue
			}
			if l.Source.Revision != "" || l.Target.Revision != "" {
				continue
			}
			if !foldedSet[l.Target.ID] || foldedSet[l.Source.ID] || !cluster[l.Source.ID] {
				continue
			}
			cand := entryByID[l.Source.ID]
			newSources := 0
			for _, a := range cand.SourceAnchors {
				if !seenSources[a] {
					newSources++
				}
			}
			if len(unionSources)+newSources > MaxEntrySources {
				continue
			}
			foldedSet[cand.ID] = true
			for _, a := range cand.SourceAnchors {
				if !seenSources[a] {
					seenSources[a] = true
					unionSources = append(unionSources, a)
				}
			}
			admittedMore = true
		}
	}

	if len(foldedSet) <= 1 {
		// Root already sits at MaxEntrySources; no additional supplement fits into this entry shard.
		return SupplementCompactionResult{
			Compacted:            false,
			FoldedEntryIDs:       []string{},
			PreservedSourceCount: len(unionSources),
		}, nil
	}

	var foldedIDs []string
	var unionTags []string
	seenTags := map[string]bool{}
	for _, t := range cleanStrings(spec.MergedTags) {
		seenTags[t] = true
		unionTags = append(unionTags, t)
	}
	// Preserve canonical document order for foldedIDs, unionSources, and unionTags.
	seenSources = map[Anchor]bool{}
	unionSources = nil
	for _, e := range spec.Document.Entries {
		if !foldedSet[e.ID] {
			continue
		}
		foldedIDs = append(foldedIDs, e.ID)
		for _, a := range e.SourceAnchors {
			if !seenSources[a] {
				seenSources[a] = true
				unionSources = append(unionSources, a)
			}
		}
		for _, t := range e.Tags {
			if !seenTags[t] {
				seenTags[t] = true
				unionTags = append(unionTags, t)
			}
		}
	}
	cluster = foldedSet

	title := strings.TrimSpace(spec.MergedTitle)
	text := strings.TrimSpace(spec.MergedText)
	if title == "" || text == "" {
		return SupplementCompactionResult{}, Invalidf("supplement compaction requires non-empty merged title and text")
	}

	mergedID := spec.MergedEntryID
	if mergedID == "" {
		var err error
		mergedID, err = DeriveEntryID(spec.Document.ID, len(spec.Document.Entries), HashText(title+"\x00"+text))
		if err != nil {
			return SupplementCompactionResult{}, err
		}
	}
	if _, exists := entryByID[mergedID]; exists {
		return SupplementCompactionResult{}, Invalidf("merged entry id %q already exists in document %s", mergedID, spec.Document.ID)
	}

	offeredByAnchor := make(map[Anchor]OfferedSource, len(spec.Offered))
	for _, o := range spec.Offered {
		if err := ValidateAnchor(o.Anchor); err != nil {
			return SupplementCompactionResult{}, err
		}
		offeredByAnchor[o.Anchor] = o
	}
	for _, a := range unionSources {
		if _, ok := offeredByAnchor[a]; !ok {
			return SupplementCompactionResult{}, Invalidf("supplement compaction missing constituent source anchor %s from offered set", a.ID)
		}
	}

	nextEntries := make([]Entry, 0, len(spec.Document.Entries)+1)
	for _, e := range spec.Document.Entries {
		switch {
		case cluster[e.ID]:
			cp := e
			cp.Status = EntryStatusSuperseded
			cp.MergedInto = mergedID
			nextEntries = append(nextEntries, cp)
		case e.Status == EntryStatusSuperseded && cluster[e.MergedInto]:
			cp := e
			cp.MergedInto = mergedID
			nextEntries = append(nextEntries, cp)
		default:
			nextEntries = append(nextEntries, e)
		}
	}
	nextEntries = append(nextEntries, Entry{
		ID:            mergedID,
		Title:         title,
		Text:          text,
		SourceAnchors: unionSources,
		Tags:          unionTags,
		Status:        EntryStatusDraft,
	})

	isFoldedLocal := func(a Anchor) bool {
		return a.Kind == AnchorKindKnowledgeEntry && a.DocumentID == spec.Document.ID && a.Revision == "" && cluster[a.ID]
	}
	mergedLocalAnchor := Anchor{
		Kind:       AnchorKindKnowledgeEntry,
		DocumentID: spec.Document.ID,
		ID:         mergedID,
	}

	var nextLinks []Link
	seenLinkID := map[string]bool{}
	for _, l := range spec.Document.Links {
		srcFolded := isFoldedLocal(l.Source)
		dstFolded := isFoldedLocal(l.Target)
		if srcFolded && dstFolded {
			continue
		}
		cp := l
		cp.ID = ""
		if srcFolded {
			cp.Source = mergedLocalAnchor
		}
		if dstFolded {
			cp.Target = mergedLocalAnchor
		}
		if AnchorEqual(cp.Source, cp.Target) {
			continue
		}
		lid, err := DeriveLinkID(cp)
		if err != nil {
			return SupplementCompactionResult{}, err
		}
		if seenLinkID[lid] {
			continue
		}
		seenLinkID[lid] = true
		cp.ID = lid
		nextLinks = append(nextLinks, cp)
	}

	manifest, err := buildManifestFromOffered(nextEntries, nextLinks, offeredByAnchor, spec.GeneratedAt)
	if err != nil {
		return SupplementCompactionResult{}, err
	}

	nextDoc, err := FinalizeDocument(Document{
		DayKey:           spec.Document.DayKey,
		PreviousRevision: spec.Document.Revision,
		Entries:          nextEntries,
		Links:            nextLinks,
		Manifest:         manifest,
		GeneratedAt:      spec.GeneratedAt,
		GeneratedBy:      spec.GeneratedBy,
		Coverage:         spec.Document.Coverage,
	})
	if err != nil {
		return SupplementCompactionResult{}, err
	}
	wr := WriteRequest{
		Document:         nextDoc,
		ExpectedRevision: spec.Document.Revision,
		Offered:          spec.Offered,
		UsedAnchors:      spec.UsedAnchors,
	}
	if err := ValidateWriteRequest(wr); err != nil {
		return SupplementCompactionResult{}, err
	}
	return SupplementCompactionResult{
		Compacted:            true,
		FoldedEntryIDs:       foldedIDs,
		PreservedSourceCount: len(unionSources),
		WriteRequest:         wr,
	}, nil
}

// InlineCandidate pairs one entry with its pinned knowledge_entry anchor for
// Step-0 inline prompt packing and FeedbackEvent utility demotion.
type InlineCandidate struct {
	Anchor Anchor `json:"anchor"`
	Entry  Entry  `json:"entry"`
}

// InlineBudgetPolicy configures Step-0 inline packing and FeedbackEvent-based
// low-yield draft demotion.
type InlineBudgetPolicy struct {
	ByteBudget               int `json:"byte_budget"`
	MinDeliveriesForDemotion int `json:"min_deliveries_for_demotion"`
	MinFailedForDemotion     int `json:"min_failed_for_demotion"`
}

// FeedbackUtilityStats summarizes observed/delivered/cited/retained funnel
// counts for one canonical FeedbackRef.
type FeedbackUtilityStats struct {
	Observed            int `json:"observed"`
	Delivered           int `json:"delivered"`
	Cited               int `json:"cited"`
	Retained            int `json:"retained"`
	CompletedDeliveries int `json:"completed_deliveries"`
	FailedDeliveries    int `json:"failed_deliveries"`
	RecallCompensations int `json:"recall_compensations"`
}

// FeedbackAttribution distinguishes Step-0 inline interference (delivered in
// prompt but unused/failed) from recall compensation (missed at Step-0, pulled
// on-demand via search, and cited/retained).
type FeedbackAttribution string

const (
	FeedbackAttributionNeutral            FeedbackAttribution = "neutral"
	FeedbackAttributionProductive         FeedbackAttribution = "productive"
	FeedbackAttributionInterference       FeedbackAttribution = "executor_interference"
	FeedbackAttributionRecallCompensation FeedbackAttribution = "recall_compensation"
)

// InlineSelectionReceipt accounts for every Step-0 inline candidate without
// silent truncation.
type InlineSelectionReceipt struct {
	Version         string            `json:"version"`
	BudgetBytes     int               `json:"budget_bytes"`
	UsedBytes       int               `json:"used_bytes"`
	Admitted        []InlineCandidate `json:"admitted"`
	DemotedLowYield []string          `json:"demoted_low_yield"`
	SkippedInactive []string          `json:"skipped_inactive"`
	DeferredBudget  []string          `json:"deferred_budget"`
}

// InlineEntryBytes computes the exact atomic byte footprint of an entry
// ("<title>\n<text>" when Title is non-empty, else "<text>").
func InlineEntryBytes(e Entry) int {
	if e.Title == "" {
		return len(e.Text)
	}
	return len(e.Title) + 1 + len(e.Text)
}

// AggregateFeedbackUtility validates events and tallies per-ref funnel counts.
func AggregateFeedbackUtility(events []FeedbackEvent) (map[string]FeedbackUtilityStats, error) {
	stats := make(map[string]FeedbackUtilityStats)
	for _, ev := range events {
		if err := ValidateFeedbackEvent(ev); err != nil {
			return nil, err
		}
		for _, obs := range ev.Observed {
			s := stats[obs.Ref]
			s.Observed++
			stats[obs.Ref] = s
		}
		disclosureByRef := make(map[string]string, len(ev.Delivered))
		for _, del := range ev.Delivered {
			disclosureByRef[del.Ref] = del.Disclosure
			s := stats[del.Ref]
			s.Delivered++
			switch ev.Outcome {
			case "completed":
				s.CompletedDeliveries++
			case "failed":
				s.FailedDeliveries++
			}
			stats[del.Ref] = s
		}
		compensated := make(map[string]bool)
		isRecallComp := func(ref string) bool {
			return ev.Kind == "branch_source" || disclosureByRef[ref] == "metadata"
		}
		for _, ref := range ev.Cited {
			s := stats[ref]
			s.Cited++
			if isRecallComp(ref) && !compensated[ref] {
				s.RecallCompensations++
				compensated[ref] = true
			}
			stats[ref] = s
		}
		for _, ref := range ev.Retained {
			s := stats[ref]
			s.Retained++
			if isRecallComp(ref) && !compensated[ref] {
				s.RecallCompensations++
				compensated[ref] = true
			}
			stats[ref] = s
		}
	}
	return stats, nil
}

// SelectInlineEntries filters inactive and low-yield draft entries using
// recorded FeedbackEvents and packs surviving candidates block-atomically
// within policy.ByteBudget (never truncating entry prose).
func SelectInlineEntries(candidates []InlineCandidate, events []FeedbackEvent, policy InlineBudgetPolicy) (InlineSelectionReceipt, error) {
	budget := policy.ByteBudget
	if budget <= 0 {
		budget = DefaultInlineByteBudget
	}
	minDel := policy.MinDeliveriesForDemotion
	if minDel <= 0 {
		minDel = DefaultMinDeliveriesForDraftDemote
	}
	minFail := policy.MinFailedForDemotion
	if minFail <= 0 {
		minFail = DefaultMinFailedRunsForDraftDemote
	}

	statsByRef, err := AggregateFeedbackUtility(events)
	if err != nil {
		return InlineSelectionReceipt{}, err
	}

	out := InlineSelectionReceipt{
		Version:         InlineSelectionReceiptVersion,
		BudgetBytes:     budget,
		Admitted:        []InlineCandidate{},
		DemotedLowYield: []string{},
		SkippedInactive: []string{},
		DeferredBudget:  []string{},
	}

	for _, c := range candidates {
		if err := ValidateAnchor(c.Anchor); err != nil {
			return InlineSelectionReceipt{}, err
		}
		if c.Entry.Status != EntryStatusActive && c.Entry.Status != EntryStatusDraft {
			out.SkippedInactive = append(out.SkippedInactive, c.Entry.ID)
			continue
		}
		if c.Entry.Status == EntryStatusDraft {
			ref, err := FeedbackRef(FeedbackSource{Anchor: c.Anchor, Disclosure: "text"})
			if err != nil {
				return InlineSelectionReceipt{}, err
			}
			st := statsByRef[ref]
			zeroYield := st.Delivered >= minDel && st.Cited == 0 && st.Retained == 0
			netFailed := st.FailedDeliveries >= minFail && st.FailedDeliveries > st.CompletedDeliveries && st.Retained == 0
			if zeroYield || netFailed {
				out.DemotedLowYield = append(out.DemotedLowYield, c.Entry.ID)
				continue
			}
		}
		cost := InlineEntryBytes(c.Entry)
		if out.UsedBytes+cost > budget {
			out.DeferredBudget = append(out.DeferredBudget, c.Entry.ID)
			continue
		}
		out.Admitted = append(out.Admitted, c)
		out.UsedBytes += cost
	}
	return out, nil
}

func cleanStrings(in []string) []string {
	out := make([]string, 0, len(in))
	seen := make(map[string]bool, len(in))
	for _, raw := range in {
		s := strings.TrimSpace(raw)
		if s == "" || seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	return out
}

func buildManifestFromOffered(entries []Entry, links []Link, offered map[Anchor]OfferedSource, servedAt time.Time) (SourceManifest, error) {
	var ordered []Anchor
	seen := map[Anchor]bool{}
	requireOffered := func(a Anchor) error {
		if seen[a] {
			return nil
		}
		if _, ok := offered[a]; !ok {
			return Invalidf("cited anchor %s is missing from offered set", a.ID)
		}
		seen[a] = true
		ordered = append(ordered, a)
		return nil
	}
	for _, e := range entries {
		for _, a := range e.SourceAnchors {
			if err := requireOffered(a); err != nil {
				return SourceManifest{}, err
			}
		}
	}
	for _, l := range links {
		for _, a := range l.Supporting {
			if err := requireOffered(a); err != nil {
				return SourceManifest{}, err
			}
		}
	}
	items := make([]Evidence, 0, len(ordered))
	for i, a := range ordered {
		off := offered[a]
		cov := DisclosureComplete
		var bo, bl int64
		if a.Kind == AnchorKindSessionResult || a.Kind == AnchorKindSessionQuery {
			if a.ByteLength > 0 && a.ByteOffset > 0 {
				cov = DisclosurePartial
				bo = a.ByteOffset
				bl = a.ByteLength
			}
		}
		items = append(items, Evidence{
			Alias:       aliasForIndex(i + 1),
			Anchor:      a,
			Role:        off.Role,
			ContentHash: off.ContentHash,
			Coverage:    cov,
			ByteOffset:  bo,
			ByteLength:  bl,
			ServedAt:    servedAt,
		})
	}
	return SourceManifest{
		ContractVersion: ManifestContractVersion,
		Items:           items,
	}, nil
}

func aliasForIndex(n int) string {
	if n <= 0 {
		return "E1"
	}
	var digits [20]byte
	pos := len(digits)
	for n > 0 {
		pos--
		digits[pos] = byte('0' + (n % 10))
		n /= 10
	}
	return "E" + string(digits[pos:])
}

// ClassifyFeedbackAttribution separates Step-0 inline executor interference
// from on-demand recall compensation so routing boosts missing-recall cues
// while demoting noisy inline drafts.
func ClassifyFeedbackAttribution(st FeedbackUtilityStats, minDeliveries, minFailed int) FeedbackAttribution {
	if minDeliveries <= 0 {
		minDeliveries = DefaultMinDeliveriesForDraftDemote
	}
	if minFailed <= 0 {
		minFailed = DefaultMinFailedRunsForDraftDemote
	}
	zeroYield := st.Delivered >= minDeliveries && st.Cited == 0 && st.Retained == 0
	netFailed := st.FailedDeliveries >= minFailed && st.FailedDeliveries > st.CompletedDeliveries && st.Retained == 0
	if zeroYield || netFailed {
		return FeedbackAttributionInterference
	}
	if st.RecallCompensations > 0 && st.RecallCompensations*2 >= st.Delivered {
		return FeedbackAttributionRecallCompensation
	}
	if st.Cited > 0 || st.Retained > 0 {
		return FeedbackAttributionProductive
	}
	return FeedbackAttributionNeutral
}

// EvenSplitHopCaps returns cumulative hyperedge caps ceil(totalEdges*(j+1)/hops)
// across j = 0..hops-1 for active on-demand multi-hop graph search tools
// (such as scan_d_all or inspect_d_closure) so early high-degree hubs cannot
// starve cross-session multi-hop bridge edges. Do not use to pad Step-0 inline
// prompts, which must remain high-SNR and sparse.
func EvenSplitHopCaps(totalEdges, hops int) []int {
	if totalEdges <= 0 || hops <= 0 {
		return []int{}
	}
	caps := make([]int, hops)
	for j := 0; j < hops; j++ {
		caps[j] = (totalEdges*(j+1) + hops - 1) / hops
	}
	return caps
}

// PassesStructureDensityGate returns true iff edgeCount/groupCount >= minEdgesPerGroup
// (preventing noisy multi-hop walks over structure-poor graphs).
func PassesStructureDensityGate(edgeCount, groupCount int, minEdgesPerGroup float64) bool {
	if groupCount <= 0 {
		return false
	}
	if minEdgesPerGroup <= 0 {
		return edgeCount > 0
	}
	return float64(edgeCount)/float64(groupCount) >= minEdgesPerGroup
}

// EpistemicCoverageReceipt quantifies Step-0 blind spots ($0 LLM) so an active
// tool-calling agent does not suffer premature stopping without padding Step-0
// with low-likelihood-ratio snippets.
type EpistemicCoverageReceipt struct {
	TotalSessions                 int  `json:"total_sessions"`
	LexicalHitSessions            int  `json:"lexical_hit_sessions"`
	Step0InspectedSessions        int  `json:"step0_inspected_sessions"`
	UninspectedHitSessions        int  `json:"uninspected_hit_sessions"`
	TotalActiveSlots              int  `json:"total_active_slots"`
	Step0DeliveredSlots           int  `json:"step0_delivered_slots"`
	DeferredActiveSlots           int  `json:"deferred_active_slots"`
	UnverifiedPreChangepointSlots int  `json:"unverified_pre_changepoint_slots"`
	RequiresActiveSearch          bool `json:"requires_active_search"`
}

// BuildCoverageReceipt computes deterministic Step-0 coverage blind spots.
func BuildCoverageReceipt(totalSessions, lexicalHitSessions, step0HitSessions, totalActiveSlots, step0DeliveredSlots, unverifiedPreChangepoint int) EpistemicCoverageReceipt {
	if totalSessions < 0 {
		totalSessions = 0
	}
	if lexicalHitSessions < 0 {
		lexicalHitSessions = 0
	}
	if step0HitSessions < 0 {
		step0HitSessions = 0
	}
	uninspected := lexicalHitSessions - step0HitSessions
	if uninspected < 0 {
		uninspected = 0
	}
	if totalActiveSlots < 0 {
		totalActiveSlots = 0
	}
	if step0DeliveredSlots < 0 {
		step0DeliveredSlots = 0
	}
	deferred := totalActiveSlots - step0DeliveredSlots
	if deferred < 0 {
		deferred = 0
	}
	if unverifiedPreChangepoint < 0 {
		unverifiedPreChangepoint = 0
	}
	return EpistemicCoverageReceipt{
		TotalSessions:                 totalSessions,
		LexicalHitSessions:            lexicalHitSessions,
		Step0InspectedSessions:        step0HitSessions,
		UninspectedHitSessions:        uninspected,
		TotalActiveSlots:              totalActiveSlots,
		Step0DeliveredSlots:           step0DeliveredSlots,
		DeferredActiveSlots:           deferred,
		UnverifiedPreChangepointSlots: unverifiedPreChangepoint,
		RequiresActiveSearch:          uninspected > 0 || deferred > 0 || unverifiedPreChangepoint > 0,
	}
}

// FormatLine renders a canonical < 200 B Step-0 coverage receipt line.
func (r EpistemicCoverageReceipt) FormatLine() string {
	req := "false"
	if r.RequiresActiveSearch {
		req = "true"
	}
	var b strings.Builder
	b.Grow(180)
	b.WriteString("[CoverageReceipt matched_sessions=")
	b.WriteString(strconv.Itoa(r.LexicalHitSessions))
	b.WriteByte('/')
	b.WriteString(strconv.Itoa(r.TotalSessions))
	b.WriteString(" step0_sessions=")
	b.WriteString(strconv.Itoa(r.Step0InspectedSessions))
	b.WriteString(" uninspected_hit_sessions=")
	b.WriteString(strconv.Itoa(r.UninspectedHitSessions))
	b.WriteString(" active_d_slots=")
	b.WriteString(strconv.Itoa(r.Step0DeliveredSlots))
	b.WriteByte('/')
	b.WriteString(strconv.Itoa(r.TotalActiveSlots))
	b.WriteString(" deferred_d_slots=")
	b.WriteString(strconv.Itoa(r.DeferredActiveSlots))
	if r.UnverifiedPreChangepointSlots > 0 {
		b.WriteString(" pre_changepoint_slots=")
		b.WriteString(strconv.Itoa(r.UnverifiedPreChangepointSlots))
	}
	b.WriteString(" requires_active_search=")
	b.WriteString(req)
	b.WriteByte(']')
	return b.String()
}

// ContextRouteKind selects between Section 6 lossless raw-history passthrough
// and bounded discriminative hypergraph pull.
type ContextRouteKind string

const (
	RouteRawPassthrough        ContextRouteKind = "raw_m0_passthrough"
	RouteBoundedDiscriminative ContextRouteKind = "bounded_discriminative"
)

// ContextRouteInput captures observable runtime state for Section 6 routing.
type ContextRouteInput struct {
	CumulativeTokens         int     `json:"cumulative_tokens"`
	WindowTokenLimit         int     `json:"window_token_limit"`
	ReserveRatio             float64 `json:"reserve_ratio"`
	HasEvaluativeSupervision bool    `json:"has_evaluative_supervision"`
	HasCrossRegimeConflict   bool    `json:"has_cross_regime_conflict"`
	HasCompactionCheckpoint  bool    `json:"has_compaction_checkpoint"`
}

// ContextRouteDecision reports the chosen context strategy and trigger reason.
type ContextRouteDecision struct {
	Route               ContextRouteKind `json:"route"`
	EffectiveTokenLimit int              `json:"effective_token_limit"`
	Reason              string           `json:"reason"`
}

// SelectContextRoute implements SMASH Section 6 dual-regime context routing:
// unsupervised observational streams within the model's safe token window pass
// raw M0 through losslessly, whereas evaluative outcome supervision, regime
// changepoints/conflicts, compaction checkpoints, or token overflow switch to
// the bounded discriminative frontier.
func SelectContextRoute(in ContextRouteInput) ContextRouteDecision {
	reserve := in.ReserveRatio
	if reserve <= 0 || reserve >= 0.9 {
		reserve = 0.10
	}
	effLimit := int(float64(in.WindowTokenLimit) * (1.0 - reserve))
	if effLimit <= 0 {
		effLimit = 0
	}
	switch {
	case in.HasCompactionCheckpoint:
		return ContextRouteDecision{Route: RouteBoundedDiscriminative, EffectiveTokenLimit: effLimit, Reason: "compaction_checkpoint"}
	case in.HasCrossRegimeConflict:
		return ContextRouteDecision{Route: RouteBoundedDiscriminative, EffectiveTokenLimit: effLimit, Reason: "cross_regime_conflict"}
	case in.HasEvaluativeSupervision:
		return ContextRouteDecision{Route: RouteBoundedDiscriminative, EffectiveTokenLimit: effLimit, Reason: "evaluative_supervision_active"}
	case effLimit == 0 || in.CumulativeTokens > effLimit:
		return ContextRouteDecision{Route: RouteBoundedDiscriminative, EffectiveTokenLimit: effLimit, Reason: "token_window_exceeded"}
	default:
		return ContextRouteDecision{Route: RouteRawPassthrough, EffectiveTokenLimit: effLimit, Reason: "unsupervised_within_window"}
	}
}

var defaultAllowedClosureViews = []string{
	"v_visible_m0",
	"v_visible_e",
	"v_active_d",
	"v_d_observations",
}

const maxClosureSQLParenDepth = 64

var forbiddenSQLKeywords = map[string]bool{
	"insert":              true,
	"update":              true,
	"delete":              true,
	"drop":                true,
	"alter":               true,
	"create":              true,
	"attach":              true,
	"detach":              true,
	"pragma":              true,
	"vacuum":              true,
	"reindex":             true,
	"begin":               true,
	"commit":              true,
	"rollback":            true,
	"savepoint":           true,
	"release":             true,
	"transaction":         true,
	"load_extension":      true,
	"grant":               true,
	"revoke":              true,
	"truncate":            true,
	"copy":                true,
	"call":                true,
	"do":                  true,
	"execute":             true,
	"prepare":             true,
	"deallocate":          true,
	"set":                 true,
	"reset":               true,
	"show":                true,
	"explain":             true,
	"analyze":             true,
	"lock":                true,
	"into":                true,
	"merge":               true,
	"returning":           true,
	"values":              true,
	"uescape":             true,
	"pg_read_file":        true,
	"pg_read_binary_file": true,
	"pg_ls_dir":           true,
	"pg_stat_file":        true,
	"lo_import":           true,
	"lo_export":           true,
	"readfile":            true,
	"writefile":           true,
}

var selectClauseBoundaries = map[string]bool{
	"from":      true,
	"where":     true,
	"group":     true,
	"having":    true,
	"window":    true,
	"order":     true,
	"limit":     true,
	"offset":    true,
	"fetch":     true,
	"for":       true,
	"union":     true,
	"intersect": true,
	"except":    true,
	"select":    true,
	"with":      true,
	"join":      true,
	"inner":     true,
	"cross":     true,
	"natural":   true,
	"outer":     true,
	"on":        true,
	"using":     true,
	"lateral":   true,
}

var sqlReservedTableAlias = map[string]bool{
	"from":      true,
	"where":     true,
	"group":     true,
	"having":    true,
	"window":    true,
	"order":     true,
	"limit":     true,
	"offset":    true,
	"fetch":     true,
	"for":       true,
	"union":     true,
	"intersect": true,
	"except":    true,
	"select":    true,
	"with":      true,
	"join":      true,
	"inner":     true,
	"left":      true,
	"right":     true,
	"full":      true,
	"cross":     true,
	"natural":   true,
	"outer":     true,
	"on":        true,
	"using":     true,
	"lateral":   true,
	"as":        true,
	"into":      true,
}

type sqlTokenKind uint8

const (
	sqlTokIdent sqlTokenKind = iota
	sqlTokQuotedIdent
	sqlTokString
	sqlTokNumber
	sqlTokLParen
	sqlTokRParen
	sqlTokComma
	sqlTokDot
	sqlTokOp
)

type sqlToken struct {
	kind sqlTokenKind
	val  string
}

// ValidateReadOnlyClosureSQL enforces that an agent-authored SQL query is a
// single comment-free read-only SELECT / WITH query referencing strictly
// closure-filtered views (Visible_T \ W^up_T), failing closed on mutations,
// PRAGMAs, system catalogs, comma-joins, schema-qualified tables, table-valued
// functions, or raw unfiltered base tables.
func ValidateReadOnlyClosureSQL(sqlQuery string, allowedViews []string) error {
	tokens, err := scanClosureSQL(sqlQuery)
	if err != nil {
		return err
	}
	if len(tokens) == 0 {
		return Invalidf("closure SQL contains no tokens")
	}
	if len(allowedViews) == 0 {
		allowedViews = defaultAllowedClosureViews
	}
	allowedSet := make(map[string]bool, len(allowedViews))
	for _, v := range allowedViews {
		name := strings.ToLower(strings.TrimSpace(v))
		if name != "" {
			allowedSet[name] = true
		}
	}

	first := tokens[0]
	if first.kind != sqlTokLParen && (first.kind != sqlTokIdent || (first.val != "select" && first.val != "with")) {
		return Invalidf("closure SQL must start with SELECT or WITH, got %q", first.val)
	}

	for i, tok := range tokens {
		if tok.kind != sqlTokIdent {
			continue
		}
		if forbiddenSQLKeywords[tok.val] {
			return Invalidf("forbidden keyword %q in read-only closure SQL", tok.val)
		}
		if tok.val == "replace" {
			if i == 0 || i+1 >= len(tokens) || tokens[i+1].kind != sqlTokLParen {
				return Invalidf("forbidden keyword %q in read-only closure SQL", tok.val)
			}
		}
		if tok.val == "for" && i+1 < len(tokens) && tokens[i+1].kind == sqlTokIdent {
			switch tokens[i+1].val {
			case "update", "share", "no", "key":
				return Invalidf("FOR locking clause is disallowed in read-only closure SQL")
			}
		}
	}

	parser := &closureSQLParser{
		tokens:     tokens,
		allowedSet: allowedSet,
	}
	if err := parser.parseQuery(nil); err != nil {
		return err
	}
	if parser.pos != len(parser.tokens) {
		return Invalidf("unexpected trailing token %q in closure SQL", parser.tokens[parser.pos].val)
	}
	if !parser.referencedView {
		return Invalidf("closure SQL must query at least one authorized closure-filtered view")
	}
	return nil
}

func isSQLIdentStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

func isSQLIdentContinue(c byte) bool {
	return isSQLIdentStart(c) || (c >= '0' && c <= '9')
}

func scanClosureSQL(raw string) ([]sqlToken, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, Invalidf("closure SQL query must not be empty")
	}
	var tokens []sqlToken
	n := len(trimmed)
	for i := 0; i < n; {
		ch := trimmed[i]
		if (ch < 0x20 && ch != '\t' && ch != '\n' && ch != '\r') || ch == 0x7f {
			return nil, Invalidf("control characters are disallowed in closure SQL")
		}
		if ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' {
			i++
			continue
		}
		if ch == '-' && i+1 < n && trimmed[i+1] == '-' {
			return nil, Invalidf("SQL comments (--) are disallowed in closure SQL")
		}
		if ch == '/' && i+1 < n && trimmed[i+1] == '*' {
			return nil, Invalidf("SQL block comments (/*) are disallowed in closure SQL")
		}
		if ch == '*' && i+1 < n && trimmed[i+1] == '/' {
			return nil, Invalidf("SQL block comments (*/) are disallowed in closure SQL")
		}
		if ch == ';' {
			if strings.TrimSpace(trimmed[i+1:]) != "" {
				return nil, Invalidf("multiple SQL statements are disallowed in closure SQL")
			}
			break
		}
		switch ch {
		case '$':
			return nil, Invalidf("dollar-quoted strings and dollar tokens are disallowed in closure SQL")
		case '`':
			return nil, Invalidf("backtick identifiers are disallowed in closure SQL")
		case '[', ']':
			return nil, Invalidf("bracket identifiers are disallowed in closure SQL")
		case '\\':
			return nil, Invalidf("backslash escapes are disallowed in closure SQL")
		}

		if ch == '\'' {
			i++
			closed := false
			for i < n {
				if trimmed[i] == 0 {
					return nil, Invalidf("control characters are disallowed in closure SQL")
				}
				if trimmed[i] == '\'' {
					if i+1 < n && trimmed[i+1] == '\'' {
						i += 2
						continue
					}
					i++
					closed = true
					break
				}
				i++
			}
			if !closed {
				return nil, Invalidf("unterminated quote in closure SQL")
			}
			tokens = append(tokens, sqlToken{kind: sqlTokString, val: "''"})
			continue
		}

		if ch == '"' {
			i++
			var buf strings.Builder
			closed := false
			for i < n {
				if trimmed[i] == 0 {
					return nil, Invalidf("control characters are disallowed in closure SQL")
				}
				if trimmed[i] == '"' {
					if i+1 < n && trimmed[i+1] == '"' {
						buf.WriteByte('"')
						i += 2
						continue
					}
					i++
					closed = true
					break
				}
				buf.WriteByte(trimmed[i])
				i++
			}
			if !closed {
				return nil, Invalidf("unterminated quote in closure SQL")
			}
			if buf.Len() == 0 {
				return nil, Invalidf("empty double-quoted identifier in closure SQL")
			}
			tokens = append(tokens, sqlToken{kind: sqlTokQuotedIdent, val: buf.String()})
			continue
		}

		if (ch >= '0' && ch <= '9') || (ch == '.' && i+1 < n && trimmed[i+1] >= '0' && trimmed[i+1] <= '9') {
			start := i
			for i < n && trimmed[i] >= '0' && trimmed[i] <= '9' {
				i++
			}
			if i < n && trimmed[i] == '.' {
				i++
				for i < n && trimmed[i] >= '0' && trimmed[i] <= '9' {
					i++
				}
			}
			if i < n && (trimmed[i] == 'e' || trimmed[i] == 'E') {
				i++
				if i < n && (trimmed[i] == '+' || trimmed[i] == '-') {
					i++
				}
				if i >= n || trimmed[i] < '0' || trimmed[i] > '9' {
					return nil, Invalidf("malformed numeric literal in closure SQL")
				}
				for i < n && trimmed[i] >= '0' && trimmed[i] <= '9' {
					i++
				}
			}
			if i < n && (isSQLIdentStart(trimmed[i]) || trimmed[i] == '$') {
				return nil, Invalidf("malformed numeric literal in closure SQL")
			}
			tokens = append(tokens, sqlToken{kind: sqlTokNumber, val: trimmed[start:i]})
			continue
		}

		if isSQLIdentStart(ch) {
			start := i
			for i < n && isSQLIdentContinue(trimmed[i]) {
				i++
			}
			word := strings.ToLower(trimmed[start:i])
			if len(word) == 1 && i < n && (trimmed[i] == '\'' || trimmed[i] == '"') {
				return nil, Invalidf("escaped or prefixed literal %s%c is disallowed in closure SQL", trimmed[start:i], trimmed[i])
			}
			if word == "u" && i+1 < n && trimmed[i] == '&' && (trimmed[i+1] == '\'' || trimmed[i+1] == '"') {
				return nil, Invalidf("unicode escape literal U& is disallowed in closure SQL")
			}
			tokens = append(tokens, sqlToken{kind: sqlTokIdent, val: word})
			continue
		}

		switch ch {
		case '(':
			tokens = append(tokens, sqlToken{kind: sqlTokLParen, val: "("})
			i++
		case ')':
			tokens = append(tokens, sqlToken{kind: sqlTokRParen, val: ")"})
			i++
		case ',':
			tokens = append(tokens, sqlToken{kind: sqlTokComma, val: ","})
			i++
		case '.':
			tokens = append(tokens, sqlToken{kind: sqlTokDot, val: "."})
			i++
		case ':':
			if i+1 < n && trimmed[i+1] == ':' {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "::"})
				i += 2
			} else {
				return nil, Invalidf("named host parameter ':' is disallowed in closure SQL")
			}
		case '!':
			if i+1 < n && trimmed[i+1] == '=' {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "!="})
				i += 2
			} else if i+1 < n && trimmed[i+1] == '~' {
				if i+2 < n && trimmed[i+2] == '*' {
					tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "!~*"})
					i += 3
				} else {
					tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "!~"})
					i += 2
				}
			} else {
				return nil, Invalidf("unsupported operator '!' in closure SQL")
			}
		case '<':
			if i+1 < n && (trimmed[i+1] == '=' || trimmed[i+1] == '>') {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: trimmed[i : i+2]})
				i += 2
			} else if i+1 < n && trimmed[i+1] == '<' {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "<<"})
				i += 2
			} else {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "<"})
				i++
			}
		case '>':
			if i+1 < n && (trimmed[i+1] == '=' || trimmed[i+1] == '>') {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: trimmed[i : i+2]})
				i += 2
			} else {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: ">"})
				i++
			}
		case '|':
			if i+1 < n && trimmed[i+1] == '|' {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "||"})
				i += 2
			} else {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "|"})
				i++
			}
		case '-':
			if i+1 < n && trimmed[i+1] == '>' {
				if i+2 < n && trimmed[i+2] == '>' {
					tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "->>"})
					i += 3
				} else {
					tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "->"})
					i += 2
				}
			} else {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "-"})
				i++
			}
		case '~':
			if i+1 < n && trimmed[i+1] == '*' {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "~*"})
				i += 2
			} else {
				tokens = append(tokens, sqlToken{kind: sqlTokOp, val: "~"})
				i++
			}
		case '+', '*', '/', '%', '=', '&', '^', '?':
			tokens = append(tokens, sqlToken{kind: sqlTokOp, val: string(ch)})
			i++
		default:
			return nil, Invalidf("unsupported character %q in closure SQL", ch)
		}
	}
	return tokens, nil
}

type closureSQLParser struct {
	tokens         []sqlToken
	pos            int
	depth          int
	allowedSet     map[string]bool
	referencedView bool
}

func (p *closureSQLParser) peekKind(k sqlTokenKind) bool {
	return p.pos < len(p.tokens) && p.tokens[p.pos].kind == k
}

func (p *closureSQLParser) matchKind(k sqlTokenKind) bool {
	if p.peekKind(k) {
		p.pos++
		return true
	}
	return false
}

func (p *closureSQLParser) peekIdent(val string) bool {
	return p.pos < len(p.tokens) && p.tokens[p.pos].kind == sqlTokIdent && p.tokens[p.pos].val == val
}

func (p *closureSQLParser) peekIdentAt(offset int, val string) bool {
	idx := p.pos + offset
	return idx >= 0 && idx < len(p.tokens) && p.tokens[idx].kind == sqlTokIdent && p.tokens[idx].val == val
}

func (p *closureSQLParser) matchIdent(val string) bool {
	if p.peekIdent(val) {
		p.pos++
		return true
	}
	return false
}

func (p *closureSQLParser) describeCurrent() string {
	if p.pos >= len(p.tokens) {
		return "EOF"
	}
	return strconv.Quote(p.tokens[p.pos].val)
}

func copyCTEScope(src map[string]bool) map[string]bool {
	out := make(map[string]bool, len(src))
	for k, v := range src {
		if v {
			out[k] = true
		}
	}
	return out
}

func (p *closureSQLParser) enterParens() error {
	p.depth++
	if p.depth > maxClosureSQLParenDepth {
		return Invalidf("parenthesis nesting exceeds maximum depth %d in closure SQL", maxClosureSQLParenDepth)
	}
	return nil
}

func (p *closureSQLParser) leaveParens() error {
	if !p.matchKind(sqlTokRParen) {
		return Invalidf("expected ')' in closure SQL, got %s", p.describeCurrent())
	}
	p.depth--
	return nil
}

func (p *closureSQLParser) parseQuery(scopeCTEs map[string]bool) error {
	localCTEs := copyCTEScope(scopeCTEs)
	if p.matchIdent("with") {
		isRecursive := p.matchIdent("recursive")
		for {
			if !p.peekKind(sqlTokIdent) {
				return Invalidf("expected CTE identifier after WITH, got %s", p.describeCurrent())
			}
			cteName := p.tokens[p.pos].val
			if sqlReservedTableAlias[cteName] {
				return Invalidf("invalid CTE identifier %q in closure SQL", cteName)
			}
			if p.allowedSet[cteName] || localCTEs[cteName] {
				return Invalidf("CTE %q must not shadow an authorized view or duplicate CTE", cteName)
			}
			p.pos++

			if p.matchKind(sqlTokLParen) {
				if err := p.enterParens(); err != nil {
					return err
				}
				if err := p.parseIdentListUntilRParen(); err != nil {
					return err
				}
			}

			if !p.matchIdent("as") {
				return Invalidf("expected AS in CTE %q declaration, got %s", cteName, p.describeCurrent())
			}
			if !p.matchKind(sqlTokLParen) {
				return Invalidf("expected '(' after AS in CTE %q declaration, got %s", cteName, p.describeCurrent())
			}
			if err := p.enterParens(); err != nil {
				return err
			}
			bodyScope := copyCTEScope(localCTEs)
			if isRecursive {
				bodyScope[cteName] = true
			}
			if err := p.parseQuery(bodyScope); err != nil {
				return err
			}
			if err := p.leaveParens(); err != nil {
				return err
			}
			localCTEs[cteName] = true

			if !p.matchKind(sqlTokComma) {
				break
			}
		}
	}
	return p.parseSelectChain(localCTEs)
}

func (p *closureSQLParser) parseSelectChain(scopeCTEs map[string]bool) error {
	if err := p.parseSelectOperand(scopeCTEs); err != nil {
		return err
	}
	for p.peekIdent("union") || p.peekIdent("intersect") || p.peekIdent("except") {
		p.pos++
		if p.matchIdent("all") || p.matchIdent("distinct") {
			// optional set quantifier
		}
		if err := p.parseSelectOperand(scopeCTEs); err != nil {
			return err
		}
	}
	return p.parseTrailingOrderLimit(scopeCTEs)
}

func (p *closureSQLParser) parseSelectOperand(scopeCTEs map[string]bool) error {
	if p.matchKind(sqlTokLParen) {
		if err := p.enterParens(); err != nil {
			return err
		}
		if err := p.parseQuery(scopeCTEs); err != nil {
			return err
		}
		return p.leaveParens()
	}
	return p.parseSelectCore(scopeCTEs)
}

func (p *closureSQLParser) parseSelectCore(scopeCTEs map[string]bool) error {
	if !p.matchIdent("select") {
		return Invalidf("closure SQL must start with SELECT or WITH, got %s", p.describeCurrent())
	}
	if p.matchIdent("distinct") {
		if p.matchIdent("on") {
			if !p.matchKind(sqlTokLParen) {
				return Invalidf("expected '(' after DISTINCT ON, got %s", p.describeCurrent())
			}
			if err := p.enterParens(); err != nil {
				return err
			}
			n, err := p.parseExprParens(scopeCTEs)
			if err != nil {
				return err
			}
			if n == 0 {
				return Invalidf("DISTINCT ON expression list must not be empty")
			}
			if err := p.leaveParens(); err != nil {
				return err
			}
		}
	} else {
		p.matchIdent("all")
	}

	projCount, err := p.parseClauseExpr(scopeCTEs, true)
	if err != nil {
		return err
	}
	if projCount == 0 {
		return Invalidf("SELECT projection list must not be empty")
	}

	if p.matchIdent("from") {
		if err := p.parseFromClause(scopeCTEs); err != nil {
			return err
		}
	}

	if p.matchIdent("where") {
		n, err := p.parseClauseExpr(scopeCTEs, false)
		if err != nil {
			return err
		}
		if n == 0 {
			return Invalidf("WHERE predicate must not be empty")
		}
	}

	if p.matchIdent("group") {
		if !p.matchIdent("by") {
			return Invalidf("expected BY after GROUP, got %s", p.describeCurrent())
		}
		n, err := p.parseClauseExpr(scopeCTEs, true)
		if err != nil {
			return err
		}
		if n == 0 {
			return Invalidf("GROUP BY list must not be empty")
		}
	}

	if p.matchIdent("having") {
		n, err := p.parseClauseExpr(scopeCTEs, false)
		if err != nil {
			return err
		}
		if n == 0 {
			return Invalidf("HAVING predicate must not be empty")
		}
	}

	if p.matchIdent("window") {
		n, err := p.parseClauseExpr(scopeCTEs, true)
		if err != nil {
			return err
		}
		if n == 0 {
			return Invalidf("WINDOW clause must not be empty")
		}
	}

	return p.parseTrailingOrderLimit(scopeCTEs)
}

func (p *closureSQLParser) parseTrailingOrderLimit(scopeCTEs map[string]bool) error {
	if p.peekIdent("for") {
		return Invalidf("FOR locking clause is disallowed in read-only closure SQL")
	}
	if p.matchIdent("order") {
		if !p.matchIdent("by") {
			return Invalidf("expected BY after ORDER, got %s", p.describeCurrent())
		}
		n, err := p.parseClauseExpr(scopeCTEs, true)
		if err != nil {
			return err
		}
		if n == 0 {
			return Invalidf("ORDER BY list must not be empty")
		}
	}
	for p.peekIdent("limit") || p.peekIdent("offset") || p.peekIdent("fetch") {
		kw := p.tokens[p.pos].val
		p.pos++
		n, err := p.parseClauseExpr(scopeCTEs, kw == "limit")
		if err != nil {
			return err
		}
		if n == 0 {
			return Invalidf("%s clause must not be empty", strings.ToUpper(kw))
		}
	}
	if p.peekIdent("for") {
		return Invalidf("FOR locking clause is disallowed in read-only closure SQL")
	}
	return nil
}

func (p *closureSQLParser) isJoinStart() bool {
	if p.pos >= len(p.tokens) || p.tokens[p.pos].kind != sqlTokIdent {
		return false
	}
	switch p.tokens[p.pos].val {
	case "join", "inner", "cross", "natural":
		return true
	case "left", "right", "full":
		return p.peekIdentAt(1, "join") || p.peekIdentAt(1, "outer")
	default:
		return false
	}
}

func (p *closureSQLParser) consumeJoinKeywords() error {
	if p.matchIdent("natural") {
		if p.matchIdent("inner") {
			// NATURAL INNER JOIN
		} else if p.matchIdent("left") || p.matchIdent("right") || p.matchIdent("full") {
			p.matchIdent("outer")
		}
		if !p.matchIdent("join") {
			return Invalidf("expected JOIN after NATURAL, got %s", p.describeCurrent())
		}
		return nil
	}
	if p.matchIdent("inner") || p.matchIdent("cross") {
		if !p.matchIdent("join") {
			return Invalidf("expected JOIN, got %s", p.describeCurrent())
		}
		return nil
	}
	if p.matchIdent("left") || p.matchIdent("right") || p.matchIdent("full") {
		p.matchIdent("outer")
		if !p.matchIdent("join") {
			return Invalidf("expected JOIN, got %s", p.describeCurrent())
		}
		return nil
	}
	if !p.matchIdent("join") {
		return Invalidf("expected JOIN, got %s", p.describeCurrent())
	}
	return nil
}

func (p *closureSQLParser) parseFromClause(scopeCTEs map[string]bool) error {
	if err := p.parseTableFactor(scopeCTEs, "FROM"); err != nil {
		return err
	}
	for {
		if p.peekKind(sqlTokComma) {
			return Invalidf("comma-joins in FROM clause are disallowed in closure SQL; use explicit JOIN")
		}
		if !p.isJoinStart() {
			break
		}
		if err := p.consumeJoinKeywords(); err != nil {
			return err
		}
		if err := p.parseTableFactor(scopeCTEs, "JOIN"); err != nil {
			return err
		}
		if p.matchIdent("on") {
			n, err := p.parseClauseExpr(scopeCTEs, false)
			if err != nil {
				return err
			}
			if n == 0 {
				return Invalidf("JOIN ON predicate must not be empty")
			}
		} else if p.matchIdent("using") {
			if !p.matchKind(sqlTokLParen) {
				return Invalidf("expected '(' after USING, got %s", p.describeCurrent())
			}
			if err := p.enterParens(); err != nil {
				return err
			}
			if err := p.parseIdentListUntilRParen(); err != nil {
				return err
			}
		}
	}
	return nil
}

func (p *closureSQLParser) parseTableFactor(scopeCTEs map[string]bool, afterKw string) error {
	if p.matchKind(sqlTokLParen) {
		if err := p.enterParens(); err != nil {
			return err
		}
		if err := p.parseQuery(scopeCTEs); err != nil {
			return err
		}
		if err := p.leaveParens(); err != nil {
			return err
		}
		return p.parseOptionalTableAlias()
	}

	if !p.peekKind(sqlTokIdent) {
		return Invalidf("unexpected token %s after %s", p.describeCurrent(), afterKw)
	}
	relName := p.tokens[p.pos].val
	p.pos++

	if p.peekKind(sqlTokDot) {
		return Invalidf("schema-qualified relation %q is disallowed in closure SQL", relName)
	}
	if p.peekKind(sqlTokLParen) {
		return Invalidf("table-valued function %q is disallowed in closure SQL", relName)
	}

	if scopeCTEs[relName] {
		return p.parseOptionalTableAlias()
	}
	if !p.allowedSet[relName] {
		return Invalidf("table %q is not an authorized closure-filtered view", relName)
	}
	p.referencedView = true
	return p.parseOptionalTableAlias()
}

func (p *closureSQLParser) parseOptionalTableAlias() error {
	hasAlias := false
	if p.matchIdent("as") {
		if p.peekKind(sqlTokQuotedIdent) {
			p.pos++
			hasAlias = true
		} else if p.peekKind(sqlTokIdent) && !sqlReservedTableAlias[p.tokens[p.pos].val] {
			p.pos++
			hasAlias = true
		} else {
			return Invalidf("expected table alias after AS, got %s", p.describeCurrent())
		}
	} else if p.peekKind(sqlTokQuotedIdent) {
		p.pos++
		hasAlias = true
	} else if p.peekKind(sqlTokIdent) && !sqlReservedTableAlias[p.tokens[p.pos].val] {
		p.pos++
		hasAlias = true
	}

	if hasAlias && p.matchKind(sqlTokLParen) {
		if err := p.enterParens(); err != nil {
			return err
		}
		if err := p.parseIdentListUntilRParen(); err != nil {
			return err
		}
	}
	return nil
}

func (p *closureSQLParser) parseIdentListUntilRParen() error {
	for {
		if !p.peekKind(sqlTokIdent) && !p.peekKind(sqlTokQuotedIdent) {
			return Invalidf("expected column identifier in list, got %s", p.describeCurrent())
		}
		p.pos++
		if p.matchKind(sqlTokComma) {
			continue
		}
		return p.leaveParens()
	}
}

func (p *closureSQLParser) parseClauseExpr(scopeCTEs map[string]bool, allowComma bool) (int, error) {
	count := 0
	for p.pos < len(p.tokens) {
		tok := p.tokens[p.pos]
		if tok.kind == sqlTokRParen {
			break
		}
		if tok.kind == sqlTokComma {
			if !allowComma {
				break
			}
			p.pos++
			count++
			continue
		}
		if tok.kind == sqlTokIdent {
			if tok.val == "is" {
				if p.peekIdentAt(1, "distinct") && p.peekIdentAt(2, "from") {
					p.pos += 3
					count += 3
					continue
				}
				if p.peekIdentAt(1, "not") && p.peekIdentAt(2, "distinct") && p.peekIdentAt(3, "from") {
					p.pos += 4
					count += 4
					continue
				}
			}
			if p.isJoinStart() || selectClauseBoundaries[tok.val] {
				break
			}
		}
		if tok.kind == sqlTokLParen {
			p.pos++
			if err := p.enterParens(); err != nil {
				return 0, err
			}
			if p.peekIdent("select") || p.peekIdent("with") {
				if err := p.parseQuery(scopeCTEs); err != nil {
					return 0, err
				}
			} else {
				if _, err := p.parseExprParens(scopeCTEs); err != nil {
					return 0, err
				}
			}
			if err := p.leaveParens(); err != nil {
				return 0, err
			}
			count++
			continue
		}
		p.pos++
		count++
	}
	return count, nil
}

func (p *closureSQLParser) parseExprParens(scopeCTEs map[string]bool) (int, error) {
	count := 0
	for p.pos < len(p.tokens) {
		tok := p.tokens[p.pos]
		if tok.kind == sqlTokRParen {
			break
		}
		if tok.kind == sqlTokLParen {
			p.pos++
			if err := p.enterParens(); err != nil {
				return 0, err
			}
			if p.peekIdent("select") || p.peekIdent("with") {
				if err := p.parseQuery(scopeCTEs); err != nil {
					return 0, err
				}
			} else {
				if _, err := p.parseExprParens(scopeCTEs); err != nil {
					return 0, err
				}
			}
			if err := p.leaveParens(); err != nil {
				return 0, err
			}
			count++
			continue
		}
		if tok.kind == sqlTokIdent {
			switch tok.val {
			case "union", "intersect", "except":
				p.pos++
				if p.matchIdent("all") || p.matchIdent("distinct") {
				}
				if err := p.parseSelectChain(scopeCTEs); err != nil {
					return 0, err
				}
				count++
				continue
			case "select", "with", "join":
				return 0, Invalidf("unexpected %s inside parenthesized expression in closure SQL", strings.ToUpper(tok.val))
			}
		}
		p.pos++
		count++
	}
	return count, nil
}

// AnchoredObservation stores one structured key-value / numerical observation
// byte-anchored to M0 so continuous statistics remain lossless and subject to
// Visible_T \ W^up_T fail-closed revocation.
type AnchoredObservation struct {
	ID           string             `json:"id"`
	SlotKey      string             `json:"slot_key"`
	Regime       string             `json:"regime,omitempty"`
	SourceRole   string             `json:"source_role,omitempty"`
	Dimensions   map[string]string  `json:"dimensions,omitempty"`
	Metrics      map[string]float64 `json:"metrics"`
	SourceAnchor Anchor             `json:"source_anchor"`
}

// ValidateAnchoredObservation verifies non-empty SlotKey, byte-anchored
// session_result SourceAnchor, explicit environment or tool_result SourceRole,
// and finite float64 metrics, failing closed on empty, organic, assistant,
// prediction, learning, or unknown roles.
func ValidateAnchoredObservation(obs AnchoredObservation) error {
	if strings.TrimSpace(obs.SlotKey) == "" {
		return Invalidf("anchored observation requires non-empty slot_key")
	}
	if !isEnvironmentWitnessRole(obs.SourceRole) {
		return Invalidf("anchored observation %q requires environment or tool_result source_role, got %q", obs.SlotKey, obs.SourceRole)
	}
	if err := ValidateAnchor(obs.SourceAnchor); err != nil {
		return err
	}
	if obs.SourceAnchor.Kind != AnchorKindSessionResult {
		return Invalidf("anchored observation %q requires session_result source_anchor, got %q", obs.SlotKey, obs.SourceAnchor.Kind)
	}
	if len(obs.Metrics) == 0 {
		return Invalidf("anchored observation %q requires at least one numeric metric", obs.SlotKey)
	}
	for k, v := range obs.Metrics {
		if strings.TrimSpace(k) == "" {
			return Invalidf("anchored observation %q has empty metric key", obs.SlotKey)
		}
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return Invalidf("anchored observation %q metric %q must be finite", obs.SlotKey, k)
		}
	}
	return nil
}

// FilterVisibleObservations returns only observations whose SourceAnchor passes
// Visible_T and is not excluded by W^up_T (withheld).
func FilterVisibleObservations(obs []AnchoredObservation, visible, withheld map[Anchor]bool) []AnchoredObservation {
	out := make([]AnchoredObservation, 0, len(obs))
	for _, o := range obs {
		if !visible[o.SourceAnchor] || withheld[o.SourceAnchor] {
			continue
		}
		out = append(out, o)
	}
	return out
}

// ConjunctiveCoverageInput parameterizes high-IDF conjunctive Step-0 blind-spot
// diagnostic telemetry.
type ConjunctiveCoverageInput struct {
	TotalSessions                int   `json:"total_sessions"`
	ConjunctiveHitSessions       []int `json:"conjunctive_hit_sessions"`
	Step0Sessions                []int `json:"step0_sessions"`
	TotalActiveSlots             int   `json:"total_active_slots"`
	Step0DeliveredSlots          int   `json:"step0_delivered_slots"`
	IsExhaustiveAggregationQuery bool  `json:"is_exhaustive_aggregation_query"`
}

// ConjunctiveCoverageReceipt records diagnostic set-difference telemetry over
// conjunctive entity-attribute session hits outside Step-0. RequiresActiveSearch
// and AllowExtendedToolBudget are strictly diagnostic telemetry flags, never a
// semantic existence biconditional.
type ConjunctiveCoverageReceipt struct {
	TotalSessions                  int   `json:"total_sessions"`
	ConjunctiveHitCount            int   `json:"conjunctive_hit_count"`
	Step0CoveredHitCount           int   `json:"step0_covered_hit_count"`
	UninspectedConjunctiveSessions []int `json:"uninspected_conjunctive_sessions"`
	DeferredActiveSlots            int   `json:"deferred_active_slots"`
	RequiresActiveSearch           bool  `json:"requires_active_search"`
	AllowExtendedToolBudget        bool  `json:"allow_extended_tool_budget"`
}

// BuildConjunctiveCoverageReceipt computes diagnostic set-difference telemetry
// for uninspected conjunctive hit sessions. RequiresActiveSearch and
// AllowExtendedToolBudget serve solely as diagnostic telemetry; runtime search
// accounting should prefer BuildPagedSearchReceipt.
func BuildConjunctiveCoverageReceipt(in ConjunctiveCoverageInput) ConjunctiveCoverageReceipt {
	step0Set := make(map[int]bool, len(in.Step0Sessions))
	for _, s := range in.Step0Sessions {
		step0Set[s] = true
	}
	seenHit := make(map[int]bool, len(in.ConjunctiveHitSessions))
	var uninspected []int
	covered := 0
	for _, s := range in.ConjunctiveHitSessions {
		if seenHit[s] {
			continue
		}
		seenHit[s] = true
		if step0Set[s] {
			covered++
		} else {
			uninspected = append(uninspected, s)
		}
	}
	sort.Ints(uninspected)
	deferred := in.TotalActiveSlots - in.Step0DeliveredSlots
	if deferred < 0 {
		deferred = 0
	}
	hasBlindSpot := len(uninspected) > 0 || (in.IsExhaustiveAggregationQuery && len(seenHit) > 0 && deferred > 0)
	allowExt := in.IsExhaustiveAggregationQuery && hasBlindSpot
	return ConjunctiveCoverageReceipt{
		TotalSessions:                  max(0, in.TotalSessions),
		ConjunctiveHitCount:            len(seenHit),
		Step0CoveredHitCount:           covered,
		UninspectedConjunctiveSessions: uninspected,
		DeferredActiveSlots:            deferred,
		RequiresActiveSearch:           allowExt,
		AllowExtendedToolBudget:        allowExt,
	}
}

// PagedSearchReceiptInput parameterizes neutral, scope-bound search delivery
// accounting over an authorized snapshot projection A_sigma, separating full
// ReadVerbatim turn reads (F) from clipped ReadExcerpt previews (P).
type PagedSearchReceiptInput struct {
	SnapshotRevision       string      `json:"snapshot_revision"`
	ScopeRole              string      `json:"scope_role"`
	PredicateMode          string      `json:"predicate_mode"`
	QueryDigest            string      `json:"query_digest"`
	AuthorizedMatchTurns   []int       `json:"authorized_match_turns"`
	TurnBatch              map[int]int `json:"turn_batch,omitempty"`
	DeliveredVerbatimTurns []int       `json:"delivered_verbatim_turns,omitempty"`
	DeliveredExcerptTurns  []int       `json:"delivered_excerpt_turns,omitempty"`
	PageOffset             int         `json:"page_offset"`
	PageLimit              int         `json:"page_limit"`
	ExactTotalKnown        bool        `json:"exact_total_known"`
}

// PagedSearchReceipt reports neutral, zero-regex search accounting. Turns that
// were only previewed via ReadExcerpt (P) remain in RemainingUnreadTurns (M \ F)
// and their batches remain in RemainingUnreadBatches (batches(M \ F)).
// DeliveredVerbatimCount and ReturnedExcerptCount are strictly intersected with
// the authorized match set M so out-of-scope turn IDs never inflate match counts.
type PagedSearchReceipt struct {
	Version                string `json:"version"`
	ScopeRole              string `json:"scope_role"`
	PredicateMode          string `json:"predicate_mode"`
	ExactTotalMatches      *int   `json:"exact_total_matches,omitempty"`
	ReturnedExcerptCount   int    `json:"returned_excerpt_count"`
	DeliveredVerbatimCount int    `json:"delivered_verbatim_count"`
	RemainingUnreadTurns   []int  `json:"remaining_unread_turns"`
	RemainingUnreadBatches []int  `json:"remaining_unread_batches"`
	MissingBatchMetadata   bool   `json:"missing_batch_metadata,omitempty"`
	Completeness           string `json:"completeness"`
	NextCursor             string `json:"next_cursor,omitempty"`
}

func pagedSearchCursorHash(snapshotRevision, scopeRole, predicateMode, queryDigest string, offset int) string {
	h := sha256.New()
	writeField := func(s string) {
		h.Write([]byte(strconv.Itoa(len(s))))
		h.Write([]byte(":"))
		h.Write([]byte(s))
		h.Write([]byte("\n"))
	}
	writeField(PagedSearchReceiptVersion)
	writeField(snapshotRevision)
	writeField(scopeRole)
	writeField(predicateMode)
	writeField(queryDigest)
	writeField(strconv.Itoa(offset))
	sum := h.Sum(nil)
	return hex.EncodeToString(sum)[:16]
}

func encodePagedSearchCursor(snapshotRevision, scopeRole, predicateMode, queryDigest string, offset int) string {
	return pagedSearchCursorPrefix + ":" + strconv.Itoa(offset) + ":" +
		pagedSearchCursorHash(snapshotRevision, scopeRole, predicateMode, queryDigest, offset)
}

// BuildPagedSearchReceipt derives deterministic, scope-bound ReadExcerpt vs.
// ReadVerbatim delivery accounting and a SHA-256-bound continuation cursor.
func BuildPagedSearchReceipt(in PagedSearchReceiptInput) PagedSearchReceipt {
	matchSet := make(map[int]bool, len(in.AuthorizedMatchTurns))
	matches := make([]int, 0, len(in.AuthorizedMatchTurns))
	for _, t := range in.AuthorizedMatchTurns {
		if !matchSet[t] {
			matchSet[t] = true
			matches = append(matches, t)
		}
	}
	sort.Ints(matches)

	// Strictly intersect F and P with the authorized match set M so out-of-scope
	// or unrelated turn deliveries can never exceed len(M).
	verbatimSet := make(map[int]bool, len(matches))
	for _, t := range in.DeliveredVerbatimTurns {
		if matchSet[t] {
			verbatimSet[t] = true
		}
	}
	excerptSet := make(map[int]bool, len(matches))
	for _, t := range in.DeliveredExcerptTurns {
		if matchSet[t] {
			excerptSet[t] = true
		}
	}

	deliveredMatchCount := 0
	unreadTurns := make([]int, 0, len(matches))
	unreadBatchSet := make(map[int]bool)
	unreadBatches := make([]int, 0)
	missingBatchMetadata := false
	for _, t := range matches {
		if verbatimSet[t] || excerptSet[t] {
			deliveredMatchCount++
		}
		if verbatimSet[t] {
			continue
		}
		unreadTurns = append(unreadTurns, t)
		b, ok := in.TurnBatch[t]
		if !ok {
			missingBatchMetadata = true
			continue
		}
		if !unreadBatchSet[b] {
			unreadBatchSet[b] = true
			unreadBatches = append(unreadBatches, b)
		}
	}
	sort.Ints(unreadBatches)

	var exactTotal *int
	if in.ExactTotalKnown {
		n := len(matches)
		exactTotal = &n
	}

	offset := in.PageOffset
	if offset < 0 {
		offset = 0
	}
	var nextCursor string
	if in.PageLimit > 0 && offset+in.PageLimit < len(matches) {
		nextOffset := offset + in.PageLimit
		nextCursor = encodePagedSearchCursor(
			in.SnapshotRevision,
			in.ScopeRole,
			in.PredicateMode,
			in.QueryDigest,
			nextOffset,
		)
	}

	completeness := "exact"
	switch {
	case !in.ExactTotalKnown || missingBatchMetadata || in.PageOffset < 0:
		completeness = "partial"
	case nextCursor != "":
		completeness = "paginated"
	case deliveredMatchCount < len(matches):
		if offset > 0 && offset < len(matches) && deliveredMatchCount >= len(matches)-offset {
			completeness = "paginated"
		} else {
			completeness = "partial"
		}
	}

	return PagedSearchReceipt{
		Version:                PagedSearchReceiptVersion,
		ScopeRole:              in.ScopeRole,
		PredicateMode:          in.PredicateMode,
		ExactTotalMatches:      exactTotal,
		ReturnedExcerptCount:   len(excerptSet),
		DeliveredVerbatimCount: len(verbatimSet),
		RemainingUnreadTurns:   unreadTurns,
		RemainingUnreadBatches: unreadBatches,
		MissingBatchMetadata:   missingBatchMetadata,
		Completeness:           completeness,
		NextCursor:             nextCursor,
	}
}

// VerifyPagedSearchCursor checks a psr1:<offset>:<hash16> cursor against the
// active authorized snapshot revision, role scope, predicate mode, query digest,
// and expected offset, failing closed with ErrInvalid on tampering or revocation.
func VerifyPagedSearchCursor(cursor, snapshotRevision, scopeRole, predicateMode, queryDigest string, expectedOffset int) error {
	if strings.TrimSpace(snapshotRevision) == "" {
		return Invalidf("paged search cursor requires non-empty snapshot revision")
	}
	if expectedOffset < 0 {
		return Invalidf("paged search cursor expected offset %d < 0", expectedOffset)
	}
	if strings.TrimSpace(cursor) == "" {
		return Invalidf("paged search cursor must not be empty")
	}
	parts := strings.Split(cursor, ":")
	if len(parts) != 3 || parts[0] != pagedSearchCursorPrefix {
		return Invalidf("malformed paged search cursor %q", cursor)
	}
	off, err := strconv.Atoi(parts[1])
	if err != nil || off < 0 {
		return Invalidf("invalid paged search cursor offset in %q", cursor)
	}
	if off != expectedOffset {
		return Invalidf("paged search cursor offset %d != expected %d", off, expectedOffset)
	}
	wantHash := pagedSearchCursorHash(snapshotRevision, scopeRole, predicateMode, queryDigest, off)
	if len(parts[2]) != 16 || parts[2] != wantHash {
		return Invalidf("paged search cursor binding mismatch for snapshot %q", snapshotRevision)
	}
	return nil
}

// ShouldReverifyPreChangepoint returns true iff changepointEpisode > 0,
// currentEpisode >= changepointEpisode, and no witness anchor of the rule
// falls within [changepointEpisode, currentEpisode]. Out-of-range future
// episode integers (ep > currentEpisode) never clear re-verification.
func ShouldReverifyPreChangepoint(anchorEpisodes []int, changepointEpisode, currentEpisode int) bool {
	if changepointEpisode <= 0 || currentEpisode < changepointEpisode {
		return false
	}
	for _, ep := range anchorEpisodes {
		if ep >= changepointEpisode && ep <= currentEpisode {
			return false
		}
	}
	return true
}

// SupportWitness records a typed post-changepoint environment or tool_result
// observation with content hash, covered slot/scope, entailment check, and outcome.
type SupportWitness struct {
	Episode         int    `json:"episode"`
	Turn            int    `json:"turn"`
	Role            string `json:"role"`
	ContentHash     string `json:"content_hash"`
	CoversSlot      string `json:"covers_slot"`
	CoversScope     string `json:"covers_scope,omitempty"`
	EntailsProperty bool   `json:"entails_property"`
	Outcome         string `json:"outcome"`
}

func isEnvironmentWitnessRole(role string) bool {
	switch role {
	case "environment", "tool_result":
		return true
	default:
		return false
	}
}

func isLowerHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < 64; i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

func canonicalSHA256Hex(h string) (string, bool) {
	raw := strings.TrimPrefix(h, hashPrefix)
	if !isLowerHex64(raw) {
		return "", false
	}
	return raw, true
}

func witnessDigestKey(episode, turn int, role, contentHash string) string {
	return strconv.Itoa(episode) + ":" + strconv.Itoa(turn) + ":" + role + ":" + contentHash
}

func isWitnessDigestVerified(verifiedDigests map[string]bool, w SupportWitness, hexDigest string) bool {
	if len(verifiedDigests) == 0 {
		return false
	}
	if verifiedDigests[witnessDigestKey(w.Episode, w.Turn, w.Role, w.ContentHash)] {
		return true
	}
	if verifiedDigests[witnessDigestKey(w.Episode, w.Turn, w.Role, hexDigest)] {
		return true
	}
	return verifiedDigests[witnessDigestKey(w.Episode, w.Turn, w.Role, hashPrefix+hexDigest)]
}

// VerifyPostChangepointSupportAt verifies post-changepoint support at an
// explicit decision cutoff (currentEpisode, currentTurn) against an
// authoritative verifiedDigests registry ("<episode>:<turn>:<role>:<content_hash>").
// It fails closed when currentTurn < 0, verifiedDigests is empty, any witness
// carries Turn < 0, Turn > currentTurn in currentEpisode, or a non-SHA-256
// ContentHash, or when no verified environment/tool_result support witness
// survives same-or-later contradictions up to the decision cutoff.
func VerifyPostChangepointSupportAt(
	slotKey, requiredScope string,
	changepointEpisode, currentEpisode, currentTurn int,
	verifiedDigests map[string]bool,
	witnesses []SupportWitness,
) bool {
	slotKey = strings.TrimSpace(slotKey)
	requiredScope = strings.TrimSpace(requiredScope)
	if slotKey == "" || changepointEpisode <= 0 || currentEpisode < changepointEpisode || currentTurn < 0 || len(verifiedDigests) == 0 {
		return false
	}

	var supports []SupportWitness
	var contradictions []SupportWitness
	for _, w := range witnesses {
		if w.Episode < changepointEpisode || w.Episode > currentEpisode {
			continue
		}
		if w.Turn < 0 {
			continue
		}
		if w.Episode == currentEpisode && w.Turn > currentTurn {
			continue
		}
		if !isEnvironmentWitnessRole(w.Role) {
			continue
		}
		if strings.TrimSpace(w.CoversSlot) != slotKey {
			continue
		}
		if requiredScope != "" && strings.TrimSpace(w.CoversScope) != requiredScope {
			continue
		}
		switch strings.TrimSpace(w.Outcome) {
		case "succeeded":
			hexDigest, ok := canonicalSHA256Hex(w.ContentHash)
			if ok && w.EntailsProperty && isWitnessDigestVerified(verifiedDigests, w, hexDigest) {
				supports = append(supports, w)
			}
		case "contradicted", "invalidated":
			contradictions = append(contradictions, w)
		}
	}

	for _, s := range supports {
		defeated := false
		for _, c := range contradictions {
			if c.Episode > s.Episode || (c.Episode == s.Episode && c.Turn >= s.Turn) {
				defeated = true
				break
			}
		}
		if !defeated {
			return true
		}
	}
	return false
}

// VerifyPostChangepointSupport returns true iff at least one environment or
// tool_result SupportWitness within [changepointEpisode, currentEpisode] carries
// Turn >= 0 and a valid 64-hex SHA-256 ContentHash, matches (slotKey, requiredScope),
// succeeded, and entails the required property, with no same-episode or later-episode
// contradicting or invalidated witness matching (slotKey, requiredScope).
// Because this episode-level helper lacks an explicit currentTurn cutoff and
// verifiedDigests registry, unverified higher turn numbers in the same episode
// never override an episode-level contradiction or invalidation; callers requiring
// sub-episode turn-ordered recovery must use VerifyPostChangepointSupportAt.
func VerifyPostChangepointSupport(slotKey, requiredScope string, changepointEpisode, currentEpisode int, witnesses []SupportWitness) bool {
	slotKey = strings.TrimSpace(slotKey)
	requiredScope = strings.TrimSpace(requiredScope)
	if slotKey == "" || changepointEpisode <= 0 || currentEpisode < changepointEpisode {
		return false
	}

	var supports []SupportWitness
	var contradictions []SupportWitness
	for _, w := range witnesses {
		if w.Episode < changepointEpisode || w.Episode > currentEpisode {
			continue
		}
		if w.Turn < 0 {
			continue
		}
		if !isEnvironmentWitnessRole(w.Role) {
			continue
		}
		if strings.TrimSpace(w.CoversSlot) != slotKey {
			continue
		}
		if requiredScope != "" && strings.TrimSpace(w.CoversScope) != requiredScope {
			continue
		}
		switch strings.TrimSpace(w.Outcome) {
		case "succeeded":
			if _, ok := canonicalSHA256Hex(w.ContentHash); ok && w.EntailsProperty {
				supports = append(supports, w)
			}
		case "contradicted", "invalidated":
			contradictions = append(contradictions, w)
		}
	}

	for _, s := range supports {
		defeated := false
		for _, c := range contradictions {
			if c.Episode >= s.Episode {
				defeated = true
				break
			}
		}
		if !defeated {
			return true
		}
	}
	return false
}
