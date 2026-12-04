// Command catslog-graph drives the real SMASH/catslog Go domain engine
// (core/knowledge) for BEAM-100K evaluation:
//   - Validates and finalizes per-day OKF v0.2 Agent Daily Knowledge documents
//     (ValidateDocument, DeriveDocumentID, DeriveEntryID, DeriveLinkID, DeriveRevision)
//   - Renders authorized static link views (RenderOKFWithLinks)
//   - Computes fail-closed Algorithm 1 closures Cl_T(S) (outgoing requires +
//     bidirectional corrects/supplements + live head inbound backlinks),
//     re-proving every staged revision's Manifest SHA-256 against current M0
//     stream bytes (Visible_T) and computing WitnessLineage + applicability/2
//   - Expands chronological continues chains across day documents.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
	"time"

	"github.com/buildsense-ai/pledge-mem/core/knowledge"
)

type SourceSpan struct {
	StreamID   string `json:"stream_id"`
	ByteOffset int64  `json:"byte_offset"`
	ByteLength int64  `json:"byte_length"`
	TurnIdx    int    `json:"turn_idx,omitempty"`
}

type EntrySpec struct {
	NID     string       `json:"nid"`
	Title   string       `json:"title"`
	Text    string       `json:"text"`
	Tags    []string     `json:"tags,omitempty"`
	Sources []SourceSpan `json:"sources"`
}

type LinkSpec struct {
	Kind   string `json:"kind"`
	Source string `json:"source"` // NID in current day
	Target string `json:"target"` // NID in current or earlier day
}

type DaySpec struct {
	Date    string      `json:"date"` // YYYY-MM-DD
	Entries []EntrySpec `json:"entries"`
	Links   []LinkSpec  `json:"links,omitempty"`
}

type CorpusSpec struct {
	ConvID  string            `json:"conv_id"`
	Streams map[string]string `json:"streams"` // stream_id -> canonical M0 stream bytes
	Days    []DaySpec         `json:"days"`
}

type BuiltCorpus struct {
	Scope       knowledge.Scope
	ConvID      string
	Days        []string
	Docs        map[string]*knowledge.Document // date -> Document
	DocByID     map[string]*knowledge.Document // akd- -> Document
	AnchorByNID map[string]knowledge.Anchor    // nid -> pinned knowledge_entry Anchor
	NIDByEntry  map[string]string              // ake- -> nid
	DayByNID    map[string]string              // nid -> date
	EntrySpec   map[string]EntrySpec           // nid -> original EntrySpec
	LiveStreams map[string]string              // stream_id -> live M0 bytes (for Visible_T re-proof)
}

type ClosureRequest struct {
	Name        string   `json:"name,omitempty"`
	RankedSeeds []string `json:"ranked_seeds"`
	BudgetBytes int      `json:"budget_bytes"`
}

type DeliveredNode struct {
	NID           string             `json:"nid"`
	Day           string             `json:"day"`
	EntryID       string             `json:"entry_id"`
	DocumentID    string             `json:"document_id"`
	Revision      string             `json:"revision"`
	Title         string             `json:"title"`
	Text          string             `json:"text"`
	Tags          []string           `json:"tags"`
	SourceAnchors []knowledge.Anchor `json:"source_anchors"`
	SourceSpans   []SourceSpan       `json:"source_spans"`
}

type DeliveredEdge struct {
	Kind      string `json:"kind"`
	SourceNID string `json:"source_nid"`
	TargetNID string `json:"target_nid"`
	LinkID    string `json:"link_id"`
}

type ClosureResult struct {
	Name                 string          `json:"name,omitempty"`
	Outcome              string          `json:"outcome"` // delivered | partial | all_withheld | empty
	ApplicabilityView    string          `json:"applicability_view,omitempty"`
	GraphSHA256          string          `json:"graph_sha256,omitempty"`
	AdmittedSeeds        []string        `json:"admitted_seeds"`
	WithheldSeeds        []string        `json:"withheld_seeds"`
	ClosureNIDs          []string        `json:"closure_nids"`
	Nodes                []DeliveredNode `json:"nodes"`
	Edges                []DeliveredEdge `json:"edges"`
	IndependentWitnesses int             `json:"independent_witnesses"`
}

type BatchRPC struct {
	Corpus           CorpusSpec       `json:"corpus"`
	OKFDays          []string         `json:"okf_days,omitempty"`
	Closures         []ClosureRequest `json:"closures,omitempty"`
	ContinuesQueries [][]string       `json:"continues_queries,omitempty"`
}

type BatchRPCResponse struct {
	EntryIDs        map[string]string        `json:"entry_ids"`
	DocRevisions    map[string]string        `json:"doc_revisions"`
	OKFExports      map[string]string        `json:"okf_exports,omitempty"`
	ClosureResults  []ClosureResult          `json:"closure_results,omitempty"`
	ContinuesChains [][]string               `json:"continues_chains,omitempty"`
	SummaryNodes    []DeliveredNode          `json:"summary_nodes"`
	SummaryEdges    []DeliveredEdge          `json:"summary_edges"`
}

var fixedGenTime = time.Date(2026, 12, 3, 0, 0, 0, 0, time.UTC)

func BuildCorpus(spec CorpusSpec) (*BuiltCorpus, error) {
	if spec.ConvID == "" {
		return nil, errors.New("conv_id is required")
	}
	scope := knowledge.Scope{
		PrincipalID:    "beam-catslog",
		AgentSubjectID: "conv-" + spec.ConvID,
		MemoryScopeID:  "scope-" + spec.ConvID,
	}
	b := &BuiltCorpus{
		Scope:       scope,
		ConvID:      spec.ConvID,
		Docs:        map[string]*knowledge.Document{},
		DocByID:     map[string]*knowledge.Document{},
		AnchorByNID: map[string]knowledge.Anchor{},
		NIDByEntry:  map[string]string{},
		DayByNID:    map[string]string{},
		EntrySpec:   map[string]EntrySpec{},
		LiveStreams: map[string]string{},
	}
	for k, v := range spec.Streams {
		b.LiveStreams[k] = v
	}

	days := append([]DaySpec(nil), spec.Days...)
	sort.Slice(days, func(i, j int) bool { return days[i].Date < days[j].Date })

	entryIDByNID := map[string]string{}
	docIDByNID := map[string]string{}
	firstSrcByNID := map[string]knowledge.Anchor{}

	for _, ds := range days {
		if _, dup := b.Docs[ds.Date]; dup {
			return nil, fmt.Errorf("duplicate day %s in corpus spec", ds.Date)
		}
		b.Days = append(b.Days, ds.Date)
		dk := knowledge.DayKey{Scope: scope, Date: ds.Date, Timezone: "UTC"}
		docID, err := knowledge.DeriveDocumentID(dk)
		if err != nil {
			return nil, fmt.Errorf("day %s document id: %w", ds.Date, err)
		}

		manifestItems := []knowledge.Evidence{}
		manifestIdx := map[knowledge.Anchor]string{}
		addManifest := func(a knowledge.Anchor, role knowledge.SourceRole, content string) (string, error) {
			if alias, ok := manifestIdx[a]; ok {
				return alias, nil
			}
			alias := fmt.Sprintf("E%d", len(manifestItems)+1)
			ev := knowledge.Evidence{
				Alias:       alias,
				Anchor:      a,
				Role:        role,
				ContentHash: knowledge.HashText(content),
				Coverage:    knowledge.DisclosureComplete,
				ServedAt:    fixedGenTime,
			}
			if err := knowledge.ValidateEvidence(ev); err != nil {
				return "", err
			}
			manifestItems = append(manifestItems, ev)
			manifestIdx[a] = alias
			return alias, nil
		}

		entries := make([]knowledge.Entry, 0, len(ds.Entries))
		for ord, es := range ds.Entries {
			if es.NID == "" {
				return nil, fmt.Errorf("day %s entry %d missing nid", ds.Date, ord)
			}
			if _, exists := entryIDByNID[es.NID]; exists {
				return nil, fmt.Errorf("duplicate nid %s", es.NID)
			}
			eid, err := knowledge.DeriveEntryID(docID, ord, knowledge.HashText(es.Text))
			if err != nil {
				return nil, fmt.Errorf("entry %s derive id: %w", es.NID, err)
			}
			srcAnchors := make([]knowledge.Anchor, 0, len(es.Sources))
			seenSrc := map[knowledge.Anchor]bool{}
			for _, sp := range es.Sources {
				stream, ok := b.LiveStreams[sp.StreamID]
				if !ok {
					return nil, fmt.Errorf("entry %s unknown stream %q", es.NID, sp.StreamID)
				}
				if sp.ByteOffset < 0 || sp.ByteLength <= 0 || sp.ByteOffset+sp.ByteLength > int64(len(stream)) {
					return nil, fmt.Errorf("entry %s invalid byte span [%d, +%d) on stream %s (len=%d)",
						es.NID, sp.ByteOffset, sp.ByteLength, sp.StreamID, len(stream))
				}
				slice := stream[sp.ByteOffset : sp.ByteOffset+sp.ByteLength]
				sa := knowledge.Anchor{
					Kind:        knowledge.AnchorKindSessionQuery,
					SessionID:   "conv_" + spec.ConvID,
					SessionType: "direct",
					StreamID:    sp.StreamID,
					ByteOffset:  sp.ByteOffset,
					ByteLength:  sp.ByteLength,
				}
				if seenSrc[sa] {
					continue
				}
				seenSrc[sa] = true
				if _, err := addManifest(sa, knowledge.SourceRoleOrganic, slice); err != nil {
					return nil, fmt.Errorf("entry %s manifest: %w", es.NID, err)
				}
				srcAnchors = append(srcAnchors, sa)
			}
			if len(srcAnchors) == 0 {
				return nil, fmt.Errorf("entry %s requires at least one source span", es.NID)
			}
			tags := dedupTags(es.Tags)
			entry := knowledge.Entry{
				ID:            eid,
				Title:         es.Title,
				Text:          es.Text,
				SourceAnchors: srcAnchors,
				Tags:          tags,
				Status:        knowledge.EntryStatusActive,
			}
			entries = append(entries, entry)
			entryIDByNID[es.NID] = eid
			docIDByNID[es.NID] = docID
			firstSrcByNID[es.NID] = srcAnchors[0]
			b.NIDByEntry[eid] = es.NID
			b.DayByNID[es.NID] = ds.Date
			b.EntrySpec[es.NID] = es
		}

		links := make([]knowledge.Link, 0, len(ds.Links))
		seenLinkID := map[string]bool{}
		for _, ls := range ds.Links {
			if b.DayByNID[ls.Source] != ds.Date {
				return nil, fmt.Errorf("day %s link source %q must belong to this day", ds.Date, ls.Source)
			}
			tgtDay, ok := b.DayByNID[ls.Target]
			if !ok {
				return nil, fmt.Errorf("day %s link %s->%s targets unknown nid", ds.Date, ls.Source, ls.Target)
			}
			if tgtDay > ds.Date {
				return nil, fmt.Errorf("day %s link %s->%s points to future day %s", ds.Date, ls.Source, ls.Target, tgtDay)
			}
			if ls.Source == ls.Target {
				continue
			}
			srcAnchor := knowledge.Anchor{
				Kind:       knowledge.AnchorKindKnowledgeEntry,
				ID:         entryIDByNID[ls.Source],
				DocumentID: docID,
			}
			tgtAnchor := knowledge.Anchor{
				Kind:       knowledge.AnchorKindKnowledgeEntry,
				ID:         entryIDByNID[ls.Target],
				DocumentID: docIDByNID[ls.Target],
			}
			if tgtDay != ds.Date {
				priorDoc := b.Docs[tgtDay]
				tgtAnchor.Revision = priorDoc.Revision
				priorText := b.EntrySpec[ls.Target].Text
				if _, err := addManifest(tgtAnchor, knowledge.SourceRoleKnowledge, priorText); err != nil {
					return nil, fmt.Errorf("day %s historical target manifest %s: %w", ds.Date, ls.Target, err)
				}
			}
			link := knowledge.Link{
				Kind:       knowledge.LinkKind(ls.Kind),
				Source:     srcAnchor,
				Target:     tgtAnchor,
				Supporting: []knowledge.Anchor{firstSrcByNID[ls.Source]},
			}
			lid, err := knowledge.DeriveLinkID(link)
			if err != nil {
				return nil, fmt.Errorf("day %s derive link id (%s %s->%s): %w", ds.Date, ls.Kind, ls.Source, ls.Target, err)
			}
			if seenLinkID[lid] {
				continue
			}
			seenLinkID[lid] = true
			link.ID = lid
			links = append(links, link)
		}

		rawDoc := knowledge.Document{
			DayKey:      dk,
			Entries:     entries,
			Links:       links,
			Manifest:    knowledge.SourceManifest{ContractVersion: knowledge.ManifestContractVersion, Items: manifestItems},
			GeneratedAt: fixedGenTime,
			GeneratedBy: "catslog-daily-converger/1",
			Coverage: knowledge.DayCoverage{
				ReceivedWatermark: fixedGenTime,
				IndexedWatermark:  fixedGenTime,
			},
		}
		finalDoc, err := knowledge.FinalizeDocument(rawDoc)
		if err != nil {
			return nil, fmt.Errorf("day %s FinalizeDocument: %w", ds.Date, err)
		}
		b.Docs[ds.Date] = &finalDoc
		b.DocByID[finalDoc.ID] = &finalDoc
		for _, e := range finalDoc.Entries {
			nid := b.NIDByEntry[e.ID]
			b.AnchorByNID[nid] = knowledge.Anchor{
				Kind:       knowledge.AnchorKindKnowledgeEntry,
				ID:         e.ID,
				DocumentID: finalDoc.ID,
				Revision:   finalDoc.Revision,
			}
		}
	}
	return b, nil
}

func dedupTags(in []string) []string {
	seen := map[string]bool{}
	out := []string{}
	for _, t := range in {
		if t == "" || len(t) > knowledge.MaxTagBytes || seen[t] {
			continue
		}
		seen[t] = true
		out = append(out, t)
		if len(out) >= knowledge.MaxTagCount {
			break
		}
	}
	return out
}

func pinLocal(a knowledge.Anchor, doc *knowledge.Document) knowledge.Anchor {
	if a.Kind == knowledge.AnchorKindKnowledgeEntry && a.DocumentID == doc.ID && a.Revision == "" {
		a.Revision = doc.Revision
	}
	return a
}

func isBidirectionalClosureKind(k knowledge.LinkKind) bool {
	return k == knowledge.LinkKindCorrects || k == knowledge.LinkKindSupplements
}

func RenderDayOKFWithLinks(b *BuiltCorpus, date string) (string, error) {
	doc, ok := b.Docs[date]
	if !ok {
		return "", fmt.Errorf("unknown day %s", date)
	}
	var outEdges, inEdges []knowledge.LinkEdge
	for _, l := range doc.Links {
		remote := pinLocal(l.Target, doc)
		outEdges = append(outEdges, knowledge.LinkEdge{
			Link:           l,
			OriginRevision: doc.Revision,
			Remote:         remote,
			RemoteStatus:   knowledge.EdgeResolved,
		})
	}
	for _, otherDay := range b.Days {
		odoc := b.Docs[otherDay]
		for _, l := range odoc.Links {
			tgt := pinLocal(l.Target, odoc)
			if tgt.Kind == knowledge.AnchorKindKnowledgeEntry && tgt.DocumentID == doc.ID {
				if odoc.ID == doc.ID {
					continue // local edges stay in outbound; inbound cross-doc or local backlink check
				}
				src := pinLocal(l.Source, odoc)
				inEdges = append(inEdges, knowledge.LinkEdge{
					Link:           l,
					OriginRevision: odoc.Revision,
					Remote:         src,
					RemoteStatus:   knowledge.EdgeResolved,
				})
			}
		}
	}
	sort.Slice(outEdges, func(i, j int) bool { return outEdges[i].Link.ID < outEdges[j].Link.ID })
	sort.Slice(inEdges, func(i, j int) bool { return inEdges[i].Link.ID < inEdges[j].Link.ID })
	view := knowledge.OKFLinksView{
		GeneratedAt: fixedGenTime,
		Outbound:    knowledge.LinkPage{Exhausted: true, Edges: outEdges},
		Inbound:     knowledge.LinkPage{Exhausted: true, Edges: inEdges},
	}
	return knowledge.RenderOKFWithLinks(*doc, view)
}

func stageClosure(b *BuiltCorpus, seeds []knowledge.Anchor) (knowledge.Graph, error) {
	out := knowledge.Graph{
		Contract:        knowledge.GraphContractVersion,
		Seeds:           seeds,
		Nodes:           []knowledge.GraphNode{},
		Edges:           []knowledge.GraphEdge{},
		ClosureComplete: true,
	}
	queue := []knowledge.Anchor{}
	queued := map[knowledge.Anchor]bool{}
	seenEdge := map[string]bool{}

	enqueue := func(a knowledge.Anchor) error {
		if err := knowledge.ValidateAnchor(a); err != nil {
			return err
		}
		if !queued[a] {
			queued[a] = true
			queue = append(queue, a)
		}
		return nil
	}
	addEdge := func(link knowledge.Link, doc *knowledge.Document) error {
		key := link.ID + "/" + doc.Revision
		if seenEdge[key] {
			return nil
		}
		edge := knowledge.GraphEdge{
			Link:             link,
			Source:           pinLocal(link.Source, doc),
			Target:           pinLocal(link.Target, doc),
			DocumentRevision: doc.Revision,
		}
		if err := enqueue(edge.Source); err != nil {
			return err
		}
		if err := enqueue(edge.Target); err != nil {
			return err
		}
		seenEdge[key] = true
		out.Edges = append(out.Edges, edge)
		return nil
	}

	for _, s := range seeds {
		if err := enqueue(s); err != nil {
			return knowledge.Graph{}, err
		}
	}
	for i := 0; i < len(queue); i++ {
		a := queue[i]
		doc := b.DocByID[a.DocumentID]
		if doc == nil || doc.Revision != a.Revision {
			return knowledge.Graph{}, knowledge.ErrStale
		}
		var entry *knowledge.Entry
		for j := range doc.Entries {
			if doc.Entries[j].ID == a.ID {
				entry = &doc.Entries[j]
				break
			}
		}
		if entry == nil {
			return knowledge.Graph{}, knowledge.ErrStale
		}
		out.Nodes = append(out.Nodes, knowledge.GraphNode{
			Anchor:        a,
			Day:           doc.DayKey.Date,
			Entry:         *entry,
			HeadRevision:  doc.Revision,
			CurrentStatus: entry.Status,
		})
		// Outgoing requires + local bidirectional corrects/supplements
		for _, link := range doc.Links {
			src, tgt := pinLocal(link.Source, doc), pinLocal(link.Target, doc)
			if (link.Kind == knowledge.LinkKindRequires && src == a) ||
				(isBidirectionalClosureKind(link.Kind) && (src == a || tgt == a)) {
				if err := addEdge(link, doc); err != nil {
					return knowledge.Graph{}, err
				}
			}
		}
		// Live head incoming corrects/supplements backlinks across all day documents
		type incomingRef struct {
			link knowledge.Link
			doc  *knowledge.Document
		}
		var incoming []incomingRef
		for _, day := range b.Days {
			d := b.Docs[day]
			for _, link := range d.Links {
				if isBidirectionalClosureKind(link.Kind) &&
					link.Target.DocumentID == a.DocumentID && link.Target.ID == a.ID {
					incoming = append(incoming, incomingRef{link, d})
				}
			}
		}
		sort.Slice(incoming, func(x, y int) bool { return incoming[x].link.ID < incoming[y].link.ID })
		for _, ref := range incoming {
			if err := addEdge(ref.link, ref.doc); err != nil {
				return knowledge.Graph{}, err
			}
		}
	}
	return out, nil
}

// proveGraph re-verifies Visible_T over every staged document revision's
// Manifest items against current LiveStreams bytes and entry statuses.
func proveGraph(b *BuiltCorpus, g knowledge.Graph) []knowledge.WithheldReason {
	var reasons []knowledge.WithheldReason
	checkedDocs := map[string]bool{}
	entriesByDoc := map[string][]string{}
	for _, n := range g.Nodes {
		entriesByDoc[n.Anchor.DocumentID] = append(entriesByDoc[n.Anchor.DocumentID], n.Anchor.ID)
		if n.CurrentStatus != knowledge.EntryStatusActive && n.CurrentStatus != knowledge.EntryStatusDraft {
			reasons = append(reasons, knowledge.WithheldReason{
				Reason:     knowledge.WithheldEntryRemoved,
				DocumentID: n.Anchor.DocumentID,
				Revision:   n.Anchor.Revision,
				Day:        n.Day,
				Entries:    []string{n.Anchor.ID},
			})
		}
	}
	for _, n := range g.Nodes {
		docID := n.Anchor.DocumentID
		if checkedDocs[docID] {
			continue
		}
		checkedDocs[docID] = true
		doc := b.DocByID[docID]
		for _, ev := range doc.Manifest.Items {
			if ev.Anchor.Kind == knowledge.AnchorKindSessionQuery || ev.Anchor.Kind == knowledge.AnchorKindSessionResult {
				stream, ok := b.LiveStreams[ev.Anchor.StreamID]
				if !ok {
					reasons = append(reasons, knowledge.WithheldReason{
						Reason:     knowledge.WithheldSourceMissing,
						DocumentID: doc.ID,
						Revision:   doc.Revision,
						Day:        doc.DayKey.Date,
						Entries:    entriesByDoc[docID],
					})
					continue
				}
				end := ev.Anchor.ByteOffset + ev.Anchor.ByteLength
				if ev.Anchor.ByteOffset < 0 || end > int64(len(stream)) {
					reasons = append(reasons, knowledge.WithheldReason{
						Reason:     knowledge.WithheldRevisionDrift,
						DocumentID: doc.ID,
						Revision:   doc.Revision,
						Day:        doc.DayKey.Date,
						Entries:    entriesByDoc[docID],
					})
					continue
				}
				actualHash := knowledge.HashText(stream[ev.Anchor.ByteOffset:end])
				if actualHash != ev.ContentHash {
					reasons = append(reasons, knowledge.WithheldReason{
						Reason:     knowledge.WithheldRevisionDrift,
						DocumentID: doc.ID,
						Revision:   doc.Revision,
						Day:        doc.DayKey.Date,
						Entries:    entriesByDoc[docID],
					})
				}
			}
		}
	}
	return reasons
}

func derivedFromEdges(b *BuiltCorpus, g knowledge.Graph) []knowledge.GraphEdge {
	delivered := map[knowledge.Anchor]bool{}
	for _, n := range g.Nodes {
		delivered[n.Anchor] = true
	}
	var out []knowledge.GraphEdge
	for _, day := range b.Days {
		d := b.Docs[day]
		for _, l := range d.Links {
			if l.Kind != knowledge.LinkKindDerivedFrom {
				continue
			}
			src := pinLocal(l.Source, d)
			if delivered[src] {
				out = append(out, knowledge.GraphEdge{
					Link:             l,
					Source:           src,
					Target:           pinLocal(l.Target, d),
					DocumentRevision: d.Revision,
				})
			}
		}
	}
	return out
}

func QueryClosure(b *BuiltCorpus, req ClosureRequest) (ClosureResult, error) {
	budget := req.BudgetBytes
	if budget <= 0 {
		budget = 16384
	}
	var okNIDs, withheldNIDs []string
	var allReasons []knowledge.WithheldReason
	seen := map[string]bool{}

	encodeCandidate := func(admitted, withheld []string, reasons []knowledge.WithheldReason) (ClosureResult, error) {
		if len(admitted) == 0 {
			if len(withheld) == 0 {
				return ClosureResult{
					Name:          req.Name,
					Outcome:       "empty",
					AdmittedSeeds: []string{},
					WithheldSeeds: []string{},
					ClosureNIDs:   []string{},
					Nodes:         []DeliveredNode{},
					Edges:         []DeliveredEdge{},
				}, nil
			}
			return ClosureResult{
				Name:          req.Name,
				Outcome:       "all_withheld",
				AdmittedSeeds: []string{},
				WithheldSeeds: append([]string{}, withheld...),
				ClosureNIDs:   []string{},
				Nodes:         []DeliveredNode{},
				Edges:         []DeliveredEdge{},
			}, nil
		}
		seeds := make([]knowledge.Anchor, 0, len(admitted))
		for _, nid := range admitted {
			seeds = append(seeds, b.AnchorByNID[nid])
		}
		g, err := stageClosure(b, seeds)
		if err != nil {
			return ClosureResult{}, err
		}
		if r := proveGraph(b, g); len(r) > 0 {
			return ClosureResult{}, errors.New("healthy union failed Visible_T proof")
		}
		graphBytes, err := json.Marshal(g)
		if err != nil {
			return ClosureResult{}, err
		}
		sum := sha256.Sum256(graphBytes)
		lineage := knowledge.DeriveWitnessLineage(g, derivedFromEdges(b, g))
		gd := knowledge.GraphDelivery{Graph: g, Lineage: &lineage}
		outcome := "delivered"
		if len(withheld) > 0 {
			w := knowledge.MergeWithheld(reasons, knowledge.MaxWithheldGraphReasons)
			wAnchors := make([]knowledge.Anchor, 0, len(withheld))
			for _, wn := range withheld {
				wAnchors = append(wAnchors, b.AnchorByNID[wn])
			}
			gd.Withheld, gd.WithheldSeeds, outcome = &w, wAnchors, "partial"
		}
		viewBytes, err := knowledge.EncodeGraphDeliveryView(gd, knowledge.EncodeApplicabilityCompact, budget)
		if err != nil {
			return ClosureResult{}, err
		}
		cNIDs := make([]string, 0, len(g.Nodes))
		dNodes := make([]DeliveredNode, 0, len(g.Nodes))
		for _, n := range g.Nodes {
			nid := b.NIDByEntry[n.Anchor.ID]
			cNIDs = append(cNIDs, nid)
			es := b.EntrySpec[nid]
			dNodes = append(dNodes, DeliveredNode{
				NID:           nid,
				Day:           n.Day,
				EntryID:       n.Anchor.ID,
				DocumentID:    n.Anchor.DocumentID,
				Revision:      n.Anchor.Revision,
				Title:         n.Entry.Title,
				Text:          n.Entry.Text,
				Tags:          n.Entry.Tags,
				SourceAnchors: n.Entry.SourceAnchors,
				SourceSpans:   es.Sources,
			})
		}
		dEdges := make([]DeliveredEdge, 0, len(g.Edges))
		for _, e := range g.Edges {
			dEdges = append(dEdges, DeliveredEdge{
				Kind:      string(e.Link.Kind),
				SourceNID: b.NIDByEntry[e.Source.ID],
				TargetNID: b.NIDByEntry[e.Target.ID],
				LinkID:    e.Link.ID,
			})
		}
		return ClosureResult{
			Name:                 req.Name,
			Outcome:              outcome,
			ApplicabilityView:    string(viewBytes),
			GraphSHA256:          hex.EncodeToString(sum[:]),
			AdmittedSeeds:        append([]string{}, admitted...),
			WithheldSeeds:        append([]string{}, withheld...),
			ClosureNIDs:          cNIDs,
			Nodes:                dNodes,
			Edges:                dEdges,
			IndependentWitnesses: lineage.IndependentWitnesses,
		}, nil
	}

	best, err := encodeCandidate(nil, nil, nil)
	if err != nil {
		return ClosureResult{}, err
	}
	for _, nid := range req.RankedSeeds {
		if seen[nid] {
			continue
		}
		seen[nid] = true
		seedAnchor, ok := b.AnchorByNID[nid]
		if !ok {
			continue
		}
		singleGraph, err := stageClosure(b, []knowledge.Anchor{seedAnchor})
		if err != nil {
			continue
		}
		if r := proveGraph(b, singleGraph); len(r) > 0 {
			nextW := append(append([]string{}, withheldNIDs...), nid)
			nextR := append(append([]knowledge.WithheldReason{}, allReasons...), r...)
			if cand, err := encodeCandidate(okNIDs, nextW, nextR); err == nil {
				withheldNIDs, allReasons, best = nextW, nextR, cand
			}
			continue
		}
		nextOK := append(append([]string{}, okNIDs...), nid)
		if cand, err := encodeCandidate(nextOK, withheldNIDs, allReasons); err == nil {
			okNIDs, best = nextOK, cand
		}
	}
	return best, nil
}

// ExpandContinuesChain traverses continues links in both directions from seeds
// and returns the visited NIDs ordered chronologically by (day, first_turn_idx, nid).
func ExpandContinuesChain(b *BuiltCorpus, seedNIDs []string) []string {
	adj := map[string][]string{}
	for _, day := range b.Days {
		d := b.Docs[day]
		for _, l := range d.Links {
			if l.Kind != knowledge.LinkKindContinues {
				continue
			}
			sNID := b.NIDByEntry[l.Source.ID]
			tNID := b.NIDByEntry[l.Target.ID]
			if sNID != "" && tNID != "" {
				adj[sNID] = append(adj[sNID], tNID)
				adj[tNID] = append(adj[tNID], sNID)
			}
		}
	}
	visited := map[string]bool{}
	queue := []string{}
	for _, s := range seedNIDs {
		if _, ok := b.AnchorByNID[s]; ok && !visited[s] {
			visited[s] = true
			queue = append(queue, s)
		}
	}
	for i := 0; i < len(queue); i++ {
		u := queue[i]
		for _, v := range adj[u] {
			if !visited[v] {
				visited[v] = true
				queue = append(queue, v)
			}
		}
	}
	out := make([]string, 0, len(visited))
	for nid := range visited {
		out = append(out, nid)
	}
	firstOff := func(nid string) (string, string, int64) {
		es := b.EntrySpec[nid]
		if len(es.Sources) > 0 {
			return b.DayByNID[nid], es.Sources[0].StreamID, es.Sources[0].ByteOffset
		}
		return b.DayByNID[nid], "", 0
	}
	sort.Slice(out, func(i, j int) bool {
		d1, s1, o1 := firstOff(out[i])
		d2, s2, o2 := firstOff(out[j])
		if d1 != d2 {
			return d1 < d2
		}
		if s1 != s2 {
			return s1 < s2
		}
		if o1 != o2 {
			return o1 < o2
		}
		return out[i] < out[j]
	})
	return out
}

func runBatchRPC(req BatchRPC) (BatchRPCResponse, error) {
	b, err := BuildCorpus(req.Corpus)
	if err != nil {
		return BatchRPCResponse{}, err
	}
	resp := BatchRPCResponse{
		EntryIDs:      map[string]string{},
		DocRevisions:  map[string]string{},
		OKFExports:    map[string]string{},
		SummaryNodes:  []DeliveredNode{},
		SummaryEdges:  []DeliveredEdge{},
	}
	for nid, a := range b.AnchorByNID {
		resp.EntryIDs[nid] = a.ID
	}
	for _, day := range b.Days {
		doc := b.Docs[day]
		resp.DocRevisions[day] = doc.Revision
		for _, e := range doc.Entries {
			nid := b.NIDByEntry[e.ID]
			es := b.EntrySpec[nid]
			resp.SummaryNodes = append(resp.SummaryNodes, DeliveredNode{
				NID:           nid,
				Day:           day,
				EntryID:       e.ID,
				DocumentID:    doc.ID,
				Revision:      doc.Revision,
				Title:         e.Title,
				Text:          e.Text,
				Tags:          e.Tags,
				SourceAnchors: e.SourceAnchors,
				SourceSpans:   es.Sources,
			})
		}
		for _, l := range doc.Links {
			src := pinLocal(l.Source, doc)
			tgt := pinLocal(l.Target, doc)
			resp.SummaryEdges = append(resp.SummaryEdges, DeliveredEdge{
				Kind:      string(l.Kind),
				SourceNID: b.NIDByEntry[src.ID],
				TargetNID: b.NIDByEntry[tgt.ID],
				LinkID:    l.ID,
			})
		}
	}
	for _, day := range req.OKFDays {
		okf, err := RenderDayOKFWithLinks(b, day)
		if err != nil {
			return BatchRPCResponse{}, err
		}
		resp.OKFExports[day] = okf
	}
	for _, cq := range req.Closures {
		cr, err := QueryClosure(b, cq)
		if err != nil {
			return BatchRPCResponse{}, err
		}
		resp.ClosureResults = append(resp.ClosureResults, cr)
	}
	for _, seeds := range req.ContinuesQueries {
		resp.ContinuesChains = append(resp.ContinuesChains, ExpandContinuesChain(b, seeds))
	}
	return resp, nil
}

func main() {
	var req BatchRPC
	dec := json.NewDecoder(os.Stdin)
	if err := dec.Decode(&req); err != nil {
		fmt.Fprintf(os.Stderr, "catslog-graph decode: %v\n", err)
		os.Exit(1)
	}
	resp, err := runBatchRPC(req)
	if err != nil {
		fmt.Fprintf(os.Stderr, "catslog-graph error: %v\n", err)
		os.Exit(1)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(resp); err != nil {
		fmt.Fprintf(os.Stderr, "catslog-graph encode: %v\n", err)
		os.Exit(1)
	}
}
