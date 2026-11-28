// Command closurego builds real PledgeMem day documents from the phase-transition
// fixture and delivers greedy closures under a byte budget with the production
// encoders in internal/knowledge:
//
//   - closure_json:          json.Marshal(knowledge.Graph) (memory-graph/1), stage() rule len <= B,
//     withheld or over-budget candidates skipped silently (pledgemem-arm retrieve()).
//   - closure_app2_plain:    knowledge.EncodeApplicabilityCompact, same silent greedy admission.
//   - closure_app2_hardened: partial_withheld + witness-lineage/1 through
//     knowledge.EncodeGraphDeliveryView(EncodeApplicabilityCompact), with
//     knowledge.MergeWithheld / NewWithheld reasons and knowledge.DeriveWitnessLineage.
//     Partial admission mirrors store.readPartialGraph; lineage relations mirror
//     store.derivedFromRelations; a batch with no readable seed is the 409
//     stale_anchor body of httpapi.agentKnowledgeGraphDelivery.
//
// Traversal is the dependency-coverage/closurebytes rule (agent_knowledge_graph.go
// stage()): outgoing requires, corrects/supplements from either endpoint. Reads
// JSON on stdin, writes JSON on stdout; no network, no database.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"

	"github.com/buildsense-ai/pledgemem/internal/knowledge"
	"github.com/buildsense-ai/pledgemem/internal/store"
)

type inNode struct {
	NID        string `json:"nid"`
	Day        string `json:"day"`
	Title      string `json:"title"`
	Text       string `json:"text"`
	Status     string `json:"status"` // read|missing|drift|revoked|deleted
	SessionID  string `json:"session_id"`
	StreamID   string `json:"stream_id"`
	ByteOffset int64  `json:"byte_offset"`
	ByteLength int64  `json:"byte_length"`
}

type inLink struct {
	Kind   string `json:"kind"`
	Source string `json:"source"`
	Target string `json:"target"`
}

type inInstance struct {
	ID    string   `json:"id"`
	Nodes []inNode `json:"nodes"`
	Links []inLink `json:"links"`
	Hits  []string `json:"hits"`
}

type input struct {
	Budgets   []int        `json:"budgets"`
	Instances []inInstance `json:"instances"`
}

type lineageOut struct {
	IndependentWitnesses int         `json:"independent_witnesses"`
	GroupsNIDs           [][]string  `json:"groups_nids"`
	DerivedFromNIDs      [][2]string `json:"derived_from_nids"`
}

type delivery struct {
	Outcome           string      `json:"outcome"` // delivered | delivered_partial | withheld_only | empty
	Payload           string      `json:"payload"`
	Bytes             int         `json:"bytes"`
	GraphSHA256       string      `json:"graph_sha256,omitempty"`
	ClosureNIDs       []string    `json:"closure_nids"`
	EdgeNIDs          [][3]string `json:"edge_nids"`
	SeedsAdmitted     int         `json:"seeds_admitted"`
	RejectedWithheld  int         `json:"rejected_withheld"`
	RejectedBudget    int         `json:"rejected_budget"`
	WithheldSeedNIDs  []string    `json:"withheld_seed_nids"`
	WithheldEntryNIDs []string    `json:"withheld_entry_nids"`
	WithheldTruncated bool        `json:"withheld_truncated"`
	Lineage           *lineageOut `json:"lineage,omitempty"`
	// Diagnostic only (never delivered): DeriveWitnessLineage over the same
	// graph after blanking session anchor IDs, a shape ValidateAnchor accepts.
	LineageEmptySessionIDWitnesses *int `json:"lineage_empty_session_id_witnesses,omitempty"`
}

type outInstance struct {
	ID       string                         `json:"id"`
	EntryIDs map[string]string              `json:"entry_ids"`
	Arms     map[string]map[string]delivery `json:"arms"` // arm -> budget -> delivery
}

var scope = knowledge.Scope{PrincipalID: "icml-abc-phase-transition", AgentSubjectID: "shared", MemoryScopeID: "shared"}

func must(err error, what string) {
	if err != nil {
		fmt.Fprintf(os.Stderr, "closurego: %s: %v\n", what, err)
		os.Exit(1)
	}
}

type built struct {
	docs    map[string]*knowledge.Document
	docByID map[string]*knowledge.Document
	days    []string
	anchor  map[string]knowledge.Anchor
	nidOf   map[string]string
	status  map[string]string
	srcAnch map[string]knowledge.Anchor
}

func build(in inInstance) built {
	b := built{docs: map[string]*knowledge.Document{}, docByID: map[string]*knowledge.Document{}, anchor: map[string]knowledge.Anchor{}, nidOf: map[string]string{}, status: map[string]string{}, srcAnch: map[string]knowledge.Anchor{}}
	byDay := map[string][]inNode{}
	for _, n := range in.Nodes {
		if _, ok := byDay[n.Day]; !ok {
			b.days = append(b.days, n.Day)
		}
		byDay[n.Day] = append(byDay[n.Day], n)
	}
	sort.Strings(b.days)
	dayOf, entryID, docID := map[string]string{}, map[string]string{}, map[string]string{}
	for _, day := range b.days {
		dk := knowledge.DayKey{Scope: scope, Date: day, Timezone: "UTC"}
		id, err := knowledge.DeriveDocumentID(dk)
		must(err, "document id")
		doc := &knowledge.Document{DayKey: dk, ID: id, ContractVersion: knowledge.TypesContractVersion,
			Manifest: knowledge.SourceManifest{ContractVersion: knowledge.ManifestContractVersion}, Entries: []knowledge.Entry{}, Links: []knowledge.Link{}}
		for i, n := range byDay[day] {
			eid, err := knowledge.DeriveEntryID(id, i, knowledge.HashText(n.Text))
			must(err, "entry id")
			// Production session_query anchors carry ID = store.SessionGraphTurnNodeID(stream, offset).
			src := knowledge.Anchor{Kind: knowledge.AnchorKindSessionQuery, ID: store.SessionGraphTurnNodeID(n.StreamID, n.ByteOffset), SessionID: n.SessionID, SessionType: "group", StreamID: n.StreamID, ByteOffset: n.ByteOffset, ByteLength: n.ByteLength}
			must(knowledge.ValidateAnchor(src), "source anchor "+n.NID)
			doc.Entries = append(doc.Entries, knowledge.Entry{ID: eid, Title: n.Title, Text: n.Text, SourceAnchors: []knowledge.Anchor{src}, Status: knowledge.EntryStatusActive})
			dayOf[n.NID], entryID[n.NID], docID[n.NID] = day, eid, id
			b.nidOf[eid], b.status[n.NID], b.srcAnch[n.NID] = n.NID, n.Status, src
		}
		b.docs[day] = doc
		b.docByID[id] = doc
	}
	for _, day := range b.days {
		doc := b.docs[day]
		for _, l := range in.Links {
			if dayOf[l.Source] != day {
				continue
			}
			if dayOf[l.Target] > day {
				must(errors.New("link points to a newer day"), l.Source+"->"+l.Target)
			}
			src := knowledge.Anchor{Kind: knowledge.AnchorKindKnowledgeEntry, ID: entryID[l.Source], DocumentID: docID[l.Source]}
			tgt := knowledge.Anchor{Kind: knowledge.AnchorKindKnowledgeEntry, ID: entryID[l.Target], DocumentID: docID[l.Target]}
			if dayOf[l.Target] != day {
				tgt.Revision = b.docs[dayOf[l.Target]].Revision
			}
			link := knowledge.Link{Kind: knowledge.LinkKind(l.Kind), Source: src, Target: tgt, Supporting: []knowledge.Anchor{b.srcAnch[l.Source]}}
			if !link.Kind.IsValid() {
				must(errors.New("bad link kind"), l.Kind)
			}
			id, err := knowledge.DeriveLinkID(link)
			must(err, "link id")
			link.ID = id
			doc.Links = append(doc.Links, link)
		}
		rev, err := knowledge.DeriveRevision(*doc)
		must(err, "revision")
		doc.Revision = rev
		for _, e := range doc.Entries {
			b.anchor[b.nidOf[e.ID]] = knowledge.Anchor{Kind: knowledge.AnchorKindKnowledgeEntry, ID: e.ID, DocumentID: doc.ID, Revision: rev}
		}
	}
	return b
}

func pin(a knowledge.Anchor, doc *knowledge.Document) knowledge.Anchor {
	if a.Kind == knowledge.AnchorKindKnowledgeEntry && a.DocumentID == doc.ID && a.Revision == "" {
		a.Revision = doc.Revision
	}
	return a
}

func contextRelation(k knowledge.LinkKind) bool {
	return k == knowledge.LinkKindCorrects || k == knowledge.LinkKindSupplements
}

func closure(b built, seeds []knowledge.Anchor) knowledge.Graph {
	out := knowledge.Graph{Contract: knowledge.GraphContractVersion, Seeds: seeds, Nodes: []knowledge.GraphNode{}, Edges: []knowledge.GraphEdge{}, ClosureComplete: true}
	queue, queued, edges := []knowledge.Anchor{}, map[knowledge.Anchor]bool{}, map[string]bool{}
	enqueue := func(a knowledge.Anchor) {
		must(knowledge.ValidateAnchor(a), "graph anchor")
		if !queued[a] {
			queued[a] = true
			queue = append(queue, a)
		}
	}
	addEdge := func(link knowledge.Link, doc *knowledge.Document) {
		key := link.ID + "/" + doc.Revision
		if edges[key] {
			return
		}
		edge := knowledge.GraphEdge{Link: link, Source: pin(link.Source, doc), Target: pin(link.Target, doc), DocumentRevision: doc.Revision}
		enqueue(edge.Source)
		enqueue(edge.Target)
		edges[key] = true
		out.Edges = append(out.Edges, edge)
	}
	for _, seed := range seeds {
		enqueue(seed)
	}
	for i := 0; i < len(queue); i++ {
		a := queue[i]
		doc := b.docByID[a.DocumentID]
		if doc == nil || doc.Revision != a.Revision {
			must(errors.New("stale anchor"), a.ID)
		}
		var entry *knowledge.Entry
		for j := range doc.Entries {
			if doc.Entries[j].ID == a.ID {
				entry = &doc.Entries[j]
			}
		}
		out.Nodes = append(out.Nodes, knowledge.GraphNode{Anchor: a, Day: doc.DayKey.Date, Entry: *entry, HeadRevision: doc.Revision, CurrentStatus: entry.Status})
		for _, link := range doc.Links {
			source, target := pin(link.Source, doc), pin(link.Target, doc)
			if (link.Kind == knowledge.LinkKindRequires && source == a) || (contextRelation(link.Kind) && (source == a || target == a)) {
				addEdge(link, doc)
			}
		}
		type ref struct {
			link knowledge.Link
			doc  *knowledge.Document
		}
		var incoming []ref
		for _, day := range b.days {
			d := b.docs[day]
			for _, link := range d.Links {
				if contextRelation(link.Kind) && link.Target.DocumentID == a.DocumentID && link.Target.ID == a.ID {
					incoming = append(incoming, ref{link, d})
				}
			}
		}
		sort.Slice(incoming, func(x, y int) bool { return incoming[x].link.ID < incoming[y].link.ID })
		for _, r := range incoming {
			addEdge(r.link, r.doc)
		}
	}
	return out
}

var withheldCode = map[string]knowledge.WithheldReasonCode{
	"missing": knowledge.WithheldSourceMissing, "revoked": knowledge.WithheldSourceWithdrawn,
	"drift": knowledge.WithheldRevisionDrift, "deleted": knowledge.WithheldEntryRemoved,
}

// explain mirrors proveSources + explainWithheld for one closure.
func explain(b built, g knowledge.Graph) []knowledge.WithheldReason {
	var reasons []knowledge.WithheldReason
	for _, n := range g.Nodes {
		st := b.status[b.nidOf[n.Anchor.ID]]
		if st == "read" {
			continue
		}
		code, ok := withheldCode[st]
		if !ok {
			must(errors.New("unknown status"), st)
		}
		reasons = append(reasons, knowledge.WithheldReason{Reason: code, DocumentID: n.Anchor.DocumentID, Revision: n.Anchor.Revision, Day: n.Day, Entries: []string{n.Anchor.ID}})
	}
	return reasons
}

// derivedFrom mirrors store.derivedFromRelations: derived_from links that the
// delivered nodes assert in their own pinned revisions.
func derivedFrom(b built, g knowledge.Graph) []knowledge.GraphEdge {
	var out []knowledge.GraphEdge
	for _, n := range g.Nodes {
		doc := b.docByID[n.Anchor.DocumentID]
		if doc == nil || doc.Revision != n.Anchor.Revision {
			continue
		}
		for _, l := range doc.Links {
			if l.Kind != knowledge.LinkKindDerivedFrom || l.Source.Kind != knowledge.AnchorKindKnowledgeEntry || l.Source.ID != n.Anchor.ID {
				continue
			}
			if l.Source.DocumentID != "" && l.Source.DocumentID != doc.ID {
				continue
			}
			out = append(out, knowledge.GraphEdge{Link: l, Source: pin(l.Source, doc), Target: pin(l.Target, doc), DocumentRevision: doc.Revision})
		}
	}
	return out
}

func anchors(b built, nids []string) []knowledge.Anchor {
	out := make([]knowledge.Anchor, 0, len(nids))
	for _, nid := range nids {
		a, ok := b.anchor[nid]
		if !ok {
			must(errors.New("unknown seed"), nid)
		}
		out = append(out, a)
	}
	return out
}

func sha(data []byte) string {
	d := sha256.Sum256(data)
	return hex.EncodeToString(d[:])
}

func describe(b built, g knowledge.Graph, d *delivery) {
	d.ClosureNIDs = []string{}
	d.EdgeNIDs = [][3]string{}
	for _, n := range g.Nodes {
		d.ClosureNIDs = append(d.ClosureNIDs, b.nidOf[n.Anchor.ID])
	}
	for _, e := range g.Edges {
		d.EdgeNIDs = append(d.EdgeNIDs, [3]string{string(e.Link.Kind), b.nidOf[e.Source.ID], b.nidOf[e.Target.ID]})
	}
}

func emptyDelivery() delivery {
	return delivery{Outcome: "empty", ClosureNIDs: []string{}, EdgeNIDs: [][3]string{}, WithheldSeedNIDs: []string{}, WithheldEntryNIDs: []string{}}
}

// greedyPlain: silent skip of withheld and over-budget candidates.
func greedyPlain(b built, hits []string, budget int, encoding string) delivery {
	var seeds []string
	var view []byte
	var g knowledge.Graph
	d := emptyDelivery()
	for _, h := range hits {
		cand := append(append([]string{}, seeds...), h)
		cg := closure(b, anchors(b, cand))
		graphJSON, err := json.Marshal(cg)
		must(err, "graph json")
		var data []byte
		if encoding == "graph_json" {
			if len(graphJSON) > budget { // stage() budget check precedes proveSources
				d.RejectedBudget++
				continue
			}
			if len(explain(b, cg)) > 0 {
				d.RejectedWithheld++
				continue
			}
			data = graphJSON
		} else {
			if len(explain(b, cg)) > 0 {
				d.RejectedWithheld++
				continue
			}
			data, err = knowledge.EncodeApplicabilityCompact(cg, budget)
			if errors.Is(err, knowledge.ErrGraphEncodedBytes) {
				d.RejectedBudget++
				continue
			}
			must(err, "a2")
		}
		seeds, view, g = cand, data, cg
	}
	d.SeedsAdmitted = len(seeds)
	if len(seeds) == 0 {
		return d
	}
	graphJSON, _ := json.Marshal(g)
	d.Outcome, d.Payload, d.GraphSHA256 = "delivered", string(view), sha(graphJSON)
	describe(b, g, &d)
	d.Bytes = len(d.Payload)
	return d
}

type staleBody struct {
	Error         string             `json:"error"`
	Withheld      knowledge.Withheld `json:"withheld"`
	WithheldSeeds []knowledge.Anchor `json:"withheld_seeds"`
}

// encodeHardened is the opt-in delivery for readable seeds R and withheld seeds W.
func encodeHardened(b built, readable, withheld []string, reasons []knowledge.WithheldReason, budget int) ([]byte, *knowledge.Graph, *knowledge.WitnessLineage, *knowledge.Withheld, bool) {
	var merged *knowledge.Withheld
	if len(withheld) > 0 {
		w := knowledge.MergeWithheld(reasons, knowledge.MaxWithheldGraphReasons)
		merged = &w
	}
	if len(readable) == 0 {
		data, err := json.Marshal(staleBody{"stale_anchor", *merged, anchors(b, withheld)})
		must(err, "stale body")
		return data, nil, nil, merged, len(data)+1 <= budget
	}
	g := closure(b, anchors(b, readable))
	if len(explain(b, g)) > 0 {
		must(errors.New("union of individually proved seeds failed proof"), "partial re-proof")
	}
	lineage := knowledge.DeriveWitnessLineage(g, derivedFrom(b, g))
	dl := knowledge.GraphDelivery{Graph: g, Lineage: &lineage}
	if merged != nil {
		dl.Withheld, dl.WithheldSeeds = merged, anchors(b, withheld)
	}
	data, err := knowledge.EncodeGraphDeliveryView(dl, knowledge.EncodeApplicabilityCompact, budget)
	if errors.Is(err, knowledge.ErrGraphEncodedBytes) {
		return nil, nil, nil, nil, false
	}
	must(err, "delivery view")
	return data, &g, &lineage, merged, true
}

// greedyHardened: partial_withheld + witness-lineage/1 greedy admission.
func greedyHardened(b built, hits []string, budget int) delivery {
	var readable, withheld []string
	var reasons []knowledge.WithheldReason
	var view []byte
	var g *knowledge.Graph
	var lin *knowledge.WitnessLineage
	var merged *knowledge.Withheld
	d := emptyDelivery()
	for _, h := range hits {
		alone := explain(b, closure(b, anchors(b, []string{h})))
		candR, candW, candReasons := readable, withheld, reasons
		if len(alone) > 0 {
			candW = append(append([]string{}, withheld...), h)
			candReasons = append(append([]knowledge.WithheldReason{}, reasons...), alone...)
		} else {
			candR = append(append([]string{}, readable...), h)
		}
		data, cg, cl, cm, ok := encodeHardened(b, candR, candW, candReasons, budget)
		if !ok {
			d.RejectedBudget++
			continue
		}
		if len(alone) > 0 {
			d.RejectedWithheld++
		}
		readable, withheld, reasons, view, g, lin, merged = candR, candW, candReasons, data, cg, cl, cm
	}
	d.SeedsAdmitted = len(readable)
	if len(readable) == 0 && len(withheld) == 0 {
		return d
	}
	d.Payload = string(view)
	d.Bytes = len(d.Payload)
	d.WithheldSeedNIDs = append([]string{}, withheld...)
	if merged != nil {
		d.WithheldTruncated = merged.Truncated
		seen := map[string]bool{}
		for _, r := range merged.Reasons {
			for _, e := range r.Entries {
				if nid := b.nidOf[e]; !seen[nid] {
					seen[nid] = true
					d.WithheldEntryNIDs = append(d.WithheldEntryNIDs, nid)
				}
			}
		}
		sort.Strings(d.WithheldEntryNIDs)
	}
	if g == nil {
		d.Outcome = "withheld_only"
		return d
	}
	graphJSON, _ := json.Marshal(*g)
	d.GraphSHA256 = sha(graphJSON)
	d.Outcome = "delivered"
	if len(withheld) > 0 {
		d.Outcome = "delivered_partial"
	}
	describe(b, *g, &d)
	lo := &lineageOut{IndependentWitnesses: lin.IndependentWitnesses, GroupsNIDs: [][]string{}, DerivedFromNIDs: [][2]string{}}
	for _, grp := range lin.Groups {
		ns := []string{}
		for _, i := range grp.Nodes {
			ns = append(ns, d.ClosureNIDs[i])
		}
		lo.GroupsNIDs = append(lo.GroupsNIDs, ns)
	}
	for _, p := range lin.DerivedFrom {
		lo.DerivedFromNIDs = append(lo.DerivedFromNIDs, [2]string{d.ClosureNIDs[p[0]], d.ClosureNIDs[p[1]]})
	}
	d.Lineage = lo
	blank := *g
	blank.Nodes = append([]knowledge.GraphNode{}, g.Nodes...)
	for i := range blank.Nodes {
		e := blank.Nodes[i].Entry
		e.SourceAnchors = append([]knowledge.Anchor{}, e.SourceAnchors...)
		for k := range e.SourceAnchors {
			if e.SourceAnchors[k].Kind == knowledge.AnchorKindSessionQuery {
				e.SourceAnchors[k].ID = ""
			}
		}
		blank.Nodes[i].Entry = e
	}
	bl := knowledge.DeriveWitnessLineage(blank, derivedFrom(b, blank))
	d.LineageEmptySessionIDWitnesses = &bl.IndependentWitnesses
	return d
}

func main() {
	var in input
	must(json.NewDecoder(os.Stdin).Decode(&in), "decode stdin")
	outs := make([]outInstance, 0, len(in.Instances))
	for _, inst := range in.Instances {
		b := build(inst)
		o := outInstance{ID: inst.ID, EntryIDs: map[string]string{}, Arms: map[string]map[string]delivery{
			"closure_json": {}, "closure_app2_plain": {}, "closure_app2_hardened": {}}}
		for nid, a := range b.anchor {
			o.EntryIDs[nid] = a.ID
		}
		for _, budget := range in.Budgets {
			key := fmt.Sprint(budget)
			o.Arms["closure_json"][key] = greedyPlain(b, inst.Hits, budget, "graph_json")
			o.Arms["closure_app2_plain"][key] = greedyPlain(b, inst.Hits, budget, "applicability_2")
			o.Arms["closure_app2_hardened"][key] = greedyHardened(b, inst.Hits, budget)
		}
		outs = append(outs, o)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	must(enc.Encode(outs), "encode stdout")
}
