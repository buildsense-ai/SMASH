// Command graphhelper builds real PledgeMem day documents for AgentAction-Bench
// scenarios and delivers closures through the production encoders:
//
//   - applicability/2: knowledge.EncodeGraphDeliveryView(d, knowledge.EncodeApplicabilityCompact, budget)
//   - partial_withheld: mirrors store.readPartialGraph (each seed proved alone,
//     readable union re-staged, reasons merged by knowledge.MergeWithheld)
//   - withheld-reasons/1: knowledge.MergeWithheld / knowledge.NewWithheld
//   - witness-lineage/1: knowledge.DeriveWitnessLineage over derived_from
//     relations asserted by delivered nodes in their own pinned revisions
//
// Day-document construction and traversal are copied from
// p1-live-eval/dependency-coverage/closurebytes (which mirrors stage():
// outgoing requires, corrects/supplements from either endpoint, backlinks by
// stable identity ordered by link ID; never derived_from/related/continues).
// Reads JSON on stdin, writes JSON on stdout; no network, no database.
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
)

type inNode struct {
	NID        string `json:"nid"`
	Day        string `json:"day"`
	Title      string `json:"title"`
	Text       string `json:"text"`
	Status     string `json:"status"` // read|drift|revoked|removed|missing|unsupported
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

type request struct {
	Name   string   `json:"name"`
	Hits   []string `json:"hits"` // ranked candidate seeds (greedy admission)
	Budget int      `json:"budget"`
}

type notice struct {
	Name string   `json:"name"`
	NIDs []string `json:"nids"` // non-readable entries the gate withheld
}

type inScenario struct {
	ID       string    `json:"id"`
	Nodes    []inNode  `json:"nodes"`
	Links    []inLink  `json:"links"`
	Requests []request `json:"requests"`
	Notices  []notice  `json:"notices"`
}

type delivery struct {
	Outcome        string   `json:"outcome"` // delivered | partial | all_withheld | empty
	Payload        string   `json:"payload"`
	Bytes          int      `json:"bytes"`
	GraphSHA256    string   `json:"graph_sha256,omitempty"`
	ClosureNIDs    []string `json:"closure_nids"`
	AdmittedSeeds  []string `json:"admitted_seeds"`
	WithheldSeeds  []string `json:"withheld_seeds"`
	RejectedBudget int      `json:"rejected_budget"`
}

type outScenario struct {
	ID         string              `json:"id"`
	EntryIDs   map[string]string   `json:"entry_ids"`
	Deliveries map[string]delivery `json:"deliveries"`
	Notices    map[string]string   `json:"notices"`
}

var scope = knowledge.Scope{PrincipalID: "icml-abc-action-bench", AgentSubjectID: "shared", MemoryScopeID: "shared"}

func must(err error, what string) {
	if err != nil {
		fmt.Fprintf(os.Stderr, "graphhelper: %s: %v\n", what, err)
		os.Exit(1)
	}
}

type built struct {
	docs    map[string]*knowledge.Document
	days    []string
	anchor  map[string]knowledge.Anchor
	nidOf   map[string]string
	status  map[string]string
	srcAnch map[string]knowledge.Anchor
}

func build(in inScenario) built {
	b := built{docs: map[string]*knowledge.Document{}, anchor: map[string]knowledge.Anchor{}, nidOf: map[string]string{}, status: map[string]string{}, srcAnch: map[string]knowledge.Anchor{}}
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
			src := knowledge.Anchor{Kind: knowledge.AnchorKindSessionQuery, SessionID: n.SessionID, SessionType: "group", StreamID: n.StreamID, ByteOffset: n.ByteOffset, ByteLength: n.ByteLength}
			must(knowledge.ValidateAnchor(src), "source anchor "+n.NID)
			doc.Entries = append(doc.Entries, knowledge.Entry{ID: eid, Title: n.Title, Text: n.Text, SourceAnchors: []knowledge.Anchor{src}, Status: knowledge.EntryStatusActive})
			dayOf[n.NID], entryID[n.NID], docID[n.NID] = day, eid, id
			b.nidOf[eid], b.status[n.NID], b.srcAnch[n.NID] = n.NID, n.Status, src
		}
		b.docs[day] = doc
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

func (b built) docByID() map[string]*knowledge.Document {
	m := map[string]*knowledge.Document{}
	for _, d := range b.docs {
		m[d.ID] = d
	}
	return m
}

// closure stages the graph exactly as stage() does, minus the I/O (verbatim from closurebytes).
func closure(b built, seeds []knowledge.Anchor) knowledge.Graph {
	out := knowledge.Graph{Contract: knowledge.GraphContractVersion, Seeds: seeds, Nodes: []knowledge.GraphNode{}, Edges: []knowledge.GraphEdge{}, ClosureComplete: true}
	queue, queued, edges := []knowledge.Anchor{}, map[knowledge.Anchor]bool{}, map[string]bool{}
	docByID := b.docByID()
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
		doc := docByID[a.DocumentID]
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
	"drift": knowledge.WithheldRevisionDrift, "unsupported": knowledge.WithheldSourceUnverifiable,
	"removed": knowledge.WithheldEntryRemoved,
}

func reasonFor(b built, nid string) knowledge.WithheldReason {
	a := b.anchor[nid]
	code, ok := withheldCode[b.status[nid]]
	if !ok {
		must(errors.New("unknown status"), b.status[nid])
	}
	day := ""
	for _, d := range b.docs {
		if d.ID == a.DocumentID {
			day = d.DayKey.Date
		}
	}
	return knowledge.WithheldReason{Reason: code, DocumentID: a.DocumentID, Revision: a.Revision, Day: day, Entries: []string{a.ID}}
}

// prove mirrors proveSources + explainWithheld for one staged closure.
func prove(b built, g knowledge.Graph) []knowledge.WithheldReason {
	var reasons []knowledge.WithheldReason
	for _, n := range g.Nodes {
		nid := b.nidOf[n.Anchor.ID]
		if b.status[nid] != "read" {
			reasons = append(reasons, reasonFor(b, nid))
		}
	}
	return reasons
}

func anchors(b built, nids []string) []knowledge.Anchor {
	out := make([]knowledge.Anchor, 0, len(nids))
	for _, nid := range nids {
		a, ok := b.anchor[nid]
		if !ok {
			must(errors.New("unknown nid"), nid)
		}
		out = append(out, a)
	}
	return out
}

// derivedFrom returns derived_from relations asserted by delivered nodes in
// their own pinned revisions, resolved like GraphEdge.
func derivedFrom(b built, g knowledge.Graph) []knowledge.GraphEdge {
	delivered := map[knowledge.Anchor]bool{}
	for _, n := range g.Nodes {
		delivered[n.Anchor] = true
	}
	var out []knowledge.GraphEdge
	for _, day := range b.days {
		d := b.docs[day]
		for _, l := range d.Links {
			if l.Kind != knowledge.LinkKindDerivedFrom {
				continue
			}
			src := pin(l.Source, d)
			if delivered[src] {
				out = append(out, knowledge.GraphEdge{Link: l, Source: src, Target: pin(l.Target, d), DocumentRevision: d.Revision})
			}
		}
	}
	return out
}

func sha(data []byte) string {
	d := sha256.Sum256(data)
	return hex.EncodeToString(d[:])
}

func nidsOf(b built, g knowledge.Graph) []string {
	out := []string{}
	for _, n := range g.Nodes {
		out = append(out, b.nidOf[n.Anchor.ID])
	}
	return out
}

// encode builds the opt-in delivery (partial_withheld + witness_lineage) for
// readable seeds `ok` and withheld seeds `ws`, and returns its bytes under budget.
func encode(b built, ok, ws []string, reasons []knowledge.WithheldReason, budget int) (delivery, error) {
	if len(ok) == 0 {
		if len(ws) == 0 {
			return delivery{Outcome: "empty", ClosureNIDs: []string{}, AdmittedSeeds: []string{}, WithheldSeeds: []string{}}, nil
		}
		// No seed proved: production 409 body (httpapi agentKnowledgeGraphDelivery).
		data, err := json.Marshal(struct {
			Error         string             `json:"error"`
			Withheld      knowledge.Withheld `json:"withheld"`
			WithheldSeeds []knowledge.Anchor `json:"withheld_seeds"`
		}{"stale_anchor", knowledge.MergeWithheld(reasons, knowledge.MaxWithheldGraphReasons), anchors(b, ws)})
		must(err, "409 body")
		if len(data)+1 > budget {
			return delivery{}, knowledge.ErrGraphEncodedBytes
		}
		return delivery{Outcome: "all_withheld", Payload: string(data), ClosureNIDs: []string{}, AdmittedSeeds: []string{}, WithheldSeeds: append([]string{}, ws...)}, nil
	}
	g := closure(b, anchors(b, ok))
	if r := prove(b, g); len(r) != 0 {
		must(errors.New("readable union failed proof"), "partial re-stage")
	}
	graphJSON, err := json.Marshal(g)
	must(err, "graph json")
	lineage := knowledge.DeriveWitnessLineage(g, derivedFrom(b, g))
	d := knowledge.GraphDelivery{Graph: g, Lineage: &lineage}
	outcome := "delivered"
	if len(ws) > 0 {
		w := knowledge.MergeWithheld(reasons, knowledge.MaxWithheldGraphReasons)
		d.Withheld, d.WithheldSeeds, outcome = &w, anchors(b, ws), "partial"
	}
	data, err := knowledge.EncodeGraphDeliveryView(d, knowledge.EncodeApplicabilityCompact, budget)
	if err != nil {
		return delivery{}, err
	}
	return delivery{Outcome: outcome, Payload: string(data), GraphSHA256: sha(graphJSON), ClosureNIDs: nidsOf(b, g),
		AdmittedSeeds: append([]string{}, ok...), WithheldSeeds: append([]string{}, ws...)}, nil
}

// greedy walks ranked hits; a hit whose own closure fails proof becomes a
// withheld seed, a readable hit is admitted while the whole delivery (closure +
// withheld-reasons/1 + withheld_seeds + witness-lineage/1) encodes in budget.
func greedy(b built, hits []string, budget int) delivery {
	var ok, ws []string
	var reasons []knowledge.WithheldReason
	seen := map[string]bool{}
	best, _ := encode(b, nil, nil, nil, budget)
	rejected := 0
	for _, h := range hits {
		if seen[h] {
			continue
		}
		seen[h] = true
		own := prove(b, closure(b, anchors(b, []string{h})))
		cOK, cWS, cR := ok, ws, reasons
		if len(own) > 0 {
			cWS = append(append([]string{}, ws...), h)
			cR = append(append([]knowledge.WithheldReason{}, reasons...), own...)
		} else {
			cOK = append(append([]string{}, ok...), h)
		}
		d, err := encode(b, cOK, cWS, cR, budget)
		if errors.Is(err, knowledge.ErrGraphEncodedBytes) {
			rejected++
			continue
		}
		must(err, "encode")
		ok, ws, reasons, best = cOK, cWS, cR, d
	}
	best.RejectedBudget = rejected
	best.Bytes = len(best.Payload)
	return best
}

func main() {
	var in struct {
		Scenarios []inScenario `json:"scenarios"`
	}
	must(json.NewDecoder(os.Stdin).Decode(&in), "decode stdin")
	outs := []outScenario{}
	for _, sc := range in.Scenarios {
		b := build(sc)
		o := outScenario{ID: sc.ID, EntryIDs: map[string]string{}, Deliveries: map[string]delivery{}, Notices: map[string]string{}}
		for nid, a := range b.anchor {
			o.EntryIDs[nid] = a.ID
		}
		for _, r := range sc.Requests {
			o.Deliveries[r.Name] = greedy(b, r.Hits, r.Budget)
		}
		for _, n := range sc.Notices {
			if len(n.NIDs) == 0 {
				o.Notices[n.Name] = ""
				continue
			}
			var reasons []knowledge.WithheldReason
			for _, nid := range n.NIDs {
				reasons = append(reasons, reasonFor(b, nid))
			}
			data, err := json.Marshal(knowledge.MergeWithheld(reasons, knowledge.MaxWithheldGraphReasons))
			must(err, "notice")
			o.Notices[n.Name] = string(data)
		}
		outs = append(outs, o)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	must(enc.Encode(map[string]any{"scenarios": outs}), "encode stdout")
}
