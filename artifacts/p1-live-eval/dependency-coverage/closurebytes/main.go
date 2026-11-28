// Command closurebytes turns synthetic multi-day instances into real PledgeMem
// day documents and computes the Atomic Closure with the store's traversal
// rule. It encodes the closure with the production encoders, so every byte the
// benchmark charges is authentic:
//
//   - memory-graph/1: json.Marshal(knowledge.Graph), with the stage() budget rule len <= B
//   - applicability/2: knowledge.EncodeApplicabilityCompact (its own len+1 <= B rule)
//   - withheld-reasons/1: json.Marshal(knowledge.NewWithheld(...))
//
// Traversal mirrors internal/store/agent_knowledge_graph.go stage(): outgoing
// `requires`, plus `corrects`/`supplements` from either endpoint, with incoming
// backlinks found by stable identity and ordered by link ID. It never follows
// derived_from, continues, related or used. Reads JSON on stdin, writes JSON on
// stdout, and makes no network or database calls.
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
	Status     string `json:"status"` // source status: read|missing|drift|revoked|unsupported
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
	ID    string              `json:"id"`
	Nodes []inNode            `json:"nodes"`
	Links []inLink            `json:"links"`
	Seeds map[string][]string `json:"seeds"` // single-closure modes: mode -> seed nids
	Hits  []string            `json:"hits"`  // ranked search hits for greedy seed admission
}

type input struct {
	Budgets   []int        `json:"budgets"`
	Instances []inInstance `json:"instances"`
}

type delivery struct {
	Outcome     string   `json:"outcome"` // delivered | empty | fail_closed_budget | fail_closed_withheld
	Payload     string   `json:"payload"`
	Bytes       int      `json:"bytes"`
	GraphSHA256 string   `json:"graph_sha256,omitempty"`
	ClosureNIDs []string `json:"closure_nids,omitempty"`
	// Greedy admission only.
	SeedsAdmitted    int `json:"seeds_admitted,omitempty"`
	RejectedWithheld int `json:"rejected_withheld,omitempty"`
	RejectedBudget   int `json:"rejected_budget,omitempty"`
}

type single struct {
	ClosureNIDs []string            `json:"closure_nids"`
	GraphBytes  int                 `json:"graph_bytes"`
	GraphSHA256 string              `json:"graph_sha256"`
	A2Bytes     int                 `json:"a2_bytes"`
	Withheld    bool                `json:"withheld"`
	GraphJSON   map[string]delivery `json:"graph_json"`
	A2          map[string]delivery `json:"applicability_2"`
}

type outInstance struct {
	ID           string                         `json:"id"`
	EntryIDs     map[string]string              `json:"entry_ids"`
	SourceAnchor map[string]string              `json:"source_anchor_key"`
	Single       map[string]single              `json:"single"`
	Greedy       map[string]map[string]delivery `json:"greedy"` // encoding -> budget -> delivery
}

var scope = knowledge.Scope{PrincipalID: "p0-2-dependency-coverage", AgentSubjectID: "shared", MemoryScopeID: "shared"}

func must(err error, what string) {
	if err != nil {
		fmt.Fprintf(os.Stderr, "closurebytes: %s: %v\n", what, err)
		os.Exit(1)
	}
}

type built struct {
	docs    map[string]*knowledge.Document // day -> doc
	days    []string
	anchor  map[string]knowledge.Anchor // nid -> pinned entry anchor
	nidOf   map[string]string           // entry id -> nid
	status  map[string]string           // nid -> source status
	srcAnch map[string]knowledge.Anchor // nid -> session source anchor
}

// build writes one day document per date in ascending order. Links live in the
// source node's document and point at same-day (local, blank revision) or
// older (pinned revision) entries, which is how cross-day corrections are stored.
func build(in inInstance) built {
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

// closure stages the graph exactly as stage() does, minus the I/O.
func closure(b built, seeds []knowledge.Anchor) knowledge.Graph {
	out := knowledge.Graph{Contract: knowledge.GraphContractVersion, Seeds: seeds, Nodes: []knowledge.GraphNode{}, Edges: []knowledge.GraphEdge{}, ClosureComplete: true}
	queue, queued, edges := []knowledge.Anchor{}, map[knowledge.Anchor]bool{}, map[string]bool{}
	docByID := map[string]*knowledge.Document{}
	for _, d := range b.docs {
		docByID[d.ID] = d
	}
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
		// Backlinks: corrects/supplements targeting this stable identity from
		// any document head, ORDER BY link_id.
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
}

// prove mirrors proveSources + explainWithheld: any staged node whose source
// is not readable discards the whole closure and only the reasons survive.
func prove(b built, g knowledge.Graph) ([]byte, bool) {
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
	if len(reasons) == 0 {
		return nil, false
	}
	data, err := json.Marshal(knowledge.NewWithheld(reasons, knowledge.MaxWithheldGraphReasons))
	must(err, "withheld")
	return data, true
}

func budgetNotice() string {
	data, _ := json.Marshal(map[string]string{"error": knowledge.ErrGraphEncodedBytes.Error()})
	return string(data)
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

func closureNIDs(b built, g knowledge.Graph) []string {
	out := make([]string, 0, len(g.Nodes))
	for _, n := range g.Nodes {
		out = append(out, b.nidOf[n.Anchor.ID])
	}
	return out
}

func sha(data []byte) string {
	d := sha256.Sum256(data)
	return hex.EncodeToString(d[:])
}

func finish(d delivery) delivery {
	d.Bytes = len(d.Payload)
	return d
}

// runSingle reads one closure for fixed seeds and delivers it under each budget,
// failing closed on budget or source proof (memory-graph/1: budget first, as in stage()).
func runSingle(b built, seeds []string, budgets []int) single {
	g := closure(b, anchors(b, seeds))
	graphJSON, err := json.Marshal(g)
	must(err, "graph json")
	withheld, isWithheld := prove(b, g)
	a2Full, err := knowledge.EncodeApplicabilityCompact(g, len(graphJSON)*4+4096)
	must(err, "a2 unbounded")
	digest, nids := sha(graphJSON), closureNIDs(b, g)
	o := single{ClosureNIDs: nids, GraphBytes: len(graphJSON), GraphSHA256: digest, A2Bytes: len(a2Full), Withheld: isWithheld,
		GraphJSON: map[string]delivery{}, A2: map[string]delivery{}}
	for _, budget := range budgets {
		key := fmt.Sprint(budget)
		switch {
		case len(graphJSON) > budget:
			o.GraphJSON[key] = finish(delivery{Outcome: "fail_closed_budget", Payload: budgetNotice()})
		case isWithheld:
			o.GraphJSON[key] = finish(delivery{Outcome: "fail_closed_withheld", Payload: string(withheld)})
		default:
			o.GraphJSON[key] = finish(delivery{Outcome: "delivered", Payload: string(graphJSON), GraphSHA256: digest, ClosureNIDs: nids})
		}
		if isWithheld {
			o.A2[key] = finish(delivery{Outcome: "fail_closed_withheld", Payload: string(withheld)})
		} else if data, err := knowledge.EncodeApplicabilityCompact(g, budget); errors.Is(err, knowledge.ErrGraphEncodedBytes) {
			o.A2[key] = finish(delivery{Outcome: "fail_closed_budget", Payload: budgetNotice()})
		} else {
			must(err, "a2")
			o.A2[key] = finish(delivery{Outcome: "delivered", Payload: string(data), GraphSHA256: digest, ClosureNIDs: nids})
		}
	}
	return o
}

// runGreedy mirrors longmemeval/pledgemem-arm retrieve(): walk the ranked hits and
// admit a hit as an extra seed only while the WHOLE closure is proved and still
// encodes inside the budget. A rejected candidate is skipped without a notice,
// and a closure is never truncated.
func runGreedy(b built, hits []string, budget int, encoding string) delivery {
	var seeds []string
	var view []byte
	var digest string
	var nids []string
	d := delivery{}
	for _, h := range hits {
		cand := append(append([]string{}, seeds...), h)
		g := closure(b, anchors(b, cand))
		graphJSON, err := json.Marshal(g)
		must(err, "graph json")
		var data []byte
		if encoding == "graph_json" {
			if len(graphJSON) > budget { // stage() budget check precedes proveSources
				d.RejectedBudget++
				continue
			}
			if _, w := prove(b, g); w {
				d.RejectedWithheld++
				continue
			}
			data = graphJSON
		} else {
			if _, w := prove(b, g); w { // ReadGraph at 16 MiB proves sources first
				d.RejectedWithheld++
				continue
			}
			data, err = knowledge.EncodeApplicabilityCompact(g, budget)
			if errors.Is(err, knowledge.ErrGraphEncodedBytes) {
				d.RejectedBudget++
				continue
			}
			must(err, "a2")
		}
		seeds, view, digest, nids = cand, data, sha(graphJSON), closureNIDs(b, g)
	}
	d.SeedsAdmitted = len(seeds)
	if len(seeds) == 0 {
		d.Outcome = "empty"
		return finish(d)
	}
	d.Outcome, d.Payload, d.GraphSHA256, d.ClosureNIDs = "delivered", string(view), digest, nids
	return finish(d)
}

func main() {
	var in input
	must(json.NewDecoder(os.Stdin).Decode(&in), "decode stdin")
	outs := make([]outInstance, 0, len(in.Instances))
	for _, inst := range in.Instances {
		b := build(inst)
		o := outInstance{ID: inst.ID, EntryIDs: map[string]string{}, SourceAnchor: map[string]string{}, Single: map[string]single{},
			Greedy: map[string]map[string]delivery{"graph_json": {}, "applicability_2": {}}}
		for nid, a := range b.anchor {
			o.EntryIDs[nid] = a.ID
		}
		for nid, a := range b.srcAnch {
			key, _ := json.Marshal(a)
			o.SourceAnchor[nid] = string(key)
		}
		for mode, seeds := range inst.Seeds {
			o.Single[mode] = runSingle(b, seeds, in.Budgets)
		}
		for _, budget := range in.Budgets {
			for _, enc := range []string{"graph_json", "applicability_2"} {
				o.Greedy[enc][fmt.Sprint(budget)] = runGreedy(b, inst.Hits, budget, enc)
			}
		}
		outs = append(outs, o)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	must(enc.Encode(outs), "encode stdout")
}
