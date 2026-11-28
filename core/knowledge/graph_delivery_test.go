package knowledge

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
)

// Isolated tests for failure modes enumerated in
// acceptance-artifacts/arch-hardening/closure-integrity/FAILURE-MODES.md
// before the implementation (L5, L6, L8, P7, D2, D5). The PostgreSQL HTTP E2E
// covers everything else.

func deliveryNode(doc, id, rev string, sources ...Anchor) GraphNode {
	return GraphNode{Anchor: Anchor{Kind: AnchorKindKnowledgeEntry, DocumentID: doc, ID: id, Revision: rev}, Entry: Entry{ID: id, Title: "t", Text: "x", SourceAnchors: sources, Status: EntryStatusActive}}
}

func derivedEdge(from, to Anchor) GraphEdge {
	return GraphEdge{Link: Link{Kind: LinkKindDerivedFrom, Source: from, Target: to}, Source: from, Target: to}
}

func TestWitnessLineageOrphanCycleSelfAndDeterminism(t *testing.T) {
	turn := Anchor{Kind: AnchorKindSessionQuery, ID: "turn-1", Revision: "sha256:aa"}
	turnRepinned := turn
	turnRepinned.Revision = "sha256:bb"
	external := Anchor{Kind: AnchorKindKnowledgeEntry, DocumentID: "akd-x", ID: "ake-x", Revision: "akr-x"}
	a := deliveryNode("akd-1", "ake-a", "akr-1")               // orphan echo of an undelivered origin
	b := deliveryNode("akd-2", "ake-b", "akr-2")               // second orphan echo of the same origin
	c := deliveryNode("akd-3", "ake-c", "akr-3", turn)         // organic origin
	d := deliveryNode("akd-4", "ake-d", "akr-4", turnRepinned) // same turn, different pin: same witness
	e := deliveryNode("akd-5", "ake-e", "akr-5")               // cycle member
	f := deliveryNode("akd-6", "ake-f", "akr-6")               // cycle member
	g := deliveryNode("akd-7", "ake-g", "akr-7")               // self-link only: independent origin
	graph := Graph{Contract: GraphContractVersion, Nodes: []GraphNode{a, b, c, d, e, f, g}, ClosureComplete: true}
	edges := []GraphEdge{
		derivedEdge(a.Anchor, external), derivedEdge(b.Anchor, external),
		derivedEdge(e.Anchor, f.Anchor), derivedEdge(f.Anchor, e.Anchor),
		derivedEdge(g.Anchor, g.Anchor),
		// Not lineage: a different kind, and a source that is not a delivered node.
		{Link: Link{Kind: LinkKindSupplements}, Source: c.Anchor, Target: g.Anchor},
		derivedEdge(external, c.Anchor),
	}
	l := DeriveWitnessLineage(graph, edges)
	encoded, _ := json.Marshal(l)
	want := `{"contract":"witness-lineage/1","independent_witnesses":4,"node_groups":[0,0,1,1,2,2,3],"groups":[{"nodes":[0,1],"origins":[],"echoes":[0,1],"origin_delivered":false},{"nodes":[2,3],"origins":[2,3],"echoes":[],"origin_delivered":true},{"nodes":[4,5],"origins":[],"echoes":[4,5],"origin_delivered":false},{"nodes":[6],"origins":[6],"echoes":[],"origin_delivered":true}],"derived_from":[[4,5],[5,4]]}`
	if string(encoded) != want {
		t.Fatalf("lineage\n got %s\nwant %s", encoded, want)
	}
	// L6: edge order never changes the bytes.
	for i := range edges {
		rotated := append(append([]GraphEdge{}, edges[i:]...), edges[:i]...)
		again, _ := json.Marshal(DeriveWitnessLineage(graph, rotated))
		if string(again) != want {
			t.Fatalf("rotation %d changed lineage: %s", i, again)
		}
	}
	empty, _ := json.Marshal(DeriveWitnessLineage(Graph{Contract: GraphContractVersion, Nodes: []GraphNode{}, ClosureComplete: true}, nil))
	if string(empty) != `{"contract":"witness-lineage/1","independent_witnesses":0,"node_groups":[],"groups":[],"derived_from":[]}` {
		t.Fatalf("empty lineage: %s", empty)
	}
}

func TestMergeWithheldUnionsEntriesDeterministically(t *testing.T) {
	src := &WithheldSource{Anchor: "turn", Pin: "sha256:aa"}
	one := []WithheldReason{{Reason: WithheldRevisionDrift, DocumentID: "akd-s", Revision: "akr-s", Entries: []string{"ake-s1", "ake-x"}, Source: src}}
	two := []WithheldReason{{Reason: WithheldRevisionDrift, DocumentID: "akd-s", Revision: "akr-s", Entries: []string{"ake-x", "ake-s2"}, Source: src}, {Reason: WithheldSourceWithdrawn, DocumentID: "akd-w", Revision: "akr-w", Entries: []string{"ake-w"}}}
	a, _ := json.Marshal(MergeWithheld(append(append([]WithheldReason{}, one...), two...), MaxWithheldGraphReasons))
	b, _ := json.Marshal(MergeWithheld(append(append([]WithheldReason{}, two...), one...), MaxWithheldGraphReasons))
	want := `{"contract":"withheld-reasons/1","reasons":[{"reason":"revision_drift","needs":"fresh_authorized_pin","document_id":"akd-s","revision":"akr-s","entries":["ake-s1","ake-s2","ake-x"],"source":{"anchor":"turn","pin":"sha256:aa"}},{"reason":"source_withdrawn","needs":"authorization","document_id":"akd-w","revision":"akr-w","entries":["ake-w"]}]}`
	if string(a) != want || string(b) != want {
		t.Fatalf("merge\n a=%s\n b=%s\nwant %s", a, b, want)
	}
	var many []WithheldReason
	for i := 0; i < 20; i++ {
		many = append(many, WithheldReason{Reason: WithheldSourceUnverifiable, DocumentID: fmt.Sprintf("akd-%02d", i), Revision: "akr"})
	}
	if w := MergeWithheld(many, MaxWithheldGraphReasons); len(w.Reasons) != MaxWithheldGraphReasons || !w.Truncated {
		t.Fatalf("cap: %d %v", len(w.Reasons), w.Truncated)
	}
}

func TestGraphDeliveryEncodingIsAdditive(t *testing.T) {
	seed := Anchor{Kind: AnchorKindKnowledgeEntry, DocumentID: "akd-1", ID: "ake-a", Revision: "akr-1"}
	g := Graph{Contract: GraphContractVersion, Seeds: []Anchor{seed}, Nodes: []GraphNode{deliveryNode("akd-1", "ake-a", "akr-1")}, Edges: []GraphEdge{}, ClosureComplete: true}
	plain, _ := json.Marshal(g)
	// D2: no extras -> byte-identical to the default encoding.
	if data, err := EncodeGraphDelivery(GraphDelivery{Graph: g}); err != nil || string(data) != string(plain) {
		t.Fatalf("plain delivery differs: %v\n%s\n%s", err, data, plain)
	}
	w := NewWithheld([]WithheldReason{{Reason: WithheldSourceMissing, DocumentID: "akd-2", Revision: "akr-2", Source: &WithheldSource{Anchor: "turn"}}}, MaxWithheldGraphReasons)
	lineage := DeriveWitnessLineage(g, nil)
	d := GraphDelivery{Graph: g, Withheld: &w, WithheldSeeds: []Anchor{{Kind: AnchorKindKnowledgeEntry, DocumentID: "akd-2", ID: "ake-b", Revision: "akr-2"}}, Lineage: &lineage}
	data, err := EncodeGraphDelivery(d)
	if err != nil || !strings.HasPrefix(string(data), string(plain[:len(plain)-1])+`,"withheld":`) || !json.Valid(data) {
		t.Fatalf("extras not appended after the graph fields: %v %s", err, data)
	}
	view, err := EncodeApplicabilityCompact(g, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	// D5: the view budget covers the extras too.
	out, err := EncodeGraphDeliveryView(d, EncodeApplicabilityCompact, 1<<20)
	if err != nil || !strings.HasPrefix(string(out), string(view[:len(view)-1])+",") || !json.Valid(out) {
		t.Fatalf("view extras: %v %s", err, out)
	}
	if _, err := EncodeGraphDeliveryView(d, EncodeApplicabilityCompact, len(out)); !errors.Is(err, ErrGraphEncodedBytes) {
		t.Fatalf("len(out) without LF must not fit: %v", err)
	}
	if again, err := EncodeGraphDeliveryView(d, EncodeApplicabilityCompact, len(out)+1); err != nil || string(again) != string(out) {
		t.Fatalf("len(out)+1 must fit: %v", err)
	}
}

func TestWithheldSeedsErrorStaysStaleAndWithheld(t *testing.T) {
	w := NewWithheld([]WithheldReason{{Reason: WithheldEntryRemoved, DocumentID: "akd", Revision: "akr"}}, MaxWithheldGraphReasons)
	var err error = &WithheldSeedsError{Withheld: w, Seeds: []Anchor{{Kind: AnchorKindKnowledgeEntry, DocumentID: "akd", ID: "ake", Revision: "akr"}}}
	got, ok := AsWithheld(err)
	if !ok || !IsStale(err) || len(got.Reasons) != 1 {
		t.Fatalf("WithheldSeedsError must unwrap to a withheld stale read: %v %v", ok, IsStale(err))
	}
}

func TestWitnessLineageEmptyIDSessionAnchorsStayDistinct(t *testing.T) {
	// Failure mode surfaced by phase-transition benchmark: ValidateAnchor accepts
	// session_query anchors with empty ID (identifying the turn via
	// SessionID/StreamID/ByteOffset). Distinct empty-ID session turns must NOT
	// collapse into one witness, while re-pins of the exact same coordinate MUST.
	s1 := Anchor{Kind: AnchorKindSessionQuery, SessionID: "sess-1", SessionType: "cli", StreamID: "stream-1", ByteOffset: 100, ByteLength: 64, Revision: "sha256:aa"}
	s1Repin := s1
	s1Repin.Revision = "sha256:bb"
	s2 := Anchor{Kind: AnchorKindSessionQuery, SessionID: "sess-1", SessionType: "cli", StreamID: "stream-1", ByteOffset: 240, ByteLength: 64, Revision: "sha256:cc"}
	n1 := deliveryNode("akd-1", "ake-1", "akr-1", s1)
	n2 := deliveryNode("akd-2", "ake-2", "akr-2", s1Repin)
	n3 := deliveryNode("akd-3", "ake-3", "akr-3", s2)
	graph := Graph{Contract: GraphContractVersion, Nodes: []GraphNode{n1, n2, n3}, ClosureComplete: true}
	l := DeriveWitnessLineage(graph, nil)
	if l.IndependentWitnesses != 2 {
		t.Fatalf("empty-ID session anchors collapsed: got %d independent witnesses, want 2 (groups=%+v)", l.IndependentWitnesses, l.Groups)
	}
	if l.NodeGroups[0] != l.NodeGroups[1] || l.NodeGroups[0] == l.NodeGroups[2] {
		t.Fatalf("unexpected node groups for empty-ID session anchors: %+v", l.NodeGroups)
	}
}
