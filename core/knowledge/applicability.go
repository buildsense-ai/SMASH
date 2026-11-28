package knowledge

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"
)

const ApplicabilityContract = "applicability/1"

// ApplicabilityCompactContract is the prompt working view of the same closure.
// It keeps every node's prose, day, statuses and exact pin, plus the full edge
// topology in graph order. Per-edge link IDs and revisions, evidence anchors and
// supporting anchors are omitted; graph_sha256 binds them, and an auditor
// recovers them by re-reading memory-graph/1 for the same seeds and joining
// node k and edge k by position.
const ApplicabilityCompactContract = "applicability/2"

// ApplicabilityInternedContract is the per-closure identity-interned view: the
// same full-fidelity pins applicability/1 emits (anchor, day, head revision,
// statuses, title, status, merged_into, tags, edge id/revision) with every
// repeated identity string stored once in a first-occurrence table, exactly
// as bodies deduplicates prose. No text leaves the view, so the Theorem 1
// inline guarantee is unchanged; graph_sha256 binds the unabridged
// memory-graph/1 bytes for audit either way.
const ApplicabilityInternedContract = "applicability/3"

type applicabilityNode struct {
	Anchor        Anchor      `json:"anchor"`
	Day           string      `json:"day"`
	HeadRevision  string      `json:"head_revision"`
	CurrentStatus EntryStatus `json:"current_status"`
	Title         string      `json:"title"`
	Body          int         `json:"body"`
	Span          *[2]int     `json:"byte_range,omitempty"`
	Status        EntryStatus `json:"status"`
	MergedInto    string      `json:"merged_into,omitempty"`
	Tags          []string    `json:"tags,omitempty"`
}
type applicabilityEdge struct {
	Source   int      `json:"source"`
	Target   int      `json:"target"`
	Kind     LinkKind `json:"kind"`
	ID       string   `json:"id"`
	Revision string   `json:"revision"`
}

// Tuple layouts travel inside every applicability/2 view so a model or client
// needs no out-of-band schema. Trailing optional node fields may be absent.
var (
	applicabilityCompactNodeFields = []string{"document", "entry_id", "revision", "head_revision", "status", "current_status", "title", "body", "byte_range", "merged_into", "tags"}
	applicabilityCompactEdgeFields = []string{"source", "target", "kind"}
)

// applicabilityBody folds a superseded text into its named successor only when
// the successor contains the exact bytes; the range locates them.
func applicabilityBody(g Graph, indices map[Anchor]int, n GraphNode) (string, *[2]int) {
	e := n.Entry
	if e.Status == EntryStatusSuperseded && e.MergedInto != "" {
		target := n.Anchor
		target.ID = e.MergedInto
		if idx, ok := indices[target]; ok && g.Nodes[idx].Entry.Status != EntryStatusSuperseded {
			next := g.Nodes[idx].Entry.Text
			if len(next) > len(e.Text) {
				if start := strings.Index(next, e.Text); start >= 0 {
					return next, &[2]int{start, start + len(e.Text)}
				}
			}
		}
	}
	return e.Text, nil
}

func applicabilityDigest(g Graph) (string, map[Anchor]int, error) {
	if g.Contract != GraphContractVersion || !g.ClosureComplete {
		return "", nil, ErrStale
	}
	encoded, err := json.Marshal(g)
	if err != nil {
		return "", nil, err
	}
	digest := sha256.Sum256(encoded)
	indices := make(map[Anchor]int, len(g.Nodes))
	for i, n := range g.Nodes {
		indices[n.Anchor] = i
	}
	return hex.EncodeToString(digest[:]), indices, nil
}

// EncodeApplicability projects an already reproved closure. A historical text may
// reference a byte range in its named successor only when the bytes match exactly.
// The digest binds the unabridged graph, including every evidence and link pin.
func EncodeApplicability(g Graph, budget int) ([]byte, error) {
	digest, indices, err := applicabilityDigest(g)
	if err != nil {
		return nil, err
	}
	view := struct {
		Contract    string              `json:"contract"`
		GraphSHA256 string              `json:"graph_sha256"`
		Seeds       []Anchor            `json:"seeds"`
		Bodies      []string            `json:"bodies"`
		Nodes       []applicabilityNode `json:"nodes"`
		Edges       []applicabilityEdge `json:"edges"`
	}{Contract: ApplicabilityContract, GraphSHA256: digest, Seeds: g.Seeds, Bodies: []string{}, Nodes: []applicabilityNode{}, Edges: []applicabilityEdge{}}
	bodies := map[string]int{}
	for _, n := range g.Nodes {
		e := n.Entry
		body, span := applicabilityBody(g, indices, n)
		index, ok := bodies[body]
		if !ok {
			index = len(view.Bodies)
			bodies[body] = index
			view.Bodies = append(view.Bodies, body)
		}
		view.Nodes = append(view.Nodes, applicabilityNode{Anchor: n.Anchor, Day: n.Day, HeadRevision: n.HeadRevision, CurrentStatus: n.CurrentStatus, Title: e.Title, Body: index, Span: span, Status: e.Status, MergedInto: e.MergedInto, Tags: e.Tags})
	}
	for _, edge := range g.Edges {
		s, sok := indices[edge.Source]
		t, tok := indices[edge.Target]
		if !sok || !tok {
			return nil, ErrStale
		}
		view.Edges = append(view.Edges, applicabilityEdge{Source: s, Target: t, Kind: edge.Link.Kind, ID: edge.Link.ID, Revision: edge.DocumentRevision})
	}
	data, err := json.Marshal(view)
	if err != nil {
		return nil, err
	}
	if len(data)+1 > budget {
		return nil, ErrGraphEncodedBytes
	}
	return data, nil
}

// applicabilityTable interns strings in first-occurrence order, so equal
// closures always encode to equal bytes.
type applicabilityTable struct {
	values []string
	index  map[string]int
}

func (t *applicabilityTable) of(v string) int {
	if i, ok := t.index[v]; ok {
		return i
	}
	if t.index == nil {
		t.index, t.values = map[string]int{}, []string{}
	}
	t.index[v] = len(t.values)
	t.values = append(t.values, v)
	return len(t.values) - 1
}

func (t *applicabilityTable) list() []string {
	if t.values == nil {
		return []string{}
	}
	return t.values
}

// EncodeApplicabilityCompact projects an already reproved closure into the
// applicability/2 working view. It is all-or-nothing like EncodeApplicability:
// any node whose pin the compact row cannot reproduce exactly fails closed.
func EncodeApplicabilityCompact(g Graph, budget int) ([]byte, error) {
	digest, indices, err := applicabilityDigest(g)
	if err != nil {
		return nil, err
	}
	var revisions, statuses, titles, kinds, bodies applicabilityTable
	documents, documentIndex := [][2]string{}, map[[2]string]int{}
	nodes, edges := make([][]any, 0, len(g.Nodes)), make([][3]any, 0, len(g.Edges))
	for _, n := range g.Nodes {
		a, e := n.Anchor, n.Entry
		if a != (Anchor{Kind: AnchorKindKnowledgeEntry, ID: a.ID, DocumentID: a.DocumentID, Revision: a.Revision}) {
			return nil, ErrStale
		}
		key := [2]string{a.DocumentID, n.Day}
		document, ok := documentIndex[key]
		if !ok {
			document = len(documents)
			documentIndex[key] = document
			documents = append(documents, key)
		}
		body, span := applicabilityBody(g, indices, n)
		row := []any{document, a.ID, revisions.of(a.Revision), revisions.of(n.HeadRevision), statuses.of(string(e.Status)), statuses.of(string(n.CurrentStatus)), titles.of(e.Title), bodies.of(body), span, e.MergedInto, e.Tags}
		switch {
		case len(e.Tags) > 0:
		case e.MergedInto != "":
			row = row[:10]
		case span != nil:
			row = row[:9]
		default:
			row = row[:8]
		}
		nodes = append(nodes, row)
	}
	for _, edge := range g.Edges {
		s, sok := indices[edge.Source]
		t, tok := indices[edge.Target]
		if !sok || !tok {
			return nil, ErrStale
		}
		edges = append(edges, [3]any{s, t, kinds.of(string(edge.Link.Kind))})
	}
	view := struct {
		Contract    string      `json:"contract"`
		GraphSHA256 string      `json:"graph_sha256"`
		Seeds       []Anchor    `json:"seeds"`
		NodeFields  []string    `json:"node_fields"`
		EdgeFields  []string    `json:"edge_fields"`
		Documents   [][2]string `json:"documents"`
		Revisions   []string    `json:"revisions"`
		Statuses    []string    `json:"statuses"`
		Titles      []string    `json:"titles"`
		Kinds       []string    `json:"kinds"`
		Bodies      []string    `json:"bodies"`
		Nodes       [][]any     `json:"nodes"`
		Edges       [][3]any    `json:"edges"`
	}{ApplicabilityCompactContract, digest, g.Seeds, applicabilityCompactNodeFields, applicabilityCompactEdgeFields, documents, revisions.list(), statuses.list(), titles.list(), kinds.list(), bodies.list(), nodes, edges}
	data, err := json.Marshal(view)
	if err != nil {
		return nil, err
	}
	if len(data)+1 > budget {
		return nil, ErrGraphEncodedBytes
	}
	return data, nil
}

// applicabilityInternedNodeFields / applicabilityInternedEdgeFields extend the
// applicability/2 legends with exactly the identity pins /2 omits. Node rows
// keep the /2 layout (merged_into stays a literal string so one position
// never carries two types); edge rows add id and document revision.
var (
	applicabilityInternedNodeFields = []string{"document", "entry_id", "revision", "head_revision", "status", "current_status", "title", "body", "byte_range", "merged_into", "tags"}
	applicabilityInternedEdgeFields = []string{"source", "target", "kind", "id", "revision"}
)

// EncodeApplicabilityInterned projects an already reproved closure into the
// applicability/3 interned view. It is all-or-nothing like the other
// encoders and checks the budget against the real marshaled wire bytes.
func EncodeApplicabilityInterned(g Graph, budget int) ([]byte, error) {
	digest, indices, err := applicabilityDigest(g)
	if err != nil {
		return nil, err
	}
	var revisions, statuses, titles, kinds, identities, bodies applicabilityTable
	documents, documentIndex := [][2]string{}, map[[2]string]int{}
	nodes, edges := make([][]any, 0, len(g.Nodes)), make([][]any, 0, len(g.Edges))
	for _, n := range g.Nodes {
		a, e := n.Anchor, n.Entry
		if a != (Anchor{Kind: AnchorKindKnowledgeEntry, ID: a.ID, DocumentID: a.DocumentID, Revision: a.Revision}) {
			return nil, ErrStale
		}
		key := [2]string{a.DocumentID, n.Day}
		document, ok := documentIndex[key]
		if !ok {
			document = len(documents)
			documentIndex[key] = document
			documents = append(documents, key)
		}
		body, span := applicabilityBody(g, indices, n)
		row := []any{document, identities.of(a.ID), revisions.of(a.Revision), revisions.of(n.HeadRevision), statuses.of(string(e.Status)), statuses.of(string(n.CurrentStatus)), titles.of(e.Title), bodies.of(body), span, e.MergedInto, e.Tags}
		switch {
		case len(e.Tags) > 0:
		case e.MergedInto != "":
			row = row[:10]
		case span != nil:
			row = row[:9]
		default:
			row = row[:8]
		}
		nodes = append(nodes, row)
	}
	for _, edge := range g.Edges {
		s, sok := indices[edge.Source]
		t, tok := indices[edge.Target]
		if !sok || !tok {
			return nil, ErrStale
		}
		edges = append(edges, []any{s, t, kinds.of(string(edge.Link.Kind)), identities.of(edge.Link.ID), revisions.of(edge.DocumentRevision)})
	}
	view := struct {
		Contract    string      `json:"contract"`
		GraphSHA256 string      `json:"graph_sha256"`
		Seeds       []Anchor    `json:"seeds"`
		NodeFields  []string    `json:"node_fields"`
		EdgeFields  []string    `json:"edge_fields"`
		Documents   [][2]string `json:"documents"`
		Identities  []string    `json:"identities"`
		Revisions   []string    `json:"revisions"`
		Statuses    []string    `json:"statuses"`
		Titles      []string    `json:"titles"`
		Kinds       []string    `json:"kinds"`
		Bodies      []string    `json:"bodies"`
		Nodes       [][]any     `json:"nodes"`
		Edges       [][]any     `json:"edges"`
	}{ApplicabilityInternedContract, digest, g.Seeds, applicabilityInternedNodeFields, applicabilityInternedEdgeFields, documents, identities.list(), revisions.list(), statuses.list(), titles.list(), kinds.list(), bodies.list(), nodes, edges}
	data, err := json.Marshal(view)
	if err != nil {
		return nil, err
	}
	if len(data)+1 > budget {
		return nil, ErrGraphEncodedBytes
	}
	return data, nil
}

// DecodeApplicabilityInterned decodes applicability/3 back into the exact
// applicability/1 wire bytes for the same closure: lossless, not just
// field-equal. Every cell is type-checked and every index bounds-checked
// before dereference; any malformed row fails closed with ErrInvalid. Node
// and edge order equal graph order, so index k joins the same graph element.
func DecodeApplicabilityInterned(data []byte) ([]byte, error) {
	var view struct {
		Contract    string              `json:"contract"`
		GraphSHA256 string              `json:"graph_sha256"`
		Seeds       json.RawMessage     `json:"seeds"`
		NodeFields  []string            `json:"node_fields"`
		EdgeFields  []string            `json:"edge_fields"`
		Documents   [][2]string         `json:"documents"`
		Identities  []string            `json:"identities"`
		Revisions   []string            `json:"revisions"`
		Statuses    []string            `json:"statuses"`
		Titles      []string            `json:"titles"`
		Kinds       []string            `json:"kinds"`
		Bodies      []string            `json:"bodies"`
		Nodes       [][]json.RawMessage `json:"nodes"`
		Edges       [][]json.RawMessage `json:"edges"`
	}
	if err := json.Unmarshal(data, &view); err != nil || view.Contract != ApplicabilityInternedContract {
		return nil, Invalidf("applicability/3 decode")
	}
	if !equalStrings(view.NodeFields, applicabilityInternedNodeFields) || !equalStrings(view.EdgeFields, applicabilityInternedEdgeFields) {
		return nil, Invalidf("applicability/3 legend mismatch")
	}
	var seeds []Anchor
	if err := json.Unmarshal(view.Seeds, &seeds); err != nil {
		return nil, Invalidf("applicability/3 seeds")
	}
	index := func(raw json.RawMessage, bound int) (int, error) {
		var i int
		if err := json.Unmarshal(raw, &i); err != nil || i < 0 || i >= bound {
			return 0, Invalidf("applicability/3 index %s", raw)
		}
		return i, nil
	}
	out := struct {
		Contract    string              `json:"contract"`
		GraphSHA256 string              `json:"graph_sha256"`
		Seeds       []Anchor            `json:"seeds"`
		Bodies      []string            `json:"bodies"`
		Nodes       []applicabilityNode `json:"nodes"`
		Edges       []applicabilityEdge `json:"edges"`
	}{Contract: ApplicabilityContract, GraphSHA256: view.GraphSHA256, Seeds: seeds, Bodies: []string{}, Nodes: []applicabilityNode{}, Edges: []applicabilityEdge{}}
	for k, row := range view.Nodes {
		if len(row) < 8 || len(row) > len(applicabilityInternedNodeFields) {
			return nil, Invalidf("applicability/3 node %d width %d", k, len(row))
		}
		var node applicabilityNode
		var doc, entryID, rev, head, status, current, title, body int
		var err error
		if doc, err = index(row[0], len(view.Documents)); err != nil {
			return nil, err
		}
		if entryID, err = index(row[1], len(view.Identities)); err != nil {
			return nil, err
		}
		if rev, err = index(row[2], len(view.Revisions)); err != nil {
			return nil, err
		}
		if head, err = index(row[3], len(view.Revisions)); err != nil {
			return nil, err
		}
		if status, err = index(row[4], len(view.Statuses)); err != nil {
			return nil, err
		}
		if current, err = index(row[5], len(view.Statuses)); err != nil {
			return nil, err
		}
		if title, err = index(row[6], len(view.Titles)); err != nil {
			return nil, err
		}
		if body, err = index(row[7], len(view.Bodies)); err != nil {
			return nil, err
		}
		node.Anchor = Anchor{Kind: AnchorKindKnowledgeEntry, ID: view.Identities[entryID], DocumentID: view.Documents[doc][0], Revision: view.Revisions[rev]}
		node.Day = view.Documents[doc][1]
		node.HeadRevision = view.Revisions[head]
		node.Status = EntryStatus(view.Statuses[status])
		node.CurrentStatus = EntryStatus(view.Statuses[current])
		node.Title = view.Titles[title]
		node.Body = body
		// Trailing fields follow the /2 omission rule: a longer row may still
		// carry null byte_range / empty merged_into before a populated tail.
		switch {
		case len(row) > 8:
			if err = json.Unmarshal(row[8], &node.Span); err != nil {
				return nil, Invalidf("applicability/3 node %d byte_range", k)
			}
		}
		if len(row) > 9 {
			if err = json.Unmarshal(row[9], &node.MergedInto); err != nil {
				return nil, Invalidf("applicability/3 node %d merged_into", k)
			}
		}
		if len(row) > 10 {
			if err = json.Unmarshal(row[10], &node.Tags); err != nil {
				return nil, Invalidf("applicability/3 node %d tags", k)
			}
		}
		// Widths 9/10 are emitted only when the last present field carries a
		// real value; a null span / empty merged tail is a malformed row.
		if len(row) == 9 && node.Span == nil {
			return nil, Invalidf("applicability/3 node %d byte_range", k)
		}
		if len(row) == 10 && node.MergedInto == "" {
			return nil, Invalidf("applicability/3 node %d merged_into", k)
		}
		if len(row) == 11 && len(node.Tags) == 0 {
			return nil, Invalidf("applicability/3 node %d tags", k)
		}
		out.Nodes = append(out.Nodes, node)
	}
	out.Bodies = view.Bodies
	for k, row := range view.Edges {
		if len(row) != len(applicabilityInternedEdgeFields) {
			return nil, Invalidf("applicability/3 edge %d width %d", k, len(row))
		}
		s, err := index(row[0], len(out.Nodes))
		if err != nil {
			return nil, err
		}
		t, err := index(row[1], len(out.Nodes))
		if err != nil {
			return nil, err
		}
		kind, err := index(row[2], len(view.Kinds))
		if err != nil {
			return nil, err
		}
		id, err := index(row[3], len(view.Identities))
		if err != nil {
			return nil, err
		}
		rev, err := index(row[4], len(view.Revisions))
		if err != nil {
			return nil, err
		}
		out.Edges = append(out.Edges, applicabilityEdge{Source: s, Target: t, Kind: LinkKind(view.Kinds[kind]), ID: view.Identities[id], Revision: view.Revisions[rev]})
	}
	encoded, err := json.Marshal(out)
	if err != nil {
		return nil, err
	}
	return encoded, nil
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
