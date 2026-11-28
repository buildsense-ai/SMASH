package knowledge

import (
	"bytes"
	"context"
	"encoding/json"
	"sort"
	"strconv"
)

// Graph delivery is the opt-in envelope around a memory-graph/1 closure. With
// no option set, callers use ReadGraph and nothing here applies. Every extra is
// appended after the unchanged graph (or view) fields, so the closure part
// stays byte-identical to the default read of the same readable seeds, and
// any graph_sha256 in a view keeps binding exactly that default read.

// WitnessLineageContract names the retrieval-time witness-origin grouping.
const WitnessLineageContract = "witness-lineage/1"

// GraphDeliveryOptions are additive request opt-ins.
type GraphDeliveryOptions struct {
	// PartialWithheld delivers the closures of seeds that prove and reports
	// every other seed in WithheldSeeds plus aggregated withheld-reasons/1.
	PartialWithheld bool
	// WitnessLineage adds a witness-lineage/1 summary of the delivered nodes.
	WitnessLineage bool
}

func (o GraphDeliveryOptions) Enabled() bool { return o.PartialWithheld || o.WitnessLineage }

// GraphDelivery is a reproved closure plus optional, content-free metadata.
type GraphDelivery struct {
	Graph         Graph
	Withheld      *Withheld
	WithheldSeeds []Anchor
	Lineage       *WitnessLineage
}

// GraphDeliveryReader is an explicit store capability, like GraphReader.
type GraphDeliveryReader interface {
	ReadGraphDelivery(context.Context, Scope, GraphQuery, GraphDeliveryOptions) (GraphDelivery, error)
}

// WithheldSeedsError is a partial read in which no seed proved. It is the
// same fail-closed stale read as WithheldError, and it also names the
// caller's own seeds that were withheld.
type WithheldSeedsError struct {
	Withheld Withheld
	Seeds    []Anchor
}

func (e *WithheldSeedsError) Error() string { return ErrStale.Error() + ": all seeds withheld" }
func (e *WithheldSeedsError) Unwrap() error { return &WithheldError{Withheld: e.Withheld} }

// MergeWithheld aggregates reasons from several closures. Reasons for the same
// revision, code and source are one reason, and their entries are unioned, so
// the result does not depend on the order in which closures were explained.
func MergeWithheld(reasons []WithheldReason, limit int) Withheld {
	type key struct{ doc, rev, reason, anchor, pin string }
	merged := map[key]int{}
	out := make([]WithheldReason, 0, len(reasons))
	for _, r := range reasons {
		k := key{doc: r.DocumentID, rev: r.Revision, reason: string(r.Reason)}
		if r.Source != nil {
			k.anchor, k.pin = r.Source.Anchor, r.Source.Pin
		}
		if i, ok := merged[k]; ok {
			out[i].Entries = append(out[i].Entries, r.Entries...)
			if out[i].Day == "" {
				out[i].Day = r.Day
			}
			continue
		}
		merged[k] = len(out)
		r.Entries = append([]string(nil), r.Entries...)
		out = append(out, r)
	}
	return NewWithheld(out, limit)
}

// WitnessGroup is one independent witness origin among the delivered nodes.
// Indices are positions in Graph.Nodes (and in every applicability view).
type WitnessGroup struct {
	Nodes []int `json:"nodes"`
	// Origins are members that are not derived_from another knowledge entry.
	Origins []int `json:"origins"`
	// Echoes are members with an explicit derived_from to a knowledge entry.
	Echoes []int `json:"echoes"`
	// OriginDelivered is false when every member is an echo, so the
	// payload holds no origin row for this witness.
	OriginDelivered bool `json:"origin_delivered"`
}

// WitnessLineage groups delivered nodes by independent witness origin. Nodes
// merge only through visible lineage markers: an explicit derived_from link,
// a shared source anchor, or a source anchor naming another delivered entry.
// Prose and title similarity never merge nodes.
type WitnessLineage struct {
	Contract             string         `json:"contract"`
	IndependentWitnesses int            `json:"independent_witnesses"`
	NodeGroups           []int          `json:"node_groups"`
	Groups               []WitnessGroup `json:"groups"`
	// DerivedFrom lists [echo, target] pairs whose endpoints are both delivered.
	DerivedFrom [][2]int `json:"derived_from"`
}

// lineageKey is the witness identity of an anchor. A raw source keeps its
// identity across re-pins: one observation is one witness. A knowledge entry
// is one exact version; sharing an entry ID never implies equivalence.
// Session-coordinate anchors may carry an empty ID under ValidateAnchor, so
// their session/stream/byte coordinates must participate in the witness key.
func lineageKey(a Anchor) string {
	if a.Kind == AnchorKindKnowledgeEntry {
		return "entry\x00" + a.DocumentID + "\x00" + a.ID + "\x00" + a.Revision
	}
	return "source\x00" + string(a.Kind) + "\x00" + a.DocumentID + "\x00" + a.ID + "\x00" + a.SkillVersionID +
		"\x00" + a.SessionID + "\x00" + a.SessionType + "\x00" + a.StreamID +
		"\x00" + strconv.FormatInt(a.ByteOffset, 10) + "\x00" + strconv.FormatInt(a.ByteLength, 10) +
		"\x00" + a.SourceProjectionRef
}

// DeriveWitnessLineage computes lineage over an already reproved closure.
// derivedFrom are derived_from relations read from the delivered nodes' own
// pinned revisions, with Source and Target resolved like GraphEdge. Any other
// relation, and any relation whose source is not a delivered node, is ignored.
func DeriveWitnessLineage(g Graph, derivedFrom []GraphEdge) WitnessLineage {
	n := len(g.Nodes)
	parent := make([]int, n)
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	union := func(a, b int) {
		ra, rb := find(a), find(b)
		if ra == rb {
			return
		}
		if rb < ra {
			ra, rb = rb, ra
		}
		parent[rb] = ra
	}
	owner := map[string]int{}
	mark := func(key string, i int) {
		if j, ok := owner[key]; ok {
			union(i, j)
			return
		}
		owner[key] = i
	}
	index := make(map[Anchor]int, n)
	for i, node := range g.Nodes {
		if _, ok := index[node.Anchor]; !ok {
			index[node.Anchor] = i
		}
		mark(lineageKey(node.Anchor), i)
	}
	for i, node := range g.Nodes {
		for _, s := range node.Entry.SourceAnchors {
			mark(lineageKey(s), i)
		}
	}
	echo := make([]bool, n)
	pairs := map[[2]int]bool{}
	for _, e := range derivedFrom {
		if e.Link.Kind != LinkKindDerivedFrom {
			continue
		}
		i, ok := index[e.Source]
		if !ok || e.Source == e.Target {
			continue
		}
		if e.Target.Kind == AnchorKindKnowledgeEntry {
			echo[i] = true
			if j, ok := index[e.Target]; ok {
				pairs[[2]int{i, j}] = true
			}
		}
		mark(lineageKey(e.Target), i)
	}
	out := WitnessLineage{Contract: WitnessLineageContract, NodeGroups: make([]int, n), Groups: []WitnessGroup{}, DerivedFrom: [][2]int{}}
	groupOf := map[int]int{}
	for i := 0; i < n; i++ {
		root := find(i)
		gi, ok := groupOf[root]
		if !ok {
			gi = len(out.Groups)
			groupOf[root] = gi
			out.Groups = append(out.Groups, WitnessGroup{Nodes: []int{}, Origins: []int{}, Echoes: []int{}})
		}
		out.NodeGroups[i] = gi
		group := &out.Groups[gi]
		group.Nodes = append(group.Nodes, i)
		if echo[i] {
			group.Echoes = append(group.Echoes, i)
		} else {
			group.Origins = append(group.Origins, i)
		}
	}
	for i := range out.Groups {
		out.Groups[i].OriginDelivered = len(out.Groups[i].Origins) > 0
	}
	out.IndependentWitnesses = len(out.Groups)
	for p := range pairs {
		out.DerivedFrom = append(out.DerivedFrom, p)
	}
	sort.Slice(out.DerivedFrom, func(a, b int) bool {
		if out.DerivedFrom[a][0] != out.DerivedFrom[b][0] {
			return out.DerivedFrom[a][0] < out.DerivedFrom[b][0]
		}
		return out.DerivedFrom[a][1] < out.DerivedFrom[b][1]
	})
	return out
}

// deliveryExtras encodes the optional fields in fixed order. It is empty when
// nothing is set, so a delivery without extras encodes like the default.
func (d GraphDelivery) deliveryExtras() ([]byte, error) {
	var buf bytes.Buffer
	add := func(name string, v any) error {
		data, err := json.Marshal(v)
		if err != nil {
			return err
		}
		buf.WriteString(`,"` + name + `":`)
		buf.Write(data)
		return nil
	}
	if d.Withheld != nil {
		if err := add("withheld", d.Withheld); err != nil {
			return nil, err
		}
	}
	if len(d.WithheldSeeds) > 0 {
		if err := add("withheld_seeds", d.WithheldSeeds); err != nil {
			return nil, err
		}
	}
	if d.Lineage != nil {
		if err := add("lineage", d.Lineage); err != nil {
			return nil, err
		}
	}
	return buf.Bytes(), nil
}

func spliceDeliveryExtras(object, extras []byte) ([]byte, error) {
	if len(extras) == 0 {
		return object, nil
	}
	if len(object) < 2 || object[0] != '{' || object[len(object)-1] != '}' || bytes.Equal(object, []byte("{}")) {
		return nil, ErrStale
	}
	out := make([]byte, 0, len(object)+len(extras))
	out = append(out, object[:len(object)-1]...)
	out = append(out, extras...)
	return append(out, '}'), nil
}

// EncodeGraphDelivery is memory-graph/1 followed by the optional extras. With
// no extras it is exactly json.Marshal(d.Graph).
func EncodeGraphDelivery(d GraphDelivery) ([]byte, error) {
	data, err := json.Marshal(d.Graph)
	if err != nil {
		return nil, err
	}
	extras, err := d.deliveryExtras()
	if err != nil {
		return nil, err
	}
	return spliceDeliveryExtras(data, extras)
}

// EncodeGraphDeliveryView projects the graph through an applicability encoder
// and appends the extras. The budget covers the whole body, including the
// newline the HTTP handler appends, exactly like the encoders themselves.
func EncodeGraphDeliveryView(d GraphDelivery, encode func(Graph, int) ([]byte, error), budget int) ([]byte, error) {
	data, err := encode(d.Graph, budget)
	if err != nil {
		return nil, err
	}
	extras, err := d.deliveryExtras()
	if err != nil {
		return nil, err
	}
	out, err := spliceDeliveryExtras(data, extras)
	if err != nil {
		return nil, err
	}
	if len(out)+1 > budget {
		return nil, ErrGraphEncodedBytes
	}
	return out, nil
}
