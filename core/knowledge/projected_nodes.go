package knowledge

const (
	MaxProjectedNodesAnchors       = 16
	DefaultProjectedNodesPerAnchor = 4
	MaxProjectedNodesPerAnchor     = 8
)

// ProjectedNodesQuery resolves session turns to the Memory projection nodes
// the committed head projection of their stream maps to them. It is a lookup
// only: every returned node is re-proved when it is read through source/read.
type ProjectedNodesQuery struct {
	Anchors []Anchor `json:"anchors"`
	Limit   int      `json:"limit,omitempty"` // per anchor, 1..MaxProjectedNodesPerAnchor; default DefaultProjectedNodesPerAnchor
}

// ProjectedNodes lists the source_memory_projection_node anchors mapped to one
// queried turn, newest head first. Empty Nodes means no projection covers it.
type ProjectedNodes struct {
	Anchor    Anchor   `json:"anchor"`
	Nodes     []Anchor `json:"nodes"`
	Truncated bool     `json:"truncated"`
}

// ProjectedNodesPage answers a ProjectedNodesQuery item by item, in query order.
type ProjectedNodesPage struct {
	Items []ProjectedNodes `json:"items"`
}

// ValidateProjectedNodesQuery checks shape and bounds; scope is the store's job.
func ValidateProjectedNodesQuery(q ProjectedNodesQuery) error {
	if len(q.Anchors) == 0 || len(q.Anchors) > MaxProjectedNodesAnchors {
		return Invalidf("projected nodes need 1..%d anchors, got %d", MaxProjectedNodesAnchors, len(q.Anchors))
	}
	if q.Limit < 0 || q.Limit > MaxProjectedNodesPerAnchor {
		return Invalidf("projected nodes limit %d", q.Limit)
	}
	for _, a := range q.Anchors {
		if a.Kind != AnchorKindSessionQuery && a.Kind != AnchorKindSessionResult {
			return Invalidf("projected nodes resolve session turns only, got %q", a.Kind)
		}
		if err := ValidateAnchor(a); err != nil {
			return err
		}
		if a.StreamID == "" {
			return Invalidf("projected nodes anchor needs stream_id")
		}
	}
	return nil
}
