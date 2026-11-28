package knowledge

import "encoding/json"

// CanonicalProjectionEdges removes only exact historical duplicate edge
// tuples. It preserves order and all distinct semantic relations.
func CanonicalProjectionEdges(edges []SourceProjectionEdge) []SourceProjectionEdge {
	out := make([]SourceProjectionEdge, 0, len(edges))
	seen := make(map[string]struct{}, len(edges))
	for _, edge := range edges {
		key := edge.From + "\x00" + edge.To + "\x00" + edge.Kind
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, edge)
	}
	return out
}

// CanonicalProjectionMappings removes only exact duplicate mapping tuples.
// Distinct anchors for one node are intentionally retained.
func CanonicalProjectionMappings(mappings []SourceProjectionNodeMapping) []SourceProjectionNodeMapping {
	out := make([]SourceProjectionNodeMapping, 0, len(mappings))
	seen := make(map[string]struct{}, len(mappings))
	for _, mapping := range mappings {
		anchor, _ := json.Marshal(mapping.Anchor)
		sourcesValue := make([]Anchor, len(mapping.SourceAnchors))
		copy(sourcesValue, mapping.SourceAnchors)
		sources, _ := json.Marshal(sourcesValue)
		key := mapping.NodeID + "\x00" + string(anchor) + "\x00" + string(sources)
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, SourceProjectionNodeMapping{NodeID: mapping.NodeID, Anchor: mapping.Anchor, SourceAnchors: sourcesValue})
	}
	return out
}

// CanonicalProjectionQualifiers preserves every literal while encoding a
// matched node qualifier without repeating that node's body text.
func CanonicalProjectionQualifiers(conditions, omissions []string, nodes []SourceProjectionNode) SourceProjectionQualifiers {
	match := func(text, kind string) SourceProjectionQualifier {
		for _, node := range nodes {
			if node.Kind == kind && node.Text == text {
				return SourceProjectionQualifier{NodeID: node.ID}
			}
		}
		return SourceProjectionQualifier{Text: text}
	}
	out := SourceProjectionQualifiers{
		Conditions: make([]SourceProjectionQualifier, 0, len(conditions)),
		Omissions:  make([]SourceProjectionQualifier, 0, len(omissions)),
	}
	for _, text := range conditions {
		out.Conditions = append(out.Conditions, match(text, "condition"))
	}
	for _, text := range omissions {
		out.Omissions = append(out.Omissions, match(text, "omission"))
	}
	return out
}
