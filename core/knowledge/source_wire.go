package knowledge

import (
	"encoding/json"
)

// MarshalSourceReadPageWire is the explicit HTTP/tool boundary for source
// pages. RawMessage object boundaries preserve generic numeric JSON exactly;
// v3 projection pages have one canonical node body, so selected text and its
// projection aliases are removed from the external DTO after validation.
func MarshalSourceReadPageWire(page SourceReadPage) ([]byte, error) {
	raw, err := json.Marshal(page)
	if err != nil {
		return nil, err
	}
	var wire map[string]json.RawMessage
	if err := json.Unmarshal(raw, &wire); err != nil {
		return nil, err
	}
	for _, key := range []string{"source", "before", "after"} {
		value, ok := wire[key]
		if !ok {
			continue
		}
		if key == "source" {
			wire[key] = stripProjectionSourceWire(value)
			continue
		}
		var items []json.RawMessage
		if json.Unmarshal(value, &items) != nil {
			continue
		}
		for i := range items {
			items[i] = stripProjectionSourceWire(items[i])
		}
		wire[key], err = json.Marshal(items)
		if err != nil {
			return nil, err
		}
	}
	return json.Marshal(wire)
}

func stripProjectionSourceWire(raw json.RawMessage) json.RawMessage {
	var item map[string]json.RawMessage
	if json.Unmarshal(raw, &item) != nil {
		return raw
	}
	var context map[string]json.RawMessage
	if json.Unmarshal(item["projection_context"], &context) != nil {
		return raw
	}
	var version string
	if json.Unmarshal(context["contract_version"], &version) != nil || version != "memory-graph/3" {
		return raw
	}
	for _, key := range []string{"text", "source_anchors", "node_sources", "conditions", "omissions"} {
		delete(item, key)
	}
	out, err := json.Marshal(item)
	if err != nil {
		return raw
	}
	return out
}
