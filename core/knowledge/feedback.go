package knowledge

import (
	"context"
	"encoding/json"
	"strings"
	"time"
)

const MaxFeedbackEvents = 64
const MaxFeedbackSources = 128

// FeedbackSource is a canonical source envelope. Disclosure and citation are
// client claims; the server proves source identity/access, never model use.
type FeedbackSource struct {
	Ref               string  `json:"ref"`
	Disclosure        string  `json:"disclosure"`
	Anchor            Anchor  `json:"anchor"`
	RefContentHash    *string `json:"ref_content_hash,omitempty"`
	DisclosedTextHash string  `json:"disclosed_text_hash,omitempty"`
	Coverage          string  `json:"coverage,omitempty"`
	Role              string  `json:"role,omitempty"`
	Truncated         bool    `json:"truncated,omitempty"`
	Redacted          bool    `json:"redacted,omitempty"`
}
type FeedbackDelivered struct {
	Ref        string `json:"ref"`
	Disclosure string `json:"disclosure"`
}
type FeedbackEvent struct {
	EventID           string              `json:"event_id"`
	TraceID           string              `json:"trace_id"`
	Kind              string              `json:"kind"`
	Outcome           string              `json:"outcome"`
	OccurredAtMS      int64               `json:"occurred_at_ms"`
	Observed          []FeedbackSource    `json:"observed"`
	Delivered         []FeedbackDelivered `json:"delivered"`
	Cited             []string            `json:"cited"`
	Retained          []string            `json:"retained"`
	CitationSemantics string              `json:"citation_semantics"`
	DeliverySemantics string              `json:"delivery_semantics"`
	RetainedSemantics string              `json:"retained_semantics"`
	Lifecycle         string              `json:"lifecycle"`
}
type FeedbackRequest struct {
	SchemaVersion int             `json:"schema_version"`
	Events        []FeedbackEvent `json:"events"`
}
type FeedbackOutcome struct {
	EventID string `json:"event_id"`
	Applied bool   `json:"applied"`
}
type FeedbackResponse struct {
	SchemaVersion  int               `json:"schema_version"`
	ClaimSemantics string            `json:"claim_semantics"`
	Outcomes       []FeedbackOutcome `json:"outcomes"`
}
type FeedbackWriter interface {
	RecordAgentKnowledgeFeedback(context.Context, Scope, []FeedbackEvent, time.Time) ([]FeedbackOutcome, error)
}
type FeedbackReader interface {
	ReadAgentKnowledgeFeedback(context.Context, Scope, string, int) ([]FeedbackEvent, string, error)
}

// FeedbackRef deliberately matches XiaoBa's sorted-key canonical JSON,
// including explicit zero raw coordinates and omission of optional fields.
func FeedbackRef(src FeedbackSource) (string, error) {
	a := src.Anchor
	if a.Kind == AnchorKindKnowledgeEntry {
		return "pledgemem:knowledge:" + a.DocumentID + ":" + a.Revision + ":" + a.ID, nil
	}
	raw, err := json.Marshal(a)
	if err != nil {
		return "", err
	}
	var fields map[string]any
	if err := json.Unmarshal(raw, &fields); err != nil {
		return "", err
	}
	if a.Kind == AnchorKindSessionQuery || a.Kind == AnchorKindSessionResult {
		fields["byte_offset"] = a.ByteOffset
		if a.Kind == AnchorKindSessionQuery {
			fields["byte_length"] = a.ByteLength
		}
	}
	// json.Marshal sorts map keys; Disable HTML escaping to match JSON.stringify.
	b, err := canonicalFeedbackJSON([]any{fields, src.RefContentHash})
	if err != nil {
		return "", err
	}
	return "pledgemem:source:" + strings.TrimPrefix(HashText(string(b)), "sha256:"), nil
}
func canonicalFeedbackJSON(v any) ([]byte, error) {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return []byte(strings.TrimSuffix(b.String(), "\n")), nil
}

func ValidateFeedbackEvent(ev FeedbackEvent) error {
	if len(ev.EventID) == 0 || len(ev.EventID) > 128 || strings.TrimSpace(ev.EventID) != ev.EventID {
		return Invalidf("feedback event_id")
	}
	if len(ev.TraceID) > 128 || !strings.HasPrefix(ev.TraceID, "recall-") {
		return Invalidf("feedback trace_id")
	}
	if ev.Kind != "native_recall" && ev.Kind != "branch_source" {
		return Invalidf("feedback kind")
	}
	if ev.Outcome != "completed" && ev.Outcome != "failed" && ev.Outcome != "cancelled" {
		return Invalidf("feedback outcome")
	}
	if ev.OccurredAtMS <= 0 {
		return Invalidf("feedback occurred_at_ms")
	}
	if ev.CitationSemantics != "explicit_ref_match_not_causal_use" || ev.RetainedSemantics != "final_explicit_ref_match_not_semantic_adoption" || ev.Lifecycle != "turn_local_no_carryover" {
		return Invalidf("feedback semantics")
	}
	if ev.DeliverySemantics != "submitted_in_model_input" && ev.DeliverySemantics != "branch_summary_with_refs_not_source_body" {
		return Invalidf("feedback delivery semantics")
	}
	if len(ev.Observed) == 0 || len(ev.Observed) > MaxFeedbackSources || len(ev.Delivered) > MaxFeedbackSources || len(ev.Cited) > MaxFeedbackSources || len(ev.Retained) > MaxFeedbackSources {
		return Invalidf("feedback source count")
	}
	observed := map[string]string{}
	for _, src := range ev.Observed {
		q := SourceReadQuery{Anchor: src.Anchor}
		if src.Anchor.Revision == "" {
			return Invalidf("feedback requires exact revision")
		}
		if err := NormalizeSourceReadQuery(&q); err != nil {
			return err
		}
		if q.Anchor != src.Anchor {
			return Invalidf("feedback anchor must be canonical")
		}
		if src.RefContentHash != nil && !feedbackHash(*src.RefContentHash, true) {
			return Invalidf("feedback ref_content_hash")
		}
		if src.DisclosedTextHash != "" && !feedbackHash(src.DisclosedTextHash, false) {
			return Invalidf("feedback disclosure hash")
		}
		if src.Coverage != "" && !DisclosureCoverage(src.Coverage).IsValid() {
			return Invalidf("feedback coverage")
		}
		if src.Role != "" && !SourceRole(src.Role).IsValid() {
			return Invalidf("feedback role")
		}
		if src.Disclosure != "metadata" && src.Disclosure != "text" {
			return Invalidf("feedback disclosure")
		}
		ref, err := FeedbackRef(src)
		if err != nil || src.Ref != ref {
			return Invalidf("feedback ref does not bind anchor")
		}
		if _, exists := observed[src.Ref]; exists {
			return Invalidf("feedback duplicate observed ref")
		}
		observed[src.Ref] = src.Disclosure
	}
	delivered := map[string]bool{}
	for _, src := range ev.Delivered {
		disclosure, exists := observed[src.Ref]
		if !exists || delivered[src.Ref] || (src.Disclosure != "metadata" && src.Disclosure != "text") || (src.Disclosure == "text" && disclosure != "text") {
			return Invalidf("feedback delivered subset/disclosure")
		}
		delivered[src.Ref] = true
	}
	for _, refs := range [][]string{ev.Cited, ev.Retained} {
		seen := map[string]bool{}
		for _, ref := range refs {
			if !delivered[ref] || seen[ref] {
				return Invalidf("feedback citation/retention must be delivered")
			}
			seen[ref] = true
		}
	}
	if ev.Outcome != "completed" && len(ev.Retained) > 0 {
		return Invalidf("feedback incomplete outcome retained refs")
	}
	return nil
}
func feedbackHash(value string, prefixed bool) bool {
	if prefixed {
		if !strings.HasPrefix(value, "sha256:") {
			return false
		}
		value = strings.TrimPrefix(value, "sha256:")
	}
	if len(value) != 64 {
		return false
	}
	for _, c := range value {
		if !(c >= 'a' && c <= 'f' || c >= '0' && c <= '9') {
			return false
		}
	}
	return true
}
