package knowledge

import (
	"strings"
	"testing"
)

func feedbackFixture() FeedbackEvent {
	a := Anchor{Kind: AnchorKindKnowledgeEntry, DocumentID: "akd-" + strings.Repeat("d", 24), ID: "ake-" + strings.Repeat("e", 24), Revision: "akr-" + strings.Repeat("a", 64)}
	src := FeedbackSource{Anchor: a, Disclosure: "metadata"}
	src.Ref, _ = FeedbackRef(src)
	return FeedbackEvent{EventID: "event-z", TraceID: "recall-trace", Kind: "native_recall", Outcome: "completed", OccurredAtMS: 10, Observed: []FeedbackSource{src}, Delivered: []FeedbackDelivered{{Ref: src.Ref, Disclosure: "metadata"}}, Cited: []string{src.Ref}, Retained: []string{src.Ref}, CitationSemantics: "explicit_ref_match_not_causal_use", DeliverySemantics: "submitted_in_model_input", RetainedSemantics: "final_explicit_ref_match_not_semantic_adoption", Lifecycle: "turn_local_no_carryover"}
}
func TestFeedbackExactBindingAndSubsets(t *testing.T) {
	ev := feedbackFixture()
	if err := ValidateFeedbackEvent(ev); err != nil {
		t.Fatal(err)
	}
	for name, mutate := range map[string]func(*FeedbackEvent){
		"cited not delivered":    func(e *FeedbackEvent) { e.Delivered = nil },
		"retained not delivered": func(e *FeedbackEvent) { e.Cited = nil; e.Delivered = nil },
		"fabricated ref":         func(e *FeedbackEvent) { e.Observed[0].Ref = "pledgemem:knowledge:fake:fake:fake" },
		"missing pin":            func(e *FeedbackEvent) { e.Observed[0].Anchor.Revision = "" },
		"duplicate observed":     func(e *FeedbackEvent) { e.Observed = append(e.Observed, e.Observed[0]) },
		"text escalation":        func(e *FeedbackEvent) { e.Delivered[0].Disclosure = "text" },
		"causal semantics":       func(e *FeedbackEvent) { e.RetainedSemantics = "used" },
		"cancelled retention":    func(e *FeedbackEvent) { e.Outcome = "cancelled" },
	} {
		t.Run(name, func(t *testing.T) {
			e := feedbackFixture()
			mutate(&e)
			if ValidateFeedbackEvent(e) == nil {
				t.Fatal("invalid event accepted")
			}
		})
	}
}
