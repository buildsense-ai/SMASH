package knowledge

// P1 corrects-gate productization (corrects-gate-v1, write path):
// a deterministic declared-supersession gate applied to authored `corrects`
// edge candidates BEFORE they commit into a document revision. The contract
// is the eval gate's, made deterministic: a `corrects` edge is kept only
// when the SOURCE record's own text declares a revision relative to prior
// content — explicit correction/replacement/negation markers, or explicit
// update-relative assertions — never when it merely reports a value or an
// event ("set to N", "raised to N"), and never for proposal/plan text that
// carries no correction marker.
//
// Invariants:
//   - pure and total: same source text always yields the same verdict;
//     no I/O, no time, no map iteration, no target-text requirement (the
//     declared-supersession contract is a property of the source record —
//     P13 in acceptance-artifacts/corrects-gate-prod/FAILURE-MODES.md);
//   - fail closed: a blank source or a source with no marker rejects;
//   - correction vocabulary outranks proposal vocabulary: "proposed X,
//     accepted" still asserts a move relative to prior content while
//     "proposed X, rejected" is dropped (P4);
//   - marker lists are general supersession vocabulary only — never
//     fixture/dataset templates (eval G1 discipline);
//   - the gate is a DROP, never an error (P10): callers filter the
//     candidate and record the stable reason class for audit.

import (
	"regexp"
	"strings"
)

// CorrectsGateReason names one stable verdict class for one authored
// `corrects` candidate. The strings are part of the durable audit surface
// (admission trace reasons, learning trace records, job outcome messages);
// they are append-only: new classes may be added, existing names are never
// renamed (P9).
type CorrectsGateReason string

const (
	// CorrectsGateAcceptedDeclaredCorrection: the source text explicitly
	// asserts correction, replacement, negation or supersession of prior
	// content (correction-class marker). Unconditional accept.
	CorrectsGateAcceptedDeclaredCorrection CorrectsGateReason = "accepted_declared_correction"
	// CorrectsGateAcceptedDeclaredUpdate: the source text explicitly asserts
	// an update relative to prior content and carries no proposal marker
	// (update-relative class). Accept.
	CorrectsGateAcceptedDeclaredUpdate CorrectsGateReason = "accepted_declared_update"
	// CorrectsGateRejectedUndeclared: no declared-supersession marker — a
	// bare value report, bare change-report or event. Reject.
	CorrectsGateRejectedUndeclared CorrectsGateReason = "no_declared_supersession"
	// CorrectsGateRejectedProposalOrPlan: proposal/request/plan vocabulary
	// without a correction marker. Reject.
	CorrectsGateRejectedProposalOrPlan CorrectsGateReason = "proposal_or_plan"
	// CorrectsGateRejectedEmptySource: blank or whitespace-only source text.
	// Fail closed (entry validation normally prevents this).
	CorrectsGateRejectedEmptySource CorrectsGateReason = "empty_source_text"
)

// correctionMarkers assert revision semantics directly. "rejected" is NOT
// here on purpose: "proposed X; rejected in change review" names a verdict
// on a proposal, not a correction of prior content (P4).
var correctsGateCorrectionMarkers = []*regexp.Regexp{
	regexp.MustCompile(`(?i)\binstead\b`),
	regexp.MustCompile(`(?i)\brather than\b`),
	regexp.MustCompile(`(?i)\bnot\b`),
	regexp.MustCompile(`(?i)[a-zA-Z0-9_]+n['’]t\b`),
	regexp.MustCompile(`(?i)\bno longer\b`),
	regexp.MustCompile(`(?i)\bno more\b`),
	regexp.MustCompile(`(?i)\bnever again\b`),
	regexp.MustCompile(`(?i)\bcorrect(?:s|ed|ing|ion)\b`),
	regexp.MustCompile(`(?i)\bincorrect\b`),
	regexp.MustCompile(`(?i)\bwrong\b`),
	regexp.MustCompile(`(?i)\bmistak\w+\b`),
	regexp.MustCompile(`(?i)\bsupersed\w+\b`),
	regexp.MustCompile(`(?i)\breplac\w+\b`),
	regexp.MustCompile(`(?i)\boverrid\w+\b`),
	regexp.MustCompile(`(?i)\boverrule\w*\b`),
	regexp.MustCompile(`(?i)\brescind\w*\b`),
	regexp.MustCompile(`(?i)\brevert\w*\b`),
	regexp.MustCompile(`(?i)\bdeprecat\w+\b`),
}

// proposalMarkers demote update-relative vocabulary (P4). They never veto a
// correction marker, which is evaluated first.
var correctsGateProposalMarkers = []*regexp.Regexp{
	regexp.MustCompile(`(?i)\bpropos\w+\b`),
	regexp.MustCompile(`(?i)\brecommend\w*\b`),
	regexp.MustCompile(`(?i)\bsuggest\w*\b`),
	regexp.MustCompile(`(?i)\bconsider\w*\b`),
	regexp.MustCompile(`(?i)\bplan(?:ned|ning)\b`),
	regexp.MustCompile(`(?i)\bif approved\b`),
	regexp.MustCompile(`(?i)\bpending\b`),
	regexp.MustCompile(`(?i)\bwaiting on\b`),
	regexp.MustCompile(`(?i)\bawaiting\b`),
	regexp.MustCompile(`(?i)\brequest\w*\b`),
	regexp.MustCompile(`(?i)\bdraft\w*\b`),
}

// updateMarkers assert an update relative to prior content. "set to N" and
// "raised to N" are deliberately ABSENT (bare change-reports); so are the
// nouns "change"/"update" ("change request", "the update is pending") and
// "moving…to" (proposals) — only conjugated revision verbs and explicit
// current-state assertions qualify.
var correctsGateUpdateMarkers = []*regexp.Regexp{
	regexp.MustCompile(`(?i)\bfix(?:ed|es|ing)\b`),
	regexp.MustCompile(`(?i)\bupdated\b`),
	regexp.MustCompile(`(?i)\brevis(?:ed|ion)\b`),
	regexp.MustCompile(`(?i)\bamend(?:ed|ment)\b`),
	regexp.MustCompile(`(?i)\bwas\b[^.]{0,60}\bnow\b`),
	regexp.MustCompile(`(?i)\bwere\b[^.]{0,60}\bnow\b`),
	regexp.MustCompile(`(?i)\bnow\b[^.]{0,60}\b(?:is|are|became|set)\b`),
	regexp.MustCompile(`(?i)\bis now\b`),
	regexp.MustCompile(`(?i)\bare now\b`),
	regexp.MustCompile(`(?i)\bcurrently\b`),
	regexp.MustCompile(`(?i)\bas of\b`),
	regexp.MustCompile(`(?i)\bmoved\b[^.;]{0,60}\bto\b`),
	regexp.MustCompile(`(?i)\bbump(?:ed|ing)\b[^.;]{0,60}\bto\b`),
	regexp.MustCompile(`(?i)\brais(?:e|ed|ing)\b[^.;]{0,60}\bfrom\b`),
	regexp.MustCompile(`(?i)\bincreas\w+\b[^.;]{0,60}\bfrom\b`),
	regexp.MustCompile(`(?i)\breduc\w+\b[^.;]{0,60}\bfrom\b`),
	regexp.MustCompile(`(?i)\blower\w+\b[^.;]{0,60}\bfrom\b`),
	regexp.MustCompile(`(?i)\bcut\b[^.;]{0,30}\bfrom\b`),
}

// EvaluateCorrectsGate applies the declared-supersession contract to one
// authored `corrects` candidate, using only the source record's text. The
// verdict is deterministic and total. Non-`corrects` kinds never reach this
// function (P6 — callers hold that contract).
func EvaluateCorrectsGate(sourceText string) (accepted bool, reason CorrectsGateReason) {
	text := sourceText
	if strings.TrimSpace(text) == "" {
		return false, CorrectsGateRejectedEmptySource
	}
	for _, marker := range correctsGateCorrectionMarkers {
		if marker.MatchString(text) {
			return true, CorrectsGateAcceptedDeclaredCorrection
		}
	}
	for _, marker := range correctsGateProposalMarkers {
		if marker.MatchString(text) {
			return false, CorrectsGateRejectedProposalOrPlan
		}
	}
	for _, marker := range correctsGateUpdateMarkers {
		if marker.MatchString(text) {
			return true, CorrectsGateAcceptedDeclaredUpdate
		}
	}
	return false, CorrectsGateRejectedUndeclared
}
