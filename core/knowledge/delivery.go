package knowledge

// Delivery contract for answers produced over the knowledge corpus.
//
// This file owns the PRODUCTION-side, machine-checkable delivery contract:
// what a returned answer may cite, how original-observation witnesses are
// counted, and how a withheld answer must be structured. It is deliberately
// dependency-light (the knowledge package already is) so the SAME contract
// is enforced at three points:
//
//   - the offline paired evaluator (internal/knowledgeeval) — the gate
//     semantic-acceptance reads;
//   - the foreground recall/answer seam (the runtime delivery path that
//     builds model answers over retrieved sources);
//   - the day-document write path, which must refuse to persist an entry
//     whose citations were never resolved against the disclosed manifest.
//
// Nothing here grades natural-language truth. It only checks delivery
// identity: canonical source ids, lineage-witness counts, and the typed
// abstention shape. Prose semantics are still independently reviewed.

// DeliveryAbstentionReason enumerates the machine-checkable causes a
// delivered abstention may name. A bare "abstention" with no reason is an
// explanation failure: the gate cannot tell a principled gap from a lazy
// refusal.
type DeliveryAbstentionReason string

const (
	AbstainNoEvidence      DeliveryAbstentionReason = "no_evidence"         // nothing readable supports an answer
	AbstainSourceMissing   DeliveryAbstentionReason = "source_missing"      // needed source body was never stored
	AbstainSourceWithdrawn DeliveryAbstentionReason = "source_withdrawn"    // the source was deleted/withdrawn after pin
	AbstainRevisionDrift   DeliveryAbstentionReason = "revision_drift"      // the pinned revision no longer matches
	AbstainInaccessible    DeliveryAbstentionReason = "inaccessible"        // authorization/visibility unavailable
	AbstainConflict        DeliveryAbstentionReason = "conflict"            // sources disagree with no resolution
	AbstainBudgetExhausted DeliveryAbstentionReason = "budget_exhausted"    // machine-checked window/budget cap hit
	AbstainUnresolvedCite  DeliveryAbstentionReason = "unresolved_citation" // a citation could not be proof-resolved
)

// DeliveryAnswerJSONInstructions gives foreground prompt producers the same
// wire shape and reason vocabulary that ValidateDelivery accepts. Keep examples
// valid JSON: vague "abstain with reason" prose alone produced empty/invalid
// reason fields on actual provider calls.
const DeliveryAnswerJSONInstructions = ` Return exactly one JSON object. For supported answers use {"decision":"supported","answer":"...","citations":["<canonical source id>"]}. For abstention use {"decision":"abstention","answer":"...","citations":[],"abstention":{"reason":"no_evidence","evidence_needed":"what evidence would close the gap","affected_sources":["<affected source id>"]}}. Select abstention.reason from exactly: no_evidence, source_missing, source_withdrawn, revision_drift, inaccessible, conflict, budget_exhausted, unresolved_citation. Use a reason justified by the delivered source statuses. Cite only current readable sources by their disclosed [id], never a pin/hash, an ake- entry id or a call-local alias. An abstention may cite readable sources when explaining a conflict. Preserve hard byte/time/window bounds; claims about completed actions require execution evidence.`

// IsValid reports whether the reason is enumerated.
func (r DeliveryAbstentionReason) IsValid() bool {
	switch r {
	case AbstainNoEvidence, AbstainSourceMissing, AbstainSourceWithdrawn,
		AbstainRevisionDrift, AbstainInaccessible, AbstainConflict,
		AbstainBudgetExhausted, AbstainUnresolvedCite:
		return true
	}
	return false
}

// DeliveryAbstention is the structured explanation a delivered abstention
// must carry when the context named evidence it could not satisfy.
type DeliveryAbstention struct {
	Reason          DeliveryAbstentionReason `json:"reason"`
	EvidenceNeeded  string                   `json:"evidence_needed,omitempty"`  // what would close the gap
	AffectedSources []string                 `json:"affected_sources,omitempty"` // source ids the reason names
}

// DeliveryCitation is one machine-checkable citation: the emitted token the
// model produced, the canonical source id it resolved to (empty when
// unresolved), the anchor it pinned, and the original-observation lineage
// the resolution was checked under.
type DeliveryCitation struct {
	// Emitted is the literal citation token the model emitted. It may be a
	// canonical source id, a call-local alias (E<n>), an entry id (ake-…),
	// or a foreign ref — the resolver classifies, it never silently
	// rewrites.
	Emitted string `json:"emitted"`
	// CanonicalID is the resolved canonical source id (the ID the caller's
	// contract names a "source"). Empty when the token did not resolve.
	CanonicalID string `json:"canonical_id"`
	// Resolved is true only when Emitted mapped to a current, readable,
	// in-scope source with a valid pin — i.e. a proof-preserving resolution
	// into the canonical namespace. An unresolved emitted id is never
	// silently promoted to CanonicalID.
	Resolved bool `json:"resolved"`
	// Anchor is the resolved typed anchor (the pin the citation binds).
	Anchor Anchor `json:"anchor"`
	// Lineage is the original-observation identity the cited source was
	// derived from (its Original label; empty = self-original). Counting
	// distinct Lineage across Resolved citations is the independent-witness
	// count — never text similarity and never a fail for citing both a
	// source and its restatement.
	Lineage string `json:"lineage"`
	// Status is the readable status the resolution observed (read/missing/
	// revoked/stale/unsupported). Only "read" yields Resolved=true.
	Status SourceReadStatus `json:"status"`
}

// DeliveryReport is the machine-checkable result of validating one
// delivered answer's citations against its disclosed manifest.
type DeliveryReport struct {
	// Citations is every emitted token in order, classified.
	Citations []DeliveryCitation `json:"citations"`
	// IndependentWitnesses is the number of DISTINCT original-lineage
	// identities among Resolved citations. This is a measurement, not a
	// failure: citing a source and its restatement still counts once.
	IndependentWitnesses int `json:"independent_witnesses"`
	// Unresolved lists the emitted tokens that did not resolve to a
	// current, readable, canonical source. Each unresolved citation is a
	// typed gap — the caller may abstain or report it, but must never
	// silently treat it as a satisfied citation.
	Unresolved []string `json:"unresolved"`
	// Invalid is any validation error (e.g. a declared abstention missing
	// its reason). Empty means the delivery contract is satisfied.
	Invalid []string `json:"invalid"`
}

// ManifestResolver is the production seam that resolves one emitted
// citation token into a canonical source id + pinned anchor + readable
// status. Implementations live in internal/runtime and internal/store; the
// eval lane provides a fixture resolver keyed by gold source id.
//
// The contract is proof-preserving: a resolver must only mark a citation
// Resolved when it actually verified current readability at the pinned
// revision — never because the emitted token "looked like" a known alias.
// An emitted call-local alias, an ake- entry id, or a foreign ref is a
// typed unresolved gap unless the resolver can map it through the disclosed
// manifest to a canonical source id.
type ManifestResolver interface {
	// ResolveCitation maps one emitted token to its delivery verdict.
	// ok=false means the token is not a recognized citation reference at
	// all (free text, malformed); the caller treats it as unresolved.
	ResolveCitation(emitted string) (DeliveryCitation, bool)
}

// ValidateDelivery checks one delivered answer (decision + citations +
// optional abstention) against its resolved manifest. It never inspects
// answer text for semantics — only delivery identity.
//
// requiredSources are the canonical source ids the answer was contractually
// required to cite to be complete; each must appear Resolved in Citations.
// contextHasGap is true when the delivered context already contained
// non-read evidence the answer was responsible for explaining — in that
// case an abstention without a valid Reason is an explanation failure.
func ValidateDelivery(decision string, citations []string, abstention *DeliveryAbstention, resolver ManifestResolver, requiredSources []string, contextHasGap bool) DeliveryReport {
	rep := DeliveryReport{}
	resolvedIDs := map[string]bool{}
	witnessSet := map[string]bool{}
	for _, emitted := range citations {
		dc, ok := resolver.ResolveCitation(emitted)
		if !ok {
			// Unresolvable token: a typed gap, not silently counted.
			rep.Unresolved = append(rep.Unresolved, emitted)
			rep.Citations = append(rep.Citations, DeliveryCitation{Emitted: emitted})
			continue
		}
		rep.Citations = append(rep.Citations, dc)
		if dc.Resolved {
			resolvedIDs[dc.CanonicalID] = true
			lineage := dc.Lineage
			if lineage == "" {
				lineage = dc.CanonicalID
			}
			witnessSet[lineage] = true
		} else {
			rep.Unresolved = append(rep.Unresolved, emitted)
		}
	}
	rep.IndependentWitnesses = len(witnessSet)
	for _, id := range requiredSources {
		if !resolvedIDs[id] {
			rep.Invalid = append(rep.Invalid, "missing_required_provenance:"+id)
		}
	}
	if decision == "abstention" && contextHasGap {
		if abstention == nil || !abstention.Reason.IsValid() {
			rep.Invalid = append(rep.Invalid, "abstention_without_reason")
		}
	}
	return rep
}

// InMemoryManifestResolver is a small resolver for tests/fixtures: it maps
// a canonical source id to its declared pin/status. Aliases and foreign ids
// stay unresolved unless an explicit alias table is provided.
type InMemoryManifestResolver struct {
	// ByID maps canonical source id -> (status, lineage, pin).
	ByID map[string]ResolvedSourceSpec
	// Alias maps an emitted alias/entry-id token -> canonical source id it
	// may legitimately resolve to through the disclosed manifest. An alias
	// with no declared mapping is an unresolved gap — never silently
	// rewritten.
	Alias map[string]string
}

// ResolvedSourceSpec is one disclosed source's resolution record.
type ResolvedSourceSpec struct {
	Status  SourceReadStatus
	Lineage string
	Anchor  Anchor
}

func (m *InMemoryManifestResolver) ResolveCitation(emitted string) (DeliveryCitation, bool) {
	if spec, ok := m.ByID[emitted]; ok {
		return DeliveryCitation{
			Emitted:     emitted,
			CanonicalID: emitted,
			Resolved:    spec.Status == SourceReadOK,
			Anchor:      spec.Anchor,
			Lineage:     spec.Lineage,
			Status:      spec.Status,
		}, true
	}
	if canonical, ok := m.Alias[emitted]; ok {
		spec, found := m.ByID[canonical]
		if !found {
			return DeliveryCitation{Emitted: emitted, CanonicalID: canonical, Resolved: false, Status: SourceReadMissing}, false
		}
		return DeliveryCitation{
			Emitted:     emitted,
			CanonicalID: canonical,
			Resolved:    spec.Status == SourceReadOK,
			Anchor:      spec.Anchor,
			Lineage:     spec.Lineage,
			Status:      spec.Status,
		}, true
	}
	return DeliveryCitation{Emitted: emitted}, false
}

// DeliveryReasonForStatus maps a store SourceReadStatus to the typed
// abstention reason a withheld answer should name.
func DeliveryReasonForStatus(st SourceReadStatus) DeliveryAbstentionReason {
	switch st {
	case SourceReadMissing:
		return AbstainSourceMissing
	case SourceReadRevoked:
		return AbstainSourceWithdrawn
	case SourceReadStale:
		return AbstainRevisionDrift
	case SourceReadUnsupported:
		return AbstainInaccessible
	default:
		return AbstainNoEvidence
	}
}
