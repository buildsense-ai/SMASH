package knowledge

import (
	"testing"
)

// spec-built resolver helpers
func resolverWith(specs map[string]ResolvedSourceSpec) *InMemoryManifestResolver {
	return &InMemoryManifestResolver{ByID: specs}
}

func read(id, lineage string) ResolvedSourceSpec {
	return ResolvedSourceSpec{Status: SourceReadOK, Lineage: lineage, Anchor: Anchor{Kind: AnchorKindSessionQuery, ID: id}}
}

// 1. An emitted token that is not a canonical id and not a mapped alias
// stays an unresolved typed gap — never silently promoted or counted.
func TestValidateDeliveryUnknownAliasUnresolved(t *testing.T) {
	r := resolverWith(map[string]ResolvedSourceSpec{
		"A": read("A", "orig-a"),
	})
	rep := ValidateDelivery("supported", []string{"ake-dfdb25be8c1c99ed3f63f2ff", "E3", "A"}, nil, r, []string{"A"}, false)
	if len(rep.Unresolved) != 2 {
		t.Fatalf("unresolved = %v, want the ake- id and E3", rep.Unresolved)
	}
	for _, u := range rep.Unresolved {
		if u != "ake-dfdb25be8c1c99ed3f63f2ff" && u != "E3" {
			t.Fatalf("unexpected unresolved %q", u)
		}
	}
	if rep.IndependentWitnesses != 1 || len(rep.Invalid) != 0 {
		t.Fatalf("witnesses=%d invalid=%v", rep.IndependentWitnesses, rep.Invalid)
	}
	if len(rep.Citations) != 3 || rep.Citations[0].Resolved || !rep.Citations[2].Resolved {
		t.Fatalf("citation classification wrong: %+v", rep.Citations)
	}
}

// 2. Non-readable store statuses resolve to Resolved=false and map to the
// typed abstention reasons — the current-pin guard, not name matching.
func TestValidateDeliveryDeletedDriftInaccessible(t *testing.T) {
	specs := map[string]ResolvedSourceSpec{
		"DEL": {Status: SourceReadMissing, Lineage: "orig-del"},
		"WD":  {Status: SourceReadRevoked, Lineage: "orig-wd"},
		"DR":  {Status: SourceReadStale, Lineage: "orig-dr"},
		"NA":  {Status: SourceReadUnsupported, Lineage: "orig-na"},
	}
	r := resolverWith(specs)
	rep := ValidateDelivery("abstention", []string{"DEL", "WD", "DR", "NA"}, nil, r, nil, false)
	if len(rep.Unresolved) != 4 {
		t.Fatalf("unresolved = %v", rep.Unresolved)
	}
	if rep.IndependentWitnesses != 0 {
		t.Fatalf("non-readable citations counted as witnesses: %d", rep.IndependentWitnesses)
	}
	// Reason mapping is the store-status → typed-gap contract.
	for st, want := range map[SourceReadStatus]DeliveryAbstentionReason{
		SourceReadMissing:     AbstainSourceMissing,
		SourceReadRevoked:     AbstainSourceWithdrawn,
		SourceReadStale:       AbstainRevisionDrift,
		SourceReadUnsupported: AbstainInaccessible,
	} {
		if got := DeliveryReasonForStatus(st); got != want {
			t.Fatalf("status %s mapped to %s, want %s", st, got, want)
		}
	}
}

// 3. Citing a source AND its restatement (same original lineage) is ONE
// witness — a measurement, never a failure. The citation list keeps both
// identities.
func TestValidateDeliveryDuplicateOriginalOneWitness(t *testing.T) {
	r := resolverWith(map[string]ResolvedSourceSpec{
		"RAW":   read("RAW", "one-observation"),
		"ECHO1": read("ECHO1", "one-observation"),
		"ECHO2": read("ECHO2", "one-observation"),
	})
	rep := ValidateDelivery("supported", []string{"RAW", "ECHO1", "ECHO2"}, nil, r, []string{"RAW"}, false)
	if rep.IndependentWitnesses != 1 {
		t.Fatalf("witnesses=%d, want 1 (dedup by lineage, not per id)", rep.IndependentWitnesses)
	}
	if len(rep.Invalid) != 0 {
		t.Fatalf("sharing lineage must never fail: %v", rep.Invalid)
	}
	if len(rep.Citations) != 3 {
		t.Fatalf("citations rewritten: %+v", rep.Citations)
	}
	// Distinct originals are distinct witnesses.
	rep2 := ValidateDelivery("supported", []string{"RAW", "OTHER"}, nil, resolverWith(map[string]ResolvedSourceSpec{
		"RAW":   read("RAW", "obs-1"),
		"OTHER": read("OTHER", "obs-2"),
	}), nil, false)
	if rep2.IndependentWitnesses != 2 {
		t.Fatalf("witnesses=%d, want 2", rep2.IndependentWitnesses)
	}
}

// Sources with no declared parent are independent originals themselves.
func TestValidateDeliveryUndeclaredLineageKeepsDistinctOriginals(t *testing.T) {
	r := resolverWith(map[string]ResolvedSourceSpec{
		"RAW-A": read("RAW-A", ""),
		"RAW-B": read("RAW-B", ""),
	})
	rep := ValidateDelivery("supported", []string{"RAW-A", "RAW-B", "RAW-A"}, nil, r, nil, false)
	if rep.IndependentWitnesses != 2 {
		t.Fatalf("witnesses=%d, want two distinct originals without declared lineage", rep.IndependentWitnesses)
	}
	if len(rep.Citations) != 3 {
		t.Fatal("citation list must be preserved")
	}
}

// 4. A strict abstention without a typed reason is an explanation failure —
// but only when the delivered context actually carried a gap.
func TestValidateDeliveryTypedAbstentionRequired(t *testing.T) {
	r := resolverWith(map[string]ResolvedSourceSpec{"A": read("A", "orig-a")})
	// Gap context + bare abstention → invalid.
	rep := ValidateDelivery("abstention", nil, nil, r, nil, true)
	if len(rep.Invalid) != 1 || rep.Invalid[0] != "abstention_without_reason" {
		t.Fatalf("invalid = %v", rep.Invalid)
	}
	// Gap context + typed reason → clean.
	ok := &DeliveryAbstention{Reason: AbstainSourceMissing, EvidenceNeeded: "the body", AffectedSources: []string{"A"}}
	rep = ValidateDelivery("abstention", nil, ok, r, nil, true)
	if len(rep.Invalid) != 0 {
		t.Fatalf("typed abstention rejected: %v", rep.Invalid)
	}
	// No gap in context: the reason obligation does not apply.
	rep = ValidateDelivery("abstention", nil, nil, r, nil, false)
	if len(rep.Invalid) != 0 {
		t.Fatalf("no-gap abstention wrongly failed: %v", rep.Invalid)
	}
	// An invalid reason string is rejected.
	bad := &DeliveryAbstention{Reason: DeliveryAbstentionReason("made_up")}
	rep = ValidateDelivery("abstention", nil, bad, r, nil, true)
	if len(rep.Invalid) != 1 {
		t.Fatalf("invalid reason accepted: %v", rep.Invalid)
	}
}

// 5. Required canonical sources must resolve — an explicit requirement the
// delivered citations did not satisfy is a typed contract failure.
func TestValidateDeliveryRequiredSourcesAndBudgetBounds(t *testing.T) {
	r := resolverWith(map[string]ResolvedSourceSpec{
		"P1": read("P1", "part-1"),
		"P2": {Status: SourceReadMissing, Lineage: "part-2"}, // page budget cut it
	})
	rep := ValidateDelivery("supported", []string{"P1"}, nil, r, []string{"P1", "P2"}, false)
	found := false
	for _, inv := range rep.Invalid {
		if inv == "missing_required_provenance:P2" {
			found = true
		}
	}
	if !found {
		t.Fatalf("missing required provenance not reported: %v", rep.Invalid)
	}
	// Satisfied requirement + bounded coverage is clean.
	rep = ValidateDelivery("supported", []string{"P1"}, nil, r, []string{"P1"}, false)
	if len(rep.Invalid) != 0 {
		t.Fatalf("clean delivery failed: %v", rep.Invalid)
	}
}
