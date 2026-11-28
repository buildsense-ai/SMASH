package knowledge

// ValidateSessionID applies the exact canonical-session-namespace contract that
// anchor validation enforces. Producers call it BEFORE a row becomes an anchor:
// a turn whose session id is not a canonical namespace (for example XiaoBa's
// `catscompany:lifecycle-autosave`) can be ingested, but it can never be a node
// source, so admitting it to a learning basis buys a paid attempt that is
// certain to fail validation late.
//
// One definition, two callers: the validator and the producer filter share this
// function, so a producer can never drift from the rule (and never has to
// re-implement a "looks namespaced" heuristic).
func ValidateSessionID(value string) error {
	return checkSessionID(value, MaxSessionIDChars, "session_id")
}

// CanonicalSessionID reports whether the value satisfies that contract. It is
// the boolean form for row-level filtering; it never loosens the validator.
func CanonicalSessionID(value string) bool {
	return ValidateSessionID(value) == nil
}
