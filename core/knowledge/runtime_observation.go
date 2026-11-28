package knowledge

// SyntheticRuntimeObservationSources is the closed set of producer-declared
// runtime observation sources whose user text is injected by the runtime rather
// than typed by a human.
//
// Membership is deliberate and narrow: an unknown (but well-formed) source
// stays on the organic path so a producer cannot delete evidence by inventing a
// label, and adding a genuinely synthetic source is a one-line policy change
// once it is audited. subagent_result_batch is XiaoBa's background-subagent
// backflow marker (production: thousands of injected turns in one group stream,
// most of them paired with a literal no-op acknowledgement).
//
// One definition, two lanes: the learning lane and the projection lane both
// consult this set, so a synthetic row can never reach a paid model through one
// lane while being skipped by the other.
var SyntheticRuntimeObservationSources = map[string]bool{
	"subagent_result_batch": true,
}

// IsSyntheticRuntimeObservationSource reports whether a producer-declared
// observation source is the injected kind. Empty and unknown labels are organic.
func IsSyntheticRuntimeObservationSource(source string) bool {
	if source == "" {
		return false
	}
	return SyntheticRuntimeObservationSources[source]
}
