package knowledge

import (
	"net/url"
	"regexp"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

var (
	documentIDPattern         = regexp.MustCompile(`^akd-[0-9a-f]{24}$`)
	revisionPattern           = regexp.MustCompile(`^akr-[0-9a-f]{64}$`)
	entryIDPattern            = regexp.MustCompile(`^ake-[0-9a-f]{24}$`)
	aliasPattern              = regexp.MustCompile(`^E[1-9][0-9]{0,7}$`)
	contentHashRegex          = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
	projectionRefRegex        = regexp.MustCompile(`^ref_[0-9a-f]{64}$`)
	projectionDigestRegex     = regexp.MustCompile(`^[0-9a-f]{64}$`)
	projectionOutputNodeRegex = regexp.MustCompile(`^output-[0-9a-f]{64}$`)
)

// isOpaqueIDChar admits [A-Za-z0-9_-] only. This mechanically rejects the
// known foreign ref shapes — branch refs and stream#line coordinates carry
// ':' / '#' / '.' separators, so they cannot pass as node IDs (P0-02).
func isOpaqueIDChar(r rune) bool {
	switch {
	case r >= '0' && r <= '9', r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z':
		return true
	case r == '_' || r == '-':
		return true
	}
	return false
}

// checkSessionID validates a session_id. Plain opaque IDs pass unchanged.
// Canonical namespaced session keys (the real stored identity domain —
// e.g. cc_group:grp_…, cc_user:…, session:v2:<src>:<kind>:<id>,
// group:/user: for feishu) are admitted ONLY when the whole value matches a
// known namespace prefix followed by a non-empty opaque suffix. Everything
// else carrying ':' is rejected, which keeps branch refs (refs/heads/x),
// stream#line coordinates, paths, URLs and arbitrary selectors out of the
// session-id domain while letting the real production namespaces through.
func checkSessionID(value string, maxChars int, label string) error {
	if value == "" {
		return Invalidf("%s is required", label)
	}
	if utf8.RuneCountInString(value) > maxChars {
		return Invalidf("%s exceeds %d chars", label, maxChars)
	}
	// Fast path: a pure opaque id is always fine.
	if !strings.Contains(value, ":") {
		return checkOpaqueID(value, maxChars, label)
	}
	// Namespaced path: must be exactly one canonical prefix + opaque suffix.
	// session:v2 carries structured parts (also ':'-separated); handle it
	// first because its prefix itself contains colons.
	if strings.HasPrefix(value, "session:v2:") {
		rest := strings.TrimPrefix(value, "session:v2:")
		parts := strings.Split(rest, ":")
		// <src>:<kind>:<id>[:agent:<agentid>] — src/kind/id non-empty; extra
		// parts only allowed as the literal "agent" + one agent id.
		if len(parts) < 3 || parts[0] == "" || parts[1] == "" || parts[2] == "" {
			return Invalidf("%s %q is not a canonical session:v2 id", label, value)
		}
		if len(parts) > 3 {
			if len(parts) != 5 || parts[3] != "agent" || parts[4] == "" {
				return Invalidf("%s %q has non-canonical session:v2 trailing parts (expected :agent:<id>)", label, value)
			}
		}
		// Topic and agent ids use the producer's URL-encoded component
		// representation. Preserve it exactly: decoded delimiters never become
		// structural parts or a different source identity. Protocol source/kind
		// and the literal agent separator remain opaque.
		for i, p := range parts {
			if p == "" {
				return Invalidf("%s %q has an empty session:v2 part at %d", label, value, i)
			}
			if (i == 2 || i == 4) && validEncodedSessionIDPart(p) {
				continue
			}
			for _, r := range p {
				if !isOpaqueIDChar(r) {
					return Invalidf("%s %q has disallowed character %q in session:v2 part %d", label, value, string(r), i)
				}
			}
		}
		return nil
	}
	// Single-colon namespaces: prefix + opaque suffix, no further ':' inside
	// the suffix (a suffix containing ':' is a foreign selector, not an id).
	for _, prefix := range []string{"cc_group:", "cc_user:", "group:", "user:"} {
		if strings.HasPrefix(value, prefix) {
			suffix := strings.TrimPrefix(value, prefix)
			if suffix == "" || strings.Contains(suffix, ":") {
				return Invalidf("%s %q is not a canonical %s id", label, value, strings.TrimSuffix(prefix, ":"))
			}
			for i, r := range suffix {
				if !isOpaqueIDChar(r) {
					return Invalidf("%s %q has disallowed character %q at %d", label, value, string(r), i)
				}
			}
			return nil
		}
	}
	// Any other ':'-bearing value is not a session id.
	return Invalidf("%s %q carries ':' but is not a canonical session namespace (cc_group/cc_user/group/user/session:v2); branch refs, paths, URLs and arbitrary selectors are not valid session ids", label, value)
}

// validEncodedSessionIDPart admits encoded identity components without
// accepting malformed escapes, non-text bytes, controls or path selectors.
// It validates a copy; the stored anchor always retains the original bytes.
func validEncodedSessionIDPart(value string) bool {
	if !strings.Contains(value, "%") {
		return false
	}
	decoded, err := url.PathUnescape(value)
	if err != nil || !utf8.ValidString(decoded) || decoded == "." || decoded == ".." || strings.ContainsAny(decoded, "/\\") {
		return false
	}
	for _, r := range decoded {
		if !unicode.IsPrint(r) || unicode.IsSpace(r) {
			return false
		}
	}
	for i := 0; i < len(value); {
		if value[i] == '%' {
			// PathUnescape above already proved the complete hex triplet.
			i += 3
			continue
		}
		if !isOpaqueIDChar(rune(value[i])) {
			return false
		}
		i++
	}
	return true
}

func checkOpaqueID(value string, maxChars int, label string) error {
	if value == "" {
		return Invalidf("%s is required", label)
	}
	if utf8.RuneCountInString(value) > maxChars {
		return Invalidf("%s exceeds %d chars", label, maxChars)
	}
	for i, r := range value {
		if !isOpaqueIDChar(r) {
			return Invalidf("%s has disallowed character %q at %d (branch refs, ':', '#', whitespace are not valid identity strings)", label, string(r), i)
		}
	}
	return nil
}

func checkOptionalOpaqueID(value string, maxChars int, label string) error {
	if value == "" {
		return nil
	}
	return checkOpaqueID(value, maxChars, label)
}

func checkNoControl(s string, label string) error {
	for i, r := range s {
		if r == '\n' || r == '\r' || r == '\t' || (r < 0x20 && r >= 0) || r == 0x7f {
			return Invalidf("%s contains a control character at %d", label, i)
		}
	}
	return nil
}

func checkUTF8(s string, label string) error {
	if !utf8.ValidString(s) {
		return Invalidf("%s is not valid UTF-8", label)
	}
	return nil
}

// ValidateScope checks the shape of the server-derived ownership triple.
// Scope-to-subject binding is revalidated by the store inside its
// transaction; this package only enforces the wire shape.
func ValidateScope(s Scope) error {
	if err := checkOpaqueID(s.PrincipalID, MaxPrincipalIDChars, "scope.principal_id"); err != nil {
		return err
	}
	if err := checkOpaqueID(s.AgentSubjectID, MaxAgentSubjectIDChars, "scope.agent_subject_id"); err != nil {
		return err
	}
	if err := checkOpaqueID(s.MemoryScopeID, MaxMemoryScopeIDChars, "scope.memory_scope_id"); err != nil {
		return err
	}
	return nil
}

// ValidateDayKey checks scope, strict civil date, and explicit IANA
// timezone ("Local" and empty are rejected).
func ValidateDayKey(dk DayKey) error {
	if err := ValidateScope(dk.Scope); err != nil {
		return err
	}
	if err := ValidateDate(dk.Date); err != nil {
		return err
	}
	if dk.Timezone == "" || dk.Timezone == "Local" {
		return Invalidf("day key timezone must be an explicit IANA name, got %q", dk.Timezone)
	}
	if _, err := time.LoadLocation(dk.Timezone); err != nil {
		return Invalidf("day key timezone %q is not a known IANA name", dk.Timezone)
	}
	return nil
}

// ValidateAnchor enforces the typed identity domains. Cross-field rules
// keep the domains disjoint: stream coordinates only on stream anchors,
// document/entry/revision only on knowledge_entry anchors.
func ValidateAnchor(a Anchor) error {
	if !a.Kind.IsValid() {
		return Invalidf("anchor kind %q is not a known identity domain", string(a.Kind))
	}
	if a.ByteOffset < 0 || a.ByteLength < 0 {
		return Invalidf("anchor %s: negative byte coordinates", a.Kind)
	}
	if a.Kind != AnchorKindSkillProgram && a.Kind != AnchorKindSkillNode && a.SkillVersionID != "" {
		return Invalidf("only skill anchors may carry skill_version_id")
	}
	if a.Kind != AnchorKindSourceMemoryProjectionNode && a.SourceProjectionRef != "" {
		return Invalidf("only source memory projection node anchors may carry source_projection_ref")
	}
	switch a.Kind {
	case AnchorKindSkillProgram, AnchorKindSkillNode:
		if err := checkOpaqueID(a.SkillVersionID, MaxOpaqueIDChars, "anchor.skill_version_id"); err != nil {
			return err
		}
		if err := checkOpaqueID(a.ID, MaxOpaqueIDChars, "anchor.id"); err != nil {
			return err
		}
		if a.Kind == AnchorKindSkillProgram && a.ID != a.SkillVersionID {
			return Invalidf("skill_program id must equal skill_version_id")
		}
		if a.SessionID != "" || a.SessionType != "" || a.DocumentID != "" || a.StreamID != "" || a.ByteOffset != 0 || a.ByteLength != 0 {
			return Invalidf("skill anchor must not carry session/document/stream coordinates")
		}
		if err := checkOptionalOpaqueID(a.Revision, MaxRevisionChars, "anchor.revision"); err != nil {
			return err
		}
	case AnchorKindSessionQuery, AnchorKindSessionResult:
		if err := checkSessionID(a.SessionID, MaxSessionIDChars, "anchor.session_id"); err != nil {
			return err
		}
		if err := checkOptionalOpaqueID(a.SessionType, MaxSessionTypeChars, "anchor.session_type"); err != nil {
			return err
		}
		if err := checkOpaqueID(a.StreamID, MaxStreamIDChars, "anchor.stream_id"); err != nil {
			return err
		}
		if err := checkOptionalOpaqueID(a.Revision, MaxRevisionChars, "anchor.revision"); err != nil {
			return err
		}
		if a.DocumentID != "" {
			return Invalidf("anchor %s must not carry document_id (domain separation)", a.Kind)
		}
		if a.Kind == AnchorKindSessionResult && a.ByteLength == 0 {
			return Invalidf("anchor session_result with byte_length 0 is an unresolved result ref; content that was never readable must stay a coverage gap")
		}
	case AnchorKindGraphNode, AnchorKindLearningNode:
		if err := checkSessionID(a.SessionID, MaxSessionIDChars, "anchor.session_id"); err != nil {
			return err
		}
		if err := checkOpaqueID(a.ID, MaxOpaqueIDChars, "anchor.id"); err != nil {
			return err
		}
		if err := checkOptionalOpaqueID(a.Revision, MaxRevisionChars, "anchor.revision"); err != nil {
			return err
		}
		if a.StreamID != "" || a.ByteOffset != 0 || a.ByteLength != 0 || a.DocumentID != "" {
			return Invalidf("anchor %s must not carry stream coordinates or document_id (graph node IDs are a separate identity domain)", a.Kind)
		}
	case AnchorKindFeynmanKnowledge:
		if len(a.ID) != 36 || !strings.HasPrefix(a.ID, "fkn-") {
			return Invalidf("anchor fkn id %q must be an fkn- node id", a.ID)
		}
		for _, c := range a.ID[4:] {
			if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
				return Invalidf("anchor fkn id %q must use lowercase hex", a.ID)
			}
		}
		if err := checkOptionalOpaqueID(a.Revision, MaxRevisionChars, "anchor.revision"); err != nil {
			return err
		}
		if a.DocumentID != "" || a.SessionID != "" || a.SessionType != "" || a.StreamID != "" || a.ByteOffset != 0 || a.ByteLength != 0 {
			return Invalidf("anchor fkn must not carry document/session/stream coordinates")
		}
	case AnchorKindSourceMemoryProjectionNode:
		if err := checkOpaqueID(a.SourceProjectionRef, MaxOpaqueIDChars, "anchor.source_projection_ref"); err != nil || !projectionRefRegex.MatchString(a.SourceProjectionRef) {
			return Invalidf("source memory projection node requires an opaque projection ref")
		}
		if err := checkOpaqueID(a.ID, MaxOpaqueIDChars, "anchor.id"); err != nil || !projectionDigestRegex.MatchString(a.ID) && !projectionOutputNodeRegex.MatchString(a.ID) {
			return Invalidf("source memory projection node id must be a full lowercase sha256 or output- prefixed lowercase sha256")
		}
		if !projectionDigestRegex.MatchString(a.Revision) {
			return Invalidf("source memory projection node requires a full lowercase revision sha256")
		}
		if a.SessionID != "" || a.SessionType != "" || a.DocumentID != "" || a.StreamID != "" || a.ByteOffset != 0 || a.ByteLength != 0 || a.SkillVersionID != "" {
			return Invalidf("source memory projection node must not carry other domain coordinates")
		}
	case AnchorKindKnowledgeEntry:
		if !entryIDPattern.MatchString(a.ID) {
			return Invalidf("anchor knowledge_entry id %q must be an ake- entry id", a.ID)
		}
		if !documentIDPattern.MatchString(a.DocumentID) {
			return Invalidf("anchor knowledge_entry must carry the holding document id (akd-…), got %q", a.DocumentID)
		}
		// Revision is contextual, not shape-required: LOCAL endpoints (the
		// current document) must leave it empty — the holding document id is
		// derived independently of links, so the empty revision is the
		// canonical “current revision” marker and avoids a circular
		// revision hash. EXTERNAL endpoints must pin an akr- revision
		// (enforced by ValidateDocument, which knows the local document).
		if a.Revision != "" && !revisionPattern.MatchString(a.Revision) {
			return Invalidf("anchor knowledge_entry revision %q must be empty (local endpoint) or an akr- revision (pinned external endpoint)", a.Revision)
		}
		if a.SessionID != "" || a.SessionType != "" || a.StreamID != "" || a.ByteOffset != 0 || a.ByteLength != 0 {
			return Invalidf("anchor knowledge_entry must not carry session/stream coordinates (domain separation)")
		}
	}
	return nil
}

// ValidateEvidence checks one durable manifest item. It carries no provider
// payload by construction; use VerifyContextEvidence for the ephemeral text.
func ValidateEvidence(ev Evidence) error {
	if !aliasPattern.MatchString(ev.Alias) {
		return Invalidf("evidence alias %q must look like E<number> (call-local; never a node id)", ev.Alias)
	}
	if err := ValidateAnchor(ev.Anchor); err != nil {
		return err
	}
	if !ev.Role.IsValid() {
		return Invalidf("evidence role %q is not a known source role", string(ev.Role))
	}
	if !ev.Coverage.IsValid() {
		return Invalidf("evidence coverage %q is not a known disclosure coverage", string(ev.Coverage))
	}
	if ev.ServedAt.IsZero() {
		return Invalidf("evidence %s requires served_at", ev.Alias)
	}
	if utf8.RuneCountInString(ev.SourceMarker) > MaxSourceMarkerBytes {
		return Invalidf("evidence %s source_marker exceeds %d bytes", ev.Alias, MaxSourceMarkerBytes)
	}
	switch ev.Coverage {
	case DisclosureStructuralOnly:
		if ev.ContentHash != "" || ev.ByteOffset != 0 || ev.ByteLength != 0 {
			return Invalidf("evidence %s is structural_only: no content hash or byte window may be claimed (honest gap)", ev.Alias)
		}
	case DisclosurePartial:
		if !contentHashRegex.MatchString(ev.ContentHash) {
			return Invalidf("evidence %s is partial: requires a full sha256 content hash", ev.Alias)
		}
		if ev.ByteLength <= 0 {
			return Invalidf("evidence %s is partial: byte window must be positive", ev.Alias)
		}
	case DisclosureComplete:
		if !contentHashRegex.MatchString(ev.ContentHash) {
			return Invalidf("evidence %s is complete: requires a full sha256 content hash", ev.Alias)
		}
		if ev.ByteOffset != 0 || ev.ByteLength != 0 {
			return Invalidf("evidence %s is complete: byte window must be empty", ev.Alias)
		}
	}
	return nil
}

// ResolveAlias resolves a call-local E alias to its evidence record.
// The alias is valid only within this manifest; it is never a node ID.
func (m SourceManifest) ResolveAlias(alias string) (Evidence, bool) {
	for _, ev := range m.Items {
		if ev.Alias == alias {
			return ev, true
		}
	}
	return Evidence{}, false
}

// AliasFor finds the manifest alias of an anchor, if it was disclosed.
func (m SourceManifest) AliasFor(anchor Anchor) (string, bool) {
	for _, ev := range m.Items {
		if AnchorEqual(ev.Anchor, anchor) {
			return ev.Alias, true
		}
	}
	return "", false
}

// HasAnchor reports whether the anchor is in the disclosed (read) set.
func (m SourceManifest) HasAnchor(anchor Anchor) bool {
	_, ok := m.AliasFor(anchor)
	return ok
}

// ValidateManifest checks the durable read manifest.
func ValidateManifest(m SourceManifest) error {
	if m.ContractVersion != ManifestContractVersion {
		return Invalidf("manifest contract version %q must be %q", m.ContractVersion, ManifestContractVersion)
	}
	seen := make(map[string]struct{}, len(m.Items))
	for _, ev := range m.Items {
		if err := ValidateEvidence(ev); err != nil {
			return err
		}
		if _, dup := seen[ev.Alias]; dup {
			return Invalidf("manifest has duplicate alias %s", ev.Alias)
		}
		seen[ev.Alias] = struct{}{}
	}
	return nil
}

// ValidateEntry checks one stable entry. Source citation membership in the
// read set is enforced by ValidateDocument, which sees the manifest.
func ValidateEntry(e Entry) error {
	if !entryIDPattern.MatchString(e.ID) {
		return Invalidf("entry id %q must be a stable ake- id", e.ID)
	}
	if err := checkUTF8(e.Title, "entry title"); err != nil {
		return err
	}
	if strings.TrimSpace(e.Title) == "" {
		return Invalidf("entry %s title is required", e.ID)
	}
	if len(e.Title) > MaxTitleBytes {
		return Invalidf("entry %s title exceeds %d bytes", e.ID, MaxTitleBytes)
	}
	if err := checkUTF8(e.Text, "entry text"); err != nil {
		return err
	}
	if strings.TrimSpace(e.Text) == "" {
		return Invalidf("entry %s text is required (an empty day is expressed via coverage, not an empty entry)", e.ID)
	}
	if len(e.Text) > MaxEntryTextBytes {
		return Invalidf("entry %s text exceeds %d bytes", e.ID, MaxEntryTextBytes)
	}
	if len(e.Tags) > MaxTagCount {
		return Invalidf("entry %s has %d tags, limit %d", e.ID, len(e.Tags), MaxTagCount)
	}
	seenTags := make(map[string]struct{}, len(e.Tags))
	for _, tag := range e.Tags {
		if tag == "" || len(tag) > MaxTagBytes {
			return Invalidf("entry %s tag %q must be 1..%d bytes", e.ID, tag, MaxTagBytes)
		}
		if err := checkNoControl(tag, "entry tag"); err != nil {
			return err
		}
		if _, dup := seenTags[tag]; dup {
			return Invalidf("entry %s has duplicate tag %q", e.ID, tag)
		}
		seenTags[tag] = struct{}{}
	}
	if !e.Status.IsValid() {
		return Invalidf("entry %s status %q is not a known entry status", e.ID, string(e.Status))
	}
	switch e.Status {
	case EntryStatusSuperseded:
		if !entryIDPattern.MatchString(e.MergedInto) {
			return Invalidf("entry %s is superseded and must name its successor entry id", e.ID)
		}
		if e.MergedInto == e.ID {
			return Invalidf("entry %s cannot be superseded by itself", e.ID)
		}
	default:
		if e.MergedInto != "" {
			return Invalidf("entry %s with status %s must not carry merged_into", e.ID, e.Status)
		}
	}
	if len(e.SourceAnchors) > MaxEntrySources {
		return Invalidf("entry %s cites %d sources, limit %d", e.ID, len(e.SourceAnchors), MaxEntrySources)
	}
	seen := make(map[Anchor]struct{}, len(e.SourceAnchors))
	for _, a := range e.SourceAnchors {
		if err := ValidateAnchor(a); err != nil {
			return err
		}
		if AnchorEqual(a, Anchor{Kind: AnchorKindKnowledgeEntry, ID: e.ID}) ||
			(a.Kind == AnchorKindKnowledgeEntry && a.ID == e.ID) {
			return Invalidf("entry %s cites itself as a source", e.ID)
		}
		if _, dup := seen[a]; dup {
			return Invalidf("entry %s cites duplicate source anchor", e.ID)
		}
		seen[a] = struct{}{}
	}
	return nil
}

// ValidateLink checks one directed relation. Used-trace and read-set
// membership are enforced by ValidateDocument/ValidateWriteRequest, which
// see the manifest and used set.
func ValidateLink(l Link) error {
	if !l.Kind.IsValid() {
		return Invalidf("link kind %q is not a known relation", string(l.Kind))
	}
	if err := ValidateAnchor(l.Source); err != nil {
		return err
	}
	if err := ValidateAnchor(l.Target); err != nil {
		return err
	}
	if l.Kind == LinkKindRequires && (l.Source.Kind != AnchorKindKnowledgeEntry || l.Target.Kind != AnchorKindKnowledgeEntry || len(l.Supporting) == 0) {
		return Invalidf("requires links need entry endpoints and disclosed supporting evidence")
	}
	if AnchorEqual(l.Source, l.Target) {
		return Invalidf("link %s endpoints must differ", l.Kind)
	}
	if len(l.Supporting) > MaxSupportingAnchors {
		return Invalidf("link %s has %d supporting anchors, limit %d", l.Kind, len(l.Supporting), MaxSupportingAnchors)
	}
	seen := make(map[Anchor]struct{}, len(l.Supporting))
	for _, a := range l.Supporting {
		if err := ValidateAnchor(a); err != nil {
			return err
		}
		if _, dup := seen[a]; dup {
			return Invalidf("link %s has duplicate supporting anchor", l.Kind)
		}
		seen[a] = struct{}{}
	}
	id, err := DeriveLinkID(l)
	if err != nil {
		return err
	}
	if l.ID != "" && l.ID != id {
		return Invalidf("link id %q does not match content-derived id %q", l.ID, id)
	}
	return nil
}

// ValidateCoverage checks the frozen input watermarks and gaps.
func ValidateCoverage(c DayCoverage) error {
	for _, gap := range c.Gaps {
		if !gap.Kind.IsValid() {
			return Invalidf("coverage gap kind %q is not known", string(gap.Kind))
		}
		if len(gap.Detail) > MaxDetailBytes {
			return Invalidf("coverage gap detail exceeds %d bytes", MaxDetailBytes)
		}
		if gap.Anchor != nil {
			if err := ValidateAnchor(*gap.Anchor); err != nil {
				return err
			}
		}
	}
	return nil
}

// ValidateDocument checks one full document revision, including
// content-derived IDs, citation membership in the read set, used-edge
// traceability against the manifest, and internal entry resolution.
func ValidateDocument(d Document) error {
	if err := ValidateDayKey(d.DayKey); err != nil {
		return err
	}
	if d.ContractVersion != TypesContractVersion {
		return Invalidf("document contract version %q must be %q", d.ContractVersion, TypesContractVersion)
	}
	id, err := DeriveDocumentID(d.DayKey)
	if err != nil {
		return err
	}
	if d.ID != id {
		return Invalidf("document id %q does not match derived day document id %q", d.ID, id)
	}
	rev, err := DeriveRevision(d)
	if err != nil {
		return err
	}
	if d.Revision != rev {
		return Invalidf("document revision %q does not match derived revision %q", d.Revision, rev)
	}
	if d.PreviousRevision != "" {
		if !revisionPattern.MatchString(d.PreviousRevision) {
			return Invalidf("document previous_revision %q must be an akr- revision", d.PreviousRevision)
		}
		if d.PreviousRevision == d.Revision {
			return Invalidf("document previous_revision must differ from revision")
		}
	}
	if d.GeneratedAt.IsZero() {
		return Invalidf("document requires generated_at")
	}
	if d.GeneratedBy == "" || utf8.RuneCountInString(d.GeneratedBy) > MaxActorChars {
		return Invalidf("document generated_by must be an actor string of 1..%d chars", MaxActorChars)
	}
	if err := ValidateManifest(d.Manifest); err != nil {
		return err
	}
	if err := ValidateCoverage(d.Coverage); err != nil {
		return err
	}
	entryByID := make(map[string]Entry, len(d.Entries))
	seenEntries := make(map[string]struct{}, len(d.Entries))
	for _, ev := range d.Manifest.Items {
		if ev.Anchor.Kind == AnchorKindKnowledgeEntry && ev.Anchor.DocumentID == d.ID &&
			(d.PreviousRevision == "" || ev.Anchor.Revision == "" || ev.Anchor.Revision == d.Revision) {
			return Invalidf("manifest item %s cites current knowledge_entry evidence of this same document; own entries are never evidence of themselves without a pinned persisted historical revision and a predecessor", ev.Alias)
		}
	}
	for _, e := range d.Entries {
		if err := ValidateEntry(e); err != nil {
			return err
		}
		if _, dup := seenEntries[e.ID]; dup {
			return Invalidf("document has duplicate entry id %s", e.ID)
		}
		seenEntries[e.ID] = struct{}{}
		entryByID[e.ID] = e
		for _, a := range e.SourceAnchors {
			if !d.Manifest.HasAnchor(a) {
				return Invalidf("entry %s cites source anchor not present in the disclosed read manifest", e.ID)
			}
		}
	}
	for _, e := range d.Entries {
		if e.Status == EntryStatusSuperseded {
			target, ok := entryByID[e.MergedInto]
			if !ok {
				// Successor may live in the same document; a cross-document
				// successor cannot be checked here and stays a valid opaque ref.
				continue
			}
			if target.Status == EntryStatusSuperseded {
				return Invalidf("entry %s supersedes %s which is itself superseded; merge chains must collapse to one successor", e.ID, e.MergedInto)
			}
		}
	}
	seenLinks := make(map[string]struct{}, len(d.Links))
	for _, l := range d.Links {
		if err := ValidateLink(l); err != nil {
			return err
		}
		if l.Kind == LinkKindRequires && l.Source.DocumentID != d.ID {
			return Invalidf("requires source must belong to the authoring document")
		}
		if _, dup := seenLinks[l.ID]; dup {
			return Invalidf("document has duplicate link id %s", l.ID)
		}
		seenLinks[l.ID] = struct{}{}
		for _, a := range l.Supporting {
			if !d.Manifest.HasAnchor(a) {
				return Invalidf("link %s %s->%s cites supporting anchor outside the disclosed read manifest", l.Kind, l.Source.ID, l.Target.ID)
			}
		}
		// Endpoint revision scheme: LOCAL knowledge_entry endpoints
		// (DocumentID == this document, derived independently of content)
		// must pin NO revision — the empty revision is the canonical local
		// current-entry marker; reads resolve it to the concrete revision.
		// This breaks the circular dependency that would otherwise require
		// the link to know the revision it participates in hashing.
		// EXTERNAL knowledge_entry endpoints must pin their akr- revision.
		for _, endpoint := range []Anchor{l.Source, l.Target} {
			if endpoint.Kind != AnchorKindKnowledgeEntry {
				continue
			}
			if endpoint.DocumentID != d.ID {
				if endpoint.Revision == "" {
					return Invalidf("link endpoint %s in foreign document %s must pin its akr- revision", endpoint.ID, endpoint.DocumentID)
				}
				continue
			}
			if endpoint.Revision != "" {
				// A disclosed historical entry is a different versioned source,
				// even when it belongs to this day's document. The store proves
				// that exact immutable revision before committing the new one.
				if d.PreviousRevision != "" && endpoint.Revision != d.Revision && d.Manifest.HasAnchor(endpoint) {
					continue
				}
				return Invalidf("local link endpoint %s must use the current-entry marker or an exactly disclosed pinned historical revision", endpoint.ID)
			}
			e, ok := entryByID[endpoint.ID]
			if !ok {
				return Invalidf("link endpoint %s does not resolve inside document %s", endpoint.ID, d.ID)
			}
			if e.Status == EntryStatusRetired {
				return Invalidf("link endpoint %s is retired; new relations must target the successor or stay external", endpoint.ID)
			}
		}
	}
	return nil
}

// ValidateWriteRequest checks the full write: document, offered set,
// used-trace evidence, and CAS fields.
func ValidateWriteRequest(wr WriteRequest) error {
	if err := ValidateDocument(wr.Document); err != nil {
		return err
	}
	offered := make(map[Anchor]struct{}, len(wr.Offered))
	for _, o := range wr.Offered {
		if err := ValidateAnchor(o.Anchor); err != nil {
			return err
		}
		if !o.Role.IsValid() {
			return Invalidf("offered source role %q is not known", string(o.Role))
		}
		if err := checkOptionalOpaqueID(o.InputVersion, MaxOpaqueIDChars, "offered.input_version"); err != nil {
			return err
		}
		if o.ContentHash != "" && !contentHashRegex.MatchString(o.ContentHash) {
			return Invalidf("offered source content hash must be sha256:<64hex>")
		}
		if _, dup := offered[o.Anchor]; dup {
			return Invalidf("write offers duplicate source anchor")
		}
		offered[o.Anchor] = struct{}{}
	}
	// Every disclosed item must have been offered (read ⊆ offered).
	for _, ev := range wr.Document.Manifest.Items {
		if _, ok := offered[ev.Anchor]; !ok {
			return Invalidf("manifest item %s was disclosed but never offered", ev.Alias)
		}
	}
	// Actual-use evidence: every used anchor must be disclosed (you cannot
	// have used what you never saw) and carry a trace reference.
	used := make(map[Anchor]struct{}, len(wr.UsedAnchors))
	for _, u := range wr.UsedAnchors {
		if err := ValidateAnchor(u.Anchor); err != nil {
			return err
		}
		if u.TraceRef == "" || utf8.RuneCountInString(u.TraceRef) > MaxOpaqueIDChars {
			return Invalidf("used anchor %s requires a trace reference of 1..%d chars (used edges need actual-use evidence, not read-set co-presence)", u.Anchor.ID, MaxOpaqueIDChars)
		}
		if !wr.Document.Manifest.HasAnchor(u.Anchor) {
			return Invalidf("used anchor %s is not in the disclosed read manifest", u.Anchor.ID)
		}
		if _, dup := used[u.Anchor]; dup {
			return Invalidf("used anchor %s appears twice in the used set", u.Anchor.ID)
		}
		used[u.Anchor] = struct{}{}
	}
	// A used link is validated ONLY against the used set.
	for _, l := range wr.Document.Links {
		if l.Kind != LinkKindUsed {
			continue
		}
		if _, ok := used[l.Target]; !ok {
			return Invalidf("link used %s->%s has no actual-use trace evidence in the write request", l.Source.ID, l.Target.ID)
		}
	}
	// CAS fields.
	if wr.ExpectedRevision == "" {
		if wr.Document.PreviousRevision != "" {
			return Invalidf("create (expected_revision empty) must not carry previous_revision")
		}
	} else {
		if !revisionPattern.MatchString(wr.ExpectedRevision) {
			return Invalidf("expected_revision %q must be an akr- revision", wr.ExpectedRevision)
		}
		if wr.Document.PreviousRevision != wr.ExpectedRevision {
			return Invalidf("document previous_revision %q must equal expected_revision %q", wr.Document.PreviousRevision, wr.ExpectedRevision)
		}
	}
	return nil
}

// canonicalDocumentSlices normalizes semantically-nil slices to empty
// across the whole document (entries, links, manifest items, coverage gaps,
// per-entry sources/tags, per-link supporting). nil and [] carry identical
// canonical semantics: they must derive identical revisions, validate
// identically, and marshal identically ("[]", never "null"). The single
// canonical application point is FinalizeDocument/DeriveRevision; callers
// and stores must not re-normalize ad hoc.
func canonicalDocumentSlices(d Document) Document {
	if d.Entries == nil {
		d.Entries = []Entry{}
	}
	if d.Links == nil {
		d.Links = []Link{}
	}
	if d.Manifest.Items == nil {
		d.Manifest.Items = []Evidence{}
	}
	if d.Coverage.Gaps == nil {
		d.Coverage.Gaps = []CoverageGap{}
	}
	for i := range d.Entries {
		if d.Entries[i].SourceAnchors == nil {
			d.Entries[i].SourceAnchors = []Anchor{}
		}
		if d.Entries[i].Tags == nil {
			d.Entries[i].Tags = []string{}
		}
	}
	for i := range d.Links {
		if d.Links[i].Supporting == nil {
			d.Links[i].Supporting = []Anchor{}
		}
	}
	return d
}

// FinalizeDocument fills the derived IDs (document ID, revision, contract
// version) and validates the result. Writers call this before PutDocument.
// The returned document carries the CANONICAL slice form that was hashed:
// persisting it (or re-deriving from it) yields the identical revision.
func FinalizeDocument(d Document) (Document, error) {
	d = canonicalDocumentSlices(d)
	if err := ValidateDayKey(d.DayKey); err != nil {
		return Document{}, err
	}
	for i := range d.Links {
		if d.Links[i].ID == "" {
			id, err := DeriveLinkID(d.Links[i])
			if err != nil {
				return Document{}, err
			}
			d.Links[i].ID = id
		}
	}
	d.ContractVersion = TypesContractVersion
	id, err := DeriveDocumentID(d.DayKey)
	if err != nil {
		return Document{}, err
	}
	d.ID = id
	rev, err := DeriveRevision(d)
	if err != nil {
		return Document{}, err
	}
	d.Revision = rev
	if err := ValidateDocument(d); err != nil {
		return Document{}, err
	}
	return d, nil
}
