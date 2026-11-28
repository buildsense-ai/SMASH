// Package knowledge is the shared, dependency-light (stdlib only) domain
// contract for the per-Agent per-day knowledge corpus: scopes, day keys,
// typed source anchors, entries, links, source manifests, write/read
// contracts, opaque cursors, and the canonical hash/ID/revision helpers.
//
// It owns the naming contract for the three client read paths
// (search / read / expand) and the Store interface that
// internal/store adapters implement. It never touches the database,
// configuration, or model providers, and never certifies semantic truth
// of any fact: citation resolvability is mechanical proof only.
//
// Contract version: knowledge/1. Any breaking change to the types below
// must bump TypesContractVersion and be announced to all consumers.
package knowledge

import (
	"context"
	"strings"
	"time"

	"github.com/buildsense-ai/dependency-closure-memory/core/knowledge/vocab"
)

// TypesContractVersion identifies this shared type/hash/cursor contract.
// It participates in document revision derivation and cursor binding so
// that documents and cursors produced under different contracts can be
// told apart.
const TypesContractVersion = "knowledge/1"

// ManifestContractVersion identifies the source-manifest evidence record
// layout (E-alias mapping). Distinct from TypesContractVersion on purpose:
// manifest layout and domain types must not be conflated into one identity
// (P0-01).
const ManifestContractVersion = "1"

// Bounds shared by writers, the store adapter, and the API layer. These are
// upper bounds only: nothing in this package ever truncates content. Oversized
// input is rejected with ErrInvalid so no material is silently dropped.
const (
	MaxPrincipalIDChars    = 128
	MaxAgentSubjectIDChars = 128
	MaxMemoryScopeIDChars  = 256
	MaxSessionIDChars      = 128
	MaxSessionTypeChars    = 64
	MaxStreamIDChars       = 128
	MaxOpaqueIDChars       = 128
	MaxRevisionChars       = 128
	MaxTitleBytes          = 512
	MaxEntryTextBytes      = 64 << 10 // 64 KiB
	MaxTagCount            = 16
	MaxTagBytes            = 64
	MaxActorChars          = 128
	MaxSourceMarkerBytes   = 256
	MaxDetailBytes         = 512
	MaxSearchQueryBytes    = 4 << 10
	MaxEntriesPerDocument  = 256  // legacy bounded graph/read page size; not a write quota
	MaxLinksPerDocument    = 1024 // per-request validation aid; not a daily total
	MaxManifestItems       = 512
	MaxOfferedItems        = 512
	MaxSupportingAnchors   = 8
	MaxEntrySources        = 32
	DefaultSearchLimit     = 10
	MaxSearchLimit         = 50
	DefaultExpandLimit     = 20
	MaxExpandLimit         = 100
	DefaultReadLimit       = 20
	MaxReadLimit           = 100
)

// Scope is the validated, server-derived ownership triple. Callers never
// supply it from request fields: the service layer resolves it from the
// authenticated device/principal and the bound AgentSubject, and the store
// revalidates the subject->private-scope binding inside its transaction.
//
// The declaration lives in the leaf package knowledge/vocab so that a layer
// which only needs to name a scope (internal/config) does not import this
// package's document I/O. The alias keeps every existing call site compiling.
type Scope = vocab.Scope

// DayKey identifies one per-day knowledge document: the ownership scope, the
// event date (YYYY-MM-DD in the Agent-configured IANA timezone), and the
// timezone itself. Date and timezone are part of the document identity, but
// entry identity is not: entry IDs stay stable regardless of timezone
// configuration (P0-01).
//
// Event day semantics: a canonical timestamp t belongs to the half-open day
// interval [Date 00:00, Date+1 00:00) evaluated in Timezone.
type DayKey struct {
	Scope    Scope  `json:"scope"`
	Date     string `json:"date"`     // YYYY-MM-DD, civil date in Timezone
	Timezone string `json:"timezone"` // IANA name, e.g. "Asia/Shanghai"; "UTC" allowed, "Local" rejected
}

// AnchorKind enumerates the typed source identity domains. Domains are
// disjoint and never interchangeable (P0-02): a branch conversation ref is
// not a graph node ID; an analysis stream#line is not a byte offset; a
// call-local model alias (E17) is not a node ID. Anchor validation enforces
// the per-kind field requirements below.
type AnchorKind string

const (
	// AnchorKindSessionQuery binds a raw turn query in a canonical session
	// stream. Requires SessionID, StreamID, ByteOffset >= 0.
	AnchorKindSessionQuery AnchorKind = "session_query"
	// AnchorKindSessionResult binds a resolvable tool/assistant result region
	// in a canonical session stream. Requires SessionID, StreamID,
	// ByteOffset >= 0 and ByteLength > 0. Coordinates must come from the
	// producer that actually disclosed the result; they are never fabricated
	// for projected content. Shape validation here proves domain typing
	// only — resolvability (bytes exist at those coordinates) is checked at
	// read time by the store/service and surfaces as an explicit gap or
	// endpoint status, never silently.
	AnchorKindSessionResult AnchorKind = "session_result"
	// AnchorKindGraphNode binds a session graph node. Requires SessionID and
	// ID = graph node ID. StreamID must be empty.
	AnchorKindGraphNode AnchorKind = "graph_node"
	// AnchorKindLearningNode binds a Feynman learning node. Requires
	// SessionID and ID = learning node ID. StreamID must be empty.
	AnchorKindLearningNode AnchorKind = "learning_node"
	// AnchorKindKnowledgeEntry binds one entry revision inside a day
	// document. Requires DocumentID (the holding day document, akd-…),
	// ID (ake-…) and Revision (akr-…); stream/graph fields must be empty.
	AnchorKindKnowledgeEntry AnchorKind = "knowledge_entry"
	// AnchorKindFeynmanKnowledge binds one independently derived Feynman quote
	// graph node to its exact current revision. It remains a learning source;
	// original quote anchors are exposed as a separate dependency closure.
	AnchorKindFeynmanKnowledge           AnchorKind = "fkn"
	AnchorKindSourceMemoryProjectionNode AnchorKind = "source_memory_projection_node"
	AnchorKindSkillProgram               AnchorKind = "skill_program"
	AnchorKindSkillNode                  AnchorKind = "skill_node"
)

// IsValid reports whether the kind is one of the enumerated domains.
func (k AnchorKind) IsValid() bool {
	switch k {
	case AnchorKindSessionQuery, AnchorKindSessionResult, AnchorKindGraphNode,
		AnchorKindLearningNode, AnchorKindKnowledgeEntry, AnchorKindFeynmanKnowledge, AnchorKindSourceMemoryProjectionNode, AnchorKindSkillProgram, AnchorKindSkillNode:
		return true
	}
	return false
}

// Anchor is a typed, exact reference to source material. Revision binds the
// endpoint to a specific content version where the domain has revisions; for
// AnchorKindKnowledgeEntry it is required. Zero-value optional fields must
// not be used to smuggle another domain's coordinates (see ValidateAnchor).
type Anchor struct {
	Kind                AnchorKind `json:"kind"`
	ID                  string     `json:"id"`
	DocumentID          string     `json:"document_id,omitempty"` // holding day document; required for knowledge_entry, forbidden elsewhere
	Revision            string     `json:"revision,omitempty"`
	SessionID           string     `json:"session_id,omitempty"`
	SessionType         string     `json:"session_type,omitempty"`
	StreamID            string     `json:"stream_id,omitempty"`
	ByteOffset          int64      `json:"byte_offset,omitempty"`
	ByteLength          int64      `json:"byte_length,omitempty"`
	SkillVersionID      string     `json:"skill_version_id,omitempty"`
	SourceProjectionRef string     `json:"source_projection_ref,omitempty"`
}

// AnchorEqual reports anchor identity equality (all typed fields).
func AnchorEqual(a, b Anchor) bool { return a == b }

// SourceRole distinguishes where disclosed material came from (P0-04):
// organic raw session evidence, learning-runtime output, or already
// generated knowledge. Roles never overlap: a learning restatement is
// attached to its original source via the manifest, never counted as an
// independent organic witness of the same fact.
type SourceRole string

const (
	SourceRoleOrganic   SourceRole = "organic"   // raw session evidence
	SourceRoleLearning  SourceRole = "learning"  // Feynman/learning runtime output
	SourceRoleKnowledge SourceRole = "knowledge" // already-generated knowledge
)

// IsValid reports whether the role is enumerated.
func (r SourceRole) IsValid() bool {
	switch r {
	case SourceRoleOrganic, SourceRoleLearning, SourceRoleKnowledge:
		return true
	}
	return false
}

// DisclosureCoverage states what part of an anchor's content was actually
// disclosed. structural_only records an honest gap: only the structural
// position was known, the content itself was never readable, so no text and
// no content hash may be claimed (P0-02).
type DisclosureCoverage string

const (
	DisclosureComplete       DisclosureCoverage = "complete"        // full anchor content disclosed
	DisclosurePartial        DisclosureCoverage = "partial"         // a byte range was disclosed
	DisclosureStructuralOnly DisclosureCoverage = "structural_only" // position known, content unreadable
)

// IsValid reports whether the coverage value is enumerated.
func (c DisclosureCoverage) IsValid() bool {
	switch c {
	case DisclosureComplete, DisclosurePartial, DisclosureStructuralOnly:
		return true
	}
	return false
}

// Evidence is the durable, metadata-only provenance record of one piece of
// material disclosed to the model for a convergence/learning call, with its
// call-local E alias. It carries NO provider payload: the exact disclosed
// text lives only on the ephemeral ContextEvidence for the duration of one
// model call and is never durably persisted. The alias is valid only inside
// one call's manifest; it is never a node identity and must never be
// persisted as one (P2-01).
type Evidence struct {
	Alias        string             `json:"alias"`                   // "E<number>", unique within the manifest
	Anchor       Anchor             `json:"anchor"`                  // typed source anchor
	Role         SourceRole         `json:"role"`                    // source role, not a link relation
	ContentHash  string             `json:"content_hash,omitempty"`  // "sha256:<full 64 hex>" over the disclosed bytes
	Coverage     DisclosureCoverage `json:"coverage"`                // what part of the anchor content this represents
	ByteOffset   int64              `json:"byte_offset,omitempty"`   // disclosed window start within anchor content (Coverage=partial)
	ByteLength   int64              `json:"byte_length,omitempty"`   // disclosed window length (Coverage=partial)
	ServedAt     time.Time          `json:"served_at"`               // when it was disclosed (UTC)
	SourceMarker string             `json:"source_marker,omitempty"` // server-owned marker (watermark / index state)
}

// ContextEvidence is the ephemeral per-call disclosure record: the durable
// Evidence metadata plus the exact disclosed text sent to the provider.
// Context builders produce it, hash verification binds DisclosedText to
// ContentHash, and stores must strip it before persisting any manifest —
// only Evidence is durable. It is a transient context type, not a stored one.
type ContextEvidence struct {
	Evidence
	DisclosedText string             `json:"disclosed_text,omitempty"` // exact disclosed bytes; ephemeral, never persisted
	Dependencies  []SourceDependency `json:"dependencies,omitempty"`   // proof-bound original material nested under the derived source
}

// SourceManifest is the ordered, metadata-only set of evidence actually
// disclosed for one generation call. It is the "read" manifest; the
// "offered" candidate set lives on WriteRequest.Offered and is distinct;
// actual use lives on WriteRequest.UsedAnchors and is distinct from both.
type SourceManifest struct {
	ContractVersion string     `json:"contract_version"` // ManifestContractVersion
	Items           []Evidence `json:"items"`
}

// OfferedSource is a candidate material placed into a reviewer context.
// Only offered anchors may be cited/persisted; InputVersion is the opaque
// server version of that input material and is recorded separately from
// identity so late replacement of a source is detectable (P2-06).
type OfferedSource struct {
	Anchor       Anchor     `json:"anchor"`
	Role         SourceRole `json:"role"`
	InputVersion string     `json:"input_version,omitempty"`
	ContentHash  string     `json:"content_hash,omitempty"`
}

// EntryStatus is the lifecycle of a stable entry identity.
type EntryStatus string

const (
	EntryStatusDraft      EntryStatus = "draft"      // machine-generated, not yet reviewed
	EntryStatusActive     EntryStatus = "active"     // current
	EntryStatusSuperseded EntryStatus = "superseded" // merged into another entry (MergedInto set)
	EntryStatusRetired    EntryStatus = "retired"    // invalidated; kept for history
)

// IsValid reports whether the status is enumerated.
func (s EntryStatus) IsValid() bool {
	switch s {
	case EntryStatusDraft, EntryStatusActive, EntryStatusSuperseded, EntryStatusRetired:
		return true
	}
	return false
}

// Entry is one stable knowledge unit inside a day document. Its ID is
// stable across wording-only revisions; splits/merges/retirements keep the
// old ID with an explicit status and, for merges, the successor ID.
type Entry struct {
	ID            string      `json:"id"`                       // "ake-<24hex>", stable
	Title         string      `json:"title"`                    // display title
	Text          string      `json:"text"`                     // full body; never auto-truncated
	SourceAnchors []Anchor    `json:"source_anchors,omitempty"` // validated offered anchors only
	Tags          []string    `json:"tags,omitempty"`
	Status        EntryStatus `json:"status"`
	MergedInto    string      `json:"merged_into,omitempty"` // successor entry ID when Status=superseded
}

// LinkKind enumerates relation meanings. Only LinkKindUsed may assert that
// material was actually used, and validation requires the target to be in
// the disclosed (read) manifest. Common disclosure alone proves nothing:
// derived_from/supplements/corrects/continues/related are asserted
// relations with supporting evidence, not causal claims.
type LinkKind string

const (
	LinkKindRequires    LinkKind = "requires"     // source must be disclosed with target prerequisite; not a causal/use claim
	LinkKindDerivedFrom LinkKind = "derived_from" // source derives from target source material
	LinkKindSupplements LinkKind = "supplements"  // source adds conditions/progress to target entry
	LinkKindCorrects    LinkKind = "corrects"     // source corrects target entry
	LinkKindContinues   LinkKind = "continues"    // source continues target entry's open thread
	LinkKindRelated     LinkKind = "related"      // symmetric association
	LinkKindUsed        LinkKind = "used"         // source actually selected/used target; requires used-trace evidence (WriteRequest.UsedAnchors), read-set co-presence is not proof
)

// IsValid reports whether the link kind is enumerated.
func (k LinkKind) IsValid() bool {
	switch k {
	case LinkKindRequires, LinkKindDerivedFrom, LinkKindSupplements, LinkKindCorrects,
		LinkKindContinues, LinkKindRelated, LinkKindUsed:
		return true
	}
	return false
}

// Link is one directed relation: Source asserts the relation toward Target
// (e.g. day-3 entry supplements day-1 entry). It is stored once; inbound
// views are derived reads of the same row, never a second edge. The ID is
// content-derived (DeriveLinkID, full 64-hex digest) so replaying the same
// relation against the same endpoint revisions collapses to one row.
type Link struct {
	ID         string   `json:"id"` // "akl-<64hex>", content-derived
	Kind       LinkKind `json:"kind"`
	Source     Anchor   `json:"source"`
	Target     Anchor   `json:"target"`
	Supporting []Anchor `json:"supporting,omitempty"` // evidence anchors backing the relation
}

// LinkDirection is a query-side filter over the single stored directed edge.
// Both never means two edges: it means the relation is visible from either
// endpoint.
type LinkDirection string

const (
	LinkDirectionOut  LinkDirection = "out"
	LinkDirectionIn   LinkDirection = "in"
	LinkDirectionBoth LinkDirection = "both"
)

// IsValid reports whether the direction is enumerated.
func (d LinkDirection) IsValid() bool {
	switch d {
	case LinkDirectionOut, LinkDirectionIn, LinkDirectionBoth:
		return true
	}
	return false
}

// CoverageGapKind names why a day's coverage is incomplete. Gaps are
// explicit facts about inputs, never silent absences.
type CoverageGapKind string

const (
	CoverageGapSourceMissing     CoverageGapKind = "source_missing"     // expected material did not arrive
	CoverageGapNotIndexed        CoverageGapKind = "not_indexed"        // arrived but not yet indexed at watermark
	CoverageGapSourceUnavailable CoverageGapKind = "source_unavailable" // readable in principle, unavailable now
	CoverageGapNoMaterial        CoverageGapKind = "no_material"        // legitimately empty day
)

// IsValid reports whether the gap kind is enumerated.
func (k CoverageGapKind) IsValid() bool {
	switch k {
	case CoverageGapSourceMissing, CoverageGapNotIndexed,
		CoverageGapSourceUnavailable, CoverageGapNoMaterial:
		return true
	}
	return false
}

// CoverageGap records one coverage hole, optionally anchored to material.
type CoverageGap struct {
	Kind   CoverageGapKind `json:"kind"`
	Anchor *Anchor         `json:"anchor,omitempty"`
	Detail string          `json:"detail,omitempty"`
}

// DayCoverage freezes the input watermarks and known gaps for one document
// revision. It is part of the revision substance: new input versions produce
// a new revision, they never silently rewrite history.
type DayCoverage struct {
	ReceivedWatermark time.Time     `json:"received_watermark,omitempty"` // ingest watermark frozen at generation
	IndexedWatermark  time.Time     `json:"indexed_watermark,omitempty"`  // index watermark frozen at generation
	Gaps              []CoverageGap `json:"gaps,omitempty"`
}

// Document is one immutable per-day knowledge revision. Entries and links
// are the content; Manifest is the read set actually disclosed; Revision is
// content-derived (DeriveRevision) over the substance below, which excludes
// GeneratedAt/GeneratedBy so identical-input replay derives the same
// revision and the store can no-op it (idempotent replay, no duplicate
// documents or links).
type Document struct {
	DayKey           DayKey         `json:"day_key"`
	ID               string         `json:"id"`                          // DeriveDocumentID(DayKey)
	Revision         string         `json:"revision"`                    // "akr-<64hex>" full content digest
	PreviousRevision string         `json:"previous_revision,omitempty"` // "" on first revision
	Entries          []Entry        `json:"entries"`
	Links            []Link         `json:"links"`
	Manifest         SourceManifest `json:"manifest"`
	GeneratedAt      time.Time      `json:"generated_at"` // wall clock; excluded from revision hash
	GeneratedBy      string         `json:"generated_by"` // actor "<producer>/<version>"; excluded from revision hash
	ContractVersion  string         `json:"contract_version"`
	Coverage         DayCoverage    `json:"coverage"`
}

// UsedEvidence is actual-use trace evidence: proof that an anchor was
// selected and consumed by a recorded retrieval/read/selection action, not
// merely co-disclosed. TraceRef references the transcript/selection record
// that shows the action. A LinkKindUsed endpoint is validated against this
// set only; read-manifest presence alone never proves use.
type UsedEvidence struct {
	Anchor   Anchor `json:"anchor"`
	TraceRef string `json:"trace_ref"` // opaque reference to the actual-use transcript/selection record
}

// WriteRequest is a CAS write of one document revision. ExpectedRevision ""
// means create (no head may exist); otherwise it must equal the current head
// revision and Document.PreviousRevision. The store maps mismatches to
// ErrStale (update) / ErrConflict (create) and identical-substance writes to
// a no-op success.
type WriteRequest struct {
	Document         Document        `json:"document"`
	ExpectedRevision string          `json:"expected_revision,omitempty"`
	Offered          []OfferedSource `json:"offered,omitempty"`
	UsedAnchors      []UsedEvidence  `json:"used_anchors,omitempty"`
}

// ReadFormat selects the read response body format for the read client path.
type ReadFormat string

const (
	ReadFormatJSON ReadFormat = "json"
	ReadFormatOKF  ReadFormat = "okf"
)

// IsValid reports whether the format is enumerated.
func (f ReadFormat) IsValid() bool {
	switch f {
	case ReadFormatJSON, ReadFormatOKF:
		return true
	}
	return false
}

// SearchQuery is a bounded search over day-document entries for one scope.
// Cursor is opaque and bound to this exact query (see CursorCodec); it must
// be replayed unmodified for continuation.
type SearchQuery struct {
	Query        string        `json:"query"` // non-empty for literal search
	AnyOf        []string      `json:"any_of,omitempty"`
	Recent       bool          `json:"recent,omitempty"` // list visible entries by day without a keyword
	Limit        int           `json:"limit,omitempty"`  // 1..MaxSearchLimit; DefaultSearchLimit when 0
	Cursor       string        `json:"cursor,omitempty"`
	DateFrom     string        `json:"date_from,omitempty"` // YYYY-MM-DD inclusive, optional
	DateTo       string        `json:"date_to,omitempty"`   // YYYY-MM-DD inclusive, optional
	Statuses     []EntryStatus `json:"statuses,omitempty"`  // empty = all statuses
	IncludeDraft bool          `json:"include_draft,omitempty"`
	MatchTerms   bool          `json:"match_terms,omitempty"` // opt-in AND of up to eight literal terms; default remains phrase matching
	// IncludeWithheld opts the first page into withheld-reasons/1 for matching
	// entries whose sources no longer prove. Continuation pages ignore it and it
	// is not bound into cursors, so paging is unchanged either way.
	IncludeWithheld bool `json:"include_withheld,omitempty"`
	// HybridRecall (A3) unions a lightweight expansion channel into Stage-A
	// candidate discovery: the literal condition still applies, and indexable
	// terms derived from the query (decomposition plus an optional server-side
	// expander) match as an OR. Every candidate still passes the same
	// pre-LIMIT snapshot visibility/witness-reproof pipeline. Requires a
	// non-empty query; cannot combine with recent or any_of.
	HybridRecall bool `json:"hybrid_recall,omitempty"`
}

// NormalizeSearchMode validates the mutually exclusive literal, alternatives and date modes.
func (q *SearchQuery) NormalizeSearchMode() error {
	q.Query = strings.TrimSpace(q.Query)
	if q.AnyOf != nil {
		if q.Recent || q.MatchTerms || q.Query != "" || len(q.AnyOf) < 1 || len(q.AnyOf) > 4 {
			return Invalidf("any_of requires 1..4 alternatives and cannot be combined with other search modes")
		}
		terms := make([]string, 0, len(q.AnyOf))
		seen := map[string]bool{}
		total := 0
		for _, raw := range q.AnyOf {
			term := strings.TrimSpace(raw)
			total += len(term)
			if term == "" || total > MaxSearchQueryBytes {
				return Invalidf("empty or oversized search alternatives")
			}
			key := strings.ToLower(term)
			if !seen[key] {
				terms = append(terms, term)
				seen[key] = true
			}
		}
		q.AnyOf = terms
		if q.HybridRecall {
			return Invalidf("any_of cannot be combined with hybrid_recall")
		}
		return nil
	}
	if q.Recent {
		if q.Query != "" || q.MatchTerms {
			return Invalidf("recent Diary listing cannot use a query or match_terms")
		}
		if q.HybridRecall {
			return Invalidf("recent Diary listing cannot use hybrid_recall")
		}
		return nil
	}
	if q.Query == "" || len(q.Query) > MaxSearchQueryBytes {
		return Invalidf("search query must contain 1..%d bytes", MaxSearchQueryBytes)
	}
	if q.HybridRecall {
		return nil
	}
	return nil
}

// FollowOnHint tells the caller that the hit entry has visible later
// relations (supplements/corrections/…) reachable via ExpandCursor. It
// intentionally carries no counts and no titles so hidden items cannot leak
// through backlink metadata (P4-03).
type FollowOnHint struct {
	HasLater     bool   `json:"has_later"`
	ExpandCursor string `json:"expand_cursor,omitempty"`
}

// SearchHit is one search result. It carries entry metadata only; full text
// is fetched through the read path, so no server-side truncation exists on
// this wire.
type SearchHit struct {
	DocumentID   string        `json:"document_id"`
	Day          string        `json:"day"` // YYYY-MM-DD
	EntryID      string        `json:"entry_id"`
	Title        string        `json:"title"`
	Status       EntryStatus   `json:"status"`
	Revision     string        `json:"revision"` // document revision containing this entry version
	MatchedTerms []string      `json:"matched_terms,omitempty"`
	FollowOn     *FollowOnHint `json:"follow_on,omitempty"`
}

// SearchPage is one bounded search result page. Exhausted=true means no
// further pages; NextCursor is empty then.
type SearchPage struct {
	Hits       []SearchHit `json:"hits"`
	NextCursor string      `json:"next_cursor,omitempty"`
	Exhausted  bool        `json:"exhausted"`
	// Withheld is present only on an opted-in first page that matched
	// withheld material. It never names withdrawn or unattributable sources.
	Withheld *Withheld `json:"withheld,omitempty"`
}

// ReadQuery addresses one document (optionally a specific revision and/or a
// single entry). Revision "" means head. Format selects the response body;
// OKF rendering is deterministic (no model calls) and returns the whole
// document. Limit/Cursor page the entries list for the JSON format; cursors
// are opaque, MAC-authenticated, and bound to the exact query.
type ReadQuery struct {
	DocumentID string     `json:"document_id"`
	Revision   string     `json:"revision,omitempty"`
	EntryID    string     `json:"entry_id,omitempty"`
	Format     ReadFormat `json:"format,omitempty"` // default ReadFormatJSON
	Limit      int        `json:"limit,omitempty"`  // 1..MaxReadLimit; DefaultReadLimit when 0
	Cursor     string     `json:"cursor,omitempty"`
}

// ReadPage is one bounded read result page (JSON format). It carries the
// document head metadata and one page of entries; links are read through the
// expand path, never duplicated here.
type ReadPage struct {
	DocumentID       string    `json:"document_id"`
	Revision         string    `json:"revision"`
	PreviousRevision string    `json:"previous_revision,omitempty"`
	Day              string    `json:"day"`
	GeneratedAt      time.Time `json:"generated_at"`
	GeneratedBy      string    `json:"generated_by"`
	Entries          []Entry   `json:"entries"`
	NextCursor       string    `json:"next_cursor,omitempty"`
	Exhausted        bool      `json:"exhausted"`
}

// ExpandQuery walks links around one anchor endpoint. Direction filters the
// single stored edge into in/out/both views. Kinds optionally filters
// relation kinds.
type ExpandQuery struct {
	Anchor    Anchor        `json:"anchor"`
	Direction LinkDirection `json:"direction"` // default LinkDirectionBoth when empty
	Kinds     []LinkKind    `json:"kinds,omitempty"`
	Limit     int           `json:"limit,omitempty"` // 1..MaxExpandLimit; DefaultExpandLimit when 0
	Cursor    string        `json:"cursor,omitempty"`
}

// EdgeEndpointStatus is the explicit state of the remote endpoint of an
// expanded edge: resolvable, deleted content, or revoked/unauthorized
// source. Failures are statuses, never fake-empty results.
type EdgeEndpointStatus string

const (
	EdgeResolved      EdgeEndpointStatus = "resolved"
	EdgeTargetMissing EdgeEndpointStatus = "target_missing"
	EdgeSourceRevoked EdgeEndpointStatus = "source_revoked"
)

// IsValid reports whether the endpoint status is enumerated.
func (s EdgeEndpointStatus) IsValid() bool {
	switch s {
	case EdgeResolved, EdgeTargetMissing, EdgeSourceRevoked:
		return true
	}
	return false
}

// LinkEdge is one expanded relation with the remote endpoint resolved from
// the queried anchor's perspective.
type LinkEdge struct {
	Link   Link   `json:"link"`
	Remote Anchor `json:"remote"` // opposite endpoint; local entries are pinned in this projection
	// OriginRevision is the store-proven revision that originally authored
	// Link. It resolves blank local entry revisions without changing Link.ID.
	OriginRevision string             `json:"origin_revision,omitempty"`
	RemoteStatus   EdgeEndpointStatus `json:"remote_status"`
}

// LinkPage is one bounded expansion page.
type LinkPage struct {
	Edges      []LinkEdge `json:"edges"`
	NextCursor string     `json:"next_cursor,omitempty"`
	Exhausted  bool       `json:"exhausted"`
}

// Store is the persistence contract for the knowledge corpus, implemented by
// the internal/store Agent-knowledge adapter. Implementations must:
//
//   - validate scope/anchor/manifest ownership server-side inside their
//     transaction (this package only checks shapes);
//   - enforce CAS semantics: create with an existing head -> ErrConflict;
//     ExpectedRevision != current head -> ErrStale; identical revision
//     substance -> no-op success returning the stored head; a document-ID
//     collision with different day-key material -> ErrConflict (compare ID
//     bytes; never overwrite or no-op a collision);
//   - return errors wrapping this package's sentinels so callers can use
//     errors.Is across the three client paths;
//   - derive backlinks (in-edges) from the single stored edge; writing a
//     backlink view never changes the original document revision.
type Store interface {
	PutDocument(ctx context.Context, req WriteRequest) (Document, error)
	ReadDocument(ctx context.Context, scope Scope, documentID string, revision string) (Document, error)
	Search(ctx context.Context, scope Scope, query SearchQuery) (SearchPage, error)
	Expand(ctx context.Context, scope Scope, query ExpandQuery) (LinkPage, error)
}
