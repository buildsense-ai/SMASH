package knowledge

import (
	"context"
	"strings"
	"time"
)

const (
	MaxSourceContext       = 4
	DefaultSourceReadBytes = 16 << 10
	MaxSourceReadBytes     = 64 << 10
	MinSourceReadBytes     = 256
)

type SourceReadQuery struct {
	Anchor   Anchor `json:"anchor"`
	Before   int    `json:"before,omitempty"`
	After    int    `json:"after,omitempty"`
	MaxBytes int    `json:"max_bytes,omitempty"`
	// Cursor, when non-empty, continues a bounded context walk from a prior
	// page's boundary. It is an opaque token produced by a previous
	// SourceReadPage's BeforeCursor/AfterCursor. The cursor's encoded
	// boundary anchor becomes the walk origin and the direction is part of
	// the token, so a caller can page a long context one bounded window at a
	// time without re-deriving offsets itself.
	// The cursor CONTINUES from the ORIGINAL base anchor: it is not
	// self-sufficient. The request must still carry the SAME base Anchor
	// (and the same Before/After/MaxBytes options) it is continuing — the
	// cursor binds the walk to that anchored context, it does not replace
	// the anchor. A cursor-only request with no valid base anchor is a
	// contract violation, not a bare continuation.
	Cursor string `json:"cursor,omitempty"`
}

// SourceReadCursor is the decoded boundary token: the neighbor anchor the
// walk continues from, plus which direction (before/after) it continues.
type SourceReadCursor struct {
	StreamID    string `json:"stream_id"`
	ByteOffset  int64  `json:"byte_offset"`
	SessionID   string `json:"session_id"`
	SessionType string `json:"session_type"`
	Direction   string `json:"dir"` // "before" or "after"
}

type SourceReadStatus string

const (
	SourceReadOK          SourceReadStatus = "read"
	SourceReadMissing     SourceReadStatus = "missing"
	SourceReadRevoked     SourceReadStatus = "revoked"
	SourceReadStale       SourceReadStatus = "stale"
	SourceReadUnsupported SourceReadStatus = "unsupported"
)

// SourceContent is a scope-free projection. ContentHash binds Text, whereas
// Anchor.Revision binds the full stored source version, even on partial reads.
type SourceContent struct {
	Anchor            Anchor                   `json:"anchor"`
	Status            SourceReadStatus         `json:"status"`
	Role              SourceRole               `json:"role"`
	Speaker           string                   `json:"speaker"`
	OccurredAt        *time.Time               `json:"occurred_at"`
	Text              string                   `json:"text"`
	ContentHash       string                   `json:"content_hash,omitempty"`
	Coverage          DisclosureCoverage       `json:"coverage"`
	Truncated         bool                     `json:"truncated"`
	Redacted          bool                     `json:"redacted"`
	Missing           bool                     `json:"missing"`
	Revoked           bool                     `json:"revoked"`
	Reason            string                   `json:"reason,omitempty"`
	SourceAnchors     []Anchor                 `json:"source_anchors,omitempty"`
	Dependencies      []SourceDependency       `json:"dependencies,omitempty"`
	SelectedAnchors   []Anchor                 `json:"selected_anchors,omitempty"`
	NodeKind          string                   `json:"node_kind,omitempty"`
	NodeSources       []SourceNodeMapping      `json:"node_sources,omitempty"`
	ProjectionContext *SourceProjectionContext `json:"projection_context,omitempty"`
	Conditions        []string                 `json:"conditions,omitempty"`
	Omissions         []string                 `json:"omissions,omitempty"`
}

// SourceProjectionContext preserves the exact graph context around a selected
// projection node. Edges retain their stored direction and kind; callers must
// interpret qualifier and omission nodes through those relations.
type SourceProjectionContext struct {
	ContractVersion      string                                       `json:"contract_version"`
	OutputIdentityStatus string                                       `json:"output_identity_status"`
	SelectedNodeID       string                                       `json:"selected_node_id"`
	Nodes                []SourceProjectionNode                       `json:"nodes"`
	Edges                []SourceProjectionEdge                       `json:"edges"`
	Mappings             []SourceProjectionNodeMapping                `json:"mappings"`
	Qualifiers           SourceProjectionQualifiers                   `json:"qualifiers"`
	GenerationContexts   map[string]SourceProjectionGenerationContext `json:"generation_contexts"`
	OutputProofs         []SourceProjectionOutputProof                `json:"output_proofs"`
}

type SourceProjectionQualifiers struct {
	Conditions []SourceProjectionQualifier `json:"conditions"`
	Omissions  []SourceProjectionQualifier `json:"omissions"`
}

type SourceProjectionQualifier struct {
	NodeID string `json:"node_id,omitempty"`
	Text   string `json:"text,omitempty"`
}

type SourceProjectionGenerationContext struct {
	SourceSessionID     string   `json:"source_session_id"`
	SourceEpisodeID     string   `json:"source_episode_id"`
	SourceModelCallID   string   `json:"source_model_call_id"`
	SourceRevision      string   `json:"source_revision"`
	SourceBasis         string   `json:"source_basis"`
	InputRefs           []string `json:"input_refs,omitempty"`
	QueryRefs           []string `json:"query_refs,omitempty"`
	TurnResultRefs      []string `json:"turn_result_refs,omitempty"`
	HyperedgeOutputRefs []string `json:"hyperedge_output_refs"`
}

type SourceProjectionOutputProof struct {
	Ref            string `json:"ref"`
	SourceRef      string `json:"source_ref"`
	Kind           string `json:"kind"`
	Subtype        string `json:"subtype,omitempty"`
	BodySHA256     string `json:"body_sha256"`
	ContextID      string `json:"context_id"`
	ProviderCallID string `json:"provider_call_id,omitempty"`
	Name           string `json:"name,omitempty"`
	OutputPosition int    `json:"output_position"`
	BodyPath       string `json:"body_path"`
}

type SourceProjectionNode struct {
	ID              string   `json:"id"`
	Kind            string   `json:"kind"`
	Text            string   `json:"text"`
	OutputProofRefs []string `json:"output_proof_refs,omitempty"`
}

type SourceProjectionEdge struct {
	From string `json:"from"`
	To   string `json:"to"`
	Kind string `json:"kind"`
}

type SourceProjectionNodeMapping struct {
	NodeID        string   `json:"node_id"`
	Anchor        Anchor   `json:"anchor"`
	SourceAnchors []Anchor `json:"source_anchors"`
}

// SourceDependency is original material used to prove a derived source. Its
// text remains nested under the derived source and carries the original
// organic role and speaker; it is never an independent manifest item.
type SourceDependency struct {
	Anchor      Anchor     `json:"anchor"`
	Role        SourceRole `json:"role"`
	Speaker     string     `json:"speaker"`
	Text        string     `json:"text"`
	Quote       string     `json:"quote"`
	ContentHash string     `json:"content_hash"`
}

// SourceNodeMapping preserves each compressed node's independently proved
// provenance. A program-wide union is never substituted for a node mapping.
type SourceNodeMapping struct {
	Anchor        Anchor   `json:"anchor"`
	SourceAnchors []Anchor `json:"source_anchors"`
}

// CapturedSourceMaterial is server-ingestion input after the producer has
// extracted and privacy-approved actual source text. It is not a public
// knowledge write request. ExactText is never inferred from structural names.
type CapturedSourceMaterial struct {
	Anchor        Anchor    `json:"anchor"`
	ExactText     string    `json:"exact_text"`
	SourceAnchors []Anchor  `json:"source_anchors"`
	Privacy       string    `json:"privacy"` // approved or redacted; withheld is rejected
	OccurredAt    time.Time `json:"occurred_at"`
	// SourceSpan, for session_result captures only, is the encoded JSON byte
	// extent of the located result value inside the canonical line (quotes
	// and escapes included) — the real source coordinate that the parent
	// range prove bounds and that a rewritten result changes. The stored
	// anchor's ByteLength carries this span; ExactText's decoded length is
	// deliberately distinct because decoding/redaction change size. Zero is
	// rejected for session_result and ignored for graph_node captures.
	SourceSpan int64 `json:"source_span,omitempty"`
	// SourceDigest, required for session_result captures and empty for
	// graph_node captures, is the SHA-256 hex of the canonical record the
	// result was extracted from — the digest the index writer stamps onto
	// conversation_turns.line_digest for the parent turn's line. The
	// capture CAS-verifies it against the stored parent digest so a
	// capture minted against a wrong record is rejected at write time
	// instead of becoming permanently unreadable, and a same-identity
	// rewrite later supersedes the stored material provably.
	SourceDigest string `json:"source_digest,omitempty"`
	// ParentByteLength is the producer-proved encoded JSONL parent-line span.
	// It is kept on ingestion input rather than Anchor: session_query anchors
	// intentionally do not carry raw turn byte lengths.
	ParentByteLength int64 `json:"parent_byte_length,omitempty"`
	// Truncated asserts ExactText is a bounded partial prefix of the real
	// source body (producer-side byte cap). Read reports coverage=partial so
	// an unknown remainder is never presented as complete disclosure. Only
	// meaningful for session_result captures.
	Truncated bool `json:"truncated,omitempty"`
}

type SourceMaterialWriter interface {
	CaptureSourceMaterial(context.Context, Scope, CapturedSourceMaterial) (Anchor, error)
	SaveSkillSourceMappings(context.Context, Scope, Anchor, []SourceNodeMapping) error
}

type SourceReadPage struct {
	Source           SourceContent   `json:"source"`
	Before           []SourceContent `json:"before"`
	After            []SourceContent `json:"after"`
	BeforeExhausted  bool            `json:"before_exhausted"`
	AfterExhausted   bool            `json:"after_exhausted"`
	ContextTruncated bool            `json:"context_truncated"`
	ServedAt         time.Time       `json:"served_at"`
	// BeforeCursor / AfterCursor are opaque continuation tokens emitted only
	// when the respective direction was truncated (not exhausted). Each
	// encodes the boundary anchor the walk stopped at plus the direction, so
	// the next read continues exactly where this page left off. They are
	// pagination tokens, not security boundaries — the store re-resolves and
	// re-proves every anchor they point at.
	BeforeCursor string `json:"before_cursor,omitempty"`
	AfterCursor  string `json:"after_cursor,omitempty"`
}

// SourceReader is additive: stores implementing the existing knowledge Store
// can remain read/search/expand-only and fail closed when this seam is absent.
type SourceReader interface {
	ReadSource(context.Context, Scope, SourceReadQuery) (SourceReadPage, error)
}

func NormalizeSourceReadQuery(q *SourceReadQuery) error {
	if q == nil {
		return Invalidf("missing source query")
	}
	if q.Anchor.Kind != AnchorKindKnowledgeEntry && q.Anchor.Kind != AnchorKindFeynmanKnowledge && q.Anchor.Revision != "" {
		q.Anchor.Revision = strings.TrimPrefix(q.Anchor.Revision, "sha256:")
	}
	if err := ValidateAnchor(q.Anchor); err != nil {
		return err
	}
	if q.Anchor.Kind == AnchorKindSessionQuery || q.Anchor.Kind == AnchorKindSessionResult {
		if err := checkOpaqueID(q.Anchor.ID, MaxOpaqueIDChars, "source.anchor.id"); err != nil {
			return err
		}
	}
	if q.Anchor.Kind == AnchorKindLearningNode && q.Anchor.SessionType != "" {
		return Invalidf("learning source must not carry raw session_type")
	}
	if q.Before < 0 || q.Before > MaxSourceContext || q.After < 0 || q.After > MaxSourceContext {
		return Invalidf("source context must be between 0 and %d", MaxSourceContext)
	}
	if len(q.Cursor) > 1024 {
		return Invalidf("source cursor exceeds bound")
	}
	if q.MaxBytes == 0 {
		q.MaxBytes = DefaultSourceReadBytes
	}
	if q.MaxBytes < MinSourceReadBytes || q.MaxBytes > MaxSourceReadBytes {
		return Invalidf("source byte budget out of range")
	}
	if q.Anchor.Kind == AnchorKindKnowledgeEntry {
		if q.Anchor.Revision == "" {
			return Invalidf("source knowledge entry requires an exact revision")
		}
	}
	if q.Anchor.Kind == AnchorKindFeynmanKnowledge && q.Anchor.Revision == "" {
		return Invalidf("source fkn node requires an exact revision")
	}
	if q.Anchor.Kind != AnchorKindKnowledgeEntry && q.Anchor.Revision != "" {
		pin := strings.TrimPrefix(q.Anchor.Revision, "sha256:")
		if len(pin) != 64 {
			return Invalidf("source revision requires full sha256")
		}
		for _, c := range pin {
			if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
				return Invalidf("source revision requires lowercase sha256")
			}
		}
		q.Anchor.Revision = pin
	}
	if q.Anchor.Kind == AnchorKindSessionQuery && q.Anchor.ByteLength != 0 {
		return Invalidf("session query is a turn, not a result byte range")
	}
	return nil
}
