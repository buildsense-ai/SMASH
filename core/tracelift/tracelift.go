// Package tracelift implements clean-room deterministic trace lifting from
// public Harbor ATIF-v1.x trajectories and organically compacted/rewound
// coding-agent Tree-JSONL session logs into SMASH's two-layer (M_0, E)
// provenance substrate.
//
// Layer 1 (M_0) binds every lifted turn/event projection to an exact byte span
// [ByteStart, ByteEnd) and SHA-256 digest over the unmodified raw input bytes,
// enabling fail-closed Visible_T drift verification and policy-withheld
// ReadTurn conversion.
//
// Layer 2 (E) constructs sibling-isolated multi-way execution hyperedges
// h_m = (Vis(m) -> Out(m)), functional tool-call-to-return pairings (FnEdges),
// subagent delegations, organic compaction checkpoints with pre-compaction
// FrontierRefs, active-only causal Backtrace across compaction boundaries, and
// $0 deterministic contrastive pairs from rewound tree branches.
package tracelift

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/buildsense-ai/pledge-mem/core/knowledge"
)

const (
	BranchActive   = "active"
	BranchInactive = "inactive"

	ArtifactMessage           = "message"
	ArtifactToolCall          = "tool_call"
	ArtifactToolReturn        = "tool_return"
	ArtifactCompactionSummary = "compaction_summary"
	ArtifactMeta              = "meta"
)

var (
	// ErrProjectionDrift signals a fail-closed M_0 provenance violation:
	// out-of-bounds span, truncated raw input, or SHA-256 byte drift.
	ErrProjectionDrift = errors.New("tracelift: projection byte-span provenance drift")
	// ErrTamperedProjection aliases ErrProjectionDrift for fail-closed tamper checks.
	ErrTamperedProjection = ErrProjectionDrift
	// ErrInvalidTrace signals malformed or unsupported input trace syntax.
	ErrInvalidTrace = errors.New("tracelift: invalid trace input")
)

// LiftedProjection is an immutable M_0 byte-span record anchored directly into
// the unmodified raw trace input bytes.
type LiftedProjection struct {
	ProjectionID string   `json:"projection_id"`
	SourceID     string   `json:"source_id"`
	ByteStart    int      `json:"byte_start"`
	ByteEnd      int      `json:"byte_end"`
	SHA256       [32]byte `json:"sha256"`
	Body         string   `json:"body"`
	IsMeta       bool     `json:"is_meta"`
	BranchState  string   `json:"branch_state"` // "active" | "inactive"
}

// SHA256Hex returns the lowercase 64-character hexadecimal SHA-256 digest.
func (p LiftedProjection) SHA256Hex() string {
	return hex.EncodeToString(p.SHA256[:])
}

// Verify checks a single projection against unmodified raw bytes.
func (p LiftedProjection) Verify(raw []byte) error {
	if p.BranchState != BranchActive && p.BranchState != BranchInactive {
		return fmt.Errorf("%w: projection %q has invalid branch state %q", ErrProjectionDrift, p.ProjectionID, p.BranchState)
	}
	if p.ByteStart < 0 || p.ByteEnd <= p.ByteStart || p.ByteEnd > len(raw) {
		return fmt.Errorf("%w: projection %q span [%d, %d) out of bounds for raw len %d",
			ErrProjectionDrift, p.ProjectionID, p.ByteStart, p.ByteEnd, len(raw))
	}
	got := sha256.Sum256(raw[p.ByteStart:p.ByteEnd])
	if got != p.SHA256 {
		return fmt.Errorf("%w: projection %q sha256 mismatch at [%d, %d): got %s, want %s",
			ErrProjectionDrift, p.ProjectionID, p.ByteStart, p.ByteEnd,
			hex.EncodeToString(got[:]), p.SHA256Hex())
	}
	return nil
}

// VerifyProjections re-hashes raw[ByteStart:ByteEnd] for every projection and
// fails closed on empty/truncated input, out-of-bounds offsets, or 1-byte drift.
func VerifyProjections(raw []byte, projs []LiftedProjection) error {
	for i := range projs {
		if err := projs[i].Verify(raw); err != nil {
			return err
		}
	}
	return nil
}

// ReadTurnOpts configures conversion of M_0 projections into knowledge.ReadTurn items.
type ReadTurnOpts struct {
	IncludeInactive bool
	IncludeMeta     bool
	Kind            knowledge.ReadTurnKind
}

// ToReadTurns converts active non-meta projections (unless overridden by opts)
// into knowledge.ReadTurn items. Any projection whose byte-span proof fails
// against raw is marked Withheld: true with nil Body so knowledge.PageTurns
// emits ReadWithheldPolicy with zero leaked bytes.
func ToReadTurns(raw []byte, projs []LiftedProjection, opts ReadTurnOpts) []knowledge.ReadTurn {
	kind := opts.Kind
	if kind == "" {
		kind = knowledge.ReadVerbatim
	}
	out := make([]knowledge.ReadTurn, 0, len(projs))
	for i := range projs {
		p := projs[i]
		if !opts.IncludeInactive && p.BranchState != BranchActive {
			continue
		}
		if !opts.IncludeMeta && p.IsMeta {
			continue
		}
		if err := p.Verify(raw); err != nil {
			out = append(out, knowledge.ReadTurn{
				ID:       p.ProjectionID,
				Kind:     kind,
				Found:    true,
				Withheld: true,
			})
			continue
		}
		body := bytes.Clone(raw[p.ByteStart:p.ByteEnd])
		out = append(out, knowledge.ReadTurn{
			ID:       p.ProjectionID,
			Kind:     kind,
			Body:     body,
			Found:    true,
			Withheld: false,
		})
	}
	return out
}

// LiftedArtifact is a typed semantic node in E backed by an M_0 LiftedProjection.
type LiftedArtifact struct {
	ArtifactID   string           `json:"artifact_id"`
	ProjectionID string           `json:"projection_id"`
	EventID      string           `json:"event_id"`
	Kind         string           `json:"kind"` // message | tool_call | tool_return | compaction_summary | meta
	Role         string           `json:"role"`
	Content      string           `json:"content"`
	Thinking     string           `json:"thinking,omitempty"`
	ToolName     string           `json:"tool_name,omitempty"`
	ToolCallID   string           `json:"tool_call_id,omitempty"`
	ByteStart    int              `json:"byte_start"`
	ByteEnd      int              `json:"byte_end"`
	SHA256       [32]byte         `json:"sha256"`
	IsMeta       bool             `json:"is_meta"`
	BranchState  string           `json:"branch_state"`
	Anchor       knowledge.Anchor `json:"anchor"`
}

// SHA256Hex returns the lowercase 64-character hexadecimal SHA-256 digest of the backing projection.
func (a LiftedArtifact) SHA256Hex() string {
	return hex.EncodeToString(a.SHA256[:])
}

// LiftedHyperedge represents one model invocation h_m = (Vis(m) -> Out(m)).
// Vis contains only the pre-step visible window; Out contains all co-emitted
// outputs (message + parallel tool_calls) of step m.
type LiftedHyperedge struct {
	HyperedgeID   string   `json:"hyperedge_id"`
	CallEventID   string   `json:"call_event_id"`
	ParentEventID string   `json:"parent_event_id,omitempty"`
	Vis           []string `json:"vis"`
	Out           []string `json:"out"`
	BranchState   string   `json:"branch_state"`
}

// LiftedFnEdge pairs a tool_call artifact to its matching tool_return artifact.
type LiftedFnEdge struct {
	ToolCallID       string `json:"tool_call_id"`
	CallArtifactID   string `json:"call_artifact_id"`
	ReturnArtifactID string `json:"return_artifact_id"`
	ToolName         string `json:"tool_name,omitempty"`
	BranchState      string `json:"branch_state"`
}

// LiftedDelegation links a parent tool call/return to a delegated subagent trajectory.
type LiftedDelegation struct {
	ParentCallID         string `json:"parent_call_id"`
	ParentCallArtifactID string `json:"parent_call_artifact_id"`
	ParentReturnID       string `json:"parent_return_id"`
	ChildSessionID       string `json:"child_session_id"`
	TrajectoryPath       string `json:"trajectory_path"`
}

// LiftedCheckpoint captures an organic context compaction boundary in E.
type LiftedCheckpoint struct {
	CheckpointID      string   `json:"checkpoint_id"`
	SummaryArtifactID string   `json:"summary_artifact_id"`
	SummarySHA256     [32]byte `json:"summary_sha256"`
	LastMessageRef    string   `json:"last_message_ref"`
	FirstKeptRef      string   `json:"first_kept_ref,omitempty"`
	FrontierRefs      []string `json:"frontier_refs"`
	TokensBefore      int      `json:"tokens_before,omitempty"`
	BranchState       string   `json:"branch_state"`
}

// SummarySHA256Hex returns the lowercase 64-character hex digest of SummarySHA256.
func (c LiftedCheckpoint) SummarySHA256Hex() string {
	return hex.EncodeToString(c.SummarySHA256[:])
}

// RewoundContrast holds a $0 deterministic contrastive pair extracted at a
// tree fork where an inactive rewound branch and the active branch diverged.
type RewoundContrast struct {
	ForkParentID        string                       `json:"fork_parent_id"`
	ActiveBranchRootID  string                       `json:"active_branch_root_id"`
	RewoundBranchRootID string                       `json:"rewound_branch_root_id"`
	PositiveHyperedgeID string                       `json:"positive_hyperedge_id"`
	NegativeHyperedgeID string                       `json:"negative_hyperedge_id"`
	PositiveVis         []knowledge.Anchor           `json:"positive_vis"`
	PositiveOut         []knowledge.Anchor           `json:"positive_out"`
	NegativeVis         []knowledge.Anchor           `json:"negative_vis"`
	NegativeOut         []knowledge.Anchor           `json:"negative_out"`
	Diff                knowledge.CallVisibilityDiff `json:"diff"`
}

// forkBranchRecord tracks tree metadata needed by ExtractRewoundContrasts.
type forkBranchRecord struct {
	eventID     string
	parentID    string
	hasParent   bool
	isMeta      bool
	isComp      bool
	branchState string
	postWindow  []string
}

// LiftedTrajectory is the unified (M_0, E) lifted representation produced by
// LiftATIF and LiftOrganicTreeJSONL.
type LiftedTrajectory struct {
	SourceID      string             `json:"source_id"`
	SessionID     string             `json:"session_id"`
	Format        string             `json:"format"`
	SchemaVersion string             `json:"schema_version,omitempty"`
	ActiveLeafID  string             `json:"active_leaf_id,omitempty"`
	Projections   []LiftedProjection `json:"projections"`
	Artifacts     []LiftedArtifact   `json:"artifacts"`
	Hyperedges    []LiftedHyperedge  `json:"hyperedges"`
	FnEdges       []LiftedFnEdge     `json:"fn_edges"`
	Delegations   []LiftedDelegation `json:"delegations"`
	Checkpoints   []LiftedCheckpoint `json:"checkpoints"`

	// Internal causal indices for O(V+E) Backtrace and fork contrast extraction.
	preWindowByArtifact map[string][]string
	treeRecords         []forkBranchRecord
}

// -----------------------------------------------------------------------------
// Anchor & ID Canonicalization Helpers
// -----------------------------------------------------------------------------

func isOpaqueChar(r rune) bool {
	return (r >= '0' && r <= '9') || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '_' || r == '-'
}

func sanitizeOpaqueID(raw string, prefix string) string {
	var b strings.Builder
	for _, r := range raw {
		if isOpaqueChar(r) {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	s := strings.Trim(b.String(), "_")
	if s == "" {
		sum := sha256.Sum256([]byte(raw))
		s = prefix + "_" + hex.EncodeToString(sum[:8])
	}
	if utf8.RuneCountInString(s) > knowledge.MaxOpaqueIDChars {
		sum := sha256.Sum256([]byte(raw))
		s = s[:64] + "_" + hex.EncodeToString(sum[:12])
	}
	return s
}

func canonicalSessionID(candidate, fallback string) string {
	raw := strings.TrimSpace(candidate)
	if raw == "" {
		raw = strings.TrimSpace(fallback)
	}
	if raw == "" {
		return "sess_default"
	}
	probe := knowledge.Anchor{
		Kind:       knowledge.AnchorKindSessionQuery,
		SessionID:  raw,
		StreamID:   "raw",
		ByteOffset: 0,
	}
	if err := knowledge.ValidateAnchor(probe); err == nil {
		return raw
	}
	sum := sha256.Sum256([]byte(raw))
	return "sess_" + hex.EncodeToString(sum[:12])
}

func buildArtifactAnchor(sessionID, sessionType, artifactID string, proj LiftedProjection) knowledge.Anchor {
	return knowledge.Anchor{
		Kind:        knowledge.AnchorKindSessionResult,
		ID:          sanitizeOpaqueID(artifactID, "art"),
		SessionID:   sessionID,
		SessionType: sessionType,
		StreamID:    "raw",
		ByteOffset:  int64(proj.ByteStart),
		ByteLength:  int64(proj.ByteEnd - proj.ByteStart),
		Revision:    proj.SHA256Hex(),
	}
}

// -----------------------------------------------------------------------------
// Lifter 1: Harbor ATIF-v1.8 Public Agent Trajectory Format
// -----------------------------------------------------------------------------

type atifStepWire struct {
	StepID           json.RawMessage            `json:"step_id"`
	Timestamp        string                     `json:"timestamp"`
	Source           string                     `json:"source"`
	Message          json.RawMessage            `json:"message"`
	ReasoningContent string                     `json:"reasoning_content"`
	ToolCalls        []atifToolCallWire         `json:"tool_calls"`
	Observation      *atifObservationWire       `json:"observation"`
	Extra            map[string]json.RawMessage `json:"extra"`
}

type atifToolCallWire struct {
	ToolCallID   string          `json:"tool_call_id"`
	ID           string          `json:"id"`
	FunctionName string          `json:"function_name"`
	Name         string          `json:"name"`
	Arguments    json.RawMessage `json:"arguments"`
}

type atifObservationWire struct {
	Results []atifObsResultWire `json:"results"`
}

type atifObsResultWire struct {
	SourceCallID          string          `json:"source_call_id"`
	Content               json.RawMessage `json:"content"`
	SubagentTrajectoryRef json.RawMessage `json:"subagent_trajectory_ref"`
}

type atifSubagentRefWire struct {
	SessionID      string `json:"session_id"`
	TrajectoryPath string `json:"trajectory_path"`
}

func parseFlexibleID(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return ""
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err == nil {
		return strings.TrimSpace(s)
	}
	var n json.Number
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	dec.UseNumber()
	if err := dec.Decode(&n); err == nil {
		return n.String()
	}
	return string(trimmed)
}

func parseFlexibleIDSlice(raw json.RawMessage) []string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(trimmed, &arr); err != nil {
		if single := parseFlexibleID(trimmed); single != "" {
			return []string{single}
		}
		return nil
	}
	out := make([]string, 0, len(arr))
	for _, elem := range arr {
		if id := parseFlexibleID(elem); id != "" {
			out = append(out, id)
		}
	}
	return out
}

func parseFlexibleBool(raw json.RawMessage) bool {
	var b bool
	if err := json.Unmarshal(bytes.TrimSpace(raw), &b); err == nil {
		return b
	}
	return false
}

func parseATIFTextContent(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return ""
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(trimmed, &parts); err == nil {
		var chunks []string
		for _, p := range parts {
			if p.Text != "" {
				chunks = append(chunks, p.Text)
			}
		}
		return strings.Join(chunks, "\n")
	}
	return string(trimmed)
}

func parseSubagentRefs(raw json.RawMessage) []atifSubagentRefWire {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	var list []atifSubagentRefWire
	if err := json.Unmarshal(trimmed, &list); err == nil {
		return list
	}
	var single atifSubagentRefWire
	if err := json.Unmarshal(trimmed, &single); err == nil && (single.SessionID != "" || single.TrajectoryPath != "") {
		return []atifSubagentRefWire{single}
	}
	return nil
}

type rawSpanStep struct {
	byteStart int
	byteEnd   int
	rawBytes  []byte
}

// LiftATIF parses a raw Harbor ATIF-v1.x JSON document while tracking exact
// [ByteStart, ByteEnd) byte spans of each steps[i] JSON object inside raw via
// json.Decoder.InputOffset().
func LiftATIF(sourceID string, raw []byte) (*LiftedTrajectory, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil, fmt.Errorf("%w: empty ATIF input", ErrInvalidTrace)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()

	tok, err := dec.Token()
	if err != nil {
		return nil, fmt.Errorf("%w: read root token: %v", ErrInvalidTrace, err)
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return nil, fmt.Errorf("%w: ATIF root must be a JSON object", ErrInvalidTrace)
	}

	var (
		schemaVersion string
		rawSessionID  string
		sawSteps      bool
		stepSpans     []rawSpanStep
	)

	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("%w: read root key: %v", ErrInvalidTrace, err)
		}
		key, ok := keyTok.(string)
		if !ok {
			return nil, fmt.Errorf("%w: expected string key in root object", ErrInvalidTrace)
		}

		switch key {
		case "schema_version":
			if err := dec.Decode(&schemaVersion); err != nil {
				return nil, fmt.Errorf("%w: decode schema_version: %v", ErrInvalidTrace, err)
			}
		case "session_id":
			if err := dec.Decode(&rawSessionID); err != nil {
				return nil, fmt.Errorf("%w: decode session_id: %v", ErrInvalidTrace, err)
			}
		case "steps":
			sawSteps = true
			arrTok, err := dec.Token()
			if err != nil {
				return nil, fmt.Errorf("%w: read steps array start: %v", ErrInvalidTrace, err)
			}
			if delim, ok := arrTok.(json.Delim); !ok || delim != '[' {
				return nil, fmt.Errorf("%w: steps must be a JSON array", ErrInvalidTrace)
			}
			for dec.More() {
				before := int(dec.InputOffset())
				var stepObj json.RawMessage
				if err := dec.Decode(&stepObj); err != nil {
					return nil, fmt.Errorf("%w: decode steps[%d]: %v", ErrInvalidTrace, len(stepSpans), err)
				}
				after := int(dec.InputOffset())
				start := before
				for start < after && (raw[start] == ' ' || raw[start] == '\t' || raw[start] == '\r' || raw[start] == '\n' || raw[start] == ',') {
					start++
				}
				end := start + len(stepObj)
				if start < 0 || end > len(raw) || end <= start || !bytes.Equal(raw[start:end], stepObj) {
					return nil, fmt.Errorf("%w: failed to anchor exact byte span for steps[%d] at [%d, %d)", ErrInvalidTrace, len(stepSpans), start, end)
				}
				stepSpans = append(stepSpans, rawSpanStep{
					byteStart: start,
					byteEnd:   end,
					rawBytes:  raw[start:end],
				})
			}
			endArr, err := dec.Token()
			if err != nil {
				return nil, fmt.Errorf("%w: read steps array end: %v", ErrInvalidTrace, err)
			}
			if delim, ok := endArr.(json.Delim); !ok || delim != ']' {
				return nil, fmt.Errorf("%w: malformed steps array end", ErrInvalidTrace)
			}
		default:
			var discard json.RawMessage
			if err := dec.Decode(&discard); err != nil {
				return nil, fmt.Errorf("%w: skip key %q: %v", ErrInvalidTrace, key, err)
			}
		}
	}
	if _, err := dec.Token(); err != nil && !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%w: read root closing brace: %v", ErrInvalidTrace, err)
	}

	if !strings.HasPrefix(schemaVersion, "ATIF-v1.") {
		return nil, fmt.Errorf("%w: unsupported schema_version %q (want prefix \"ATIF-v1.\")", ErrInvalidTrace, schemaVersion)
	}
	if !sawSteps {
		return nil, fmt.Errorf("%w: ATIF document missing required \"steps\" array", ErrInvalidTrace)
	}

	sessID := canonicalSessionID(rawSessionID, sourceID)
	traj := &LiftedTrajectory{
		SourceID:            sourceID,
		SessionID:           sessID,
		Format:              "ATIF",
		SchemaVersion:       schemaVersion,
		Projections:         make([]LiftedProjection, 0, len(stepSpans)),
		Artifacts:           make([]LiftedArtifact, 0, len(stepSpans)*2),
		Hyperedges:          []LiftedHyperedge{},
		FnEdges:             []LiftedFnEdge{},
		Delegations:         []LiftedDelegation{},
		Checkpoints:         []LiftedCheckpoint{},
		preWindowByArtifact: make(map[string][]string),
	}

	var (
		activeWindow    []string
		orderedStepIDs  []string
		stepArtifacts   = make(map[string][]string)
		callArtByCallID = make(map[string]LiftedArtifact)
		seenStepIDCount = make(map[string]int)
	)

	addArtifact := func(a LiftedArtifact, preWin []string) {
		traj.Artifacts = append(traj.Artifacts, a)
		traj.preWindowByArtifact[a.ArtifactID] = slices.Clone(preWin)
	}

	resolveStepRefs := func(refs []string) []string {
		var resolved []string
		seen := make(map[string]bool)
		push := func(id string) {
			if id != "" && !seen[id] {
				seen[id] = true
				resolved = append(resolved, id)
			}
		}
		for _, r := range refs {
			if arts, ok := stepArtifacts[r]; ok && len(arts) > 0 {
				for _, aid := range arts {
					push(aid)
				}
				continue
			}
			for _, a := range traj.Artifacts {
				if a.ArtifactID == r && !a.IsMeta {
					push(a.ArtifactID)
				}
			}
		}
		return resolved
	}

	for i, sp := range stepSpans {
		var step atifStepWire
		if err := json.Unmarshal(sp.rawBytes, &step); err != nil {
			return nil, fmt.Errorf("%w: unmarshal steps[%d]: %v", ErrInvalidTrace, i, err)
		}
		stepID := parseFlexibleID(step.StepID)
		if stepID == "" {
			stepID = strconv.Itoa(i + 1)
		}
		seenStepIDCount[stepID]++
		uniqueStepKey := stepID
		if seenStepIDCount[stepID] > 1 {
			uniqueStepKey = fmt.Sprintf("%s_%d", stepID, seenStepIDCount[stepID])
		}
		orderedStepIDs = append(orderedStepIDs, stepID)

		extraIsMeta := parseFlexibleBool(step.Extra["is_meta"])
		extraCompSummary := parseFlexibleBool(step.Extra["compaction_summary"])
		frontierStepIDs := parseFlexibleIDSlice(step.Extra["frontier_step_ids"])
		if len(frontierStepIDs) == 0 {
			frontierStepIDs = parseFlexibleIDSlice(step.Extra["frontier_refs"])
		}
		lastStepID := parseFlexibleID(step.Extra["last_step_id"])
		if lastStepID == "" {
			lastStepID = parseFlexibleID(step.Extra["last_message_ref"])
		}
		firstKeptStepID := parseFlexibleID(step.Extra["first_kept_step_id"])
		survivingStepIDs := parseFlexibleIDSlice(step.Extra["surviving_step_ids"])
		if len(survivingStepIDs) == 0 {
			survivingStepIDs = parseFlexibleIDSlice(step.Extra["kept_step_ids"])
		}

		isCompaction := extraCompSummary || (step.Source == "system" && (len(frontierStepIDs) > 0 || lastStepID != ""))
		isMeta := !isCompaction && (step.Source == "system" || extraIsMeta)

		projID := sanitizeOpaqueID(fmt.Sprintf("atif_step_%s", uniqueStepKey), "proj")
		digest := sha256.Sum256(sp.rawBytes)
		proj := LiftedProjection{
			ProjectionID: projID,
			SourceID:     sourceID,
			ByteStart:    sp.byteStart,
			ByteEnd:      sp.byteEnd,
			SHA256:       digest,
			Body:         string(sp.rawBytes),
			IsMeta:       isMeta,
			BranchState:  BranchActive,
		}
		traj.Projections = append(traj.Projections, proj)

		msgText := parseATIFTextContent(step.Message)

		if isCompaction {
			preWin := slices.Clone(activeWindow)
			sumArtID := sanitizeOpaqueID(fmt.Sprintf("atif_s%s_summary", uniqueStepKey), "art")
			sumArt := LiftedArtifact{
				ArtifactID:   sumArtID,
				ProjectionID: projID,
				EventID:      stepID,
				Kind:         ArtifactCompactionSummary,
				Role:         step.Source,
				Content:      msgText,
				ByteStart:    proj.ByteStart,
				ByteEnd:      proj.ByteEnd,
				SHA256:       proj.SHA256,
				IsMeta:       false,
				BranchState:  BranchActive,
				Anchor:       buildArtifactAnchor(sessID, "atif", sumArtID, proj),
			}
			addArtifact(sumArt, preWin)
			stepArtifacts[stepID] = append(stepArtifacts[stepID], sumArtID)

			// Determine surviving tail if compaction stopped at an earlier last_step_id or specified surviving steps.
			var survivingTail []string
			var compactedPrefix []string
			if len(survivingStepIDs) > 0 {
				survSet := make(map[string]bool)
				for _, aid := range resolveStepRefs(survivingStepIDs) {
					survSet[aid] = true
				}
				for _, aid := range preWin {
					if survSet[aid] {
						survivingTail = append(survivingTail, aid)
					} else {
						compactedPrefix = append(compactedPrefix, aid)
					}
				}
			} else if firstKeptStepID != "" {
				keptArts := resolveStepRefs([]string{firstKeptStepID})
				cutIdx := -1
				if len(keptArts) > 0 {
					cutIdx = slices.Index(preWin, keptArts[0])
				}
				if cutIdx >= 0 {
					compactedPrefix = preWin[:cutIdx]
					survivingTail = preWin[cutIdx:]
				} else {
					compactedPrefix = preWin
				}
			} else if lastStepID != "" {
				lastArts := resolveStepRefs([]string{lastStepID})
				cutIdx := -1
				if len(lastArts) > 0 {
					lastAid := lastArts[len(lastArts)-1]
					if idx := slices.Index(preWin, lastAid); idx >= 0 {
						cutIdx = idx + 1
					}
				}
				if cutIdx >= 0 && cutIdx <= len(preWin) {
					compactedPrefix = preWin[:cutIdx]
					survivingTail = preWin[cutIdx:]
				} else {
					compactedPrefix = preWin
				}
			} else {
				compactedPrefix = preWin
			}

			frontierRefs := resolveStepRefs(frontierStepIDs)
			if len(frontierRefs) == 0 {
				frontierRefs = slices.Clone(compactedPrefix)
			}
			lastMsgRef := ""
			if lastStepID != "" {
				if resolvedLast := resolveStepRefs([]string{lastStepID}); len(resolvedLast) > 0 {
					lastMsgRef = resolvedLast[len(resolvedLast)-1]
				}
			}
			if lastMsgRef == "" && len(compactedPrefix) > 0 {
				lastMsgRef = compactedPrefix[len(compactedPrefix)-1]
			}

			traj.Checkpoints = append(traj.Checkpoints, LiftedCheckpoint{
				CheckpointID:      sanitizeOpaqueID(fmt.Sprintf("atif_cp_%s", uniqueStepKey), "cp"),
				SummaryArtifactID: sumArtID,
				SummarySHA256:     proj.SHA256,
				LastMessageRef:    lastMsgRef,
				FirstKeptRef:      firstKeptStepID,
				FrontierRefs:      frontierRefs,
				BranchState:       BranchActive,
			})

			nextWin := make([]string, 0, 1+len(survivingTail))
			nextWin = append(nextWin, sumArtID)
			nextWin = append(nextWin, survivingTail...)
			activeWindow = nextWin
			continue
		}

		if isMeta {
			metaArtID := sanitizeOpaqueID(fmt.Sprintf("atif_s%s_meta", uniqueStepKey), "art")
			metaArt := LiftedArtifact{
				ArtifactID:   metaArtID,
				ProjectionID: projID,
				EventID:      stepID,
				Kind:         ArtifactMeta,
				Role:         step.Source,
				Content:      msgText,
				ByteStart:    proj.ByteStart,
				ByteEnd:      proj.ByteEnd,
				SHA256:       proj.SHA256,
				IsMeta:       true,
				BranchState:  BranchActive,
				Anchor:       buildArtifactAnchor(sessID, "atif", metaArtID, proj),
			}
			addArtifact(metaArt, activeWindow)
			continue
		}

		switch step.Source {
		case "user":
			preWin := slices.Clone(activeWindow)
			artID := sanitizeOpaqueID(fmt.Sprintf("atif_s%s_user", uniqueStepKey), "art")
			art := LiftedArtifact{
				ArtifactID:   artID,
				ProjectionID: projID,
				EventID:      stepID,
				Kind:         ArtifactMessage,
				Role:         "user",
				Content:      msgText,
				ByteStart:    proj.ByteStart,
				ByteEnd:      proj.ByteEnd,
				SHA256:       proj.SHA256,
				IsMeta:       false,
				BranchState:  BranchActive,
				Anchor:       buildArtifactAnchor(sessID, "atif", artID, proj),
			}
			addArtifact(art, preWin)
			stepArtifacts[stepID] = append(stepArtifacts[stepID], artID)
			activeWindow = append(activeWindow, artID)

		case "agent":
			vis := slices.Clone(activeWindow)
			out := make([]string, 0, 1+len(step.ToolCalls))

			if msgText != "" || len(step.ToolCalls) == 0 {
				msgArtID := sanitizeOpaqueID(fmt.Sprintf("atif_s%s_msg", uniqueStepKey), "art")
				msgArt := LiftedArtifact{
					ArtifactID:   msgArtID,
					ProjectionID: projID,
					EventID:      stepID,
					Kind:         ArtifactMessage,
					Role:         "agent",
					Content:      msgText,
					Thinking:     step.ReasoningContent,
					ByteStart:    proj.ByteStart,
					ByteEnd:      proj.ByteEnd,
					SHA256:       proj.SHA256,
					IsMeta:       false,
					BranchState:  BranchActive,
					Anchor:       buildArtifactAnchor(sessID, "atif", msgArtID, proj),
				}
				addArtifact(msgArt, vis)
				out = append(out, msgArtID)
				stepArtifacts[stepID] = append(stepArtifacts[stepID], msgArtID)
			}

			for tcIdx, tc := range step.ToolCalls {
				callID := strings.TrimSpace(tc.ToolCallID)
				if callID == "" {
					callID = strings.TrimSpace(tc.ID)
				}
				if callID == "" {
					callID = fmt.Sprintf("call_%s_%d", uniqueStepKey, tcIdx)
				}
				fnName := strings.TrimSpace(tc.FunctionName)
				if fnName == "" {
					fnName = strings.TrimSpace(tc.Name)
				}
				callArtID := sanitizeOpaqueID(fmt.Sprintf("atif_s%s_call_%d_%s", uniqueStepKey, tcIdx, callID), "art")
				callArt := LiftedArtifact{
					ArtifactID:   callArtID,
					ProjectionID: projID,
					EventID:      stepID,
					Kind:         ArtifactToolCall,
					Role:         "agent",
					Content:      strings.TrimSpace(string(tc.Arguments)),
					Thinking:     step.ReasoningContent,
					ToolName:     fnName,
					ToolCallID:   callID,
					ByteStart:    proj.ByteStart,
					ByteEnd:      proj.ByteEnd,
					SHA256:       proj.SHA256,
					IsMeta:       false,
					BranchState:  BranchActive,
					Anchor:       buildArtifactAnchor(sessID, "atif", callArtID, proj),
				}
				addArtifact(callArt, vis)
				out = append(out, callArtID)
				stepArtifacts[stepID] = append(stepArtifacts[stepID], callArtID)
				callArtByCallID[callID] = callArt
			}

			he := LiftedHyperedge{
				HyperedgeID: sanitizeOpaqueID(fmt.Sprintf("he_atif_s%s", uniqueStepKey), "he"),
				CallEventID: stepID,
				Vis:         vis,
				Out:         out,
				BranchState: BranchActive,
			}
			traj.Hyperedges = append(traj.Hyperedges, he)

			// Advance active window with Out(m) first, THEN append observation tool_returns
			// so parallel sibling tool calls and returns NEVER appear in Vis(m).
			activeWindow = append(activeWindow, out...)

			if step.Observation != nil {
				for rIdx, res := range step.Observation.Results {
					srcCallID := strings.TrimSpace(res.SourceCallID)
					matchedCall, hasMatch := callArtByCallID[srcCallID]
					retArtID := sanitizeOpaqueID(fmt.Sprintf("atif_s%s_ret_%d_%s", uniqueStepKey, rIdx, srcCallID), "art")
					retArt := LiftedArtifact{
						ArtifactID:   retArtID,
						ProjectionID: projID,
						EventID:      stepID,
						Kind:         ArtifactToolReturn,
						Role:         "tool",
						Content:      parseATIFTextContent(res.Content),
						ToolName:     matchedCall.ToolName,
						ToolCallID:   srcCallID,
						ByteStart:    proj.ByteStart,
						ByteEnd:      proj.ByteEnd,
						SHA256:       proj.SHA256,
						IsMeta:       false,
						BranchState:  BranchActive,
						Anchor:       buildArtifactAnchor(sessID, "atif", retArtID, proj),
					}
					addArtifact(retArt, activeWindow)
					stepArtifacts[stepID] = append(stepArtifacts[stepID], retArtID)
					activeWindow = append(activeWindow, retArtID)

					if hasMatch {
						traj.FnEdges = append(traj.FnEdges, LiftedFnEdge{
							ToolCallID:       srcCallID,
							CallArtifactID:   matchedCall.ArtifactID,
							ReturnArtifactID: retArtID,
							ToolName:         matchedCall.ToolName,
							BranchState:      BranchActive,
						})
					}

					for _, sub := range parseSubagentRefs(res.SubagentTrajectoryRef) {
						parentCallID := srcCallID
						if parentCallID == "" {
							parentCallID = matchedCall.ArtifactID
						}
						traj.Delegations = append(traj.Delegations, LiftedDelegation{
							ParentCallID:         parentCallID,
							ParentCallArtifactID: matchedCall.ArtifactID,
							ParentReturnID:       retArtID,
							ChildSessionID:       sub.SessionID,
							TrajectoryPath:       sub.TrajectoryPath,
						})
					}
				}
			}

		default:
			return nil, fmt.Errorf("%w: unsupported ATIF step source %q at steps[%d]", ErrInvalidTrace, step.Source, i)
		}
	}

	_ = orderedStepIDs
	return traj, nil
}

// -----------------------------------------------------------------------------
// Lifter 2: Organically Compacted & Rewound Tree-JSONL Coding-Agent Logs
// -----------------------------------------------------------------------------

type treeContentBlock struct {
	Type       string          `json:"type"`
	Text       string          `json:"text"`
	Thinking   string          `json:"thinking"`
	ID         string          `json:"id"`
	ToolCallID string          `json:"tool_call_id"`
	Name       string          `json:"name"`
	Arguments  json.RawMessage `json:"arguments"`
	Input      json.RawMessage `json:"input"`
}

type parsedTreeEvent struct {
	lineIdx      int
	byteStart    int
	byteEnd      int
	rawLine      []byte
	id           string
	parentID     string
	hasParentKey bool
	isTreeNode   bool
	eventType    string
	role         string
	isMeta       bool
	leafID       string
	sessionID    string
	toolCallID   string
	toolName     string
	textBlocks   []string
	thinkBlocks  []string
	toolCalls    []treeContentBlock
	summary      string
	firstKeptID  string
	frontierIDs  []string
	lastMsgID    string
	tokensBefore int
	branchState  string
}

func extractTreeContent(raw json.RawMessage) (texts []string, thinks []string, calls []treeContentBlock) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil, nil
	}
	var plain string
	if err := json.Unmarshal(trimmed, &plain); err == nil {
		if plain != "" {
			texts = append(texts, plain)
		}
		return texts, nil, nil
	}
	var blocks []treeContentBlock
	if err := json.Unmarshal(trimmed, &blocks); err == nil {
		for _, b := range blocks {
			switch b.Type {
			case "text", "":
				if b.Text != "" {
					texts = append(texts, b.Text)
				}
			case "thinking", "reasoning":
				if b.Thinking != "" {
					thinks = append(thinks, b.Thinking)
				} else if b.Text != "" {
					thinks = append(thinks, b.Text)
				}
			case "toolCall", "tool_call", "tool_use":
				if b.ID == "" {
					b.ID = b.ToolCallID
				}
				if len(b.Arguments) == 0 && len(b.Input) > 0 {
					b.Arguments = b.Input
				}
				calls = append(calls, b)
			}
		}
		return texts, thinks, calls
	}
	texts = append(texts, string(trimmed))
	return texts, nil, nil
}

func decodeOptionalString(m map[string]json.RawMessage, keys ...string) (val string, keyPresent bool) {
	for _, k := range keys {
		raw, ok := m[k]
		if !ok {
			continue
		}
		trimmed := bytes.TrimSpace(raw)
		if bytes.Equal(trimmed, []byte("null")) {
			return "", true
		}
		return parseFlexibleID(trimmed), true
	}
	return "", false
}

func decodeInt(m map[string]json.RawMessage, keys ...string) int {
	for _, k := range keys {
		raw, ok := m[k]
		if !ok {
			continue
		}
		var v int
		if err := json.Unmarshal(bytes.TrimSpace(raw), &v); err == nil {
			return v
		}
	}
	return 0
}

// LiftOrganicTreeJSONL parses line-by-line coding-agent Tree-JSONL logs,
// preserving exact [lineStart, lineEnd) byte spans and SHA-256 digests,
// partitioning active vs. inactive rewound branches, and building multi-way
// hyperedges across organic compaction checkpoints.
func LiftOrganicTreeJSONL(sourceID string, raw []byte) (*LiftedTrajectory, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil, fmt.Errorf("%w: empty Tree-JSONL input", ErrInvalidTrace)
	}

	var (
		events         []*parsedTreeEvent
		eventByID      = make(map[string]*parsedTreeEvent)
		explicitLeafID string
		detectedSessID string
		prevTreeNodeID string
	)

	offset := 0
	lineNum := 0
	for offset < len(raw) {
		nl := bytes.IndexByte(raw[offset:], '\n')
		var lineEnd int
		var nextOffset int
		if nl < 0 {
			lineEnd = len(raw)
			nextOffset = len(raw)
		} else {
			lineEnd = offset + nl
			nextOffset = offset + nl + 1
		}
		if lineEnd > offset && raw[lineEnd-1] == '\r' {
			lineEnd--
		}
		lineStart := offset
		offset = nextOffset

		if len(bytes.TrimSpace(raw[lineStart:lineEnd])) == 0 {
			continue
		}

		var obj map[string]json.RawMessage
		if err := json.Unmarshal(raw[lineStart:lineEnd], &obj); err != nil {
			return nil, fmt.Errorf("%w: invalid JSONL at line %d [%d, %d): %v", ErrInvalidTrace, lineNum+1, lineStart, lineEnd, err)
		}

		evType, _ := decodeOptionalString(obj, "type")
		evID, _ := decodeOptionalString(obj, "id")
		if evID == "" {
			evID = fmt.Sprintf("line_%d", lineNum)
		}
		parentID, hasParentKey := decodeOptionalString(obj, "parent_id", "parentId")
		leafID, _ := decodeOptionalString(obj, "leaf_id", "leafId")
		if leafID != "" {
			explicitLeafID = leafID
		}
		sessVal, _ := decodeOptionalString(obj, "session_id", "sessionId")
		if sessVal != "" && detectedSessID == "" {
			detectedSessID = sessVal
		}

		isMeta := parseFlexibleBool(obj["is_meta"]) || parseFlexibleBool(obj["isMeta"])
		role, _ := decodeOptionalString(obj, "role")
		toolCallID, _ := decodeOptionalString(obj, "tool_call_id", "toolCallId")
		toolName, _ := decodeOptionalString(obj, "tool_name", "toolName")
		contentRaw := obj["content"]

		// Support nested "message": { "role": ..., "content": ..., "toolCallId": ... } envelope.
		if nestedRaw, ok := obj["message"]; ok {
			var nested map[string]json.RawMessage
			if err := json.Unmarshal(nestedRaw, &nested); err == nil {
				if role == "" {
					role, _ = decodeOptionalString(nested, "role")
				}
				if toolCallID == "" {
					toolCallID, _ = decodeOptionalString(nested, "tool_call_id", "toolCallId")
				}
				if toolName == "" {
					toolName, _ = decodeOptionalString(nested, "tool_name", "toolName")
				}
				if len(contentRaw) == 0 {
					contentRaw = nested["content"]
				}
				if !isMeta {
					isMeta = parseFlexibleBool(nested["is_meta"]) || parseFlexibleBool(nested["isMeta"])
				}
			}
		}

		if evType == "" {
			if role != "" {
				evType = "message"
			} else if _, ok := obj["summary"]; ok {
				evType = "compaction"
			} else if leafID != "" || sessVal != "" {
				evType = "session"
			} else {
				evType = "custom_message"
			}
		}

		isControlEventType := func(t string) bool {
			switch t {
			case "session", "leaf", "custom", "model_change", "thinking_level_change", "session_info", "context_edit", "usage":
				return true
			default:
				return false
			}
		}
		isHiddenCustomMessage := false
		if evType == "custom_message" {
			if rawDisp, ok := obj["display"]; ok && bytes.Equal(bytes.TrimSpace(rawDisp), []byte("false")) {
				isHiddenCustomMessage = true
			}
			if ct, _ := decodeOptionalString(obj, "customType", "custom_type"); ct == "inline-skill" {
				isHiddenCustomMessage = true
			}
		}
		if isControlEventType(evType) || isHiddenCustomMessage || role == "system" {
			isMeta = true
		}

		isTreeNode := evType != "session" && evType != "leaf"
		if isTreeNode && !hasParentKey {
			// Linear fallback when parent_id is omitted.
			parentID = prevTreeNodeID
		}
		// If parentID references a session header rather than a tree node, treat as root "".
		if parentID != "" {
			if pEv, ok := eventByID[parentID]; ok && !pEv.isTreeNode {
				parentID = ""
			}
		}

		texts, thinks, calls := extractTreeContent(contentRaw)
		summary, _ := decodeOptionalString(obj, "summary")
		firstKeptID, _ := decodeOptionalString(obj, "first_kept_id", "firstKeptId", "firstKeptEntryId")
		lastMsgID, _ := decodeOptionalString(obj, "last_message_id", "lastMessageId")
		var frontierIDs []string
		if fRaw, ok := obj["frontier_ids"]; ok {
			frontierIDs = parseFlexibleIDSlice(fRaw)
		} else if fRaw, ok := obj["frontierIds"]; ok {
			frontierIDs = parseFlexibleIDSlice(fRaw)
		}
		tokensBefore := decodeInt(obj, "tokens_before", "tokensBefore")

		ev := &parsedTreeEvent{
			lineIdx:      lineNum,
			byteStart:    lineStart,
			byteEnd:      lineEnd,
			rawLine:      raw[lineStart:lineEnd],
			id:           evID,
			parentID:     parentID,
			hasParentKey: hasParentKey,
			isTreeNode:   isTreeNode,
			eventType:    evType,
			role:         role,
			isMeta:       isMeta,
			leafID:       leafID,
			sessionID:    sessVal,
			toolCallID:   toolCallID,
			toolName:     toolName,
			textBlocks:   texts,
			thinkBlocks:  thinks,
			toolCalls:    calls,
			summary:      summary,
			firstKeptID:  firstKeptID,
			frontierIDs:  frontierIDs,
			lastMsgID:    lastMsgID,
			tokensBefore: tokensBefore,
			branchState:  BranchInactive,
		}
		events = append(events, ev)
		eventByID[evID] = ev
		if isTreeNode {
			prevTreeNodeID = evID
		}
		lineNum++
	}

	if len(events) == 0 {
		return nil, fmt.Errorf("%w: no JSONL events found", ErrInvalidTrace)
	}

	// Determine active head leaf: explicit leaf_id header/footer, else last non-meta tree event.
	activeLeafID := explicitLeafID
	if activeLeafID != "" {
		if _, ok := eventByID[activeLeafID]; !ok {
			return nil, fmt.Errorf("%w: explicit leaf_id %q not found in JSONL events", ErrInvalidTrace, activeLeafID)
		}
	} else {
		for i := len(events) - 1; i >= 0; i-- {
			if events[i].isTreeNode && !events[i].isMeta {
				activeLeafID = events[i].id
				break
			}
		}
		if activeLeafID == "" {
			activeLeafID = events[len(events)-1].id
		}
	}

	// Compute active ancestor closure along parent_id (+ compaction first_kept_id / frontier_ids).
	activeSet := make(map[string]bool)
	queue := []string{activeLeafID}
	enqueue := func(id string) {
		if id != "" && !activeSet[id] {
			if _, ok := eventByID[id]; ok {
				activeSet[id] = true
				queue = append(queue, id)
			}
		}
	}
	activeSet[activeLeafID] = true
	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		ev := eventByID[curr]
		if ev == nil {
			continue
		}
		enqueue(ev.parentID)
		if ev.eventType == "compaction" {
			enqueue(ev.firstKeptID)
			enqueue(ev.lastMsgID)
			for _, fid := range ev.frontierIDs {
				enqueue(fid)
			}
		}
	}

	for _, ev := range events {
		if !ev.isTreeNode || activeSet[ev.id] {
			ev.branchState = BranchActive
		} else {
			ev.branchState = BranchInactive
		}
	}

	sessID := canonicalSessionID(detectedSessID, sourceID)
	traj := &LiftedTrajectory{
		SourceID:            sourceID,
		SessionID:           sessID,
		Format:              "tree_jsonl",
		ActiveLeafID:        activeLeafID,
		Projections:         make([]LiftedProjection, 0, len(events)),
		Artifacts:           make([]LiftedArtifact, 0, len(events)*2),
		Hyperedges:          []LiftedHyperedge{},
		FnEdges:             []LiftedFnEdge{},
		Delegations:         []LiftedDelegation{},
		Checkpoints:         []LiftedCheckpoint{},
		preWindowByArtifact: make(map[string][]string),
		treeRecords:         make([]forkBranchRecord, 0, len(events)),
	}

	var (
		postWindow      = make(map[string][]string, len(events))
		eventArtifacts  = make(map[string][]string, len(events))
		callArtByBranch = make(map[string]LiftedArtifact)
		artByID         = make(map[string]LiftedArtifact)
	)

	addArtifact := func(a LiftedArtifact, preWin []string) {
		traj.Artifacts = append(traj.Artifacts, a)
		artByID[a.ArtifactID] = a
		traj.preWindowByArtifact[a.ArtifactID] = slices.Clone(preWin)
		if !a.IsMeta {
			eventArtifacts[a.EventID] = append(eventArtifacts[a.EventID], a.ArtifactID)
		}
	}

	resolveEventRefs := func(ids []string) []string {
		var out []string
		seen := make(map[string]bool)
		for _, id := range ids {
			for _, aid := range eventArtifacts[id] {
				if !seen[aid] {
					seen[aid] = true
					out = append(out, aid)
				}
			}
		}
		return out
	}

	for _, ev := range events {
		projID := sanitizeOpaqueID(fmt.Sprintf("tree_%d_%s", ev.lineIdx, ev.id), "proj")
		digest := sha256.Sum256(ev.rawLine)
		proj := LiftedProjection{
			ProjectionID: projID,
			SourceID:     sourceID,
			ByteStart:    ev.byteStart,
			ByteEnd:      ev.byteEnd,
			SHA256:       digest,
			Body:         string(ev.rawLine),
			IsMeta:       ev.isMeta,
			BranchState:  ev.branchState,
		}
		traj.Projections = append(traj.Projections, proj)

		if !ev.isTreeNode {
			metaArtID := sanitizeOpaqueID(fmt.Sprintf("tree_%s_session", ev.id), "art")
			addArtifact(LiftedArtifact{
				ArtifactID:   metaArtID,
				ProjectionID: projID,
				EventID:      ev.id,
				Kind:         ArtifactMeta,
				Role:         "system",
				Content:      string(ev.rawLine),
				ByteStart:    proj.ByteStart,
				ByteEnd:      proj.ByteEnd,
				SHA256:       proj.SHA256,
				IsMeta:       true,
				BranchState:  ev.branchState,
				Anchor:       buildArtifactAnchor(sessID, "tree_jsonl", metaArtID, proj),
			}, nil)
			continue
		}

		preWin := slices.Clone(postWindow[ev.parentID])

		if ev.isMeta && ev.eventType != "compaction" {
			metaArtID := sanitizeOpaqueID(fmt.Sprintf("tree_%s_meta", ev.id), "art")
			addArtifact(LiftedArtifact{
				ArtifactID:   metaArtID,
				ProjectionID: projID,
				EventID:      ev.id,
				Kind:         ArtifactMeta,
				Role:         ev.role,
				Content:      strings.Join(ev.textBlocks, "\n"),
				ByteStart:    proj.ByteStart,
				ByteEnd:      proj.ByteEnd,
				SHA256:       proj.SHA256,
				IsMeta:       true,
				BranchState:  ev.branchState,
				Anchor:       buildArtifactAnchor(sessID, "tree_jsonl", metaArtID, proj),
			}, preWin)
			postWindow[ev.id] = preWin
			traj.treeRecords = append(traj.treeRecords, forkBranchRecord{
				eventID:     ev.id,
				parentID:    ev.parentID,
				hasParent:   ev.parentID != "",
				isMeta:      true,
				branchState: ev.branchState,
				postWindow:  slices.Clone(preWin),
			})
			continue
		}

		switch {
		case ev.eventType == "compaction":
			sumText := ev.summary
			if sumText == "" {
				sumText = strings.Join(ev.textBlocks, "\n")
			}
			sumArtID := sanitizeOpaqueID(fmt.Sprintf("tree_%s_summary", ev.id), "art")
			sumArt := LiftedArtifact{
				ArtifactID:   sumArtID,
				ProjectionID: projID,
				EventID:      ev.id,
				Kind:         ArtifactCompactionSummary,
				Role:         "system",
				Content:      sumText,
				ByteStart:    proj.ByteStart,
				ByteEnd:      proj.ByteEnd,
				SHA256:       proj.SHA256,
				IsMeta:       false,
				BranchState:  ev.branchState,
				Anchor:       buildArtifactAnchor(sessID, "tree_jsonl", sumArtID, proj),
			}
			addArtifact(sumArt, preWin)

			baseWin := preWin
			if len(baseWin) == 0 && ev.firstKeptID != "" {
				baseWin = slices.Clone(postWindow[ev.firstKeptID])
			}

			var compactedPrefix []string
			var keptTail []string
			if ev.firstKeptID != "" {
				cutIdx := -1
				for idx, aid := range baseWin {
					if artByID[aid].EventID == ev.firstKeptID {
						cutIdx = idx
						break
					}
				}
				if cutIdx < 0 {
					if fkWin, ok := postWindow[ev.firstKeptID]; ok && len(fkWin) <= len(baseWin) && slices.Equal(baseWin[:len(fkWin)], fkWin) {
						cutIdx = len(fkWin)
					}
				}
				if cutIdx >= 0 {
					compactedPrefix = baseWin[:cutIdx]
					keptTail = baseWin[cutIdx:]
				} else {
					compactedPrefix = baseWin
					keptTail = resolveEventRefs([]string{ev.firstKeptID})
				}
			} else {
				compactedPrefix = baseWin
			}

			frontierRefs := resolveEventRefs(ev.frontierIDs)
			if len(frontierRefs) == 0 {
				frontierRefs = slices.Clone(compactedPrefix)
			}
			lastMsgRef := ""
			if ev.lastMsgID != "" {
				if resolved := resolveEventRefs([]string{ev.lastMsgID}); len(resolved) > 0 {
					lastMsgRef = resolved[len(resolved)-1]
				}
			}
			if lastMsgRef == "" && len(compactedPrefix) > 0 {
				lastMsgRef = compactedPrefix[len(compactedPrefix)-1]
			}
			if lastMsgRef == "" && len(frontierRefs) > 0 {
				lastMsgRef = frontierRefs[len(frontierRefs)-1]
			}

			traj.Checkpoints = append(traj.Checkpoints, LiftedCheckpoint{
				CheckpointID:      sanitizeOpaqueID(fmt.Sprintf("tree_cp_%s", ev.id), "cp"),
				SummaryArtifactID: sumArtID,
				SummarySHA256:     proj.SHA256,
				LastMessageRef:    lastMsgRef,
				FirstKeptRef:      ev.firstKeptID,
				FrontierRefs:      frontierRefs,
				TokensBefore:      ev.tokensBefore,
				BranchState:       ev.branchState,
			})

			nextWin := make([]string, 0, 1+len(keptTail))
			nextWin = append(nextWin, sumArtID)
			nextWin = append(nextWin, keptTail...)
			postWindow[ev.id] = nextWin
			traj.treeRecords = append(traj.treeRecords, forkBranchRecord{
				eventID:     ev.id,
				parentID:    ev.parentID,
				hasParent:   ev.parentID != "",
				isComp:      true,
				branchState: ev.branchState,
				postWindow:  slices.Clone(nextWin),
			})

		case ev.role == "assistant":
			vis := slices.Clone(preWin)
			out := make([]string, 0, 1+len(ev.toolCalls))
			joinedText := strings.Join(ev.textBlocks, "\n")
			joinedThink := strings.Join(ev.thinkBlocks, "\n")

			if joinedText != "" || len(ev.toolCalls) == 0 {
				body := joinedText
				if body == "" {
					body = joinedThink
				}
				msgArtID := sanitizeOpaqueID(fmt.Sprintf("tree_%s_msg", ev.id), "art")
				msgArt := LiftedArtifact{
					ArtifactID:   msgArtID,
					ProjectionID: projID,
					EventID:      ev.id,
					Kind:         ArtifactMessage,
					Role:         "assistant",
					Content:      body,
					Thinking:     joinedThink,
					ByteStart:    proj.ByteStart,
					ByteEnd:      proj.ByteEnd,
					SHA256:       proj.SHA256,
					IsMeta:       false,
					BranchState:  ev.branchState,
					Anchor:       buildArtifactAnchor(sessID, "tree_jsonl", msgArtID, proj),
				}
				addArtifact(msgArt, vis)
				out = append(out, msgArtID)
			}

			for tcIdx, tc := range ev.toolCalls {
				callID := strings.TrimSpace(tc.ID)
				if callID == "" {
					callID = fmt.Sprintf("call_%s_%d", ev.id, tcIdx)
				}
				callArtID := sanitizeOpaqueID(fmt.Sprintf("tree_%s_call_%d_%s", ev.id, tcIdx, callID), "art")
				callArt := LiftedArtifact{
					ArtifactID:   callArtID,
					ProjectionID: projID,
					EventID:      ev.id,
					Kind:         ArtifactToolCall,
					Role:         "assistant",
					Content:      strings.TrimSpace(string(tc.Arguments)),
					Thinking:     joinedThink,
					ToolName:     tc.Name,
					ToolCallID:   callID,
					ByteStart:    proj.ByteStart,
					ByteEnd:      proj.ByteEnd,
					SHA256:       proj.SHA256,
					IsMeta:       false,
					BranchState:  ev.branchState,
					Anchor:       buildArtifactAnchor(sessID, "tree_jsonl", callArtID, proj),
				}
				addArtifact(callArt, vis)
				out = append(out, callArtID)
				callArtByBranch[ev.branchState+"\x00"+callID] = callArt
				if _, exists := callArtByBranch["*\x00"+callID]; !exists || ev.branchState == BranchActive {
					callArtByBranch["*\x00"+callID] = callArt
				}
			}

			he := LiftedHyperedge{
				HyperedgeID:   sanitizeOpaqueID(fmt.Sprintf("he_tree_%s", ev.id), "he"),
				CallEventID:   ev.id,
				ParentEventID: ev.parentID,
				Vis:           vis,
				Out:           out,
				BranchState:   ev.branchState,
			}
			traj.Hyperedges = append(traj.Hyperedges, he)

			nextWin := append(slices.Clone(vis), out...)
			postWindow[ev.id] = nextWin
			traj.treeRecords = append(traj.treeRecords, forkBranchRecord{
				eventID:     ev.id,
				parentID:    ev.parentID,
				hasParent:   ev.parentID != "",
				branchState: ev.branchState,
				postWindow:  slices.Clone(nextWin),
			})

		case ev.role == "toolResult" || ev.role == "tool":
			var matchedCall LiftedArtifact
			var hasMatch bool
			// Walk ancestor chain first so tree-scoped tool_call_id resolution is exact across forks.
			for ancID := ev.parentID; ancID != ""; {
				ancEv, ok := eventByID[ancID]
				if !ok {
					break
				}
				for _, aid := range eventArtifacts[ancID] {
					a := artByID[aid]
					if a.Kind == ArtifactToolCall && a.ToolCallID == ev.toolCallID {
						matchedCall = a
						hasMatch = true
						break
					}
				}
				if hasMatch {
					break
				}
				ancID = ancEv.parentID
			}
			if !hasMatch {
				matchedCall, hasMatch = callArtByBranch[ev.branchState+"\x00"+ev.toolCallID]
			}
			if !hasMatch {
				matchedCall, hasMatch = callArtByBranch["*\x00"+ev.toolCallID]
			}
			tName := ev.toolName
			if tName == "" {
				tName = matchedCall.ToolName
			}
			retArtID := sanitizeOpaqueID(fmt.Sprintf("tree_%s_ret_%s", ev.id, ev.toolCallID), "art")
			retArt := LiftedArtifact{
				ArtifactID:   retArtID,
				ProjectionID: projID,
				EventID:      ev.id,
				Kind:         ArtifactToolReturn,
				Role:         "toolResult",
				Content:      strings.Join(ev.textBlocks, "\n"),
				ToolName:     tName,
				ToolCallID:   ev.toolCallID,
				ByteStart:    proj.ByteStart,
				ByteEnd:      proj.ByteEnd,
				SHA256:       proj.SHA256,
				IsMeta:       false,
				BranchState:  ev.branchState,
				Anchor:       buildArtifactAnchor(sessID, "tree_jsonl", retArtID, proj),
			}
			addArtifact(retArt, preWin)

			if hasMatch {
				traj.FnEdges = append(traj.FnEdges, LiftedFnEdge{
					ToolCallID:       ev.toolCallID,
					CallArtifactID:   matchedCall.ArtifactID,
					ReturnArtifactID: retArtID,
					ToolName:         tName,
					BranchState:      ev.branchState,
				})
			}

			nextWin := append(slices.Clone(preWin), retArtID)
			postWindow[ev.id] = nextWin
			traj.treeRecords = append(traj.treeRecords, forkBranchRecord{
				eventID:     ev.id,
				parentID:    ev.parentID,
				hasParent:   ev.parentID != "",
				branchState: ev.branchState,
				postWindow:  slices.Clone(nextWin),
			})

		default:
			// User turn or non-meta custom_message turn.
			role := ev.role
			if role == "" {
				role = "user"
			}
			msgArtID := sanitizeOpaqueID(fmt.Sprintf("tree_%s_user", ev.id), "art")
			msgArt := LiftedArtifact{
				ArtifactID:   msgArtID,
				ProjectionID: projID,
				EventID:      ev.id,
				Kind:         ArtifactMessage,
				Role:         role,
				Content:      strings.Join(ev.textBlocks, "\n"),
				ByteStart:    proj.ByteStart,
				ByteEnd:      proj.ByteEnd,
				SHA256:       proj.SHA256,
				IsMeta:       false,
				BranchState:  ev.branchState,
				Anchor:       buildArtifactAnchor(sessID, "tree_jsonl", msgArtID, proj),
			}
			addArtifact(msgArt, preWin)
			nextWin := append(slices.Clone(preWin), msgArtID)
			postWindow[ev.id] = nextWin
			traj.treeRecords = append(traj.treeRecords, forkBranchRecord{
				eventID:     ev.id,
				parentID:    ev.parentID,
				hasParent:   ev.parentID != "",
				branchState: ev.branchState,
				postWindow:  slices.Clone(nextWin),
			})
		}
	}

	return traj, nil
}

// -----------------------------------------------------------------------------
// Active Causal Backtrace & Rewound Branch Contrast Extraction
// -----------------------------------------------------------------------------

// Backtrace fails closed on byte drift via VerifyProjections, then traverses
// Vis(m), FnEdges, and LiftedCheckpoint.FrontierRefs to recover active causal
// prerequisites (including pre-compaction Wave-1 tool_return nodes) while
// strictly excluding parallel siblings and inactive rewound-branch artifacts.
func (t *LiftedTrajectory) Backtrace(raw []byte, outputID string, queryEntities []string) ([]LiftedArtifact, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: nil trajectory", ErrInvalidTrace)
	}
	if err := VerifyProjections(raw, t.Projections); err != nil {
		return nil, err
	}

	artByID := make(map[string]LiftedArtifact, len(t.Artifacts))
	artIndex := make(map[string]int, len(t.Artifacts))
	for i, a := range t.Artifacts {
		artByID[a.ArtifactID] = a
		artIndex[a.ArtifactID] = i
	}

	producingHE := make(map[string]LiftedHyperedge)
	heByID := make(map[string]LiftedHyperedge, len(t.Hyperedges))
	heByEvent := make(map[string]LiftedHyperedge, len(t.Hyperedges))
	for _, he := range t.Hyperedges {
		if he.BranchState != BranchActive {
			continue
		}
		heByID[he.HyperedgeID] = he
		heByEvent[he.CallEventID] = he
		for _, oid := range he.Out {
			producingHE[oid] = he
		}
	}

	callByReturn := make(map[string]string, len(t.FnEdges))
	returnByCall := make(map[string]string, len(t.FnEdges))
	for _, fn := range t.FnEdges {
		if fn.BranchState != BranchActive {
			continue
		}
		callByReturn[fn.ReturnArtifactID] = fn.CallArtifactID
		returnByCall[fn.CallArtifactID] = fn.ReturnArtifactID
	}

	cpBySummary := make(map[string]LiftedCheckpoint, len(t.Checkpoints))
	for _, cp := range t.Checkpoints {
		if cp.BranchState != BranchActive {
			continue
		}
		cpBySummary[cp.SummaryArtifactID] = cp
	}

	// Resolve starting target (ArtifactID, HyperedgeID, or CallEventID).
	var seedIDs []string
	if startArt, ok := artByID[outputID]; ok {
		if startArt.BranchState != BranchActive {
			return nil, fmt.Errorf("%w: output artifact %q belongs to an inactive branch", ErrInvalidTrace, outputID)
		}
		seedIDs = causalPredecessors(startArt, producingHE, callByReturn, returnByCall, artIndex, cpBySummary, t.preWindowByArtifact)
	} else if he, ok := heByID[outputID]; ok {
		seedIDs = slices.Clone(he.Vis)
	} else if he, ok := heByEvent[outputID]; ok {
		seedIDs = slices.Clone(he.Vis)
	} else {
		return nil, fmt.Errorf("%w: output target %q not found on active trajectory", ErrInvalidTrace, outputID)
	}

	visited := make(map[string]bool)
	queue := make([]string, 0, len(seedIDs))
	enqueue := func(id string) {
		if id == "" || id == outputID || visited[id] {
			return
		}
		a, ok := artByID[id]
		if !ok || a.BranchState != BranchActive || a.IsMeta {
			return
		}
		visited[id] = true
		queue = append(queue, id)
	}

	for _, sid := range seedIDs {
		enqueue(sid)
	}

	for len(queue) > 0 {
		currID := queue[0]
		queue = queue[1:]
		currArt := artByID[currID]
		for _, predID := range causalPredecessors(currArt, producingHE, callByReturn, returnByCall, artIndex, cpBySummary, t.preWindowByArtifact) {
			enqueue(predID)
		}
	}

	// Clean query terms.
	var terms []string
	for _, q := range queryEntities {
		q = strings.TrimSpace(strings.ToLower(q))
		if q != "" {
			terms = append(terms, q)
		}
	}

	matchesTerms := func(a LiftedArtifact) bool {
		hayContent := strings.ToLower(a.Content)
		hayTool := strings.ToLower(a.ToolName)
		for _, term := range terms {
			if strings.Contains(hayContent, term) || (hayTool != "" && strings.Contains(hayTool, term)) {
				return true
			}
		}
		return false
	}

	selected := make(map[string]bool)
	if len(terms) == 0 {
		for id := range visited {
			selected[id] = true
		}
	} else {
		for id := range visited {
			a := artByID[id]
			if a.Kind == ArtifactCompactionSummary {
				continue
			}
			if matchesTerms(a) {
				selected[id] = true
				// If a matching tool_call's paired tool_return is also in the causal ancestor cone,
				// include that tool_return prerequisite via FnEdges.
				if a.Kind == ArtifactToolCall {
					if retID, ok := returnByCall[id]; ok && visited[retID] {
						selected[retID] = true
					}
				}
			}
		}
	}

	// Return selected active prerequisites in canonical chronological trajectory order.
	orderedIDs := make([]string, 0, len(selected))
	for id := range selected {
		orderedIDs = append(orderedIDs, id)
	}
	slices.SortFunc(orderedIDs, func(a, b string) int {
		return artIndex[a] - artIndex[b]
	})

	result := make([]LiftedArtifact, 0, len(orderedIDs))
	for _, id := range orderedIDs {
		result = append(result, artByID[id])
	}
	return result, nil
}

// BacktraceEvictedToolReturns recovers active causal tool_return prerequisites
// that were evicted from the target step's direct visible window Vis(m) (for
// example, behind one or more organic context-compaction checkpoints). Items
// already present in Vis(m) and non-tool_return prose artifacts are excluded so
// bounded recall budgets are dedicated strictly to evicted execution evidence.
func (t *LiftedTrajectory) BacktraceEvictedToolReturns(raw []byte, outputID string, queryEntities []string) ([]LiftedArtifact, error) {
	all, err := t.Backtrace(raw, outputID, queryEntities)
	if err != nil {
		return nil, err
	}

	directVis := make(map[string]bool)
	for _, he := range t.Hyperedges {
		if he.BranchState != BranchActive {
			continue
		}
		matched := he.HyperedgeID == outputID || he.CallEventID == outputID
		if !matched {
			for _, oid := range he.Out {
				if oid == outputID {
					matched = true
					break
				}
			}
		}
		if matched {
			for _, vid := range he.Vis {
				directVis[vid] = true
			}
			break
		}
	}
	if len(directVis) == 0 {
		for _, vid := range t.preWindowByArtifact[outputID] {
			directVis[vid] = true
		}
	}

	out := make([]LiftedArtifact, 0, len(all))
	for _, a := range all {
		if a.Kind == ArtifactToolReturn && !directVis[a.ArtifactID] {
			out = append(out, a)
		}
	}
	return out, nil
}

type queryTermPair struct {
	orig    string
	lower   string
	isASCII bool
}

func isASCIIStr(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			return false
		}
	}
	return true
}

func normalizeQueryTerms(queryEntities []string) []queryTermPair {
	if len(queryEntities) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(queryEntities))
	out := make([]queryTermPair, 0, len(queryEntities))
	for _, raw := range queryEntities {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			continue
		}
		low := strings.ToLower(trimmed)
		if seen[low] {
			continue
		}
		seen[low] = true
		out = append(out, queryTermPair{
			orig:    trimmed,
			lower:   low,
			isASCII: isASCIIStr(low),
		})
	}
	return out
}

func isEntityPathChar(b byte) bool {
	return (b >= 'a' && b <= 'z') ||
		(b >= 'A' && b <= 'Z') ||
		(b >= '0' && b <= '9') ||
		b == '_' || b == '.' || b == '/' || b == '-'
}

func isExactEntitySpan(s string, start, end int) bool {
	if start > 0 && isEntityPathChar(s[start-1]) {
		return false
	}
	if end < len(s) && isEntityPathChar(s[end]) {
		return false
	}
	return true
}

func findCaseInsensitiveSpan(content string, term queryTermPair) (int, int, bool, bool) {
	if term.lower == "" || len(content) == 0 {
		return 0, 0, false, false
	}
	firstStart, firstEnd := -1, -1
	scanExactNeedle := func(needle string) (int, int, bool) {
		off := 0
		for off <= len(content)-len(needle) {
			rel := strings.Index(content[off:], needle)
			if rel < 0 {
				break
			}
			s := off + rel
			e := s + len(needle)
			if firstStart < 0 {
				firstStart, firstEnd = s, e
			}
			if isExactEntitySpan(content, s, e) {
				return s, e, true
			}
			off = s + 1
		}
		return 0, 0, false
	}

	if s, e, exactOK := scanExactNeedle(term.orig); exactOK {
		return s, e, true, true
	}
	if term.orig != term.lower {
		if s, e, exactOK := scanExactNeedle(term.lower); exactOK {
			return s, e, true, true
		}
	}
	if term.isASCII {
		tLen := len(term.lower)
		if len(content) >= tLen {
			c0 := term.lower[0]
			limit := len(content) - tLen
			for i := 0; i <= limit; i++ {
				b := content[i]
				if b >= 'A' && b <= 'Z' {
					b += 'a' - 'A'
				}
				if b != c0 {
					continue
				}
				matched := true
				for j := 1; j < tLen; j++ {
					bj := content[i+j]
					if bj >= 'A' && bj <= 'Z' {
						bj += 'a' - 'A'
					}
					if bj != term.lower[j] {
						matched = false
						break
					}
				}
				if matched {
					if firstStart < 0 {
						firstStart, firstEnd = i, i+tLen
					}
					if isExactEntitySpan(content, i, i+tLen) {
						return i, i + tLen, true, true
					}
				}
			}
		}
		if firstStart >= 0 {
			return firstStart, firstEnd, false, true
		}
		return 0, 0, false, false
	}
	if firstStart >= 0 {
		return firstStart, firstEnd, false, true
	}
	// Full Unicode case-folding fallback when non-ASCII runes or multi-byte folds match.
	lowContent := strings.ToLower(content)
	lowIdx := strings.Index(lowContent, term.lower)
	if lowIdx < 0 {
		return 0, 0, false, false
	}
	lowEnd := lowIdx + len(term.lower)
	origStart := 0
	origEnd := len(content)
	lowPos := 0
	foundEnd := false
	for byteIdx, r := range content {
		if lowPos <= lowIdx {
			origStart = byteIdx
		}
		lrLen := len(strings.ToLower(string(r)))
		nextLow := lowPos + lrLen
		if !foundEnd && nextLow >= lowEnd {
			origEnd = byteIdx + utf8.RuneLen(r)
			foundEnd = true
			break
		}
		lowPos = nextLow
	}
	if origEnd < origStart {
		origEnd = len(content)
	}
	return origStart, origEnd, isExactEntitySpan(content, origStart, origEnd), true
}

func countDistinctEntityMatches(content, toolName string, terms []queryTermPair) (totalMatches int, contentMatches int, exactMatches int) {
	for _, term := range terms {
		if _, _, exact, ok := findCaseInsensitiveSpan(content, term); ok {
			totalMatches++
			contentMatches++
			if exact {
				exactMatches++
			}
			continue
		}
		if toolName != "" {
			if _, _, _, ok := findCaseInsensitiveSpan(toolName, term); ok {
				totalMatches++
			}
		}
	}
	return totalMatches, contentMatches, exactMatches
}

func evenSplitShares(total, k int) []int {
	if k <= 0 {
		return nil
	}
	if total <= 0 {
		return make([]int, k)
	}
	cum := knowledge.EvenSplitHopCaps(total, k)
	shares := make([]int, k)
	prev := 0
	for i := 0; i < k; i++ {
		shares[i] = cum[i] - prev
		prev = cum[i]
	}
	return shares
}

func waterFillCaps(demands []int, totalBudget int) []int {
	n := len(demands)
	if n == 0 {
		return nil
	}
	quotas := make([]int, n)
	if totalBudget <= 0 {
		return quotas
	}
	locked := make([]bool, n)
	rem := totalBudget
	for {
		active := make([]int, 0, n)
		for i := 0; i < n; i++ {
			if !locked[i] {
				active = append(active, i)
			}
		}
		if len(active) == 0 || rem <= 0 {
			break
		}
		shares := evenSplitShares(rem, len(active))
		anyUnder := false
		for j, idx := range active {
			if demands[idx] < shares[j] {
				anyUnder = true
				break
			}
		}
		if !anyUnder {
			for j, idx := range active {
				quotas[idx] = min(demands[idx], shares[j])
			}
			break
		}
		for j, idx := range active {
			if demands[idx] <= shares[j] {
				d := max(0, demands[idx])
				quotas[idx] = d
				locked[idx] = true
				rem -= d
			}
		}
	}
	return quotas
}

type byteSpan struct {
	start int
	end   int
}

func alignUTF8Inward(s string, start, end int) string {
	if start < 0 {
		start = 0
	}
	if end > len(s) {
		end = len(s)
	}
	for start < end && !utf8.RuneStart(s[start]) {
		start++
	}
	for end > start && end < len(s) && !utf8.RuneStart(s[end]) {
		end--
	}
	if start >= end {
		return ""
	}
	out := s[start:end]
	if !utf8.ValidString(out) {
		out = strings.ToValidUTF8(out, "")
	}
	return out
}

func centerByteWindow(contentLen, spanStart, spanEnd, width int) (int, int) {
	if width <= 0 || contentLen <= 0 {
		return 0, 0
	}
	if width >= contentLen {
		return 0, contentLen
	}
	spanLen := spanEnd - spanStart
	if spanLen >= width {
		end := min(contentLen, spanStart+width)
		return spanStart, end
	}
	pad := width - spanLen
	winStart := spanStart - pad/2
	winEnd := winStart + width
	if winStart < 0 {
		winEnd = min(contentLen, winEnd-winStart)
		winStart = 0
	}
	if winEnd > contentLen {
		winStart = max(0, winStart-(winEnd-contentLen))
		winEnd = contentLen
	}
	return winStart, winEnd
}

func excerptAroundEntities(content string, terms []queryTermPair, maxBytes int) string {
	if maxBytes <= 0 || len(content) == 0 {
		return ""
	}
	if len(content) <= maxBytes {
		if !utf8.ValidString(content) {
			return strings.ToValidUTF8(content, "")
		}
		return content
	}

	var spans []byteSpan
	for _, term := range terms {
		if s, e, _, ok := findCaseInsensitiveSpan(content, term); ok && e > s {
			spans = append(spans, byteSpan{start: s, end: e})
		}
	}

	const sep = "\n...\n"
	if len(spans) == 0 {
		if maxBytes < 32 {
			return alignUTF8Inward(content, 0, maxBytes)
		}
		avail := maxBytes - len(sep)
		headCap := avail / 2
		tailCap := avail - headCap
		head := alignUTF8Inward(content, 0, headCap)
		tail := alignUTF8Inward(content, len(content)-tailCap, len(content))
		if head == "" {
			return tail
		}
		if tail == "" {
			return head
		}
		return head + sep + tail
	}

	slices.SortFunc(spans, func(a, b byteSpan) int {
		if a.start != b.start {
			return a.start - b.start
		}
		return b.end - a.end
	})
	merged := spans[:0]
	for _, sp := range spans {
		if len(merged) > 0 && sp.start <= merged[len(merged)-1].end {
			if sp.end > merged[len(merged)-1].end {
				merged[len(merged)-1].end = sp.end
			}
		} else {
			merged = append(merged, sp)
		}
	}

	// Single contiguous window if all matched entity spans fit together inside maxBytes.
	if merged[len(merged)-1].end-merged[0].start <= maxBytes {
		ws, we := centerByteWindow(len(content), merged[0].start, merged[len(merged)-1].end, maxBytes)
		return alignUTF8Inward(content, ws, we)
	}

	// Multi-window excerpt across as many distinct entity spans as fit cleanly.
	for k := len(merged); k >= 1; k-- {
		sepBytes := (k - 1) * len(sep)
		if maxBytes <= sepBytes {
			continue
		}
		shares := evenSplitShares(maxBytes-sepBytes, k)
		if k > 1 {
			fitsAll := true
			for j := 0; j < k; j++ {
				if merged[j].end-merged[j].start > shares[j] {
					fitsAll = false
					break
				}
			}
			if !fitsAll {
				continue
			}
		}
		wins := make([]byteSpan, 0, k)
		for j := 0; j < k; j++ {
			ws, we := centerByteWindow(len(content), merged[j].start, merged[j].end, shares[j])
			if len(wins) > 0 && ws <= wins[len(wins)-1].end {
				if we > wins[len(wins)-1].end {
					wins[len(wins)-1].end = we
				}
			} else {
				wins = append(wins, byteSpan{start: ws, end: we})
			}
		}
		parts := make([]string, 0, len(wins))
		for _, w := range wins {
			if piece := alignUTF8Inward(content, w.start, w.end); piece != "" {
				parts = append(parts, piece)
			}
		}
		out := strings.Join(parts, sep)
		if len(out) <= maxBytes {
			return out
		}
	}
	return alignUTF8Inward(content, 0, maxBytes)
}

// BacktraceEvictedWithBudget enforces fail-closed M_0 verification via
// BacktraceEvictedToolReturns, partitions evicted causal tool_return
// prerequisites across active organic compaction waves, allocates wave quotas
// via water-filling over knowledge.EvenSplitHopCaps, and produces UTF-8-safe
// entity-centered excerpts for oversized tool_returns while preserving exact
// M_0 byte-span and SHA-256 provenance metadata.
func (t *LiftedTrajectory) BacktraceEvictedWithBudget(
	raw []byte,
	outputID string,
	queryEntities []string,
	byteBudget int,
) ([]LiftedArtifact, error) {
	evicted, err := t.BacktraceEvictedToolReturns(raw, outputID, queryEntities)
	if err != nil {
		return nil, err
	}
	if byteBudget <= 0 || len(evicted) == 0 {
		return []LiftedArtifact{}, nil
	}

	totalBytes := 0
	allValidUTF8 := true
	for _, a := range evicted {
		totalBytes += len(a.Content)
		if !utf8.ValidString(a.Content) {
			allValidUTF8 = false
		}
	}
	if totalBytes <= byteBudget && allValidUTF8 {
		return slices.Clone(evicted), nil
	}

	artIndex := make(map[string]int, len(t.Artifacts))
	for i, a := range t.Artifacts {
		artIndex[a.ArtifactID] = i
	}

	var cpIndices []int
	for _, cp := range t.Checkpoints {
		if cp.BranchState != BranchActive {
			continue
		}
		if idx, ok := artIndex[cp.SummaryArtifactID]; ok {
			cpIndices = append(cpIndices, idx)
		}
	}
	slices.Sort(cpIndices)

	terms := normalizeQueryTerms(queryEntities)

	type scoredItem struct {
		evIdx          int
		trajIdx        int
		waveID         int
		totalMatches   int
		contentMatches int
		exactMatches   int
		art            LiftedArtifact
	}

	byWave := make(map[int][]scoredItem)
	var waveOrder []int
	for evIdx, a := range evicted {
		tIdx := artIndex[a.ArtifactID]
		w := 0
		for w < len(cpIndices) && tIdx >= cpIndices[w] {
			w++
		}
		if _, exists := byWave[w]; !exists {
			waveOrder = append(waveOrder, w)
		}
		totM, cntM, exM := countDistinctEntityMatches(a.Content, a.ToolName, terms)
		byWave[w] = append(byWave[w], scoredItem{
			evIdx:          evIdx,
			trajIdx:        tIdx,
			waveID:         w,
			totalMatches:   totM,
			contentMatches: cntM,
			exactMatches:   exM,
			art:            a,
		})
	}
	slices.Sort(waveOrder)

	kWaves := len(waveOrder)
	waveDemands := make([]int, kWaves)
	for wi, w := range waveOrder {
		sum := 0
		for _, it := range byWave[w] {
			sum += len(it.art.Content)
		}
		waveDemands[wi] = sum
	}
	waveQuotas := waterFillCaps(waveDemands, byteBudget)

	cmpPriority := func(a, b scoredItem) int {
		if a.totalMatches != b.totalMatches {
			return b.totalMatches - a.totalMatches
		}
		if a.contentMatches != b.contentMatches {
			return b.contentMatches - a.contentMatches
		}
		if a.exactMatches != b.exactMatches {
			return b.exactMatches - a.exactMatches
		}
		return b.trajIdx - a.trajIdx
	}

	selectedByEvIdx := make(map[int]LiftedArtifact, len(evicted))
	usedBytes := 0

	for wi, w := range waveOrder {
		quota := waveQuotas[wi]
		if quota <= 0 {
			continue
		}
		items := slices.Clone(byWave[w])
		slices.SortFunc(items, cmpPriority)

		minExcerpt := 512
		if quota < 1024 {
			minExcerpt = min(quota, 256)
		}

		admitted := make([]scoredItem, 0, len(items))
		admitted = append(admitted, items[0])
		committed := min(len(items[0].art.Content), minExcerpt)
		for j := 1; j < len(items); j++ {
			need := min(len(items[j].art.Content), minExcerpt)
			if committed+need <= quota {
				admitted = append(admitted, items[j])
				committed += need
			}
		}

		itemDemands := make([]int, len(admitted))
		for j, it := range admitted {
			itemDemands[j] = len(it.art.Content)
		}
		itemCaps := waterFillCaps(itemDemands, quota)

		for j, it := range admitted {
			capBytes := itemCaps[j]
			if capBytes <= 0 && len(it.art.Content) > 0 {
				continue
			}
			chosen := it.art
			if len(chosen.Content) > capBytes {
				chosen.Content = excerptAroundEntities(chosen.Content, terms, capBytes)
			} else if !utf8.ValidString(chosen.Content) {
				chosen.Content = strings.ToValidUTF8(chosen.Content, "")
			}
			selectedByEvIdx[it.evIdx] = chosen
			usedBytes += len(chosen.Content)
		}
	}

	// Top up any residual slack with unselected matching items that fit cleanly.
	rem := byteBudget - usedBytes
	if rem > 0 && len(selectedByEvIdx) < len(evicted) {
		var leftover []scoredItem
		for _, w := range waveOrder {
			for _, it := range byWave[w] {
				if _, ok := selectedByEvIdx[it.evIdx]; !ok {
					leftover = append(leftover, it)
				}
			}
		}
		slices.SortFunc(leftover, cmpPriority)
		for _, it := range leftover {
			if rem <= 0 {
				break
			}
			d := len(it.art.Content)
			if d <= rem {
				chosen := it.art
				if !utf8.ValidString(chosen.Content) {
					chosen.Content = strings.ToValidUTF8(chosen.Content, "")
				}
				selectedByEvIdx[it.evIdx] = chosen
				usedBytes += len(chosen.Content)
				rem -= len(chosen.Content)
			} else if rem >= 256 && it.contentMatches > 0 {
				chosen := it.art
				chosen.Content = excerptAroundEntities(chosen.Content, terms, min(rem, 512))
				if len(chosen.Content) > 0 && len(chosen.Content) <= rem {
					selectedByEvIdx[it.evIdx] = chosen
					usedBytes += len(chosen.Content)
					rem -= len(chosen.Content)
				}
			}
		}
	}

	out := make([]LiftedArtifact, 0, len(selectedByEvIdx))
	for evIdx := 0; evIdx < len(evicted); evIdx++ {
		if a, ok := selectedByEvIdx[evIdx]; ok {
			out = append(out, a)
		}
	}
	return out, nil
}

// causalPredecessors computes the 1-hop sibling-isolated backward causal links:
//   - agent/assistant output o in Out(h_m) -> Vis(h_m) (never parallel siblings in Out(h_m))
//   - tool_return r -> FnEdge(r).CallArtifactID (never sibling tool_returns)
//   - compaction_summary c -> Checkpoint(c).FrontierRefs U {LastMessageRef}
//   - user/custom message u -> preWindow[u]
func causalPredecessors(
	a LiftedArtifact,
	producingHE map[string]LiftedHyperedge,
	callByReturn map[string]string,
	returnByCall map[string]string,
	artIndex map[string]int,
	cpBySummary map[string]LiftedCheckpoint,
	preWindow map[string][]string,
) []string {
	switch a.Kind {
	case ArtifactCompactionSummary:
		cp, ok := cpBySummary[a.ArtifactID]
		if !ok {
			return nil
		}
		cpIdx := artIndex[a.ArtifactID]
		preds := make([]string, 0, len(cp.FrontierRefs)+2)
		for _, ref := range cp.FrontierRefs {
			preds = append(preds, ref)
			if retID, hasRet := returnByCall[ref]; hasRet && artIndex[retID] < cpIdx {
				preds = append(preds, retID)
			}
		}
		if cp.LastMessageRef != "" {
			preds = append(preds, cp.LastMessageRef)
			if retID, hasRet := returnByCall[cp.LastMessageRef]; hasRet && artIndex[retID] < cpIdx {
				preds = append(preds, retID)
			}
		}
		return preds
	case ArtifactToolReturn:
		if callID, ok := callByReturn[a.ArtifactID]; ok {
			return []string{callID}
		}
		return nil
	default:
		if he, ok := producingHE[a.ArtifactID]; ok {
			return he.Vis
		}
		return preWindow[a.ArtifactID]
	}
}

// ExtractRewoundContrasts finds every fork point where an inactive rewound
// branch and the active branch diverged from the same parent_id, resolves
// their visibility and output anchors, and invokes knowledge.DiffCallVisibility
// to yield $0 deterministic contrastive pairs.
func (t *LiftedTrajectory) ExtractRewoundContrasts() ([]RewoundContrast, error) {
	if t == nil || len(t.treeRecords) == 0 {
		return []RewoundContrast{}, nil
	}

	artByID := make(map[string]LiftedArtifact, len(t.Artifacts))
	for _, a := range t.Artifacts {
		artByID[a.ArtifactID] = a
	}

	heByEvent := make(map[string]LiftedHyperedge, len(t.Hyperedges))
	for _, he := range t.Hyperedges {
		heByEvent[he.CallEventID] = he
	}

	recByID := make(map[string]forkBranchRecord, len(t.treeRecords))
	childrenByParent := make(map[string][]string)
	var parentOrder []string
	seenParent := make(map[string]bool)

	for _, rec := range t.treeRecords {
		recByID[rec.eventID] = rec
		if !seenParent[rec.parentID] {
			seenParent[rec.parentID] = true
			parentOrder = append(parentOrder, rec.parentID)
		}
		childrenByParent[rec.parentID] = append(childrenByParent[rec.parentID], rec.eventID)
	}

	// hasOrganicNode reports whether the subtree rooted at rootID has at least one non-meta node.
	var hasOrganicNode func(id string) bool
	hasOrganicNode = func(id string) bool {
		r, ok := recByID[id]
		if !ok {
			return false
		}
		if !r.isMeta {
			return true
		}
		for _, ch := range childrenByParent[id] {
			if hasOrganicNode(ch) {
				return true
			}
		}
		return false
	}

	// collectInactiveChain walks down the deepest/latest inactive branch path from rootID.
	collectInactiveChain := func(rootID string) ([]LiftedHyperedge, []string) {
		var hes []LiftedHyperedge
		lastWin := recByID[rootID].postWindow
		curr := rootID
		for curr != "" {
			r := recByID[curr]
			if !r.isMeta {
				lastWin = r.postWindow
			}
			if he, ok := heByEvent[curr]; ok {
				hes = append(hes, he)
			}
			var nextChild string
			for _, ch := range childrenByParent[curr] {
				if recByID[ch].branchState == BranchInactive && hasOrganicNode(ch) {
					nextChild = ch // latest organic child along this inactive attempt
				}
			}
			curr = nextChild
		}
		return hes, lastWin
	}

	// collectActiveSegment walks along the active branch from activeChildID up to
	// (but stopping before, once at least one hyperedge is collected) any later compaction.
	collectActiveSegment := func(activeChildID string) ([]LiftedHyperedge, []string) {
		var hes []LiftedHyperedge
		lastWin := recByID[activeChildID].postWindow
		curr := activeChildID
		for curr != "" {
			r := recByID[curr]
			if r.isComp && len(hes) > 0 {
				break
			}
			if !r.isMeta {
				lastWin = r.postWindow
			}
			if he, ok := heByEvent[curr]; ok {
				hes = append(hes, he)
			}
			var nextActive string
			for _, ch := range childrenByParent[curr] {
				if recByID[ch].branchState == BranchActive {
					nextActive = ch
					break
				}
			}
			curr = nextActive
		}
		return hes, lastWin
	}

	toAnchors := func(artIDs []string) []knowledge.Anchor {
		anchors := make([]knowledge.Anchor, 0, len(artIDs))
		for _, id := range artIDs {
			if a, ok := artByID[id]; ok && !a.IsMeta {
				anchors = append(anchors, a.Anchor)
			}
		}
		return anchors
	}

	var contrasts []RewoundContrast
	for _, parentID := range parentOrder {
		children := childrenByParent[parentID]
		var activeChild string
		var inactiveChildren []string
		for _, cid := range children {
			r := recByID[cid]
			if r.branchState == BranchActive && hasOrganicNode(cid) {
				activeChild = cid
			} else if r.branchState == BranchInactive && hasOrganicNode(cid) {
				inactiveChildren = append(inactiveChildren, cid)
			}
		}
		if activeChild == "" || len(inactiveChildren) == 0 {
			continue
		}

		posHEs, posFallbackWin := collectActiveSegment(activeChild)
		var posHEID string
		var posVis, posOut []knowledge.Anchor
		if len(posHEs) > 0 {
			chosenPos := posHEs[len(posHEs)-1]
			posHEID = chosenPos.HyperedgeID
			posVis = toAnchors(chosenPos.Vis)
			posOut = toAnchors(chosenPos.Out)
		} else {
			posVis = toAnchors(posFallbackWin)
			posOut = []knowledge.Anchor{}
		}

		for _, negRoot := range inactiveChildren {
			negHEs, negFallbackWin := collectInactiveChain(negRoot)
			var negHEID string
			var negVis, negOut []knowledge.Anchor
			if len(negHEs) > 0 {
				chosenNeg := negHEs[len(negHEs)-1]
				negHEID = chosenNeg.HyperedgeID
				negVis = toAnchors(chosenNeg.Vis)
				negOut = toAnchors(chosenNeg.Out)
			} else {
				negVis = toAnchors(negFallbackWin)
				negOut = []knowledge.Anchor{}
			}

			diff, err := knowledge.DiffCallVisibility(posVis, posOut, negVis, negOut)
			if err != nil {
				return nil, err
			}
			contrasts = append(contrasts, RewoundContrast{
				ForkParentID:        parentID,
				ActiveBranchRootID:  activeChild,
				RewoundBranchRootID: negRoot,
				PositiveHyperedgeID: posHEID,
				NegativeHyperedgeID: negHEID,
				PositiveVis:         posVis,
				PositiveOut:         posOut,
				NegativeVis:         negVis,
				NegativeOut:         negOut,
				Diff:                diff,
			})
		}
	}

	return contrasts, nil
}
