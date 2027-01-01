package pgstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/jackc/pgx/v5"
)

// HGKind names the immutable artifact kinds of an Agent Session Hypergraph E (Section 2.1, Def. 1).
type HGKind string

const (
	HGMessage    HGKind = "message"
	HGToolCall   HGKind = "tool_call"
	HGToolReturn HGKind = "tool_return"
	HGCheckpoint HGKind = "checkpoint"
	HGToolSchema HGKind = "tool_schema"
)

// HGArtifact is one vertex v in V_E.
type HGArtifact struct {
	ID           string   `json:"id"`
	Kind         HGKind   `json:"kind"`
	Step         int      `json:"step"`
	Body         string   `json:"body"`
	Entities     []string `json:"entities,omitempty"`
	ProjectionID string   `json:"projection_id,omitempty"`
}

// FnEdge is a paired function edge (c -> r_c) in F_E.
type FnEdge struct {
	CallID   string `json:"call_id"`
	ReturnID string `json:"return_id"`
}

// Hyperedge is h_m = (Vis(m) -> Out(m)) in H_E, with optional paired tool-return edges F_E.
// Callers may specify either Vis (explicit artifact IDs, auto-compacted when beneficial) or
// VisSpec (O(1) incremental shared-prefix + delta specification), but not both.
type Hyperedge struct {
	ID          string            `json:"id"`
	Step        int               `json:"step"`
	BranchState string            `json:"branch_state,omitempty"`
	Vis         []string          `json:"vis"`
	VisSpec     *HyperedgeVisSpec `json:"vis_spec,omitempty"`
	Out         []string          `json:"out"`
	FnEdges     []FnEdge          `json:"fn_edges,omitempty"`
}

// RewoundBranchContrast captures the provenance-verified structural contrast between an inactive
// rewound branch hyperedge and a diverging active branch hyperedge sharing a visible prefix.
type RewoundBranchContrast struct {
	InactiveEdgeID   string   `json:"inactive_edge_id"`
	ActiveEdgeID     string   `json:"active_edge_id"`
	SharedVisIDs     []string `json:"shared_vis_ids"`
	ActiveOnlyVisIDs []string `json:"active_only_vis_ids"`
	InactiveOutIDs   []string `json:"inactive_out_ids"`
	ActiveOutIDs     []string `json:"active_out_ids"`
}

// Delegation links a parent session's paired (tool_call -> tool_return) invocation to the
// delegated subagent session's terminal artifact in pm_hg_delegations.
type Delegation struct {
	ParentSessionID string `json:"parent_session_id"`
	ParentCallID    string `json:"parent_call_id"`
	ParentReturnID  string `json:"parent_return_id"`
	ChildSessionID  string `json:"child_session_id"`
	ChildTerminalID string `json:"child_terminal_id"`
}

// ScopedHGArtifact pairs an immutable session artifact with its owning session ID and delegation depth.
type ScopedHGArtifact struct {
	SessionID string     `json:"session_id"`
	Depth     int        `json:"depth"`
	Artifact  HGArtifact `json:"artifact"`
}

// ChildBacktraceResult records one delegated child-session backtrace expanded during BacktraceHierarchical.
type ChildBacktraceResult struct {
	ParentSessionID string       `json:"parent_session_id"`
	ParentCallID    string       `json:"parent_call_id"`
	ParentReturnID  string       `json:"parent_return_id"`
	ChildSessionID  string       `json:"child_session_id"`
	ChildTerminalID string       `json:"child_terminal_id"`
	Depth           int          `json:"depth"`
	ProducingEdgeID string       `json:"producing_edge_id"`
	Selected        []HGArtifact `json:"selected"`
}

// HierarchicalBacktraceResult holds the provenance-verified parent and delegated child evidence
// gathered by BacktraceHierarchical inside one REPEATABLE READ snapshot.
type HierarchicalBacktraceResult struct {
	SessionID        string                 `json:"session_id"`
	OutputArtifactID string                 `json:"output_artifact_id"`
	ProducingEdgeID  string                 `json:"producing_edge_id"`
	ParentSelected   []HGArtifact           `json:"parent_selected"`
	Children         []ChildBacktraceResult `json:"children,omitempty"`
	Selected         []ScopedHGArtifact     `json:"selected"`
	TotalBytes       int                    `json:"total_bytes"`
}

// ErrDelegationCycle is returned when BacktraceHierarchical detects a cycle across pm_hg_delegations.
var ErrDelegationCycle = errors.New("pgstore: delegation cycle detected")

// Checkpoint records context compaction metadata without losing graph ancestry (Section 2.1).
type Checkpoint struct {
	ID                  string   `json:"id"`
	Revision            int      `json:"revision"`
	PrevCheckpointID    string   `json:"prev_checkpoint_id,omitempty"`
	SummaryArtifactID   string   `json:"summary_artifact_id"`
	SummarySHA256       []byte   `json:"summary_sha256"`
	CoveredSubgraphHash []byte   `json:"covered_subgraph_sha256"`
	LastMessageRef      string   `json:"last_message_ref"`
	FrontierRefs        []string `json:"frontier_refs,omitempty"`
}

// BacktraceResult holds the ordered, provenance-checked session artifacts selected by Backtrace.
type BacktraceResult struct {
	OutputArtifactID string       `json:"output_artifact_id"`
	ProducingEdgeID  string       `json:"producing_edge_id"`
	Selected         []HGArtifact `json:"selected"`
	TotalBytes       int          `json:"total_bytes"`
}

// ErrCheckpointIntegrity is returned when a compaction checkpoint's summary digest mismatches.
var ErrCheckpointIntegrity = errors.New("pgstore: checkpoint summary SHA-256 mismatch")

// PutArtifact appends an immutable session artifact v in V_E.
func (s *Store) PutArtifact(ctx context.Context, scope, session string, a HGArtifact) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	if session == "" || a.ID == "" {
		return errors.New("pgstore: empty session or artifact id")
	}
	if a.Step < 0 {
		return fmt.Errorf("pgstore: negative artifact step %d", a.Step)
	}
	switch a.Kind {
	case HGMessage, HGToolCall, HGToolReturn, HGCheckpoint, HGToolSchema:
	default:
		return fmt.Errorf("pgstore: unknown artifact kind %q", a.Kind)
	}
	ents := normalizeEntities(a.Entities)
	var projID any
	if a.ProjectionID != "" {
		projID = a.ProjectionID
	}
	return s.putArtifactContentAware(ctx, scope, session, a, ents, projID)
}

type hgMeta struct {
	kind HGKind
	step int
}

func loadHGMeta(ctx context.Context, tx pgx.Tx, scope, session string, ids []string) (map[string]hgMeta, error) {
	if len(ids) == 0 {
		return map[string]hgMeta{}, nil
	}
	rows, err := tx.Query(ctx, `SELECT artifact_id, kind, step_idx FROM pm_hg_artifacts
		WHERE scope = $1 AND session_id = $2 AND artifact_id = ANY($3)`, scope, session, ids)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make(map[string]hgMeta, len(ids))
	for rows.Next() {
		var id, kind string
		var step int
		if err := rows.Scan(&id, &kind, &step); err != nil {
			return nil, err
		}
		out[id] = hgMeta{kind: HGKind(kind), step: step}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// AppendHyperedge appends h_m = (Vis(m) -> Out(m)) and any paired function edges (c -> r_c) in one
// transaction, enforcing WellFormedHypergraph causal ordering (SmashFormal.Hypergraph):
//   - pos(a) = 2*a.Step + 1 for tool_return, 2*a.Step otherwise; emitPos(h) = 2*h.Step
//   - vis_before_emit: every v in Vis(m) has v.Step < h.Step (so pos(v) < emitPos(h))
//   - outs_at_emit:    every o in Out(m) has o.Step == h.Step, kind in {message, tool_call}, and a unique producing edge
//   - func_monotone:   every (c -> r) in FnEdges pairs a unique tool_call c in Out(m) to a unique tool_return r with r.Step >= c.Step (pos(c) < pos(r))
func (s *Store) AppendHyperedge(ctx context.Context, scope, session string, h Hyperedge) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	if session == "" || h.ID == "" || len(h.Out) == 0 {
		return errors.New("pgstore: hyperedge requires non-empty session, id, and Out(m)")
	}
	if h.Step < 0 {
		return fmt.Errorf("pgstore: negative hyperedge step %d", h.Step)
	}
	branchState, err := normalizeBranchState(h.BranchState)
	if err != nil {
		return fmt.Errorf("hyperedge %s: %w", h.ID, err)
	}

	if h.VisSpec != nil && len(h.Vis) > 0 {
		return errors.New("pgstore: hyperedge cannot specify both Vis and VisSpec")
	}

	var visList, addList, delList, outList []string
	seenVis := map[string]bool{}
	for _, v := range h.Vis {
		if v == "" {
			return errors.New("pgstore: empty artifact id in Vis(m)")
		}
		if !seenVis[v] {
			seenVis[v] = true
			visList = append(visList, v)
		}
	}
	seenAdd := map[string]bool{}
	seenDel := map[string]bool{}
	var specBase string
	var specIncludeBaseOut bool
	if h.VisSpec != nil {
		specBase = h.VisSpec.BaseEdgeID
		specIncludeBaseOut = h.VisSpec.IncludeBaseOut
		if specBase == "" && (specIncludeBaseOut || len(h.VisSpec.Del) > 0) {
			return errors.New("pgstore: VisSpec with include_base_out or del requires non-empty base_edge_id")
		}
		if specBase != "" && specBase == h.ID {
			return fmt.Errorf("pgstore: VisSpec base_edge_id %s cannot reference itself", specBase)
		}
		for _, a := range h.VisSpec.Add {
			if a == "" {
				return errors.New("pgstore: empty artifact id in VisSpec.Add")
			}
			if !seenAdd[a] {
				seenAdd[a] = true
				addList = append(addList, a)
			}
		}
		for _, d := range h.VisSpec.Del {
			if d == "" {
				return errors.New("pgstore: empty artifact id in VisSpec.Del")
			}
			if seenAdd[d] {
				return fmt.Errorf("pgstore: artifact %s cannot appear in both VisSpec.Add and VisSpec.Del", d)
			}
			if !seenDel[d] {
				seenDel[d] = true
				delList = append(delList, d)
			}
		}
		if specBase == "" {
			// Degenerate VisSpec with no base: treat Add as explicit Vis list.
			visList = addList
			seenVis = seenAdd
			addList = nil
			seenAdd = map[string]bool{}
		}
	}
	seenOut := map[string]bool{}
	for _, o := range h.Out {
		if o == "" {
			return errors.New("pgstore: empty artifact id in Out(m)")
		}
		if seenVis[o] || seenAdd[o] {
			return fmt.Errorf("pgstore: artifact %s cannot appear in both Vis(m) and Out(m)", o)
		}
		if !seenOut[o] {
			seenOut[o] = true
			outList = append(outList, o)
		}
	}
	if len(outList) == 0 {
		return errors.New("pgstore: hyperedge requires non-empty Out(m)")
	}

	lookupSet := map[string]bool{}
	for _, id := range visList {
		lookupSet[id] = true
	}
	for _, id := range addList {
		lookupSet[id] = true
	}
	for _, id := range delList {
		lookupSet[id] = true
	}
	for _, id := range outList {
		lookupSet[id] = true
	}
	seenCall := map[string]bool{}
	seenRet := map[string]bool{}
	for _, fe := range h.FnEdges {
		if fe.CallID == "" || fe.ReturnID == "" {
			return errors.New("pgstore: fn_edge requires non-empty call_id and return_id")
		}
		if !seenOut[fe.CallID] {
			return fmt.Errorf("pgstore: fn_edge call %s is not in Out(%s)", fe.CallID, h.ID)
		}
		if seenCall[fe.CallID] {
			return fmt.Errorf("pgstore: duplicate fn_edge for call %s", fe.CallID)
		}
		if seenRet[fe.ReturnID] {
			return fmt.Errorf("pgstore: duplicate fn_edge for return %s", fe.ReturnID)
		}
		seenCall[fe.CallID] = true
		seenRet[fe.ReturnID] = true
		lookupSet[fe.CallID] = true
		lookupSet[fe.ReturnID] = true
	}

	allIDs := make([]string, 0, len(lookupSet))
	for id := range lookupSet {
		allIDs = append(allIDs, id)
	}

	tx, err := s.exec().Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)

	meta, err := loadHGMeta(ctx, tx, scope, session, allIDs)
	if err != nil {
		return err
	}
	for _, v := range visList {
		m, ok := meta[v]
		if !ok {
			return fmt.Errorf("pgstore: Vis artifact %s not found", v)
		}
		if m.step >= h.Step {
			return fmt.Errorf("pgstore: Vis artifact %s at step %d violates causal order for hyperedge %s at step %d", v, m.step, h.ID, h.Step)
		}
	}
	for _, a := range addList {
		m, ok := meta[a]
		if !ok {
			return fmt.Errorf("pgstore: VisSpec.Add artifact %s not found", a)
		}
		if m.step >= h.Step {
			return fmt.Errorf("pgstore: VisSpec.Add artifact %s at step %d violates causal order for hyperedge %s at step %d", a, m.step, h.ID, h.Step)
		}
	}
	for _, d := range delList {
		m, ok := meta[d]
		if !ok {
			return fmt.Errorf("pgstore: VisSpec.Del artifact %s not found", d)
		}
		if m.step >= h.Step {
			return fmt.Errorf("pgstore: VisSpec.Del artifact %s at step %d violates causal order for hyperedge %s at step %d", d, m.step, h.ID, h.Step)
		}
	}
	if specBase != "" {
		var baseStep int
		if err := tx.QueryRow(ctx, `SELECT step_idx FROM pm_hg_hyperedges WHERE scope = $1 AND session_id = $2 AND edge_id = $3`,
			scope, session, specBase).Scan(&baseStep); err != nil {
			return fmt.Errorf("pgstore: VisSpec base_edge_id %s: %w", specBase, err)
		}
		if baseStep >= h.Step {
			return fmt.Errorf("pgstore: VisSpec base_edge_id %s at step %d violates causal order for hyperedge %s at step %d", specBase, baseStep, h.ID, h.Step)
		}
	}
	for _, o := range outList {
		m, ok := meta[o]
		if !ok {
			return fmt.Errorf("pgstore: Out artifact %s not found", o)
		}
		if m.kind != HGMessage && m.kind != HGToolCall {
			return fmt.Errorf("pgstore: Out artifact %s has kind %q; want %q or %q", o, m.kind, HGMessage, HGToolCall)
		}
		if m.step != h.Step {
			return fmt.Errorf("pgstore: Out artifact %s has step %d, want hyperedge step %d", o, m.step, h.Step)
		}
	}
	for _, fe := range h.FnEdges {
		cm, ok := meta[fe.CallID]
		if !ok {
			return fmt.Errorf("pgstore: fn_edge call %s not found", fe.CallID)
		}
		if cm.kind != HGToolCall {
			return fmt.Errorf("pgstore: fn_edge call %s has kind %q, want %q", fe.CallID, cm.kind, HGToolCall)
		}
		rm, ok := meta[fe.ReturnID]
		if !ok {
			return fmt.Errorf("pgstore: fn_edge return %s not found", fe.ReturnID)
		}
		if rm.kind != HGToolReturn {
			return fmt.Errorf("pgstore: fn_edge return %s has kind %q, want %q", fe.ReturnID, rm.kind, HGToolReturn)
		}
		if rm.step < cm.step {
			return fmt.Errorf("pgstore: fn_edge return %s at step %d precedes call %s at step %d", fe.ReturnID, rm.step, fe.CallID, cm.step)
		}
	}

	if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_hyperedges (scope, session_id, edge_id, step_idx, branch_state) VALUES ($1, $2, $3, $4, $5)`,
		scope, session, h.ID, h.Step, branchState); err != nil {
		return err
	}

	useCompact := !s.CompactVisDisabled()
	if useCompact {
		hasCompact, err := hasCompactVisTablesTx(ctx, tx)
		if err != nil {
			return err
		}
		useCompact = hasCompact
	}

	var chosenSpec *HyperedgeVisSpec
	if specBase != "" {
		if useCompact {
			chosenSpec = &HyperedgeVisSpec{
				BaseEdgeID:     specBase,
				IncludeBaseOut: specIncludeBaseOut,
				Add:            addList,
				Del:            delList,
			}
		} else {
			// Legacy / pre-upgrade / rollback mode: materialize exact Vis(m) into pm_hg_vis.
			baseMap, err := loadHyperedgeVisTx(ctx, tx, scope, session, []string{specBase})
			if err != nil {
				return err
			}
			eff := map[string]struct{}{}
			for _, a := range baseMap[specBase] {
				eff[a] = struct{}{}
			}
			if specIncludeBaseOut {
				oRows, err := tx.Query(ctx, `SELECT artifact_id FROM pm_hg_out WHERE scope = $1 AND session_id = $2 AND edge_id = $3`,
					scope, session, specBase)
				if err != nil {
					return err
				}
				for oRows.Next() {
					var oa string
					if err := oRows.Scan(&oa); err != nil {
						oRows.Close()
						return err
					}
					eff[oa] = struct{}{}
				}
				oRows.Close()
				if err := oRows.Err(); err != nil {
					return err
				}
			}
			for _, d := range delList {
				delete(eff, d)
			}
			for _, a := range addList {
				eff[a] = struct{}{}
			}
			visList = make([]string, 0, len(eff))
			for a := range eff {
				visList = append(visList, a)
			}
			sort.Strings(visList)
		}
	} else if useCompact && len(visList) > 1 {
		best, err := chooseBestCompactSpecTx(ctx, tx, scope, session, h.Step, branchState, visList)
		if err != nil {
			return err
		}
		chosenSpec = best
	}

	if chosenSpec != nil {
		if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_vis_specs (scope, session_id, edge_id, base_edge_id, include_base_out) VALUES ($1, $2, $3, $4, $5)`,
			scope, session, h.ID, chosenSpec.BaseEdgeID, chosenSpec.IncludeBaseOut); err != nil {
			return err
		}
		totalDeltas := len(chosenSpec.Add) + len(chosenSpec.Del)
		if totalDeltas > 0 {
			dArts := make([]string, 0, totalDeltas)
			dOps := make([]string, 0, totalDeltas)
			for _, a := range chosenSpec.Add {
				dArts = append(dArts, a)
				dOps = append(dOps, "add")
			}
			for _, d := range chosenSpec.Del {
				dArts = append(dArts, d)
				dOps = append(dOps, "del")
			}
			if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_vis_deltas (scope, session_id, edge_id, artifact_id, op)
				SELECT $1, $2, $3, a, op FROM unnest($4::text[], $5::text[]) AS t(a, op)`,
				scope, session, h.ID, dArts, dOps); err != nil {
				return err
			}
		}
	} else if len(visList) > 0 {
		if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_vis (scope, session_id, edge_id, artifact_id)
			SELECT $1, $2, $3, a FROM unnest($4::text[]) AS t(a)`,
			scope, session, h.ID, visList); err != nil {
			return err
		}
	}

	if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_out (scope, session_id, edge_id, artifact_id)
		SELECT $1, $2, $3, o FROM unnest($4::text[]) AS t(o)`,
		scope, session, h.ID, outList); err != nil {
		return err
	}
	if len(h.FnEdges) > 0 {
		calls := make([]string, len(h.FnEdges))
		rets := make([]string, len(h.FnEdges))
		for i, fe := range h.FnEdges {
			calls[i] = fe.CallID
			rets[i] = fe.ReturnID
		}
		if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_fn_edges (scope, session_id, call_id, return_id)
			SELECT $1, $2, c, r FROM unnest($3::text[], $4::text[]) AS t(c, r)`,
			scope, session, calls, rets); err != nil {
			return err
		}
	}
	return tx.Commit(ctx)
}

// AppendCheckpoint records an immutable compaction checkpoint, verifies its summary SHA-256 against
// V_E, and enforces ckpt_monotone (every summarized frontier / last_message_ref precedes the checkpoint step).
func (s *Store) AppendCheckpoint(ctx context.Context, scope, session string, cp Checkpoint) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	if session == "" || cp.ID == "" || cp.SummaryArtifactID == "" || cp.LastMessageRef == "" {
		return errors.New("pgstore: checkpoint requires non-empty session, id, summary_artifact_id, and last_message_ref")
	}
	if len(cp.SummarySHA256) != 32 || len(cp.CoveredSubgraphHash) != 32 {
		return errors.New("pgstore: checkpoint hashes must be 32-byte SHA-256 digests")
	}
	tx, err := s.exec().Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)

	artTbl := "pm_hg_artifacts"
	if hasReuse, err := hasContentReuseSchemaQuerier(ctx, tx); err != nil {
		return err
	} else if hasReuse {
		artTbl = "pm_hg_artifacts_effective"
	}

	var sumKind, sumBody string
	var sumStep int
	if err := tx.QueryRow(ctx, `SELECT kind, step_idx, body FROM `+artTbl+` WHERE scope = $1 AND session_id = $2 AND artifact_id = $3`,
		scope, session, cp.SummaryArtifactID).Scan(&sumKind, &sumStep, &sumBody); err != nil {
		return fmt.Errorf("pgstore: checkpoint summary artifact %s: %w", cp.SummaryArtifactID, err)
	}
	if HGKind(sumKind) != HGCheckpoint {
		return fmt.Errorf("pgstore: checkpoint summary artifact %s has kind %q, want %q", cp.SummaryArtifactID, sumKind, HGCheckpoint)
	}
	want := sha256.Sum256([]byte(sumBody))
	if !bytes.Equal(want[:], cp.SummarySHA256) {
		return ErrCheckpointIntegrity
	}

	refSet := map[string]bool{cp.LastMessageRef: true}
	for _, f := range cp.FrontierRefs {
		if f == "" {
			return errors.New("pgstore: empty artifact id in checkpoint frontier_refs")
		}
		refSet[f] = true
	}
	refs := make([]string, 0, len(refSet))
	for r := range refSet {
		refs = append(refs, r)
	}
	refMeta, err := loadHGMeta(ctx, tx, scope, session, refs)
	if err != nil {
		return err
	}
	for _, r := range refs {
		m, ok := refMeta[r]
		if !ok {
			return fmt.Errorf("pgstore: checkpoint frontier artifact %s not found", r)
		}
		if m.step >= sumStep {
			return fmt.Errorf("pgstore: checkpoint frontier artifact %s at step %d does not precede checkpoint %s at step %d", r, m.step, cp.SummaryArtifactID, sumStep)
		}
	}

	var prev any
	if cp.PrevCheckpointID != "" {
		var prevStep int
		if err := tx.QueryRow(ctx, `SELECT a.step_idx FROM pm_hg_checkpoints c
			JOIN pm_hg_artifacts a ON a.scope = c.scope AND a.session_id = c.session_id AND a.artifact_id = c.summary_artifact_id
			WHERE c.scope = $1 AND c.session_id = $2 AND c.checkpoint_id = $3`,
			scope, session, cp.PrevCheckpointID).Scan(&prevStep); err != nil {
			return fmt.Errorf("pgstore: prev_checkpoint_id %s: %w", cp.PrevCheckpointID, err)
		}
		if prevStep >= sumStep {
			return fmt.Errorf("pgstore: prev_checkpoint_id %s at step %d does not precede checkpoint %s at step %d", cp.PrevCheckpointID, prevStep, cp.ID, sumStep)
		}
		prev = cp.PrevCheckpointID
	}
	frontier := cp.FrontierRefs
	if frontier == nil {
		frontier = []string{}
	}
	if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_checkpoints
		(scope, session_id, checkpoint_id, revision, prev_checkpoint_id, summary_artifact_id, summary_sha256, covered_subgraph_sha256, last_message_ref, frontier_refs)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)`,
		scope, session, cp.ID, cp.Revision, prev, cp.SummaryArtifactID, cp.SummarySHA256, cp.CoveredSubgraphHash, cp.LastMessageRef, frontier); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

// Backtrace executes the structured selection rule for E backtracking (Section 3.2) inside one
// read-only REPEATABLE READ snapshot:
//   - Signal 1 (entity dataflow): prioritizes visible tool_return / message artifacts sharing
//     normalized entity identifiers with the target output or its paired call;
//   - Signal 2 (parallel-step isolation): strictly excludes co-emitted siblings in Out(m) and their
//     paired returns;
//   - Signal 3 (visibility boundaries): traverses Vis(m) and compaction checkpoint frontier_refs /
//     last_message_ref back into pre-compaction hyperedges while verifying checkpoint SHA-256 digests.
func (s *Store) Backtrace(ctx context.Context, scope, session, outputArtifactID string, byteBudget int) (BacktraceResult, error) {
	if err := checkScope(scope); err != nil {
		return BacktraceResult{}, err
	}
	if session == "" || outputArtifactID == "" {
		return BacktraceResult{}, errors.New("pgstore: empty session or output artifact")
	}
	if byteBudget <= 0 {
		return BacktraceResult{}, errors.New("pgstore: non-positive byte budget")
	}
	var res BacktraceResult
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		var err error
		res, err = backtraceTx(ctx, tx, scope, session, outputArtifactID, byteBudget, nil)
		return err
	})
	if err != nil {
		return BacktraceResult{}, err
	}
	return res, nil
}

// BacktraceFromEntry implements the end-to-end three-layer bridge (D -> E -> M_0):
//  1. Inside one read-only REPEATABLE READ snapshot, verify entry's mandatory-disclosure closure
//     succeeds within lim.Closure (failing closed with *WithheldError or ErrBudget otherwise).
//  2. Resolve entry's backing projection IDs (from pm_entry_manifest when present, else pm_manifest).
//  3. Locate produced outputs (pm_hg_out) and paired tool returns (pm_hg_fn_edges) anchored to
//     those projections, ordered by (session_id, step_idx, artifact_id).
//  4. Backtrace from each located artifact and filter selected M_0-anchored candidates through the
//     closure-aware cross-track gate (W^up_T) so zero faulted-closure siblings leak across tracks.
func (s *Store) BacktraceFromEntry(ctx context.Context, scope string, entry Anchor, byteBudget int, lim GateLimits) ([]BacktraceResult, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	if entry.Doc == "" || entry.EID == "" || entry.Revision < 1 {
		return nil, fmt.Errorf("pgstore: entry %s is not pinned", entry)
	}
	if byteBudget <= 0 {
		return nil, errors.New("pgstore: non-positive byte budget")
	}
	var results []BacktraceResult
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		st, err := stage(ctx, tx, scope, []Anchor{entry}, lim.Closure)
		if err != nil {
			return err
		}
		var anchors []Anchor
		for a := range st.nodes {
			anchors = append(anchors, a)
		}
		sort.Slice(anchors, func(i, j int) bool { return less(anchors[i], anchors[j]) })
		if w, err := proveEntries(ctx, tx, scope, anchors); err != nil {
			return err
		} else if len(w) > 0 {
			return &WithheldError{Withheld: w}
		}
		if _, err := st.closure([]Anchor{entry}, lim.Closure); err != nil {
			return err
		}

		var hasEntryManifest bool
		if err := tx.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM pm_entry_manifest WHERE scope = $1 AND doc_id = $2 AND revision = $3)`,
			scope, entry.Doc, entry.Revision).Scan(&hasEntryManifest); err != nil {
			return err
		}
		var projRows pgx.Rows
		if hasEntryManifest {
			projRows, err = tx.Query(ctx, `SELECT projection_id FROM pm_entry_manifest
				WHERE scope = $1 AND doc_id = $2 AND revision = $3 AND eid = $4
				ORDER BY projection_id`, scope, entry.Doc, entry.Revision, entry.EID)
		} else {
			projRows, err = tx.Query(ctx, `SELECT projection_id FROM pm_manifest
				WHERE scope = $1 AND doc_id = $2 AND revision = $3
				ORDER BY projection_id`, scope, entry.Doc, entry.Revision)
		}
		if err != nil {
			return err
		}
		var projIDs []string
		for projRows.Next() {
			var pid string
			if err := projRows.Scan(&pid); err != nil {
				projRows.Close()
				return err
			}
			projIDs = append(projIDs, pid)
		}
		projRows.Close()
		if err := projRows.Err(); err != nil {
			return err
		}
		if len(projIDs) == 0 {
			return nil
		}

		artRows, err := tx.Query(ctx, `SELECT DISTINCT a.session_id, a.artifact_id, a.step_idx
			FROM pm_hg_artifacts a
			WHERE a.scope = $1
			  AND a.projection_id = ANY($2)
			  AND (
			      EXISTS (
			          SELECT 1 FROM pm_hg_out o
			          JOIN pm_hg_hyperedges h ON h.scope = o.scope AND h.session_id = o.session_id AND h.edge_id = o.edge_id
			          WHERE o.scope = a.scope AND o.session_id = a.session_id AND o.artifact_id = a.artifact_id
			            AND h.branch_state = 'active'
			      )
			      OR EXISTS (
			          SELECT 1 FROM pm_hg_fn_edges f
			          JOIN pm_hg_out o ON o.scope = f.scope AND o.session_id = f.session_id AND o.artifact_id = f.call_id
			          JOIN pm_hg_hyperedges h ON h.scope = o.scope AND h.session_id = o.session_id AND h.edge_id = o.edge_id
			          WHERE f.scope = a.scope AND f.session_id = a.session_id AND f.return_id = a.artifact_id
			            AND h.branch_state = 'active'
			      )
			  )
			ORDER BY a.session_id, a.step_idx, a.artifact_id`, scope, projIDs)
		if err != nil {
			return err
		}
		type targetArt struct {
			session    string
			artifactID string
		}
		var targets []targetArt
		for artRows.Next() {
			var t targetArt
			var step int
			if err := artRows.Scan(&t.session, &t.artifactID, &step); err != nil {
				artRows.Close()
				return err
			}
			targets = append(targets, t)
		}
		artRows.Close()
		if err := artRows.Err(); err != nil {
			return err
		}

		candCount := 0
		memo := map[Anchor]bool{}
		extraGate := func(a HGArtifact) (bool, error) {
			candCount++
			if candCount > lim.MaxCandidates {
				return false, fmt.Errorf("%w: %d candidates", ErrGateCap, candCount)
			}
			return projectionAdmitted(ctx, tx, scope, a.ProjectionID, GateEntryAware, lim, memo)
		}
		for _, t := range targets {
			bt, err := backtraceTx(ctx, tx, scope, t.session, t.artifactID, byteBudget, extraGate)
			if err != nil {
				return err
			}
			results = append(results, bt)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return results, nil
}

func backtraceTx(ctx context.Context, tx pgx.Tx, scope, session, outputArtifactID string, byteBudget int, extraGate func(HGArtifact) (bool, error)) (BacktraceResult, error) {
	// Resolve outputArtifactID: if it is a tool_return paired to a call c, find the edge producing c.
	seedArtifact := outputArtifactID
	var pairedCall string
	err := tx.QueryRow(ctx, `SELECT call_id FROM pm_hg_fn_edges WHERE scope = $1 AND session_id = $2 AND return_id = $3`,
		scope, session, outputArtifactID).Scan(&pairedCall)
	if err == nil && pairedCall != "" {
		seedArtifact = pairedCall
	} else if err != nil && !errors.Is(err, pgx.ErrNoRows) {
		return BacktraceResult{}, err
	}

	var edgeID, seedEdgeState string
	if err := tx.QueryRow(ctx, `SELECT o.edge_id, h.branch_state
		FROM pm_hg_out o
		JOIN pm_hg_hyperedges h ON h.scope = o.scope AND h.session_id = o.session_id AND h.edge_id = o.edge_id
		WHERE o.scope = $1 AND o.session_id = $2 AND o.artifact_id = $3`,
		scope, session, seedArtifact).Scan(&edgeID, &seedEdgeState); err != nil {
		return BacktraceResult{}, fmt.Errorf("pgstore: producing hyperedge for %s: %w", seedArtifact, err)
	}

	projReasons := map[string]string{}
	projVisible := func(projID string) (bool, string, error) {
		if projID == "" {
			return true, "", nil
		}
		if r, ok := projReasons[projID]; ok {
			return r == "", r, nil
		}
		var reason *string
		if err := tx.QueryRow(ctx, `SELECT pm_projection_reason($1, $2)`, scope, projID).Scan(&reason); err != nil {
			return false, "", err
		}
		r := ""
		if reason != nil {
			r = *reason
		}
		projReasons[projID] = r
		return r == "", r, nil
	}

	visitedArtifacts := map[string]HGArtifact{}
	artTbl := "pm_hg_artifacts"
	if hasReuse, err := hasContentReuseSchemaQuerier(ctx, tx); err != nil {
		return BacktraceResult{}, err
	} else if hasReuse {
		artTbl = "pm_hg_artifacts_effective"
	}

	loadArtifact := func(aid string) (HGArtifact, error) {
		if a, ok := visitedArtifacts[aid]; ok {
			return a, nil
		}
		var a HGArtifact
		var kind string
		if err := tx.QueryRow(ctx, `SELECT artifact_id, kind, step_idx, body, entities, COALESCE(projection_id, '') FROM `+artTbl+`
			WHERE scope = $1 AND session_id = $2 AND artifact_id = $3`, scope, session, aid).
			Scan(&a.ID, &kind, &a.Step, &a.Body, &a.Entities, &a.ProjectionID); err != nil {
			return HGArtifact{}, err
		}
		a.Kind = HGKind(kind)
		if a.Kind == HGCheckpoint && a.ProjectionID != "" {
			ok, reason, err := projVisible(a.ProjectionID)
			if err != nil {
				return HGArtifact{}, err
			}
			if !ok {
				return HGArtifact{}, &WithheldError{Withheld: []Withheld{{Doc: session, Revision: 1, EID: a.ID, Reason: reason}}}
			}
		}
		visitedArtifacts[aid] = a
		return a, nil
	}

	// Verify seed output artifact (and paired call if distinct) against Visible_T and collect target entities.
	targetEnts := map[string]bool{}
	seedIDs := []string{outputArtifactID}
	if seedArtifact != outputArtifactID {
		seedIDs = append(seedIDs, seedArtifact)
	}
	for _, sid := range seedIDs {
		a, err := loadArtifact(sid)
		if err != nil {
			return BacktraceResult{}, err
		}
		if a.ProjectionID != "" {
			ok, reason, err := projVisible(a.ProjectionID)
			if err != nil {
				return BacktraceResult{}, err
			}
			if !ok {
				return BacktraceResult{}, &WithheldError{Withheld: []Withheld{{Doc: session, Revision: 1, EID: a.ID, Reason: reason}}}
			}
		}
		for _, e := range a.Entities {
			targetEnts[strings.ToLower(strings.TrimSpace(e))] = true
		}
	}

	// Signal 2: compute excluded parallel siblings in Out(edgeID) and their paired returns.
	excluded := map[string]bool{outputArtifactID: true, seedArtifact: true}
	sibRows, err := tx.Query(ctx, `
		SELECT o.artifact_id, f.return_id
		FROM pm_hg_out o
		LEFT JOIN pm_hg_fn_edges f ON f.scope = o.scope AND f.session_id = o.session_id AND f.call_id = o.artifact_id
		WHERE o.scope = $1 AND o.session_id = $2 AND o.edge_id = $3`, scope, session, edgeID)
	if err != nil {
		return BacktraceResult{}, err
	}
	for sibRows.Next() {
		var outID string
		var retID *string
		if err := sibRows.Scan(&outID, &retID); err != nil {
			sibRows.Close()
			return BacktraceResult{}, err
		}
		excluded[outID] = true
		if retID != nil {
			excluded[*retID] = true
		}
	}
	sibRows.Close()
	if err := sibRows.Err(); err != nil {
		return BacktraceResult{}, err
	}

	// Signal 3: BFS backward over Vis(edge) + paired FnEdges + checkpoint frontier_refs.
	visitedEdges := map[string]bool{}
	edgeQueue := []string{edgeID}
	visitedEdges[edgeID] = true

	type prodInfo struct {
		edgeID string
		state  string
	}
	prodCache := map[string]prodInfo{}
	resolveProducer := func(aid string) (prodInfo, error) {
		if info, ok := prodCache[aid]; ok {
			return info, nil
		}
		lookup := aid
		var cid string
		err := tx.QueryRow(ctx, `SELECT call_id FROM pm_hg_fn_edges WHERE scope = $1 AND session_id = $2 AND return_id = $3`,
			scope, session, aid).Scan(&cid)
		if err == nil && cid != "" {
			lookup = cid
		} else if err != nil && !errors.Is(err, pgx.ErrNoRows) {
			return prodInfo{}, err
		}
		var info prodInfo
		err = tx.QueryRow(ctx, `SELECT o.edge_id, h.branch_state
			FROM pm_hg_out o
			JOIN pm_hg_hyperedges h ON h.scope = o.scope AND h.session_id = o.session_id AND h.edge_id = o.edge_id
			WHERE o.scope = $1 AND o.session_id = $2 AND o.artifact_id = $3`,
			scope, session, lookup).Scan(&info.edgeID, &info.state)
		if err != nil && !errors.Is(err, pgx.ErrNoRows) {
			return prodInfo{}, err
		}
		prodCache[aid] = info
		return info, nil
	}

	visitAncestorArtifact := func(aid string, expandCheckpointFn func(string) error) error {
		if aid == "" || excluded[aid] {
			return nil
		}
		if seedEdgeState == BranchActive {
			info, err := resolveProducer(aid)
			if err != nil {
				return err
			}
			if info.edgeID != "" && info.state == BranchInactive {
				return nil
			}
		}
		a, err := loadArtifact(aid)
		if err != nil {
			return err
		}
		if a.Kind == HGCheckpoint {
			return expandCheckpointFn(aid)
		}
		info, err := resolveProducer(aid)
		if err != nil {
			return err
		}
		if info.edgeID != "" && !visitedEdges[info.edgeID] {
			if seedEdgeState == BranchActive && info.state == BranchInactive {
				return nil
			}
			visitedEdges[info.edgeID] = true
			edgeQueue = append(edgeQueue, info.edgeID)
		}
		return nil
	}

	expandedCheckpoints := map[string]bool{}
	var expandCheckpoint func(cpID string) error
	expandCheckpoint = func(cpID string) error {
		if expandedCheckpoints[cpID] {
			return nil
		}
		expandedCheckpoints[cpID] = true
		a, err := loadArtifact(cpID)
		if err != nil {
			return err
		}
		if a.Kind != HGCheckpoint {
			return nil
		}
		var sumHash []byte
		var lastRef string
		var frontier []string
		err = tx.QueryRow(ctx, `SELECT summary_sha256, last_message_ref, frontier_refs FROM pm_hg_checkpoints
			WHERE scope = $1 AND session_id = $2 AND summary_artifact_id = $3
			ORDER BY revision DESC LIMIT 1`, scope, session, cpID).Scan(&sumHash, &lastRef, &frontier)
		if err != nil {
			return fmt.Errorf("pgstore: checkpoint metadata for %s: %w", cpID, err)
		}
		gotHash := sha256.Sum256([]byte(a.Body))
		if !bytes.Equal(gotHash[:], sumHash) {
			return ErrCheckpointIntegrity
		}
		anchors := append([]string{lastRef}, frontier...)
		for _, ref := range anchors {
			if err := visitAncestorArtifact(ref, expandCheckpoint); err != nil {
				return err
			}
		}
		return nil
	}

	sessionVisG, hasCompactVis, err := loadSessionVisGraphTx(ctx, tx, scope, session, true)
	if err != nil {
		return BacktraceResult{}, err
	}
	cleanVisEdge := map[string]bool{}

	for len(edgeQueue) > 0 {
		curEdge := edgeQueue[0]
		edgeQueue = edgeQueue[1:]

		if hasCompactVis {
			if err := sessionVisG.walkEdgeVis(curEdge, nil, cleanVisEdge, func(vid string) error {
				return visitAncestorArtifact(vid, expandCheckpoint)
			}); err != nil {
				return BacktraceResult{}, err
			}
			continue
		}

		visRows, err := tx.Query(ctx, `SELECT artifact_id FROM pm_hg_vis WHERE scope = $1 AND session_id = $2 AND edge_id = $3 ORDER BY artifact_id`,
			scope, session, curEdge)
		if err != nil {
			return BacktraceResult{}, err
		}
		var visIDs []string
		for visRows.Next() {
			var vid string
			if err := visRows.Scan(&vid); err != nil {
				visRows.Close()
				return BacktraceResult{}, err
			}
			visIDs = append(visIDs, vid)
		}
		visRows.Close()
		if err := visRows.Err(); err != nil {
			return BacktraceResult{}, err
		}

		for _, vid := range visIDs {
			if err := visitAncestorArtifact(vid, expandCheckpoint); err != nil {
				return BacktraceResult{}, err
			}
		}
	}

	// Signal 1: select visible tool_return and message artifacts (excluding checkpoints, parallel siblings,
	// and M_0-anchored candidates failing Visible_T or optional cross-track gate).
	type scored struct {
		art     HGArtifact
		overlap int
		isRet   int
	}
	var visitedIDs []string
	for id := range visitedArtifacts {
		visitedIDs = append(visitedIDs, id)
	}
	sort.Strings(visitedIDs)

	var cands []scored
	for _, id := range visitedIDs {
		a := visitedArtifacts[id]
		if excluded[id] || (a.Kind != HGToolReturn && a.Kind != HGMessage) {
			continue
		}
		if a.ProjectionID != "" {
			if extraGate != nil {
				admitted, err := extraGate(a)
				if err != nil {
					return BacktraceResult{}, err
				}
				if !admitted {
					continue
				}
			} else {
				ok, _, err := projVisible(a.ProjectionID)
				if err != nil {
					return BacktraceResult{}, err
				}
				if !ok {
					continue
				}
			}
		}
		ov := 0
		for _, e := range a.Entities {
			if targetEnts[strings.ToLower(strings.TrimSpace(e))] {
				ov++
			}
		}
		isRet := 0
		if a.Kind == HGToolReturn {
			isRet = 1
		}
		cands = append(cands, scored{art: a, overlap: ov, isRet: isRet})
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].overlap != cands[j].overlap {
			return cands[i].overlap > cands[j].overlap
		}
		if cands[i].isRet != cands[j].isRet {
			return cands[i].isRet > cands[j].isRet
		}
		if cands[i].art.Step != cands[j].art.Step {
			return cands[i].art.Step > cands[j].art.Step
		}
		return cands[i].art.ID < cands[j].art.ID
	})

	used := 0
	var sel []HGArtifact
	for _, c := range cands {
		cost := len(c.art.Body)
		if used+cost > byteBudget {
			continue
		}
		sel = append(sel, c.art)
		used += cost
	}
	return BacktraceResult{
		OutputArtifactID: outputArtifactID,
		ProducingEdgeID:  edgeID,
		Selected:         sel,
		TotalBytes:       used,
	}, nil
}

func normalizeEntities(in []string) []string {
	if len(in) == 0 {
		return []string{}
	}
	seen := map[string]bool{}
	var out []string
	for _, x := range in {
		k := strings.ToLower(strings.TrimSpace(x))
		if k != "" && !seen[k] {
			seen[k] = true
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

func hgCausalPos(a HGArtifact) int {
	if a.Kind == HGToolReturn {
		return 2*a.Step + 1
	}
	return 2 * a.Step
}

// ExtractRewoundBranchContrasts discovers (inactive_edge, active_edge) branch contrast pairs in
// session inside one REPEATABLE READ snapshot. Pairs must diverge from a non-empty shared visible
// prefix (neither edge being a causal ancestor of the other), every M_0-anchored artifact involved
// must satisfy Visible_T (skipping/withholding any pair with a failing anchor), and parallel
// siblings are strictly excluded from ActiveOnlyVisIDs.
func (s *Store) ExtractRewoundBranchContrasts(ctx context.Context, scope, session string) ([]RewoundBranchContrast, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	if session == "" {
		return nil, errors.New("pgstore: empty session")
	}

	var out []RewoundBranchContrast
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		artTbl := "pm_hg_artifacts"
		if hasReuse, err := hasContentReuseSchemaQuerier(ctx, tx); err != nil {
			return err
		} else if hasReuse {
			artTbl = "pm_hg_artifacts_effective"
		}
		arts := map[string]HGArtifact{}
		aRows, err := tx.Query(ctx, `SELECT artifact_id, kind, step_idx, body, entities, COALESCE(projection_id, '')
			FROM `+artTbl+` WHERE scope = $1 AND session_id = $2`, scope, session)
		if err != nil {
			return err
		}
		for aRows.Next() {
			var a HGArtifact
			var kind string
			if err := aRows.Scan(&a.ID, &kind, &a.Step, &a.Body, &a.Entities, &a.ProjectionID); err != nil {
				aRows.Close()
				return err
			}
			a.Kind = HGKind(kind)
			arts[a.ID] = a
		}
		aRows.Close()
		if err := aRows.Err(); err != nil {
			return err
		}

		type edgeRec struct {
			id          string
			step        int
			branchState string
		}
		var edges []edgeRec
		edgeByID := map[string]edgeRec{}
		eRows, err := tx.Query(ctx, `SELECT edge_id, step_idx, branch_state
			FROM pm_hg_hyperedges WHERE scope = $1 AND session_id = $2
			ORDER BY step_idx ASC, edge_id ASC`, scope, session)
		if err != nil {
			return err
		}
		for eRows.Next() {
			var e edgeRec
			if err := eRows.Scan(&e.id, &e.step, &e.branchState); err != nil {
				eRows.Close()
				return err
			}
			edges = append(edges, e)
			edgeByID[e.id] = e
		}
		eRows.Close()
		if err := eRows.Err(); err != nil {
			return err
		}
		if len(edges) == 0 {
			out = []RewoundBranchContrast{}
			return nil
		}
		hasInactive := false
		for _, e := range edges {
			if e.branchState == BranchInactive {
				hasInactive = true
				break
			}
		}
		if !hasInactive {
			out = []RewoundBranchContrast{}
			return nil
		}

		visByEdge := map[string][]string{}
		visG, _, err := loadSessionVisGraphTx(ctx, tx, scope, session, false)
		if err != nil {
			return err
		}
		visMemo := make(map[string]map[string]struct{}, len(edges))
		visVisiting := map[string]bool{}
		for _, e := range edges {
			set, err := visG.resolveSet(e.id, visMemo, visVisiting)
			if err != nil {
				return err
			}
			if len(set) == 0 {
				continue
			}
			list := make([]string, 0, len(set))
			for aid := range set {
				list = append(list, aid)
			}
			sort.Strings(list)
			visByEdge[e.id] = list
		}

		outByEdge := map[string][]string{}
		producerOf := map[string]string{}
		oRows, err := tx.Query(ctx, `SELECT edge_id, artifact_id FROM pm_hg_out
			WHERE scope = $1 AND session_id = $2 ORDER BY edge_id, artifact_id`, scope, session)
		if err != nil {
			return err
		}
		for oRows.Next() {
			var eid, aid string
			if err := oRows.Scan(&eid, &aid); err != nil {
				oRows.Close()
				return err
			}
			outByEdge[eid] = append(outByEdge[eid], aid)
			producerOf[aid] = eid
		}
		oRows.Close()
		if err := oRows.Err(); err != nil {
			return err
		}

		returnByCall := map[string]string{}
		callByReturn := map[string]string{}
		fRows, err := tx.Query(ctx, `SELECT call_id, return_id FROM pm_hg_fn_edges
			WHERE scope = $1 AND session_id = $2`, scope, session)
		if err != nil {
			return err
		}
		for fRows.Next() {
			var cid, rid string
			if err := fRows.Scan(&cid, &rid); err != nil {
				fRows.Close()
				return err
			}
			returnByCall[cid] = rid
			callByReturn[rid] = cid
			if prod, ok := producerOf[cid]; ok {
				producerOf[rid] = prod
			}
		}
		fRows.Close()
		if err := fRows.Err(); err != nil {
			return err
		}

		type cpRec struct {
			sumHash  []byte
			lastRef  string
			frontier []string
		}
		cpBySummary := map[string]cpRec{}
		cRows, err := tx.Query(ctx, `SELECT DISTINCT ON (summary_artifact_id)
			summary_artifact_id, summary_sha256, last_message_ref, frontier_refs
			FROM pm_hg_checkpoints
			WHERE scope = $1 AND session_id = $2
			ORDER BY summary_artifact_id, revision DESC`, scope, session)
		if err != nil {
			return err
		}
		for cRows.Next() {
			var sid string
			var cp cpRec
			if err := cRows.Scan(&sid, &cp.sumHash, &cp.lastRef, &cp.frontier); err != nil {
				cRows.Close()
				return err
			}
			cpBySummary[sid] = cp
		}
		cRows.Close()
		if err := cRows.Err(); err != nil {
			return err
		}

		// Expand each edge's visible set (resolving compaction checkpoints) and record all involved artifacts.
		effVis := map[string]map[string]bool{}
		involved := map[string]map[string]bool{}
		for _, e := range edges {
			visSet := map[string]bool{}
			invSet := map[string]bool{}
			for _, o := range outByEdge[e.id] {
				invSet[o] = true
				if r, ok := returnByCall[o]; ok {
					invSet[r] = true
				}
			}
			seenCP := map[string]bool{}
			var addVis func(aid string) error
			addVis = func(aid string) error {
				if aid == "" {
					return nil
				}
				invSet[aid] = true
				a, ok := arts[aid]
				if !ok {
					return nil
				}
				if a.Kind != HGCheckpoint {
					visSet[aid] = true
					return nil
				}
				if seenCP[aid] {
					return nil
				}
				seenCP[aid] = true
				cp, ok := cpBySummary[aid]
				if !ok {
					return fmt.Errorf("pgstore: checkpoint metadata missing for %s", aid)
				}
				got := sha256.Sum256([]byte(a.Body))
				if !bytes.Equal(got[:], cp.sumHash) {
					return ErrCheckpointIntegrity
				}
				if err := addVis(cp.lastRef); err != nil {
					return err
				}
				for _, f := range cp.frontier {
					if err := addVis(f); err != nil {
						return err
					}
				}
				return nil
			}
			for _, v := range visByEdge[e.id] {
				if err := addVis(v); err != nil {
					return err
				}
			}
			effVis[e.id] = visSet
			involved[e.id] = invSet
		}

		// Compute transitive producer-hyperedge ancestry for each hyperedge so pre-fork ancestors
		// are never paired against post-fork descendants.
		ancestors := map[string]map[string]bool{}
		for _, e := range edges {
			anc := map[string]bool{}
			q := []string{e.id}
			seen := map[string]bool{e.id: true}
			for len(q) > 0 {
				cur := q[0]
				q = q[1:]
				for vid := range effVis[cur] {
					prod := producerOf[vid]
					if prod == "" {
						continue
					}
					anc[prod] = true
					if !seen[prod] {
						seen[prod] = true
						q = append(q, prod)
					}
				}
			}
			ancestors[e.id] = anc
		}

		projCache := map[string]bool{}
		projVisible := func(pid string) (bool, error) {
			if pid == "" {
				return true, nil
			}
			if ok, seen := projCache[pid]; seen {
				return ok, nil
			}
			var reason *string
			if err := tx.QueryRow(ctx, `SELECT pm_projection_reason($1, $2)`, scope, pid).Scan(&reason); err != nil {
				return false, err
			}
			ok := reason == nil
			projCache[pid] = ok
			return ok, nil
		}

		sortArtIDs := func(ids []string) {
			sort.Slice(ids, func(i, j int) bool {
				ai, aj := arts[ids[i]], arts[ids[j]]
				pi, pj := hgCausalPos(ai), hgCausalPos(aj)
				if pi != pj {
					return pi < pj
				}
				return ids[i] < ids[j]
			})
		}

		var inactEdges, actEdges []edgeRec
		for _, e := range edges {
			if e.branchState == BranchInactive {
				inactEdges = append(inactEdges, e)
			} else {
				actEdges = append(actEdges, e)
			}
		}

		out = []RewoundBranchContrast{}
		for _, inact := range inactEdges {
			for _, act := range actEdges {
				if ancestors[inact.id][act.id] || ancestors[act.id][inact.id] {
					continue
				}
				var shared []string
				for vid := range effVis[inact.id] {
					if !effVis[act.id][vid] {
						continue
					}
					if prod := producerOf[vid]; prod != "" && edgeByID[prod].branchState == BranchInactive {
						continue
					}
					shared = append(shared, vid)
				}
				if len(shared) == 0 {
					continue
				}

				// Compute parallel-sibling exclusions for ActiveOnlyVisIDs.
				actSelfSet := map[string]bool{}
				actEnts := map[string]bool{}
				for _, o := range outByEdge[act.id] {
					actSelfSet[o] = true
					for _, ent := range arts[o].Entities {
						actEnts[strings.ToLower(strings.TrimSpace(ent))] = true
					}
					if r, ok := returnByCall[o]; ok {
						actSelfSet[r] = true
						for _, ent := range arts[r].Entities {
							actEnts[strings.ToLower(strings.TrimSpace(ent))] = true
						}
					}
				}

				isExcludedParallelSibling := func(vid string) bool {
					if actSelfSet[vid] {
						return true
					}
					prod := producerOf[vid]
					if prod == "" {
						return false
					}
					if edgeByID[prod].branchState == BranchInactive {
						return true
					}
					outs := outByEdge[prod]
					if len(outs) <= 1 || len(actEnts) == 0 {
						return false
					}
					branchOverlaps := func(callOrOut string) bool {
						for _, ent := range arts[callOrOut].Entities {
							if actEnts[strings.ToLower(strings.TrimSpace(ent))] {
								return true
							}
						}
						if r, ok := returnByCall[callOrOut]; ok {
							for _, ent := range arts[r].Entities {
								if actEnts[strings.ToLower(strings.TrimSpace(ent))] {
									return true
								}
							}
						}
						return false
					}
					anyBranchMatches := false
					for _, co := range outs {
						if branchOverlaps(co) {
							anyBranchMatches = true
							break
						}
					}
					if !anyBranchMatches {
						return false
					}
					ownCall := vid
					if c, ok := callByReturn[vid]; ok {
						ownCall = c
					}
					return !branchOverlaps(ownCall)
				}

				var activeOnly []string
				for vid := range effVis[act.id] {
					if effVis[inact.id][vid] {
						continue
					}
					if isExcludedParallelSibling(vid) {
						continue
					}
					activeOnly = append(activeOnly, vid)
				}

				// Verify Visible_T on every M_0-anchored artifact involved in the contrast pair
				// (excluding dropped parallel siblings and skipped inactive leaks not part of the pair).
				pairValid := true
				checkArtSet := map[string]bool{}
				for aid := range involved[inact.id] {
					checkArtSet[aid] = true
				}
				for _, o := range outByEdge[act.id] {
					checkArtSet[o] = true
					if r, ok := returnByCall[o]; ok {
						checkArtSet[r] = true
					}
				}
				for _, vid := range visByEdge[act.id] {
					if arts[vid].Kind == HGCheckpoint {
						checkArtSet[vid] = true
					}
				}
				for _, vid := range shared {
					checkArtSet[vid] = true
				}
				for _, vid := range activeOnly {
					checkArtSet[vid] = true
				}
				for aid := range checkArtSet {
					ok, err := projVisible(arts[aid].ProjectionID)
					if err != nil {
						return err
					}
					if !ok {
						pairValid = false
						break
					}
				}
				if !pairValid {
					continue
				}

				sortArtIDs(shared)
				sortArtIDs(activeOnly)
				inactOuts := append([]string(nil), outByEdge[inact.id]...)
				actOuts := append([]string(nil), outByEdge[act.id]...)
				sort.Strings(inactOuts)
				sort.Strings(actOuts)

				out = append(out, RewoundBranchContrast{
					InactiveEdgeID:   inact.id,
					ActiveEdgeID:     act.id,
					SharedVisIDs:     shared,
					ActiveOnlyVisIDs: activeOnly,
					InactiveOutIDs:   inactOuts,
					ActiveOutIDs:     actOuts,
				})
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// AppendDelegation appends an immutable subagent delegation link in pm_hg_delegations, validating
// distinct parent/child sessions, ParentCallID kind == tool_call, ParentReturnID kind == tool_return,
// and that (ParentCallID -> ParentReturnID) exists in pm_hg_fn_edges.
func (s *Store) AppendDelegation(ctx context.Context, scope string, d Delegation) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	if d.ParentSessionID == "" || d.ParentCallID == "" || d.ParentReturnID == "" || d.ChildSessionID == "" || d.ChildTerminalID == "" {
		return errors.New("pgstore: delegation requires non-empty session and artifact ids")
	}
	if d.ParentSessionID == d.ChildSessionID {
		return fmt.Errorf("pgstore: delegation parent_session_id %q must differ from child_session_id", d.ParentSessionID)
	}

	tx, err := s.exec().Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)

	var callKind string
	if err := tx.QueryRow(ctx, `SELECT kind FROM pm_hg_artifacts WHERE scope = $1 AND session_id = $2 AND artifact_id = $3`,
		scope, d.ParentSessionID, d.ParentCallID).Scan(&callKind); err != nil {
		return fmt.Errorf("pgstore: delegation parent_call_id %s: %w", d.ParentCallID, err)
	}
	if HGKind(callKind) != HGToolCall {
		return fmt.Errorf("pgstore: delegation parent_call_id %s has kind %q, want %q", d.ParentCallID, callKind, HGToolCall)
	}

	var retKind string
	if err := tx.QueryRow(ctx, `SELECT kind FROM pm_hg_artifacts WHERE scope = $1 AND session_id = $2 AND artifact_id = $3`,
		scope, d.ParentSessionID, d.ParentReturnID).Scan(&retKind); err != nil {
		return fmt.Errorf("pgstore: delegation parent_return_id %s: %w", d.ParentReturnID, err)
	}
	if HGKind(retKind) != HGToolReturn {
		return fmt.Errorf("pgstore: delegation parent_return_id %s has kind %q, want %q", d.ParentReturnID, retKind, HGToolReturn)
	}

	var paired bool
	if err := tx.QueryRow(ctx, `SELECT EXISTS (
		SELECT 1 FROM pm_hg_fn_edges WHERE scope = $1 AND session_id = $2 AND call_id = $3 AND return_id = $4
	)`, scope, d.ParentSessionID, d.ParentCallID, d.ParentReturnID).Scan(&paired); err != nil {
		return err
	}
	if !paired {
		return fmt.Errorf("pgstore: delegation (%s -> %s) is not a paired fn_edge in session %s", d.ParentCallID, d.ParentReturnID, d.ParentSessionID)
	}

	var termExists bool
	if err := tx.QueryRow(ctx, `SELECT EXISTS (
		SELECT 1 FROM pm_hg_artifacts WHERE scope = $1 AND session_id = $2 AND artifact_id = $3
	)`, scope, d.ChildSessionID, d.ChildTerminalID).Scan(&termExists); err != nil {
		return err
	}
	if !termExists {
		return fmt.Errorf("pgstore: delegation child_terminal_id %s not found in session %s", d.ChildTerminalID, d.ChildSessionID)
	}

	if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_delegations
		(scope, parent_session_id, parent_call_id, parent_return_id, child_session_id, child_terminal_id)
		VALUES ($1, $2, $3, $4, $5, $6)`,
		scope, d.ParentSessionID, d.ParentCallID, d.ParentReturnID, d.ChildSessionID, d.ChildTerminalID); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

// BacktraceHierarchical traces backward from (session, outputArtifactID) and across pm_hg_delegations
// into delegated subagent sessions up to maxDelegationDepth inside one REPEATABLE READ snapshot.
// Session delegation cycles fail closed with ErrDelegationCycle, any M_0-anchored artifact in a
// traversed child session failing Visible_T fails closed with *WithheldError so stale parent
// summaries never leak, and intermediate child artifacts stay isolated from parent Vis(m).
func (s *Store) BacktraceHierarchical(ctx context.Context, scope, session, outputArtifactID string, queryEntities []string, byteBudget, maxDelegationDepth int) (HierarchicalBacktraceResult, error) {
	if err := checkScope(scope); err != nil {
		return HierarchicalBacktraceResult{}, err
	}
	if session == "" || outputArtifactID == "" {
		return HierarchicalBacktraceResult{}, errors.New("pgstore: empty session or output artifact")
	}
	if byteBudget <= 0 {
		return HierarchicalBacktraceResult{}, errors.New("pgstore: non-positive byte budget")
	}
	if maxDelegationDepth < 0 {
		return HierarchicalBacktraceResult{}, errors.New("pgstore: negative max delegation depth")
	}

	var res HierarchicalBacktraceResult
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		targetEnts := map[string]bool{}
		for _, e := range normalizeEntities(queryEntities) {
			targetEnts[e] = true
		}

		projReasons := map[string]string{}
		projVisible := func(projID string) (bool, string, error) {
			if projID == "" {
				return true, "", nil
			}
			if r, ok := projReasons[projID]; ok {
				return r == "", r, nil
			}
			var reason *string
			if err := tx.QueryRow(ctx, `SELECT pm_projection_reason($1, $2)`, scope, projID).Scan(&reason); err != nil {
				return false, "", err
			}
			r := ""
			if reason != nil {
				r = *reason
			}
			projReasons[projID] = r
			return r == "", r, nil
		}

		type hierCand struct {
			sessionID  string
			depth      int
			childIndex int // -1 for root parent session
			art        HGArtifact
		}
		var allCands []hierCand
		var children []ChildBacktraceResult
		var rootEdgeID string

		onStack := map[string]bool{session: true}

		var walkSession func(curSess, curOutID string, depth, childIdx int) error
		walkSession = func(curSess, curOutID string, depth, childIdx int) error {
			seedArtifact := curOutID
			var pairedCall string
			err := tx.QueryRow(ctx, `SELECT call_id FROM pm_hg_fn_edges WHERE scope = $1 AND session_id = $2 AND return_id = $3`,
				scope, curSess, curOutID).Scan(&pairedCall)
			if err == nil && pairedCall != "" {
				seedArtifact = pairedCall
			} else if err != nil && !errors.Is(err, pgx.ErrNoRows) {
				return err
			}

			var edgeID, seedEdgeState string
			if err := tx.QueryRow(ctx, `SELECT o.edge_id, h.branch_state
				FROM pm_hg_out o
				JOIN pm_hg_hyperedges h ON h.scope = o.scope AND h.session_id = o.session_id AND h.edge_id = o.edge_id
				WHERE o.scope = $1 AND o.session_id = $2 AND o.artifact_id = $3`,
				scope, curSess, seedArtifact).Scan(&edgeID, &seedEdgeState); err != nil {
				return fmt.Errorf("pgstore: producing hyperedge for %s/%s: %w", curSess, seedArtifact, err)
			}
			if depth == 0 {
				rootEdgeID = edgeID
			} else if childIdx >= 0 {
				children[childIdx].ProducingEdgeID = edgeID
			}

			artTbl := "pm_hg_artifacts"
			if hasReuse, err := hasContentReuseSchemaQuerier(ctx, tx); err != nil {
				return err
			} else if hasReuse {
				artTbl = "pm_hg_artifacts_effective"
			}
			visitedArts := map[string]HGArtifact{}
			loadArt := func(aid string, requireVisible bool) (HGArtifact, error) {
				a, cached := visitedArts[aid]
				if !cached {
					var kind string
					if err := tx.QueryRow(ctx, `SELECT artifact_id, kind, step_idx, body, entities, COALESCE(projection_id, '')
						FROM `+artTbl+` WHERE scope = $1 AND session_id = $2 AND artifact_id = $3`,
						scope, curSess, aid).Scan(&a.ID, &kind, &a.Step, &a.Body, &a.Entities, &a.ProjectionID); err != nil {
						return HGArtifact{}, err
					}
					a.Kind = HGKind(kind)
					visitedArts[aid] = a
				}
				if a.ProjectionID != "" && (requireVisible || depth > 0 || a.Kind == HGCheckpoint) {
					ok, reason, err := projVisible(a.ProjectionID)
					if err != nil {
						return HGArtifact{}, err
					}
					if !ok {
						return HGArtifact{}, &WithheldError{Withheld: []Withheld{{Doc: curSess, Revision: 1, EID: a.ID, Reason: reason}}}
					}
				}
				return a, nil
			}

			seedIDs := []string{curOutID}
			if seedArtifact != curOutID {
				seedIDs = append(seedIDs, seedArtifact)
			}
			for _, sid := range seedIDs {
				a, err := loadArt(sid, true)
				if err != nil {
					return err
				}
				if depth == 0 {
					for _, e := range a.Entities {
						targetEnts[strings.ToLower(strings.TrimSpace(e))] = true
					}
				}
			}

			excluded := map[string]bool{curOutID: true, seedArtifact: true}
			sibRows, err := tx.Query(ctx, `SELECT o.artifact_id, f.return_id
				FROM pm_hg_out o
				LEFT JOIN pm_hg_fn_edges f ON f.scope = o.scope AND f.session_id = o.session_id AND f.call_id = o.artifact_id
				WHERE o.scope = $1 AND o.session_id = $2 AND o.edge_id = $3`, scope, curSess, edgeID)
			if err != nil {
				return err
			}
			for sibRows.Next() {
				var outID string
				var retID *string
				if err := sibRows.Scan(&outID, &retID); err != nil {
					sibRows.Close()
					return err
				}
				excluded[outID] = true
				if retID != nil {
					excluded[*retID] = true
				}
			}
			sibRows.Close()
			if err := sibRows.Err(); err != nil {
				return err
			}

			visitedEdges := map[string]bool{edgeID: true}
			edgeQueue := []string{edgeID}
			reachedCalls := map[string]bool{}
			reachedReturns := map[string]bool{}

			type prodInfo struct {
				edgeID string
				state  string
				callID string
			}
			prodCache := map[string]prodInfo{}
			resolveProd := func(aid string) (prodInfo, error) {
				if p, ok := prodCache[aid]; ok {
					return p, nil
				}
				var p prodInfo
				lookup := aid
				var cid string
				err := tx.QueryRow(ctx, `SELECT call_id FROM pm_hg_fn_edges WHERE scope = $1 AND session_id = $2 AND return_id = $3`,
					scope, curSess, aid).Scan(&cid)
				if err == nil && cid != "" {
					p.callID = cid
					lookup = cid
				} else if err != nil && !errors.Is(err, pgx.ErrNoRows) {
					return prodInfo{}, err
				}
				err = tx.QueryRow(ctx, `SELECT o.edge_id, h.branch_state
					FROM pm_hg_out o
					JOIN pm_hg_hyperedges h ON h.scope = o.scope AND h.session_id = o.session_id AND h.edge_id = o.edge_id
					WHERE o.scope = $1 AND o.session_id = $2 AND o.artifact_id = $3`,
					scope, curSess, lookup).Scan(&p.edgeID, &p.state)
				if err != nil && !errors.Is(err, pgx.ErrNoRows) {
					return prodInfo{}, err
				}
				prodCache[aid] = p
				return p, nil
			}

			expandedCP := map[string]bool{}
			var expandCP func(cpID string) error
			var visitArt func(aid string) error

			visitArt = func(aid string) error {
				if aid == "" || excluded[aid] {
					return nil
				}
				p, err := resolveProd(aid)
				if err != nil {
					return err
				}
				if seedEdgeState == BranchActive && p.edgeID != "" && p.state == BranchInactive {
					return nil
				}
				a, err := loadArt(aid, depth > 0)
				if err != nil {
					return err
				}
				if a.Kind == HGCheckpoint {
					return expandCP(aid)
				}
				if a.Kind == HGToolCall {
					reachedCalls[a.ID] = true
				}
				if a.Kind == HGToolReturn {
					reachedReturns[a.ID] = true
					if p.callID != "" {
						reachedCalls[p.callID] = true
						if depth > 0 {
							if _, err := loadArt(p.callID, true); err != nil {
								return err
							}
						}
					}
				}
				if p.edgeID != "" && !visitedEdges[p.edgeID] {
					visitedEdges[p.edgeID] = true
					edgeQueue = append(edgeQueue, p.edgeID)
				}
				return nil
			}

			expandCP = func(cpID string) error {
				if expandedCP[cpID] {
					return nil
				}
				expandedCP[cpID] = true
				a, err := loadArt(cpID, true)
				if err != nil {
					return err
				}
				if a.Kind != HGCheckpoint {
					return nil
				}
				var sumHash []byte
				var lastRef string
				var frontier []string
				if err := tx.QueryRow(ctx, `SELECT summary_sha256, last_message_ref, frontier_refs FROM pm_hg_checkpoints
					WHERE scope = $1 AND session_id = $2 AND summary_artifact_id = $3
					ORDER BY revision DESC LIMIT 1`, scope, curSess, cpID).Scan(&sumHash, &lastRef, &frontier); err != nil {
					return fmt.Errorf("pgstore: checkpoint metadata for %s/%s: %w", curSess, cpID, err)
				}
				got := sha256.Sum256([]byte(a.Body))
				if !bytes.Equal(got[:], sumHash) {
					return ErrCheckpointIntegrity
				}
				for _, ref := range append([]string{lastRef}, frontier...) {
					if err := visitArt(ref); err != nil {
						return err
					}
				}
				return nil
			}

			sessionVisG, hasCompactVis, err := loadSessionVisGraphTx(ctx, tx, scope, curSess, true)
			if err != nil {
				return err
			}
			cleanVisEdge := map[string]bool{}

			for len(edgeQueue) > 0 {
				curEdge := edgeQueue[0]
				edgeQueue = edgeQueue[1:]

				if hasCompactVis {
					if err := sessionVisG.walkEdgeVis(curEdge, nil, cleanVisEdge, visitArt); err != nil {
						return err
					}
					continue
				}

				vRows, err := tx.Query(ctx, `SELECT artifact_id FROM pm_hg_vis
					WHERE scope = $1 AND session_id = $2 AND edge_id = $3 ORDER BY artifact_id`,
					scope, curSess, curEdge)
				if err != nil {
					return err
				}
				var visIDs []string
				for vRows.Next() {
					var vid string
					if err := vRows.Scan(&vid); err != nil {
						vRows.Close()
						return err
					}
					visIDs = append(visIDs, vid)
				}
				vRows.Close()
				if err := vRows.Err(); err != nil {
					return err
				}
				for _, vid := range visIDs {
					if err := visitArt(vid); err != nil {
						return err
					}
				}
			}

			var visitedIDs []string
			for id := range visitedArts {
				visitedIDs = append(visitedIDs, id)
			}
			sort.Strings(visitedIDs)
			for _, id := range visitedIDs {
				a := visitedArts[id]
				if excluded[id] || (a.Kind != HGToolReturn && a.Kind != HGMessage) {
					continue
				}
				if a.ProjectionID != "" {
					ok, _, err := projVisible(a.ProjectionID)
					if err != nil {
						return err
					}
					if !ok {
						if depth > 0 {
							return &WithheldError{Withheld: []Withheld{{Doc: curSess, Revision: 1, EID: a.ID, Reason: projReasons[a.ProjectionID]}}}
						}
						continue
					}
				}
				allCands = append(allCands, hierCand{
					sessionID:  curSess,
					depth:      depth,
					childIndex: childIdx,
					art:        a,
				})
			}

			// Discover delegations reached in curSess's active causal cone.
			dRows, err := tx.Query(ctx, `SELECT parent_call_id, parent_return_id, child_session_id, child_terminal_id
				FROM pm_hg_delegations
				WHERE scope = $1 AND parent_session_id = $2
				ORDER BY parent_call_id ASC, child_session_id ASC`, scope, curSess)
			if err != nil {
				return err
			}
			var dels []Delegation
			for dRows.Next() {
				d := Delegation{ParentSessionID: curSess}
				if err := dRows.Scan(&d.ParentCallID, &d.ParentReturnID, &d.ChildSessionID, &d.ChildTerminalID); err != nil {
					dRows.Close()
					return err
				}
				if excluded[d.ParentCallID] || excluded[d.ParentReturnID] {
					continue
				}
				if reachedCalls[d.ParentCallID] || reachedReturns[d.ParentReturnID] {
					dels = append(dels, d)
				}
			}
			dRows.Close()
			if err := dRows.Err(); err != nil {
				return err
			}

			for _, d := range dels {
				if onStack[d.ChildSessionID] {
					return ErrDelegationCycle
				}
				if _, err := loadArt(d.ParentCallID, true); err != nil {
					return err
				}
				if _, err := loadArt(d.ParentReturnID, true); err != nil {
					return err
				}
				if depth >= maxDelegationDepth {
					continue
				}
				idx := len(children)
				children = append(children, ChildBacktraceResult{
					ParentSessionID: d.ParentSessionID,
					ParentCallID:    d.ParentCallID,
					ParentReturnID:  d.ParentReturnID,
					ChildSessionID:  d.ChildSessionID,
					ChildTerminalID: d.ChildTerminalID,
					Depth:           depth + 1,
					Selected:        []HGArtifact{},
				})
				onStack[d.ChildSessionID] = true
				err := walkSession(d.ChildSessionID, d.ChildTerminalID, depth+1, idx)
				delete(onStack, d.ChildSessionID)
				if err != nil {
					return err
				}
			}
			return nil
		}

		if err := walkSession(session, outputArtifactID, 0, -1); err != nil {
			return err
		}

		type scoredHier struct {
			cand    hierCand
			overlap int
			isRet   int
		}
		scored := make([]scoredHier, 0, len(allCands))
		for _, c := range allCands {
			ov := 0
			for _, e := range c.art.Entities {
				if targetEnts[strings.ToLower(strings.TrimSpace(e))] {
					ov++
				}
			}
			isRet := 0
			if c.art.Kind == HGToolReturn {
				isRet = 1
			}
			scored = append(scored, scoredHier{cand: c, overlap: ov, isRet: isRet})
		}
		sort.Slice(scored, func(i, j int) bool {
			a, b := scored[i], scored[j]
			if a.overlap != b.overlap {
				return a.overlap > b.overlap
			}
			if a.isRet != b.isRet {
				return a.isRet > b.isRet
			}
			if a.cand.art.Step != b.cand.art.Step {
				return a.cand.art.Step > b.cand.art.Step
			}
			if a.cand.depth != b.cand.depth {
				return a.cand.depth < b.cand.depth
			}
			if a.cand.sessionID != b.cand.sessionID {
				return a.cand.sessionID < b.cand.sessionID
			}
			return a.cand.art.ID < b.cand.art.ID
		})

		used := 0
		selected := []ScopedHGArtifact{}
		parentSel := []HGArtifact{}
		for _, sc := range scored {
			cost := len(sc.cand.art.Body)
			if used+cost > byteBudget {
				continue
			}
			used += cost
			selected = append(selected, ScopedHGArtifact{
				SessionID: sc.cand.sessionID,
				Depth:     sc.cand.depth,
				Artifact:  sc.cand.art,
			})
			if sc.cand.childIndex < 0 {
				parentSel = append(parentSel, sc.cand.art)
			} else {
				children[sc.cand.childIndex].Selected = append(children[sc.cand.childIndex].Selected, sc.cand.art)
			}
		}

		res = HierarchicalBacktraceResult{
			SessionID:        session,
			OutputArtifactID: outputArtifactID,
			ProducingEdgeID:  rootEdgeID,
			ParentSelected:   parentSel,
			Children:         children,
			Selected:         selected,
			TotalBytes:       used,
		}
		return nil
	})
	if err != nil {
		return HierarchicalBacktraceResult{}, err
	}
	return res, nil
}
