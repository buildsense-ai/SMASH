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
	ID      string            `json:"id"`
	Step    int               `json:"step"`
	Vis     []string          `json:"vis"`
	VisSpec *HyperedgeVisSpec `json:"vis_spec,omitempty"`
	Out     []string          `json:"out"`
	FnEdges []FnEdge          `json:"fn_edges,omitempty"`
}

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

	if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_hyperedges (scope, session_id, edge_id, step_idx) VALUES ($1, $2, $3, $4)`,
		scope, session, h.ID, h.Step); err != nil {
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
		best, err := chooseBestCompactSpecTx(ctx, tx, scope, session, h.Step, visList)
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
//   1. Inside one read-only REPEATABLE READ snapshot, verify entry's mandatory-disclosure closure
//      succeeds within lim.Closure (failing closed with *WithheldError or ErrBudget otherwise).
//   2. Resolve entry's backing projection IDs (from pm_entry_manifest when present, else pm_manifest).
//   3. Locate produced outputs (pm_hg_out) and paired tool returns (pm_hg_fn_edges) anchored to
//      those projections, ordered by (session_id, step_idx, artifact_id).
//   4. Backtrace from each located artifact and filter selected M_0-anchored candidates through the
//      closure-aware cross-track gate (W^up_T) so zero faulted-closure siblings leak across tracks.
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
			      EXISTS (SELECT 1 FROM pm_hg_out o WHERE o.scope = a.scope AND o.session_id = a.session_id AND o.artifact_id = a.artifact_id)
			      OR EXISTS (SELECT 1 FROM pm_hg_fn_edges f WHERE f.scope = a.scope AND f.session_id = a.session_id AND f.return_id = a.artifact_id)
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

	var edgeID string
	if err := tx.QueryRow(ctx, `SELECT edge_id FROM pm_hg_out WHERE scope = $1 AND session_id = $2 AND artifact_id = $3`,
		scope, session, seedArtifact).Scan(&edgeID); err != nil {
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

	enqueueArtifactProducer := func(aid string) error {
		lookup := aid
		var cid string
		err := tx.QueryRow(ctx, `SELECT call_id FROM pm_hg_fn_edges WHERE scope = $1 AND session_id = $2 AND return_id = $3`,
			scope, session, aid).Scan(&cid)
		if err == nil && cid != "" {
			lookup = cid
		} else if err != nil && !errors.Is(err, pgx.ErrNoRows) {
			return err
		}
		var prodEdge string
		err = tx.QueryRow(ctx, `SELECT edge_id FROM pm_hg_out WHERE scope = $1 AND session_id = $2 AND artifact_id = $3`,
			scope, session, lookup).Scan(&prodEdge)
		if err == nil && prodEdge != "" && !visitedEdges[prodEdge] {
			visitedEdges[prodEdge] = true
			edgeQueue = append(edgeQueue, prodEdge)
		} else if err != nil && !errors.Is(err, pgx.ErrNoRows) {
			return err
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
			if ref == "" || excluded[ref] {
				continue
			}
			refArt, err := loadArtifact(ref)
			if err != nil {
				return err
			}
			if refArt.Kind == HGCheckpoint {
				if err := expandCheckpoint(ref); err != nil {
					return err
				}
			} else {
				if err := enqueueArtifactProducer(ref); err != nil {
					return err
				}
			}
		}
		return nil
	}

	visitAncestorArtifact := func(vid string) error {
		if excluded[vid] {
			return nil
		}
		a, err := loadArtifact(vid)
		if err != nil {
			return err
		}
		if a.Kind == HGCheckpoint {
			return expandCheckpoint(vid)
		}
		return enqueueArtifactProducer(vid)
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
			if err := sessionVisG.walkEdgeVis(curEdge, nil, cleanVisEdge, visitAncestorArtifact); err != nil {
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
			if err := visitAncestorArtifact(vid); err != nil {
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
