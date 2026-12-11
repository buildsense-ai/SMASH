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
type Hyperedge struct {
	ID      string   `json:"id"`
	Step    int      `json:"step"`
	Vis     []string `json:"vis"`
	Out     []string `json:"out"`
	FnEdges []FnEdge `json:"fn_edges,omitempty"`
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
	ents := normalizeEntities(a.Entities)
	var projID any
	if a.ProjectionID != "" {
		projID = a.ProjectionID
	}
	_, err := s.db.Exec(ctx, `INSERT INTO pm_hg_artifacts (scope, session_id, artifact_id, kind, step_idx, body, entities, projection_id)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8)`,
		scope, session, a.ID, string(a.Kind), a.Step, a.Body, ents, projID)
	return err
}

// AppendHyperedge appends h_m = (Vis(m) -> Out(m)) and any paired function edges (c -> r_c) in one transaction.
func (s *Store) AppendHyperedge(ctx context.Context, scope, session string, h Hyperedge) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	if session == "" || h.ID == "" || len(h.Out) == 0 {
		return errors.New("pgstore: hyperedge requires non-empty session, id, and Out(m)")
	}
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_hyperedges (scope, session_id, edge_id, step_idx) VALUES ($1, $2, $3, $4)`,
		scope, session, h.ID, h.Step); err != nil {
		return err
	}
	seenVis := map[string]bool{}
	for _, v := range h.Vis {
		if seenVis[v] {
			continue
		}
		seenVis[v] = true
		if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_vis (scope, session_id, edge_id, artifact_id) VALUES ($1, $2, $3, $4)`,
			scope, session, h.ID, v); err != nil {
			return err
		}
	}
	seenOut := map[string]bool{}
	for _, o := range h.Out {
		if seenOut[o] {
			continue
		}
		seenOut[o] = true
		if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_out (scope, session_id, edge_id, artifact_id) VALUES ($1, $2, $3, $4)`,
			scope, session, h.ID, o); err != nil {
			return err
		}
	}
	for _, fe := range h.FnEdges {
		if _, err := tx.Exec(ctx, `INSERT INTO pm_hg_fn_edges (scope, session_id, call_id, return_id) VALUES ($1, $2, $3, $4)`,
			scope, session, fe.CallID, fe.ReturnID); err != nil {
			return err
		}
	}
	return tx.Commit(ctx)
}

// AppendCheckpoint records an immutable compaction checkpoint and verifies its summary SHA-256 against V_E.
func (s *Store) AppendCheckpoint(ctx context.Context, scope, session string, cp Checkpoint) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	if len(cp.SummarySHA256) != 32 || len(cp.CoveredSubgraphHash) != 32 {
		return errors.New("pgstore: checkpoint hashes must be 32-byte SHA-256 digests")
	}
	var sumKind, sumBody string
	if err := s.db.QueryRow(ctx, `SELECT kind, body FROM pm_hg_artifacts WHERE scope = $1 AND session_id = $2 AND artifact_id = $3`,
		scope, session, cp.SummaryArtifactID).Scan(&sumKind, &sumBody); err != nil {
		return fmt.Errorf("pgstore: checkpoint summary artifact %s: %w", cp.SummaryArtifactID, err)
	}
	if HGKind(sumKind) != HGCheckpoint {
		return fmt.Errorf("pgstore: checkpoint summary artifact %s has kind %q, want %q", cp.SummaryArtifactID, sumKind, HGCheckpoint)
	}
	want := sha256.Sum256([]byte(sumBody))
	if !bytes.Equal(want[:], cp.SummarySHA256) {
		return ErrCheckpointIntegrity
	}
	var prev any
	if cp.PrevCheckpointID != "" {
		prev = cp.PrevCheckpointID
	}
	frontier := cp.FrontierRefs
	if frontier == nil {
		frontier = []string{}
	}
	_, err := s.db.Exec(ctx, `INSERT INTO pm_hg_checkpoints
		(scope, session_id, checkpoint_id, revision, prev_checkpoint_id, summary_artifact_id, summary_sha256, covered_subgraph_sha256, last_message_ref, frontier_refs)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)`,
		scope, session, cp.ID, cp.Revision, prev, cp.SummaryArtifactID, cp.SummarySHA256, cp.CoveredSubgraphHash, cp.LastMessageRef, frontier)
	return err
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
	loadArtifact := func(aid string) (HGArtifact, error) {
		if a, ok := visitedArtifacts[aid]; ok {
			return a, nil
		}
		var a HGArtifact
		var kind string
		if err := tx.QueryRow(ctx, `SELECT artifact_id, kind, step_idx, body, entities, COALESCE(projection_id, '') FROM pm_hg_artifacts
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

	for len(edgeQueue) > 0 {
		curEdge := edgeQueue[0]
		edgeQueue = edgeQueue[1:]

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
			if excluded[vid] {
				continue
			}
			a, err := loadArtifact(vid)
			if err != nil {
				return BacktraceResult{}, err
			}
			if a.Kind == HGCheckpoint {
				if err := expandCheckpoint(vid); err != nil {
					return BacktraceResult{}, err
				}
			} else {
				if err := enqueueArtifactProducer(vid); err != nil {
					return BacktraceResult{}, err
				}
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
