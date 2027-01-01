package pgstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"sort"

	"github.com/jackc/pgx/v5"
)

type projVerifyCandidate struct {
	ID       string
	SourceID string
	ParentID string
	Start    int
	End      int
	Digest   []byte
}

// verifyProjectionBatchTx verifies Visible_T (pm_projection_reason IS NULL) for a
// batch of projections inside an existing REPEATABLE READ transaction without
// invoking per-row PL/pgSQL pm_projection_reason for depth-0 projections.
// Nested projections (parent_projection_id != "") delegate to pm_projection_reason
// inside the same tx so depth < 16 and ancestor chains match SQL bit-for-bit.
func verifyProjectionBatchTx(ctx context.Context, tx pgx.Tx, scope string, cands []projVerifyCandidate) (map[string]bool, error) {
	okMap := make(map[string]bool, len(cands))
	if len(cands) == 0 {
		return okMap, nil
	}

	var nestedIDs []string
	var rootCands []projVerifyCandidate
	srcSet := make(map[string]struct{}, len(cands))
	var srcIDs []string
	seen := make(map[string]struct{}, len(cands))

	for _, c := range cands {
		if c.ID == "" {
			continue
		}
		if _, dup := seen[c.ID]; dup {
			continue
		}
		seen[c.ID] = struct{}{}
		okMap[c.ID] = false
		if c.ParentID != "" {
			nestedIDs = append(nestedIDs, c.ID)
			continue
		}
		rootCands = append(rootCands, c)
		if _, ok := srcSet[c.SourceID]; !ok {
			srcSet[c.SourceID] = struct{}{}
			srcIDs = append(srcIDs, c.SourceID)
		}
	}

	// 1. Nested parent chains: single batched SQL call to pm_projection_reason.
	if len(nestedIDs) > 0 {
		rows, err := tx.Query(ctx, `
			SELECT pid, pm_projection_reason($1, pid) IS NULL
			FROM unnest($2::text[]) AS pid`, scope, nestedIDs)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var pid string
			var valid bool
			if err := rows.Scan(&pid, &valid); err != nil {
				rows.Close()
				return nil, err
			}
			okMap[pid] = valid
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return nil, err
		}
	}

	if len(rootCands) == 0 {
		return okMap, nil
	}

	hasChunkSchema, err := hasSourceChunkSchemaTx(ctx, tx)
	if err != nil {
		return nil, err
	}

	type srcMeta struct {
		withdrawn   bool
		storageMode string
		bodyBytes   int
		bodySHA     []byte
		body        []byte
		bodyIsNull  bool
	}
	sources := make(map[string]srcMeta, len(srcIDs))
	var srows pgx.Rows
	if hasChunkSchema {
		srows, err = tx.Query(ctx, `
			SELECT source_id, withdrawn, storage_mode,
			       COALESCE(body_bytes, -1), COALESCE(body_sha256, ''::bytea),
			       CASE WHEN storage_mode = 'inline' THEN body ELSE NULL END,
			       (body IS NULL)
			FROM pm_sources
			WHERE scope = $1 AND source_id = ANY($2)`, scope, srcIDs)
	} else {
		srows, err = tx.Query(ctx, `
			SELECT source_id, withdrawn, 'inline'::text,
			       -1::int, ''::bytea, body, (body IS NULL)
			FROM pm_sources
			WHERE scope = $1 AND source_id = ANY($2)`, scope, srcIDs)
	}
	if err != nil {
		return nil, err
	}
	for srows.Next() {
		var sid string
		var sm srcMeta
		if err := srows.Scan(&sid, &sm.withdrawn, &sm.storageMode, &sm.bodyBytes, &sm.bodySHA, &sm.body, &sm.bodyIsNull); err != nil {
			srows.Close()
			return nil, err
		}
		sources[sid] = sm
	}
	srows.Close()
	if err := srows.Err(); err != nil {
		return nil, err
	}

	var chunkedCands []projVerifyCandidate
	for _, c := range rootCands {
		sm, exists := sources[c.SourceID]
		if !exists || sm.withdrawn || c.Start < 0 || c.End <= c.Start || len(c.Digest) != 32 {
			continue
		}
		switch sm.storageMode {
		case SourceStorageInline:
			if sm.bodyIsNull || c.End > len(sm.body) {
				continue
			}
			sum := sha256.Sum256(sm.body[c.Start:c.End])
			if bytes.Equal(sum[:], c.Digest) {
				okMap[c.ID] = true
			}
		case SourceStorageChunked:
			if !sm.bodyIsNull || sm.bodyBytes < 0 || len(sm.bodySHA) != 32 || c.End > sm.bodyBytes {
				continue
			}
			chunkedCands = append(chunkedCands, c)
		}
	}

	if len(chunkedCands) == 0 {
		return okMap, nil
	}

	// 2. Chunked root projections: fetch only overlapping chunk refs & data once for the whole batch.
	reqSrcs := make([]string, len(chunkedCands))
	reqStarts := make([]int, len(chunkedCands))
	reqEnds := make([]int, len(chunkedCands))
	for i, c := range chunkedCands {
		reqSrcs[i] = c.SourceID
		reqStarts[i] = c.Start
		reqEnds[i] = c.End
	}

	type chunkSlice struct {
		idx       int
		sha       []byte
		byteStart int
		byteEnd   int
		byteLen   int
		data      []byte
		hasChunk  bool
	}
	chunksBySrc := make(map[string][]chunkSlice)
	crows, err := tx.Query(ctx, `
		WITH req AS (
			SELECT DISTINCT src, bstart, bend
			FROM unnest($2::text[], $3::int[], $4::int[]) AS u(src, bstart, bend)
		),
		matched_refs AS (
			SELECT DISTINCT r.source_id, r.chunk_idx, r.chunk_sha256, r.byte_start, r.byte_end
			FROM req q
			JOIN pm_source_chunk_refs r
			  ON r.scope = $1 AND r.source_id = q.src
			 AND r.byte_end > q.bstart AND r.byte_start < q.bend
		)
		SELECT mr.source_id, mr.chunk_idx, mr.chunk_sha256, mr.byte_start, mr.byte_end,
		       COALESCE(c.byte_length, -1), c.data, (c.data IS NOT NULL)
		FROM matched_refs mr
		LEFT JOIN pm_source_chunks c
		  ON c.scope = $1 AND c.chunk_sha256 = mr.chunk_sha256
		ORDER BY mr.source_id, mr.chunk_idx ASC`, scope, reqSrcs, reqStarts, reqEnds)
	if err != nil {
		return nil, err
	}
	for crows.Next() {
		var sid string
		var cs chunkSlice
		if err := crows.Scan(&sid, &cs.idx, &cs.sha, &cs.byteStart, &cs.byteEnd, &cs.byteLen, &cs.data, &cs.hasChunk); err != nil {
			crows.Close()
			return nil, err
		}
		chunksBySrc[sid] = append(chunksBySrc[sid], cs)
	}
	crows.Close()
	if err := crows.Err(); err != nil {
		return nil, err
	}

	// Verify each unique chunk's SHA-256 at most once across the batch.
	verifiedChunk := make(map[string]bool)
	chunkValid := func(cs chunkSlice) bool {
		if !cs.hasChunk || cs.byteLen != (cs.byteEnd-cs.byteStart) || len(cs.data) != cs.byteLen || len(cs.sha) != 32 {
			return false
		}
		key := string(cs.sha)
		if ok, done := verifiedChunk[key]; done {
			return ok
		}
		sum := sha256.Sum256(cs.data)
		ok := bytes.Equal(sum[:], cs.sha)
		verifiedChunk[key] = ok
		return ok
	}

	for _, c := range chunkedCands {
		list := chunksBySrc[c.SourceID]
		if len(list) == 0 {
			continue
		}
		// Binary search for first chunk with byteEnd > c.Start (monotone slices).
		pos := sort.Search(len(list), func(i int) bool { return list[i].byteEnd > c.Start })
		if pos > 0 && list[pos-1].byteEnd > c.Start {
			pos = 0
		}
		cursorPos := c.Start
		prevIdx := -1
		h := sha256.New()
		broken := false
		for i := pos; i < len(list); i++ {
			cs := list[i]
			if cs.byteEnd <= c.Start {
				continue
			}
			if cs.byteStart >= c.End {
				break
			}
			if !chunkValid(cs) {
				broken = true
				break
			}
			if prevIdx >= 0 && cs.idx != prevIdx+1 {
				broken = true
				break
			}
			if cs.byteStart > cursorPos || cs.byteEnd <= cursorPos {
				broken = true
				break
			}
			sliceStart := max(c.Start, cs.byteStart)
			sliceEnd := min(c.End, cs.byteEnd)
			_, _ = h.Write(cs.data[sliceStart-cs.byteStart : sliceEnd-cs.byteStart])
			cursorPos = sliceEnd
			prevIdx = cs.idx
		}
		if !broken && cursorPos == c.End && bytes.Equal(h.Sum(nil), c.Digest) {
			okMap[c.ID] = true
		}
	}

	return okMap, nil
}

func hasSourceChunkSchemaTx(ctx context.Context, tx pgx.Tx) (bool, error) {
	var ok bool
	err := tx.QueryRow(ctx, `
		SELECT to_regclass('pm_source_chunks') IS NOT NULL
		   AND to_regclass('pm_source_chunk_refs') IS NOT NULL
		   AND EXISTS (
		       SELECT 1 FROM pg_attribute
		       WHERE attrelid = 'pm_sources'::regclass
		         AND attname = 'storage_mode'
		         AND NOT attisdropped
		   )`).Scan(&ok)
	return ok, err
}

// verifyRevisionBatchTx verifies pm_revision_reason(scope, doc, rev) IS NULL for a
// batch of (doc_id, revision) pairs inside tx: the revision must exist in pm_revisions,
// carry a non-empty pm_manifest, and every manifest projection must re-prove.
func verifyRevisionBatchTx(ctx context.Context, tx pgx.Tx, scope string, revs []revKey) (map[revKey]bool, error) {
	out := make(map[revKey]bool, len(revs))
	if len(revs) == 0 {
		return out, nil
	}
	unique := make([]revKey, 0, len(revs))
	seen := make(map[revKey]struct{}, len(revs))
	for _, r := range revs {
		if _, dup := seen[r]; dup {
			continue
		}
		seen[r] = struct{}{}
		out[r] = false
		unique = append(unique, r)
	}

	docs := make([]string, len(unique))
	revNums := make([]int, len(unique))
	for i, r := range unique {
		docs[i] = r.Doc
		revNums[i] = r.Rev
	}

	// Verify existence in pm_revisions + fetch all manifest projections in one query.
	revExists := make(map[revKey]bool, len(unique))
	erows, err := tx.Query(ctx, `
		SELECT r.doc_id, r.revision
		FROM unnest($2::text[], $3::int[]) AS u(doc_id, revision)
		JOIN pm_revisions r ON r.scope = $1 AND r.doc_id = u.doc_id AND r.revision = u.revision`,
		scope, docs, revNums)
	if err != nil {
		return nil, err
	}
	for erows.Next() {
		var rk revKey
		if err := erows.Scan(&rk.Doc, &rk.Rev); err != nil {
			erows.Close()
			return nil, err
		}
		revExists[rk] = true
	}
	erows.Close()
	if err := erows.Err(); err != nil {
		return nil, err
	}

	manifestProjs := make(map[revKey][]string, len(unique))
	var cands []projVerifyCandidate
	seenProj := make(map[string]struct{})
	mrows, err := tx.Query(ctx, `
		SELECT m.doc_id, m.revision, m.projection_id,
		       COALESCE(p.source_id, ''), COALESCE(p.parent_projection_id, ''),
		       COALESCE(p.byte_start, -1), COALESCE(p.byte_end, -1), COALESCE(p.digest, ''::bytea),
		       (p.projection_id IS NOT NULL)
		FROM unnest($2::text[], $3::int[]) AS u(doc_id, revision)
		JOIN pm_manifest m ON m.scope = $1 AND m.doc_id = u.doc_id AND m.revision = u.revision
		LEFT JOIN pm_projections p ON p.scope = m.scope AND p.projection_id = m.projection_id`,
		scope, docs, revNums)
	if err != nil {
		return nil, err
	}
	for mrows.Next() {
		var rk revKey
		var pid, srcID, parentID string
		var start, end int
		var digest []byte
		var hasProj bool
		if err := mrows.Scan(&rk.Doc, &rk.Rev, &pid, &srcID, &parentID, &start, &end, &digest, &hasProj); err != nil {
			mrows.Close()
			return nil, err
		}
		manifestProjs[rk] = append(manifestProjs[rk], pid)
		if hasProj {
			if _, dup := seenProj[pid]; !dup {
				seenProj[pid] = struct{}{}
				cands = append(cands, projVerifyCandidate{
					ID:       pid,
					SourceID: srcID,
					ParentID: parentID,
					Start:    start,
					End:      end,
					Digest:   digest,
				})
			}
		}
	}
	mrows.Close()
	if err := mrows.Err(); err != nil {
		return nil, err
	}

	projOK, err := verifyProjectionBatchTx(ctx, tx, scope, cands)
	if err != nil {
		return nil, err
	}

	for _, rk := range unique {
		if !revExists[rk] {
			continue
		}
		pids := manifestProjs[rk]
		if len(pids) == 0 {
			continue
		}
		allOK := true
		for _, pid := range pids {
			if !projOK[pid] {
				allOK = false
				break
			}
		}
		out[rk] = allOK
	}
	return out, nil
}
