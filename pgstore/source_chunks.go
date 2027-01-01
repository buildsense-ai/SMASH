package pgstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"

	"github.com/jackc/pgx/v5"
)

// DefaultSourceChunkSize is the default fixed chunk size (64 KiB) for content-addressed M0 source deduplication.
const DefaultSourceChunkSize = 64 * 1024

// ErrSourceCorrupt is returned when a chunked M0 source fails contiguity, length, or SHA-256 verification.
var ErrSourceCorrupt = errors.New("pgstore: source chunk integrity mismatch")

// SourceStorageMode describes how a pm_sources row stores its raw bytes.
const (
	SourceStorageInline  = "inline"
	SourceStorageChunked = "chunked"
)

// CompactSourcesOptions configures historical inline->chunked M0 source migration.
type CompactSourcesOptions struct {
	Scope             string // optional: restrict to one scope (empty = all scopes)
	SourceID          string // optional: restrict to one source_id (empty = all sources)
	MinBytes          int    // minimum inline byte length to compact (default DefaultSourceChunkSize)
	MaxSources        int    // optional per-run source cap (0 = unlimited)
	DryRun            bool   // estimate savings without mutating any rows or DDL
	PruneOrphanChunks bool   // remove unreferenced pm_source_chunks rows after compaction
	VacuumFull        bool   // run VACUUM FULL pm_sources after compaction to reclaim OS disk space
}

// CompactSourcesReport summarizes a dry-run or applied historical source compaction.
type CompactSourcesReport struct {
	DryRun            bool    `json:"dry_run"`
	CandidateSources  int     `json:"candidate_sources"`
	CompactedSources  int     `json:"compacted_sources"`
	SkippedSources    int     `json:"skipped_sources,omitempty"`
	LogicalBytes      int64   `json:"logical_bytes"`
	UniqueChunkBytes  int64   `json:"unique_chunk_bytes"`
	SavedLogicalBytes int64   `json:"saved_logical_bytes"`
	ReductionPct      float64 `json:"reduction_pct"`
	BeforeTotalBytes  int64   `json:"before_total_bytes"`
	AfterTotalBytes   int64   `json:"after_total_bytes"`
	OrphansPruned     int64   `json:"orphans_pruned"`
	VacuumedFull      bool    `json:"vacuumed_full"`
	VerifiedExact     bool    `json:"verified_exact"`
}

// RehydrateSourcesOptions configures explicit verified rollback from chunked back to inline pm_sources.body.
type RehydrateSourcesOptions struct {
	Scope             string // optional: restrict to one scope (empty = all scopes)
	SourceID          string // optional: restrict to one source_id (empty = all sources)
	MaxSources        int    // optional per-run source cap (0 = unlimited)
	DryRun            bool   // inspect candidates without mutating rows
	PruneOrphanChunks bool   // remove chunks in pm_source_chunks no longer referenced by any source
}

// RehydrateSourcesReport summarizes a dry-run or applied chunked->inline rollback.
type RehydrateSourcesReport struct {
	DryRun            bool  `json:"dry_run"`
	CandidateSources  int   `json:"candidate_sources"`
	RehydratedSources int   `json:"rehydrated_sources"`
	RestoredBytes     int64 `json:"restored_bytes"`
	OrphansPruned     int64 `json:"orphans_pruned"`
	VerifiedExact     bool  `json:"verified_exact"`
}

type sourceChunkPart struct {
	idx    int
	sha256 []byte
	start  int
	end    int
	data   []byte
}

func splitSourceChunks(body []byte, chunkSize int) []sourceChunkPart {
	if chunkSize <= 0 {
		chunkSize = DefaultSourceChunkSize
	}
	if len(body) == 0 {
		return nil
	}
	n := (len(body) + chunkSize - 1) / chunkSize
	parts := make([]sourceChunkPart, 0, n)
	for idx, start := 0, 0; start < len(body); idx, start = idx+1, start+chunkSize {
		end := start + chunkSize
		if end > len(body) {
			end = len(body)
		}
		slice := body[start:end]
		sum := sha256.Sum256(slice)
		parts = append(parts, sourceChunkPart{
			idx:    idx,
			sha256: sum[:],
			start:  start,
			end:    end,
			data:   slice,
		})
	}
	return parts
}

// HasSourceChunkSchema reports whether the current schema has pm_source_chunks,
// pm_source_chunk_refs, and pm_sources.storage_mode installed.
func (s *Store) HasSourceChunkSchema(ctx context.Context) (bool, error) {
	var ok bool
	err := s.exec().QueryRow(ctx, `
		SELECT to_regclass('pm_source_chunks') IS NOT NULL
		   AND to_regclass('pm_source_chunk_refs') IS NOT NULL
		   AND EXISTS (
		       SELECT 1
		       FROM pg_attribute
		       WHERE attrelid = 'pm_sources'::regclass
		         AND attname = 'storage_mode'
		         AND NOT attisdropped
		   )`).Scan(&ok)
	return ok, err
}

const upgradeSourceChunkSchemaSQL = `
ALTER TABLE pm_sources ALTER COLUMN body DROP NOT NULL;
ALTER TABLE pm_sources ADD COLUMN IF NOT EXISTS storage_mode text NOT NULL DEFAULT 'inline';
ALTER TABLE pm_sources ADD COLUMN IF NOT EXISTS body_bytes int;
ALTER TABLE pm_sources ADD COLUMN IF NOT EXISTS body_sha256 bytea;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_sources'::regclass AND conname = 'pm_sources_storage_mode_check'
    ) THEN
        ALTER TABLE pm_sources
            ADD CONSTRAINT pm_sources_storage_mode_check
            CHECK (storage_mode IN ('inline', 'chunked'));
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_sources'::regclass AND conname = 'pm_sources_body_bytes_check'
    ) THEN
        ALTER TABLE pm_sources
            ADD CONSTRAINT pm_sources_body_bytes_check
            CHECK (body_bytes IS NULL OR body_bytes >= 0);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_sources'::regclass AND conname = 'pm_sources_body_sha256_check'
    ) THEN
        ALTER TABLE pm_sources
            ADD CONSTRAINT pm_sources_body_sha256_check
            CHECK (body_sha256 IS NULL OR length(body_sha256) = 32);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_sources'::regclass AND conname = 'pm_sources_storage_check'
    ) THEN
        ALTER TABLE pm_sources
            ADD CONSTRAINT pm_sources_storage_check
            CHECK (
                (storage_mode = 'inline' AND body IS NOT NULL)
                OR (storage_mode = 'chunked' AND body IS NULL AND body_bytes IS NOT NULL AND body_bytes >= 0 AND body_sha256 IS NOT NULL)
            );
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS pm_source_chunks (
    scope        text  NOT NULL,
    chunk_sha256 bytea NOT NULL CHECK (length(chunk_sha256) = 32),
    byte_length  int   NOT NULL CHECK (byte_length > 0),
    data         bytea NOT NULL,
    PRIMARY KEY (scope, chunk_sha256),
    CHECK (octet_length(data) = byte_length)
);

CREATE TABLE IF NOT EXISTS pm_source_chunk_refs (
    scope        text  NOT NULL,
    source_id    text  NOT NULL,
    chunk_idx    int   NOT NULL CHECK (chunk_idx >= 0),
    chunk_sha256 bytea NOT NULL CHECK (length(chunk_sha256) = 32),
    byte_start   int   NOT NULL CHECK (byte_start >= 0),
    byte_end     int   NOT NULL,
    PRIMARY KEY (scope, source_id, chunk_idx),
    CHECK (byte_end > byte_start),
    FOREIGN KEY (scope, source_id) REFERENCES pm_sources (scope, source_id) ON DELETE CASCADE,
    FOREIGN KEY (scope, chunk_sha256) REFERENCES pm_source_chunks (scope, chunk_sha256)
);

CREATE INDEX IF NOT EXISTS pm_source_chunk_refs_range ON pm_source_chunk_refs (scope, source_id, byte_start, byte_end);
CREATE INDEX IF NOT EXISTS pm_source_chunk_refs_chunk ON pm_source_chunk_refs (scope, chunk_sha256);

CREATE OR REPLACE FUNCTION pm_source_length(p_scope text, p_source_id text) RETURNS int LANGUAGE plpgsql STABLE AS $$
DECLARE
    s pm_sources%ROWTYPE;
BEGIN
    SELECT * INTO s FROM pm_sources WHERE scope = p_scope AND source_id = p_source_id;
    IF NOT FOUND THEN RETURN NULL; END IF;
    IF s.storage_mode = 'inline' THEN
        IF s.body IS NULL THEN RETURN NULL; END IF;
        RETURN octet_length(s.body);
    ELSIF s.storage_mode = 'chunked' THEN
        IF s.body IS NOT NULL OR s.body_bytes IS NULL OR s.body_bytes < 0 OR s.body_sha256 IS NULL THEN
            RETURN NULL;
        END IF;
        RETURN s.body_bytes;
    END IF;
    RETURN NULL;
END $$;

CREATE OR REPLACE FUNCTION pm_source_slice(p_scope text, p_source_id text, p_start int, p_end int) RETURNS bytea LANGUAGE plpgsql STABLE AS $$
DECLARE
    s           pm_sources%ROWTYPE;
    rec         record;
    cursor_pos  int := p_start;
    prev_idx    int := -1;
    slice_start int;
    slice_end   int;
    parts       bytea[] := ARRAY[]::bytea[];
    out_bytes   bytea;
BEGIN
    IF p_start IS NULL OR p_end IS NULL OR p_start < 0 OR p_end < p_start THEN
        RETURN NULL;
    END IF;
    SELECT * INTO s FROM pm_sources WHERE scope = p_scope AND source_id = p_source_id;
    IF NOT FOUND THEN RETURN NULL; END IF;

    IF s.storage_mode = 'inline' THEN
        IF s.body IS NULL OR p_end > octet_length(s.body) THEN
            RETURN NULL;
        END IF;
        IF p_start = p_end THEN
            RETURN ''::bytea;
        END IF;
        RETURN substring(s.body FROM p_start + 1 FOR p_end - p_start);
    ELSIF s.storage_mode = 'chunked' THEN
        IF s.body IS NOT NULL OR s.body_bytes IS NULL OR s.body_bytes < 0 OR s.body_sha256 IS NULL OR p_end > s.body_bytes THEN
            RETURN NULL;
        END IF;
        IF p_start = p_end THEN
            RETURN ''::bytea;
        END IF;
        FOR rec IN
            SELECT r.chunk_idx, r.chunk_sha256, r.byte_start, r.byte_end, c.byte_length, c.data
            FROM pm_source_chunk_refs r
            LEFT JOIN pm_source_chunks c ON c.scope = r.scope AND c.chunk_sha256 = r.chunk_sha256
            WHERE r.scope = p_scope
              AND r.source_id = p_source_id
              AND r.byte_end > p_start
              AND r.byte_start < p_end
            ORDER BY r.chunk_idx ASC
        LOOP
            IF rec.data IS NULL THEN RETURN NULL; END IF;
            IF prev_idx >= 0 AND rec.chunk_idx <> prev_idx + 1 THEN RETURN NULL; END IF;
            IF rec.byte_start > cursor_pos OR rec.byte_end <= cursor_pos THEN RETURN NULL; END IF;
            IF rec.byte_length <> (rec.byte_end - rec.byte_start) OR octet_length(rec.data) <> rec.byte_length THEN
                RETURN NULL;
            END IF;
            IF sha256(rec.data) <> rec.chunk_sha256 THEN
                RETURN NULL;
            END IF;
            slice_start := GREATEST(p_start, rec.byte_start);
            slice_end := LEAST(p_end, rec.byte_end);
            parts := array_append(parts, substring(rec.data FROM (slice_start - rec.byte_start) + 1 FOR slice_end - slice_start));
            cursor_pos := slice_end;
            prev_idx := rec.chunk_idx;
        END LOOP;
        IF cursor_pos <> p_end THEN
            RETURN NULL;
        END IF;
        SELECT string_agg(part, ''::bytea ORDER BY ord) INTO out_bytes
        FROM unnest(parts) WITH ORDINALITY AS u(part, ord);
        RETURN COALESCE(out_bytes, ''::bytea);
    END IF;
    RETURN NULL;
END $$;

CREATE OR REPLACE FUNCTION pm_source_body(p_scope text, p_source_id text) RETURNS bytea LANGUAGE plpgsql STABLE AS $$
DECLARE
    s           pm_sources%ROWTYPE;
    rec         record;
    cursor_pos  int := 0;
    expected_ix int := 0;
    parts       bytea[] := ARRAY[]::bytea[];
    out_bytes   bytea;
BEGIN
    SELECT * INTO s FROM pm_sources WHERE scope = p_scope AND source_id = p_source_id;
    IF NOT FOUND THEN RETURN NULL; END IF;

    IF s.storage_mode = 'inline' THEN
        RETURN s.body;
    ELSIF s.storage_mode = 'chunked' THEN
        IF s.body IS NOT NULL OR s.body_bytes IS NULL OR s.body_bytes < 0 OR s.body_sha256 IS NULL THEN
            RETURN NULL;
        END IF;
        IF s.body_bytes = 0 THEN
            IF EXISTS (SELECT 1 FROM pm_source_chunk_refs WHERE scope = p_scope AND source_id = p_source_id) THEN
                RETURN NULL;
            END IF;
            IF sha256(''::bytea) <> s.body_sha256 THEN
                RETURN NULL;
            END IF;
            RETURN ''::bytea;
        END IF;
        FOR rec IN
            SELECT r.chunk_idx, r.chunk_sha256, r.byte_start, r.byte_end, c.byte_length, c.data
            FROM pm_source_chunk_refs r
            LEFT JOIN pm_source_chunks c ON c.scope = r.scope AND c.chunk_sha256 = r.chunk_sha256
            WHERE r.scope = p_scope AND r.source_id = p_source_id
            ORDER BY r.chunk_idx ASC
        LOOP
            IF rec.data IS NULL THEN RETURN NULL; END IF;
            IF rec.chunk_idx <> expected_ix OR rec.byte_start <> cursor_pos THEN RETURN NULL; END IF;
            IF rec.byte_length <> (rec.byte_end - rec.byte_start) OR octet_length(rec.data) <> rec.byte_length THEN
                RETURN NULL;
            END IF;
            IF sha256(rec.data) <> rec.chunk_sha256 THEN
                RETURN NULL;
            END IF;
            parts := array_append(parts, rec.data);
            cursor_pos := rec.byte_end;
            expected_ix := expected_ix + 1;
        END LOOP;
        IF cursor_pos <> s.body_bytes THEN
            RETURN NULL;
        END IF;
        SELECT string_agg(part, ''::bytea ORDER BY ord) INTO out_bytes
        FROM unnest(parts) WITH ORDINALITY AS u(part, ord);
        IF out_bytes IS NULL OR octet_length(out_bytes) <> s.body_bytes OR sha256(out_bytes) <> s.body_sha256 THEN
            RETURN NULL;
        END IF;
        RETURN out_bytes;
    END IF;
    RETURN NULL;
END $$;

CREATE OR REPLACE FUNCTION pm_projection_reason(p_scope text, p_id text) RETURNS text LANGUAGE plpgsql STABLE AS $$
DECLARE
    cur   text := p_id;
    depth int  := 0;
    p     pm_projections%ROWTYPE;
    s     pm_sources%ROWTYPE;
    win   bytea;
BEGIN
    LOOP
        SELECT * INTO p FROM pm_projections WHERE scope = p_scope AND projection_id = cur;
        IF NOT FOUND THEN RETURN 'missing'; END IF;
        SELECT * INTO s FROM pm_sources WHERE scope = p_scope AND source_id = p.source_id;
        IF NOT FOUND THEN RETURN 'missing'; END IF;
        IF s.withdrawn THEN RETURN 'withdrawn'; END IF;
        IF s.storage_mode = 'inline' THEN
            IF s.body IS NULL
               OR p.byte_end > octet_length(s.body)
               OR sha256(substring(s.body FROM p.byte_start + 1 FOR p.byte_end - p.byte_start)) <> p.digest THEN
                RETURN 'drift';
            END IF;
        ELSIF s.storage_mode = 'chunked' THEN
            IF s.body IS NOT NULL OR s.body_bytes IS NULL OR s.body_sha256 IS NULL OR p.byte_end > s.body_bytes THEN
                RETURN 'drift';
            END IF;
            win := pm_source_slice(p_scope, p.source_id, p.byte_start, p.byte_end);
            IF win IS NULL OR octet_length(win) <> (p.byte_end - p.byte_start) OR sha256(win) <> p.digest THEN
                RETURN 'drift';
            END IF;
        ELSE
            RETURN 'drift';
        END IF;
        IF p.parent_projection_id IS NULL THEN RETURN NULL; END IF;
        depth := depth + 1;
        IF depth >= 16 THEN RETURN 'depth'; END IF;
        cur := p.parent_projection_id;
    END LOOP;
END $$;
`

// UpgradeSourceChunkSchema idempotently adds chunked M0 source storage tables, columns, and
// chunk-aware SQL verification functions without modifying any existing inline pm_sources rows.
func (s *Store) UpgradeSourceChunkSchema(ctx context.Context) error {
	_, err := s.db.Exec(ctx, upgradeSourceChunkSchemaSQL)
	return err
}

func (s *Store) putSourceChunkAware(ctx context.Context, scope, id string, body []byte) error {
	if body == nil {
		body = []byte{}
	}
	hasChunkSchema, err := s.HasSourceChunkSchema(ctx)
	if err != nil {
		return err
	}
	if !hasChunkSchema {
		_, err := s.exec().Exec(ctx, `INSERT INTO pm_sources (scope, source_id, body) VALUES ($1, $2, $3)
			ON CONFLICT (scope, source_id) DO UPDATE SET body = EXCLUDED.body, withdrawn = false`, scope, id, body)
		return err
	}

	fullSum := sha256.Sum256(body)
	chunkSize := s.SourceChunkSize()
	useChunked := !s.ChunkedSourcesDisabled() && len(body) >= chunkSize

	tx, err := s.exec().Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)

	if !useChunked {
		if _, err := tx.Exec(ctx, `
			INSERT INTO pm_sources (scope, source_id, body, withdrawn, storage_mode, body_bytes, body_sha256)
			VALUES ($1, $2, $3, false, 'inline', $4, $5)
			ON CONFLICT (scope, source_id) DO UPDATE
			SET body = EXCLUDED.body,
			    withdrawn = false,
			    storage_mode = 'inline',
			    body_bytes = EXCLUDED.body_bytes,
			    body_sha256 = EXCLUDED.body_sha256`,
			scope, id, body, len(body), fullSum[:]); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `DELETE FROM pm_source_chunk_refs WHERE scope = $1 AND source_id = $2`, scope, id); err != nil {
			return err
		}
		return tx.Commit(ctx)
	}

	if _, err := writeChunkedSourceInTx(ctx, tx, scope, id, body, fullSum[:], chunkSize, false); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

func writeChunkedSourceInTx(ctx context.Context, tx pgx.Tx, scope, id string, body, fullSum []byte, chunkSize int, preserveWithdrawn bool) (int64, error) {
	parts := splitSourceChunks(body, chunkSize)

	// Deduplicate chunks within this source before bulk upsert into pm_source_chunks.
	seen := make(map[string]struct{}, len(parts))
	uniqHashes := make([][]byte, 0, len(parts))
	uniqLens := make([]int32, 0, len(parts))
	uniqData := make([][]byte, 0, len(parts))

	refIdxs := make([]int32, len(parts))
	refHashes := make([][]byte, len(parts))
	refStarts := make([]int32, len(parts))
	refEnds := make([]int32, len(parts))

	for i, p := range parts {
		refIdxs[i] = int32(p.idx)
		refHashes[i] = p.sha256
		refStarts[i] = int32(p.start)
		refEnds[i] = int32(p.end)
		key := string(p.sha256)
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		uniqHashes = append(uniqHashes, p.sha256)
		uniqLens = append(uniqLens, int32(len(p.data)))
		uniqData = append(uniqData, p.data)
	}

	var insertedChunkBytes int64
	if len(uniqHashes) > 0 {
		if err := tx.QueryRow(ctx, `
			WITH ins AS (
				INSERT INTO pm_source_chunks (scope, chunk_sha256, byte_length, data)
				SELECT $1, u.h, u.l, u.d
				FROM unnest($2::bytea[], $3::int[], $4::bytea[]) AS u(h, l, d)
				ON CONFLICT (scope, chunk_sha256) DO NOTHING
				RETURNING byte_length
			)
			SELECT COALESCE(SUM(byte_length), 0) FROM ins`,
			scope, uniqHashes, uniqLens, uniqData).Scan(&insertedChunkBytes); err != nil {
			return 0, fmt.Errorf("insert pm_source_chunks: %w", err)
		}
	}

	if preserveWithdrawn {
		if _, err := tx.Exec(ctx, `
			INSERT INTO pm_sources (scope, source_id, body, withdrawn, storage_mode, body_bytes, body_sha256)
			VALUES ($1, $2, NULL, false, 'chunked', $3, $4)
			ON CONFLICT (scope, source_id) DO UPDATE
			SET body = NULL,
			    storage_mode = 'chunked',
			    body_bytes = EXCLUDED.body_bytes,
			    body_sha256 = EXCLUDED.body_sha256`,
			scope, id, len(body), fullSum); err != nil {
			return 0, fmt.Errorf("upsert chunked pm_sources: %w", err)
		}
	} else {
		if _, err := tx.Exec(ctx, `
			INSERT INTO pm_sources (scope, source_id, body, withdrawn, storage_mode, body_bytes, body_sha256)
			VALUES ($1, $2, NULL, false, 'chunked', $3, $4)
			ON CONFLICT (scope, source_id) DO UPDATE
			SET body = NULL,
			    withdrawn = false,
			    storage_mode = 'chunked',
			    body_bytes = EXCLUDED.body_bytes,
			    body_sha256 = EXCLUDED.body_sha256`,
			scope, id, len(body), fullSum); err != nil {
			return 0, fmt.Errorf("upsert chunked pm_sources: %w", err)
		}
	}

	if _, err := tx.Exec(ctx, `DELETE FROM pm_source_chunk_refs WHERE scope = $1 AND source_id = $2`, scope, id); err != nil {
		return 0, fmt.Errorf("clear pm_source_chunk_refs: %w", err)
	}
	if len(refIdxs) > 0 {
		if _, err := tx.Exec(ctx, `
			INSERT INTO pm_source_chunk_refs (scope, source_id, chunk_idx, chunk_sha256, byte_start, byte_end)
			SELECT $1, $2, u.idx, u.h, u.st, u.en
			FROM unnest($3::int[], $4::bytea[], $5::int[], $6::int[]) AS u(idx, h, st, en)`,
			scope, id, refIdxs, refHashes, refStarts, refEnds); err != nil {
			return 0, fmt.Errorf("insert pm_source_chunk_refs: %w", err)
		}
	}
	return insertedChunkBytes, nil
}

// GetSourceBody returns the verbatim raw bytes and withdrawn flag for (scope, id), supporting
// legacy unupgraded databases, inline sources, and chunked sources. For chunked sources, every
// chunk's contiguity, length, and SHA-256 as well as the full-source SHA-256 are verified.
func (s *Store) GetSourceBody(ctx context.Context, scope, id string) ([]byte, bool, error) {
	if err := checkScope(scope); err != nil {
		return nil, false, err
	}
	hasChunkSchema, err := s.HasSourceChunkSchema(ctx)
	if err != nil {
		return nil, false, err
	}
	if !hasChunkSchema {
		var body []byte
		var wd bool
		if err := s.exec().QueryRow(ctx, `SELECT body, withdrawn FROM pm_sources WHERE scope = $1 AND source_id = $2`, scope, id).Scan(&body, &wd); err != nil {
			return nil, false, err
		}
		return body, wd, nil
	}

	var mode string
	var body []byte
	var bodyBytes *int
	var bodySHA []byte
	var wd bool
	if err := s.exec().QueryRow(ctx, `
		SELECT storage_mode, body, body_bytes, body_sha256, withdrawn
		FROM pm_sources
		WHERE scope = $1 AND source_id = $2`, scope, id).Scan(&mode, &body, &bodyBytes, &bodySHA, &wd); err != nil {
		return nil, false, err
	}
	switch mode {
	case SourceStorageInline:
		if body == nil {
			return nil, wd, fmt.Errorf("%w: inline source %s has NULL body", ErrSourceCorrupt, id)
		}
		return body, wd, nil
	case SourceStorageChunked:
		if body != nil || bodyBytes == nil || *bodyBytes < 0 || len(bodySHA) != 32 {
			return nil, wd, fmt.Errorf("%w: chunked source %s metadata invalid", ErrSourceCorrupt, id)
		}
		reconstructed, err := reconstructChunkedSource(ctx, s.exec(), scope, id, *bodyBytes, bodySHA)
		if err != nil {
			return nil, wd, err
		}
		return reconstructed, wd, nil
	default:
		return nil, wd, fmt.Errorf("%w: unknown storage_mode %q on source %s", ErrSourceCorrupt, mode, id)
	}
}

type rowQuerier interface {
	Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error)
}

func reconstructChunkedSource(ctx context.Context, q rowQuerier, scope, id string, expectedBytes int, expectedSHA []byte) ([]byte, error) {
	rows, err := q.Query(ctx, `
		SELECT r.chunk_idx, r.chunk_sha256, r.byte_start, r.byte_end, c.byte_length, c.data
		FROM pm_source_chunk_refs r
		LEFT JOIN pm_source_chunks c ON c.scope = r.scope AND c.chunk_sha256 = r.chunk_sha256
		WHERE r.scope = $1 AND r.source_id = $2
		ORDER BY r.chunk_idx ASC`, scope, id)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	out := make([]byte, 0, expectedBytes)
	expectedIdx := 0
	cursor := 0
	for rows.Next() {
		var idx, bStart, bEnd int
		var chunkSHA, data []byte
		var chunkLen *int
		if err := rows.Scan(&idx, &chunkSHA, &bStart, &bEnd, &chunkLen, &data); err != nil {
			return nil, err
		}
		if chunkLen == nil || data == nil {
			return nil, fmt.Errorf("%w: source %s missing chunk %d", ErrSourceCorrupt, id, idx)
		}
		if idx != expectedIdx || bStart != cursor || bEnd <= bStart {
			return nil, fmt.Errorf("%w: source %s manifest gap at idx=%d (want %d, start=%d want %d)",
				ErrSourceCorrupt, id, idx, expectedIdx, bStart, cursor)
		}
		wantLen := bEnd - bStart
		if *chunkLen != wantLen || len(data) != wantLen {
			return nil, fmt.Errorf("%w: source %s chunk %d length mismatch (%d vs %d)",
				ErrSourceCorrupt, id, idx, len(data), wantLen)
		}
		sum := sha256.Sum256(data)
		if !bytes.Equal(sum[:], chunkSHA) {
			return nil, fmt.Errorf("%w: source %s chunk %d sha256 mismatch", ErrSourceCorrupt, id, idx)
		}
		out = append(out, data...)
		cursor = bEnd
		expectedIdx++
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if cursor != expectedBytes || len(out) != expectedBytes {
		return nil, fmt.Errorf("%w: source %s truncated (%d vs %d bytes)", ErrSourceCorrupt, id, len(out), expectedBytes)
	}
	fullSum := sha256.Sum256(out)
	if !bytes.Equal(fullSum[:], expectedSHA) {
		return nil, fmt.Errorf("%w: source %s full sha256 mismatch", ErrSourceCorrupt, id)
	}
	return out, nil
}

// GetSourceSlice returns the verified byte slice [start:end) of (scope, id), loading only
// overlapping chunks when stored in chunked mode (or substring when inline).
func (s *Store) GetSourceSlice(ctx context.Context, scope, id string, start, end int) ([]byte, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	if start < 0 || end < start {
		return nil, fmt.Errorf("window %d:%d invalid", start, end)
	}
	hasChunkSchema, err := s.HasSourceChunkSchema(ctx)
	if err != nil {
		return nil, err
	}
	if !hasChunkSchema {
		var bodyLen int
		var slice []byte
		if err := s.exec().QueryRow(ctx, `
			SELECT octet_length(body), substring(body FROM $3::int + 1 FOR $4::int - $3::int)
			FROM pm_sources WHERE scope = $1 AND source_id = $2`,
			scope, id, start, end).Scan(&bodyLen, &slice); err != nil {
			return nil, err
		}
		if end > bodyLen || len(slice) != end-start {
			return nil, fmt.Errorf("window %d:%d outside source of %d bytes", start, end, bodyLen)
		}
		return slice, nil
	}

	var mode string
	var bodyBytes *int
	var inlineLen *int
	var bodySHA []byte
	var inlineSlice []byte
	if err := s.exec().QueryRow(ctx, `
		SELECT storage_mode,
		       body_bytes,
		       CASE WHEN storage_mode = 'inline' AND body IS NOT NULL THEN octet_length(body) END,
		       body_sha256,
		       CASE WHEN storage_mode = 'inline' AND body IS NOT NULL AND $4::int <= octet_length(body)
		            THEN substring(body FROM $3::int + 1 FOR $4::int - $3::int)
		       END
		FROM pm_sources
		WHERE scope = $1 AND source_id = $2`,
		scope, id, start, end).Scan(&mode, &bodyBytes, &inlineLen, &bodySHA, &inlineSlice); err != nil {
		return nil, err
	}

	switch mode {
	case SourceStorageInline:
		if inlineLen == nil {
			return nil, fmt.Errorf("%w: inline source %s has NULL body", ErrSourceCorrupt, id)
		}
		if end > *inlineLen {
			return nil, fmt.Errorf("window %d:%d outside source of %d bytes", start, end, *inlineLen)
		}
		if start == end {
			return []byte{}, nil
		}
		if len(inlineSlice) != end-start {
			return nil, fmt.Errorf("%w: inline slice %s length mismatch", ErrSourceCorrupt, id)
		}
		return inlineSlice, nil
	case SourceStorageChunked:
		if bodyBytes == nil || *bodyBytes < 0 || len(bodySHA) != 32 {
			return nil, fmt.Errorf("%w: chunked source %s metadata invalid", ErrSourceCorrupt, id)
		}
		if end > *bodyBytes {
			return nil, fmt.Errorf("window %d:%d outside source of %d bytes", start, end, *bodyBytes)
		}
		if start == end {
			return []byte{}, nil
		}
		rows, err := s.exec().Query(ctx, `
			SELECT r.chunk_idx, r.chunk_sha256, r.byte_start, r.byte_end, c.byte_length, c.data
			FROM pm_source_chunk_refs r
			LEFT JOIN pm_source_chunks c ON c.scope = r.scope AND c.chunk_sha256 = r.chunk_sha256
			WHERE r.scope = $1
			  AND r.source_id = $2
			  AND r.byte_end > $3
			  AND r.byte_start < $4
			ORDER BY r.chunk_idx ASC`, scope, id, start, end)
		if err != nil {
			return nil, err
		}
		defer rows.Close()

		out := make([]byte, 0, end-start)
		cursor := start
		prevIdx := -1
		for rows.Next() {
			var idx, bStart, bEnd int
			var chunkSHA, data []byte
			var chunkLen *int
			if err := rows.Scan(&idx, &chunkSHA, &bStart, &bEnd, &chunkLen, &data); err != nil {
				return nil, err
			}
			if chunkLen == nil || data == nil {
				return nil, fmt.Errorf("%w: source %s missing chunk %d", ErrSourceCorrupt, id, idx)
			}
			if prevIdx >= 0 && idx != prevIdx+1 {
				return nil, fmt.Errorf("%w: source %s non-contiguous chunk %d after %d", ErrSourceCorrupt, id, idx, prevIdx)
			}
			if bStart > cursor || bEnd <= cursor {
				return nil, fmt.Errorf("%w: source %s chunk %d bounds [%d,%d) do not cover cursor %d", ErrSourceCorrupt, id, idx, bStart, bEnd, cursor)
			}
			wantLen := bEnd - bStart
			if *chunkLen != wantLen || len(data) != wantLen {
				return nil, fmt.Errorf("%w: source %s chunk %d length mismatch", ErrSourceCorrupt, id, idx)
			}
			sum := sha256.Sum256(data)
			if !bytes.Equal(sum[:], chunkSHA) {
				return nil, fmt.Errorf("%w: source %s chunk %d sha256 mismatch", ErrSourceCorrupt, id, idx)
			}
			sStart := max(start, bStart)
			sEnd := min(end, bEnd)
			out = append(out, data[sStart-bStart:sEnd-bStart]...)
			cursor = sEnd
			prevIdx = idx
		}
		if err := rows.Err(); err != nil {
			return nil, err
		}
		if cursor != end || len(out) != end-start {
			return nil, fmt.Errorf("%w: source %s incomplete slice [%d,%d)", ErrSourceCorrupt, id, start, end)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%w: unknown storage_mode %q on source %s", ErrSourceCorrupt, mode, id)
	}
}

func (s *Store) measureSourceTablesBytes(ctx context.Context) (int64, error) {
	var total int64
	for _, tbl := range []string{"pm_sources", "pm_source_chunks", "pm_source_chunk_refs"} {
		var exists bool
		if err := s.db.QueryRow(ctx, `SELECT to_regclass($1) IS NOT NULL`, tbl).Scan(&exists); err != nil {
			return 0, err
		}
		if !exists {
			continue
		}
		var sz int64
		if err := s.db.QueryRow(ctx, `SELECT pg_total_relation_size($1)`, tbl).Scan(&sz); err != nil {
			return 0, err
		}
		total += sz
	}
	return total, nil
}

// CompactHistoricalSources migrates eligible historical inline pm_sources rows (>= MinBytes)
// to 64 KiB content-addressed chunk storage with full transactional byte-for-byte verification.
// DryRun computes exact deduplication savings without mutating any rows or DDL.
func (s *Store) CompactHistoricalSources(ctx context.Context, opts CompactSourcesOptions) (CompactSourcesReport, error) {
	minBytes := opts.MinBytes
	if minBytes <= 0 {
		minBytes = s.SourceChunkSize()
	}
	chunkSize := s.SourceChunkSize()
	rep := CompactSourcesReport{
		DryRun:        opts.DryRun,
		VerifiedExact: true,
	}

	beforeBytes, err := s.measureSourceTablesBytes(ctx)
	if err != nil {
		return rep, err
	}
	rep.BeforeTotalBytes = beforeBytes
	rep.AfterTotalBytes = beforeBytes

	hasChunkSchema, err := s.HasSourceChunkSchema(ctx)
	if err != nil {
		return rep, err
	}
	if !hasChunkSchema && !opts.DryRun {
		if err := s.UpgradeSourceChunkSchema(ctx); err != nil {
			return rep, fmt.Errorf("upgrade source chunk schema: %w", err)
		}
		hasChunkSchema = true
	}

	type candKey struct {
		scope    string
		sourceID string
	}
	var cands []candKey
	var q string
	if hasChunkSchema {
		q = `
			SELECT scope, source_id
			FROM pm_sources
			WHERE storage_mode = 'inline'
			  AND body IS NOT NULL
			  AND octet_length(body) >= $1
			  AND ($2 = '' OR scope = $2)
			  AND ($3 = '' OR source_id = $3)
			ORDER BY octet_length(body) DESC, scope ASC, source_id ASC`
	} else {
		q = `
			SELECT scope, source_id
			FROM pm_sources
			WHERE body IS NOT NULL
			  AND octet_length(body) >= $1
			  AND ($2 = '' OR scope = $2)
			  AND ($3 = '' OR source_id = $3)
			ORDER BY octet_length(body) DESC, scope ASC, source_id ASC`
	}
	args := []any{minBytes, opts.Scope, opts.SourceID}
	if opts.MaxSources > 0 {
		q += ` LIMIT $4`
		args = append(args, opts.MaxSources)
	}
	rows, err := s.db.Query(ctx, q, args...)
	if err != nil {
		return rep, err
	}
	for rows.Next() {
		var ck candKey
		if err := rows.Scan(&ck.scope, &ck.sourceID); err != nil {
			rows.Close()
			return rep, err
		}
		cands = append(cands, ck)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return rep, err
	}

	rep.CandidateSources = len(cands)
	uniqueByScope := map[string]int64{} // key: scope + "\x00" + hex(sha256)

	for _, ck := range cands {
		if opts.DryRun {
			var body []byte
			if err := s.db.QueryRow(ctx, `SELECT body FROM pm_sources WHERE scope = $1 AND source_id = $2`, ck.scope, ck.sourceID).Scan(&body); err != nil {
				if errors.Is(err, pgx.ErrNoRows) {
					rep.SkippedSources++
					continue
				}
				return rep, err
			}
			if body == nil || len(body) < minBytes {
				rep.SkippedSources++
				continue
			}
			rep.LogicalBytes += int64(len(body))
			for _, p := range splitSourceChunks(body, chunkSize) {
				k := ck.scope + "\x00" + hex.EncodeToString(p.sha256)
				if _, exists := uniqueByScope[k]; !exists {
					// Check if chunk already exists on disk (if chunk schema exists).
					alreadyStored := false
					if hasChunkSchema {
						_ = s.db.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM pm_source_chunks WHERE scope = $1 AND chunk_sha256 = $2)`, ck.scope, p.sha256).Scan(&alreadyStored)
					}
					if alreadyStored {
						uniqueByScope[k] = 0
					} else {
						uniqueByScope[k] = int64(len(p.data))
						rep.UniqueChunkBytes += int64(len(p.data))
					}
				}
			}
			continue
		}

		// Applied mode: transactional compact + byte-for-byte SQL reconstruction proof!
		tx, err := s.db.Begin(ctx)
		if err != nil {
			return rep, err
		}
		var mode string
		var body []byte
		err = tx.QueryRow(ctx, `
			SELECT storage_mode, body
			FROM pm_sources
			WHERE scope = $1 AND source_id = $2
			FOR UPDATE`, ck.scope, ck.sourceID).Scan(&mode, &body)
		if errors.Is(err, pgx.ErrNoRows) || mode != SourceStorageInline || body == nil || len(body) < minBytes {
			_ = tx.Rollback(ctx)
			rep.SkippedSources++
			continue
		}
		if err != nil {
			_ = tx.Rollback(ctx)
			return rep, err
		}

		fullSum := sha256.Sum256(body)
		insertedBytes, err := writeChunkedSourceInTx(ctx, tx, ck.scope, ck.sourceID, body, fullSum[:], chunkSize, true)
		if err != nil {
			_ = tx.Rollback(ctx)
			return rep, fmt.Errorf("compact source %s/%s: %w", ck.scope, ck.sourceID, err)
		}

		// Verify exact SQL reconstruction AND full digest inside the same transaction before commit.
		var reconstructed []byte
		if err := tx.QueryRow(ctx, `SELECT pm_source_body($1, $2)`, ck.scope, ck.sourceID).Scan(&reconstructed); err != nil {
			_ = tx.Rollback(ctx)
			return rep, fmt.Errorf("verify compacted source %s/%s: %w", ck.scope, ck.sourceID, err)
		}
		if !bytes.Equal(reconstructed, body) {
			_ = tx.Rollback(ctx)
			return rep, fmt.Errorf("%w: compacted source %s/%s reconstruction mismatch", ErrSourceCorrupt, ck.scope, ck.sourceID)
		}

		if err := tx.Commit(ctx); err != nil {
			return rep, err
		}
		rep.CompactedSources++
		rep.LogicalBytes += int64(len(body))
		rep.UniqueChunkBytes += insertedBytes
	}

	if rep.LogicalBytes > rep.UniqueChunkBytes {
		rep.SavedLogicalBytes = rep.LogicalBytes - rep.UniqueChunkBytes
	}
	if rep.LogicalBytes > 0 {
		rep.ReductionPct = (float64(rep.SavedLogicalBytes) / float64(rep.LogicalBytes)) * 100.0
	}

	if !opts.DryRun && opts.PruneOrphanChunks && hasChunkSchema {
		pruned, err := s.pruneOrphanSourceChunks(ctx, opts.Scope)
		if err != nil {
			return rep, err
		}
		rep.OrphansPruned = pruned
	}

	if !opts.DryRun && opts.VacuumFull {
		if _, err := s.db.Exec(ctx, `VACUUM FULL pm_sources`); err != nil {
			return rep, fmt.Errorf("vacuum full pm_sources: %w", err)
		}
		rep.VacuumedFull = true
	}

	afterBytes, err := s.measureSourceTablesBytes(ctx)
	if err != nil {
		return rep, err
	}
	rep.AfterTotalBytes = afterBytes
	return rep, nil
}

// RehydrateHistoricalSources restores chunked pm_sources rows back into inline pm_sources.body
// after verifying every chunk and full-source SHA-256. Any missing or corrupt chunk fails closed
// and rolls back without modifying pm_sources.
func (s *Store) RehydrateHistoricalSources(ctx context.Context, opts RehydrateSourcesOptions) (RehydrateSourcesReport, error) {
	rep := RehydrateSourcesReport{
		DryRun:        opts.DryRun,
		VerifiedExact: true,
	}
	hasChunkSchema, err := s.HasSourceChunkSchema(ctx)
	if err != nil || !hasChunkSchema {
		return rep, err
	}

	type candKey struct {
		scope    string
		sourceID string
	}
	q := `
		SELECT scope, source_id
		FROM pm_sources
		WHERE storage_mode = 'chunked'
		  AND ($1 = '' OR scope = $1)
		  AND ($2 = '' OR source_id = $2)
		ORDER BY scope ASC, source_id ASC`
	args := []any{opts.Scope, opts.SourceID}
	if opts.MaxSources > 0 {
		q += ` LIMIT $3`
		args = append(args, opts.MaxSources)
	}
	rows, err := s.db.Query(ctx, q, args...)
	if err != nil {
		return rep, err
	}
	var cands []candKey
	for rows.Next() {
		var ck candKey
		if err := rows.Scan(&ck.scope, &ck.sourceID); err != nil {
			rows.Close()
			return rep, err
		}
		cands = append(cands, ck)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return rep, err
	}
	rep.CandidateSources = len(cands)

	for _, ck := range cands {
		if opts.DryRun {
			body, _, err := s.GetSourceBody(ctx, ck.scope, ck.sourceID)
			if err != nil {
				return rep, err
			}
			rep.RestoredBytes += int64(len(body))
			continue
		}

		tx, err := s.db.Begin(ctx)
		if err != nil {
			return rep, err
		}
		var mode string
		var bodyBytes *int
		var bodySHA []byte
		err = tx.QueryRow(ctx, `
			SELECT storage_mode, body_bytes, body_sha256
			FROM pm_sources
			WHERE scope = $1 AND source_id = $2
			FOR UPDATE`, ck.scope, ck.sourceID).Scan(&mode, &bodyBytes, &bodySHA)
		if errors.Is(err, pgx.ErrNoRows) || mode != SourceStorageChunked {
			_ = tx.Rollback(ctx)
			continue
		}
		if err != nil {
			_ = tx.Rollback(ctx)
			return rep, err
		}
		if bodyBytes == nil || *bodyBytes < 0 || len(bodySHA) != 32 {
			_ = tx.Rollback(ctx)
			return rep, fmt.Errorf("%w: chunked source %s/%s metadata invalid", ErrSourceCorrupt, ck.scope, ck.sourceID)
		}

		reconstructed, err := reconstructChunkedSource(ctx, tx, ck.scope, ck.sourceID, *bodyBytes, bodySHA)
		if err != nil {
			_ = tx.Rollback(ctx)
			return rep, err
		}

		if _, err := tx.Exec(ctx, `
			UPDATE pm_sources
			SET body = $3,
			    storage_mode = 'inline',
			    body_bytes = $4,
			    body_sha256 = $5
			WHERE scope = $1 AND source_id = $2`,
			ck.scope, ck.sourceID, reconstructed, len(reconstructed), bodySHA); err != nil {
			_ = tx.Rollback(ctx)
			return rep, fmt.Errorf("rehydrate pm_sources %s/%s: %w", ck.scope, ck.sourceID, err)
		}
		if _, err := tx.Exec(ctx, `DELETE FROM pm_source_chunk_refs WHERE scope = $1 AND source_id = $2`, ck.scope, ck.sourceID); err != nil {
			_ = tx.Rollback(ctx)
			return rep, fmt.Errorf("delete pm_source_chunk_refs %s/%s: %w", ck.scope, ck.sourceID, err)
		}
		if err := tx.Commit(ctx); err != nil {
			return rep, err
		}
		rep.RehydratedSources++
		rep.RestoredBytes += int64(len(reconstructed))
	}

	if !opts.DryRun && opts.PruneOrphanChunks {
		pruned, err := s.pruneOrphanSourceChunks(ctx, opts.Scope)
		if err != nil {
			return rep, err
		}
		rep.OrphansPruned = pruned
	}
	return rep, nil
}

func (s *Store) pruneOrphanSourceChunks(ctx context.Context, scope string) (int64, error) {
	tag, err := s.db.Exec(ctx, `
		DELETE FROM pm_source_chunks c
		WHERE ($1 = '' OR c.scope = $1)
		  AND NOT EXISTS (
		      SELECT 1
		      FROM pm_source_chunk_refs r
		      WHERE r.scope = c.scope AND r.chunk_sha256 = c.chunk_sha256
		  )`, scope)
	if err != nil {
		return 0, fmt.Errorf("prune orphan pm_source_chunks: %w", err)
	}
	return tag.RowsAffected(), nil
}
