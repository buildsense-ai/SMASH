package pgstore

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"

	"github.com/jackc/pgx/v5"
)

// ContentTarget selects which tables CompactHistoricalContent / RehydrateHistoricalContent operate on.
const (
	ContentTargetAll         = "all"
	ContentTargetProjections = "projections"
	ContentTargetArtifacts   = "artifacts"
)

// CompactContentOptions configures historical inline -> shared content migration
// for pm_projections (body + body_tsv + GIN) and pm_hg_artifacts (body).
type CompactContentOptions struct {
	Scope             string // optional scope filter (empty = all scopes)
	Target            string // "all" (default) | "projections" | "artifacts"
	BatchSize         int    // rows per transactional batch (default 5000)
	MaxRows           int    // optional per-table cap per run (0 = all candidates)
	DryRun            bool   // estimate candidates & logical savings without mutating rows or DDL
	PruneOrphanBodies bool   // remove unreferenced shared body rows after compaction
	VacuumFull        bool   // run VACUUM FULL on compacted table(s) to reclaim OS disk space
}

// CompactContentReport summarizes a dry-run or applied historical content-reuse compaction.
type CompactContentReport struct {
	DryRun                  bool   `json:"dry_run"`
	Target                  string `json:"target"`
	CandidateProjections    int    `json:"candidate_projections"`
	CompactedProjections    int    `json:"compacted_projections"`
	DistinctProjBodies      int    `json:"distinct_projection_bodies"`
	LogicalProjRepeatedB    int64  `json:"logical_projection_repeated_bytes"`
	CandidateArtifacts      int    `json:"candidate_artifacts"`
	CompactedArtifacts      int    `json:"compacted_artifacts"`
	DistinctArtBodies       int    `json:"distinct_artifact_bodies"`
	LogicalArtRepeatedB     int64  `json:"logical_artifact_repeated_bytes"`
	BeforeProjectionBytes   int64  `json:"before_projection_bytes"`
	AfterProjectionBytes    int64  `json:"after_projection_bytes"`
	BeforeArtifactBytes     int64  `json:"before_artifact_bytes"`
	AfterArtifactBytes      int64  `json:"after_artifact_bytes"`
	BeforeTotalBytes        int64  `json:"before_total_bytes"`
	AfterTotalBytes         int64  `json:"after_total_bytes"`
	OrphanProjBodiesPruned  int64  `json:"orphan_projection_bodies_pruned"`
	OrphanArtBodiesPruned   int64  `json:"orphan_artifact_bodies_pruned"`
	VacuumedFull            bool   `json:"vacuumed_full"`
	VerifiedExact           bool   `json:"verified_exact"`
}

// RehydrateContentOptions configures explicit verified rollback from shared content
// back into inline pm_projections.body and pm_hg_artifacts.body.
type RehydrateContentOptions struct {
	Scope             string // optional scope filter (empty = all scopes)
	Target            string // "all" (default) | "projections" | "artifacts"
	BatchSize         int    // rows per transactional batch (default 5000)
	MaxRows           int    // optional per-table cap per run (0 = all candidates)
	DryRun            bool   // inspect candidates without mutating rows
	PruneOrphanBodies bool   // remove unreferenced shared body rows after rehydration
}

// RehydrateContentReport summarizes a dry-run or applied shared -> inline rollback.
type RehydrateContentReport struct {
	DryRun                 bool  `json:"dry_run"`
	Target                 string `json:"target"`
	CandidateProjections   int   `json:"candidate_projections"`
	RehydratedProjections  int   `json:"rehydrated_projections"`
	CandidateArtifacts     int   `json:"candidate_artifacts"`
	RehydratedArtifacts    int   `json:"rehydrated_artifacts"`
	OrphanProjBodiesPruned int64 `json:"orphan_projection_bodies_pruned"`
	OrphanArtBodiesPruned  int64 `json:"orphan_artifact_bodies_pruned"`
	VerifiedExact          bool  `json:"verified_exact"`
}

// ContentTableSizes holds real physical PostgreSQL table + TOAST + index byte sizes.
type ContentTableSizes struct {
	ProjectionsBytes     int64 `json:"projections_bytes"`      // pm_projections + pm_projection_bodies
	ArtifactsBytes       int64 `json:"artifacts_bytes"`        // pm_hg_artifacts + pm_artifact_bodies
	TotalBytes           int64 `json:"total_bytes"`            // ProjectionsBytes + ArtifactsBytes
	PMProjectionsBytes   int64 `json:"pm_projections_bytes"`   // pm_projections only
	PMProjBodiesBytes    int64 `json:"pm_projection_bodies_bytes"`
	PMHGArtifactsBytes   int64 `json:"pm_hg_artifacts_bytes"`
	PMArtBodiesBytes     int64 `json:"pm_artifact_bodies_bytes"`
}

func normalizeContentTarget(t string) (string, error) {
	t = strings.ToLower(strings.TrimSpace(t))
	if t == "" {
		return ContentTargetAll, nil
	}
	switch t {
	case ContentTargetAll, ContentTargetProjections, ContentTargetArtifacts:
		return t, nil
	default:
		return "", fmt.Errorf("pgstore: unknown content target %q (expected all|projections|artifacts)", t)
	}
}

// HasContentReuseSchema reports whether per-scope shared projection/artifact content
// tables, columns, and effective views are installed in the active schema.
func (s *Store) HasContentReuseSchema(ctx context.Context) (bool, error) {
	return hasContentReuseSchemaQuerier(ctx, s.exec())
}

func hasContentReuseSchemaQuerier(ctx context.Context, q interface {
	QueryRow(ctx context.Context, sql string, args ...any) pgx.Row
}) (bool, error) {
	var ok bool
	err := q.QueryRow(ctx, `
		SELECT to_regclass('pm_projection_bodies') IS NOT NULL
		   AND to_regclass('pm_artifact_bodies') IS NOT NULL
		   AND to_regclass('pm_projections_effective') IS NOT NULL
		   AND to_regclass('pm_hg_artifacts_effective') IS NOT NULL
		   AND EXISTS (
		       SELECT 1 FROM pg_attribute
		       WHERE attrelid = 'pm_projections'::regclass
		         AND attname = 'body_sha256'
		         AND NOT attisdropped
		   )
		   AND EXISTS (
		       SELECT 1 FROM pg_attribute
		       WHERE attrelid = 'pm_hg_artifacts'::regclass
		         AND attname = 'body_sha256'
		         AND NOT attisdropped
		   )`).Scan(&ok)
	return ok, err
}

const upgradeContentReuseSchemaSQL = `
CREATE TABLE IF NOT EXISTS pm_projection_bodies (
    scope       text     NOT NULL,
    body_sha256 bytea    NOT NULL CHECK (length(body_sha256) = 32),
    body        text     NOT NULL,
    body_tsv    tsvector GENERATED ALWAYS AS (to_tsvector('simple', body)) STORED,
    PRIMARY KEY (scope, body_sha256),
    CHECK (sha256(convert_to(body, 'UTF8')) = body_sha256)
);
CREATE INDEX IF NOT EXISTS pm_projection_bodies_tsv ON pm_projection_bodies USING GIN (body_tsv);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_trigger
        WHERE tgname = 'pm_projection_bodies_no_update'
          AND tgrelid = 'pm_projection_bodies'::regclass
    ) THEN
        CREATE TRIGGER pm_projection_bodies_no_update
            BEFORE UPDATE ON pm_projection_bodies
            FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
    END IF;
END $$;

ALTER TABLE pm_projections ALTER COLUMN body DROP NOT NULL;
ALTER TABLE pm_projections ADD COLUMN IF NOT EXISTS body_sha256 bytea;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_projections'::regclass AND conname = 'pm_projections_body_sha256_len_check'
    ) THEN
        ALTER TABLE pm_projections
            ADD CONSTRAINT pm_projections_body_sha256_len_check
            CHECK (body_sha256 IS NULL OR length(body_sha256) = 32);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_projections'::regclass AND conname = 'pm_projections_body_sha256_fkey'
    ) THEN
        ALTER TABLE pm_projections
            ADD CONSTRAINT pm_projections_body_sha256_fkey
            FOREIGN KEY (scope, body_sha256) REFERENCES pm_projection_bodies (scope, body_sha256);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_projections'::regclass AND conname = 'pm_projections_body_storage_check'
    ) THEN
        ALTER TABLE pm_projections
            ADD CONSTRAINT pm_projections_body_storage_check
            CHECK (
                (body IS NOT NULL AND body_sha256 IS NULL)
                OR (body IS NULL AND body_sha256 IS NOT NULL)
            );
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS pm_projections_scope_body_sha256
    ON pm_projections (scope, body_sha256, seq)
    WHERE body_sha256 IS NOT NULL;

CREATE TABLE IF NOT EXISTS pm_artifact_bodies (
    scope       text  NOT NULL,
    body_sha256 bytea NOT NULL CHECK (length(body_sha256) = 32),
    body        text  NOT NULL,
    PRIMARY KEY (scope, body_sha256),
    CHECK (sha256(convert_to(body, 'UTF8')) = body_sha256)
);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_trigger
        WHERE tgname = 'pm_artifact_bodies_no_update'
          AND tgrelid = 'pm_artifact_bodies'::regclass
    ) THEN
        CREATE TRIGGER pm_artifact_bodies_no_update
            BEFORE UPDATE ON pm_artifact_bodies
            FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
    END IF;
END $$;

ALTER TABLE pm_hg_artifacts ALTER COLUMN body DROP NOT NULL;
ALTER TABLE pm_hg_artifacts ADD COLUMN IF NOT EXISTS body_sha256 bytea;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_hg_artifacts'::regclass AND conname = 'pm_hg_artifacts_body_sha256_len_check'
    ) THEN
        ALTER TABLE pm_hg_artifacts
            ADD CONSTRAINT pm_hg_artifacts_body_sha256_len_check
            CHECK (body_sha256 IS NULL OR length(body_sha256) = 32);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_hg_artifacts'::regclass AND conname = 'pm_hg_artifacts_body_sha256_fkey'
    ) THEN
        ALTER TABLE pm_hg_artifacts
            ADD CONSTRAINT pm_hg_artifacts_body_sha256_fkey
            FOREIGN KEY (scope, body_sha256) REFERENCES pm_artifact_bodies (scope, body_sha256);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'pm_hg_artifacts'::regclass AND conname = 'pm_hg_artifacts_body_storage_check'
    ) THEN
        ALTER TABLE pm_hg_artifacts
            ADD CONSTRAINT pm_hg_artifacts_body_storage_check
            CHECK (
                (body IS NOT NULL AND body_sha256 IS NULL)
                OR (body IS NULL AND body_sha256 IS NOT NULL)
            );
    END IF;
END $$;

CREATE OR REPLACE VIEW pm_projections_effective AS
SELECT p.scope,
       p.projection_id,
       p.source_id,
       p.parent_projection_id,
       p.byte_start,
       p.byte_end,
       p.digest,
       COALESCE(p.body, pb.body) AS body,
       p.is_meta,
       p.branch_state,
       p.seq,
       COALESCE(p.body_tsv, pb.body_tsv) AS body_tsv,
       p.body_sha256
FROM pm_projections p
LEFT JOIN pm_projection_bodies pb
  ON pb.scope = p.scope AND pb.body_sha256 = p.body_sha256;

CREATE OR REPLACE VIEW pm_hg_artifacts_effective AS
SELECT a.scope,
       a.session_id,
       a.artifact_id,
       a.kind,
       a.step_idx,
       COALESCE(a.body, ab.body) AS body,
       a.entities,
       a.projection_id,
       a.body_sha256
FROM pm_hg_artifacts a
LEFT JOIN pm_artifact_bodies ab
  ON ab.scope = a.scope AND ab.body_sha256 = a.body_sha256;
`

// UpgradeContentReuseSchema idempotently adds per-scope content-reuse tables,
// nullable body_sha256 columns, constraints, and effective views without mutating
// any existing inline projection or artifact rows.
func (s *Store) UpgradeContentReuseSchema(ctx context.Context) error {
	_, err := s.db.Exec(ctx, upgradeContentReuseSchemaSQL)
	if err == nil {
		// Invalidate cached closure reader role grants so new tables/views get REVOKE ALL.
		var curSchema string
		if s.db.QueryRow(ctx, `SELECT current_schema()`).Scan(&curSchema) == nil && curSchema != "" {
			preparedSchemas.Delete(curSchema)
		}
	}
	return err
}

func (s *Store) putProjectionContentAware(ctx context.Context, scope string, p Projection, parent any, sourceDigest []byte, branchState string) error {
	useShared := !s.ContentReuseDisabled()
	if useShared {
		has, err := s.HasContentReuseSchema(ctx)
		if err != nil {
			return err
		}
		useShared = has
	}
	if !useShared {
		if s.tx != nil {
			sp, err := s.tx.Begin(ctx)
			if err != nil {
				return err
			}
			defer sp.Rollback(ctx)
			if _, err := sp.Exec(ctx, `INSERT INTO pm_projections (scope, projection_id, source_id, parent_projection_id, byte_start, byte_end, digest, body, is_meta, branch_state)
				VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)`,
				scope, p.ID, p.Source, parent, p.Start, p.End, sourceDigest, p.Body, p.IsMeta, branchState); err != nil {
				return err
			}
			return sp.Commit(ctx)
		}
		_, err := s.db.Exec(ctx, `INSERT INTO pm_projections (scope, projection_id, source_id, parent_projection_id, byte_start, byte_end, digest, body, is_meta, branch_state)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)`,
			scope, p.ID, p.Source, parent, p.Start, p.End, sourceDigest, p.Body, p.IsMeta, branchState)
		return err
	}

	// Body hash is computed strictly over p.Body UTF-8 bytes, NEVER over sourceDigest!
	bodySum := sha256.Sum256([]byte(p.Body))
	tx, err := s.exec().Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)

	if _, err := tx.Exec(ctx, `
		INSERT INTO pm_projection_bodies (scope, body_sha256, body)
		VALUES ($1, $2, $3)
		ON CONFLICT (scope, body_sha256) DO NOTHING`,
		scope, bodySum[:], p.Body); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, `
		INSERT INTO pm_projections (scope, projection_id, source_id, parent_projection_id, byte_start, byte_end, digest, body, body_sha256, is_meta, branch_state)
		VALUES ($1, $2, $3, $4, $5, $6, $7, NULL, $8, $9, $10)`,
		scope, p.ID, p.Source, parent, p.Start, p.End, sourceDigest, bodySum[:], p.IsMeta, branchState); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

func (s *Store) putArtifactContentAware(ctx context.Context, scope, session string, a HGArtifact, ents []string, projID any) error {
	useShared := !s.ContentReuseDisabled()
	if useShared {
		has, err := s.HasContentReuseSchema(ctx)
		if err != nil {
			return err
		}
		useShared = has
	}
	if !useShared {
		_, err := s.exec().Exec(ctx, `INSERT INTO pm_hg_artifacts (scope, session_id, artifact_id, kind, step_idx, body, entities, projection_id)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8)`,
			scope, session, a.ID, string(a.Kind), a.Step, a.Body, ents, projID)
		return err
	}

	bodySum := sha256.Sum256([]byte(a.Body))
	tx, err := s.exec().Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)

	if _, err := tx.Exec(ctx, `
		INSERT INTO pm_artifact_bodies (scope, body_sha256, body)
		VALUES ($1, $2, $3)
		ON CONFLICT (scope, body_sha256) DO NOTHING`,
		scope, bodySum[:], a.Body); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, `
		INSERT INTO pm_hg_artifacts (scope, session_id, artifact_id, kind, step_idx, body, body_sha256, entities, projection_id)
		VALUES ($1, $2, $3, $4, $5, NULL, $6, $7, $8)`,
		scope, session, a.ID, string(a.Kind), a.Step, bodySum[:], ents, projID); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

// MeasureContentTablesBytes measures real physical table + TOAST + index bytes
// for projection and artifact tables via pg_total_relation_size.
func (s *Store) MeasureContentTablesBytes(ctx context.Context) (ContentTableSizes, error) {
	relSize := func(name string) (int64, error) {
		var exists bool
		if err := s.db.QueryRow(ctx, `SELECT to_regclass($1) IS NOT NULL`, name).Scan(&exists); err != nil {
			return 0, err
		}
		if !exists {
			return 0, nil
		}
		var sz int64
		if err := s.db.QueryRow(ctx, `SELECT pg_total_relation_size($1)`, name).Scan(&sz); err != nil {
			return 0, err
		}
		return sz, nil
	}
	var sz ContentTableSizes
	var err error
	if sz.PMProjectionsBytes, err = relSize("pm_projections"); err != nil {
		return sz, err
	}
	if sz.PMProjBodiesBytes, err = relSize("pm_projection_bodies"); err != nil {
		return sz, err
	}
	if sz.PMHGArtifactsBytes, err = relSize("pm_hg_artifacts"); err != nil {
		return sz, err
	}
	if sz.PMArtBodiesBytes, err = relSize("pm_artifact_bodies"); err != nil {
		return sz, err
	}
	sz.ProjectionsBytes = sz.PMProjectionsBytes + sz.PMProjBodiesBytes
	sz.ArtifactsBytes = sz.PMHGArtifactsBytes + sz.PMArtBodiesBytes
	sz.TotalBytes = sz.ProjectionsBytes + sz.ArtifactsBytes
	return sz, nil
}

// CompactHistoricalContent explicitly migrates inline pm_projections.body / body_tsv
// and/or pm_hg_artifacts.body into per-scope shared content tables in verified batches.
// DryRun=true is strictly read-only and performs no DDL or row mutations.
func (s *Store) CompactHistoricalContent(ctx context.Context, opts CompactContentOptions) (CompactContentReport, error) {
	target, err := normalizeContentTarget(opts.Target)
	if err != nil {
		return CompactContentReport{}, err
	}
	if opts.DryRun && (opts.PruneOrphanBodies || opts.VacuumFull) {
		return CompactContentReport{}, errors.New("pgstore: prune-orphans and vacuum-full require dry_run=false")
	}
	if opts.VacuumFull && (strings.TrimSpace(opts.Scope) != "" || opts.MaxRows > 0) {
		return CompactContentReport{}, errors.New("pgstore: vacuum-full rewrites whole tables and cannot be combined with scope or max-rows")
	}
	batchSize := opts.BatchSize
	if batchSize <= 0 {
		batchSize = 5000
	}
	doProjs := target == ContentTargetAll || target == ContentTargetProjections
	doArts := target == ContentTargetAll || target == ContentTargetArtifacts

	beforeSz, err := s.MeasureContentTablesBytes(ctx)
	if err != nil {
		return CompactContentReport{}, err
	}
	rep := CompactContentReport{
		DryRun:                opts.DryRun,
		Target:                target,
		BeforeProjectionBytes: beforeSz.ProjectionsBytes,
		BeforeArtifactBytes:   beforeSz.ArtifactsBytes,
		BeforeTotalBytes:      beforeSz.TotalBytes,
	}

	// Read-only candidate analysis (works on both legacy and upgraded schemas).
	if doProjs {
		err := s.db.QueryRow(ctx, `
			WITH cands AS (
				SELECT scope, sha256(convert_to(body, 'UTF8')) AS h,
				       octet_length(body)::bigint + COALESCE(octet_length(body_tsv::text), 0)::bigint AS col_bytes
				FROM pm_projections
				WHERE body IS NOT NULL
				  AND ($1 = '' OR scope = $1)
			),
			grouped AS (
				SELECT scope, h, COUNT(*) AS cnt, MAX(col_bytes) AS one_bytes, SUM(col_bytes) AS sum_bytes
				FROM cands
				GROUP BY scope, h
			)
			SELECT COALESCE(SUM(cnt), 0)::int,
			       COUNT(*)::int,
			       COALESCE(SUM(sum_bytes - one_bytes), 0)::bigint
			FROM grouped`, opts.Scope).Scan(&rep.CandidateProjections, &rep.DistinctProjBodies, &rep.LogicalProjRepeatedB)
		if err != nil {
			return rep, fmt.Errorf("analyze inline pm_projections: %w", err)
		}
	}
	if doArts {
		err := s.db.QueryRow(ctx, `
			WITH cands AS (
				SELECT scope, sha256(convert_to(body, 'UTF8')) AS h,
				       octet_length(body)::bigint AS col_bytes
				FROM pm_hg_artifacts
				WHERE body IS NOT NULL
				  AND ($1 = '' OR scope = $1)
			),
			grouped AS (
				SELECT scope, h, COUNT(*) AS cnt, MAX(col_bytes) AS one_bytes, SUM(col_bytes) AS sum_bytes
				FROM cands
				GROUP BY scope, h
			)
			SELECT COALESCE(SUM(cnt), 0)::int,
			       COUNT(*)::int,
			       COALESCE(SUM(sum_bytes - one_bytes), 0)::bigint
			FROM grouped`, opts.Scope).Scan(&rep.CandidateArtifacts, &rep.DistinctArtBodies, &rep.LogicalArtRepeatedB)
		if err != nil {
			return rep, fmt.Errorf("analyze inline pm_hg_artifacts: %w", err)
		}
	}

	if opts.DryRun {
		rep.AfterProjectionBytes = beforeSz.ProjectionsBytes
		rep.AfterArtifactBytes = beforeSz.ArtifactsBytes
		rep.AfterTotalBytes = beforeSz.TotalBytes
		return rep, nil
	}

	if err := s.UpgradeContentReuseSchema(ctx); err != nil {
		return rep, fmt.Errorf("upgrade content reuse schema: %w", err)
	}

	if doProjs && rep.CandidateProjections > 0 {
		remaining := opts.MaxRows
		for {
			lim := batchSize
			if opts.MaxRows > 0 {
				if remaining <= 0 {
					break
				}
				if lim > remaining {
					lim = remaining
				}
			}
			n, err := s.compactProjectionBatch(ctx, opts.Scope, lim)
			if err != nil {
				return rep, err
			}
			rep.CompactedProjections += n
			if opts.MaxRows > 0 {
				remaining -= n
			}
			if n < lim {
				break
			}
		}
	}

	if doArts && rep.CandidateArtifacts > 0 {
		remaining := opts.MaxRows
		for {
			lim := batchSize
			if opts.MaxRows > 0 {
				if remaining <= 0 {
					break
				}
				if lim > remaining {
					lim = remaining
				}
			}
			n, err := s.compactArtifactBatch(ctx, opts.Scope, lim)
			if err != nil {
				return rep, err
			}
			rep.CompactedArtifacts += n
			if opts.MaxRows > 0 {
				remaining -= n
			}
			if n < lim {
				break
			}
		}
	}

	if opts.PruneOrphanBodies {
		if doProjs {
			tag, err := s.db.Exec(ctx, `
				DELETE FROM pm_projection_bodies pb
				WHERE ($1 = '' OR pb.scope = $1)
				  AND NOT EXISTS (
				      SELECT 1 FROM pm_projections p
				      WHERE p.scope = pb.scope AND p.body_sha256 = pb.body_sha256
				  )`, opts.Scope)
			if err != nil {
				return rep, fmt.Errorf("prune orphan pm_projection_bodies: %w", err)
			}
			rep.OrphanProjBodiesPruned = tag.RowsAffected()
		}
		if doArts {
			tag, err := s.db.Exec(ctx, `
				DELETE FROM pm_artifact_bodies ab
				WHERE ($1 = '' OR ab.scope = $1)
				  AND NOT EXISTS (
				      SELECT 1 FROM pm_hg_artifacts a
				      WHERE a.scope = ab.scope AND a.body_sha256 = ab.body_sha256
				  )`, opts.Scope)
			if err != nil {
				return rep, fmt.Errorf("prune orphan pm_artifact_bodies: %w", err)
			}
			rep.OrphanArtBodiesPruned = tag.RowsAffected()
		}
	}

	if opts.VacuumFull {
		if doProjs {
			if _, err := s.db.Exec(ctx, `VACUUM FULL ANALYZE pm_projections`); err != nil {
				return rep, fmt.Errorf("vacuum full pm_projections: %w", err)
			}
			if _, err := s.db.Exec(ctx, `ANALYZE pm_projection_bodies`); err != nil {
				return rep, fmt.Errorf("analyze pm_projection_bodies: %w", err)
			}
		}
		if doArts {
			if _, err := s.db.Exec(ctx, `VACUUM FULL ANALYZE pm_hg_artifacts`); err != nil {
				return rep, fmt.Errorf("vacuum full pm_hg_artifacts: %w", err)
			}
			if _, err := s.db.Exec(ctx, `ANALYZE pm_artifact_bodies`); err != nil {
				return rep, fmt.Errorf("analyze pm_artifact_bodies: %w", err)
			}
		}
		rep.VacuumedFull = true
	}

	afterSz, err := s.MeasureContentTablesBytes(ctx)
	if err != nil {
		return rep, err
	}
	rep.AfterProjectionBytes = afterSz.ProjectionsBytes
	rep.AfterArtifactBytes = afterSz.ArtifactsBytes
	rep.AfterTotalBytes = afterSz.TotalBytes
	rep.VerifiedExact = true
	return rep, nil
}

func (s *Store) compactProjectionBatch(ctx context.Context, scope string, limit int) (int, error) {
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback(ctx)

	if _, err := tx.Exec(ctx, `ALTER TABLE pm_projections DISABLE TRIGGER pm_projections_immutable`); err != nil {
		return 0, fmt.Errorf("disable pm_projections_immutable: %w", err)
	}
	type projCheck struct {
		scope string
		pid   string
		hash  []byte
	}
	rows, err := tx.Query(ctx, `
		WITH batch AS (
			SELECT scope, projection_id, body, sha256(convert_to(body, 'UTF8')) AS h
			FROM pm_projections
			WHERE body IS NOT NULL
			  AND ($1 = '' OR scope = $1)
			ORDER BY seq ASC
			LIMIT $2
			FOR UPDATE
		),
		ins AS (
			INSERT INTO pm_projection_bodies (scope, body_sha256, body)
			SELECT DISTINCT ON (scope, h) scope, h, body
			FROM batch
			ON CONFLICT (scope, body_sha256) DO NOTHING
		),
		upd AS (
			UPDATE pm_projections p
			SET body_sha256 = b.h, body = NULL
			FROM batch b
			WHERE p.scope = b.scope AND p.projection_id = b.projection_id
			RETURNING p.scope, p.projection_id, p.body_sha256
		)
		SELECT scope, projection_id, body_sha256 FROM upd`,
		scope, limit)
	if err != nil {
		return 0, fmt.Errorf("compact pm_projections batch: %w", err)
	}
	var scopes, pids []string
	var hashes [][]byte
	for rows.Next() {
		var pc projCheck
		if err := rows.Scan(&pc.scope, &pc.pid, &pc.hash); err != nil {
			rows.Close()
			return 0, err
		}
		scopes = append(scopes, pc.scope)
		pids = append(pids, pc.pid)
		hashes = append(hashes, pc.hash)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return 0, err
	}
	updated := len(pids)
	if updated > 0 {
		var verified int
		if err := tx.QueryRow(ctx, `
			SELECT COUNT(*)::int
			FROM unnest($1::text[], $2::text[], $3::bytea[]) AS req(scope, projection_id, want_hash)
			JOIN pm_projections p
			  ON p.scope = req.scope AND p.projection_id = req.projection_id
			JOIN pm_projection_bodies pb
			  ON pb.scope = p.scope AND pb.body_sha256 = p.body_sha256
			WHERE p.body IS NULL
			  AND p.body_tsv IS NULL
			  AND p.body_sha256 = req.want_hash
			  AND sha256(convert_to(pb.body, 'UTF8')) = req.want_hash
			  AND pb.body_tsv = to_tsvector('simple', pb.body)`,
			scopes, pids, hashes).Scan(&verified); err != nil {
			return 0, fmt.Errorf("verify pm_projections batch: %w", err)
		}
		if verified != updated {
			return 0, fmt.Errorf("pgstore: projection compaction verification mismatch (%d updated vs %d verified)", updated, verified)
		}
	}
	if _, err := tx.Exec(ctx, `ALTER TABLE pm_projections ENABLE TRIGGER pm_projections_immutable`); err != nil {
		return 0, fmt.Errorf("re-enable pm_projections_immutable: %w", err)
	}
	if err := tx.Commit(ctx); err != nil {
		return 0, err
	}
	return updated, nil
}

func (s *Store) compactArtifactBatch(ctx context.Context, scope string, limit int) (int, error) {
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback(ctx)

	if _, err := tx.Exec(ctx, `ALTER TABLE pm_hg_artifacts DISABLE TRIGGER pm_hg_artifacts_immutable`); err != nil {
		return 0, fmt.Errorf("disable pm_hg_artifacts_immutable: %w", err)
	}
	rows, err := tx.Query(ctx, `
		WITH batch AS (
			SELECT scope, session_id, artifact_id, body, sha256(convert_to(body, 'UTF8')) AS h
			FROM pm_hg_artifacts
			WHERE body IS NOT NULL
			  AND ($1 = '' OR scope = $1)
			ORDER BY scope, session_id, step_idx, artifact_id
			LIMIT $2
			FOR UPDATE
		),
		ins AS (
			INSERT INTO pm_artifact_bodies (scope, body_sha256, body)
			SELECT DISTINCT ON (scope, h) scope, h, body
			FROM batch
			ON CONFLICT (scope, body_sha256) DO NOTHING
		),
		upd AS (
			UPDATE pm_hg_artifacts a
			SET body_sha256 = b.h, body = NULL
			FROM batch b
			WHERE a.scope = b.scope AND a.session_id = b.session_id AND a.artifact_id = b.artifact_id
			RETURNING a.scope, a.session_id, a.artifact_id, a.body_sha256
		)
		SELECT scope, session_id, artifact_id, body_sha256 FROM upd`,
		scope, limit)
	if err != nil {
		return 0, fmt.Errorf("compact pm_hg_artifacts batch: %w", err)
	}
	var scopes, sids, aids []string
	var hashes [][]byte
	for rows.Next() {
		var sc, sid, aid string
		var h []byte
		if err := rows.Scan(&sc, &sid, &aid, &h); err != nil {
			rows.Close()
			return 0, err
		}
		scopes = append(scopes, sc)
		sids = append(sids, sid)
		aids = append(aids, aid)
		hashes = append(hashes, h)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return 0, err
	}
	updated := len(aids)
	if updated > 0 {
		var verified int
		if err := tx.QueryRow(ctx, `
			SELECT COUNT(*)::int
			FROM unnest($1::text[], $2::text[], $3::text[], $4::bytea[]) AS req(scope, session_id, artifact_id, want_hash)
			JOIN pm_hg_artifacts a
			  ON a.scope = req.scope AND a.session_id = req.session_id AND a.artifact_id = req.artifact_id
			JOIN pm_artifact_bodies ab
			  ON ab.scope = a.scope AND ab.body_sha256 = a.body_sha256
			WHERE a.body IS NULL
			  AND a.body_sha256 = req.want_hash
			  AND sha256(convert_to(ab.body, 'UTF8')) = req.want_hash`,
			scopes, sids, aids, hashes).Scan(&verified); err != nil {
			return 0, fmt.Errorf("verify pm_hg_artifacts batch: %w", err)
		}
		if verified != updated {
			return 0, fmt.Errorf("pgstore: artifact compaction verification mismatch (%d updated vs %d verified)", updated, verified)
		}
	}
	if _, err := tx.Exec(ctx, `ALTER TABLE pm_hg_artifacts ENABLE TRIGGER pm_hg_artifacts_immutable`); err != nil {
		return 0, fmt.Errorf("re-enable pm_hg_artifacts_immutable: %w", err)
	}
	if err := tx.Commit(ctx); err != nil {
		return 0, err
	}
	return updated, nil
}

// RehydrateHistoricalContent explicitly rolls back shared projection/artifact bodies
// back into inline pm_projections.body and pm_hg_artifacts.body in verified batches.
func (s *Store) RehydrateHistoricalContent(ctx context.Context, opts RehydrateContentOptions) (RehydrateContentReport, error) {
	target, err := normalizeContentTarget(opts.Target)
	if err != nil {
		return RehydrateContentReport{}, err
	}
	if opts.DryRun && opts.PruneOrphanBodies {
		return RehydrateContentReport{}, errors.New("pgstore: prune-orphans requires dry_run=false")
	}
	hasSchema, err := s.HasContentReuseSchema(ctx)
	if err != nil {
		return RehydrateContentReport{}, err
	}
	rep := RehydrateContentReport{
		DryRun: opts.DryRun,
		Target: target,
	}
	if !hasSchema {
		rep.VerifiedExact = true
		return rep, nil
	}
	batchSize := opts.BatchSize
	if batchSize <= 0 {
		batchSize = 5000
	}
	doProjs := target == ContentTargetAll || target == ContentTargetProjections
	doArts := target == ContentTargetAll || target == ContentTargetArtifacts

	if doProjs {
		if err := s.db.QueryRow(ctx, `
			SELECT COUNT(*)::int FROM pm_projections
			WHERE body_sha256 IS NOT NULL AND ($1 = '' OR scope = $1)`, opts.Scope).Scan(&rep.CandidateProjections); err != nil {
			return rep, err
		}
	}
	if doArts {
		if err := s.db.QueryRow(ctx, `
			SELECT COUNT(*)::int FROM pm_hg_artifacts
			WHERE body_sha256 IS NOT NULL AND ($1 = '' OR scope = $1)`, opts.Scope).Scan(&rep.CandidateArtifacts); err != nil {
			return rep, err
		}
	}
	if opts.DryRun {
		return rep, nil
	}

	if doProjs && rep.CandidateProjections > 0 {
		remaining := opts.MaxRows
		for {
			lim := batchSize
			if opts.MaxRows > 0 {
				if remaining <= 0 {
					break
				}
				if lim > remaining {
					lim = remaining
				}
			}
			n, err := s.rehydrateProjectionBatch(ctx, opts.Scope, lim)
			if err != nil {
				return rep, err
			}
			rep.RehydratedProjections += n
			if opts.MaxRows > 0 {
				remaining -= n
			}
			if n < lim {
				break
			}
		}
	}

	if doArts && rep.CandidateArtifacts > 0 {
		remaining := opts.MaxRows
		for {
			lim := batchSize
			if opts.MaxRows > 0 {
				if remaining <= 0 {
					break
				}
				if lim > remaining {
					lim = remaining
				}
			}
			n, err := s.rehydrateArtifactBatch(ctx, opts.Scope, lim)
			if err != nil {
				return rep, err
			}
			rep.RehydratedArtifacts += n
			if opts.MaxRows > 0 {
				remaining -= n
			}
			if n < lim {
				break
			}
		}
	}

	if opts.PruneOrphanBodies {
		if doProjs {
			tag, err := s.db.Exec(ctx, `
				DELETE FROM pm_projection_bodies pb
				WHERE ($1 = '' OR pb.scope = $1)
				  AND NOT EXISTS (
				      SELECT 1 FROM pm_projections p
				      WHERE p.scope = pb.scope AND p.body_sha256 = pb.body_sha256
				  )`, opts.Scope)
			if err != nil {
				return rep, fmt.Errorf("prune orphan pm_projection_bodies: %w", err)
			}
			rep.OrphanProjBodiesPruned = tag.RowsAffected()
		}
		if doArts {
			tag, err := s.db.Exec(ctx, `
				DELETE FROM pm_artifact_bodies ab
				WHERE ($1 = '' OR ab.scope = $1)
				  AND NOT EXISTS (
				      SELECT 1 FROM pm_hg_artifacts a
				      WHERE a.scope = ab.scope AND a.body_sha256 = ab.body_sha256
				  )`, opts.Scope)
			if err != nil {
				return rep, fmt.Errorf("prune orphan pm_artifact_bodies: %w", err)
			}
			rep.OrphanArtBodiesPruned = tag.RowsAffected()
		}
	}

	rep.VerifiedExact = true
	return rep, nil
}

func (s *Store) rehydrateProjectionBatch(ctx context.Context, scope string, limit int) (int, error) {
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback(ctx)

	if _, err := tx.Exec(ctx, `ALTER TABLE pm_projections DISABLE TRIGGER pm_projections_immutable`); err != nil {
		return 0, fmt.Errorf("disable pm_projections_immutable: %w", err)
	}
	var updated, verified int
	err = tx.QueryRow(ctx, `
		WITH batch AS (
			SELECT p.scope, p.projection_id, p.body_sha256, pb.body
			FROM pm_projections p
			JOIN pm_projection_bodies pb ON pb.scope = p.scope AND pb.body_sha256 = p.body_sha256
			WHERE p.body_sha256 IS NOT NULL
			  AND ($1 = '' OR p.scope = $1)
			ORDER BY p.seq ASC
			LIMIT $2
			FOR UPDATE OF p
		),
		upd AS (
			UPDATE pm_projections p
			SET body = b.body, body_sha256 = NULL
			FROM batch b
			WHERE p.scope = b.scope AND p.projection_id = b.projection_id
			RETURNING p.scope, p.projection_id, p.body, p.body_tsv
		)
		SELECT
			(SELECT COUNT(*)::int FROM upd),
			(SELECT COUNT(*)::int
			 FROM upd u
			 JOIN batch b ON b.scope = u.scope AND b.projection_id = u.projection_id
			 WHERE u.body IS NOT NULL
			   AND sha256(convert_to(u.body, 'UTF8')) = b.body_sha256
			   AND u.body_tsv = to_tsvector('simple', b.body))`,
		scope, limit).Scan(&updated, &verified)
	if err != nil {
		return 0, fmt.Errorf("rehydrate pm_projections batch: %w", err)
	}
	if _, err := tx.Exec(ctx, `ALTER TABLE pm_projections ENABLE TRIGGER pm_projections_immutable`); err != nil {
		return 0, fmt.Errorf("re-enable pm_projections_immutable: %w", err)
	}
	if updated != verified {
		return 0, fmt.Errorf("pgstore: projection rehydration verification mismatch (%d updated vs %d verified)", updated, verified)
	}
	if err := tx.Commit(ctx); err != nil {
		return 0, err
	}
	return updated, nil
}

func (s *Store) rehydrateArtifactBatch(ctx context.Context, scope string, limit int) (int, error) {
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback(ctx)

	if _, err := tx.Exec(ctx, `ALTER TABLE pm_hg_artifacts DISABLE TRIGGER pm_hg_artifacts_immutable`); err != nil {
		return 0, fmt.Errorf("disable pm_hg_artifacts_immutable: %w", err)
	}
	var updated, verified int
	err = tx.QueryRow(ctx, `
		WITH batch AS (
			SELECT a.scope, a.session_id, a.artifact_id, a.body_sha256, ab.body
			FROM pm_hg_artifacts a
			JOIN pm_artifact_bodies ab ON ab.scope = a.scope AND ab.body_sha256 = a.body_sha256
			WHERE a.body_sha256 IS NOT NULL
			  AND ($1 = '' OR a.scope = $1)
			ORDER BY a.scope, a.session_id, a.step_idx, a.artifact_id
			LIMIT $2
			FOR UPDATE OF a
		),
		upd AS (
			UPDATE pm_hg_artifacts a
			SET body = b.body, body_sha256 = NULL
			FROM batch b
			WHERE a.scope = b.scope AND a.session_id = b.session_id AND a.artifact_id = b.artifact_id
			RETURNING a.scope, a.session_id, a.artifact_id, a.body
		)
		SELECT
			(SELECT COUNT(*)::int FROM upd),
			(SELECT COUNT(*)::int
			 FROM upd u
			 JOIN batch b ON b.scope = u.scope AND b.session_id = u.session_id AND b.artifact_id = u.artifact_id
			 WHERE u.body IS NOT NULL
			   AND sha256(convert_to(u.body, 'UTF8')) = b.body_sha256)`,
		scope, limit).Scan(&updated, &verified)
	if err != nil {
		return 0, fmt.Errorf("rehydrate pm_hg_artifacts batch: %w", err)
	}
	if _, err := tx.Exec(ctx, `ALTER TABLE pm_hg_artifacts ENABLE TRIGGER pm_hg_artifacts_immutable`); err != nil {
		return 0, fmt.Errorf("re-enable pm_hg_artifacts_immutable: %w", err)
	}
	if updated != verified {
		return 0, fmt.Errorf("pgstore: artifact rehydration verification mismatch (%d updated vs %d verified)", updated, verified)
	}
	if err := tx.Commit(ctx); err != nil {
		return 0, err
	}
	return updated, nil
}
