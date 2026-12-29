-- PledgeMem reference store, PostgreSQL >= 14.
--
-- Three layers inside a memory scope (paper Section 3.1, Appendix A.1):
--   E  pm_sources       execution-log sources (session tapes). These model storage the memory
--                       layer does not own: a source can drift (bytes change), be withdrawn
--                       (revoked) or go missing (row deleted). Nothing here prevents that; the
--                       read path detects it.
--   M  pm_projections   source-backed projections. Each pins a byte window of its source by
--                       SHA-256, and optionally a parent projection. Immutable.
--   D  pm_documents / pm_revisions / pm_entries / pm_links / pm_manifest
--                       revisioned diary documents. A revision holds entries with stable entry
--                       IDs (eid), typed links to pinned (document, revision, eid) targets, and a
--                       source manifest at document-revision granularity. Revisions are
--                       immutable; a document's head pointer only moves forward.

CREATE TABLE pm_sources (
    scope      text    NOT NULL,
    source_id  text    NOT NULL,
    body       bytea   NOT NULL,
    withdrawn  boolean NOT NULL DEFAULT false,
    PRIMARY KEY (scope, source_id)
);

CREATE TABLE pm_projections (
    scope                text      NOT NULL,
    projection_id        text      NOT NULL,
    source_id            text      NOT NULL,
    parent_projection_id text,
    byte_start           int       NOT NULL CHECK (byte_start >= 0),
    byte_end             int       NOT NULL,
    digest               bytea     NOT NULL CHECK (length(digest) = 32),
    body                 text      NOT NULL,
    is_meta              boolean   NOT NULL DEFAULT false,
    branch_state         text      NOT NULL DEFAULT 'active' CHECK (branch_state IN ('active', 'inactive')),
    seq                  bigserial NOT NULL UNIQUE,
    body_tsv             tsvector  GENERATED ALWAYS AS (to_tsvector('simple', body)) STORED,
    PRIMARY KEY (scope, projection_id),
    CHECK (byte_end > byte_start)
);

CREATE INDEX pm_projections_scope_seq ON pm_projections (scope, seq);
CREATE INDEX pm_projections_body_tsv ON pm_projections USING GIN (body_tsv);

CREATE TABLE pm_documents (
    scope         text NOT NULL,
    doc_id        text NOT NULL,
    head_revision int  NOT NULL CHECK (head_revision >= 1),
    PRIMARY KEY (scope, doc_id)
);

CREATE TABLE pm_revisions (
    scope    text NOT NULL,
    doc_id   text NOT NULL,
    revision int  NOT NULL CHECK (revision >= 1),
    PRIMARY KEY (scope, doc_id, revision)
);

CREATE TABLE pm_manifest (
    scope         text NOT NULL,
    doc_id        text NOT NULL,
    revision      int  NOT NULL,
    projection_id text NOT NULL,
    PRIMARY KEY (scope, doc_id, revision, projection_id),
    FOREIGN KEY (scope, doc_id, revision) REFERENCES pm_revisions
);

CREATE TABLE pm_entries (
    scope    text     NOT NULL,
    doc_id   text     NOT NULL,
    revision int      NOT NULL,
    eid      text     NOT NULL,
    body     text     NOT NULL,
    status   text     NOT NULL CHECK (status IN ('active', 'withdrawn')),
    body_tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', body)) STORED,
    PRIMARY KEY (scope, doc_id, revision, eid),
    FOREIGN KEY (scope, doc_id, revision) REFERENCES pm_revisions
);

CREATE INDEX pm_entries_body_tsv ON pm_entries USING GIN (body_tsv);

CREATE TABLE pm_links (
    scope        text NOT NULL,
    doc_id       text NOT NULL,
    revision     int  NOT NULL,
    src_eid      text NOT NULL,
    kind         text NOT NULL CHECK (kind IN ('requires', 'corrects', 'supplements', 'supersedes', 'related', 'continues', 'derived_from', 'used')),
    dst_doc      text NOT NULL,
    dst_revision int  NOT NULL,
    dst_eid      text NOT NULL,
    PRIMARY KEY (scope, doc_id, revision, src_eid, kind, dst_doc, dst_revision, dst_eid),
    FOREIGN KEY (scope, doc_id, revision, src_eid) REFERENCES pm_entries
);

CREATE INDEX pm_links_dst ON pm_links (scope, dst_doc, dst_eid) WHERE kind IN ('corrects', 'supplements', 'supersedes');
CREATE INDEX pm_manifest_projection ON pm_manifest (scope, projection_id);

-- Optional entry-granularity provenance manifest (SmashFormal.Optimizations EntryManifest, closing Remark 1).
CREATE TABLE pm_entry_manifest (
    scope         text NOT NULL,
    doc_id        text NOT NULL,
    revision      int  NOT NULL,
    eid           text NOT NULL,
    projection_id text NOT NULL,
    PRIMARY KEY (scope, doc_id, revision, eid, projection_id),
    FOREIGN KEY (scope, doc_id, revision, eid) REFERENCES pm_entries
);
CREATE INDEX pm_entry_manifest_projection ON pm_entry_manifest (scope, projection_id);

-- Append-only layers: projections and every revision table reject UPDATE and DELETE.
CREATE FUNCTION pm_reject_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'pledgemem: % is append-only', TG_TABLE_NAME USING ERRCODE = 'restrict_violation';
END $$;

CREATE TRIGGER pm_projections_immutable BEFORE UPDATE OR DELETE ON pm_projections FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_revisions_immutable   BEFORE UPDATE OR DELETE ON pm_revisions   FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_manifest_immutable    BEFORE UPDATE OR DELETE ON pm_manifest    FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_entries_immutable     BEFORE UPDATE OR DELETE ON pm_entries     FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_links_immutable       BEFORE UPDATE OR DELETE ON pm_links       FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_entry_manifest_immutable BEFORE UPDATE OR DELETE ON pm_entry_manifest FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();

CREATE FUNCTION pm_head_forward() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'pledgemem: documents are never deleted' USING ERRCODE = 'restrict_violation';
    END IF;
    IF NEW.head_revision <= OLD.head_revision OR NEW.doc_id <> OLD.doc_id OR NEW.scope <> OLD.scope THEN
        RAISE EXCEPTION 'pledgemem: a document head only moves forward' USING ERRCODE = 'restrict_violation';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER pm_documents_forward BEFORE UPDATE OR DELETE ON pm_documents FOR EACH ROW EXECUTE FUNCTION pm_head_forward();

-- Visible_T for one projection: NULL when it re-proves against its origin, else the first failing
-- reason. Walks the parent chain to depth 16 and fails closed beyond it.
CREATE FUNCTION pm_projection_reason(p_scope text, p_id text) RETURNS text LANGUAGE plpgsql STABLE AS $$
DECLARE
    cur   text := p_id;
    depth int  := 0;
    p     pm_projections%ROWTYPE;
    s     pm_sources%ROWTYPE;
BEGIN
    LOOP
        SELECT * INTO p FROM pm_projections WHERE scope = p_scope AND projection_id = cur;
        IF NOT FOUND THEN RETURN 'missing'; END IF;
        SELECT * INTO s FROM pm_sources WHERE scope = p_scope AND source_id = p.source_id;
        IF NOT FOUND THEN RETURN 'missing'; END IF;
        IF s.withdrawn THEN RETURN 'withdrawn'; END IF;
        IF p.byte_end > length(s.body)
           OR sha256(substring(s.body FROM p.byte_start + 1 FOR p.byte_end - p.byte_start)) <> p.digest THEN
            RETURN 'drift';
        END IF;
        IF p.parent_projection_id IS NULL THEN RETURN NULL; END IF;
        depth := depth + 1;
        IF depth >= 16 THEN RETURN 'depth'; END IF;
        cur := p.parent_projection_id;
    END LOOP;
END $$;

-- Visible_T for one document revision (manifest granularity): it must exist, carry a non-empty
-- manifest, and every manifest projection must re-prove.
CREATE FUNCTION pm_revision_reason(p_scope text, p_doc text, p_rev int) RETURNS text LANGUAGE plpgsql STABLE AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pm_revisions WHERE scope = p_scope AND doc_id = p_doc AND revision = p_rev) THEN
        RETURN 'missing';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pm_manifest WHERE scope = p_scope AND doc_id = p_doc AND revision = p_rev) THEN
        RETURN 'missing';
    END IF;
    RETURN (SELECT min(r) FROM (SELECT pm_projection_reason(p_scope, projection_id) AS r
                                FROM pm_manifest WHERE scope = p_scope AND doc_id = p_doc AND revision = p_rev) x);
END $$;

-- Visible_T for one entry revision (entry-manifest granularity; falls back to pm_revision_reason
-- when a revision was committed without pm_entry_manifest rows).
CREATE FUNCTION pm_entry_reason(p_scope text, p_doc text, p_rev int, p_eid text) RETURNS text LANGUAGE plpgsql STABLE AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pm_entries WHERE scope = p_scope AND doc_id = p_doc AND revision = p_rev AND eid = p_eid) THEN
        RETURN 'missing';
    END IF;
    IF EXISTS (SELECT 1 FROM pm_entry_manifest WHERE scope = p_scope AND doc_id = p_doc AND revision = p_rev) THEN
        IF NOT EXISTS (SELECT 1 FROM pm_entry_manifest WHERE scope = p_scope AND doc_id = p_doc AND revision = p_rev AND eid = p_eid) THEN
            RETURN 'missing';
        END IF;
        RETURN (SELECT min(r) FROM (SELECT pm_projection_reason(p_scope, projection_id) AS r
                                    FROM pm_entry_manifest
                                    WHERE scope = p_scope AND doc_id = p_doc AND revision = p_rev AND eid = p_eid) x);
    END IF;
    RETURN pm_revision_reason(p_scope, p_doc, p_rev);
END $$;

-- Session Execution Hypergraph E = (V_E, H_E, F_E) with compaction checkpoints (Section 2.1, Def. 1).
CREATE TABLE pm_hg_artifacts (
    scope         text   NOT NULL,
    session_id    text   NOT NULL,
    artifact_id   text   NOT NULL,
    kind          text   NOT NULL CHECK (kind IN ('message', 'tool_call', 'tool_return', 'checkpoint', 'tool_schema')),
    step_idx      int    NOT NULL CHECK (step_idx >= 0),
    body          text   NOT NULL,
    entities      text[] NOT NULL DEFAULT '{}',
    projection_id text,
    PRIMARY KEY (scope, session_id, artifact_id),
    FOREIGN KEY (scope, projection_id) REFERENCES pm_projections
);
CREATE INDEX pm_hg_artifacts_projection ON pm_hg_artifacts (scope, projection_id) WHERE projection_id IS NOT NULL;

CREATE TABLE pm_hg_hyperedges (
    scope        text NOT NULL,
    session_id   text NOT NULL,
    edge_id      text NOT NULL,
    step_idx     int  NOT NULL CHECK (step_idx >= 0),
    branch_state text NOT NULL DEFAULT 'active' CHECK (branch_state IN ('active', 'inactive')),
    PRIMARY KEY (scope, session_id, edge_id)
);

CREATE TABLE pm_hg_vis (
    scope       text NOT NULL,
    session_id  text NOT NULL,
    edge_id     text NOT NULL,
    artifact_id text NOT NULL,
    PRIMARY KEY (scope, session_id, edge_id, artifact_id),
    FOREIGN KEY (scope, session_id, edge_id) REFERENCES pm_hg_hyperedges,
    FOREIGN KEY (scope, session_id, artifact_id) REFERENCES pm_hg_artifacts
);

CREATE TABLE pm_hg_out (
    scope       text NOT NULL,
    session_id  text NOT NULL,
    edge_id     text NOT NULL,
    artifact_id text NOT NULL,
    PRIMARY KEY (scope, session_id, edge_id, artifact_id),
    UNIQUE (scope, session_id, artifact_id),
    FOREIGN KEY (scope, session_id, edge_id) REFERENCES pm_hg_hyperedges,
    FOREIGN KEY (scope, session_id, artifact_id) REFERENCES pm_hg_artifacts
);

CREATE TABLE pm_hg_fn_edges (
    scope      text NOT NULL,
    session_id text NOT NULL,
    call_id    text NOT NULL,
    return_id  text NOT NULL,
    PRIMARY KEY (scope, session_id, call_id, return_id),
    UNIQUE (scope, session_id, call_id),
    UNIQUE (scope, session_id, return_id),
    CHECK (call_id <> return_id),
    FOREIGN KEY (scope, session_id, call_id) REFERENCES pm_hg_artifacts,
    FOREIGN KEY (scope, session_id, return_id) REFERENCES pm_hg_artifacts
);

CREATE TABLE pm_hg_checkpoints (
    scope                   text   NOT NULL,
    session_id              text   NOT NULL,
    checkpoint_id           text   NOT NULL,
    revision                int    NOT NULL CHECK (revision >= 1),
    prev_checkpoint_id      text,
    summary_artifact_id     text   NOT NULL,
    summary_sha256          bytea  NOT NULL CHECK (length(summary_sha256) = 32),
    covered_subgraph_sha256 bytea  NOT NULL CHECK (length(covered_subgraph_sha256) = 32),
    last_message_ref        text   NOT NULL,
    frontier_refs           text[] NOT NULL DEFAULT '{}',
    PRIMARY KEY (scope, session_id, checkpoint_id),
    UNIQUE (scope, session_id, summary_artifact_id, revision),
    FOREIGN KEY (scope, session_id, summary_artifact_id) REFERENCES pm_hg_artifacts,
    FOREIGN KEY (scope, session_id, last_message_ref) REFERENCES pm_hg_artifacts
);

CREATE TABLE pm_hg_delegations (
    scope             text NOT NULL,
    parent_session_id text NOT NULL,
    parent_call_id    text NOT NULL,
    parent_return_id  text NOT NULL,
    child_session_id  text NOT NULL,
    child_terminal_id text NOT NULL,
    PRIMARY KEY (scope, parent_session_id, parent_call_id, child_session_id),
    FOREIGN KEY (scope, parent_session_id, parent_call_id) REFERENCES pm_hg_artifacts (scope, session_id, artifact_id),
    FOREIGN KEY (scope, parent_session_id, parent_return_id) REFERENCES pm_hg_artifacts (scope, session_id, artifact_id),
    FOREIGN KEY (scope, child_session_id, child_terminal_id) REFERENCES pm_hg_artifacts (scope, session_id, artifact_id)
);
CREATE INDEX pm_hg_delegations_return ON pm_hg_delegations (scope, parent_session_id, parent_return_id);

CREATE TRIGGER pm_hg_artifacts_immutable   BEFORE UPDATE OR DELETE ON pm_hg_artifacts   FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_hg_hyperedges_immutable  BEFORE UPDATE OR DELETE ON pm_hg_hyperedges  FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_hg_vis_immutable         BEFORE UPDATE OR DELETE ON pm_hg_vis         FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_hg_out_immutable         BEFORE UPDATE OR DELETE ON pm_hg_out         FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_hg_fn_edges_immutable    BEFORE UPDATE OR DELETE ON pm_hg_fn_edges    FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_hg_checkpoints_immutable BEFORE UPDATE OR DELETE ON pm_hg_checkpoints FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
CREATE TRIGGER pm_hg_delegations_immutable BEFORE UPDATE OR DELETE ON pm_hg_delegations FOR EACH ROW EXECUTE FUNCTION pm_reject_mutation();
