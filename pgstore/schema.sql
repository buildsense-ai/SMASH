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
    scope                text  NOT NULL,
    projection_id        text  NOT NULL,
    source_id            text  NOT NULL,
    parent_projection_id text,
    byte_start           int   NOT NULL CHECK (byte_start >= 0),
    byte_end             int   NOT NULL,
    digest               bytea NOT NULL CHECK (length(digest) = 32),
    body                 text  NOT NULL,
    PRIMARY KEY (scope, projection_id),
    CHECK (byte_end > byte_start)
);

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
    scope    text NOT NULL,
    doc_id   text NOT NULL,
    revision int  NOT NULL,
    eid      text NOT NULL,
    body     text NOT NULL,
    status   text NOT NULL CHECK (status IN ('active', 'withdrawn')),
    PRIMARY KEY (scope, doc_id, revision, eid),
    FOREIGN KEY (scope, doc_id, revision) REFERENCES pm_revisions
);

CREATE TABLE pm_links (
    scope        text NOT NULL,
    doc_id       text NOT NULL,
    revision     int  NOT NULL,
    src_eid      text NOT NULL,
    kind         text NOT NULL CHECK (kind IN ('requires', 'corrects', 'supplements', 'related', 'continues', 'derived_from', 'used')),
    dst_doc      text NOT NULL,
    dst_revision int  NOT NULL,
    dst_eid      text NOT NULL,
    PRIMARY KEY (scope, doc_id, revision, src_eid, kind, dst_doc, dst_revision, dst_eid),
    FOREIGN KEY (scope, doc_id, revision, src_eid) REFERENCES pm_entries
);

CREATE INDEX pm_links_dst ON pm_links (scope, dst_doc, dst_eid) WHERE kind IN ('corrects', 'supplements');
CREATE INDEX pm_manifest_projection ON pm_manifest (scope, projection_id);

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
