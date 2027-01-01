package pgstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"unicode"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// ErrUnsafeClosureSQL is returned when ExecReadOnlyClosureSQL rejects a query during pre-validation.
var ErrUnsafeClosureSQL = errors.New("pgstore: unsafe or disallowed closure SQL")

const closureReaderRole = "smash_closure_reader"

var (
	roleInitMu      sync.Mutex
	preparedSchemas sync.Map
)

// ExecReadOnlyClosureSQL validates sqlQuery as a single read-only SELECT over the closure-gated
// temporary views (v_visible_m0, v_active_d) and executes it inside a single REPEATABLE READ
// READ ONLY snapshot under the least-privilege NOLOGIN role smash_closure_reader.
func (s *Store) ExecReadOnlyClosureSQL(ctx context.Context, scope, sqlQuery string) ([]map[string]any, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	cleaned, err := validateReadOnlyClosureSQL(sqlQuery)
	if err != nil {
		return nil, err
	}
	return s.execClosureSQLUnchecked(ctx, scope, cleaned)
}

// execClosureSQLUnchecked runs sqlQuery inside the REPEATABLE READ READ ONLY closure-view snapshot
// under SET LOCAL ROLE smash_closure_reader without running the Go pre-validator. Package-private
// so whitebox tests can prove PostgreSQL engine-level permission enforcement directly.
func (s *Store) execClosureSQLUnchecked(ctx context.Context, scope, sqlQuery string) ([]map[string]any, error) {
	if err := checkScope(scope); err != nil {
		return nil, err
	}
	conn, err := s.db.Acquire(ctx)
	if err != nil {
		return nil, err
	}
	defer conn.Release()

	if err := prepareClosureReaderAndTempViews(ctx, conn); err != nil {
		return nil, err
	}

	tx, err := conn.BeginTx(ctx, pgx.TxOptions{
		IsoLevel:   pgx.RepeatableRead,
		AccessMode: pgx.ReadOnly,
	})
	if err != nil {
		return nil, err
	}
	defer tx.Rollback(ctx)

	// Evaluate active D-layer head closures and (only when referenced) M_0 closure-aware admissions
	// at THIS exact REPEATABLE READ READ ONLY snapshot.
	lowerSQL := strings.ToLower(sqlQuery)
	needsActiveD := strings.Contains(lowerSQL, "v_active_d")
	needsVisibleM0 := strings.Contains(lowerSQL, "v_visible_m0")

	type activeDKey struct {
		DocID    string `json:"doc_id"`
		Revision int    `json:"revision"`
		EID      string `json:"eid"`
	}

	admittedEntries := []activeDKey{}
	faultedEntries := []activeDKey{}

	if needsActiveD || needsVisibleM0 {
		budgets := DefaultBudgets()
		headEntries, err := headAnchors(ctx, tx, scope, "")
		if err != nil {
			return nil, err
		}
		admittedEntries = make([]activeDKey, 0, len(headEntries))

		// Batch-check chunks of head entries via ReadEntryClosure union fast-path first
		// (Lean theorem union_fast_path_sound): a healthy batch proves all entries in 1 pass,
		// falling back to per-entry entryClosureHealthy only on chunks containing a fault.
		const batchSize = 16
		memo := make(map[Anchor]bool, len(headEntries))
		for start := 0; start < len(headEntries); start += batchSize {
			end := start + batchSize
			if end > len(headEntries) {
				end = len(headEntries)
			}
			chunk := headEntries[start:end]
			batchHealthy := false
			if st, sErr := stage(ctx, tx, scope, chunk, budgets); sErr == nil {
				anchors := make([]Anchor, 0, len(st.nodes))
				for a := range st.nodes {
					anchors = append(anchors, a)
				}
				if bad, pErr := proveEntries(ctx, tx, scope, anchors); pErr == nil && len(bad) == 0 {
					if _, cErr := st.closure(chunk, budgets); cErr == nil {
						batchHealthy = true
					}
				}
			}
			if batchHealthy {
				for _, a := range chunk {
					memo[a] = true
					admittedEntries = append(admittedEntries, activeDKey{
						DocID: a.Doc, Revision: a.Revision, EID: a.EID,
					})
				}
				continue
			}
			for _, a := range chunk {
				healthy, seen := memo[a]
				if !seen {
					healthy, err = entryClosureHealthy(ctx, tx, scope, a, budgets)
					if err != nil {
						return nil, err
					}
					memo[a] = healthy
				}
				k := activeDKey{DocID: a.Doc, Revision: a.Revision, EID: a.EID}
				if healthy {
					admittedEntries = append(admittedEntries, k)
				} else {
					faultedEntries = append(faultedEntries, k)
				}
			}
		}
	}

	admittedProjs := []string{}
	if needsVisibleM0 {
		faultedJSON, err := json.Marshal(faultedEntries)
		if err != nil {
			return nil, err
		}
		// Single set-based SQL evaluation mathematically equivalent to per-row projectionAdmitted(..., GateEntryAware):
		// excludes is_meta, inactive branches, failed pm_projection_reason (Visible_T), and any projection whose
		// <16-hop ancestor chain shares a projection_id or source_id with a faulted head entry's manifest (W^up_T).
		pRows, err := tx.Query(ctx, `
			WITH RECURSIVE bad_entries AS (
				SELECT doc_id, revision, eid
				FROM jsonb_to_recordset($2::jsonb) AS f(doc_id text, revision int, eid text)
			),
			bad_manifest_projs AS (
				SELECT DISTINCT mp.projection_id, mp.source_id
				FROM bad_entries b
				LEFT JOIN pm_entry_manifest em
				  ON em.scope = $1 AND em.doc_id = b.doc_id AND em.revision = b.revision AND em.eid = b.eid
				LEFT JOIN pm_manifest dm
				  ON em.projection_id IS NULL
				 AND NOT EXISTS (
				     SELECT 1 FROM pm_entry_manifest x
				     WHERE x.scope = $1 AND x.doc_id = b.doc_id AND x.revision = b.revision
				 )
				 AND dm.scope = $1 AND dm.doc_id = b.doc_id AND dm.revision = b.revision
				JOIN pm_projections mp
				  ON mp.scope = $1 AND mp.projection_id = COALESCE(em.projection_id, dm.projection_id)
			),
			tainted_chain(projection_id, depth) AS (
				SELECT p.projection_id, 0
				FROM pm_projections p
				WHERE p.scope = $1
				  AND (
				      EXISTS (SELECT 1 FROM bad_manifest_projs bm WHERE bm.projection_id = p.projection_id)
				      OR EXISTS (SELECT 1 FROM bad_manifest_projs bm WHERE bm.source_id = p.source_id)
				  )
				UNION
				SELECT child.projection_id, tc.depth + 1
				FROM pm_projections child
				JOIN tainted_chain tc ON child.scope = $1 AND child.parent_projection_id = tc.projection_id
				WHERE tc.depth < 16
			)
			SELECT p.projection_id
			FROM pm_projections p
			WHERE p.scope = $1
			  AND NOT p.is_meta
			  AND p.branch_state = 'active'
			  AND NOT EXISTS (SELECT 1 FROM tainted_chain tc WHERE tc.projection_id = p.projection_id)
			  AND pm_projection_reason(p.scope, p.projection_id) IS NULL
			ORDER BY p.seq ASC`, scope, string(faultedJSON))
		if err != nil {
			return nil, err
		}
		for pRows.Next() {
			var pid string
			if err := pRows.Scan(&pid); err != nil {
				pRows.Close()
				return nil, err
			}
			admittedProjs = append(admittedProjs, pid)
		}
		pRows.Close()
		if err := pRows.Err(); err != nil {
			return nil, err
		}
	}

	entriesJSON, err := json.Marshal(admittedEntries)
	if err != nil {
		return nil, err
	}
	projsJSON, err := json.Marshal(admittedProjs)
	if err != nil {
		return nil, err
	}

	if _, err := tx.Exec(ctx, `SELECT
		set_config('smash.closure_scope', $1, true),
		set_config('smash.active_d_json', $2, true),
		set_config('smash.visible_m0_json', $3, true)`,
		scope, string(entriesJSON), string(projsJSON)); err != nil {
		return nil, err
	}

	if _, err := tx.Exec(ctx, `SET LOCAL ROLE `+closureReaderRole); err != nil {
		return nil, err
	}

	rows, err := tx.Query(ctx, sqlQuery)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	descs := rows.FieldDescriptions()
	out := []map[string]any{}
	for rows.Next() {
		vals, err := rows.Values()
		if err != nil {
			return nil, err
		}
		row := make(map[string]any, len(descs))
		for i, fd := range descs {
			row[fd.Name] = vals[i]
		}
		out = append(out, row)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	rows.Close()

	if err := tx.Commit(ctx); err != nil {
		return nil, err
	}
	return out, nil
}

func quotePGIdent(id string) string {
	return `"` + strings.ReplaceAll(id, `"`, `""`) + `"`
}

func prepareClosureReaderAndTempViews(ctx context.Context, conn *pgxpool.Conn) error {
	var curSchema string
	if err := conn.QueryRow(ctx, `SELECT current_schema()`).Scan(&curSchema); err != nil {
		return err
	}
	if curSchema == "" {
		return errors.New("pgstore: empty current_schema")
	}
	qSchema := quotePGIdent(curSchema)

	if _, ok := preparedSchemas.Load(curSchema); !ok {
		roleInitMu.Lock()
		if _, ok := preparedSchemas.Load(curSchema); !ok {
			var hasEntries bool
			roleErr := conn.QueryRow(ctx, `SELECT to_regclass($1) IS NOT NULL`, qSchema+`.pm_entries`).Scan(&hasEntries)
			if roleErr == nil {
				_, roleErr = conn.Exec(ctx, `
					DO $do$
					BEGIN
						CREATE ROLE smash_closure_reader NOLOGIN;
					EXCEPTION
						WHEN duplicate_object OR unique_violation THEN NULL;
					END
					$do$`)
			}
			if roleErr == nil {
				_, roleErr = conn.Exec(ctx,
					`GRANT USAGE ON SCHEMA `+qSchema+` TO `+closureReaderRole+`;`+
						`REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA `+qSchema+` FROM PUBLIC, `+closureReaderRole+`;`+
						`REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA `+qSchema+` FROM PUBLIC, `+closureReaderRole+`;`+
						`REVOKE ALL PRIVILEGES ON ALL FUNCTIONS IN SCHEMA `+qSchema+` FROM PUBLIC, `+closureReaderRole+`;`)
			}
			if roleErr == nil && hasEntries {
				preparedSchemas.Store(curSchema, true)
			}
			if roleErr != nil {
				roleInitMu.Unlock()
				return roleErr
			}
		}
		roleInitMu.Unlock()
	}

	var viewsReady bool
	if err := conn.QueryRow(ctx,
		`SELECT to_regclass('pg_temp.v_active_d') IS NOT NULL AND to_regclass('pg_temp.v_visible_m0') IS NOT NULL`).Scan(&viewsReady); err == nil && viewsReady {
		return nil
	}

	viewActiveD := fmt.Sprintf(`CREATE OR REPLACE TEMP VIEW pg_temp.v_active_d AS
		SELECT e.scope, e.doc_id, e.revision, e.eid, e.body, e.status, e.body_tsv
		FROM %s.pm_documents d
		JOIN %s.pm_entries e
		  ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision
		JOIN jsonb_to_recordset(COALESCE(NULLIF(current_setting('smash.active_d_json', true), ''), '[]')::jsonb)
		  AS ok(doc_id text, revision int, eid text)
		  ON ok.doc_id = e.doc_id AND ok.revision = e.revision AND ok.eid = e.eid
		WHERE d.scope = COALESCE(current_setting('smash.closure_scope', true), '')
		  AND e.status = 'active'`, qSchema, qSchema)

	hasContentReuse, _ := hasContentReuseSchemaQuerier(ctx, conn)
	var viewVisibleM0 string
	if hasContentReuse {
		viewVisibleM0 = fmt.Sprintf(`CREATE OR REPLACE TEMP VIEW pg_temp.v_visible_m0 AS
			SELECT p.scope, p.projection_id, p.source_id, p.parent_projection_id, p.byte_start, p.byte_end, p.digest,
			       COALESCE(p.body, pb.body) AS body, p.is_meta, p.branch_state, p.seq,
			       COALESCE(p.body_tsv, pb.body_tsv) AS body_tsv
			FROM %s.pm_projections p
			LEFT JOIN %s.pm_projection_bodies pb
			  ON pb.scope = p.scope AND pb.body_sha256 = p.body_sha256
			JOIN jsonb_array_elements_text(COALESCE(NULLIF(current_setting('smash.visible_m0_json', true), ''), '[]')::jsonb)
			  AS ok(projection_id)
			  ON ok.projection_id = p.projection_id
			WHERE p.scope = COALESCE(current_setting('smash.closure_scope', true), '')
			  AND NOT p.is_meta
			  AND p.branch_state = 'active'`, qSchema, qSchema)
	} else {
		viewVisibleM0 = fmt.Sprintf(`CREATE OR REPLACE TEMP VIEW pg_temp.v_visible_m0 AS
			SELECT p.scope, p.projection_id, p.source_id, p.parent_projection_id, p.byte_start, p.byte_end, p.digest, p.body, p.is_meta, p.branch_state, p.seq, p.body_tsv
			FROM %s.pm_projections p
			JOIN jsonb_array_elements_text(COALESCE(NULLIF(current_setting('smash.visible_m0_json', true), ''), '[]')::jsonb)
			  AS ok(projection_id)
			  ON ok.projection_id = p.projection_id
			WHERE p.scope = COALESCE(current_setting('smash.closure_scope', true), '')
			  AND NOT p.is_meta
			  AND p.branch_state = 'active'`, qSchema)
	}

	if _, err := conn.Exec(ctx, viewActiveD); err != nil {
		return err
	}
	if _, err := conn.Exec(ctx, viewVisibleM0); err != nil {
		return err
	}

	var tempSchema string
	if err := conn.QueryRow(ctx, `SELECT nspname FROM pg_namespace WHERE oid = pg_my_temp_schema()`).Scan(&tempSchema); err != nil {
		return err
	}
	qTemp := quotePGIdent(tempSchema)
	if _, err := conn.Exec(ctx,
		`GRANT USAGE ON SCHEMA `+qTemp+` TO `+closureReaderRole+`;`+
			`GRANT SELECT ON TABLE pg_temp.v_active_d, pg_temp.v_visible_m0 TO `+closureReaderRole+`;`); err != nil {
		return err
	}
	return nil
}

type sqlTokKind uint8

const (
	tokIdent sqlTokKind = iota
	tokQuotedIdent
	tokString
	tokNumber
	tokPunct
)

type sqlToken struct {
	kind  sqlTokKind
	val   string
	lower string
}

var forbiddenUnquotedKeywords = map[string]bool{
	"insert": true, "update": true, "delete": true, "merge": true, "truncate": true, "upsert": true,
	"create": true, "alter": true, "drop": true, "grant": true, "revoke": true, "reassign": true,
	"copy": true, "call": true, "do": true, "execute": true, "prepare": true, "deallocate": true,
	"explain": true, "analyze": true, "vacuum": true, "cluster": true, "reindex": true, "refresh": true,
	"lock": true, "into": true, "set": true, "reset": true, "show": true,
	"begin": true, "start": true, "commit": true, "rollback": true, "abort": true, "savepoint": true, "release": true,
	"listen": true, "notify": true, "unlisten": true, "discard": true, "load": true, "import": true,
	"checkpoint": true, "declare": true, "move": true, "close": true, "security": true, "uescape": true,
}

var forbiddenFunctionsOrIdents = map[string]bool{
	"pg_catalog":         true,
	"information_schema": true,
	"current_setting":    true,
	"set_config":         true,
	"dblink":             true,
	"lo_import":          true,
	"lo_export":          true,
}

func isIdentStart(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_' || b >= 0x80
}

func isIdentCont(b byte) bool {
	return isIdentStart(b) || (b >= '0' && b <= '9')
}

func tokenizeClosureSQL(src string) ([]sqlToken, error) {
	var toks []sqlToken
	n := len(src)
	i := 0
	for i < n {
		c := src[i]
		if unicode.IsSpace(rune(c)) {
			i++
			continue
		}
		// Line comment --
		if c == '-' && i+1 < n && src[i+1] == '-' {
			i += 2
			for i < n && src[i] != '\n' {
				i++
			}
			continue
		}
		// Nested block comment /* ... */
		if c == '/' && i+1 < n && src[i+1] == '*' {
			depth := 1
			i += 2
			for i < n && depth > 0 {
				if src[i] == '/' && i+1 < n && src[i+1] == '*' {
					depth++
					i += 2
				} else if src[i] == '*' && i+1 < n && src[i+1] == '/' {
					depth--
					i += 2
				} else {
					i++
				}
			}
			if depth != 0 {
				return nil, fmt.Errorf("%w: unclosed block comment", ErrUnsafeClosureSQL)
			}
			continue
		}
		// Reject dollar-quotes ($$ or $tag$) and any $ token outside strings/quotes.
		if c == '$' {
			return nil, fmt.Errorf("%w: dollar-quoted strings and positional parameters are forbidden", ErrUnsafeClosureSQL)
		}
		// Reject Unicode-escaped strings/identifiers U&'...' or U&"..."
		if (c == 'u' || c == 'U') && i+2 < n && src[i+1] == '&' && (src[i+2] == '\'' || src[i+2] == '"') {
			return nil, fmt.Errorf("%w: unicode-escaped literals/identifiers are forbidden", ErrUnsafeClosureSQL)
		}
		// Backslash-escaped string literal E'...' / e'...'
		if (c == 'e' || c == 'E') && i+1 < n && src[i+1] == '\'' {
			i += 2
			var sb strings.Builder
			closed := false
			for i < n {
				if src[i] == '\\' {
					if i+1 >= n {
						return nil, fmt.Errorf("%w: unclosed escape string", ErrUnsafeClosureSQL)
					}
					sb.WriteByte(src[i+1])
					i += 2
					continue
				}
				if src[i] == '\'' {
					if i+1 < n && src[i+1] == '\'' {
						sb.WriteByte('\'')
						i += 2
						continue
					}
					i++
					closed = true
					break
				}
				sb.WriteByte(src[i])
				i++
			}
			if !closed {
				return nil, fmt.Errorf("%w: unclosed escape string", ErrUnsafeClosureSQL)
			}
			toks = append(toks, sqlToken{kind: tokString, val: sb.String()})
			continue
		}
		// Standard single-quoted string literal '...'
		if c == '\'' {
			i++
			var sb strings.Builder
			closed := false
			for i < n {
				if src[i] == '\'' {
					if i+1 < n && src[i+1] == '\'' {
						sb.WriteByte('\'')
						i += 2
						continue
					}
					i++
					closed = true
					break
				}
				sb.WriteByte(src[i])
				i++
			}
			if !closed {
				return nil, fmt.Errorf("%w: unclosed string literal", ErrUnsafeClosureSQL)
			}
			toks = append(toks, sqlToken{kind: tokString, val: sb.String()})
			continue
		}
		// Double-quoted identifier "..."
		if c == '"' {
			i++
			var sb strings.Builder
			closed := false
			for i < n {
				if src[i] == '"' {
					if i+1 < n && src[i+1] == '"' {
						sb.WriteByte('"')
						i += 2
						continue
					}
					i++
					closed = true
					break
				}
				sb.WriteByte(src[i])
				i++
			}
			if !closed {
				return nil, fmt.Errorf("%w: unclosed quoted identifier", ErrUnsafeClosureSQL)
			}
			val := sb.String()
			if val == "" {
				return nil, fmt.Errorf("%w: empty quoted identifier", ErrUnsafeClosureSQL)
			}
			toks = append(toks, sqlToken{kind: tokQuotedIdent, val: val, lower: strings.ToLower(val)})
			continue
		}
		// Numbers
		if c >= '0' && c <= '9' {
			start := i
			for i < n && ((src[i] >= '0' && src[i] <= '9') || src[i] == '.') {
				i++
			}
			toks = append(toks, sqlToken{kind: tokNumber, val: src[start:i], lower: src[start:i]})
			continue
		}
		// Unquoted identifier or keyword
		if isIdentStart(c) {
			start := i
			for i < n && isIdentCont(src[i]) {
				i++
			}
			val := src[start:i]
			toks = append(toks, sqlToken{kind: tokIdent, val: val, lower: strings.ToLower(val)})
			continue
		}
		// Punctuation (single-char tokens we inspect structurally: '(', ')', ',', ';', '.')
		if c == '(' || c == ')' || c == ',' || c == ';' || c == '.' {
			toks = append(toks, sqlToken{kind: tokPunct, val: string(c), lower: string(c)})
			i++
			continue
		}
		// Multi-char or single-char operators
		toks = append(toks, sqlToken{kind: tokPunct, val: string(c), lower: string(c)})
		i++
	}
	return toks, nil
}

func isAllowedClosureView(name string) bool {
	return name == "v_active_d" || name == "v_visible_m0"
}

func validateReadOnlyClosureSQL(sqlQuery string) (string, error) {
	trimmed := strings.TrimSpace(sqlQuery)
	if trimmed == "" {
		return "", fmt.Errorf("%w: empty query", ErrUnsafeClosureSQL)
	}
	toks, err := tokenizeClosureSQL(trimmed)
	if err != nil {
		return "", err
	}
	if len(toks) == 0 {
		return "", fmt.Errorf("%w: empty query", ErrUnsafeClosureSQL)
	}

	// Single-statement rule: optional trailing semicolon only.
	for idx, t := range toks {
		if t.kind == tokPunct && t.val == ";" {
			if idx != len(toks)-1 {
				return "", fmt.Errorf("%w: multiple statements are forbidden", ErrUnsafeClosureSQL)
			}
			toks = toks[:idx]
			trimmed = strings.TrimSpace(strings.TrimSuffix(trimmed, ";"))
			break
		}
	}
	if len(toks) == 0 {
		return "", fmt.Errorf("%w: empty query", ErrUnsafeClosureSQL)
	}

	if toks[0].kind != tokIdent || (toks[0].lower != "select" && toks[0].lower != "with") {
		return "", fmt.Errorf("%w: query must start with SELECT or WITH", ErrUnsafeClosureSQL)
	}

	// Pass 1: inspect every token for forbidden keywords, raw pm_* identifiers, system schemas,
	// and row-locking clauses (FOR UPDATE / FOR SHARE / FOR NO KEY UPDATE / FOR KEY SHARE).
	for idx, t := range toks {
		if t.kind == tokIdent || t.kind == tokQuotedIdent {
			if strings.HasPrefix(t.lower, "pm_") {
				return "", fmt.Errorf("%w: direct access to %q is forbidden", ErrUnsafeClosureSQL, t.val)
			}
			if forbiddenFunctionsOrIdents[t.lower] {
				return "", fmt.Errorf("%w: access to %q is forbidden", ErrUnsafeClosureSQL, t.val)
			}
			if strings.HasPrefix(t.lower, "pg_") {
				// Allow pg_temp ONLY when immediately qualifying pg_temp.v_active_d or pg_temp.v_visible_m0.
				if t.lower == "pg_temp" && idx+2 < len(toks) &&
					toks[idx+1].kind == tokPunct && toks[idx+1].val == "." &&
					(toks[idx+2].kind == tokIdent || toks[idx+2].kind == tokQuotedIdent) &&
					isAllowedClosureView(toks[idx+2].lower) {
					continue
				}
				return "", fmt.Errorf("%w: access to system identifier %q is forbidden", ErrUnsafeClosureSQL, t.val)
			}
		}
		if t.kind == tokIdent {
			if forbiddenUnquotedKeywords[t.lower] {
				return "", fmt.Errorf("%w: keyword %q is forbidden", ErrUnsafeClosureSQL, t.val)
			}
			if t.lower == "for" && idx+1 < len(toks) && toks[idx+1].kind == tokIdent {
				next := toks[idx+1].lower
				if next == "update" || next == "share" || next == "no" || next == "key" {
					return "", fmt.Errorf("%w: row-locking FOR %s clause is forbidden", ErrUnsafeClosureSQL, strings.ToUpper(next))
				}
			}
		}
	}

	// Pass 2: structural validation of CTE names, FROM/JOIN relation targets, and comma-joins.
	type parenFrame struct {
		isQuery bool
		clause  string
	}
	stack := []parenFrame{{isQuery: true, clause: ""}}
	cteNames := map[string]bool{}

	for i := 0; i < len(toks); i++ {
		t := toks[i]
		top := &stack[len(stack)-1]

		if t.kind == tokPunct && t.val == "(" {
			isSubquery := false
			if i+1 < len(toks) && toks[i+1].kind == tokIdent && (toks[i+1].lower == "select" || toks[i+1].lower == "with") {
				isSubquery = true
			}
			stack = append(stack, parenFrame{isQuery: isSubquery, clause: ""})
			continue
		}
		if t.kind == tokPunct && t.val == ")" {
			if len(stack) <= 1 {
				return "", fmt.Errorf("%w: unbalanced parentheses", ErrUnsafeClosureSQL)
			}
			stack = stack[:len(stack)-1]
			continue
		}

		if !top.isQuery {
			continue
		}

		// Block comma-joins inside any FROM clause.
		if t.kind == tokPunct && t.val == "," && top.clause == "from" {
			return "", fmt.Errorf("%w: comma joins in FROM clause are forbidden; use explicit JOIN", ErrUnsafeClosureSQL)
		}

		if t.kind != tokIdent {
			continue
		}

		switch t.lower {
		case "with":
			top.clause = "with"
		case "select":
			top.clause = "select"
		case "from":
			// Ignore "IS [NOT] DISTINCT FROM".
			if i > 0 && toks[i-1].kind == tokIdent && toks[i-1].lower == "distinct" {
				continue
			}
			top.clause = "from"
			nextIdx, err := validateRelationTarget(toks, i+1, cteNames)
			if err != nil {
				return "", err
			}
			i = nextIdx - 1
		case "join":
			nextIdx, err := validateRelationTarget(toks, i+1, cteNames)
			if err != nil {
				return "", err
			}
			i = nextIdx - 1
		case "where", "group", "having", "window", "order", "limit", "offset", "fetch", "union", "intersect", "except":
			top.clause = t.lower
		default:
			// Register CTE names in WITH clause: <cte_name> [(cols...)] AS (
			if top.clause == "with" && t.lower != "recursive" && t.lower != "as" && t.lower != "materialized" && t.lower != "not" {
				// Look ahead: either AS ( or ( ... ) AS (
				j := i + 1
				if j < len(toks) && toks[j].kind == tokPunct && toks[j].val == "(" {
					depth := 1
					j++
					for j < len(toks) && depth > 0 {
						if toks[j].kind == tokPunct && toks[j].val == "(" {
							depth++
						} else if toks[j].kind == tokPunct && toks[j].val == ")" {
							depth--
						}
						j++
					}
				}
				if j < len(toks) && toks[j].kind == tokIdent && toks[j].lower == "as" {
					cteNames[t.lower] = true
				}
			}
		}
	}
	if len(stack) != 1 {
		return "", fmt.Errorf("%w: unbalanced parentheses", ErrUnsafeClosureSQL)
	}
	return trimmed, nil
}

// validateRelationTarget ensures the target after FROM or JOIN is a subquery, a registered CTE,
// or one of the closure-gated temp views (v_active_d, v_visible_m0, pg_temp.v_active_d, pg_temp.v_visible_m0).
// It returns the index of the first token NOT consumed as the relation name (e.g. alias or next clause),
// or the index of '(' so the main loop pushes the subquery frame properly.
func validateRelationTarget(toks []sqlToken, idx int, cteNames map[string]bool) (int, error) {
	for idx < len(toks) && toks[idx].kind == tokIdent && (toks[idx].lower == "only" || toks[idx].lower == "lateral") {
		idx++
	}
	if idx >= len(toks) {
		return idx, fmt.Errorf("%w: incomplete FROM/JOIN target", ErrUnsafeClosureSQL)
	}
	// Subquery: FROM (SELECT ...) or FROM ((SELECT ...))
	if toks[idx].kind == tokPunct && toks[idx].val == "(" {
		j := idx
		for j < len(toks) && toks[j].kind == tokPunct && toks[j].val == "(" {
			j++
		}
		if j >= len(toks) || toks[j].kind != tokIdent || (toks[j].lower != "select" && toks[j].lower != "with") {
			return idx, fmt.Errorf("%w: subquery in FROM/JOIN must start with SELECT or WITH", ErrUnsafeClosureSQL)
		}
		return idx, nil
	}
	if toks[idx].kind != tokIdent && toks[idx].kind != tokQuotedIdent {
		return idx, fmt.Errorf("%w: invalid relation target %q", ErrUnsafeClosureSQL, toks[idx].val)
	}
	first := toks[idx].lower
	// Schema-qualified relation: ONLY pg_temp.v_active_d and pg_temp.v_visible_m0 are permitted.
	if idx+1 < len(toks) && toks[idx+1].kind == tokPunct && toks[idx+1].val == "." {
		if idx+2 >= len(toks) || (toks[idx+2].kind != tokIdent && toks[idx+2].kind != tokQuotedIdent) {
			return idx, fmt.Errorf("%w: malformed qualified relation", ErrUnsafeClosureSQL)
		}
		rel := toks[idx+2].lower
		if first != "pg_temp" || !isAllowedClosureView(rel) {
			return idx, fmt.Errorf("%w: relation %s.%s is forbidden", ErrUnsafeClosureSQL, toks[idx].val, toks[idx+2].val)
		}
		if idx+3 < len(toks) && toks[idx+3].kind == tokPunct && toks[idx+3].val == "(" {
			return idx, fmt.Errorf("%w: table functions in FROM/JOIN are forbidden", ErrUnsafeClosureSQL)
		}
		return idx + 3, nil
	}
	// Unqualified relation: must be v_active_d, v_visible_m0, or a defined CTE name (and not a function call).
	if idx+1 < len(toks) && toks[idx+1].kind == tokPunct && toks[idx+1].val == "(" {
		return idx, fmt.Errorf("%w: set-returning functions in FROM/JOIN (%s) are forbidden", ErrUnsafeClosureSQL, toks[idx].val)
	}
	if !isAllowedClosureView(first) && !cteNames[first] {
		return idx, fmt.Errorf("%w: relation %q is forbidden; query v_active_d or v_visible_m0", ErrUnsafeClosureSQL, toks[idx].val)
	}
	return idx + 1, nil
}
