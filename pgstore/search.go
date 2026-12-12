package pgstore

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/jackc/pgx/v5"
)

// Hit is one search result: an active entry of a document's current head revision.
type Hit struct {
	Anchor Anchor `json:"anchor"`
	Body   string `json:"body"`
}

// Page is one page of search results. Next is empty on the last page.
type Page struct {
	Hits []Hit  `json:"hits"`
	Next string `json:"next,omitempty"`
}

// ErrCursor is returned for a cursor that was not issued for this scope and query.
var ErrCursor = errors.New("pgstore: invalid search cursor")

// SearchFilter selects where Visible_T is applied, for the ablation in the tests and evaluation.
type SearchFilter int

const (
	// FilterBeforeLimit applies Visible_T in the WHERE clause, before ORDER BY ... LIMIT
	// (Invariant 2b). Pages are always full while visible matches remain.
	FilterBeforeLimit SearchFilter = iota
	// FilterAfterLimit fetches a LIMIT page first and drops invisible rows afterwards. Pages
	// can come back short or empty although visible matches remain.
	FilterAfterLimit
)

type cursor struct {
	Doc string `json:"d"`
	EID string `json:"e"`
}

func checkSearchFilter(f SearchFilter) error {
	switch f {
	case FilterBeforeLimit, FilterAfterLimit:
		return nil
	default:
		return fmt.Errorf("pgstore: unknown search filter %d", f)
	}
}

// Search returns the next page of active head entries whose body contains query
// (case-insensitive), ordered by (doc, eid), at one snapshot. Only entries whose head revision
// re-proves are returned, so a stale or revoked entry never shows up and never leaves a false
// empty page. The cursor is a keyset position authenticated with HMAC-SHA-256 over
// (scope, "search\x00"+query, position), so a cursor cannot be replayed against another scope,
// query, or primitive.
func (s *Store) Search(ctx context.Context, scope, query string, limit int, after string, f SearchFilter) (Page, error) {
	if err := checkScope(scope); err != nil {
		return Page{}, err
	}
	if err := checkSearchFilter(f); err != nil {
		return Page{}, err
	}
	if limit < 1 || limit > 1000 {
		return Page{}, fmt.Errorf("pgstore: search limit %d out of range 1..1000", limit)
	}
	domain := "search\x00" + query
	pos := cursor{}
	if after != "" {
		var err error
		if pos, err = s.openCursor(scope, domain, after); err != nil {
			return Page{}, err
		}
	}
	pattern := "%" + likeEscape(query) + "%"
	visible := `pm_revision_reason(e.scope, e.doc_id, e.revision) IS NULL`
	sql := `SELECT e.doc_id, e.revision, e.eid, e.body FROM pm_documents d
		JOIN pm_entries e ON e.scope = d.scope AND e.doc_id = d.doc_id AND e.revision = d.head_revision
		WHERE d.scope = $1 AND e.status = 'active' AND e.body ILIKE $2 AND (e.doc_id, e.eid) > ($3, $4)`
	switch f {
	case FilterBeforeLimit:
		sql += ` AND ` + visible + ` ORDER BY e.doc_id, e.eid LIMIT $5`
	case FilterAfterLimit:
		sql += ` ORDER BY e.doc_id, e.eid LIMIT $5`
		sql = `SELECT doc_id, revision, eid, body FROM (` + sql + `) e WHERE pm_revision_reason($1, doc_id, revision) IS NULL ORDER BY doc_id, eid`
	}
	var out Page
	var last cursor
	n := 0
	err := s.snapshot(ctx, func(tx pgx.Tx) error {
		rows, err := tx.Query(ctx, sql, scope, pattern, pos.Doc, pos.EID, limit+1)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var h Hit
			if err := rows.Scan(&h.Anchor.Doc, &h.Anchor.Revision, &h.Anchor.EID, &h.Body); err != nil {
				return err
			}
			n++
			if len(out.Hits) < limit {
				out.Hits = append(out.Hits, h)
				last = cursor{h.Anchor.Doc, h.Anchor.EID}
			}
		}
		return rows.Err()
	})
	if err != nil {
		return Page{}, err
	}
	if n > limit && len(out.Hits) > 0 {
		out.Next = s.sealCursor(scope, domain, last)
	}
	return out, nil
}

func (s *Store) mac(scope, query string, payload []byte) []byte {
	m := hmac.New(sha256.New, s.cursorKey)
	for _, part := range [][]byte{[]byte(scope), []byte(query), payload} {
		var n [8]byte
		l := len(part)
		for i := range n {
			n[i] = byte(l >> (8 * i))
		}
		m.Write(n[:])
		m.Write(part)
	}
	return m.Sum(nil)
}

func (s *Store) sealCursor(scope, query string, c cursor) string {
	return s.sealToken(scope, query, c)
}

func (s *Store) openCursor(scope, query, tok string) (cursor, error) {
	var c cursor
	if err := s.openToken(scope, query, tok, &c); err != nil {
		return cursor{}, err
	}
	return c, nil
}

func (s *Store) sealToken(scope, domain string, v any) string {
	payload, _ := json.Marshal(v)
	return base64.RawURLEncoding.EncodeToString(append(s.mac(scope, domain, payload), payload...))
}

func (s *Store) openToken(scope, domain, tok string, dst any) error {
	raw, err := base64.RawURLEncoding.DecodeString(tok)
	if err != nil || len(raw) <= sha256.Size {
		return ErrCursor
	}
	tag, payload := raw[:sha256.Size], raw[sha256.Size:]
	if !hmac.Equal(tag, s.mac(scope, domain, payload)) {
		return ErrCursor
	}
	if json.Unmarshal(payload, dst) != nil {
		return ErrCursor
	}
	return nil
}

func likeEscape(s string) string {
	return strings.NewReplacer(`\`, `\\`, `%`, `\%`, `_`, `\_`).Replace(s)
}
