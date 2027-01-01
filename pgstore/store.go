// Package pgstore is a PostgreSQL reference implementation of the PledgeMem read path:
//
//   - the source-pinned, append-only layering E -> M -> D (paper Section 3.1, Appendix A.1);
//   - the required-disclosure closure Cl_T(S) of Definition 1, computed by Algorithm 1 inside one
//     read-only REPEATABLE READ transaction, with finite budgets, and delivered whole or not at all
//     (Invariant 1); a multi-seed variant withholds each faulted seed's closure whole;
//   - snapshot re-proof of every staged revision's source manifest in one SQL statement
//     (Invariant 2a);
//   - paginated search that applies Visible_T before LIMIT (Invariant 2b);
//   - the closure-aware gate for auxiliary recall candidates, W*_T (Invariant 2c).
//
// It is written for the public release of the paper. The numbers in the paper's live-store
// experiments were measured on the authors' internal service, whose store this package re-implements in
// about a tenth of the code; see README.md for what is and is not carried over.
package pgstore

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	_ "embed"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync/atomic"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"
)

//go:embed schema.sql
var schemaSQL string

type pgExecer interface {
	Exec(ctx context.Context, sql string, arguments ...any) (pgconn.CommandTag, error)
	Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error)
	QueryRow(ctx context.Context, sql string, args ...any) pgx.Row
	Begin(ctx context.Context) (pgx.Tx, error)
}

// Store wraps a pgx pool. All methods take the memory scope explicitly; deriving it from an
// authenticated caller is the embedding service's job.
type Store struct {
	db                     *pgxpool.Pool
	tx                     pgx.Tx
	cursorKey              []byte
	compactVisDisabled     atomic.Bool
	chunkedSourcesDisabled atomic.Bool
	contentReuseDisabled   atomic.Bool
	sourceChunkSize        atomic.Int64
}

func (s *Store) exec() pgExecer {
	if s.tx != nil {
		return s.tx
	}
	return s.db
}

// WithTx returns a shallow Store view bound to an existing PostgreSQL transaction so
// multi-step M0+E writes (PutSource, PutProjection, PutArtifact, AppendHyperedge,
// AppendCheckpoint, AppendDelegation) commit or roll back atomically inside the caller's tx.
// Nested Begin calls automatically use PostgreSQL SAVEPOINTs.
func (s *Store) WithTx(tx pgx.Tx) *Store {
	if tx == nil {
		return s
	}
	cp := &Store{
		db:        s.db,
		tx:        tx,
		cursorKey: s.cursorKey,
	}
	cp.compactVisDisabled.Store(s.compactVisDisabled.Load())
	cp.chunkedSourcesDisabled.Store(s.chunkedSourcesDisabled.Load())
	cp.contentReuseDisabled.Store(s.contentReuseDisabled.Load())
	cp.sourceChunkSize.Store(s.sourceChunkSize.Load())
	return cp
}

// SetContentReuseDisabled disables per-scope shared projection/artifact body writes on
// PutProjection and PutArtifact, falling back to inline body columns (for rollback mode or A/B tests).
// Read paths always support both shared and legacy inline rows regardless of this setting.
func (s *Store) SetContentReuseDisabled(disabled bool) {
	s.contentReuseDisabled.Store(disabled)
}

// ContentReuseDisabled reports whether shared content-reuse writes are disabled on this Store.
func (s *Store) ContentReuseDisabled() bool {
	return s.contentReuseDisabled.Load()
}

// SetCompactVisDisabled disables compact pm_hg_vis_specs / pm_hg_vis_deltas writes on AppendHyperedge,
// falling back to explicit pm_hg_vis rows (for legacy rollback mode or equivalence testing).
// Read paths always support both compact and legacy pm_hg_vis rows regardless of this setting.
func (s *Store) SetCompactVisDisabled(disabled bool) {
	s.compactVisDisabled.Store(disabled)
}

// CompactVisDisabled reports whether compact visibility writes are disabled on this Store.
func (s *Store) CompactVisDisabled() bool {
	return s.compactVisDisabled.Load()
}

// SetChunkedSourcesDisabled disables 64 KiB content-addressed chunk deduplication on PutSource,
// falling back to inline pm_sources.body writes (for legacy rollback mode or A/B benchmarking).
// Read paths always support both inline and chunked pm_sources rows regardless of this setting.
func (s *Store) SetChunkedSourcesDisabled(disabled bool) {
	s.chunkedSourcesDisabled.Store(disabled)
}

// ChunkedSourcesDisabled reports whether chunked M0 source writes are disabled on this Store.
func (s *Store) ChunkedSourcesDisabled() bool {
	return s.chunkedSourcesDisabled.Load()
}

// SetSourceChunkSize overrides the fixed chunk size (in bytes) for newly written chunked M0 sources.
// Values <= 0 reset to DefaultSourceChunkSize (64 KiB).
func (s *Store) SetSourceChunkSize(size int) {
	if size <= 0 {
		s.sourceChunkSize.Store(0)
		return
	}
	s.sourceChunkSize.Store(int64(size))
}

// SourceChunkSize returns the active fixed chunk size (default 64 KiB).
func (s *Store) SourceChunkSize() int {
	if sz := s.sourceChunkSize.Load(); sz > 0 {
		return int(sz)
	}
	return DefaultSourceChunkSize
}

// New returns a Store on an existing pool with a random search-cursor key; cursors then stay valid
// for the life of the Store.
func New(db *pgxpool.Pool) *Store {
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		panic(err)
	}
	return &Store{db: db, cursorKey: key}
}

// NewWithCursorKey returns a Store whose search cursors are authenticated with key, so they survive
// restarts and work across replicas sharing the key.
func NewWithCursorKey(db *pgxpool.Pool, key []byte) *Store {
	return &Store{db: db, cursorKey: append([]byte(nil), key...)}
}

// ErrScope is returned for an empty scope; every read fails closed on it.
var ErrScope = errors.New("pgstore: empty scope")

func checkScope(scope string) error {
	if scope == "" {
		return ErrScope
	}
	return nil
}

// Migrate creates the schema in the pool's current search_path.
func (s *Store) Migrate(ctx context.Context) error {
	_, err := s.db.Exec(ctx, schemaSQL)
	return err
}

// Link kinds. Requires, Corrects, Supplements and Supersedes carry a disclosure obligation; the
// others are weak and never enter a closure.
const (
	Requires    = "requires"
	Corrects    = "corrects"
	Supplements = "supplements"
	Supersedes  = "supersedes"
	Related     = "related"
)

// Anchor pins one entry revision.
type Anchor struct {
	Doc      string `json:"doc"`
	Revision int    `json:"revision"`
	EID      string `json:"eid"`
}

func (a Anchor) String() string { return fmt.Sprintf("%s@%d#%s", a.Doc, a.Revision, a.EID) }

func less(a, b Anchor) bool {
	if a.Doc != b.Doc {
		return a.Doc < b.Doc
	}
	if a.Revision != b.Revision {
		return a.Revision < b.Revision
	}
	return a.EID < b.EID
}

// Entry is one entry of a revision being written.
type Entry struct {
	EID    string
	Body   string
	Status string // "active" (default) or "withdrawn"
}

// Link is one typed link written in a revision, from one of its entries to a pinned target.
type Link struct {
	Src  string // eid in the revision being written
	Kind string
	Dst  Anchor
}

// Branch states for M-layer projections and E-layer hyperedges.
const (
	BranchActive   = "active"
	BranchInactive = "inactive"
)

func normalizeBranchState(s string) (string, error) {
	if s == "" {
		return BranchActive, nil
	}
	if s == BranchActive || s == BranchInactive {
		return s, nil
	}
	return "", fmt.Errorf("pgstore: invalid branch_state %q", s)
}

// Projection is an M-layer record: a byte window of a source, pinned by digest at write time.
type Projection struct {
	ID          string
	Source      string
	Parent      string // optional parent projection
	Start       int
	End         int
	Body        string
	IsMeta      bool
	BranchState string // "active" (default when empty) or "inactive"
}

// PutSource stores (or replaces) an execution-log source.
// When the chunked source schema is installed and len(body) >= SourceChunkSize() (default 64 KiB)
// and chunking is enabled, bytes are stored content-addressed in pm_source_chunks + pm_source_chunk_refs
// with pm_sources.body = NULL (never a placeholder body). Smaller sources and unupgraded legacy DBs
// store bytes inline in pm_sources.body.
func (s *Store) PutSource(ctx context.Context, scope, id string, body []byte) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	return s.putSourceChunkAware(ctx, scope, id, body)
}

// WithdrawSource revokes a source. Every record pinned to it stops re-proving.
func (s *Store) WithdrawSource(ctx context.Context, scope, id string) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	_, err := s.db.Exec(ctx, `UPDATE pm_sources SET withdrawn = true WHERE scope = $1 AND source_id = $2`, scope, id)
	return err
}

// DeleteSource removes a source row, as storage outside the memory layer may do. Every record
// pinned to it stops re-proving with reason "missing".
func (s *Store) DeleteSource(ctx context.Context, scope, id string) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	_, err := s.db.Exec(ctx, `DELETE FROM pm_sources WHERE scope = $1 AND source_id = $2`, scope, id)
	return err
}

// PutProjection pins p.Start:p.End of its source as it is now.
func (s *Store) PutProjection(ctx context.Context, scope string, p Projection) error {
	if err := checkScope(scope); err != nil {
		return err
	}
	branchState, err := normalizeBranchState(p.BranchState)
	if err != nil {
		return fmt.Errorf("projection %s: %w", p.ID, err)
	}
	if p.Start < 0 || p.End <= p.Start {
		return fmt.Errorf("projection %s: invalid window %d:%d", p.ID, p.Start, p.End)
	}
	win, err := s.GetSourceSlice(ctx, scope, p.Source, p.Start, p.End)
	if err != nil {
		return fmt.Errorf("projection %s: source %s: %w", p.ID, p.Source, err)
	}
	d := sha256.Sum256(win)
	var parent any
	if p.Parent != "" {
		parent = p.Parent
	}
	return s.putProjectionContentAware(ctx, scope, p, parent, d[:], branchState)
}

// Commit appends the next revision of doc and moves its head to it. manifest lists the
// projections the revision is derived from; it must not be empty.
func (s *Store) Commit(ctx context.Context, scope, doc string, entries []Entry, links []Link, manifest []string) (int, error) {
	if err := checkScope(scope); err != nil {
		return 0, err
	}
	if len(manifest) == 0 {
		return 0, errors.New("pgstore: a revision needs a non-empty source manifest")
	}
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback(ctx)
	var head int
	err = tx.QueryRow(ctx, `SELECT head_revision FROM pm_documents WHERE scope = $1 AND doc_id = $2 FOR UPDATE`, scope, doc).Scan(&head)
	switch {
	case errors.Is(err, pgx.ErrNoRows):
		head = 0
	case err != nil:
		return 0, err
	}
	rev := head + 1
	if _, err := tx.Exec(ctx, `INSERT INTO pm_revisions (scope, doc_id, revision) VALUES ($1, $2, $3)`, scope, doc, rev); err != nil {
		return 0, err
	}
	seenManifest := map[string]bool{}
	for _, p := range manifest {
		if seenManifest[p] {
			continue
		}
		seenManifest[p] = true
		if _, err := tx.Exec(ctx, `INSERT INTO pm_manifest (scope, doc_id, revision, projection_id) VALUES ($1, $2, $3, $4)`, scope, doc, rev, p); err != nil {
			return 0, err
		}
	}
	for _, e := range entries {
		st := e.Status
		if st == "" {
			st = "active"
		}
		if _, err := tx.Exec(ctx, `INSERT INTO pm_entries (scope, doc_id, revision, eid, body, status) VALUES ($1, $2, $3, $4, $5, $6)`,
			scope, doc, rev, e.EID, e.Body, st); err != nil {
			return 0, err
		}
	}
	for _, l := range links {
		dst := l.Dst
		if dst.Doc == doc && dst.Revision == 0 {
			dst.Revision = rev // a link inside the revision being written
		}
		if dst.Revision < 1 || dst.Doc == "" || dst.EID == "" {
			return 0, fmt.Errorf("pgstore: link %s -> %s is not pinned", l.Src, dst)
		}
		if _, err := tx.Exec(ctx, `INSERT INTO pm_links (scope, doc_id, revision, src_eid, kind, dst_doc, dst_revision, dst_eid)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8)`, scope, doc, rev, l.Src, l.Kind, dst.Doc, dst.Revision, dst.EID); err != nil {
			return 0, err
		}
	}
	if head == 0 {
		_, err = tx.Exec(ctx, `INSERT INTO pm_documents (scope, doc_id, head_revision) VALUES ($1, $2, $3)`, scope, doc, rev)
	} else {
		_, err = tx.Exec(ctx, `UPDATE pm_documents SET head_revision = $3 WHERE scope = $1 AND doc_id = $2`, scope, doc, rev)
	}
	if err != nil {
		return 0, err
	}
	return rev, tx.Commit(ctx)
}

// Reason codes of a withheld read. They name what failed, never what the record said.
const (
	ReasonDrift        = "drift"         // a pinned source window no longer hashes to its digest
	ReasonWithdrawn    = "withdrawn"     // a source was revoked
	ReasonMissing      = "missing"       // a source, projection, revision or manifest is absent
	ReasonDepth        = "depth"         // projection ancestry deeper than 16
	ReasonEntryRemoved = "entry_removed" // the entry is absent from its document's head revision
	ReasonEntryRetired = "entry_withdrawn"
)

// Withheld is one withheld revision or entry and why.
type Withheld struct {
	Doc      string `json:"doc"`
	Revision int    `json:"revision"`
	EID      string `json:"eid,omitempty"`
	Reason   string `json:"reason"`
}

// WithheldError is returned when a closure fails re-proof. It carries identifiers and reason codes
// only.
type WithheldError struct{ Withheld []Withheld }

func (e *WithheldError) Error() string {
	parts := make([]string, 0, len(e.Withheld))
	for _, w := range e.Withheld {
		parts = append(parts, fmt.Sprintf("%s@%d:%s", w.Doc, w.Revision, w.Reason))
	}
	return "pgstore: closure withheld (" + strings.Join(parts, ", ") + ")"
}

// ErrBudget is returned when a closure does not fit its budgets. No partial closure is returned.
var ErrBudget = errors.New("pgstore: closure exceeds budget")

func sortWithheld(w []Withheld) {
	sort.Slice(w, func(i, j int) bool {
		a, b := w[i], w[j]
		if a.Doc != b.Doc {
			return a.Doc < b.Doc
		}
		if a.Revision != b.Revision {
			return a.Revision < b.Revision
		}
		if a.EID != b.EID {
			return a.EID < b.EID
		}
		return a.Reason < b.Reason
	})
}
