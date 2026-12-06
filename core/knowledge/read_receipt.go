package knowledge

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"
)

// ReadReceipt is the typed account of one turn-read page. It exists because a reader that enforces
// its byte budget by dropping turns, or by cutting a turn at a byte offset with no marker, tells the
// model it read "full verbatim turns" while it did not (the archived BEAM m0_active reader dropped
// 101 of 473 requested turns and prefix-clipped 102 more without notice). The contract is one rule:
// a page returns whole turns and an account of everything it did not return.
//
//   - Turn-atomic: a page never ends inside a turn. A turn that does not fit is not started, unless
//     it is the first item of an otherwise empty page; then it is split at a UTF-8 boundary and
//     every piece carries its byte range (offset, length, turn size). No blind prefix.
//   - Typed overflow: every turn at or after the page's cursor is either in Delivered or in
//     WithheldTurns with a closed reason (budget_exceeded, not_found, withheld_policy). Nothing is
//     dropped silently.
//   - Byte identity: TotalBytes + WithheldBytes == RequestedBytes on every page.
//   - Resumable: NextCursor is deterministic; following it to exhaustion returns every disclosable
//     requested byte exactly once, in request order.
//
// The functions are pure: no I/O and no store access. A producer resolves the requested ids to
// ReadTurn values (in request order) and passes them with a page budget; PageTurns derives every
// other field. A "turn" is the atomic read unit: a conversation turn for turn reads, one result row
// for row-shaped tools.

// ReadReceiptVersion names the receipt contract.
const ReadReceiptVersion = "read-receipt/1"

// readCursorPrefix versions the cursor encoding.
const readCursorPrefix = "rc1"

// MinReadPageBytes is the smallest page budget: it guarantees that every page makes progress, since
// one UTF-8 rune is at most utf8.UTFMax bytes.
const MinReadPageBytes = utf8.UTFMax

type ReadTurnKind string

const (
	// ReadVerbatim: Body is the stored bytes of the turn, unmodified.
	ReadVerbatim ReadTurnKind = "verbatim"
	// ReadExcerpt: Body is a declared derived view of a turn (a preview line, a query window).
	// It is delivered whole as an excerpt and never counts as the turn itself being read.
	ReadExcerpt ReadTurnKind = "excerpt"
)

// ReadTurn is one requested turn as resolved by the producer.
type ReadTurn struct {
	ID          string
	Kind        ReadTurnKind // "" means ReadVerbatim
	Body        []byte
	Found       bool // false: the id does not resolve; Body is ignored
	Withheld    bool // true: a policy (e.g. a failed Visible_T proof) withholds it; Body is not disclosed
	SourceBytes int  // excerpt only: size of the turn the excerpt was derived from
}

type ReadWithheldReason string

const (
	ReadWithheldBudget   ReadWithheldReason = "budget_exceeded"
	ReadWithheldNotFound ReadWithheldReason = "not_found"
	ReadWithheldPolicy   ReadWithheldReason = "withheld_policy"
)

// DeliveredTurn records one delivered turn or byte range of a turn. Whole is Offset == 0 &&
// Bytes == TurnBytes. SHA256 is the digest of the delivered bytes, so the receipt binds content.
type DeliveredTurn struct {
	ID          string       `json:"id"`
	Kind        ReadTurnKind `json:"kind"`
	Offset      int          `json:"offset"`
	Bytes       int          `json:"bytes"`
	TurnBytes   int          `json:"turn_bytes"`
	SourceBytes int          `json:"source_bytes,omitempty"`
	SHA256      string       `json:"sha256"`
	Body        []byte       `json:"-"`
}

// Whole reports whether this entry is the entire turn.
func (d DeliveredTurn) Whole() bool { return d.Offset == 0 && d.Bytes == d.TurnBytes }

// Final reports whether this entry ends its turn (whole, or the last range of a split turn).
func (d DeliveredTurn) Final() bool { return d.Offset+d.Bytes == d.TurnBytes }

// WithheldTurn is one requested turn (or the undelivered tail of one) not on this page. Bytes is the
// undisclosed count for budget_exceeded and 0 for not_found and withheld_policy (a policy withhold
// does not reveal size). FromOffset is the first undelivered byte of a split turn.
type WithheldTurn struct {
	ID         string             `json:"id"`
	Reason     ReadWithheldReason `json:"reason"`
	Bytes      int                `json:"bytes"`
	FromOffset int                `json:"from_offset,omitempty"`
}

type ReadReceipt struct {
	Version         string          `json:"version"`
	RequestHash     string          `json:"request_hash"` // binds cursors to the id list
	PageBudgetBytes int             `json:"page_budget_bytes"`
	Cursor          string          `json:"cursor,omitempty"` // the cursor this page started from
	RequestedCount  int             `json:"requested_count"`  // distinct turns at or after Cursor
	RequestedBytes  int             `json:"requested_bytes"`  // disclosable bytes at or after Cursor
	DeliveredCount  int             `json:"delivered_count"`  // turns whose final byte is on this page
	PartialCount    int             `json:"partial_count"`    // ranges that do not end their turn
	ExcerptCount    int             `json:"excerpt_count"`    // delivered entries of kind excerpt
	Delivered       []DeliveredTurn `json:"delivered"`
	WithheldTurns   []WithheldTurn  `json:"withheld_turns"`
	WithheldBytes   int             `json:"withheld_bytes"`
	TotalBytes      int             `json:"total_bytes"` // bytes delivered on this page
	NextCursor      string          `json:"next_cursor,omitempty"`
	Complete        bool            `json:"complete"` // NextCursor == "": nothing left to page
	ReceiptHash     string          `json:"receipt_hash"`
}

type readPos struct{ turn, offset int }

// dedupeReadTurns keeps the first occurrence of each id, preserving request order.
func dedupeReadTurns(turns []ReadTurn) []ReadTurn {
	seen := make(map[string]bool, len(turns))
	out := make([]ReadTurn, 0, len(turns))
	for _, t := range turns {
		if seen[t.ID] {
			continue
		}
		seen[t.ID] = true
		if t.Kind == "" {
			t.Kind = ReadVerbatim
		}
		out = append(out, t)
	}
	return out
}

// readRequestHash digests the ordered id list and kinds. The page budget is deliberately excluded,
// so a caller may derive each page's budget from its remaining token budget.
func readRequestHash(turns []ReadTurn) string {
	h := sha256.New()
	for _, t := range turns {
		fmt.Fprintf(h, "%d:%s|%s\n", len(t.ID), t.ID, t.Kind)
	}
	return hex.EncodeToString(h.Sum(nil))[:16]
}

func encodeReadCursor(reqHash string, p readPos) string {
	return readCursorPrefix + ":" + reqHash + ":" + strconv.Itoa(p.turn) + ":" + strconv.Itoa(p.offset)
}

func decodeReadCursor(c, reqHash string, turns []ReadTurn) (readPos, error) {
	if c == "" {
		return readPos{}, nil
	}
	f := strings.Split(c, ":")
	if len(f) != 4 || f[0] != readCursorPrefix || f[1] != reqHash {
		return readPos{}, fmt.Errorf("%w: read cursor does not belong to this request", ErrInvalidCursor)
	}
	ti, err1 := strconv.Atoi(f[2])
	off, err2 := strconv.Atoi(f[3])
	if err1 != nil || err2 != nil || ti < 0 || ti >= len(turns) || off < 0 {
		return readPos{}, fmt.Errorf("%w: read cursor out of range", ErrInvalidCursor)
	}
	t := turns[ti]
	if off > 0 && (!t.Found || t.Withheld || off >= len(t.Body)) {
		return readPos{}, fmt.Errorf("%w: read cursor offset out of range", ErrInvalidCursor)
	}
	return readPos{ti, off}, nil
}

// utf8Cut returns the largest n <= max such that b[:n] does not end inside a UTF-8 sequence. It
// returns max when no rune start is found within utf8.UTFMax bytes (invalid input is cut as bytes).
func utf8Cut(b []byte, max int) int {
	if max >= len(b) {
		return len(b)
	}
	for n := max; n > 0 && max-n < utf8.UTFMax; n-- {
		if utf8.RuneStart(b[n]) {
			return n
		}
	}
	return max
}

func disclosable(t ReadTurn) bool { return t.Found && !t.Withheld }

func digest(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// PageTurns builds one page of at most budgetBytes delivered body bytes, starting at cursor ("" for
// the first page), and returns its receipt; the delivered bytes are in Delivered[i].Body. Duplicate
// ids are read once, at their first position.
func PageTurns(turns []ReadTurn, budgetBytes int, cursor string) (ReadReceipt, error) {
	if budgetBytes < MinReadPageBytes {
		return ReadReceipt{}, Invalidf("read page budget %d < %d bytes", budgetBytes, MinReadPageBytes)
	}
	ts := dedupeReadTurns(turns)
	reqHash := readRequestHash(ts)
	pos, err := decodeReadCursor(cursor, reqHash, ts)
	if err != nil {
		return ReadReceipt{}, err
	}
	r := ReadReceipt{
		Version:         ReadReceiptVersion,
		RequestHash:     reqHash,
		PageBudgetBytes: budgetBytes,
		Cursor:          cursor,
		Delivered:       []DeliveredTurn{},
		WithheldTurns:   []WithheldTurn{},
	}
	used := 0
	stopped := false
	var next *readPos
	for i := pos.turn; i < len(ts); i++ {
		t := ts[i]
		off := 0
		if i == pos.turn {
			off = pos.offset
		}
		r.RequestedCount++
		switch {
		case !t.Found:
			r.WithheldTurns = append(r.WithheldTurns, WithheldTurn{ID: t.ID, Reason: ReadWithheldNotFound})
			continue
		case t.Withheld:
			r.WithheldTurns = append(r.WithheldTurns, WithheldTurn{ID: t.ID, Reason: ReadWithheldPolicy})
			continue
		}
		rest := len(t.Body) - off
		r.RequestedBytes += rest
		if rest == 0 { // an empty turn is delivered whole and costs nothing
			if !stopped {
				r.Delivered = append(r.Delivered, deliveredRange(t, 0, 0))
				continue
			}
		}
		if !stopped && used+rest <= budgetBytes {
			r.Delivered = append(r.Delivered, deliveredRange(t, off, rest))
			used += rest
			continue
		}
		if !stopped && used == 0 { // first item of an empty page and too large: deliver a marked range
			n := utf8Cut(t.Body[off:], budgetBytes)
			r.Delivered = append(r.Delivered, deliveredRange(t, off, n))
			used += n
			stopped = true
			next = &readPos{i, off + n}
			r.WithheldTurns = append(r.WithheldTurns, WithheldTurn{ID: t.ID, Reason: ReadWithheldBudget, Bytes: rest - n, FromOffset: off + n})
			continue
		}
		if !stopped {
			stopped = true
			next = &readPos{i, off}
		}
		r.WithheldTurns = append(r.WithheldTurns, WithheldTurn{ID: t.ID, Reason: ReadWithheldBudget, Bytes: rest, FromOffset: off})
	}
	for _, d := range r.Delivered {
		r.TotalBytes += d.Bytes
		if d.Final() {
			r.DeliveredCount++
		} else {
			r.PartialCount++
		}
		if d.Kind == ReadExcerpt {
			r.ExcerptCount++
		}
	}
	for _, w := range r.WithheldTurns {
		r.WithheldBytes += w.Bytes
	}
	if next != nil {
		r.NextCursor = encodeReadCursor(reqHash, *next)
	}
	r.Complete = r.NextCursor == ""
	r.ReceiptHash = HashReadReceipt(r)
	return r, nil
}

func deliveredRange(t ReadTurn, off, n int) DeliveredTurn {
	body := t.Body[off : off+n]
	d := DeliveredTurn{ID: t.ID, Kind: t.Kind, Offset: off, Bytes: n, TurnBytes: len(t.Body), SHA256: digest(body), Body: body}
	if t.Kind == ReadExcerpt {
		d.SourceBytes = t.SourceBytes
	}
	return d
}

// HashReadReceipt is the sha256 of the receipt's canonical JSON with ReceiptHash cleared. Bodies are
// bound through each DeliveredTurn.SHA256.
func HashReadReceipt(r ReadReceipt) string {
	r.ReceiptHash = ""
	b, err := json.Marshal(r)
	if err != nil { // all fields are plain data; Marshal cannot fail
		panic(err)
	}
	return "sha256:" + digest(b)
}

// VerifyReadReceipt recomputes the receipt's derived fields and invariants from its own entries:
// byte identity, counts, delivered digests, cursor/Complete agreement and the hash. It does not need
// the store; it detects a receipt that was edited or produced by a different rule.
func VerifyReadReceipt(r ReadReceipt) error {
	if r.Version != ReadReceiptVersion {
		return fmt.Errorf("read receipt: version %q", r.Version)
	}
	var total, withheld, final, partial, excerpt int
	ids := map[string]bool{}
	for _, d := range r.Delivered {
		if d.Offset < 0 || d.Bytes < 0 || d.Offset+d.Bytes > d.TurnBytes {
			return fmt.Errorf("read receipt: delivered %s range %d+%d outside %d", d.ID, d.Offset, d.Bytes, d.TurnBytes)
		}
		if d.Body != nil && (len(d.Body) != d.Bytes || digest(d.Body) != d.SHA256) {
			return fmt.Errorf("read receipt: delivered %s body does not match its digest", d.ID)
		}
		total += d.Bytes
		if d.Final() {
			final++
		} else {
			partial++
		}
		if d.Kind == ReadExcerpt {
			excerpt++
		}
		ids[d.ID] = true
	}
	for _, w := range r.WithheldTurns {
		switch w.Reason {
		case ReadWithheldBudget:
		case ReadWithheldNotFound, ReadWithheldPolicy:
			if w.Bytes != 0 {
				return fmt.Errorf("read receipt: %s withheld as %s discloses %d bytes", w.ID, w.Reason, w.Bytes)
			}
		default:
			return fmt.Errorf("read receipt: %s has untyped reason %q", w.ID, w.Reason)
		}
		withheld += w.Bytes
		if ids[w.ID] && w.Reason != ReadWithheldBudget {
			return fmt.Errorf("read receipt: %s both delivered and withheld", w.ID)
		}
		ids[w.ID] = true
	}
	switch {
	case total != r.TotalBytes || withheld != r.WithheldBytes:
		return fmt.Errorf("read receipt: byte totals %d/%d, recorded %d/%d", total, withheld, r.TotalBytes, r.WithheldBytes)
	case total+withheld != r.RequestedBytes:
		return fmt.Errorf("read receipt: delivered %d + withheld %d != requested %d", total, withheld, r.RequestedBytes)
	case total > r.PageBudgetBytes:
		return fmt.Errorf("read receipt: delivered %d > page budget %d", total, r.PageBudgetBytes)
	case len(ids) != r.RequestedCount:
		return fmt.Errorf("read receipt: %d turns accounted, %d requested", len(ids), r.RequestedCount)
	case final != r.DeliveredCount || partial != r.PartialCount || excerpt != r.ExcerptCount:
		return fmt.Errorf("read receipt: counts %d/%d/%d, recorded %d/%d/%d", final, partial, excerpt, r.DeliveredCount, r.PartialCount, r.ExcerptCount)
	case r.Complete != (r.NextCursor == ""):
		return fmt.Errorf("read receipt: complete=%v with next_cursor %q", r.Complete, r.NextCursor)
	case r.Complete && withheldBudget(r) > 0:
		return fmt.Errorf("read receipt: complete with budget-withheld turns")
	case !r.Complete && withheldBudget(r) == 0:
		return fmt.Errorf("read receipt: cursor without budget-withheld turns")
	case HashReadReceipt(r) != r.ReceiptHash:
		return fmt.Errorf("read receipt: hash mismatch")
	}
	return nil
}

func withheldBudget(r ReadReceipt) int {
	n := 0
	for _, w := range r.WithheldTurns {
		if w.Reason == ReadWithheldBudget {
			n++
		}
	}
	return n
}

// RenderReadPage renders a page for a model. Every entry starts with a marker line, so no output can
// end inside a turn unannounced: "[turn ID]" for a whole verbatim turn, "[turn ID | bytes A-B of N]"
// for a range, "[turn ID | excerpt, N bytes of a M-byte turn]" for an excerpt. A footer lists every
// withheld turn with its reason and, if any, the cursor to continue.
func RenderReadPage(r ReadReceipt) string {
	var b strings.Builder
	for i, d := range r.Delivered {
		if i > 0 {
			b.WriteString("\n\n")
		}
		switch {
		case d.Kind == ReadExcerpt:
			fmt.Fprintf(&b, "[turn %s | excerpt, %d bytes of a %d-byte turn]\n", d.ID, d.Bytes, d.SourceBytes)
		case d.Whole():
			fmt.Fprintf(&b, "[turn %s]\n", d.ID)
		default:
			fmt.Fprintf(&b, "[turn %s | bytes %d-%d of %d]\n", d.ID, d.Offset, d.Offset+d.Bytes, d.TurnBytes)
		}
		b.Write(d.Body)
	}
	if len(r.WithheldTurns) > 0 {
		if b.Len() > 0 {
			b.WriteString("\n\n")
		}
		fmt.Fprintf(&b, "[withheld %d of %d requested turns:", len(r.WithheldTurns), r.RequestedCount)
		for _, w := range r.WithheldTurns {
			if w.Reason == ReadWithheldBudget {
				fmt.Fprintf(&b, " %s=%s(%d bytes)", w.ID, w.Reason, w.Bytes)
			} else {
				fmt.Fprintf(&b, " %s=%s", w.ID, w.Reason)
			}
		}
		b.WriteString("]")
	}
	if r.NextCursor != "" {
		fmt.Fprintf(&b, "\n[continue with cursor %s]", r.NextCursor)
	}
	return b.String()
}
