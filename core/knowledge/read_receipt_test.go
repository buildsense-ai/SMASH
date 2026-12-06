package knowledge

import (
	"bytes"
	"errors"
	"math/rand"
	"strings"
	"testing"
	"unicode/utf8"
)

func rt(id, body string) ReadTurn { return ReadTurn{ID: id, Body: []byte(body), Found: true} }

func mustPage(t *testing.T, turns []ReadTurn, budget int, cursor string) ReadReceipt {
	t.Helper()
	r, err := PageTurns(turns, budget, cursor)
	if err != nil {
		t.Fatalf("PageTurns: %v", err)
	}
	if err := VerifyReadReceipt(r); err != nil {
		t.Fatalf("VerifyReadReceipt: %v", err)
	}
	return r
}

func withheldReasons(r ReadReceipt) map[string]ReadWithheldReason {
	m := map[string]ReadWithheldReason{}
	for _, w := range r.WithheldTurns {
		m[w.ID] = w.Reason
	}
	return m
}

// readAll follows cursors to exhaustion and reassembles each turn from its delivered ranges.
func readAll(t *testing.T, turns []ReadTurn, budget func(page int) int) (map[string][]byte, []ReadReceipt) {
	t.Helper()
	got := map[string][]byte{}
	var pages []ReadReceipt
	cursor := ""
	for page := 0; ; page++ {
		if page > 10000 {
			t.Fatal("cursor did not terminate")
		}
		r := mustPage(t, turns, budget(page), cursor)
		pages = append(pages, r)
		for _, d := range r.Delivered {
			if len(got[d.ID]) != d.Offset {
				t.Fatalf("turn %s: range at %d, have %d bytes", d.ID, d.Offset, len(got[d.ID]))
			}
			got[d.ID] = append(got[d.ID], d.Body...)
		}
		if r.Complete {
			return got, pages
		}
		cursor = r.NextCursor
	}
}

func TestPageTurnsAllFit(t *testing.T) {
	r := mustPage(t, []ReadTurn{rt("1", "aaa"), rt("2", "bbbb")}, 100, "")
	if !r.Complete || r.NextCursor != "" || r.DeliveredCount != 2 || r.TotalBytes != 7 || r.RequestedBytes != 7 || len(r.WithheldTurns) != 0 {
		t.Fatalf("unexpected receipt: %+v", r)
	}
	for _, d := range r.Delivered {
		if !d.Whole() {
			t.Fatalf("%s not whole", d.ID)
		}
	}
}

func TestPageTurnsIsTurnAtomic(t *testing.T) {
	turns := []ReadTurn{rt("1", strings.Repeat("a", 60)), rt("2", strings.Repeat("b", 60)), rt("3", "c")}
	r := mustPage(t, turns, 100, "")
	if len(r.Delivered) != 1 || r.Delivered[0].ID != "1" || !r.Delivered[0].Whole() {
		t.Fatalf("page must hold turn 1 whole and nothing of turn 2: %+v", r.Delivered)
	}
	// Turn 3 would fit, but pages are prefix-ordered: once a turn is withheld for budget, later turns
	// wait too, so the cursor alone resumes the request.
	if w := withheldReasons(r); w["2"] != ReadWithheldBudget || w["3"] != ReadWithheldBudget || r.WithheldBytes != 61 {
		t.Fatalf("withheld: %+v", r.WithheldTurns)
	}
	if r.Complete || r.NextCursor == "" {
		t.Fatal("page with budget-withheld turns must carry a cursor")
	}
	r2 := mustPage(t, turns, 100, r.NextCursor)
	if r2.RequestedCount != 2 || r2.DeliveredCount != 2 || !r2.Complete {
		t.Fatalf("second page: %+v", r2)
	}
}

func TestPageTurnsSplitsOversizeTurnAtRuneBoundary(t *testing.T) {
	body := strings.Repeat("é漢🙂x", 40) // 1-, 2-, 3- and 4-byte runes
	turns := []ReadTurn{rt("big", body), rt("small", "s")}
	got, pages := readAll(t, turns, func(int) int { return 37 })
	if !bytes.Equal(got["big"], []byte(body)) || string(got["small"]) != "s" {
		t.Fatal("cursor exhaustion did not reproduce the requested bytes")
	}
	for _, p := range pages {
		for _, d := range p.Delivered {
			if !utf8.Valid(d.Body) {
				t.Fatalf("range %d+%d of %s cuts a rune", d.Offset, d.Bytes, d.ID)
			}
		}
	}
	first := pages[0]
	if first.PartialCount != 1 || first.DeliveredCount != 0 || first.WithheldTurns[0].FromOffset != first.Delivered[0].Bytes {
		t.Fatalf("first page of a split turn: %+v", first)
	}
	if !strings.HasPrefix(RenderReadPage(first), "[turn big | bytes 0-") {
		t.Fatalf("range must be marked: %q", RenderReadPage(first)[:40])
	}
}

func TestPageTurnsTypedWithholds(t *testing.T) {
	turns := []ReadTurn{
		{ID: "gone"},
		rt("1", strings.Repeat("a", 10)),
		{ID: "secret", Body: []byte("classified"), Found: true, Withheld: true},
		rt("2", strings.Repeat("b", 10)),
		{ID: "gone-late"},
	}
	r := mustPage(t, turns, 15, "")
	w := withheldReasons(r)
	want := map[string]ReadWithheldReason{"gone": ReadWithheldNotFound, "secret": ReadWithheldPolicy, "2": ReadWithheldBudget, "gone-late": ReadWithheldNotFound}
	for id, reason := range want {
		if w[id] != reason {
			t.Fatalf("%s: got %q, want %q (all: %+v)", id, w[id], reason, r.WithheldTurns)
		}
	}
	if r.RequestedCount != 5 || r.RequestedBytes != 20 || r.WithheldBytes != 10 {
		t.Fatalf("policy-withheld bytes must not be disclosed or counted: %+v", r)
	}
	if strings.Contains(RenderReadPage(r), "classified") {
		t.Fatal("policy-withheld body leaked")
	}
}

func TestPageTurnsDedupesAndCountsExcerpts(t *testing.T) {
	ex := ReadTurn{ID: "7", Kind: ReadExcerpt, Body: []byte("preview"), Found: true, SourceBytes: 4000}
	r := mustPage(t, []ReadTurn{rt("1", "x"), ex, rt("1", "x")}, 100, "")
	if r.RequestedCount != 2 || r.DeliveredCount != 2 || r.ExcerptCount != 1 || r.Delivered[1].SourceBytes != 4000 {
		t.Fatalf("receipt: %+v", r)
	}
	if !strings.Contains(RenderReadPage(r), "[turn 7 | excerpt, 7 bytes of a 4000-byte turn]") {
		t.Fatalf("excerpt marker missing: %q", RenderReadPage(r))
	}
}

func TestPageTurnsRejectsBadInput(t *testing.T) {
	turns := []ReadTurn{rt("1", strings.Repeat("a", 50)), rt("2", "b")}
	if _, err := PageTurns(turns, MinReadPageBytes-1, ""); !IsInvalid(err) {
		t.Fatalf("tiny budget: %v", err)
	}
	r := mustPage(t, turns, 10, "")
	other := []ReadTurn{rt("1", strings.Repeat("a", 50)), rt("3", "b")}
	for _, c := range []string{r.NextCursor + "x", "rc1:zz:0:0", "garbage", strings.Replace(r.NextCursor, ":10", ":99", 1)} {
		if _, err := PageTurns(turns, 10, c); !errors.Is(err, ErrInvalidCursor) {
			t.Fatalf("cursor %q: %v", c, err)
		}
	}
	if _, err := PageTurns(other, 10, r.NextCursor); !errors.Is(err, ErrInvalidCursor) {
		t.Fatalf("cursor from another request accepted: %v", err)
	}
}

func TestVerifyReadReceiptDetectsTampering(t *testing.T) {
	base := mustPage(t, []ReadTurn{rt("1", strings.Repeat("a", 8)), rt("2", strings.Repeat("b", 8))}, 10, "")
	edits := map[string]func(*ReadReceipt){
		"drop a withheld turn": func(r *ReadReceipt) { r.WithheldTurns = r.WithheldTurns[:0] },
		"inflate delivered":    func(r *ReadReceipt) { r.TotalBytes++ },
		"claim complete":       func(r *ReadReceipt) { r.Complete = true; r.NextCursor = "" },
		"swap body":            func(r *ReadReceipt) { r.Delivered[0].Body = []byte("zzzzzzzz") },
		"untyped reason":       func(r *ReadReceipt) { r.WithheldTurns[0].Reason = "dropped" },
		"rehash only":          func(r *ReadReceipt) { r.Cursor = "x" },
	}
	for name, edit := range edits {
		r := base
		r.Delivered = append([]DeliveredTurn(nil), base.Delivered...)
		r.WithheldTurns = append([]WithheldTurn(nil), base.WithheldTurns...)
		edit(&r)
		if VerifyReadReceipt(r) == nil {
			t.Errorf("%s: tampered receipt verified", name)
		}
	}
}

func TestPageTurnsReceiptIsDeterministic(t *testing.T) {
	turns := []ReadTurn{rt("1", "hello"), rt("2", "world, longer"), {ID: "x"}}
	a := mustPage(t, turns, 8, "")
	b := mustPage(t, turns, 8, "")
	if a.ReceiptHash != b.ReceiptHash || a.NextCursor != b.NextCursor {
		t.Fatal("receipt not deterministic")
	}
}

// TestPageTurnsRandomExhaustion is the replay invariant on random inputs with a page budget that
// changes every page: each page verifies, never ends inside a turn without a range marker, and
// following cursors reproduces every disclosable byte exactly once.
func TestPageTurnsRandomExhaustion(t *testing.T) {
	rng := rand.New(rand.NewSource(15))
	alphabet := []string{"a", "é", "漢", "🙂", "\n"}
	for iter := 0; iter < 300; iter++ {
		var turns []ReadTurn
		for i := 0; i < 1+rng.Intn(8); i++ {
			var b strings.Builder
			for j := rng.Intn(120); j > 0; j-- {
				b.WriteString(alphabet[rng.Intn(len(alphabet))])
			}
			tu := rt(strings.Repeat("t", 1+rng.Intn(4)), b.String()) // duplicate ids happen
			switch rng.Intn(10) {
			case 0:
				tu.Found = false
			case 1:
				tu.Withheld = true
			}
			turns = append(turns, tu)
		}
		got, pages := readAll(t, turns, func(int) int { return MinReadPageBytes + rng.Intn(150) })
		for _, tu := range dedupeReadTurns(turns) {
			if disclosable(tu) && !bytes.Equal(got[tu.ID], tu.Body) {
				t.Fatalf("iter %d: turn %s reassembled %q, want %q", iter, tu.ID, got[tu.ID], tu.Body)
			}
			if !disclosable(tu) && got[tu.ID] != nil {
				t.Fatalf("iter %d: undisclosable turn %s delivered", iter, tu.ID)
			}
		}
		for _, p := range pages {
			for _, d := range p.Delivered {
				if !d.Whole() && !strings.Contains(RenderReadPage(p), "| bytes ") {
					t.Fatalf("iter %d: unmarked range", iter)
				}
			}
		}
	}
}
