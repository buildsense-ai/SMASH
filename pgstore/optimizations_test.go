package pgstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"testing"
)

func TestPolarizedClosurePreventsBridgeContagion(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// Bridge fixture (matching SmashFormal.Optimizations.mkBridgeSnapshot):
	// m supplements both r1 and r2; e_bad corrects r2 and its source drifts.
	doc(t, s, "d1", []string{"r1", "r2", "m"}, []Link{
		{Src: "m", Kind: Supplements, Dst: Anchor{Doc: "d1", EID: "r1"}},
		{Src: "m", Kind: Supplements, Dst: Anchor{Doc: "d1", EID: "r2"}},
	})
	badBody := doc(t, s, "d_bad", []string{"e_bad"}, []Link{
		{Src: "e_bad", Kind: Corrects, Dst: at("d1", "r2")},
	})
	drift(t, s, "d_bad", badBody)

	// 1. Standard unpolarized ReadClosure on r1 fails due to sideways bridge r1 <- m -> r2 <- e_bad.
	if _, err := s.ReadClosure(ctx, scope, []Anchor{at("d1", "r1")}, DefaultBudgets()); err == nil {
		t.Fatal("unpolarized ReadClosure must fail across shared modifier bridge")
	}

	// 2. Polarized closure delivers [m, r1] cleanly without traversing m -> r2.
	c, err := s.ReadPolarizedClosure(ctx, scope, []Anchor{at("d1", "r1")}, DefaultBudgets())
	if err != nil {
		t.Fatalf("ReadPolarizedClosure(r1) failed: %v", err)
	}
	var got []string
	for _, n := range c.Nodes {
		got = append(got, n.Anchor.EID)
	}
	if want := []string{"m", "r1"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("polarized nodes = %v, want %v", got, want)
	}

	// 3. Seeding directly on r2 still fails closed because e_bad directly modifies r2.
	if _, err := s.ReadPolarizedClosure(ctx, scope, []Anchor{at("d1", "r2")}, DefaultBudgets()); err == nil {
		t.Fatal("ReadPolarizedClosure(r2) must still fail closed on direct modifier drift")
	}

	// 4. Seeding on standalone healthy modifier m pulls in its host rules (r1 and r2), and thus fails closed on r2's drift.
	if _, err := s.ReadPolarizedClosure(ctx, scope, []Anchor{at("d1", "m")}, DefaultBudgets()); err == nil {
		t.Fatal("ReadPolarizedClosure(m) must pull in host rule r2 and fail closed")
	}
}

func TestEntryGranularityManifestZeroSameDayFalseDrops(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	bodyOK := []byte(`{"session":"s-ok","turn":"intact"}`)
	bodyBad := []byte(`{"session":"s-bad","turn":"will-drift"}`)
	if err := s.PutSource(ctx, scope, "s-ok", bodyOK); err != nil {
		t.Fatal(err)
	}
	if err := s.PutSource(ctx, scope, "s-bad", bodyBad); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-ok", Source: "s-ok", End: len(bodyOK), Body: string(bodyOK)}); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-bad", Source: "s-bad", End: len(bodyBad), Body: string(bodyBad)}); err != nil {
		t.Fatal(err)
	}

	// Both e_ok and e_bad live in the SAME daily document revision (diary-2026-04-01@1),
	// but carry distinct entry-granularity manifests.
	rev, err := s.CommitEntries(ctx, scope, "diary-2026-04-01", []EntrySpec{
		{EID: "e_ok", Body: "healthy rule backed by p-ok", Manifest: []string{"p-ok"}},
		{EID: "e_bad", Body: "faulted rule backed by p-bad", Manifest: []string{"p-bad"}},
	}, nil)
	if err != nil || rev != 1 {
		t.Fatalf("CommitEntries: rev=%d err=%v", rev, err)
	}

	// Drift s-bad only.
	tampered := append([]byte(nil), bodyBad...)
	tampered[len(tampered)-3] ^= 1
	if err := s.PutSource(ctx, scope, "s-bad", tampered); err != nil {
		t.Fatal(err)
	}

	// Document-revision ReadClosure rejects e_ok due to co-tenancy in pm_manifest (Remark 1).
	if _, err := s.ReadClosure(ctx, scope, []Anchor{{Doc: "diary-2026-04-01", Revision: 1, EID: "e_ok"}}, DefaultBudgets()); err == nil {
		t.Fatal("document-level ReadClosure expected co-tenancy withhold")
	}

	// Entry-granularity ReadEntryClosure delivers e_ok cleanly while withholding e_bad!
	c, err := s.ReadEntryClosure(ctx, scope, []Anchor{{Doc: "diary-2026-04-01", Revision: 1, EID: "e_ok"}}, DefaultBudgets())
	if err != nil || len(c.Nodes) != 1 || c.Nodes[0].Anchor.EID != "e_ok" {
		t.Fatalf("ReadEntryClosure(e_ok) = %+v, err=%v", c, err)
	}
	if _, err := s.ReadEntryClosure(ctx, scope, []Anchor{{Doc: "diary-2026-04-01", Revision: 1, EID: "e_bad"}}, DefaultBudgets()); err == nil {
		t.Fatal("ReadEntryClosure(e_bad) must fail closed")
	}

	// Gate comparison on p-ok:
	// GateClosureAware drops p-ok (false drop from document co-tenancy), whereas GateEntryAware admits p-ok and drops p-bad!
	docMask, err := s.Gate(ctx, scope, []Candidate{{Projection: "p-ok"}, {Projection: "p-bad"}}, GateClosureAware, DefaultGateLimits())
	if err != nil || !reflect.DeepEqual(docMask, []bool{false, false}) {
		t.Fatalf("GateClosureAware mask = %v, err=%v; want [false false]", docMask, err)
	}
	entryMask, err := s.Gate(ctx, scope, []Candidate{{Projection: "p-ok"}, {Projection: "p-bad"}}, GateEntryAware, DefaultGateLimits())
	if err != nil || !reflect.DeepEqual(entryMask, []bool{true, false}) {
		t.Fatalf("GateEntryAware mask = %v, err=%v; want [true false]", entryMask, err)
	}
}

func TestSupersessionQuotient365DayConstantSize(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	const days = 365
	var lastBody []byte
	for d := 1; d <= days; d++ {
		sid := fmt.Sprintf("s-day-%03d", d)
		pid := fmt.Sprintf("p-day-%03d", d)
		src := []byte(fmt.Sprintf(`{"day":%d,"endpoint":"https://api-v%d.internal.example/restore","timeout_ms":%d}`, d, d, 1000+d))
		lastBody = src
		if err := s.PutSource(ctx, scope, sid, src); err != nil {
			t.Fatal(err)
		}
		if err := s.PutProjection(ctx, scope, Projection{ID: pid, Source: sid, End: len(src), Body: string(src)}); err != nil {
			t.Fatal(err)
		}
		entryBody := fmt.Sprintf("Day %03d self-contained runbook: call https://api-v%d.internal.example/restore with timeout_ms=%d (replaces prior endpoint).", d, d, 1000+d)
		var links []Link
		if d > 1 {
			links = []Link{{
				Src:  "rule",
				Kind: Supersedes,
				Dst:  Anchor{Doc: "ops-runbook", Revision: d - 1, EID: "rule"},
			}}
		}
		if _, err := s.Commit(ctx, scope, "ops-runbook", []Entry{{EID: "rule", Body: entryBody}}, links, []string{pid}); err != nil {
			t.Fatal(err)
		}
	}

	tight16k := Budgets{Nodes: 512, Edges: 2048, DocumentBytes: 8 << 20, EncodedBytes: 16 << 10}
	seedDay1 := Anchor{Doc: "ops-runbook", Revision: 1, EID: "rule"}

	// 1. Uncompacted ReadClosure over 365 days overflows the 16 kB encoded budget.
	if _, err := s.ReadClosure(ctx, scope, []Anchor{seedDay1}, tight16k); !errors.Is(err, ErrBudget) {
		t.Fatalf("365-day uncompacted ReadClosure err = %v, want ErrBudget", err)
	}

	// 2. ReadClosureFrontier collapses the 365-day chain to the single active maximal frontier (revision 365), well under 1 kB!
	frontier, err := s.ReadClosureFrontier(ctx, scope, []Anchor{seedDay1}, tight16k)
	if err != nil {
		t.Fatalf("ReadClosureFrontier failed: %v", err)
	}
	if len(frontier.Nodes) != 1 || frontier.Nodes[0].Anchor.Revision != days {
		t.Fatalf("frontier nodes = %+v, want single node at revision %d", frontier.Nodes, days)
	}
	enc, _ := json.Marshal(frontier)
	if len(enc) >= 1024 {
		t.Fatalf("frontier JSON = %d bytes, want < 1024 bytes (O(1))", len(enc))
	}

	// 3. Fail-closed guarantee: if the active frontier (day 365) source drifts, ReadClosureFrontier MUST withhold rather than reviving day 364!
	tampered := append([]byte(nil), lastBody...)
	tampered[len(tampered)-2] ^= 1
	if err := s.PutSource(ctx, scope, fmt.Sprintf("s-day-%03d", days), tampered); err != nil {
		t.Fatal(err)
	}
	if _, err := s.ReadClosureFrontier(ctx, scope, []Anchor{seedDay1}, tight16k); err == nil {
		t.Fatal("ReadClosureFrontier must fail closed when maximal frontier revision drifts")
	}
}
