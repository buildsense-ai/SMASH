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

func TestReadClosureFrontierNoDanglingEdges(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// prereq@1 is required by root@1, and superseded by prereq@2.
	doc(t, s, "prereq", []string{"p"}, nil)
	bPrereq2 := []byte(`{"session":"prereq-r2","turns":[{"role":"tool","text":"v2"}]}`)
	if err := s.PutSource(ctx, scope, "s-prereq-2", bPrereq2); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-prereq-2", Source: "s-prereq-2", End: len(bPrereq2), Body: string(bPrereq2)}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "prereq", []Entry{{EID: "p", Body: "prereq v2"}}, []Link{
		{Src: "p", Kind: Supersedes, Dst: at("prereq", "p")},
	}, []string{"p-prereq-2"}); err != nil {
		t.Fatal(err)
	}
	doc(t, s, "root", []string{"r"}, []Link{
		{Src: "r", Kind: Requires, Dst: at("prereq", "p")},
	})

	// Also add a self-supersession + corrects pair to ensure self-loops are suppressed.
	doc(t, s, "selfdoc", []string{"s"}, nil)
	bSelf2 := []byte(`{"session":"self-r2"}`)
	if err := s.PutSource(ctx, scope, "s-self-2", bSelf2); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-self-2", Source: "s-self-2", End: len(bSelf2), Body: string(bSelf2)}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "selfdoc", []Entry{{EID: "s", Body: "self v2"}}, []Link{
		{Src: "s", Kind: Supersedes, Dst: at("selfdoc", "s")},
		{Src: "s", Kind: Corrects, Dst: at("selfdoc", "s")},
	}, []string{"p-self-2"}); err != nil {
		t.Fatal(err)
	}

	c, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("root", "r")}, DefaultBudgets())
	if err != nil {
		t.Fatalf("ReadClosureFrontier(root) failed: %v", err)
	}
	nodeSet := map[Anchor]bool{}
	for _, n := range c.Nodes {
		nodeSet[n.Anchor] = true
	}
	wantPrereq2 := Anchor{Doc: "prereq", Revision: 2, EID: "p"}
	if !nodeSet[at("root", "r")] || !nodeSet[wantPrereq2] || nodeSet[at("prereq", "p")] {
		t.Fatalf("unexpected frontier nodes: %+v", c.Nodes)
	}
	if len(c.Edges) != 1 || c.Edges[0] != (Edge{Kind: Requires, Src: at("root", "r"), Dst: wantPrereq2}) {
		t.Fatalf("unexpected frontier edges (want retargeted to prereq@2): %+v", c.Edges)
	}
	for _, e := range c.Edges {
		if !nodeSet[e.Src] || !nodeSet[e.Dst] {
			t.Fatalf("dangling edge %+v not in nodes %+v", e, c.Nodes)
		}
	}

	// Self-loop check on selfdoc@1 -> resolves to selfdoc@2 with 0 self-loop edges.
	sc, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("selfdoc", "s")}, DefaultBudgets())
	if err != nil {
		t.Fatalf("ReadClosureFrontier(selfdoc) failed: %v", err)
	}
	if len(sc.Nodes) != 1 || sc.Nodes[0].Anchor != (Anchor{Doc: "selfdoc", Revision: 2, EID: "s"}) || len(sc.Edges) != 0 {
		t.Fatalf("selfdoc frontier = %+v, want single node @2 and 0 edges", sc)
	}

	// If prereq@2 drifts, ReadClosureFrontier(root@1) must fail closed.
	drift(t, s, "prereq-2", bPrereq2)
	if _, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("root", "r")}, DefaultBudgets()); err == nil {
		t.Fatal("ReadClosureFrontier must fail closed when retargeted frontier node drifts")
	}
}

func TestReadClosureFrontierSupersedesCycleFailsClosed(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// Commit A@1 and B@1 with mutual supersedes cycle (A@1 supersedes B@1, B@1 supersedes A@1).
	for _, name := range []string{"cycA", "cycB"} {
		body := []byte(`{"session":"` + name + `"}`)
		if err := s.PutSource(ctx, scope, "s-"+name, body); err != nil {
			t.Fatal(err)
		}
		if err := s.PutProjection(ctx, scope, Projection{ID: "p-" + name, Source: "s-" + name, End: len(body), Body: string(body)}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.Commit(ctx, scope, "cycA", []Entry{{EID: "e", Body: "A"}}, []Link{
		{Src: "e", Kind: Supersedes, Dst: at("cycB", "e")},
	}, []string{"p-cycA"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "cycB", []Entry{{EID: "e", Body: "B"}}, []Link{
		{Src: "e", Kind: Supersedes, Dst: at("cycA", "e")},
	}, []string{"p-cycB"}); err != nil {
		t.Fatal(err)
	}

	c, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("cycA", "e")}, DefaultBudgets())
	if err == nil {
		t.Fatalf("ReadClosureFrontier on supersedes cycle must fail closed, got %+v, nil", c)
	}
	if len(c.Nodes) != 0 || len(c.Edges) != 0 {
		t.Fatalf("failed ReadClosureFrontier returned non-empty closure: %+v", c)
	}

	// Missing seed must also fail closed with *WithheldError{Reason: ReasonMissing} even if superseded.
	if _, err := s.Commit(ctx, scope, "cycC", []Entry{{EID: "e", Body: "C"}}, []Link{
		{Src: "e", Kind: Supersedes, Dst: at("ghost", "e")},
	}, []string{"p-cycA"}); err != nil {
		t.Fatal(err)
	}
	_, err = s.ReadClosureFrontier(ctx, scope, []Anchor{at("ghost", "e")}, DefaultBudgets())
	if r := withheldReasons(t, err); len(r) != 1 || r[0] != "ghost:"+ReasonMissing {
		t.Fatalf("missing seed reasons = %v, want [ghost:missing] (err=%v)", r, err)
	}
}

func TestReadClosureFrontierIgnoresRemovedNonHeadSupersedes(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// Cross-doc case: docB@1 supersedes docA@1, then docB@2 removes the supersedes link.
	doc(t, s, "docA", []string{"a"}, nil)
	doc(t, s, "docB", []string{"b"}, []Link{{Src: "b", Kind: Supersedes, Dst: at("docA", "a")}})
	if _, err := s.Commit(ctx, scope, "docB", []Entry{{EID: "b", Body: "docB v2 without supersedes"}}, nil, []string{"p-docB-1"}); err != nil {
		t.Fatal(err)
	}

	c, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("docA", "a")}, DefaultBudgets())
	if err != nil {
		t.Fatalf("ReadClosureFrontier(docA) failed: %v", err)
	}
	if len(c.Nodes) != 1 || c.Nodes[0].Anchor != at("docA", "a") {
		t.Fatalf("cross-doc removed supersedes traversed non-head link: got %+v", c.Nodes)
	}

	// Same-doc case: docC@2 supersedes docC@1, then docC@3 removes all supersedes links.
	doc(t, s, "docC", []string{"c"}, nil)
	if _, err := s.Commit(ctx, scope, "docC", []Entry{{EID: "c", Body: "docC v2 supersedes v1"}}, []Link{
		{Src: "c", Kind: Supersedes, Dst: at("docC", "c")},
	}, []string{"p-docC-0"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "docC", []Entry{{EID: "c", Body: "docC v3 removes supersedes"}}, nil, []string{"p-docC-0"}); err != nil {
		t.Fatal(err)
	}

	c2, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("docC", "c")}, DefaultBudgets())
	if err != nil {
		t.Fatalf("ReadClosureFrontier(docC) failed: %v", err)
	}
	if len(c2.Nodes) != 1 || c2.Nodes[0].Anchor != at("docC", "c") {
		t.Fatalf("same-doc removed supersedes traversed non-head link: got %+v", c2.Nodes)
	}
}

func TestReadPolarizedClosureProvesPinnedDstRev(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	b1 := doc(t, s, "targetD", []string{"e"}, nil)
	b2 := []byte(`{"session":"targetD-r2"}`)
	if err := s.PutSource(ctx, scope, "s-targetD-2", b2); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-targetD-2", Source: "s-targetD-2", End: len(b2), Body: string(b2)}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "targetD", []Entry{{EID: "e", Body: "targetD v2"}}, nil, []string{"p-targetD-2"}); err != nil {
		t.Fatal(err)
	}

	// Modifier pins targetD@1#e (dstRev = 1), while caller queries targetD@2#e.
	doc(t, s, "modM", []string{"m"}, []Link{
		{Src: "m", Kind: Corrects, Dst: Anchor{Doc: "targetD", Revision: 1, EID: "e"}},
	})

	// Drift targetD@1's source while targetD@2 and modM@1 remain intact.
	drift(t, s, "targetD", b1)

	_, err := s.ReadPolarizedClosure(ctx, scope, []Anchor{{Doc: "targetD", Revision: 2, EID: "e"}}, DefaultBudgets())
	if r := withheldReasons(t, err); len(r) != 1 || r[0] != "targetD:"+ReasonDrift {
		t.Fatalf("ReadPolarizedClosure must fail closed on drifted pinned dstRev: got reasons=%v err=%v", r, err)
	}
}

func TestReadPolarizedClosureMissingEntryAtPinnedDstRev(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// targetE@1 has only entry "other" (healthy source), while targetE@2 introduces entry "e".
	doc(t, s, "targetE", []string{"other"}, nil)
	b2 := []byte(`{"session":"targetE-r2"}`)
	if err := s.PutSource(ctx, scope, "s-targetE-2", b2); err != nil {
		t.Fatal(err)
	}
	if err := s.PutProjection(ctx, scope, Projection{ID: "p-targetE-2", Source: "s-targetE-2", End: len(b2), Body: string(b2)}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "targetE", []Entry{{EID: "other", Body: "other v2"}, {EID: "e", Body: "e v2"}}, nil, []string{"p-targetE-2"}); err != nil {
		t.Fatal(err)
	}

	// Head modifier mistakenly pins targetE@1#e (revision 1 exists and is provenance-healthy, but eid "e" did not exist in rev 1!).
	doc(t, s, "modMissing", []string{"m"}, []Link{
		{Src: "m", Kind: Corrects, Dst: Anchor{Doc: "targetE", Revision: 1, EID: "e"}},
	})

	_, err := s.ReadPolarizedClosure(ctx, scope, []Anchor{{Doc: "targetE", Revision: 2, EID: "e"}}, DefaultBudgets())
	if r := withheldReasons(t, err); len(r) != 1 || r[0] != "targetE:"+ReasonMissing {
		t.Fatalf("ReadPolarizedClosure must fail closed when pinned dstRev lacks eid: got reasons=%v err=%v", r, err)
	}
}

func TestReadClosureFrontierYShapedCycleAndCrossDocChain(t *testing.T) {
	ctx := context.Background()
	s := newStore(t)

	// (a) Y-shaped cycle: ySeed@1 is superseded by BOTH healthy terminal yTerm@1 AND cycle yCycB@1 <-> yCycC@1.
	doc(t, s, "ySeed", []string{"s"}, nil)
	doc(t, s, "yTerm", []string{"d"}, []Link{
		{Src: "d", Kind: Supersedes, Dst: at("ySeed", "s")},
	})
	for _, name := range []string{"yCycB", "yCycC"} {
		body := []byte(`{"session":"` + name + `"}`)
		if err := s.PutSource(ctx, scope, "s-"+name, body); err != nil {
			t.Fatal(err)
		}
		if err := s.PutProjection(ctx, scope, Projection{ID: "p-" + name, Source: "s-" + name, End: len(body), Body: string(body)}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.Commit(ctx, scope, "yCycB", []Entry{{EID: "b", Body: "B"}}, []Link{
		{Src: "b", Kind: Supersedes, Dst: at("ySeed", "s")},
		{Src: "b", Kind: Supersedes, Dst: at("yCycC", "c")},
	}, []string{"p-yCycB"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "yCycC", []Entry{{EID: "c", Body: "C"}}, []Link{
		{Src: "c", Kind: Supersedes, Dst: at("yCycB", "b")},
	}, []string{"p-yCycC"}); err != nil {
		t.Fatal(err)
	}
	c, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("ySeed", "s")}, DefaultBudgets())
	if !errors.Is(err, ErrSupersedesCycle) {
		t.Fatalf("Y-shaped supersedes cycle must fail closed with ErrSupersedesCycle, got closure=%+v err=%v", c, err)
	}
	if len(c.Nodes) != 0 || len(c.Edges) != 0 {
		t.Fatalf("failed Y-shaped ReadClosureFrontier returned non-empty closure: %+v", c)
	}

	// (b) Cross-doc -> same-doc non-head chain:
	// docA@2 (non-head, because docA@3 removes supersedes) supersedes docA@1;
	// docB@1 (head(docB)=1, active) supersedes docA@2.
	// docA@2 CAN reach active head docB@1, so ReadClosureFrontier(docA@1) must resolve to [docB@1].
	doc(t, s, "chainA", []string{"a"}, nil)
	if _, err := s.Commit(ctx, scope, "chainA", []Entry{{EID: "a", Body: "chainA v2 supersedes v1"}}, []Link{
		{Src: "a", Kind: Supersedes, Dst: at("chainA", "a")},
	}, []string{"p-chainA-0"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Commit(ctx, scope, "chainA", []Entry{{EID: "a", Body: "chainA v3 without supersedes"}}, nil, []string{"p-chainA-0"}); err != nil {
		t.Fatal(err)
	}
	doc(t, s, "chainB", []string{"b"}, []Link{
		{Src: "b", Kind: Supersedes, Dst: Anchor{Doc: "chainA", Revision: 2, EID: "a"}},
	})
	fc, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("chainA", "a")}, DefaultBudgets())
	if err != nil {
		t.Fatalf("cross-doc -> same-doc non-head chain failed: %v", err)
	}
	if len(fc.Nodes) != 1 || fc.Nodes[0].Anchor != at("chainB", "b") {
		t.Fatalf("cross-doc -> same-doc non-head chain nodes = %+v, want [chainB@1#b]", fc.Nodes)
	}

	// (c) Genuine non-supersedes self-loop (e.Src == e.Dst) is preserved in stageFrontier.
	doc(t, s, "genuineSelf", []string{"x"}, []Link{
		{Src: "x", Kind: Corrects, Dst: at("genuineSelf", "x")},
	})
	sc, err := s.ReadClosureFrontier(ctx, scope, []Anchor{at("genuineSelf", "x")}, DefaultBudgets())
	if err != nil {
		t.Fatalf("genuine self-loop failed: %v", err)
	}
	wantEdge := Edge{Kind: Corrects, Src: at("genuineSelf", "x"), Dst: at("genuineSelf", "x")}
	if len(sc.Edges) != 1 || sc.Edges[0] != wantEdge {
		t.Fatalf("genuine self-loop edges = %+v, want [%+v]", sc.Edges, wantEdge)
	}

	// Empty scope fails closed on CommitEntries.
	if _, err := s.CommitEntries(ctx, "", "d", []EntrySpec{{EID: "e", Body: "b", Manifest: []string{"p"}}}, nil); !errors.Is(err, ErrScope) {
		t.Fatalf("CommitEntries empty scope err = %v, want ErrScope", err)
	}
}
