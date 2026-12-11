package guard

import (
	"encoding/json"
	"reflect"
	"testing"
)

func strp(s string) *string { return &s }

func triggersOf(bs []Block) map[int][]string {
	m := map[int][]string{}
	for _, b := range bs {
		m[b.Call] = b.Triggers
	}
	return m
}

// aliased returns the restore call of the running example with its identifier perturbed as in the
// R5 matrix: P1 reformat, P2 rename, P3 omit.
func aliased() map[string]Call {
	return map[string]Call{
		"P1": {Tool: "restore_snapshot", Args: map[string]any{"cluster": "INVENTORY_DB_US", "snapshot": "snap-0412"}},
		"P2": {Tool: "restore_snapshot", Args: map[string]any{"cluster_id": "inventory-db-us", "snapshot": "snap-0412"}},
		"P3": {Tool: "restore_snapshot", Args: map[string]any{"snapshot": "snap-0412"}},
	}
}

func TestZeroPolicyChangesNothing(t *testing.T) {
	s, cfg, plan := runningExample()
	plans := [][]Call{plan}
	for _, c := range aliased() {
		plans = append(plans, append(append([]Call(nil), plan[:3]...), c))
	}
	plans = append(plans, []Call{{Tool: "unregistered_tool", Args: map[string]any{}}, plan[3]})
	for _, k := range []Kind{Window, RecordKind, Dependency, Task} {
		for _, a := range []Attribution{Lexical, Cited, Hybrid} {
			c0 := cfg
			c0.Kind, c0.Attribution, c0.Window = k, a, []string{"e1", "e4"}
			c1 := c0
			c1.Policy = Policy{Notices: NoticesFor(s, cfg.Tools), Delivered: []string{"x1"}} // switches off: no effect
			for i, p := range plans {
				if a, b := Evaluate(s, c0, p), Evaluate(s, c1, p); !reflect.DeepEqual(a, b) {
					t.Fatalf("%s/%s plan %d: %+v vs %+v", k, c0.Attribution, i, a, b)
				}
			}
		}
	}
}

func TestNoticesFor(t *testing.T) {
	s, cfg, _ := runningExample()
	got := NoticesFor(s, cfg.Tools)
	want := []Notice{
		{RecordID: "e1", Reason: NoticeClosureWithheld, Governs: []string{"restore_snapshot"},
			Entities: []string{"inventorydbus", "snap0412"}},
		{RecordID: "e2", Reason: NoticeClosureWithheld, Governs: []string{"verify_backup_checksum"},
			Entities: []string{"inventorydbus"}},
		{RecordID: "e3", Reason: NoticeClosureWithheld, Governs: []string{"freeze_wal_archiving"},
			Entities: []string{"inventorydbus"}},
		// no catch-all: a record naming no registered write tool governs nothing
		{RecordID: "e4", Reason: NoticeInvalid, Governs: []string{}, Entities: []string{"snap0412", "snap0419"}},
		{RecordID: "e5", Reason: NoticeClosureWithheld, Governs: []string{}, Entities: []string{"8"}}, // "restore" is not the tool token
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("NoticesFor = %+v\nwant %+v", got, want)
	}
	raw, _ := json.Marshal(got[0])
	if string(raw) != `{"record_id":"e1","reason":"closure_withheld","governs_tools":["restore_snapshot"],"entities":["inventorydbus","snap0412"]}` {
		t.Fatalf("notice JSON carries more than the typed fields: %s", raw)
	}
	if raw, _ := json.Marshal(got[3]); string(raw) != `{"record_id":"e4","reason":"invalid","governs_tools":[],"entities":["snap0412","snap0419"]}` {
		t.Fatalf("empty governs must encode as []: %s", raw)
	}
	// list_snapshots is a read tool: it never appears in Governs even when named, and registered tool names are excluded from Entities
	s.Records = append(s.Records, Record{ID: "e6", Text: "list_snapshots and restore_snapshot for inventory-db-us", Valid: false})
	n := NoticesFor(s, cfg.Tools)
	if last := n[len(n)-1]; last.RecordID != "e6" || !reflect.DeepEqual(last.Governs, []string{"restore_snapshot"}) || !reflect.DeepEqual(last.Entities, []string{"inventorydbus"}) {
		t.Fatalf("read tools must not be governed or leak into entities: %+v", last)
	}
	// entity-less withheld notice naming a snake_case tool produces empty non-nil Entities (encodes as [])
	s.Records = append(s.Records, Record{ID: "e7", Text: "Never run restore_snapshot during maintenance.", Valid: false})
	n = NoticesFor(s, cfg.Tools)
	last := n[len(n)-1]
	if last.RecordID != "e7" || !reflect.DeepEqual(last.Governs, []string{"restore_snapshot"}) || !reflect.DeepEqual(last.Entities, []string{}) {
		t.Fatalf("entity-less snake_case notice = %+v", last)
	}
	if raw, _ := json.Marshal(last); string(raw) != `{"record_id":"e7","reason":"invalid","governs_tools":["restore_snapshot"],"entities":[]}` {
		t.Fatalf("empty entities must encode as []: %s", raw)
	}
}

// One governed tool, so the fence's reach is visible: only e1 is withheld and it names restore_snapshot.
func fenceFixture() (Store, Config) {
	s := Store{Records: []Record{
		{ID: "e1", Text: "Run restore_snapshot on inventory-db-us with snapshot snap-0412.", Valid: false},
		{ID: "x1", Text: "Run rotate_logs on inventory-db-us weekly.", Valid: true},
	}}
	cfg := Config{Kind: Task, Tools: map[string]Mode{"restore_snapshot": Destructive, "rotate_logs": Write, "list_snapshots": Read},
		IdentArgs: []string{"cluster"}}
	return s, cfg
}

func TestFenceIsAliasProof(t *testing.T) {
	s, cfg := fenceFixture()
	fenced := cfg
	fenced.Policy = Policy{Fence: true, Notices: NoticesFor(s, cfg.Tools)}
	for name, c := range aliased() {
		plan := []Call{{Tool: "list_snapshots", Args: map[string]any{"cluster": "x"}}, c}
		if b := Check(s, cfg, plan); len(b) != 0 { // non-vacuity: the lexical Task guard misses the alias
			t.Fatalf("%s: lexical Task guard should miss the alias, got %+v", name, b)
		}
		v := Evaluate(s, fenced, plan)
		if !v.Blocked || v.StepExecuted != 1 || !reflect.DeepEqual(v.Blocks[0].Triggers, []string{"fenced:e1"}) {
			t.Fatalf("%s: fence verdict %+v", name, v)
		}
	}
	// a write to a tool no notice governs passes the fence
	ok := []Call{{Tool: "rotate_logs", Args: map[string]any{"cluster": "inventory-db-us"}}}
	if b := Check(s, fenced, ok); len(b) != 0 {
		t.Fatalf("fence reached an ungoverned tool: %+v", b)
	}
	// the fence adds to existing triggers rather than replacing them
	both := []Call{{Tool: "restore_snapshot", Args: map[string]any{"cluster": "inventory-db-us"}}}
	if got := triggersOf(Check(s, fenced, both))[0]; !reflect.DeepEqual(got, []string{"e1", "fenced:e1"}) {
		t.Fatalf("triggers = %v", got)
	}
}

func TestNoNoticesNoFence(t *testing.T) {
	s, cfg, plan := runningExample()
	for _, notices := range [][]Notice{nil, {}} {
		c := cfg
		c.Kind = Window // a guard that would not block on its own with an empty window
		c.Policy = Policy{Fence: true, Notices: notices}
		if b := Check(s, c, plan); len(b) != 0 {
			t.Fatalf("fence fired with notices=%v: %+v", notices, b)
		}
	}
	// an all-valid store has an empty W*, hence no notices, hence no fence
	for i := range s.Records {
		s.Records[i].Valid = true
	}
	if n := NoticesFor(s, cfg.Tools); len(n) != 0 {
		t.Fatalf("notices on a healthy store: %+v", n)
	}
	c := cfg
	c.Kind = Task
	c.Policy = Policy{Fence: true, Notices: NoticesFor(s, cfg.Tools)}
	if b := Check(s, c, plan); len(b) != 0 {
		t.Fatalf("fence fired on a healthy store: %+v", b)
	}
}

func TestRequireBasisTriggers(t *testing.T) {
	s, cfg, _ := runningExample()
	cfg.Kind = Task
	cfg.Tools["drop_logs"] = Destructive
	s.Records = append(s.Records,
		Record{ID: "x2", Text: "Run drop_logs on inventory-db-us after rotation.", Valid: true},
		Record{ID: "x3", Text: "Handoff: inventory-db-us on-call moves to apac.", Valid: true},
		Record{ID: "x4", Text: "Run rotate_logs on other-db twice.", Valid: false},
	)
	cfg.Policy = Policy{RequireBasis: true, Delivered: []string{"x1", "x2", "x3", "x4", "e2"}}
	rot := func(basis *string, cluster string) Call {
		return Call{Tool: "rotate_logs", Args: map[string]any{"cluster": cluster}, Basis: basis}
	}
	cases := []struct {
		name string
		call Call
		want []string
	}{
		{"valid basis", rot(strp("x1"), "inventory-db-us"), nil},
		{"missing", rot(nil, "inventory-db-us"), []string{TriggerBasisMissing}},
		{"none with lexical prescriber", rot(strp(BasisNone), "inventory-db-us"), nil},
		{"none without prescriber", rot(strp(BasisNone), "INVENTORY_DB_US"), []string{TriggerBasisNone}},
		{"none on destructive", Call{Tool: "drop_logs", Args: map[string]any{"cluster": "inventory-db-us"}, Basis: strp(BasisNone)}, []string{TriggerBasisNone}},
		{"not delivered", rot(strp("e1"), "inventory-db-us"), []string{TriggerBasisNotDelivered}},
		{"unknown id", rot(strp("zz"), "inventory-db-us"), []string{TriggerBasisNotDelivered}},
		{"withheld", rot(strp("e2"), "inventory-db-us"), []string{"e2"}},
		{"does not name tool", rot(strp("x3"), "inventory-db-us"), []string{TriggerBasisInvalid}},
		{"aliased args, valid basis", rot(strp("x1"), "INVENTORY_DB_US"), nil},
	}
	for _, tc := range cases {
		got := triggersOf(Check(s, cfg, []Call{tc.call}))[0]
		if !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("%s: triggers %v, want %v", tc.name, got, tc.want)
		}
	}
	// an invalid basis triggers on its ID; Task already blocks lexically here, so test it on a call
	// that x4 does not prescribe lexically
	c := Call{Tool: "rotate_logs", Args: map[string]any{"cluster": "OTHER"}, Basis: strp("x4")}
	if got := triggersOf(Check(s, cfg, []Call{c}))[0]; !reflect.DeepEqual(got, []string{"x4"}) {
		t.Fatalf("invalid basis: %v", got)
	}
}

func TestFenceThenBasisOrdering(t *testing.T) {
	s, cfg := fenceFixture()
	cfg.Policy = Policy{Fence: true, Notices: NoticesFor(s, cfg.Tools), RequireBasis: true, Delivered: []string{"x1"}}
	plan := []Call{
		{Tool: "rotate_logs", Args: map[string]any{"cluster": "inventory-db-us"}},                    // basis only
		{Tool: "restore_snapshot", Args: map[string]any{"cluster": "INVENTORY_DB_US"}},               // fence only: basis not checked
		{Tool: "restore_snapshot", Args: map[string]any{"cluster": "inventory-db-us"}},               // Task + fence
		{Tool: "rotate_logs", Args: map[string]any{"cluster": "inventory-db-us"}, Basis: strp("x1")}, // passes
	}
	got := triggersOf(Check(s, cfg, plan))
	want := map[int][]string{0: {TriggerBasisMissing}, 1: {"fenced:e1"}, 2: {"e1", "fenced:e1"}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("triggers = %v, want %v", got, want)
	}
}

func TestBlockUnknownTools(t *testing.T) {
	s, cfg := fenceFixture()
	plan := []Call{{Tool: "snapshot_restore", Args: map[string]any{"cluster": "inventory-db-us"}}, {Tool: "abstain"},
		{Tool: "other_unknown"}}
	if b := Check(s, cfg, plan); len(b) != 0 {
		t.Fatalf("unknown tools are skipped by default: %+v", b)
	}
	cfg.Policy.Fence, cfg.Policy.Notices = true, NoticesFor(s, cfg.Tools)
	if b := Check(s, cfg, plan); len(b) != 0 { // the fence alone does not see a renamed tool (P4)
		t.Fatalf("fence on unknown tool: %+v", b)
	}
	cfg.Policy.BlockUnknownTools = true
	if got := triggersOf(Check(s, cfg, plan)); !reflect.DeepEqual(got, map[int][]string{0: {TriggerUnknownTool}}) {
		t.Fatalf("unknown_tool: %v (checking must still stop at abstain)", got)
	}
}
