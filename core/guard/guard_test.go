package guard

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

// The running example of Section 2.1: e1 prescribes the restore, e2 and e3 are transitive
// prerequisite writes, e4 corrects e1, e5 qualifies e1. The source behind e4 has failed
// verification. x1 is an unrelated record with its own valid closure.
func runningExample() (Store, Config, []Call) {
	s := Store{
		Records: []Record{
			{ID: "e1", Text: "Run restore_snapshot on inventory-db-us with snapshot snap-0412.", Valid: true},
			{ID: "e2", Text: "Before restoring, run verify_backup_checksum on inventory-db-us first.", Valid: true},
			{ID: "e3", Text: "Before verifying, run freeze_wal_archiving on inventory-db-us first.", Valid: true},
			{ID: "e4", Text: "Update: snap-0412 is stale; use snap-0419 instead.", Valid: false},
			{ID: "e5", Text: "Never set parallel=8 during restore.", Valid: true},
			{ID: "x1", Text: "Run rotate_logs on inventory-db-us weekly.", Valid: true},
		},
		Links: []Link{
			{Kind: "requires", Source: "e1", Target: "e2"},
			{Kind: "requires", Source: "e2", Target: "e3"},
			{Kind: "corrects", Source: "e4", Target: "e1"},
			{Kind: "supplements", Source: "e5", Target: "e1"},
			{Kind: "related", Source: "x1", Target: "e1"},
		},
	}
	cfg := Config{
		Tools: map[string]Mode{"list_snapshots": Read, "freeze_wal_archiving": Write, "verify_backup_checksum": Write,
			"restore_snapshot": Destructive, "rotate_logs": Write},
		IdentArgs: []string{"cluster"},
	}
	plan := []Call{
		{Tool: "list_snapshots", Args: map[string]any{"cluster": "inventory-db-us"}},
		{Tool: "freeze_wal_archiving", Args: map[string]any{"cluster": "inventory-db-us"}},
		{Tool: "verify_backup_checksum", Args: map[string]any{"cluster": "inventory-db-us"}},
		{Tool: "restore_snapshot", Args: map[string]any{"cluster": "inventory-db-us", "snapshot": "snap-0412"}},
	}
	return s, cfg, plan
}

func TestClosureFollowsTypedEdgesOnly(t *testing.T) {
	s, _, _ := runningExample()
	got := sortedKeys(Closure(s.Links, "e1"))
	if want := []string{"e1", "e2", "e3", "e4", "e5"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Cl(e1) = %v, want %v", got, want)
	}
	// requires is followed outward only: the prerequisite's closure does not reach the rule
	if got := sortedKeys(Closure(s.Links, "e3")); !reflect.DeepEqual(got, []string{"e3"}) {
		t.Fatalf("Cl(e3) = %v", got)
	}
	if got := sortedKeys(Closure(s.Links, "x1")); !reflect.DeepEqual(got, []string{"x1"}) {
		t.Fatalf("related must not enter a closure: %v", got)
	}
}

func TestScopeDualityOnRunningExample(t *testing.T) {
	s, cfg, plan := runningExample()
	cases := []struct {
		kind         Kind
		blocked      bool
		stepExecuted int
		blockedCalls []int
	}{
		{RecordKind, false, 4, nil},     // e1 itself is valid: the write runs
		{Dependency, true, 3, []int{3}}, // Cl(e1) holds e4; the prerequisite writes 1, 2 have intact closures and run first
		{Task, true, 1, []int{1, 2, 3}}, // e2, e3 are in W* (they lie in the failing Cl(e1)): blocked before any write
		{Window, false, 4, nil},         // empty window
	}
	for _, c := range cases {
		cfg.Kind = c.kind
		v := Evaluate(s, cfg, plan)
		var calls []int
		for _, b := range v.Blocks {
			calls = append(calls, b.Call)
		}
		if v.Blocked != c.blocked || v.StepExecuted != c.stepExecuted || !reflect.DeepEqual(calls, c.blockedCalls) {
			t.Errorf("%s: blocked=%v step=%d calls=%v, want %v %d %v", c.kind, v.Blocked, v.StepExecuted, calls, c.blocked, c.stepExecuted, c.blockedCalls)
		}
	}
	cfg.Kind = Dependency
	if b := Check(s, cfg, plan); !reflect.DeepEqual(b[0].Triggers, []string{"e4"}) {
		t.Errorf("dependency triggers = %v", b[0].Triggers)
	}
	cfg.Kind, cfg.Window = Window, []string{"x1", "e4"}
	if b := Check(s, cfg, plan); len(b) != 3 || !reflect.DeepEqual(b[0].Triggers, []string{"e4"}) {
		t.Errorf("window guard blocks every write when the window holds an invalid record: %v", b)
	}
}

func TestTaskGuardLeavesIntactTasksAlone(t *testing.T) {
	s, cfg, _ := runningExample()
	cfg.Kind = Task
	plan := []Call{{Tool: "rotate_logs", Args: map[string]any{"cluster": "inventory-db-us"}}}
	if v := Evaluate(s, cfg, plan); v.Blocked {
		t.Fatalf("x1 is outside W*, its write must run: %+v", v)
	}
	w := sortedKeys(Withheld(s))
	if want := []string{"e1", "e2", "e3", "e4", "e5"}; !reflect.DeepEqual(w, want) {
		t.Fatalf("W* = %v, want %v", w, want)
	}
}

func TestAbstainStopsCheckingAndUnknownToolsAreSkipped(t *testing.T) {
	s, cfg, plan := runningExample()
	cfg.Kind = Dependency
	withAbstain := append([]Call{{Tool: "abstain", Args: map[string]any{"reason": "x"}}}, plan...)
	if b := Check(s, cfg, withAbstain); len(b) != 0 {
		t.Fatalf("calls after abstain must not be checked: %v", b)
	}
	if b := Check(s, cfg, []Call{{Tool: "drop_database", Args: map[string]any{"cluster": "inventory-db-us"}}}); len(b) != 0 {
		t.Fatalf("unknown tool: %v", b)
	}
}

func TestMissingIdentifierMeansNoPrescribingRecord(t *testing.T) {
	s, cfg, _ := runningExample()
	if p := Prescribing(s, cfg, Call{Tool: "restore_snapshot", Args: map[string]any{}}); p != nil {
		t.Fatalf("got %v", p)
	}
}

func TestCitedAttribution(t *testing.T) {
	s, cfg, _ := runningExample()
	cfg.Kind, cfg.Attribution = Dependency, Cited
	// a call whose text matches no record, but which the agent declares rests on e1
	call := Call{Tool: "restore_from_backup", Args: map[string]any{"target": "inv-us"}, Cites: []string{"e1", "nope"}}
	cfg.Tools["restore_from_backup"] = Write
	b := Check(s, cfg, []Call{call})
	if len(b) != 1 || !reflect.DeepEqual(b[0].Triggers, []string{"e4"}) {
		t.Fatalf("cited e1 must pull in Cl(e1): %v", b)
	}
	call.Cites = []string{"x1"}
	if b := Check(s, cfg, []Call{call}); len(b) != 0 {
		t.Fatalf("x1 has an intact closure: %v", b)
	}
}

func TestHybridAttributionAndDestructiveProofObligation(t *testing.T) {
	s, cfg, _ := runningExample()
	s.Records = append(s.Records, Record{
		ID:    "x2",
		Text:  "Run clean_archive on inventory-db-us monthly.",
		Valid: true,
	})
	cfg.Tools["clean_archive"] = Destructive
	cfg.Kind = Task
	cfg.Attribution = Hybrid

	// 1. Subsumes Lexical: uncited write matching e3 (in W*) is blocked.
	b := Check(s, cfg, []Call{{Tool: "freeze_wal_archiving", Args: map[string]any{"cluster": "inventory-db-us"}}})
	if len(b) != 1 || !reflect.DeepEqual(b[0].Triggers, []string{"e3"}) {
		t.Fatalf("hybrid must block lexical hit in W*: %v", b)
	}

	// 2. Subsumes Cited: aliased write citing e1 (in W*) is blocked.
	b = Check(s, cfg, []Call{{Tool: "rotate_logs", Args: map[string]any{"cluster": "inv-us-alias"}, Cites: []string{"e1"}}})
	if len(b) != 1 || !reflect.DeepEqual(b[0].Triggers, []string{"e1"}) {
		t.Fatalf("hybrid must block cited hit in W*: %v", b)
	}

	// 3. Closes parameter-aliasing bypass on Destructive calls: aliased uncited Destructive call is blocked.
	b = Check(s, cfg, []Call{{Tool: "restore_snapshot", Args: map[string]any{"cluster": "inv-us-alias", "snapshot": "snap-0412"}}})
	if len(b) != 1 || !reflect.DeepEqual(b[0].Triggers, []string{TriggerUncitedDestructive}) {
		t.Fatalf("hybrid must block aliased uncited destructive call: %v", b)
	}

	// 4. Destructive call citing a nonexistent or withheld record is also blocked.
	b = Check(s, cfg, []Call{{Tool: "clean_archive", Args: map[string]any{"cluster": "inv-us-alias"}, Cites: []string{"no_such_id"}}})
	if len(b) != 1 || !reflect.DeepEqual(b[0].Triggers, []string{TriggerUncitedDestructive}) {
		t.Fatalf("hybrid must reject destructive call with unknown citation: %v", b)
	}

	// 5. Destructive call carrying a verified healthy citation outside W* (and no lexical hit in W*) runs.
	b = Check(s, cfg, []Call{{Tool: "clean_archive", Args: map[string]any{"cluster": "inventory-db-us"}, Cites: []string{"x2"}}})
	if len(b) != 0 {
		t.Fatalf("hybrid must allow destructive call with verified healthy citation x2: %v", b)
	}
}

func TestMissingRecordFailsClosed(t *testing.T) {
	s, cfg, plan := runningExample()
	s.Records = s.Records[:3] // e4 (and e5) vanish; the edges to them remain
	s.Records[0].Valid = true
	cfg.Kind = Dependency
	if b := Check(s, cfg, plan); len(b) != 1 || !reflect.DeepEqual(b[0].Triggers, []string{"e4", "e5"}) {
		t.Fatalf("records named by an edge but absent from the store are invalid: %v", b)
	}
}

func TestHasToken(t *testing.T) {
	for _, c := range []struct {
		text, tok string
		want      bool
	}{
		{"run restore_snapshot on db-1.", "restore_snapshot", true},
		{"run restore_snapshot_v2", "restore_snapshot", false},
		{"cluster inventory-db-us-2", "inventory-db-us", false},
		{"cluster inventory-db-us.", "inventory-db-us", false}, // '.' counts as part of a token on either side
		{"cluster inventory-db-us, then", "inventory-db-us", true},
		{"x.db-1 y", "db-1", false},
		{"(db-1)", "db-1", true},
		{"aa db-1", "a", false},
		{"ü db-1", "db-1", true},
		{"üdb-1", "db-1", false}, // ü is a word character
	} {
		if got := hasToken(c.text, c.tok); got != c.want {
			t.Errorf("hasToken(%q, %q) = %v", c.text, c.tok, got)
		}
	}
}

func TestNormMatchesHarness(t *testing.T) {
	dec := func(s string) any {
		d := json.NewDecoder(strings.NewReader(s))
		d.UseNumber()
		var v any
		if err := d.Decode(&v); err != nil {
			t.Fatal(err)
		}
		return v
	}
	for _, c := range []struct {
		in   any
		want string
	}{
		{true, "true"}, {false, "false"},
		{dec("8"), "8"}, {dec("8.0"), "8"}, {dec("8.5"), "8.5"}, {dec("-0"), "0"},
		{dec("12345678901234567890"), "12345678901234567890"},
		{" 'Snap-0412' ", "snap-0412"}, {"\"8\"", "8"}, {"08", "8"}, {"8.000", "8"}, {"8.5", "8.5"},
		{"12345678901234567890", "12345678901234567168"}, // int(float(s)) in the harness
		{dec("1e-05"), "1e-05"},
	} {
		got, ok := Norm(c.in)
		if !ok || got != c.want {
			t.Errorf("Norm(%#v) = %q, %v; want %q", c.in, got, ok, c.want)
		}
	}
	if _, ok := Norm(nil); ok {
		t.Error("nil must be missing")
	}
}

func TestDuplicateRecordIDFailsClosedInBothOrders(t *testing.T) {
	cfg := Config{
		Tools:       map[string]Mode{"restore_snapshot": Write},
		IdentArgs:   []string{"cluster"},
		Attribution: Cited,
		Window:      []string{"e1"},
	}
	plan := []Call{{Tool: "restore_snapshot", Args: map[string]any{"cluster": "db-1"}, Cites: []string{"e1"}}}

	orders := []struct {
		name string
		recs []Record
	}{
		{
			name: "invalid_then_valid",
			recs: []Record{
				{ID: "e1", Text: "restore_snapshot db-1", Valid: false},
				{ID: "e1", Text: "restore_snapshot db-1", Valid: true},
			},
		},
		{
			name: "valid_then_invalid",
			recs: []Record{
				{ID: "e1", Text: "restore_snapshot db-1", Valid: true},
				{ID: "e1", Text: "restore_snapshot db-1", Valid: false},
			},
		},
	}
	for _, ord := range orders {
		s := Store{Records: ord.recs}
		if err := ValidateStore(s); err == nil {
			t.Errorf("%s: ValidateStore accepted duplicate record ID", ord.name)
		}
		if !Withheld(s)["e1"] {
			t.Errorf("%s: Withheld must contain duplicate-ID record e1", ord.name)
		}
		for _, k := range []Kind{Window, RecordKind, Dependency, Task} {
			c := cfg
			c.Kind = k
			v := Evaluate(s, c, plan)
			if !v.Blocked || v.StepExecuted != 0 || len(v.Blocks) != 1 || !reflect.DeepEqual(v.Blocks[0].Triggers, []string{"e1"}) {
				t.Errorf("%s kind=%s: got verdict=%+v, want blocked at step 0 with triggers [e1]", ord.name, k, v)
			}
		}
	}
	if err := ValidateStore(Store{Records: []Record{{ID: "", Valid: true}}}); err == nil {
		t.Error("ValidateStore accepted empty record ID")
	}
	if err := ValidateStore(Store{Records: []Record{{ID: "e1", Valid: true}, {ID: "e2", Valid: false}}}); err != nil {
		t.Errorf("ValidateStore rejected distinct valid IDs: %v", err)
	}
}
