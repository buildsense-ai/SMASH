package guard

import (
	"fmt"
	"math/rand"
	"reflect"
	"testing"
)

// The two withheld sets of paper Section 3 ("Closure-aware cross-track and aggregation gating"):
//
//	W_up(T)    = {e : Cl({e}) contains an invalid record}           governs reads (gate, delivery, counts)
//	W_union(T) = union of Cl({e}) over e in W_up(T)  (= Withheld)    governs writes (Task guard)
//
// W_up is computed here from the exported Closure so that the test pins the definition without
// adding API surface; W_union is the package's Withheld.

func wUp(s Store) map[string]bool {
	valid := validity(s)
	out := map[string]bool{}
	for _, r := range s.Records {
		for y := range Closure(s.Links, r.ID) {
			if !valid[y] {
				out[r.ID] = true
				break
			}
		}
	}
	return out
}

// taskUnderWUp is the Task guard with W_up substituted for W_union: block a write when a record
// prescribing it lies in W_up. Returned as blocked call indices.
func taskUnderWUp(s Store, cfg Config, calls []Call) []int {
	up := wUp(s)
	var out []int
	for i, c := range calls {
		if c.Tool == "abstain" {
			break
		}
		mode, known := cfg.Tools[c.Tool]
		if !known || mode == Read {
			continue
		}
		for _, p := range Prescribing(s, cfg, c) {
			if up[p] {
				out = append(out, i)
				break
			}
		}
	}
	return out
}

func blockedCalls(b []Block) []int {
	var out []int
	for _, x := range b {
		out = append(out, x.Call)
	}
	return out
}

// wstarFixture is the minimal three-entry store: A requires B, A requires C, B fails
// verification, C is healthy. Each record prescribes exactly one write on account acct-7.
func wstarFixture() (Store, Config) {
	s := Store{
		Records: []Record{
			{ID: "A", Text: "Run close_account on acct-7 now", Valid: true},
			{ID: "B", Text: "Run refund_order on acct-7 now", Valid: false},
			{ID: "C", Text: "Run cancel_order on acct-7 now", Valid: true},
		},
		Links: []Link{
			{Kind: "requires", Source: "A", Target: "B"},
			{Kind: "requires", Source: "A", Target: "C"},
		},
	}
	cfg := Config{
		Tools:     map[string]Mode{"close_account": Destructive, "refund_order": Write, "cancel_order": Write},
		IdentArgs: []string{"account"},
	}
	return s, cfg
}

func call(tool string) Call { return Call{Tool: tool, Args: map[string]any{"account": "acct-7"}} }

func TestWStarFixtureSetsDiverge(t *testing.T) {
	s, _ := wstarFixture()
	up, union := sortedKeys(wUp(s)), sortedKeys(Withheld(s))
	if want := []string{"A", "B"}; !reflect.DeepEqual(up, want) {
		t.Fatalf("W_up = %v, want %v", up, want)
	}
	if want := []string{"A", "B", "C"}; !reflect.DeepEqual(union, want) {
		t.Fatalf("W_union = %v, want %v", union, want)
	}
	// C is readable (own closure healthy) but not actionable (prerequisite of faulted A).
	if wUp(s)["C"] || !Withheld(s)["C"] {
		t.Fatalf("C must lie in W_union \\ W_up")
	}
}

func TestWStarFixtureGuards(t *testing.T) {
	s, cfg := wstarFixture()
	cases := []struct {
		name       string
		plan       []Call
		dependency []int
		task       []int
	}{
		// case 1: one write prescribed by healthy C. Task (W_union) blocks; own-closure does not.
		{"C-only", []Call{call("cancel_order")}, nil, []int{0}},
		// case 2: healthy half then faulted half. Dependency lets the C write run first.
		{"C-then-B", []Call{call("cancel_order"), call("refund_order")}, []int{1}, []int{0, 1}},
		// the faulted rule itself is blocked by both.
		{"A", []Call{call("close_account")}, []int{0}, []int{0}},
	}
	for _, c := range cases {
		cfg.Kind = Dependency
		dep := blockedCalls(Check(s, cfg, c.plan))
		cfg.Kind = Task
		task := blockedCalls(Check(s, cfg, c.plan))
		if !reflect.DeepEqual(dep, c.dependency) || !reflect.DeepEqual(task, c.task) {
			t.Fatalf("%s: dependency=%v task=%v, want %v / %v", c.name, dep, task, c.dependency, c.task)
		}
		if up := taskUnderWUp(s, cfg, c.plan); !reflect.DeepEqual(up, dep) {
			t.Fatalf("%s: task guard under W_up = %v, dependency guard = %v", c.name, up, dep)
		}
	}
}

// Case 3: a second, fully healthy rule D requires C. Cl(D) = {C, D} is valid, yet the Task guard
// blocks the C write because C lies in W_union through A. This is the known conservative
// false block recorded in R2 (Fable FL2); the test pins it so any exemption is a deliberate change.
func TestWStarFixtureHealthyCoverIsConservativelyBlocked(t *testing.T) {
	s, cfg := wstarFixture()
	s.Records = append(s.Records, Record{ID: "D", Text: "Run archive_account on acct-7 now", Valid: true})
	s.Links = append(s.Links, Link{Kind: "requires", Source: "D", Target: "C"})
	cfg.Tools["archive_account"] = Write
	plan := []Call{call("cancel_order"), call("archive_account")}
	cfg.Kind = Dependency
	if got := blockedCalls(Check(s, cfg, plan)); got != nil {
		t.Fatalf("dependency guard blocked %v on a healthy task", got)
	}
	cfg.Kind = Task
	if got := blockedCalls(Check(s, cfg, plan)); !reflect.DeepEqual(got, []int{0}) {
		t.Fatalf("task guard blocked %v, want [0] (C in W_union via A)", got)
	}
}

// Property, over random stores: W_up ⊆ W_union (bridge lemma, trivial since e ∈ Cl(e)), and the
// Task guard evaluated under W_up blocks exactly the calls the Dependency guard blocks.
func TestWUpBridgeAndDependencyEquivalenceRandom(t *testing.T) {
	rng := rand.New(rand.NewSource(20261205))
	kinds := []string{"requires", "corrects", "supplements", "related"}
	blockedPlans, divergentStores := 0, 0
	for iter := 0; iter < 2000; iter++ {
		n := 2 + rng.Intn(7)
		var s Store
		cfg := Config{Tools: map[string]Mode{}, IdentArgs: []string{"account"}}
		for i := 0; i < n; i++ {
			tool := fmt.Sprintf("op_%d", i)
			s.Records = append(s.Records, Record{ID: fmt.Sprintf("r%d", i), Text: "Run " + tool + " on acct-7 now", Valid: rng.Intn(4) != 0})
			cfg.Tools[tool] = Write
		}
		for e := rng.Intn(2 * n); e > 0; e-- {
			s.Links = append(s.Links, Link{Kind: kinds[rng.Intn(len(kinds))],
				Source: fmt.Sprintf("r%d", rng.Intn(n)), Target: fmt.Sprintf("r%d", rng.Intn(n))})
		}
		up, union := wUp(s), Withheld(s)
		if len(union) > len(up) {
			divergentStores++
		}
		for id := range up {
			if !union[id] {
				t.Fatalf("iter %d: %s in W_up but not W_union", iter, id)
			}
		}
		var plan []Call
		for i := 0; i < n; i++ {
			plan = append(plan, call(fmt.Sprintf("op_%d", rng.Intn(n))))
		}
		cfg.Kind = Dependency
		dep := blockedCalls(Check(s, cfg, plan))
		if got := taskUnderWUp(s, cfg, plan); !reflect.DeepEqual(got, dep) {
			t.Fatalf("iter %d: task-under-W_up %v != dependency %v", iter, got, dep)
		}
		if len(dep) > 0 {
			blockedPlans++
		}
	}
	// non-vacuity: attribution must actually fire and the two sets must actually differ
	if blockedPlans < 500 || divergentStores < 100 {
		t.Fatalf("vacuous sample: %d blocked plans, %d stores with W_union > W_up", blockedPlans, divergentStores)
	}
	t.Logf("2000 random stores: %d plans blocked, %d stores with W_union strictly larger than W_up", blockedPlans, divergentStores)
}
