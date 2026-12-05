package knowledge

import (
	"reflect"
	"testing"
)

func sr(id string, rank int, st SeedStatus, fits bool) SeedReceipt {
	return SeedReceipt{ID: id, Rank: rank, Status: st, FitsAlone: fits}
}

func TestClassifyClosureReceiptOutcomes(t *testing.T) {
	cases := []struct {
		name  string
		seeds []SeedReceipt
		want  ReceiptOutcome
	}{
		{"no seeds", nil, ReceiptEmpty},
		{"only unknown and stage errors", []SeedReceipt{sr("a", 1, SeedUnknown, false), sr("b", 2, SeedStageError, false)}, ReceiptEmpty},
		{"all withheld", []SeedReceipt{sr("a", 1, SeedWithheld, true), sr("b", 2, SeedUnknown, false)}, ReceiptAllWithheld},
		{"rank-1 over budget alone", []SeedReceipt{sr("a", 1, SeedDroppedBudget, false), sr("b", 2, SeedAdmitted, true)}, ReceiptBudgetExceeded},
		{"rank-1 dropped but fits alone", []SeedReceipt{sr("a", 1, SeedDroppedBudget, true), sr("b", 2, SeedAdmitted, true)}, ReceiptPartialBudget},
		{"rank-1 withheld, rank-2 over budget", []SeedReceipt{sr("a", 1, SeedWithheld, true), sr("b", 2, SeedDroppedBudget, false), sr("c", 3, SeedAdmitted, true)}, ReceiptBudgetExceeded},
		{"later seed dropped", []SeedReceipt{sr("a", 1, SeedAdmitted, true), sr("b", 2, SeedDroppedBudget, false)}, ReceiptPartialBudget},
		{"only a withheld besides admitted", []SeedReceipt{sr("a", 1, SeedAdmitted, true), sr("b", 2, SeedWithheld, true)}, ReceiptPartialWithheld},
		{"dropped beats withheld", []SeedReceipt{sr("a", 1, SeedAdmitted, true), sr("b", 2, SeedWithheld, true), sr("c", 3, SeedDroppedBudget, true)}, ReceiptPartialBudget},
		{"all admitted", []SeedReceipt{sr("a", 1, SeedAdmitted, true), sr("b", 2, SeedAdmitted, true)}, ReceiptDelivered},
		{"single over-budget seed, nothing delivered", []SeedReceipt{sr("a", 1, SeedDroppedBudget, false)}, ReceiptBudgetExceeded},
		{"rank order, not slice order", []SeedReceipt{sr("b", 2, SeedAdmitted, true), sr("a", 1, SeedDroppedBudget, false)}, ReceiptBudgetExceeded},
	}
	for _, c := range cases {
		if got := ClassifyClosureReceipt(c.seeds); got != c.want {
			t.Errorf("%s: got %s, want %s", c.name, got, c.want)
		}
	}
}

func TestFinalizeClosureReceipt(t *testing.T) {
	r := ClosureReceipt{Policy: ClosurePolicyGreedySkip, BudgetBytes: 100, Seeds: []SeedReceipt{
		sr("s7", 7, SeedDroppedBudget, true),
		sr("s1", 1, SeedDroppedBudget, false),
		sr("s2", 2, SeedAdmitted, true),
		sr("s5", 5, SeedDroppedBudget, true),
		sr("s6", 6, SeedWithheld, true),
	}}
	FinalizeClosureReceipt(&r)
	if r.Version != ClosureReceiptVersion || r.Outcome != ReceiptBudgetExceeded {
		t.Fatalf("version/outcome = %q/%q", r.Version, r.Outcome)
	}
	if want := []string{"s1", "s5", "s7"}; !reflect.DeepEqual(r.DroppedSeeds, want) {
		t.Fatalf("DroppedSeeds = %v, want %v", r.DroppedSeeds, want)
	}
	if r.Top5Dropped != 2 {
		t.Fatalf("Top5Dropped = %d, want 2", r.Top5Dropped)
	}
	var empty ClosureReceipt
	FinalizeClosureReceipt(&empty)
	if empty.Outcome != ReceiptEmpty || empty.DroppedSeeds == nil || empty.Seeds == nil {
		t.Fatalf("empty receipt must serialise with [] slices: %+v", empty)
	}
}

func TestFitsBudgetCountsTrailingNewline(t *testing.T) {
	if !FitsBudget(99, 100) || FitsBudget(100, 100) {
		t.Fatal("FitsBudget must reserve one byte for the trailing newline")
	}
}
