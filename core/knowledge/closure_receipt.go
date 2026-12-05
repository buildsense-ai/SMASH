package knowledge

// ClosureReceipt is the typed account of one ranked-seed closure request: which seeds were
// delivered, which were withheld by a failed Visible_T proof, and which were skipped because their
// closure no longer fit the byte budget. It exists because a packer that skips seeds without saying
// so truncates at the seed level while every individual closure stays whole (Invariant 1 holds per
// closure, not per request). The types are pure data: no I/O, no budget policy. A producer fills
// Seeds and the byte/node counts; FinalizeClosureReceipt derives every other field.

// ClosureReceiptVersion names the receipt contract.
const ClosureReceiptVersion = "closure-receipt/1"

// ClosurePolicyGreedySkip is the archived packing behaviour: seeds are tried in rank order and a
// seed whose closure would push the union over budget is skipped whole.
const ClosurePolicyGreedySkip = "greedy_skip/1"

// ClosureReceiptTopK is the rank cut used for Top5Dropped.
const ClosureReceiptTopK = 5

type SeedStatus string

const (
	SeedAdmitted      SeedStatus = "admitted"
	SeedDroppedBudget SeedStatus = "dropped_budget"
	SeedWithheld      SeedStatus = "withheld"     // failed Visible_T proof
	SeedUnknown       SeedStatus = "unknown_seed" // id not in corpus
	SeedStageError    SeedStatus = "stage_error"  // staging failed even unbounded
)

type SeedReceipt struct {
	ID        string     `json:"id"`
	Rank      int        `json:"rank"` // 1-based, after de-duplication
	Status    SeedStatus `json:"status"`
	SoloBytes int        `json:"solo_bytes,omitempty"` // encoded Cl({seed}) with no budget
	SoloNodes int        `json:"solo_nodes,omitempty"`
	FitsAlone bool       `json:"fits_alone"` // SoloBytes+1 <= BudgetBytes
}

type ReceiptOutcome string

const (
	ReceiptDelivered       ReceiptOutcome = "delivered"
	ReceiptPartialWithheld ReceiptOutcome = "partial_withheld"
	ReceiptPartialBudget   ReceiptOutcome = "partial_budget"
	ReceiptBudgetExceeded  ReceiptOutcome = "budget_exceeded"
	ReceiptAllWithheld     ReceiptOutcome = "all_withheld"
	ReceiptEmpty           ReceiptOutcome = "empty"
)

type ClosureReceipt struct {
	Version        string         `json:"version"`
	Policy         string         `json:"policy"` // "greedy_skip/1" (archived behaviour)
	BudgetBytes    int            `json:"budget_bytes"`
	UsedBytes      int            `json:"used_bytes"` // len(applicability_view)
	Outcome        ReceiptOutcome `json:"outcome"`
	LegacyOutcome  string         `json:"legacy_outcome"` // the producer's own enum, unchanged
	Seeds          []SeedReceipt  `json:"seeds"`
	DroppedSeeds   []string       `json:"dropped_seeds"` // dropped_budget ids, rank order
	Top5Dropped    int            `json:"top5_dropped"`
	DeliveredNodes int            `json:"delivered_nodes"`
	UnboundedNodes int            `json:"unbounded_nodes"` // union closure, budget = 1<<30
	UnboundedBytes int            `json:"unbounded_bytes"`
}

// FitsBudget reports whether an encoded body of n bytes fits budget, counting the trailing newline
// the way EncodeGraphDeliveryView does.
func FitsBudget(n, budget int) bool { return n+1 <= budget }

// ClassifyClosureReceipt derives the receipt outcome from per-seed statuses; first match wins:
//
//  1. no seed admitted, dropped_budget or withheld        -> empty
//  2. none admitted or dropped_budget, >= 1 withheld        -> all_withheld
//  3. the lowest-rank seed that is admitted or dropped_budget
//     is dropped_budget and does not fit alone              -> budget_exceeded
//  4. any dropped_budget                                     -> partial_budget
//  5. any withheld                                           -> partial_withheld
//  6. otherwise                                              -> delivered
//
// Seeds are read in Rank order regardless of slice order.
func ClassifyClosureReceipt(seeds []SeedReceipt) ReceiptOutcome {
	var admitted, dropped, withheld int
	var first *SeedReceipt
	for i := range seeds {
		s := &seeds[i]
		switch s.Status {
		case SeedAdmitted:
			admitted++
		case SeedDroppedBudget:
			dropped++
		case SeedWithheld:
			withheld++
			continue
		default:
			continue
		}
		if first == nil || s.Rank < first.Rank {
			first = s
		}
	}
	switch {
	case admitted+dropped+withheld == 0:
		return ReceiptEmpty
	case admitted+dropped == 0:
		return ReceiptAllWithheld
	case first.Status == SeedDroppedBudget && !first.FitsAlone:
		return ReceiptBudgetExceeded
	case dropped > 0:
		return ReceiptPartialBudget
	case withheld > 0:
		return ReceiptPartialWithheld
	default:
		return ReceiptDelivered
	}
}

// FinalizeClosureReceipt fills Version (if empty), Outcome, DroppedSeeds and Top5Dropped from Seeds.
func FinalizeClosureReceipt(r *ClosureReceipt) {
	if r.Version == "" {
		r.Version = ClosureReceiptVersion
	}
	r.Outcome = ClassifyClosureReceipt(r.Seeds)
	r.DroppedSeeds = []string{}
	r.Top5Dropped = 0
	ordered := append([]SeedReceipt(nil), r.Seeds...)
	for i := 1; i < len(ordered); i++ { // stable insertion sort by Rank: tiny slices, no import
		for j := i; j > 0 && ordered[j].Rank < ordered[j-1].Rank; j-- {
			ordered[j], ordered[j-1] = ordered[j-1], ordered[j]
		}
	}
	for _, s := range ordered {
		if s.Status != SeedDroppedBudget {
			continue
		}
		r.DroppedSeeds = append(r.DroppedSeeds, s.ID)
		if s.Rank <= ClosureReceiptTopK {
			r.Top5Dropped++
		}
	}
	if r.Seeds == nil {
		r.Seeds = []SeedReceipt{}
	}
}
