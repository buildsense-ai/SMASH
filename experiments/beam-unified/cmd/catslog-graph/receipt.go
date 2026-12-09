package main

// ClosureReceipt producer (R5a, S3).
//
// WHY THIS FILE EXISTS INSTEAD OF AN EDIT TO main.go: main.go is SHA-256 pinned by the archived
// freezes experiments/beam-catslog/freeze.json and experiments/beam-scale/freeze.json (and by the
// freeze blocks embedded in the beam-scale confirm reports), and experiments/beam-scale/make_summary.py
// asserts the manifest. A future experiments/beam-v2/freeze.json is expected to pin it too.
// Adding a field to BatchRPC or changing QueryClosure would invalidate every archived run. This file
// therefore only CALLS the frozen QueryClosure; the delivered closure is identical by construction,
// and the receipt is computed from extra, unbounded QueryClosure calls.
//
// Entry point: `catslog-graph receipts` reads one BatchRPC on stdin and writes
// {"closure_results": [...], "closure_receipts": [...]} for its closure requests. Without the
// `receipts` argument the binary behaves exactly as before (main.go's main()).

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/buildsense-ai/pledge-mem/core/knowledge"
)

// UnboundedBudgetBytes is the budget used for solo and union measurements.
const UnboundedBudgetBytes = 1 << 30

type ReceiptRPCResponse struct {
	ClosureResults  []ClosureResult            `json:"closure_results"`
	ClosureReceipts []knowledge.ClosureReceipt `json:"closure_receipts"`
}

func init() {
	if len(os.Args) < 2 || os.Args[1] != "receipts" {
		return
	}
	var req BatchRPC
	dec := json.NewDecoder(os.Stdin)
	if err := dec.Decode(&req); err != nil {
		fmt.Fprintf(os.Stderr, "catslog-graph receipts decode: %v\n", err)
		os.Exit(1)
	}
	resp, err := runReceiptRPC(req)
	if err != nil {
		fmt.Fprintf(os.Stderr, "catslog-graph receipts error: %v\n", err)
		os.Exit(1)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(resp); err != nil {
		fmt.Fprintf(os.Stderr, "catslog-graph receipts encode: %v\n", err)
		os.Exit(1)
	}
	os.Exit(0)
}

func runReceiptRPC(req BatchRPC) (ReceiptRPCResponse, error) {
	b, err := BuildCorpus(req.Corpus)
	if err != nil {
		return ReceiptRPCResponse{}, err
	}
	out := ReceiptRPCResponse{ClosureResults: []ClosureResult{}, ClosureReceipts: []knowledge.ClosureReceipt{}}
	for _, cq := range req.Closures {
		res, rc, err := QueryClosureReceipt(b, cq)
		if err != nil {
			return ReceiptRPCResponse{}, err
		}
		out.ClosureResults = append(out.ClosureResults, res)
		out.ClosureReceipts = append(out.ClosureReceipts, rc)
	}
	return out, nil
}

func effectiveBudget(req ClosureRequest) int {
	if req.BudgetBytes <= 0 {
		return 16384 // QueryClosure's own default
	}
	return req.BudgetBytes
}

func toSet(xs []string) map[string]bool {
	m := make(map[string]bool, len(xs))
	for _, x := range xs {
		m[x] = true
	}
	return m
}

// QueryClosureReceipt runs the frozen QueryClosure unchanged and accounts for every ranked seed.
//
// A seed that is known, passed its proof, and is neither admitted nor withheld was skipped by the
// greedy packer. It is classified dropped_budget only if re-running the packer unbounded over the
// same prefix (every earlier admitted or withheld seed, then this seed) admits it; otherwise the skip
// had a non-budget cause and is classified stage_error. SoloBytes/SoloNodes come from Cl({seed})
// with no budget.
func QueryClosureReceipt(b *BuiltCorpus, req ClosureRequest) (ClosureResult, knowledge.ClosureReceipt, error) {
	res, err := QueryClosure(b, req)
	if err != nil {
		return ClosureResult{}, knowledge.ClosureReceipt{}, err
	}
	budget := effectiveBudget(req)
	rc := knowledge.ClosureReceipt{
		Policy:         knowledge.ClosurePolicyGreedySkip,
		BudgetBytes:    budget,
		UsedBytes:      len(res.ApplicabilityView),
		LegacyOutcome:  res.Outcome,
		DeliveredNodes: len(res.Nodes),
		Seeds:          []knowledge.SeedReceipt{},
	}
	admitted, withheld := toSet(res.AdmittedSeeds), toSet(res.WithheldSeeds)
	soloMemo := map[string]ClosureResult{}
	soloOf := func(nid string) (ClosureResult, error) {
		if r, ok := soloMemo[nid]; ok {
			return r, nil
		}
		r, err := QueryClosure(b, ClosureRequest{RankedSeeds: []string{nid}, BudgetBytes: UnboundedBudgetBytes})
		if err == nil {
			soloMemo[nid] = r
		}
		return r, err
	}
	seen := map[string]bool{}
	var prefix []string // admitted or withheld seeds so far, rank order
	rank := 0
	for _, nid := range req.RankedSeeds {
		if seen[nid] {
			continue
		}
		seen[nid] = true
		rank++
		s := knowledge.SeedReceipt{ID: nid, Rank: rank}
		switch {
		case admitted[nid]:
			s.Status = knowledge.SeedAdmitted
		case withheld[nid]:
			s.Status = knowledge.SeedWithheld
		default:
			if _, ok := b.AnchorByNID[nid]; !ok {
				s.Status = knowledge.SeedUnknown
				break
			}
			solo, err := soloOf(nid)
			if err != nil {
				return ClosureResult{}, knowledge.ClosureReceipt{}, err
			}
			switch solo.Outcome {
			case "all_withheld":
				s.Status = knowledge.SeedWithheld // cannot happen for a seed the bounded run did not withhold
			case "empty":
				s.Status = knowledge.SeedStageError
			default:
				probe, err := QueryClosure(b, ClosureRequest{
					RankedSeeds: append(append([]string{}, prefix...), nid),
					BudgetBytes: UnboundedBudgetBytes,
				})
				if err != nil {
					return ClosureResult{}, knowledge.ClosureReceipt{}, err
				}
				if toSet(probe.AdmittedSeeds)[nid] {
					s.Status = knowledge.SeedDroppedBudget
				} else {
					s.Status = knowledge.SeedStageError
				}
			}
		}
		if s.Status == knowledge.SeedAdmitted || s.Status == knowledge.SeedDroppedBudget {
			solo, err := soloOf(nid)
			if err != nil {
				return ClosureResult{}, knowledge.ClosureReceipt{}, err
			}
			s.SoloBytes, s.SoloNodes = len(solo.ApplicabilityView), len(solo.Nodes)
			s.FitsAlone = knowledge.FitsBudget(s.SoloBytes, budget)
		}
		if s.Status == knowledge.SeedAdmitted || s.Status == knowledge.SeedWithheld {
			prefix = append(prefix, nid)
		}
		rc.Seeds = append(rc.Seeds, s)
	}
	unb, err := QueryClosure(b, ClosureRequest{RankedSeeds: req.RankedSeeds, BudgetBytes: UnboundedBudgetBytes})
	if err != nil {
		return ClosureResult{}, knowledge.ClosureReceipt{}, err
	}
	rc.UnboundedNodes, rc.UnboundedBytes = len(unb.Nodes), len(unb.ApplicabilityView)
	knowledge.FinalizeClosureReceipt(&rc)
	return res, rc, nil
}
