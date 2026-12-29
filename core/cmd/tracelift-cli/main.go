// Command tracelift-cli exposes clean-room Go core/tracelift (LiftATIF,
// LiftOrganicTreeJSONL, VerifyProjections, BacktraceEvictedToolReturns,
// ExtractRewoundContrasts) and core/knowledge (ValidateReadOnlyClosureSQL) over
// batch JSONL stdin/stdout for offline verification and live benchmark harnesses.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/buildsense-ai/pledge-mem/core/knowledge"
	"github.com/buildsense-ai/pledge-mem/core/tracelift"
)

type batchReq struct {
	ID             string   `json:"id"`
	ParentATIF     string   `json:"parent_atif"`
	ChildTreeJSONL string   `json:"child_tree_jsonl"`
	QueryEntities  []string `json:"query_entities,omitempty"`
	ByteBudget     int      `json:"byte_budget,omitempty"`
	SQLQueries     []string `json:"sql_queries,omitempty"`
	AllowedViews   []string `json:"allowed_views,omitempty"`
}

type m0Row struct {
	ProjectionID string `json:"projection_id"`
	SourceID     string `json:"source_id"`
	Body         string `json:"body"`
	IsMeta       bool   `json:"is_meta"`
	BranchState  string `json:"branch_state"`
	ByteStart    int    `json:"byte_start"`
	ByteEnd      int    `json:"byte_end"`
	SHA256       string `json:"sha256"`
}

type batchResp struct {
	ID                         string   `json:"id"`
	VerifyOK                   bool     `json:"verify_ok"`
	DelegationsCount           int      `json:"delegations_count"`
	ParentCheckpointsCount     int      `json:"parent_checkpoints_count"`
	ChildCheckpointsCount      int      `json:"child_checkpoints_count"`
	FlatEvictedToolReturns     []string `json:"flat_evicted_tool_returns"`
	HierEvictedToolReturns     []string `json:"hier_evicted_tool_returns"`
	BudgetedEvictedToolReturns []string `json:"budgeted_evicted_tool_returns,omitempty"`
	RewoundNegativeTexts       []string `json:"rewound_negative_texts"`
	RewoundContrastCount       int      `json:"rewound_contrast_count"`
	M0Projections              []m0Row  `json:"m0_projections"`
	SQLValid                   []bool   `json:"sql_valid,omitempty"`
	SQLErrors                  []string `json:"sql_errors,omitempty"`
}

func splitHierBudget(totalBudget, childDemand, parentDemand int) (int, int) {
	if totalBudget <= 0 {
		return 0, 0
	}
	if childDemand+parentDemand <= totalBudget {
		return childDemand, parentDemand
	}
	cum := knowledge.EvenSplitHopCaps(totalBudget, 2)
	childShare := cum[0]
	parentShare := cum[1] - cum[0]
	if childDemand < childShare {
		return childDemand, totalBudget - childDemand
	}
	if parentDemand < parentShare {
		return totalBudget - parentDemand, parentDemand
	}
	return childShare, parentShare
}

func main() {
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 1024*1024), 64*1024*1024)
	enc := json.NewEncoder(os.Stdout)

	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var req batchReq
		if err := json.Unmarshal([]byte(line), &req); err != nil {
			fmt.Fprintf(os.Stderr, "tracelift-cli: decode request: %v\n", err)
			os.Exit(1)
		}

		resp := batchResp{ID: req.ID, VerifyOK: true}

		for _, q := range req.SQLQueries {
			err := knowledge.ValidateReadOnlyClosureSQL(q, req.AllowedViews)
			if err != nil {
				resp.SQLValid = append(resp.SQLValid, false)
				resp.SQLErrors = append(resp.SQLErrors, err.Error())
			} else {
				resp.SQLValid = append(resp.SQLValid, true)
				resp.SQLErrors = append(resp.SQLErrors, "")
			}
		}

		if req.ParentATIF != "" {
			rawParent := []byte(req.ParentATIF)
			pTraj, err := tracelift.LiftATIF(req.ID+":parent", rawParent)
			if err != nil {
				fmt.Fprintf(os.Stderr, "tracelift-cli: LiftATIF(%s): %v\n", req.ID, err)
				os.Exit(1)
			}
			if err := tracelift.VerifyProjections(rawParent, pTraj.Projections); err != nil {
				resp.VerifyOK = false
			}
			resp.DelegationsCount = len(pTraj.Delegations)
			resp.ParentCheckpointsCount = len(pTraj.Checkpoints)

			for _, p := range pTraj.Projections {
				resp.M0Projections = append(resp.M0Projections, m0Row{
					ProjectionID: p.ProjectionID,
					SourceID:     p.SourceID,
					Body:         p.Body,
					IsMeta:       p.IsMeta,
					BranchState:  p.BranchState,
					ByteStart:    p.ByteStart,
					ByteEnd:      p.ByteEnd,
					SHA256:       p.SHA256Hex(),
				})
			}

			// Flat parent-only evicted backtrace from terminal active hyperedge's first output.
			var termOutID string
			for i := len(pTraj.Hyperedges) - 1; i >= 0; i-- {
				if pTraj.Hyperedges[i].BranchState == tracelift.BranchActive && len(pTraj.Hyperedges[i].Out) > 0 {
					termOutID = pTraj.Hyperedges[i].Out[0]
					break
				}
			}
			var parentUnbounded []tracelift.LiftedArtifact
			if termOutID != "" {
				flatEv, err := pTraj.BacktraceEvictedToolReturns(rawParent, termOutID, req.QueryEntities)
				if err != nil {
					fmt.Fprintf(os.Stderr, "tracelift-cli: flat Backtrace(%s): %v\n", req.ID, err)
					os.Exit(1)
				}
				parentUnbounded = flatEv
				for _, a := range flatEv {
					resp.FlatEvictedToolReturns = append(resp.FlatEvictedToolReturns, a.Content)
				}
				resp.HierEvictedToolReturns = append(resp.HierEvictedToolReturns, resp.FlatEvictedToolReturns...)
				if req.ByteBudget > 0 {
					flatBud, err := pTraj.BacktraceEvictedWithBudget(rawParent, termOutID, req.QueryEntities, req.ByteBudget)
					if err != nil {
						fmt.Fprintf(os.Stderr, "tracelift-cli: flat BacktraceEvictedWithBudget(%s): %v\n", req.ID, err)
						os.Exit(1)
					}
					for _, a := range flatBud {
						resp.BudgetedEvictedToolReturns = append(resp.BudgetedEvictedToolReturns, a.Content)
					}
				}
			}

			if req.ChildTreeJSONL != "" {
				rawChild := []byte(req.ChildTreeJSONL)
				cTraj, err := tracelift.LiftOrganicTreeJSONL(req.ID+":child", rawChild)
				if err != nil {
					fmt.Fprintf(os.Stderr, "tracelift-cli: LiftOrganicTreeJSONL(%s): %v\n", req.ID, err)
					os.Exit(1)
				}
				if err := tracelift.VerifyProjections(rawChild, cTraj.Projections); err != nil {
					resp.VerifyOK = false
				}
				resp.ChildCheckpointsCount = len(cTraj.Checkpoints)

				for _, p := range cTraj.Projections {
					resp.M0Projections = append(resp.M0Projections, m0Row{
						ProjectionID: p.ProjectionID,
						SourceID:     p.SourceID,
						Body:         p.Body,
						IsMeta:       p.IsMeta,
						BranchState:  p.BranchState,
						ByteStart:    p.ByteStart,
						ByteEnd:      p.ByteEnd,
						SHA256:       p.SHA256Hex(),
					})
				}

				// Traverse across parent subagent_trajectory_ref delegation into child active leaf.
				if len(pTraj.Delegations) > 0 && cTraj.ActiveLeafID != "" {
					var childTermArtID string
					for i := len(cTraj.Artifacts) - 1; i >= 0; i-- {
						a := cTraj.Artifacts[i]
						if a.EventID == cTraj.ActiveLeafID && a.BranchState == tracelift.BranchActive && !a.IsMeta {
							childTermArtID = a.ArtifactID
							break
						}
					}
					if childTermArtID != "" {
						childEv, err := cTraj.BacktraceEvictedToolReturns(rawChild, childTermArtID, req.QueryEntities)
						if err != nil {
							fmt.Fprintf(os.Stderr, "tracelift-cli: child Backtrace(%s): %v\n", req.ID, err)
							os.Exit(1)
						}
						// Prepend child subagent Wave-1 evicted tool_returns ahead of parent summary return.
						childTexts := make([]string, 0, len(childEv)+len(resp.HierEvictedToolReturns))
						for _, a := range childEv {
							childTexts = append(childTexts, a.Content)
						}
						resp.HierEvictedToolReturns = append(childTexts, resp.HierEvictedToolReturns...)

						if req.ByteBudget > 0 {
							childDemand := 0
							for _, a := range childEv {
								childDemand += len(a.Content)
							}
							parentDemand := 0
							for _, a := range parentUnbounded {
								parentDemand += len(a.Content)
							}
							childQuota, parentQuota := splitHierBudget(req.ByteBudget, childDemand, parentDemand)
							var hierBud []string
							if childQuota > 0 {
								cBud, err := cTraj.BacktraceEvictedWithBudget(rawChild, childTermArtID, req.QueryEntities, childQuota)
								if err != nil {
									fmt.Fprintf(os.Stderr, "tracelift-cli: child BacktraceEvictedWithBudget(%s): %v\n", req.ID, err)
									os.Exit(1)
								}
								for _, a := range cBud {
									hierBud = append(hierBud, a.Content)
								}
							}
							if termOutID != "" && parentQuota > 0 {
								pBud, err := pTraj.BacktraceEvictedWithBudget(rawParent, termOutID, req.QueryEntities, parentQuota)
								if err != nil {
									fmt.Fprintf(os.Stderr, "tracelift-cli: parent BacktraceEvictedWithBudget(%s): %v\n", req.ID, err)
									os.Exit(1)
								}
								for _, a := range pBud {
									hierBud = append(hierBud, a.Content)
								}
							}
							resp.BudgetedEvictedToolReturns = hierBud
						}
					}
				}

				contrasts, err := cTraj.ExtractRewoundContrasts()
				if err == nil {
					resp.RewoundContrastCount = len(contrasts)
					artByAnchorID := make(map[string]string, len(cTraj.Artifacts))
					for _, a := range cTraj.Artifacts {
						artByAnchorID[a.Anchor.ID] = a.Content
					}
					for _, c := range contrasts {
						for _, negOut := range c.NegativeOut {
							if txt := strings.TrimSpace(artByAnchorID[negOut.ID]); txt != "" {
								resp.RewoundNegativeTexts = append(resp.RewoundNegativeTexts, txt)
							}
						}
					}
				}
			}
		} else if req.ChildTreeJSONL != "" {
			// Standalone Tree-JSONL mode when ParentATIF is omitted.
			rawChild := []byte(req.ChildTreeJSONL)
			cTraj, err := tracelift.LiftOrganicTreeJSONL(req.ID+":child", rawChild)
			if err != nil {
				fmt.Fprintf(os.Stderr, "tracelift-cli: LiftOrganicTreeJSONL(%s): %v\n", req.ID, err)
				os.Exit(1)
			}
			if err := tracelift.VerifyProjections(rawChild, cTraj.Projections); err != nil {
				resp.VerifyOK = false
			}
			resp.ChildCheckpointsCount = len(cTraj.Checkpoints)
			for _, p := range cTraj.Projections {
				resp.M0Projections = append(resp.M0Projections, m0Row{
					ProjectionID: p.ProjectionID,
					SourceID:     p.SourceID,
					Body:         p.Body,
					IsMeta:       p.IsMeta,
					BranchState:  p.BranchState,
					ByteStart:    p.ByteStart,
					ByteEnd:      p.ByteEnd,
					SHA256:       p.SHA256Hex(),
				})
			}
			if cTraj.ActiveLeafID != "" {
				var childTermArtID string
				for i := len(cTraj.Artifacts) - 1; i >= 0; i-- {
					a := cTraj.Artifacts[i]
					if a.EventID == cTraj.ActiveLeafID && a.BranchState == tracelift.BranchActive && !a.IsMeta {
						childTermArtID = a.ArtifactID
						break
					}
				}
				if childTermArtID != "" {
					childEv, err := cTraj.BacktraceEvictedToolReturns(rawChild, childTermArtID, req.QueryEntities)
					if err != nil {
						fmt.Fprintf(os.Stderr, "tracelift-cli: standalone Backtrace(%s): %v\n", req.ID, err)
						os.Exit(1)
					}
					for _, a := range childEv {
						resp.HierEvictedToolReturns = append(resp.HierEvictedToolReturns, a.Content)
					}
					if req.ByteBudget > 0 {
						cBud, err := cTraj.BacktraceEvictedWithBudget(rawChild, childTermArtID, req.QueryEntities, req.ByteBudget)
						if err != nil {
							fmt.Fprintf(os.Stderr, "tracelift-cli: standalone BacktraceEvictedWithBudget(%s): %v\n", req.ID, err)
							os.Exit(1)
						}
						for _, a := range cBud {
							resp.BudgetedEvictedToolReturns = append(resp.BudgetedEvictedToolReturns, a.Content)
						}
					}
				}
			}
			if contrasts, err := cTraj.ExtractRewoundContrasts(); err == nil {
				resp.RewoundContrastCount = len(contrasts)
				artByAnchorID := make(map[string]string, len(cTraj.Artifacts))
				for _, a := range cTraj.Artifacts {
					artByAnchorID[a.Anchor.ID] = a.Content
				}
				for _, c := range contrasts {
					for _, negOut := range c.NegativeOut {
						if txt := strings.TrimSpace(artByAnchorID[negOut.ID]); txt != "" {
							resp.RewoundNegativeTexts = append(resp.RewoundNegativeTexts, txt)
						}
					}
				}
			}
		}

		if err := enc.Encode(resp); err != nil {
			fmt.Fprintf(os.Stderr, "tracelift-cli: encode response: %v\n", err)
			os.Exit(1)
		}
	}
	if err := sc.Err(); err != nil {
		fmt.Fprintf(os.Stderr, "tracelift-cli: scan stdin: %v\n", err)
		os.Exit(1)
	}
}
