// candgo computes, with the production catslog functions, the Feynman knowledge candidates and the
// epistemic mode of every benchmark record. It must be built inside the catslog module at the pinned
// commit (internal packages); feynman_edges.py copies it there, runs it and removes it.
//
// stdin:  [{"key": "...", "nodes": [{"nid", "text", "day", "session_id"}]}]
// stdout: {"key": {"nid": {"mode": "...", "candidates": ["nid", ...]}}}
package main

import (
	"encoding/json"
	"os"
	"time"

	"github.com/buildsense-ai/catslog/internal/knowledge"
	"github.com/buildsense-ai/catslog/internal/store"
)

type record struct {
	NID       string `json:"nid"`
	Text      string `json:"text"`
	Day       string `json:"day"`
	SessionID string `json:"session_id"`
}

type scenario struct {
	Key   string   `json:"key"`
	Nodes []record `json:"nodes"`
}

type result struct {
	Mode       string   `json:"mode"`
	Candidates []string `json:"candidates"`
}

func main() {
	var in []scenario
	if err := json.NewDecoder(os.Stdin).Decode(&in); err != nil {
		panic(err)
	}
	out := map[string]map[string]result{}
	for _, sc := range in {
		nodes := make([]store.FeynmanKnowledgeNode, 0, len(sc.Nodes))
		for _, r := range sc.Nodes {
			day, err := time.Parse("2006-01-02", r.Day)
			if err != nil {
				panic(err)
			}
			nodes = append(nodes, store.FeynmanKnowledgeNode{
				ID: r.NID, Revision: r.NID, Work: r.NID, Text: r.Text, Quotes: []string{r.Text}, CreatedMS: day.UnixMilli(),
				Sources: []knowledge.Anchor{{SessionID: r.SessionID, SessionType: "bench"}},
			})
		}
		res := map[string]result{}
		for _, n := range nodes {
			others := make([]store.FeynmanKnowledgeNode, 0, len(nodes)-1)
			for _, o := range nodes {
				if o.ID != n.ID {
					others = append(others, o)
				}
			}
			ids := []string{}
			for _, c := range store.SelectFeynmanKnowledgeCandidates(n, others) {
				ids = append(ids, c.ID)
			}
			res[n.ID] = result{Mode: store.FeynmanEpistemicMode(n), Candidates: ids}
		}
		out[sc.Key] = res
	}
	if err := json.NewEncoder(os.Stdout).Encode(out); err != nil {
		panic(err)
	}
}
