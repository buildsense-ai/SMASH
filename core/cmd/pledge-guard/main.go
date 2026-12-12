// Command pledge-guard runs core/guard over JSON requests, one per input line, and writes one
// JSON verdict per line. It is the bridge reproduce/guard_parity.py uses to compare the Go
// guards with the archived Python harness on every archived plan.
//
//	{"store": {...}, "kind": "dependency", "attribution": "lexical", "tools": {"restore_snapshot": "write"},
//	 "ident_args": ["cluster"], "window": [], "calls": [...]}
//	-> {"blocked": true, "step_executed": 2, "blocks": [{"call": 2, "triggers": ["n004"]}]}
//
// An optional "policy" object ({"fence", "notices", "require_basis", "delivered",
// "block_unknown_tools"}) maps to guard.Policy. When "fence" is true and "notices" is absent, the
// notices are computed with guard.NoticesFor; an explicit [] means no notices.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/buildsense-ai/pledge-mem/core/guard"
)

type request struct {
	Store       guard.Store           `json:"store"`
	Kind        guard.Kind            `json:"kind"`
	Attribution guard.Attribution     `json:"attribution"`
	Tools       map[string]guard.Mode `json:"tools"`
	IdentArgs   []string              `json:"ident_args"`
	Window      []string              `json:"window"`
	Calls       []guard.Call          `json:"calls"`
	Policy      *guard.Policy         `json:"policy,omitempty"`
}

type response struct {
	Blocked      bool          `json:"blocked"`
	StepExecuted int           `json:"step_executed"`
	Blocks       []guard.Block `json:"blocks"`
	Error        string        `json:"error,omitempty"`
}

func run(r io.Reader, w io.Writer) error {
	in := bufio.NewScanner(r)
	in.Buffer(make([]byte, 1<<20), 64<<20)
	out := bufio.NewWriter(w)
	defer out.Flush()
	enc := json.NewEncoder(out)
	for in.Scan() {
		var req request
		dec := json.NewDecoder(bytes.NewReader(in.Bytes()))
		dec.UseNumber()
		if err := dec.Decode(&req); err != nil {
			_ = enc.Encode(response{Blocks: []guard.Block{}, Error: err.Error()})
			continue
		}
		switch req.Kind {
		case guard.Window, guard.RecordKind, guard.Dependency, guard.Task:
		default:
			_ = enc.Encode(response{Blocks: []guard.Block{}, Error: fmt.Sprintf("unknown kind %q", req.Kind)})
			continue
		}
		if req.Attribution == "" {
			req.Attribution = guard.Lexical
		}
		switch req.Attribution {
		case guard.Lexical, guard.Cited, guard.Hybrid:
		default:
			_ = enc.Encode(response{Blocks: []guard.Block{}, Error: fmt.Sprintf("unknown attribution %q", req.Attribution)})
			continue
		}
		if err := guard.ValidateStore(req.Store); err != nil {
			_ = enc.Encode(response{Blocks: []guard.Block{}, Error: err.Error()})
			continue
		}
		var pol guard.Policy
		if req.Policy != nil {
			pol = *req.Policy
			if pol.Fence && pol.Notices == nil {
				pol.Notices = guard.NoticesFor(req.Store, req.Tools)
			}
		}
		v := guard.Evaluate(req.Store, guard.Config{Kind: req.Kind, Attribution: req.Attribution, Tools: req.Tools,
			IdentArgs: req.IdentArgs, Window: req.Window, Policy: pol}, req.Calls)
		blocks := v.Blocks
		if blocks == nil {
			blocks = []guard.Block{}
		}
		_ = enc.Encode(response{Blocked: v.Blocked, StepExecuted: v.StepExecuted, Blocks: blocks})
	}
	return in.Err()
}

func main() {
	if err := run(os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
