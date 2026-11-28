// Command pgstore-eval runs pgstore's evaluation against PostgreSQL and prints a JSON report:
// the leak-fixture setup check, the leak ablation (row-level vs closure-aware gate), the gate
// overhead, the 32-node chain closure latency and the 12k-row search workload.
//
//	go run ./cmd/pgstore-eval -out report.json
//
// It uses PGSTORE_DSN when set, else a throwaway cluster from initdb/pg_ctl on PATH. Each workload
// runs in its own schema. Timings depend on the machine; the counts do not.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"

	"github.com/buildsense-ai/pledge-mem/pgstore"
	"github.com/buildsense-ai/pledge-mem/pgstore/evaluation"
	"github.com/buildsense-ai/pledge-mem/pgstore/pgtest"
)

type report struct {
	Contract     string                  `json:"contract"`
	Postgres     string                  `json:"postgres"`
	Go           string                  `json:"go"`
	Platform     string                  `json:"platform"`
	Setup        []evaluation.Setup      `json:"leak_fixture_setup"`
	Leak         []evaluation.ArmResult  `json:"leak_ablation"`
	GateOverhead evaluation.GateOverhead `json:"gate_overhead"`
	Chain        evaluation.ChainResult  `json:"chain_closure"`
	Search       evaluation.SearchResult `json:"search"`
	Pass         bool                    `json:"pass"`
	Failures     []string                `json:"failures,omitempty"`
}

func main() {
	out := flag.String("out", "", "write the report here as well as to stdout")
	runs := flag.Int("runs", 20, "timed runs per latency measurement")
	flag.Parse()
	if err := run(*out, *runs); err != nil {
		fmt.Fprintln(os.Stderr, "pgstore-eval:", err)
		os.Exit(1)
	}
}

func run(outPath string, runs int) error {
	ctx := context.Background()
	srv, err := pgtest.Start()
	if err != nil {
		return err
	}
	defer srv.Stop()
	r := report{Contract: "pgstore-eval/1", Go: runtime.Version(), Platform: runtime.GOOS + "/" + runtime.GOARCH}
	if r.Postgres, err = srv.Version(ctx); err != nil {
		return err
	}
	fresh := func() (*pgstore.Store, func(), error) {
		pool, cleanup, err := srv.Schema(ctx)
		if err != nil {
			return nil, nil, err
		}
		s := pgstore.New(pool)
		if err := s.Migrate(ctx); err != nil {
			cleanup()
			return nil, nil, err
		}
		return s, cleanup, nil
	}
	fail := func(f string, a ...any) { r.Failures = append(r.Failures, fmt.Sprintf(f, a...)) }

	// Leak ablation and gate overhead share one fixture.
	s, cleanup, err := fresh()
	if err != nil {
		return err
	}
	cells, err := evaluation.Build(ctx, s)
	if err != nil {
		cleanup()
		return err
	}
	if r.Setup, err = evaluation.CheckSetup(ctx, s); err != nil {
		cleanup()
		return err
	}
	for _, st := range r.Setup {
		if !st.MatchesDesign {
			fail("fixture %s does not match its design (closure_a=%s, turn_a_visible=%v)", st.Scenario, st.ClosureA, st.TurnAReadable)
		}
	}
	for _, mode := range []pgstore.GateMode{pgstore.GateRowLevel, pgstore.GateClosureAware} {
		a, err := evaluation.RunArm(ctx, s, cells, mode)
		if err != nil {
			cleanup()
			return err
		}
		r.Leak = append(r.Leak, a)
	}
	if r.Leak[0].Leaks == 0 {
		fail("row-level arm shows no leaks; the fixture does not exercise the gate")
	}
	if r.Leak[1].Leaks != 0 || r.Leak[1].FalseDrops != 0 {
		fail("closure-aware arm: %d leaks, %d false drops", r.Leak[1].Leaks, r.Leak[1].FalseDrops)
	}
	if r.GateOverhead, err = evaluation.RunGateOverhead(ctx, s, cells, 3, runs); err != nil {
		cleanup()
		return err
	}
	cleanup()

	if s, cleanup, err = fresh(); err != nil {
		return err
	}
	r.Chain, err = evaluation.RunChain(ctx, s, 32, 3, runs)
	cleanup()
	if err != nil {
		return err
	}

	if s, cleanup, err = fresh(); err != nil {
		return err
	}
	r.Search, err = evaluation.RunSearch(ctx, s, 400, 30, 20, 3, runs)
	cleanup()
	if err != nil {
		return err
	}
	before, after := r.Search.Modes[0], r.Search.Modes[1]
	if before.InvisibleServed != 0 || after.InvisibleServed != 0 {
		fail("search served %d/%d rows of faulted revisions", before.InvisibleServed, after.InvisibleServed)
	}
	if before.Hits != r.Search.VisibleMatches || before.ShortPages != 0 {
		fail("filter-before-LIMIT returned %d of %d visible matches with %d short pages", before.Hits, r.Search.VisibleMatches, before.ShortPages)
	}

	r.Pass = len(r.Failures) == 0
	enc, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	enc = append(enc, '\n')
	os.Stdout.Write(enc)
	if outPath != "" {
		if err := os.WriteFile(outPath, enc, 0o644); err != nil {
			return err
		}
	}
	if !r.Pass {
		return fmt.Errorf("%d check(s) failed", len(r.Failures))
	}
	return nil
}
