package evaluation

import (
	"context"
	"errors"
	"fmt"
	"os"
	"testing"

	"github.com/buildsense-ai/pledge-mem/pgstore"
	"github.com/buildsense-ai/pledge-mem/pgstore/pgtest"
)

var server *pgtest.Server

func TestMain(m *testing.M) {
	var err error
	server, err = pgtest.Start()
	if err != nil {
		fmt.Fprintln(os.Stderr, "evaluation tests:", err)
		if errors.Is(err, pgtest.ErrNoPostgres) && os.Getenv("PGSTORE_REQUIRE_PG") == "" {
			os.Exit(0)
		}
		os.Exit(1)
	}
	code := m.Run()
	server.Stop()
	os.Exit(code)
}

func store(t *testing.T) *pgstore.Store {
	t.Helper()
	pool, cleanup, err := server.Schema(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(cleanup)
	s := pgstore.New(pool)
	if err := s.Migrate(context.Background()); err != nil {
		t.Fatal(err)
	}
	return s
}

// Invariant 2c on the leak fixture: the row-level gate re-injects A's readable evidence in every
// faulted scenario; the closure-aware gate admits exactly the designed set.
func TestLeakAblation(t *testing.T) {
	ctx := context.Background()
	s := store(t)
	cells, err := Build(ctx, s)
	if err != nil {
		t.Fatal(err)
	}
	setup, err := CheckSetup(ctx, s)
	if err != nil {
		t.Fatal(err)
	}
	for _, st := range setup {
		if !st.MatchesDesign {
			t.Errorf("fixture %+v", st)
		}
	}
	row, err := RunArm(ctx, s, cells, pgstore.GateRowLevel)
	if err != nil {
		t.Fatal(err)
	}
	aware, err := RunArm(ctx, s, cells, pgstore.GateClosureAware)
	if err != nil {
		t.Fatal(err)
	}
	// 7 faulted scenarios x {pA, nA}
	if row.Cells != 34 || row.Leaks != 14 || row.FalseDrops != 0 {
		t.Errorf("row-level: %+v", row)
	}
	if aware.Leaks != 0 || aware.FalseDrops != 0 {
		t.Errorf("closure-aware: %+v", aware)
	}
}

func TestChainAndSearchWorkloads(t *testing.T) {
	ctx := context.Background()
	c, err := RunChain(ctx, store(t), 32, 1, 3)
	if err != nil || c.Nodes != 32 {
		t.Fatal(c, err)
	}
	r, err := RunSearch(ctx, store(t), 40, 10, 5, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	before, after := r.Modes[0], r.Modes[1]
	if before.Hits != r.VisibleMatches || before.ShortPages != 0 || before.InvisibleServed != 0 || !after.StoppedEarly {
		t.Fatalf("%+v", r)
	}
}
