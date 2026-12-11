package evaluation

import (
	"context"
	"fmt"
	"math"
	"sort"
	"time"

	"github.com/buildsense-ai/pledge-mem/pgstore"
)

// Latency summarises repeated timings in milliseconds (nearest-rank percentiles).
type Latency struct {
	Runs int     `json:"runs"`
	P50  float64 `json:"p50_ms"`
	P95  float64 `json:"p95_ms"`
	Max  float64 `json:"max_ms"`
}

func summarise(d []time.Duration) Latency {
	if len(d) == 0 {
		return Latency{}
	}
	ms := make([]float64, len(d))
	for i, x := range d {
		ms[i] = float64(x.Microseconds()) / 1000
	}
	sort.Float64s(ms)
	rank := func(p float64) float64 {
		i := int(math.Ceil(p*float64(len(ms)))) - 1
		if i < 0 {
			i = 0
		}
		return math.Round(ms[i]*100) / 100
	}
	return Latency{Runs: len(ms), P50: rank(0.50), P95: rank(0.95), Max: rank(1)}
}

func timeit(warmup, runs int, fn func() error) (Latency, error) {
	for i := 0; i < warmup; i++ {
		if err := fn(); err != nil {
			return Latency{}, err
		}
	}
	d := make([]time.Duration, 0, runs)
	for i := 0; i < runs; i++ {
		t := time.Now()
		if err := fn(); err != nil {
			return Latency{}, err
		}
		d = append(d, time.Since(t))
	}
	return summarise(d), nil
}

// ChainResult is the closure latency on a requires chain.
type ChainResult struct {
	Nodes   int     `json:"nodes"`
	Hops    int     `json:"hops"`
	Latency Latency `json:"read_closure"`
}

// BuildChain writes a chain of n documents in which entry i requires entry i+1, each revision with
// its own source and manifest, and returns the head seed.
func BuildChain(ctx context.Context, s *pgstore.Store, scope string, n int) (pgstore.Anchor, error) {
	for i := n - 1; i >= 0; i-- {
		doc := fmt.Sprintf("chain-%03d", i)
		body := []byte(fmt.Sprintf(`{"session":"%s","turns":[{"role":"tool","text":"step %d"}]}`, doc, i))
		if err := s.PutSource(ctx, scope, "s-"+doc, body); err != nil {
			return pgstore.Anchor{}, err
		}
		if err := s.PutProjection(ctx, scope, pgstore.Projection{ID: "p-" + doc, Source: "s-" + doc, End: len(body), Body: string(body)}); err != nil {
			return pgstore.Anchor{}, err
		}
		var links []pgstore.Link
		if i+1 < n {
			links = []pgstore.Link{{Src: "e", Kind: pgstore.Requires, Dst: pgstore.Anchor{Doc: fmt.Sprintf("chain-%03d", i+1), Revision: 1, EID: "e"}}}
		}
		if _, err := s.Commit(ctx, scope, doc, []pgstore.Entry{{EID: "e", Body: fmt.Sprintf("step %d of the chain", i)}}, links, []string{"p-" + doc}); err != nil {
			return pgstore.Anchor{}, err
		}
	}
	return pgstore.Anchor{Doc: "chain-000", Revision: 1, EID: "e"}, nil
}

// RunChain measures ReadClosure on a chain of n nodes.
func RunChain(ctx context.Context, s *pgstore.Store, n, warmup, runs int) (ChainResult, error) {
	seed, err := BuildChain(ctx, s, "chain", n)
	if err != nil {
		return ChainResult{}, err
	}
	var got int
	lat, err := timeit(warmup, runs, func() error {
		c, err := s.ReadClosure(ctx, "chain", []pgstore.Anchor{seed}, pgstore.DefaultBudgets())
		got = len(c.Nodes)
		return err
	})
	if err != nil {
		return ChainResult{}, err
	}
	if got != n {
		return ChainResult{}, fmt.Errorf("chain closure has %d nodes, want %d", got, n)
	}
	return ChainResult{Nodes: n, Hops: n - 1, Latency: lat}, nil
}

// SearchMode is one search configuration walked to exhaustion.
type SearchMode struct {
	Filter          string  `json:"filter"`
	FirstPage       Latency `json:"first_page"`
	Pages           int     `json:"pages_walked"`
	Hits            int     `json:"hits_returned"`
	ShortPages      int     `json:"short_non_final_pages"`
	StoppedEarly    bool    `json:"stopped_before_last_visible_match"`
	InvisibleServed int     `json:"invisible_rows_served"`
}

// SearchResult is the search workload.
type SearchResult struct {
	Rows           int          `json:"rows"`
	Docs           int          `json:"docs"`
	FaultedDocs    int          `json:"faulted_docs"`
	Query          string       `json:"query"`
	Limit          int          `json:"limit"`
	VisibleMatches int          `json:"visible_matches"`
	Modes          []SearchMode `json:"modes"`
}

// RunSearch writes docs x perDoc entries, drifts the source of every tenth document, and walks the
// query's result pages with Visible_T applied before and after LIMIT.
func RunSearch(ctx context.Context, s *pgstore.Store, docs, perDoc, limit, warmup, runs int) (SearchResult, error) {
	const scope, query = "search", "topic 3"
	faulted := map[string]bool{}
	visible := 0
	for d := 0; d < docs; d++ {
		doc := fmt.Sprintf("day-%04d", d)
		body := []byte(fmt.Sprintf(`{"session":"%s","turns":[{"role":"tool","text":"log %d"}]}`, doc, d))
		if err := s.PutSource(ctx, scope, "s-"+doc, body); err != nil {
			return SearchResult{}, err
		}
		if err := s.PutProjection(ctx, scope, pgstore.Projection{ID: "p-" + doc, Source: "s-" + doc, End: len(body), Body: string(body)}); err != nil {
			return SearchResult{}, err
		}
		entries := make([]pgstore.Entry, perDoc)
		for i := range entries {
			n := d*perDoc + i
			entries[i] = pgstore.Entry{EID: fmt.Sprintf("e%03d", i), Body: fmt.Sprintf("record %d topic %d", n, n%7)}
		}
		if _, err := s.Commit(ctx, scope, doc, entries, nil, []string{"p-" + doc}); err != nil {
			return SearchResult{}, err
		}
		if d%10 == 0 {
			body[len(body)-4] ^= 1
			if err := s.PutSource(ctx, scope, "s-"+doc, body); err != nil {
				return SearchResult{}, err
			}
			faulted[doc] = true
		}
		for i := 0; i < perDoc; i++ {
			if (d*perDoc+i)%7 == 3 && !faulted[doc] {
				visible++
			}
		}
	}
	res := SearchResult{Rows: docs * perDoc, Docs: docs, FaultedDocs: len(faulted), Query: query, Limit: limit, VisibleMatches: visible}
	for _, f := range []pgstore.SearchFilter{pgstore.FilterBeforeLimit, pgstore.FilterAfterLimit} {
		m := SearchMode{Filter: map[pgstore.SearchFilter]string{pgstore.FilterBeforeLimit: "before_limit", pgstore.FilterAfterLimit: "after_limit"}[f]}
		lat, err := timeit(warmup, runs, func() error {
			_, err := s.Search(ctx, scope, query, limit, "", f)
			return err
		})
		if err != nil {
			return SearchResult{}, err
		}
		m.FirstPage = lat
		next := ""
		for {
			p, err := s.Search(ctx, scope, query, limit, next, f)
			if err != nil {
				return SearchResult{}, err
			}
			m.Pages++
			m.Hits += len(p.Hits)
			for _, h := range p.Hits {
				if faulted[h.Anchor.Doc] {
					m.InvisibleServed++
				}
			}
			if p.Next == "" {
				break
			}
			if len(p.Hits) < limit {
				m.ShortPages++
			}
			next = p.Next
		}
		m.StoppedEarly = m.Hits < visible
		res.Modes = append(res.Modes, m)
	}
	return res, nil
}

// GateOverhead is the cost of the closure-aware gate over the row-level gate on the leak fixture.
type GateOverhead struct {
	Candidates   int     `json:"candidates"`
	RowLevel     Latency `json:"row_level_only"`
	ClosureAware Latency `json:"closure_aware"`
}

// RunGateOverhead times one gate call over every leak-fixture cell in each mode.
func RunGateOverhead(ctx context.Context, s *pgstore.Store, cells []Cell, warmup, runs int) (GateOverhead, error) {
	cands := make([]pgstore.Candidate, len(cells))
	for i, c := range cells {
		cands[i] = pgstore.Candidate{Projection: c.Candidate}
	}
	out := GateOverhead{Candidates: len(cands)}
	for _, mode := range []pgstore.GateMode{pgstore.GateRowLevel, pgstore.GateClosureAware} {
		lat, err := timeit(warmup, runs, func() error {
			_, err := s.Gate(ctx, Scope, cands, mode, pgstore.DefaultGateLimits())
			return err
		})
		if err != nil {
			return GateOverhead{}, err
		}
		if mode == pgstore.GateRowLevel {
			out.RowLevel = lat
		} else {
			out.ClosureAware = lat
		}
	}
	return out, nil
}
