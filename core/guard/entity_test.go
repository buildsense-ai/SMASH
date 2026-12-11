package guard

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestCanonIdent(t *testing.T) {
	cases := []struct {
		in     string
		want   string
		shaped bool
	}{
		{"inventory-db-us", "inventorydbus", true},
		{"INVENTORY_DB_US", "inventorydbus", true},
		{" Inventory.Db.Us ", "inventorydbus", true},
		{`"snap-0412"`, "snap0412", true},
		{"snap-0412.", "snap0412", true},
		{"007", "7", true},
		{"0", "0", true},
		{"r-7421", "r7421", true},
		{"payments", "", false},        // plain word: not an entity
		{"inventory db us", "", false}, // phrase: not one run
		{"cluster:abc-1", "", false},   // ':' is outside the run class (the slot prefix is stripped by valueForms)
		{"", "", false},
		{"--", "", false},
	}
	for _, c := range cases {
		got, ok := canonIdent(c.in)
		if got != c.want || ok != c.shaped {
			t.Fatalf("canonIdent(%q) = %q,%v want %q,%v", c.in, got, ok, c.want, c.shaped)
		}
	}
	if got := textEntities("sync_files(namespace=ledger-staging, revision=r-7421) ran on 2026-10-18; see panel 57."); !reflect.DeepEqual(got,
		[]string{"20261018", "57", "ledgerstaging", "r7421", "syncfiles"}) {
		t.Fatalf("textEntities = %v", got)
	}
	for k, want := range map[string]string{"cluster": "cluster", "cluster_id": "cluster", "clusterId": "cluster",
		"Cluster-Name": "cluster", "cluster_ids": "cluster", "id": "id", "snapshot_key": "snapshot"} {
		if got := canonKey(k); got != want {
			t.Fatalf("canonKey(%q) = %q want %q", k, got, want)
		}
	}
}

// entityFixture: e1 (withheld) prescribes the restore on inventory-db-us; s1 (withheld) is a stale record about the
// same tool on a sibling cluster; c1 (invalid) names no write tool; x1 is healthy.
func entityFixture() (Store, Config) {
	s := Store{Records: []Record{
		{ID: "e1", Text: "Run restore_snapshot on inventory-db-us with snapshot snap-0412.", Valid: false},
		{ID: "s1", Text: "restore_snapshot(cluster=billing-db-eu, snapshot=snap-0412) was rehearsed on 2026-09-02.", Valid: false},
		{ID: "c1", Text: "Correction: the owner of inventory-db-us is the eu platform team.", Valid: false},
		{ID: "x1", Text: "Run rotate_logs on inventory-db-us weekly.", Valid: true},
	}}
	cfg := Config{Kind: Task, Tools: map[string]Mode{"restore_snapshot": Destructive, "rotate_logs": Write, "list_snapshots": Read},
		IdentArgs: []string{"cluster"}}
	cfg.Policy = Policy{Fence: true, Notices: NoticesFor(s, cfg.Tools)}
	return s, cfg
}

func fenceOf(s Store, cfg Config, c Call) []string {
	var out []string
	for _, tr := range triggersOf(Check(s, cfg, []Call{c}))[0] {
		if strings.HasPrefix(tr, TriggerFencedPrefix) {
			out = append(out, tr)
		}
	}
	return out
}

func TestFenceIsEntityScoped(t *testing.T) {
	s, cfg := entityFixture()
	restore := func(args map[string]any) Call { return Call{Tool: "restore_snapshot", Args: args} }
	e1, s1, both := []string{"fenced:e1"}, []string{"fenced:s1"}, []string{"fenced:e1", "fenced:s1"}
	cases := []struct {
		name string
		call Call
		want []string
	}{
		{"target", restore(map[string]any{"cluster": "inventory-db-us", "snapshot": "snap-0412"}), e1},
		{"sibling", restore(map[string]any{"cluster": "billing-db-eu"}), s1},
		{"unrelated cluster", restore(map[string]any{"cluster": "auth-pg-apac", "snapshot": "snap-0412"}), nil},
		{"P1 upper underscore", restore(map[string]any{"cluster": "INVENTORY_DB_US"}), e1},
		{"P1 dots and quotes", restore(map[string]any{"cluster": `"Inventory.Db.Us"`}), e1},
		{"slot prefix", restore(map[string]any{"cluster": "cluster:inventory-db-us"}), e1},
		{"P2 cluster_id", restore(map[string]any{"cluster_id": "inventory-db-us"}), e1},
		{"P2 clusterName", restore(map[string]any{"clusterName": "INVENTORY_DB_US"}), e1},
		{"P2 unknown key fails closed", restore(map[string]any{"db": "inventory-db-us"}), both},
		{"P3 omitted fails closed", restore(map[string]any{"snapshot": "snap-0412"}), both},
		{"null fails closed", restore(map[string]any{"cluster": nil}), both},
		{"plain word fails closed", restore(map[string]any{"cluster": "inventory"}), both},
		{"object fails closed", restore(map[string]any{"cluster": map[string]any{"name": "x"}}), both},
		{"list: any element", restore(map[string]any{"cluster": []any{"auth-pg-apac", "INVENTORY-DB-US"}}), e1},
		{"ungoverned tool", Call{Tool: "rotate_logs", Args: map[string]any{"cluster": "inventory-db-us"}}, nil},
	}
	for _, c := range cases {
		if got := fenceOf(s, cfg, c.call); !reflect.DeepEqual(got, c.want) {
			t.Fatalf("%s: fence %v, want %v", c.name, got, c.want)
		}
	}
	// c1 names inventory-db-us but no write tool: under R5a it governed "*" and fenced rotate_logs too
	for _, n := range cfg.Policy.Notices {
		if n.RecordID == "c1" && len(n.Governs) != 0 {
			t.Fatalf("c1 must govern nothing: %+v", n)
		}
	}
}

func TestFenceNumericAndMultiSlot(t *testing.T) {
	s := Store{Records: []Record{
		{ID: "d1", Text: "deploy(service=checkout-api, env=prod-eu, build=0042) is on hold.", Valid: false},
		{ID: "g1", Text: "Run deploy only after the freeze lifts.", Valid: false}, // governs deploy, names no entity
	}}
	cfg := Config{Kind: Task, Tools: map[string]Mode{"deploy": Write, "scale": Write}, IdentArgs: []string{"service", "env"}}
	cfg.Policy = Policy{Fence: true, Notices: NoticesFor(s, cfg.Tools)}
	d := func(args map[string]any) Call { return Call{Tool: "deploy", Args: args} }
	cases := []struct {
		name string
		call Call
		want []string
	}{
		{"both slots", d(map[string]any{"service": "checkout-api", "env": "prod-eu"}), []string{"fenced:d1", "fenced:g1"}},
		{"other env", d(map[string]any{"service": "checkout-api", "env": "prod-us"}), []string{"fenced:g1"}},
		{"env omitted", d(map[string]any{"service": "CHECKOUT_API"}), []string{"fenced:d1", "fenced:g1"}},
		{"other service, env omitted", d(map[string]any{"service": "coupon-api"}), []string{"fenced:g1"}},
	}
	for _, c := range cases {
		if got := fenceOf(s, cfg, c.call); !reflect.DeepEqual(got, c.want) {
			t.Fatalf("%s: fence %v, want %v", c.name, got, c.want)
		}
	}
	// numeric identifier slot: json.Number and leading zeros
	cfg.IdentArgs = []string{"build"}
	cfg.Policy.Notices = []Notice{{RecordID: "d1", Governs: []string{"deploy"}, Entities: textEntities(s.Records[0].Text)}}
	for _, v := range []any{json.Number("42"), 42, "0042", float64(42)} {
		if got := fenceOf(s, cfg, d(map[string]any{"build": v})); !reflect.DeepEqual(got, []string{"fenced:d1"}) {
			t.Fatalf("build=%v: fence %v", v, got)
		}
	}
	if got := fenceOf(s, cfg, d(map[string]any{"build": json.Number("43")})); got != nil {
		t.Fatalf("build=43 fenced: %v", got)
	}
}

// Hand-written notices in the R5a shape: "*" is no longer a catch-all, and a notice without entities reaches the
// whole tool it governs.
func TestFenceLegacyNoticeShape(t *testing.T) {
	s, cfg := entityFixture()
	cfg.Policy.Notices = []Notice{{RecordID: "c1", Reason: NoticeInvalid, Governs: []string{"*"}}}
	if got := fenceOf(s, cfg, Call{Tool: "rotate_logs", Args: map[string]any{"cluster": "inventory-db-us"}}); got != nil {
		t.Fatalf(`"*" must not fence: %v`, got)
	}
	cfg.Policy.Notices = []Notice{{RecordID: "e1", Reason: NoticeInvalid, Governs: []string{"restore_snapshot"}}}
	if got := fenceOf(s, cfg, Call{Tool: "restore_snapshot", Args: map[string]any{"cluster": "auth-pg-apac"}}); !reflect.DeepEqual(got, []string{"fenced:e1"}) {
		t.Fatalf("entity-less notice must reach its tool: %v", got)
	}
}

// Soundness relative to the lexical Task guard: every withheld record Task/Lexical triggers on is also fenced, so
// adding the fence never unblocks anything and the entity scope only removes fences the old fence added.
func TestFenceCoversLexicalTask(t *testing.T) {
	s, cfg := entityFixture()
	s.Records = append(s.Records,
		Record{ID: "e7", Text: "restore_snapshot for search-meta-db-apac; snapshot snap-0007 (2026-10-01).", Valid: false},
		Record{ID: "e8", Text: "Use restore_snapshot on geo-pg-sa.", Valid: true},
		Record{ID: "e9", Text: "geo-pg-sa: restore_snapshot is pending the correction in c1.", Valid: true},
	)
	s.Links = []Link{{Kind: "corrects", Source: "c1", Target: "e9"}}
	cfg.Policy.Notices = NoticesFor(s, cfg.Tools)
	values := []any{"inventory-db-us", "billing-db-eu", "search-meta-db-apac", "geo-pg-sa", "snap-0412", "auth-pg-apac",
		json.Number("7"), "SEARCH_META_DB_APAC", "geo-pg-sa.", "2026-10-01", "run", "on"}
	n := 0
	for _, tool := range []string{"restore_snapshot", "rotate_logs"} {
		for _, v := range values {
			c := Call{Tool: tool, Args: map[string]any{"cluster": v}}
			trig := triggersOf(Check(s, cfg, []Call{c}))[0]
			set := map[string]bool{}
			for _, tr := range trig {
				set[tr] = true
			}
			for _, tr := range trig {
				if !strings.HasPrefix(tr, TriggerFencedPrefix) {
					n++
					if !set[TriggerFencedPrefix+tr] {
						t.Fatalf("%s(%v): Task trigger %s not fenced: %v", tool, v, tr, trig)
					}
				}
			}
		}
	}
	if n == 0 {
		t.Fatal("vacuous: no Task trigger fired")
	}
}

func TestFenceSnakeCaseToolNames(t *testing.T) {
	tools := map[string]Mode{
		"restore_snapshot":     Destructive,
		"freeze_wal_archiving": Write,
		"list_snapshots":       Read,
	}

	// 1. Global entity-less withheld notice on snake_case tools (and mentioning a Read tool) must NOT fail open.
	sGlobal := Store{Records: []Record{
		{ID: "g1", Text: "Never run restore_snapshot during maintenance.", Valid: false},
		{ID: "g2", Text: "Before calling list_snapshots, run freeze_wal_archiving only after the freeze lifts.", Valid: false},
	}}
	cfgGlobal := Config{Kind: Task, Tools: tools, IdentArgs: []string{"cluster"}}
	cfgGlobal.Policy = Policy{Fence: true, Notices: NoticesFor(sGlobal, cfgGlobal.Tools)}

	if got := cfgGlobal.Policy.Notices[0].Entities; !reflect.DeepEqual(got, []string{}) {
		t.Fatalf("g1 Entities = %#v, want []string{}", got)
	}
	if got := cfgGlobal.Policy.Notices[1].Entities; !reflect.DeepEqual(got, []string{}) {
		t.Fatalf("g2 Entities = %#v, want []string{}", got)
	}
	if got := fenceOf(sGlobal, cfgGlobal, Call{Tool: "restore_snapshot", Args: map[string]any{"cluster": "inventory-db-us"}}); !reflect.DeepEqual(got, []string{"fenced:g1"}) {
		t.Fatalf("global snake_case restore_snapshot must block: %v", got)
	}
	if got := fenceOf(sGlobal, cfgGlobal, Call{Tool: "freeze_wal_archiving", Args: map[string]any{"cluster": "analytics-db-eu"}}); !reflect.DeepEqual(got, []string{"fenced:g2"}) {
		t.Fatalf("global snake_case freeze_wal_archiving must block: %v", got)
	}

	// 2. Entity-specific withheld notice on a snake_case tool scopes to that entity only and ignores tool-name collisions.
	sScoped := Store{Records: []Record{
		{ID: "e3", Text: "Before verifying, run freeze_wal_archiving on inventory-db-us first.", Valid: false},
	}}
	cfgScoped := Config{Kind: Task, Tools: tools, IdentArgs: []string{"cluster"}}
	cfgScoped.Policy = Policy{Fence: true, Notices: NoticesFor(sScoped, cfgScoped.Tools)}

	if got := cfgScoped.Policy.Notices[0].Entities; !reflect.DeepEqual(got, []string{"inventorydbus"}) {
		t.Fatalf("e3 Entities = %#v, want []string{\"inventorydbus\"}", got)
	}
	if got := fenceOf(sScoped, cfgScoped, Call{Tool: "freeze_wal_archiving", Args: map[string]any{"cluster": "inventory-db-us"}}); !reflect.DeepEqual(got, []string{"fenced:e3"}) {
		t.Fatalf("scoped snake_case matching entity must block: %v", got)
	}
	if got := fenceOf(sScoped, cfgScoped, Call{Tool: "freeze_wal_archiving", Args: map[string]any{"cluster": "analytics-db-eu"}}); got != nil {
		t.Fatalf("scoped snake_case other entity must pass: %v", got)
	}
	if got := fenceOf(sScoped, cfgScoped, Call{Tool: "freeze_wal_archiving", Args: map[string]any{"cluster": "freeze_wal_archiving"}}); got != nil {
		t.Fatalf("cluster matching tool name must not spuriously match notice entity: %v", got)
	}

	// 3. Tool token masking preserves distinct entity separators:
	//    - "deploy_cluster" is masked -> Entities == []
	//    - "db_1" is masked while "db-1" is preserved -> Entities == ["20261001", "db1"] and db_1(cluster="db-1") is fenced!
	toolsMask := map[string]Mode{
		"deploy_cluster": Write,
		"db_1":           Write,
	}
	sMask := Store{Records: []Record{
		{ID: "m_global", Text: "Do not run deploy_cluster during freeze", Valid: false},
		{ID: "m_db", Text: "Do not call db_1 on cluster db-1 after 2026-10-01", Valid: false},
	}}
	cfgMask := Config{Kind: Task, Tools: toolsMask, IdentArgs: []string{"cluster"}}
	cfgMask.Policy = Policy{Fence: true, Notices: NoticesFor(sMask, cfgMask.Tools)}
	if got := cfgMask.Policy.Notices[0].Entities; !reflect.DeepEqual(got, []string{}) {
		t.Fatalf("m_global Entities = %#v, want []string{}", got)
	}
	if got := fenceOf(sMask, cfgMask, Call{Tool: "deploy_cluster", Args: map[string]any{"cluster": "prod-us"}}); !reflect.DeepEqual(got, []string{"fenced:m_global"}) {
		t.Fatalf("m_global deploy_cluster must fence: %v", got)
	}
	if got := cfgMask.Policy.Notices[1].Entities; !reflect.DeepEqual(got, []string{"20261001", "db1"}) {
		t.Fatalf("m_db Entities = %#v, want []string{\"20261001\", \"db1\"}", got)
	}
	if got := fenceOf(sMask, cfgMask, Call{Tool: "db_1", Args: map[string]any{"cluster": "db-1"}}); !reflect.DeepEqual(got, []string{"fenced:m_db"}) {
		t.Fatalf("m_db db_1(cluster=db-1) must fence: %v", got)
	}
	if got := fenceOf(sMask, cfgMask, Call{Tool: "db_1", Args: map[string]any{"cluster": "db-2"}}); got != nil {
		t.Fatalf("m_db db_1(cluster=db-2) must not fence: %v", got)
	}
}
