package main

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/buildsense-ai/pledge-mem/core/guard"
)

func TestRunCLIStream(t *testing.T) {
	lines := []string{
		// 0. Valid dependency block via lexical attribution (default when omitted)
		`{"store":{"records":[{"id":"e1","text":"Run restore_snapshot on db-1 now","valid":true},{"id":"e2","text":"stale","valid":false}],"links":[{"kind":"requires","source":"e1","target":"e2"}]},"kind":"dependency","tools":{"restore_snapshot":"write"},"ident_args":["cluster"],"calls":[{"tool":"restore_snapshot","args":{"cluster":"db-1"}}]}`,
		// 1. Valid policy fence with auto-computed NoticesFor
		`{"store":{"records":[{"id":"e1","text":"Run restore_snapshot on db-1 now","valid":false}],"links":[]},"kind":"window","window":[],"tools":{"restore_snapshot":"write"},"ident_args":["cluster"],"policy":{"fence":true},"calls":[{"tool":"restore_snapshot","args":{"cluster":"DB_1"}}]}`,
		// 2. Malformed JSON line
		`{not-json`,
		// 3. Invalid kind enum
		`{"store":{"records":[],"links":[]},"kind":"bogus"}`,
		// 4. Invalid attribution enum
		`{"store":{"records":[],"links":[]},"kind":"task","attribution":"bogus"}`,
		// 5. Duplicate record ID (invalid then valid)
		`{"store":{"records":[{"id":"e1","text":"x","valid":false},{"id":"e1","text":"x","valid":true}],"links":[]},"kind":"record","attribution":"cited","tools":{"w":"write"},"calls":[{"tool":"w","cites":["e1"]}]}`,
		// 6. Empty record ID
		`{"store":{"records":[{"id":"","text":"x","valid":true}],"links":[]},"kind":"task"}`,
		// 7. Healthy write allowed after error lines (stream recovery)
		`{"store":{"records":[{"id":"e1","text":"Run restore_snapshot on db-1.","valid":true}],"links":[]},"kind":"task","tools":{"restore_snapshot":"write"},"ident_args":["cluster"],"calls":[{"tool":"restore_snapshot","args":{"cluster":"db-1"}}]}`,
	}
	var out bytes.Buffer
	if err := run(strings.NewReader(strings.Join(lines, "\n")+"\n"), &out); err != nil {
		t.Fatalf("run returned error: %v", err)
	}
	rawLines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(rawLines) != len(lines) {
		t.Fatalf("got %d output lines, want %d:\n%s", len(rawLines), len(lines), out.String())
	}
	decode := func(i int) response {
		t.Helper()
		var r response
		if err := json.Unmarshal([]byte(rawLines[i]), &r); err != nil {
			t.Fatalf("line %d unmarshal: %v", i, err)
		}
		return r
	}

	r0 := decode(0)
	if !r0.Blocked || r0.StepExecuted != 0 || r0.Error != "" || !reflect.DeepEqual(r0.Blocks, []guard.Block{{Call: 0, Triggers: []string{"e2"}}}) {
		t.Errorf("line 0 = %+v", r0)
	}
	r1 := decode(1)
	if !r1.Blocked || r1.Error != "" || !reflect.DeepEqual(r1.Blocks, []guard.Block{{Call: 0, Triggers: []string{"fenced:e1"}}}) {
		t.Errorf("line 1 = %+v", r1)
	}
	for _, idx := range []int{2, 3, 4, 5, 6} {
		ri := decode(idx)
		if ri.Error == "" || ri.Blocked {
			t.Errorf("line %d expected non-empty error and blocked=false, got %+v", idx, ri)
		}
	}
	r7 := decode(7)
	if r7.Blocked || r7.StepExecuted != 1 || r7.Error != "" || len(r7.Blocks) != 0 {
		t.Errorf("line 7 = %+v", r7)
	}
}
