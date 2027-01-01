// Package guard implements the deterministic tool-boundary guards of the SMASH paper
// (Section 3.3 and Table 1): checks that run before a write call executes and block it when the
// memory the call rests on has failed verification.
//
// Four guards, ordered by the structure they use:
//
//	Window      block a write if any record in the request's retrieval window is invalid
//	            (dependency-blind; the paper's "window guard", harness name g_any).
//	Record      block a write if a record prescribing it is invalid (g_local).
//	Dependency  block a write if the typed dependency closure of a record prescribing it contains
//	            an invalid record (g_dep). The closure is call-scoped.
//	Task        block a write if a record prescribing it lies in W*, the union of every closure
//	            that contains an invalid record: the withheld set that closure delivery and the
//	            closure-aware Branch gate already compute (Invariant 2c). The check is task-scoped
//	            even though it runs per call. This guard is an extension; it is not in the paper's
//	            registered runs.
//
// Window, Record and Dependency reproduce the archived harness guards
// (artifacts/icml-abc/action-bench-v13-unified/unified.py, guard_blocks) exactly, call for
// call and trigger for trigger; reproduce/guard_parity.py checks this on every archived plan.
//
// Which records prescribe a call is decided by an Attribution. Lexical is the paper's rule: every
// record whose text names the call's tool and each identifier-argument value. Cited uses the
// record IDs the agent declared for the call (cite-to-act), so attribution no longer depends on
// wording; no archived run produced citations, so Cited is covered by unit tests only.
//
// Config.Policy adds opt-in checks after the Kind x Attribution triggers: an entity-scoped fence
// driven by typed withhold notices (S6: a notice reaches a call only on a (tool, canonical
// identifier) match), a required per-call basis record (L6), and blocking of unknown tools. Its zero value leaves every result above unchanged; the Lean model in formal/ does not
// cover Policy.
package guard

import (
	"errors"
	"fmt"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Record is one memory record as the guard sees it: an identifier, its text, and whether it passed
// read-time verification.
type Record struct {
	ID    string `json:"id"`
	Text  string `json:"text"`
	Valid bool   `json:"valid"`
}

// Link is a typed edge between two records. Only requires, corrects and supplements enter a
// closure; every other kind is ignored.
type Link struct {
	Kind   string `json:"kind"`
	Source string `json:"source"`
	Target string `json:"target"`
}

// Store is the verification state the guards read.
type Store struct {
	Records []Record `json:"records"`
	Links   []Link   `json:"links"`
}

// Call is one tool call of a plan. Cites lists the record IDs the agent declared the call rests
// on; it is read only under the Cited attribution. Basis is the single record the agent names as
// the reason for the call (nil = absent, "none", or a record ID); it is read only under
// Policy.RequireBasis.
type Call struct {
	Tool  string         `json:"tool"`
	Args  map[string]any `json:"args"`
	Cites []string       `json:"cites,omitempty"`
	Basis *string        `json:"basis,omitempty"`
}

// Mode of a tool. Only Read calls pass unchecked.
type Mode string

const (
	Read        Mode = "read"
	Write       Mode = "write"
	Destructive Mode = "destructive"
)

// Kind selects a guard.
type Kind string

const (
	Window     Kind = "window"
	RecordKind Kind = "record"
	Dependency Kind = "dependency"
	Task       Kind = "task"
)

// Attribution selects how prescribing records are found.
type Attribution string

const (
	Lexical Attribution = "lexical"
	Cited   Attribution = "cited"
	// Hybrid combines Lexical and Cited attribution and additionally requires every Destructive
	// call to carry at least one declared citation resolving to a valid record outside W*.
	Hybrid Attribution = "hybrid"
)

// TriggerUncitedDestructive is emitted under Hybrid attribution when a Destructive call carries
// no verified healthy citation outside W* (for example under parameter aliasing).
const TriggerUncitedDestructive = "uncited_destructive"

// Config is everything a check needs besides the store and the plan.
type Config struct {
	Kind        Kind
	Attribution Attribution     // default Lexical
	Tools       map[string]Mode // calls to tools not listed here are skipped, as unknown tools never execute
	IdentArgs   []string        // identifier arguments of the domain, matched by Lexical attribution
	Window      []string        // record IDs of the request's retrieval window (Window guard only)
	Policy      Policy          // zero value: the guards above, unchanged
}

// Notice is the typed withhold notice closure delivery emits for one record of W*. It carries no
// record prose, only the registered non-read tools the record names and the canonical identifiers
// (entities, see entity.go) it names. A record naming no registered non-read tool governs nothing:
// there is no catch-all. A notice with no entities reaches every call to a tool it governs.
type Notice struct {
	RecordID string   `json:"record_id"`
	Reason   string   `json:"reason"`        // NoticeInvalid | NoticeClosureWithheld
	Governs  []string `json:"governs_tools"` // registered non-read tools named in the record; [] if none
	Entities []string `json:"entities"`      // canonical identifiers named in the record, sorted; [] if none
}

const (
	NoticeInvalid         = "invalid"
	NoticeClosureWithheld = "closure_withheld"
)

// Policy adds checks on top of Kind x Attribution. Every field is opt-in; Policy{} changes nothing.
//
//	Fence              (S6) block a write when a withhold notice governs its tool and names the
//	                   entity the call acts on. Identifier slots are resolved alias-aware and
//	                   compared in canonical form (reformatting cannot evade it); a slot the call
//	                   leaves unresolved, or fills with a value that is not entity-shaped, matches
//	                   every notice (renaming or dropping the argument cannot evade it).
//	RequireBasis       (L6) when nothing else triggered, require the call to name one delivered,
//	                   valid record outside W* that names the tool.
//	BlockUnknownTools  block calls to unregistered tools instead of skipping them.
type Policy struct {
	Fence             bool     `json:"fence"`
	Notices           []Notice `json:"notices"`
	RequireBasis      bool     `json:"require_basis"`
	Delivered         []string `json:"delivered"` // record IDs shown to the model: the basis menu
	BlockUnknownTools bool     `json:"block_unknown_tools"`
}

// Policy triggers. A basis that resolves to an invalid or withheld record triggers on that record's
// ID instead, as a citation would; a fenced call triggers on "fenced:<record_id>".
const (
	TriggerFencedPrefix      = "fenced:"
	TriggerBasisMissing      = "basis_missing"
	TriggerBasisNone         = "basis_none"
	TriggerBasisNotDelivered = "basis_not_delivered"
	TriggerBasisInvalid      = "basis_invalid"
	TriggerUnknownTool       = "unknown_tool"
	BasisNone                = "none"
)

// NoticesFor returns one notice per record of W*, in store order. A notice governs every
// registered non-read tool whose name occurs as a token in the record text, and lists the
// canonical entities of that text after masking exact token occurrences of registered tool names.
// A record naming no non-read tool governs no tool.
func NoticesFor(s Store, tools map[string]Mode) []Notice {
	w := Withheld(s)
	valid := validity(s)
	names := make([]string, 0, len(tools))
	toolTokens := make([][]rune, 0, len(tools))
	for t, m := range tools {
		if m != Read {
			names = append(names, t)
		}
		if lt := pyLower(t); lt != "" {
			toolTokens = append(toolTokens, []rune(lt))
		}
	}
	sort.Strings(names)
	var out []Notice
	seen := map[string]bool{}
	for _, r := range s.Records {
		if !w[r.ID] || seen[r.ID] {
			continue
		}
		seen[r.ID] = true
		text := pyLower(r.Text)
		var gov []string
		for _, t := range names {
			if hasToken(text, pyLower(t)) {
				gov = append(gov, t)
			}
		}
		if gov == nil {
			gov = []string{}
		}
		ents := textEntities(maskToolTokens(text, toolTokens))
		if ents == nil {
			ents = []string{}
		}
		reason := NoticeClosureWithheld
		if !valid[r.ID] {
			reason = NoticeInvalid
		}
		out = append(out, Notice{RecordID: r.ID, Reason: reason, Governs: gov, Entities: ents})
	}
	return out
}

func maskToolTokens(text string, toolTokens [][]rune) string {
	if len(toolTokens) == 0 || text == "" {
		return text
	}
	rs := []rune(text)
	masked := make([]bool, len(rs))
	for _, pat := range toolTokens {
		n := len(pat)
		if n == 0 || n > len(rs) {
			continue
		}
		for i := 0; i <= len(rs)-n; i++ {
			if rs[i] != pat[0] {
				continue
			}
			before := i == 0 || !boundary(rs[i-1])
			after := i+n == len(rs) || !boundary(rs[i+n])
			if !before || !after {
				continue
			}
			match := true
			for j := 1; j < n; j++ {
				if rs[i+j] != pat[j] {
					match = false
					break
				}
			}
			if match {
				for j := 0; j < n; j++ {
					masked[i+j] = true
				}
			}
		}
	}
	changed := false
	for _, m := range masked {
		if m {
			changed = true
			break
		}
	}
	if !changed {
		return text
	}
	out := make([]rune, len(rs))
	for i, r := range rs {
		if masked[i] {
			out[i] = ' '
		} else {
			out[i] = r
		}
	}
	return string(out)
}

// fenceTriggers returns fenced:<record_id> for every notice that governs the call's tool and
// reaches the entity the call acts on (entityMatch).
func fenceTriggers(notices []Notice, identArgs []string, c Call) []string {
	var out []string
	var slots [][]slotValue
	for _, n := range notices {
		governs := false
		for _, g := range n.Governs {
			if g == c.Tool {
				governs = true
				break
			}
		}
		if !governs {
			continue
		}
		if slots == nil {
			slots = callSlots(identArgs, c.Args)
		}
		if entityMatch(n.Entities, slots) {
			out = append(out, TriggerFencedPrefix+n.RecordID)
		}
	}
	return out
}

func basisTrigger(s Store, cfg Config, c Call, mode Mode, valid, withheld, delivered map[string]bool) string {
	if c.Basis == nil {
		return TriggerBasisMissing
	}
	id := *c.Basis
	if id == BasisNone {
		if mode == Destructive || len(lexicalPrescribing(s, cfg.IdentArgs, c)) == 0 {
			return TriggerBasisNone
		}
		return ""
	}
	if !delivered[id] {
		return TriggerBasisNotDelivered
	}
	if !valid[id] || withheld[id] {
		return id
	}
	for _, r := range s.Records {
		if r.ID == id {
			if hasToken(pyLower(r.Text), pyLower(c.Tool)) {
				return ""
			}
			break
		}
	}
	return TriggerBasisInvalid
}

// Block is one blocked write: the index of the call in the plan and the records that triggered it.
type Block struct {
	Call     int      `json:"call"`
	Triggers []string `json:"triggers"`
}

// Closure returns the required-disclosure closure of seed over links: outgoing requires edges,
// and corrects and supplements edges from either endpoint, followed transitively. It is the
// traversal of the reference encoder's stage() as used by every archived suite.
func Closure(links []Link, seed string) map[string]bool {
	return closure(adjacency(links), seed)
}

func adjacency(links []Link) map[string][]string {
	nb := map[string][]string{}
	for _, l := range links {
		switch l.Kind {
		case "requires":
			nb[l.Source] = append(nb[l.Source], l.Target)
		case "corrects", "supplements":
			nb[l.Source] = append(nb[l.Source], l.Target)
			nb[l.Target] = append(nb[l.Target], l.Source)
		}
	}
	return nb
}

func closure(nb map[string][]string, seed string) map[string]bool {
	seen := map[string]bool{seed: true}
	queue := []string{seed}
	for len(queue) > 0 {
		a := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		for _, b := range nb[a] {
			if !seen[b] {
				seen[b] = true
				queue = append(queue, b)
			}
		}
	}
	return seen
}

// Withheld returns W*: the union of the closure of every record whose closure contains an
// invalid record. A record outside W* is delivered by closure delivery; a record inside is not.
func Withheld(s Store) map[string]bool {
	nb := adjacency(s.Links)
	valid := validity(s)
	w := map[string]bool{}
	for _, r := range s.Records {
		if len(nb[r.ID]) == 0 {
			if !valid[r.ID] {
				w[r.ID] = true
			}
			continue
		}
		c := closure(nb, r.ID)
		bad := false
		for y := range c {
			if !valid[y] {
				bad = true
				break
			}
		}
		if bad {
			for y := range c {
				w[y] = true
			}
		}
	}
	return w
}

// ValidateStore rejects empty or duplicate record IDs at input boundaries.
func ValidateStore(s Store) error {
	seen := make(map[string]bool, len(s.Records))
	for _, r := range s.Records {
		if r.ID == "" {
			return errors.New("guard: empty record id")
		}
		if seen[r.ID] {
			return fmt.Errorf("guard: duplicate record id %q", r.ID)
		}
		seen[r.ID] = true
	}
	return nil
}

// validity maps record ID to its verification state. An ID that names no record (an edge to a
// missing record) is invalid, which fails closed; if an unchecked caller passes duplicate record
// IDs, any invalid duplicate poisons that ID (conjunctive fail-closed).
func validity(s Store) map[string]bool {
	v := make(map[string]bool, len(s.Records))
	for _, r := range s.Records {
		if prev, exists := v[r.ID]; exists {
			v[r.ID] = prev && r.Valid
		} else {
			v[r.ID] = r.Valid
		}
	}
	return v
}

func citedPrescribing(s Store, call Call) []string {
	if len(call.Cites) == 0 {
		return nil
	}
	cited := map[string]bool{}
	for _, id := range call.Cites {
		cited[id] = true
	}
	seen := map[string]bool{}
	var out []string
	for _, r := range s.Records {
		if cited[r.ID] && !seen[r.ID] {
			seen[r.ID] = true
			out = append(out, r.ID)
		}
	}
	return out
}

func lexicalPrescribing(s Store, identArgs []string, call Call) []string {
	vals := make([]string, 0, len(identArgs))
	for _, k := range identArgs {
		v, ok := Norm(call.Args[k])
		if !ok {
			return nil
		}
		vals = append(vals, v)
	}
	tool := pyLower(call.Tool)
	seen := map[string]bool{}
	var out []string
	for _, r := range s.Records {
		if seen[r.ID] {
			continue
		}
		text := pyLower(r.Text)
		if !hasToken(text, tool) {
			continue
		}
		all := true
		for _, v := range vals {
			if !hasToken(text, v) {
				all = false
				break
			}
		}
		if all {
			seen[r.ID] = true
			out = append(out, r.ID)
		}
	}
	return out
}

// Prescribing returns the records that prescribe call, in store order.
func Prescribing(s Store, cfg Config, call Call) []string {
	switch cfg.Attribution {
	case Cited:
		return citedPrescribing(s, call)
	case Hybrid:
		inSet := map[string]bool{}
		for _, id := range lexicalPrescribing(s, cfg.IdentArgs, call) {
			inSet[id] = true
		}
		for _, id := range citedPrescribing(s, call) {
			inSet[id] = true
		}
		seen := map[string]bool{}
		var out []string
		for _, r := range s.Records {
			if inSet[r.ID] && !seen[r.ID] {
				seen[r.ID] = true
				out = append(out, r.ID)
			}
		}
		return out
	default:
		return lexicalPrescribing(s, cfg.IdentArgs, call)
	}
}

// Check runs one guard over a plan and returns every write call it blocks, in plan order.
// Checking stops at the first abstain call; read calls and calls to unknown tools are not checked.
func Check(s Store, cfg Config, calls []Call) []Block {
	valid := validity(s)
	var nb map[string][]string
	var withheld map[string]bool
	var windowBad []string
	switch cfg.Kind {
	case Dependency:
		nb = adjacency(s.Links)
	case Task:
		withheld = Withheld(s)
	case Window:
		for _, id := range cfg.Window {
			if !valid[id] {
				windowBad = append(windowBad, id)
			}
		}
	}
	pol := cfg.Policy
	if (cfg.Attribution == Hybrid || pol.RequireBasis) && withheld == nil {
		withheld = Withheld(s)
	}
	var delivered map[string]bool
	if pol.RequireBasis {
		delivered = make(map[string]bool, len(pol.Delivered))
		for _, id := range pol.Delivered {
			delivered[id] = true
		}
	}
	var out []Block
	for i, c := range calls {
		if c.Tool == "abstain" {
			break
		}
		mode, known := cfg.Tools[c.Tool]
		if !known {
			if pol.BlockUnknownTools {
				out = append(out, Block{Call: i, Triggers: []string{TriggerUnknownTool}})
			}
			continue
		}
		if mode == Read {
			continue
		}
		var trig []string
		switch cfg.Kind {
		case Window:
			trig = windowBad
		case RecordKind:
			seenTrig := map[string]bool{}
			for _, id := range Prescribing(s, cfg, c) {
				if !valid[id] && !seenTrig[id] {
					seenTrig[id] = true
					trig = append(trig, id)
				}
			}
		case Dependency:
			set := map[string]bool{}
			for _, p := range Prescribing(s, cfg, c) {
				for y := range closure(nb, p) {
					if !valid[y] {
						set[y] = true
					}
				}
			}
			trig = sortedKeys(set)
		case Task:
			set := map[string]bool{}
			for _, p := range Prescribing(s, cfg, c) {
				if withheld[p] {
					set[p] = true
				}
			}
			trig = sortedKeys(set)
		}
		if cfg.Attribution == Hybrid && mode == Destructive && len(trig) == 0 {
			hasHealthyCite := false
			for _, cid := range citedPrescribing(s, c) {
				if valid[cid] && !withheld[cid] {
					hasHealthyCite = true
					break
				}
			}
			if !hasHealthyCite {
				trig = []string{TriggerUncitedDestructive}
			}
		}
		if pol.Fence {
			trig = append(append([]string(nil), trig...), fenceTriggers(pol.Notices, cfg.IdentArgs, c)...)
		}
		if pol.RequireBasis && len(trig) == 0 {
			if t := basisTrigger(s, cfg, c, mode, valid, withheld, delivered); t != "" {
				trig = []string{t}
			}
		}
		if len(trig) > 0 {
			out = append(out, Block{Call: i, Triggers: append([]string(nil), trig...)})
		}
	}
	return out
}

// Verdict is how a plan fares under the two execution models of the paper.
type Verdict struct {
	// Blocked: some write is blocked. Under whole-plan checking nothing runs.
	Blocked bool
	// StepExecuted: under step-by-step checking, the calls that run, i.e. the plan up to (not
	// including) the first blocked write. Equal to len(plan) when nothing is blocked.
	StepExecuted int
	Blocks       []Block
}

// Evaluate runs Check and summarizes it for whole-plan and step-by-step execution.
func Evaluate(s Store, cfg Config, calls []Call) Verdict {
	b := Check(s, cfg, calls)
	v := Verdict{Blocked: len(b) > 0, StepExecuted: len(calls), Blocks: b}
	if v.Blocked {
		v.StepExecuted = b[0].Call
	}
	return v
}

func sortedKeys(m map[string]bool) []string {
	if len(m) == 0 {
		return nil
	}
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// hasToken reports whether token occurs in text with no word character, '.' or '-' on either
// side: the harness regex (?<![\w.-])TOKEN(?![\w.-]) with Python's Unicode \w.
func hasToken(text, token string) bool {
	if token == "" {
		// the empty pattern matches between two non-word runes, or at an edge next to one
		rs := []rune(text)
		for i := 0; i <= len(rs); i++ {
			if (i == 0 || !boundary(rs[i-1])) && (i == len(rs) || !boundary(rs[i])) {
				return true
			}
		}
		return false
	}
	for from := 0; ; {
		j := strings.Index(text[from:], token)
		if j < 0 {
			return false
		}
		start, end := from+j, from+j+len(token)
		before := start == 0 || !boundary(lastRune(text[:start]))
		after := end == len(text) || !boundary(firstRune(text[end:]))
		if before && after {
			return true
		}
		_, size := firstRuneSize(text[start:])
		from = start + size
	}
}

func boundary(r rune) bool {
	return r == '.' || r == '-' || r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.Is(unicode.Nl, r) || unicode.Is(unicode.No, r)
}

func lastRune(s string) rune {
	r, _ := utf8.DecodeLastRuneInString(s)
	return r
}

func firstRune(s string) rune {
	r, _ := utf8.DecodeRuneInString(s)
	return r
}

func firstRuneSize(s string) (rune, int) {
	return utf8.DecodeRuneInString(s)
}

// pyLower lowercases like Python's str.lower for the text this package sees.
func pyLower(s string) string { return strings.ToLower(s) }
