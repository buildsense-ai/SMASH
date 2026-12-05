package guard

import (
	"encoding/json"
	"sort"
	"strings"
	"unicode"
)

// Entity canonicalisation for the S6 fence. Everything here is deterministic string handling: no
// model, no store lookup, no randomness.
//
// An identifier is entity-shaped when, after trimming whitespace, quotes and edge separators, it is
// one run of token runes (the runes boundary() counts as part of a word, so the same class the
// lexical guard's hasToken uses) and it contains a digit or an internal '-', '_' or '.'. Its
// canonical form is that run lowercased with every '-', '_' and '.' removed, and leading zeros
// dropped from an all-digit form:
//
//	inventory-db-us, INVENTORY_DB_US, Inventory.Db.Us  ->  inventorydbus
//	snap-0412., "snap_0412"                             ->  snap0412
//	007                                                 ->  7
//
// A record's entities are the canonical forms of its entity-shaped runs. A lexical token match of
// an entity-shaped value v in a text is always a whole run of that text, so canon(v) is among the
// text's entities: the fence never misses a record the lexical Task guard attributes to the call.
// A value that is not entity-shaped (a plain word, a phrase with spaces, a boolean, an object)
// cannot be represented as an entity, so its slot matches every notice (fails closed).

// canonIdent returns the canonical entity form of s and whether s is entity-shaped.
func canonIdent(s string) (string, bool) {
	s = strings.TrimFunc(s, unicode.IsSpace)
	s = strings.Trim(s, "\"'`")
	s = strings.Trim(s, "-_.")
	if s == "" {
		return "", false
	}
	var b strings.Builder
	digit, allDigit, sep := false, true, false
	for _, r := range strings.ToLower(s) {
		switch {
		case r == '-' || r == '_' || r == '.':
			sep = true
		case boundary(r):
			if unicode.IsDigit(r) {
				digit = true
			} else {
				allDigit = false
			}
			b.WriteRune(r)
		default:
			return "", false
		}
	}
	c := b.String()
	if c == "" || !(digit || sep) {
		return "", false
	}
	if allDigit {
		c = strings.TrimLeft(c, "0")
		if c == "" {
			c = "0"
		}
	}
	return c, true
}

// textEntities returns the sorted canonical entities named in text.
func textEntities(text string) []string {
	set := map[string]bool{}
	start := -1
	flush := func(end int) {
		if start >= 0 {
			if c, ok := canonIdent(text[start:end]); ok {
				set[c] = true
			}
			start = -1
		}
	}
	for i, r := range text {
		if boundary(r) {
			if start < 0 {
				start = i
			}
		} else {
			flush(i)
		}
	}
	flush(len(text))
	return sortedKeys(set)
}

// canonKey maps an argument name to its slot: lowercased, letters and digits only, and one trailing
// "ids", "id", "name" or "key" dropped. cluster, cluster_id, clusterId, Cluster-Name -> cluster.
func canonKey(k string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(k) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
		}
	}
	c := b.String()
	for _, suf := range []string{"ids", "id", "name", "key"} {
		if len(c) > len(suf) && strings.HasSuffix(c, suf) {
			return c[:len(c)-len(suf)]
		}
	}
	return c
}

// slotValue is one candidate value of an identifier slot: its canonical forms, or shaped=false when
// it cannot be represented as an entity.
type slotValue struct {
	forms  []string
	shaped bool
}

// valueForms canonicalises one argument value for slot key. Strings are tried raw, with a leading
// "<slot>:" / "<slot>=" / "<slot>/" prefix removed, and in the lexical guard's Norm form; numbers in
// their Norm form; lists element by element.
func valueForms(slot string, v any) []slotValue {
	switch x := v.(type) {
	case nil:
		return nil
	case []any:
		var out []slotValue
		for _, e := range x {
			out = append(out, valueForms(slot, e)...)
		}
		return out
	case string:
		cands := []string{x}
		if i := strings.IndexAny(x, ":=/"); i > 0 && canonKey(x[:i]) == canonKey(slot) {
			cands = append(cands, x[i+1:])
		}
		if n, ok := Norm(x); ok {
			cands = append(cands, n)
		}
		return []slotValue{formsOf(cands)}
	case json.Number, float64, float32, int, int64:
		n, _ := Norm(x)
		return []slotValue{formsOf([]string{n})}
	default:
		return []slotValue{{}}
	}
}

func formsOf(cands []string) slotValue {
	var sv slotValue
	seen := map[string]bool{}
	for _, c := range cands {
		if f, ok := canonIdent(c); ok {
			sv.shaped = true
			if !seen[f] {
				seen[f] = true
				sv.forms = append(sv.forms, f)
			}
		}
	}
	return sv
}

// callSlots resolves every identifier argument of the domain on call args, alias-aware: an argument
// fills a slot when its name is the slot name or canonicalises to the same slot (cluster_id fills
// cluster). A slot no argument fills is nil: unresolved.
func callSlots(identArgs []string, args map[string]any) [][]slotValue {
	keys := make([]string, 0, len(args))
	for k := range args {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([][]slotValue, len(identArgs))
	for i, slot := range identArgs {
		if v, ok := args[slot]; ok && v != nil {
			out[i] = valueForms(slot, v)
			continue
		}
		ck := canonKey(slot)
		for _, k := range keys {
			if k != slot && canonKey(k) == ck {
				out[i] = append(out[i], valueForms(slot, args[k])...)
			}
		}
	}
	return out
}

// entityMatch reports whether a notice with entities ents reaches a call whose slots are slots.
// A notice that names no entity reaches every call to a tool it governs. Otherwise every slot must
// match: an unresolved slot or an unshaped value matches anything (fail closed), a shaped value
// matches when one of its forms is among the notice's entities.
func entityMatch(ents []string, slots [][]slotValue) bool {
	if len(ents) == 0 {
		return true
	}
	set := make(map[string]bool, len(ents))
	for _, e := range ents {
		set[e] = true
	}
	for _, vals := range slots {
		if len(vals) == 0 {
			continue
		}
		hit := false
		for _, sv := range vals {
			if !sv.shaped {
				hit = true
				break
			}
			for _, f := range sv.forms {
				if set[f] {
					hit = true
					break
				}
			}
			if hit {
				break
			}
		}
		if !hit {
			return false
		}
	}
	return true
}
