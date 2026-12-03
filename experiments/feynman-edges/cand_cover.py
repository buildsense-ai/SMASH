"""$0 upper bound: is the gold `corrects` target among Feynman's 8 selected candidates?
Faithful port of internal service store.RankFeynmanKnowledgeCandidates / SelectFeynmanKnowledgeCandidates (55077dfc).
Each benchmark record = one node; Quotes=[text]; Sources=[session_id]; CreatedMS=day; distinct Work."""
import json, re, sys, collections

def tokens(text, fixed):
    t = text.lower(); out = set()
    r = list(t)
    for i, ch in enumerate(r):
        if ord(ch) > 127 and i + 2 < len(r):
            out.add("".join(r[i:i+3]))
    if fixed:
        parts = re.split(r"[^a-z0-9]+", t)
    else:
        parts = []  # production predicate treats every rune as a separator (verified in Go)
    out |= {p for p in parts if len(p) >= 3}
    return out

def select(src, nodes, fixed):
    st = tokens(src["text"], fixed)
    def score(n): return len(st & tokens(n["text"], fixed))
    others = [n for n in nodes if n["nid"] != src["nid"]]
    # stable sort: score desc, created desc, id asc
    ranked = sorted(others, key=lambda n: n["nid"])
    ranked = sorted(ranked, key=lambda n: n["day"], reverse=True)
    ranked = sorted(ranked, key=score, reverse=True)
    out, used = [], set()
    for n in ranked:
        if n["session_id"] != src["session_id"] and n["nid"] not in used:
            out.append(n); used.add(n["nid"])
        if len(out) == 4: break
    for n in ranked:
        if len(out) == 8: break
        if n["nid"] not in used:
            out.append(n); used.add(n["nid"])
    return {n["nid"] for n in out}

def scenarios(path, variant=None):
    d = json.load(open(path))
    if variant:
        v = d["variants"][variant]; return v if isinstance(v, list) else list(v.values())
    for k in ("scenarios",):
        if k in d: v = d[k]; return v if isinstance(v, list) else list(v.values())
    raise SystemExit(f"no scenarios in {path}: {list(d)}")

def run(label, items):
    for fixed in (False, True):
        fwd = rev = either = tot = 0; req_fwd = req_tot = 0
        for sc in items:
            by = {n["nid"]: n for n in sc["nodes"]}
            for l in sc["links"]:
                s, t = by[l["source"]], by[l["target"]]
                f = t["nid"] in select(s, sc["nodes"], fixed)
                b = s["nid"] in select(t, sc["nodes"], fixed)
                if l["kind"] == "corrects":
                    tot += 1; fwd += f; rev += b; either += f or b
                elif l["kind"] == "requires":
                    req_tot += 1; req_fwd += f or b
        name = "intended" if fixed else "production"
        print(f"{label:28s} {name:10s} corrects: target-in-candidates(new->old) {fwd}/{tot}  reverse {rev}/{tot}  either {either}/{tot} | requires either {req_fwd}/{req_tot}")

if __name__ == "__main__":
    base = sys.argv[1]
    form = f"{base}/action-bench-v11-revision-form/scenarios_form_144.json"
    for v in ("unmarked", "stale_echo"):
        run(v, scenarios(form, v))
    g2 = json.load(open(f"{base}/action-bench-v10-growth/scenarios_g2_96.json"))
    items = g2 if isinstance(g2, list) else (g2.get("scenarios") or g2.get("variants"))
    if isinstance(items, dict): items = list(items.values())
    items = [s for s in items if isinstance(s, dict) and any(l["kind"] == "corrects" for l in s.get("links", []))]
    run(f"explicit (v10-G2, n={len(items)})", items)
