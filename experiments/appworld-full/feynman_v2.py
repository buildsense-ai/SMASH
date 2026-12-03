"""Feynman v2: dual-layer, source-grounded experience graph (catslog Feynman bridge, adapted to AppWorld M0 logs).

Nodes (all model assertions are `draft`; anchors are materialised deterministically from M0, never by the LLM):
  episode  one per episode: instruction summary WITH task-specific values (secret-masked only, no forced generalisation),
           key call chain (pinned M0 anchors), outcome (incl. failure), applicability conditions, counterexamples/limits.
  rule     durable API / workflow pattern (condition | consequence | procedure | pitfall) citing the calls that show it.
  common   {id, layer, kind, app, apps, apis, text, source_anchors, chain (episode), support_anchors, support_count, scope:
            episodic|durable, draft: true, source_status, origin_episode, round, learning_value, status, superseded_by}
Edges: supplements | corrects | requires | continues | related, from a NEW node to one of its top-8 same-scope candidates
       (BM25 + dense RRF over the existing graph), each with anchored evidence on BOTH sides
       (`new_evidence` = a call idx of the new node, `old_evidence` = one of the candidate's anchors). `duplicate_of`
       (rule only) merges into the candidate and increments its support_count; `corroborates` increments support_count
       of an existing rule the new evidence re-confirms. `corrects` (rule -> rule) supersedes the candidate.
Per episode, 2 LLM calls (catsco/deepseek-flash, temp 0, seed 0):
  1. AUTHOR   sees the masked call digest + deterministic E edges + the learning_value prior; writes the episode record and
              <= cap rule records (cap from learning_value: failures, 4xx->200 fixes, self-report-vs-actual discrepancies
              first - catslog JEV learning_value).
  2. VERIFIER+COMPARER (separate call) sees each new node with the raw M0 calls it cites and its <= 8 candidates;
              returns ONLY (a) source fidelity (`faithful`: every factual statement is shown by the cited calls / the task
              instruction / the given outcome label) - the single fail-closed criterion - (b) scope tag, (c) comparison.
              Durability / usefulness are tags, never rejection reasons. Parse failure -> fidelity unknown -> rejected.
Deterministic fail-closed checks: kind/app/apis exist in current docs; every anchor is in the shown listing, resolves in M0
by idx and is pinned with its sha; relation evidence anchors belong to the respective nodes; secrets redacted.
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fv2env  # noqa: E402

fv2env.setup()
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
import llm  # noqa: E402
import memory as m1  # noqa: E402
from clean_graph import parse_json  # noqa: E402
from gate_faithful import SECRET, deep_mask  # noqa: E402

RULE_KINDS = ("condition", "consequence", "procedure", "pitfall")
REL_KINDS = ("supplements", "corrects", "requires", "continues", "related")
GEN = {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 4500}
RETRY_GEN = {**GEN, "seed": 1}   # one retry when the reply is unparseable (pilot4: temp-0 reasoning runaway to max_tokens)


def chat_json(msgs, tag, ok):
    """llm.chat + parse_json; one retry (seed 1) if the reply does not parse into ok(). Returns (parsed|None, cost, raw, tries)."""
    cost, r = 0.0, None
    for i, gen in enumerate((GEN, RETRY_GEN)):
        r = llm.chat(msgs, {**tag, "attempt_seed": gen["seed"]}, gen)
        cost += r["cost_usd"]
        p = parse_json(r["content"])
        if ok(p):
            return p, cost, r["content"], i + 1
    return None, cost, (r or {}).get("content") or "", 2
WAVE = 6
K_CAND = 8
MAX_CALL_LINES = 70
CHAIN_MAX = 8
INDEX = fv2env.INDEX

AUTHOR_SYS = """You write EXPERIENCE MEMORY for an AI agent that operates apps (amazon, spotify, gmail, venmo, phone, \
file_system, simple_note, splitwise, todoist, supervisor) through Python calls `apis.<app>.<api>(...)`.
You read ONE finished past episode: its task, its outcome label, its raw API call log (#idx) and deterministic execution \
edges. Write:
1. "episode": ONE episodic record of what happened IN THIS TASK. Keep the concrete task-specific values (names, product \
titles, amounts, dates, ids, counts) - do NOT generalise them; never copy passwords/tokens/secrets.
   - "summary": the task in <= 40 words with its concrete values;
   - "chain": 3-8 call #idx numbers from the listing that form the key call chain (data source -> decisive writes/answer, \
incl. a failing call and its fix if any);
   - "outcome": what the episode ended with, consistent with the outcome label (state failures plainly);
   - "conditions": when this experience applies to a future task (<= 30 words);
   - "counterexample": limits / what did NOT work / when it would not apply (<= 30 words, "" if none shown).
2. "rules": up to {cap} durable API/workflow records (kind condition | consequence | procedure | pitfall), each citing \
the call #idx numbers that directly show it (prefer the failing call and the call that fixed it). Prefer non-obvious \
knowledge: failures and their fixes, surprising side effects, required argument sources, pagination, ordering. Skip \
generic API-doc facts. [] is fine.
Only cite #idx numbers that appear in the listing. Reply with ONE JSON object only:
{{"episode":{{"summary":"...","chain":[3,7,12],"outcome":"...","conditions":"...","counterexample":"..."}},\
"rules":[{{"key":"r1","kind":"pitfall","app":"amazon","apis":["place_order"],"text":"...","anchors":[23,25]}}]}}"""

VERIFY_SYS = """You are the SOURCE-FIDELITY VERIFIER and COMPARER of new experience-memory nodes for an API-using agent.
For each NEW node you see its text, the raw past API calls it cites (args, status, response) and up to 8 EXISTING candidate \
nodes (each with numbered anchors).
(a) "faithful": true iff every factual statement in the node is shown by its cited calls, the task instruction or the \
given outcome label (paraphrase is fine; generalising a rule from one observed case is fine if the observed case is shown). \
false only if it states something the sources contradict or do not show. This is the ONLY acceptance criterion - do NOT \
judge usefulness or durability.
(b) "scope": "durable" (API behaviour likely to hold in other tasks) or "episodic" (specific to this task).
(c) compare with the candidates and list relations FROM the new node TO a candidate, each with evidence on both sides \
("new_evidence": one #idx the new node cites, "old_evidence": the candidate anchor number like "A1"):
   supplements = adds detail to the candidate; corrects = shows the candidate rule is wrong/outdated; requires = the \
candidate is a precondition that must accompany the new node; continues = continues the candidate episode (same scenario \
or follow-up); related = weaker association. Graph density is not a goal: [] is fine.
   "duplicate_of": candidate id if a NEW RULE states the same claim as a candidate rule (else null);
   "corroborates": candidate rule ids whose claim this node's cited calls show holding again (else []).
Keep each "why" under 15 words. Reply with ONE JSON object only:
{"nodes":{"<key>":{"faithful":true,"why":"...","scope":"durable","duplicate_of":null,"corroborates":[],\
"relations":[{"to":"<candidate id>","kind":"supplements","new_evidence":12,"old_evidence":"A1","why":"..."}]}}}"""


# ------------------------------------------------------------------ store
def gpath(name: str) -> Path:
    return INDEX / f"fv2graph_{name}.json"


def epath(name: str) -> Path:
    return INDEX / f"fv2emb_{name}.json"


def empty_graph(name: str) -> dict:
    return {"name": name, "schema": "feynman_v2", "nodes": [], "relations": [], "next_node": 0, "next_rel": 0, "builds": []}


def load_graph(name: str) -> dict:
    p = gpath(name)
    return json.loads(p.read_text()) if p.exists() else empty_graph(name)


def load_vecs(name: str) -> dict:
    p = epath(name)
    return json.loads(p.read_text()) if p.exists() else {}


def save_graph(g: dict, vecs: dict) -> None:
    gpath(g["name"]).write_text(json.dumps(g, ensure_ascii=False, indent=0))
    epath(g["name"]).write_text(json.dumps(vecs))


def node_doc(n: dict) -> str:
    return f"{n.get('layer', 'rule')} {n['kind']} {' '.join(n.get('apps') or [n['app']])} {' '.join(n.get('apis', []))} {n['text']}"


class FIndex:
    """BM25 + dense RRF over Feynman v2 nodes (+ 1-hop neighbours)."""

    def __init__(self, g: dict, vecs: dict):
        self.g, self.nodes, self.vecs = g, g["nodes"], vecs
        self.by_id = {n["id"]: n for n in self.nodes}
        self.bm = m1.BM25([node_doc(n) for n in self.nodes]) if self.nodes else None
        self.nbr: dict[str, list] = {}
        for r in g["relations"]:
            self.nbr.setdefault(r["from"], []).append((r["kind"], "out", r["to"]))
            self.nbr.setdefault(r["to"], []).append((r["kind"], "in", r["from"]))

    def search(self, query: str, qvec=None, app=None, apps=None, layer=None, kinds=None, k=5, exclude=()) -> list[str]:
        if not self.nodes:
            return []
        ok = [i for i, n in enumerate(self.nodes) if n["status"] == "active" and n["id"] not in exclude
              and (app is None or app == n["app"] or app in (n.get("apps") or []))
              and (apps is None or n["app"] in apps or bool(set(n.get("apps") or []) & set(apps)))
              and (layer is None or n.get("layer", "rule") == layer) and (kinds is None or n["kind"] in kinds)]
        if not ok:
            return []
        b = self.bm.scores(query)
        rankings = [[i for i in sorted(ok, key=lambda i: (-b[i], i))[:50] if b[i] > 0]]
        if qvec is not None:
            d = {i: sum(x * y for x, y in zip(qvec, self.vecs[self.nodes[i]["id"]])) for i in ok if self.nodes[i]["id"] in self.vecs}
            rankings.append(sorted(d, key=lambda i: (-d[i], i))[:50])
        return [self.nodes[i]["id"] for i in m1.rrf(rankings)][:k]


# ------------------------------------------------------------------ episode digest (secret-masked)
def secrets_of(ep: dict) -> set[str]:
    out = set()
    for c in ep["calls"]:
        for src in (c.get("args") or {}, c.get("response_body")):
            stack = [src]
            while stack:
                o = stack.pop()
                if isinstance(o, dict):
                    for k, v in o.items():
                        if SECRET.search(str(k)) and isinstance(v, str) and len(v) >= 4:
                            out.add(v)
                        elif isinstance(v, (dict, list)):
                            stack.append(v)
                elif isinstance(o, list):
                    stack.extend(o[:200])
    return out


def redact(text: str, secrets: set[str]) -> str:
    for s in sorted(secrets, key=len, reverse=True):
        text = text.replace(s, "<secret>")
    return text


def _args(c):
    return m1.trunc(json.dumps(deep_mask(c.get("args") or {}), ensure_ascii=False, default=str), 160)


def _msg(c, n=110):
    b = c.get("response_body")
    if c.get("status") != 200:
        m = (b.get("message") or b.get("exception")) if isinstance(b, dict) else b
        return m1.trunc(str(m), 160)
    return m1.trunc(json.dumps(deep_mask(b), ensure_ascii=False, default=str), n)


def raw_line(c: dict, n=300) -> str:
    return f"#{c['idx']} {c.get('app')}.{c.get('api')}({_args(c)}) -> {c.get('status')}: {_msg(c, n)}"


def key_calls(ep: dict) -> list[int]:
    """Deterministic fallback chain: 4xx + their fixes + writes + complete_task (<= CHAIN_MAX)."""
    real = [c for c in ep["calls"] if c.get("app") and c.get("app") != "api_docs"]
    keep = [c["idx"] for c in real if ix.is_4xx(c) or (c["method"] in ix.WRITE and c["api"] != "login")
            or c["api"] == "complete_task"]
    return keep[-CHAIN_MAX:]


def digest(ep: dict, status: str, E: list[dict]) -> tuple[str, set]:
    real = [c for c in ep["calls"] if c.get("app") and c.get("app") != "api_docs"]
    cited = {e[k]["call_idx"] for e in E for k in ixf.ANCHOR_KEYS if k in e}
    if len(real) > MAX_CALL_LINES:
        first, keep = set(), []
        for c in real:
            key = (c["app"], c["api"])
            if c.get("status") != 200 or c["method"] in ix.WRITE or key not in first or c["idx"] in cited:
                keep.append(c)
            first.add(key)
        real = keep[:MAX_CALL_LINES]
    shown = {c["idx"] for c in real}
    lines = [f"Task instruction: {ep['specs']['instruction']}", f"Outcome label: {status}", "",
             "API calls (#idx s<step> app.api(args) -> status: message/response):"]
    lines += [f"#{c['idx']} s{c['step']} {c['app']}.{c['api']}({_args(c)}) -> {c.get('status')}: {_msg(c)}" for c in real]
    errs = [(s["step"], str(s["output"]).strip().splitlines()[-1][:160]) for s in ep["traj"].get("steps", [])
            if str(s.get("output", "")).startswith("Execution failed") and str(s["output"]).strip()]
    if errs:
        lines += ["", "Python-level execution errors (context only, not citable):"] + [f"step {s}: {m}" for s, m in errs[:6]]
    el = []
    for e in E:
        a, t = e["anchor"]["call_idx"], e["type"]
        if t == "precondition":
            el.append(f"[precondition] #{a} {e['app']}.{e['api']} failed '{m1.trunc(e['error_message'], 100)}' -> fixed at "
                      f"#{e['fix_anchor']['call_idx']} with arg diff {json.dumps(e['fix_diff'])}")
        elif t == "consequence" and e["tables"]:
            el.append(f"[consequence] #{a} {e['app']}.{e['api']} changed db tables {json.dumps(e['tables'])}")
        elif t == "pagination":
            el.append(f"[pagination] #{a}->#{e['next_anchor']['call_idx']} {e['app']}.{e['api']} page_limit={e['page_limit']}, more pages followed")
        elif t == "handle_flow":
            el.append(f"[value flow] #{e['src_anchor']['call_idx']}->#{a} {e['src_app']}.{e['src_api']} `{e['src_field']}` -> {e['app']}.{e['api']}({e['arg']}=)")
        elif t == "completion_convention":
            el.append(f"[completion] #{a} supervisor.complete_task {'with answer' if e['answer_given'] else 'without answer'}")
    el = sorted(dict.fromkeys(el), key=lambda s: (not s.startswith(("[precondition]", "[consequence]", "[completion]")),))[:40]
    if el:
        lines += ["", "Deterministic execution edges E:"] + el
    return redact("\n".join(lines), secrets_of(ep)), shown | cited


# ------------------------------------------------------------------ learning_value prior (deterministic, catslog JEV analogue)
def learning_value(ep: dict, status: str, E: list[dict], known_apps: set) -> dict:
    sc = ix.self_check(ep["traj"], ep["calls"])
    fixes = sum(1 for e in E if e["type"] == "precondition")
    fail = status in ("official_fail", "self_reported_fail", "incomplete")
    self_ok = sc["complete_task_status"] == "success"
    discrepancy = (status == "official_fail" and self_ok) or (status == "official_pass" and not self_ok)
    real = [c for c in ep["calls"] if c.get("app") and c.get("app") != "api_docs"]
    unresolved_4xx = any(ix.is_4xx(c) and not any(x["idx"] > c["idx"] and (x["app"], x["api"]) == (c["app"], c["api"])
                                                  and x.get("status") == 200 for x in real) for c in real)
    if status.startswith("self_reported") and self_ok and (unresolved_4xx or sc["max_steps_hit"]):
        discrepancy = True       # unlabeled stream: self-report contradicted by the log itself
    new_apps = sorted(set(ix.apps_called(ep["calls"])) - known_apps - {"supervisor"})
    score = 3 * fail + 2 * min(fixes, 3) + 3 * discrepancy + 1 * bool(new_apps)
    cap = 4 if score >= 3 else (3 if score >= 1 else 2)
    return {"score": score, "rule_cap": cap, "failure": fail, "fixes_4xx_200": fixes, "self_report_discrepancy": discrepancy,
            "new_apps": new_apps}


# ------------------------------------------------------------------ phase 1: author
def author(ep: dict, status: str, known_apps: set, tag: dict) -> dict:
    E = [e for e in ixf.build_E_full(ep) if ixf.pin(e)]
    dig, shown = digest(ep, status, E)
    lv = learning_value(ep, status, E, known_apps)
    out = {"episode": ep["episode"], "status": status, "learning_value": lv, "author_cost": 0.0, "verify_cost": 0.0,
           "det_reject": Counter(), "llm_reject": Counter(), "parse_fail": 0, "new": {}}
    pri = (f"learning_value prior: score {lv['score']} (failure={lv['failure']}, 4xx->200 fixes={lv['fixes_4xx_200']}, "
           f"self-report discrepancy={lv['self_report_discrepancy']}, new apps={lv['new_apps']}); rule cap {lv['rule_cap']}.")
    prop, out["author_cost"], raw, out["author_tries"] = chat_json(
        [{"role": "system", "content": AUTHOR_SYS.format(cap=lv["rule_cap"])},
         {"role": "user", "content": f"EPISODE {ep['episode']}\n{pri}\n{dig}"}],
        {**tag, "phase": "fv2_author", "episode": ep["episode"]}, lambda p: isinstance(p, dict))
    if prop is None:
        out["parse_fail"] += 1
        out["parse_fail_raw"] = m1.trunc(raw, 300)
        prop = {}
    by_idx = ixf.m0_by_idx(ep["episode"])
    sec = secrets_of(ep)
    real_apps = Counter(c["app"] for c in ep["calls"] if c.get("app") not in (None, "api_docs", "supervisor"))
    # ---- episode node (always written; deterministic chain fallback)
    e = prop.get("episode") if isinstance(prop.get("episode"), dict) else {}
    try:
        chain = [int(str(x).lstrip("#")) for x in (e.get("chain") or [])][:CHAIN_MAX]
    except ValueError:
        chain = []
    chain = sorted({x for x in chain if x in by_idx and x in shown})
    if len(chain) < 2:
        out["det_reject"]["episode_chain_fallback"] += 1
        chain = key_calls(ep)
    if chain:
        summ = redact(str(e.get("summary") or ep["specs"]["instruction"]).strip(), sec)
        parts = [f"Task: {summ}", f"Outcome ({status}): {redact(str(e.get('outcome') or '').strip(), sec) or status}"]
        if e.get("conditions"):
            parts.append(f"Applies when: {redact(str(e['conditions']).strip(), sec)}")
        if e.get("counterexample"):
            parts.append(f"Limits/counterexample: {redact(str(e['counterexample']).strip(), sec)}")
        apis = list(dict.fromkeys(by_idx[i]["api"] for i in chain if by_idx[i].get("app") not in (None, "api_docs")))[:6]
        main_app = real_apps.most_common(1)[0][0] if real_apps else "supervisor"
        out["new"]["ep"] = {"key": "ep", "layer": "episode", "kind": "episode", "app": main_app,
                            "apps": sorted(set(real_apps) | {"supervisor"}), "apis": [a for a in apis if ix.api_docs(main_app).get(a)],
                            "text": m1.trunc(" ".join(parts), 900), "anchors": chain, "scope": "episodic"}
    # ---- rule nodes
    for x in [x for x in (prop.get("rules") or []) if isinstance(x, dict)][:lv["rule_cap"]]:
        key = "r" + str(len(out["new"]))
        kind, app = x.get("kind"), x.get("app")
        apis = [str(a).split(".")[-1] for a in (x.get("apis") or [])][:4]
        text = redact(str(x.get("text") or "").strip(), sec)
        try:
            anchors = sorted({int(str(a).lstrip("#")) for a in (x.get("anchors") or [])})
        except ValueError:
            anchors = []
        why = None
        # an api listed under the wrong app is kept out of `apis` (not a rejection) iff a cited call shows it under its
        # real app (e.g. app=spotify + complete_task, or app=supervisor + login); invented endpoints still reject
        cited = {(by_idx[a].get("app"), by_idx[a].get("api")) for a in anchors if a in by_idx}
        if app in ix_apps():
            cross = [a for a in apis if ix.api_docs(app).get(a) is None and any(b == a and ca != app for ca, b in cited)]
            if cross:
                out["det_reject"]["cross_app_api_dropped(not rejected)"] += len(cross)
                apis = [a for a in apis if a not in cross]
        if kind not in RULE_KINDS:
            why = "bad_kind"
        elif app not in ix_apps():
            why = "unknown_app"
        elif any(ix.api_docs(app).get(a) is None for a in apis):
            why = "endpoint_not_in_docs"
        elif not (25 <= len(text) <= 500):
            why = "text_length"
        elif not anchors:
            why = "no_anchor"
        elif any(a not in by_idx or a not in shown for a in anchors):
            why = "anchor_unresolved"
        elif not any(by_idx[a].get("app") == app for a in anchors):
            why = "anchor_app_mismatch"
        if why:
            out["det_reject"][why] += 1
            out.setdefault("det_reject_examples", []).append({"why": why, "app": app, "apis": apis, "anchors": anchors[:4]})
            continue
        out["new"][key] = {"key": key, "layer": "rule", "kind": kind, "app": app, "apps": [app], "apis": apis, "text": text,
                           "anchors": anchors[:6]}
    return out


_APPS = None


def ix_apps():
    global _APPS
    if _APPS is None:
        _APPS = {p.stem for p in (ix.DATA / "api_docs" / "standard").glob("*.json")} - {"api_docs"}
    return _APPS


# ------------------------------------------------------------------ phase 2: verifier + comparer
def candidates(fi: FIndex, x: dict, qvec) -> list[str]:
    layer = "episode" if x["layer"] == "episode" else "rule"
    q = f"{x['kind']} {' '.join(x['apps'])} {' '.join(x['apis'])} {x['text']}"
    return fi.search(q, qvec, apps=set(x["apps"]) - ({"supervisor"} if len(x["apps"]) > 1 else set()), layer=layer, k=K_CAND)


def verify(res: dict, ep: dict, fi: FIndex, qvecs: dict, tag: dict) -> dict:
    if not res["new"]:
        return res
    by_idx = ixf.m0_by_idx(ep["episode"])
    head = [f"Task instruction: {ep['specs']['instruction']}", f"Outcome label: {res['status']}", ""]
    cand_of, shown_c, blocks = {}, {}, {}
    for k, x in res["new"].items():
        cs = candidates(fi, x, qvecs.get(k))
        cand_of[k] = cs
        parts = blocks[k] = []
        parts.append(f"NEW [{k}] ({x['layer']}; {x['kind']}; {x['app']}: {', '.join(x['apis'])}) {x['text']}")
        parts.append("  cited calls:\n    " + "\n    ".join(raw_line(by_idx[a]) for a in x["anchors"][:6]))
        if cs:
            parts.append(f"  candidates for [{k}]:")
            for cid in cs:
                n = fi.by_id[cid]
                anc = (n["source_anchors"] + n.get("support_anchors", []))[:3]
                shown_c[cid] = anc
                al = "; ".join(f"A{i + 1}={a['episode'].split('/')[-1]}#{a['call_idx']}" for i, a in enumerate(anc))
                parts.append(f"    [{cid}] ({n.get('layer', 'rule')}; {n['kind']}; {n['app']}: {', '.join(n.get('apis', []))}; "
                             f"support {n.get('support_count', 1)}) {m1.trunc(n['text'], 260)} | anchors {al}")
    sec = secrets_of(ep)
    ok = lambda p: isinstance(p, dict) and isinstance(p.get("nodes"), dict)  # noqa: E731

    def norm(vn):   # tolerate "[r1]", "NEW [r1]", "R1" style keys
        out = {}
        for kk, vv in vn.items():
            mm = re.search(r"\b(ep|r\d+)\b", str(kk).strip().lower())
            out[mm.group(1) if mm else str(kk)] = vv
        return out

    def call(keys, retry):
        msgs = [{"role": "system", "content": VERIFY_SYS},
                {"role": "user", "content": redact("\n".join(head + [ln for k in keys for ln in blocks[k]]), sec)}]
        t = {**tag, "phase": "fv2_verify", "episode": ep["episode"], "verify_keys": len(keys)}
        if retry:
            return chat_json(msgs, t, ok)
        r = llm.chat(msgs, t, GEN)
        p = parse_json(r["content"])
        return (p if ok(p) else None), r["cost_usd"], r["content"], 1

    # one call for the whole episode; if it does not parse (seed147: temp-0 reasoning runaway on >4k-token prompts, the
    # seed-1 retry ran away identically), verify each node in its own smaller call instead
    ver, res["verify_cost"], raw, res["verify_tries"] = call(list(res["new"]), retry=False)
    vn = norm(ver["nodes"]) if ver else None
    if vn is None and len(res["new"]) > 1:
        vn, res["verify_split"] = {}, True
        for k in res["new"]:
            v1, c1, raw, _ = call([k], retry=False)
            res["verify_cost"] += c1
            res["verify_tries"] += 1
            if v1:
                vn.update({kk: vv for kk, vv in norm(v1["nodes"]).items() if kk == k})
        vn = vn or None
    elif vn is None:
        v1, c1, raw, n1 = call(list(res["new"]), retry=True)
        res["verify_cost"] += c1
        res["verify_tries"] += n1
        vn = norm(v1["nodes"]) if v1 else None
    if isinstance(vn, dict) and not set(vn) & set(res["new"]):
        res["verify_raw_tail"] = str(raw)[-400:]
    if not isinstance(vn, dict):
        res["parse_fail"] += 1
        res["verify_raw_tail"] = str(raw)[-300:]
        res["llm_reject"]["verifier_parse_fail"] += len(res["new"])
        res["new"] = {}
        return res
    keep = {}
    for k, x in res["new"].items():
        o = vn.get(k) if isinstance(vn.get(k), dict) else None
        if o is None or o.get("faithful") is not True:
            res["llm_reject"]["unfaithful" if o is not None else "no_verdict"] += 1
            res.setdefault("reject_examples", []).append({"key": k, "layer": x["layer"], "why": (o or {}).get("why")})
            continue
        x["scope"] = o.get("scope") if o.get("scope") in ("durable", "episodic") else x.get("scope", "durable")
        x["fidelity_why"] = m1.trunc(str(o.get("why") or ""), 160)
        cs = set(cand_of[k])
        dup = o.get("duplicate_of")
        x["duplicate_of"] = dup if (x["layer"] == "rule" and dup in cs and fi.by_id[dup].get("layer", "rule") == "rule") else None
        x["corroborates"] = [c for c in (o.get("corroborates") or []) if c in cs and fi.by_id[c].get("layer", "rule") == "rule"][:3]
        rels = []
        for r in (o.get("relations") or [])[:6]:
            if not isinstance(r, dict):
                continue
            to, kind = r.get("to"), r.get("kind")
            try:
                ne = int(str(r.get("new_evidence")).lstrip("#"))
                oe = int(str(r.get("old_evidence")).upper().lstrip("A")) - 1
            except (TypeError, ValueError):
                res["det_reject"]["rel_evidence_malformed"] += 1
                continue
            if kind not in REL_KINDS or to not in cs:
                res["det_reject"]["rel_bad_kind_or_target"] += 1
            elif ne not in x["anchors"] or not (0 <= oe < len(shown_c.get(to, []))):
                res["det_reject"]["rel_evidence_not_on_both_sides"] += 1
            elif kind == "corrects" and not (x["layer"] == "rule" and fi.by_id[to].get("layer", "rule") == "rule"):
                res["det_reject"]["rel_corrects_rule_only"] += 1
            elif kind == "continues" and not (x["layer"] == "episode" and fi.by_id[to].get("layer") == "episode"):
                res["det_reject"]["rel_continues_episode_only"] += 1
            else:
                rels.append({"to": to, "kind": kind, "why": m1.trunc(str(r.get("why") or ""), 160),
                             "new_evidence": ixf.full_anchor(ep["episode"], ne), "old_evidence": shown_c[to][oe]})
        x["relations"] = rels
        x["source_anchors"] = [ixf.full_anchor(ep["episode"], a) for a in x["anchors"]]
        keep[k] = x
    res["new"] = keep
    res["candidates_compared"] = {k: len(v) for k, v in cand_of.items()}
    return res


# ------------------------------------------------------------------ apply (deterministic, dataset order)
def apply(g: dict, res: dict, prefix: str, round_idx: int) -> Counter:
    nodes = {n["id"]: n for n in g["nodes"]}
    st, keymap = Counter(), {}
    for k, x in res["new"].items():
        if x.get("duplicate_of") and x["duplicate_of"] in nodes and nodes[x["duplicate_of"]]["status"] == "active":
            n = nodes[x["duplicate_of"]]
            known = {(a["episode"], a["call_idx"]) for a in n["source_anchors"] + n["support_anchors"]}
            n["support_anchors"] += [a for a in x["source_anchors"] if (a["episode"], a["call_idx"]) not in known][:3]
            n["support_count"] += 1
            keymap[k] = n["id"]
            st["merged_duplicates"] += 1
            continue
        nid = f"{prefix}{'E' if x['layer'] == 'episode' else 'R'}{g['next_node']}"
        g["next_node"] += 1
        chain = x["source_anchors"] if x["layer"] == "episode" else []
        n = {"id": nid, "layer": x["layer"], "kind": x["kind"], "app": x["app"], "apps": x["apps"], "apis": x["apis"],
             "text": x["text"], "source_anchors": x["source_anchors"][:3] if chain else x["source_anchors"], "chain": chain,
             "support_anchors": [], "support_count": 1, "scope": x.get("scope", "durable"), "draft": True,
             "fidelity_why": x.get("fidelity_why"), "source_status": res["status"], "origin_episode": res["episode"],
             "round": round_idx, "learning_value": res["learning_value"]["score"], "status": "active", "superseded_by": None}
        g["nodes"].append(n)
        nodes[nid] = n
        keymap[k] = nid
        st[f"new_{x['layer']}"] += 1
    have = {(r["from"], r["to"], r["kind"]) for r in g["relations"]}
    for k, x in res["new"].items():
        f = keymap[k]
        for c in x.get("corroborates", []):
            if c in nodes and c != f and nodes[c]["status"] == "active":
                n = nodes[c]
                known = {(a["episode"], a["call_idx"]) for a in n["source_anchors"] + n["support_anchors"]}
                new = [a for a in x["source_anchors"] if (a["episode"], a["call_idx"]) not in known][:2]
                if new:
                    n["support_anchors"] += new
                    n["support_count"] += 1
                    st["corroborations"] += 1
        for r in x.get("relations", []):
            t = r["to"]
            if t == f or t not in nodes or (f, t, r["kind"]) in have:
                st["rel_dropped"] += 1
                continue
            if r["kind"] == "corrects":
                if nodes[t]["status"] != "active":
                    st["rel_dropped"] += 1
                    continue
                nodes[t]["status"], nodes[t]["superseded_by"] = "superseded", f
                st["superseded"] += 1
            g["relations"].append({"id": f"{prefix}L{g['next_rel']}", "from": f, "to": t, "kind": r["kind"], "why": r["why"],
                                   "from_evidence": r["new_evidence"], "to_evidence": r["old_evidence"],
                                   "origin_episode": res["episode"]})
            g["next_rel"] += 1
            have.add((f, t, r["kind"]))
            st[f"rel_{r['kind']}"] += 1
    return st


def embed_texts(texts: list[str], tag: dict) -> list[list[float]]:
    vs = llm.embed(texts, {**tag, "phase": "fv2_embed"}) if texts else []
    out = []
    for v in vs:
        nv = sum(x * x for x in v) ** 0.5 or 1.0
        out.append([x / nv for x in v])
    return out


def _order(tids: list[str]) -> list[str]:
    """Same-scenario tasks land in different waves (so they can be compared): all *_1, then *_2, then *_3."""
    return sorted(tids, key=lambda t: (t.rsplit("_", 1)[-1], tids.index(t)))


def clean_episodes(base: str | None, name: str, exp: str, tids: list[str], status_of, prefix: str, round_idx: int,
                   tag: dict, log_path: Path | None = None) -> dict:
    g = json.loads(json.dumps(load_graph(base))) if base else empty_graph(name)
    vecs = dict(load_vecs(base)) if base else {}
    g["name"] = name
    eps = [e for e in (ixf.load_episode(exp, t) for t in _order(tids)) if e is not None]
    t0, agg, det, llmr, apl, lvs = time.time(), Counter(), Counter(), Counter(), Counter(), []
    for w in range(0, len(eps), WAVE):
        wave = eps[w:w + WAVE]
        known_apps = {a for n in g["nodes"] for a in (n.get("apps") or [n["app"]])}
        with ThreadPoolExecutor(len(wave)) as ex:
            res = list(ex.map(lambda e: _safe(author, e, status_of(e), known_apps, tag), wave))
        # embed every new node of the wave once (dense half of candidate retrieval + later search)
        flat = [(i, k, x) for i, r in enumerate(res) if "error" not in r for k, x in r["new"].items()]
        vs = embed_texts([node_doc(x) for _, _, x in flat], tag)
        qv = {}
        for (i, k, _), v in zip(flat, vs):
            qv.setdefault(i, {})[k] = v
        fi = FIndex(g, vecs)
        with ThreadPoolExecutor(len(wave)) as ex:
            res = list(ex.map(lambda ie: ie[1] if "error" in ie[1] else _safe(verify, ie[1], wave[ie[0]], fi, qv.get(ie[0], {}), tag),
                              enumerate(res)))
        for i, r in enumerate(res):
            st = Counter()
            if "error" not in r:
                before = {n["id"] for n in g["nodes"]}
                st = apply(g, r, prefix, round_idx)
                for n in g["nodes"]:
                    if n["id"] not in before:
                        k = next((kk for kk, x in r["new"].items() if x["text"] == n["text"]), None)
                        if k is not None and k in qv.get(i, {}):
                            vecs[n["id"]] = qv[i][k]
                lvs.append(r["learning_value"]["score"])
            agg["episodes"] += 1
            agg["errors"] += "error" in r
            agg["parse_fail"] += r.get("parse_fail", 0)
            agg["author_cost_usd"] += r.get("author_cost", 0.0)
            agg["verify_cost_usd"] += r.get("verify_cost", 0.0)
            det.update(r.get("det_reject", {}))
            llmr.update(r.get("llm_reject", {}))
            apl.update(st)
            if log_path:
                with log_path.open("a") as fh:
                    fh.write(json.dumps({**{k: (dict(v) if isinstance(v, Counter) else v) for k, v in r.items() if k != "new"},
                                         "accepted": {k: {kk: x.get(kk) for kk in ("layer", "kind", "app", "apis", "text", "scope",
                                                                                     "duplicate_of", "corroborates")}
                                                      for k, x in r.get("new", {}).items()}, "apply": dict(st)},
                                        ensure_ascii=False, default=str) + "\n")
    missing = [n for n in g["nodes"] if n["id"] not in vecs]
    for n, v in zip(missing, embed_texts([node_doc(n) for n in missing], tag)):
        vecs[n["id"]] = v
    b = {"base": base, "exp": exp, "n_episodes": len(eps), "round": round_idx, "wall_s": round(time.time() - t0, 1),
         **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in agg.items()}, "det_reject": dict(det),
         "llm_reject": dict(llmr), "apply": dict(apl), "learning_value_mean": round(sum(lvs) / max(1, len(lvs)), 3)}
    g["builds"].append(b)
    save_graph(g, vecs)
    return {**b, **graph_stats(g)}


def _safe(fn, *a):
    try:
        return fn(*a)
    except llm.BudgetExceeded:
        raise
    except Exception as e:  # noqa: BLE001
        ep = a[0]
        return {"episode": ep.get("episode") if isinstance(ep, dict) else str(ep), "error": repr(e)[:400], "new": {}}


N_APIS = 457


def graph_stats(g: dict) -> dict:
    act = [n for n in g["nodes"] if n["status"] == "active"]
    apis = {(n["app"], a) for n in act for a in n.get("apis", [])}
    for n in act:
        for a in n.get("chain") or []:
            c = ixf.m0_by_idx(a["episode"]).get(a["call_idx"])
            if c and c.get("app") not in (None, "api_docs"):
                apis.add((c["app"], c["api"]))
    by_app = Counter(a for n in act for a in sorted(set(n.get("apps") or [n["app"]]) - {"supervisor"} or {"supervisor"}))
    return {"nodes_total": len(g["nodes"]), "nodes_active": len(act),
            "nodes_by_layer": dict(Counter(n.get("layer", "rule") for n in act)),
            "rule_nodes_by_kind": dict(Counter(n["kind"] for n in act if n.get("layer") == "rule")),
            "pitfall_nodes": sum(1 for n in act if n["kind"] == "pitfall"),
            "support_gt1": sum(1 for n in act if n.get("support_count", 1) > 1),
            "scope": dict(Counter(n.get("scope") for n in act)),
            "relations_by_kind": dict(Counter(r["kind"] for r in g["relations"])), "relations_total": len(g["relations"]),
            "superseded": sum(1 for n in g["nodes"] if n["status"] == "superseded"),
            "api_coverage": len(apis), "api_coverage_frac": round(len(apis) / N_APIS, 4), "nodes_by_app": dict(by_app)}


def official_status_fn():
    ev = {}
    for exp in ("s1_nomem_train", "s1_nomem_dev"):
        for t, v in json.loads((ix.RUN / "results" / f"{exp}.eval.json").read_text())["individual"].items():
            ev[f"{exp}/{t}"] = v

    def f(ep):  # train + dev only (never test): official labels allowed for the offline seed memory
        return "official_pass" if ev[ep["episode"]]["success"] else "official_fail"
    return f


def self_reported_status(ep: dict) -> str:
    return ix.build_D(ep, None)["status"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seed147", "stats"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default="seed147")
    a = ap.parse_args()
    if a.cmd == "stats":
        print(json.dumps(graph_stats(load_graph(a.name)), indent=1))
        sys.exit(0)
    lp = INDEX / f"fv2log_{a.name}.jsonl"
    lp.unlink(missing_ok=True)
    tr, dv = fenv_ids = (fv2env.fenv.task_ids("train"), fv2env.fenv.task_ids("dev"))
    if a.limit:
        tr, dv = tr[:a.limit], []
    tag = {"arm": "fv2_seed", "exp": f"fv2graph_{a.name}"}
    b1 = clean_episodes(None, a.name, "s1_nomem_train", tr, official_status_fn(), "S", 0, tag, lp)
    print(json.dumps(b1, indent=1), flush=True)
    if dv:
        b2 = clean_episodes(a.name, a.name, "s1_nomem_dev", dv, official_status_fn(), "S", 0, tag, lp)
        print(json.dumps(b2, indent=1))
    print(f"spent=${llm.spent():.4f}")
