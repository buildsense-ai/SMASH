"""Layer 2: LLM-cleaned Memory Graph D_clean (SourceMemoryProjection: Author + Verifier), catsco/deepseek-flash only.

Node  (catslog `source_memory_projection_node`):
  {id, kind: condition|consequence|procedure|pitfall, app, apis[], text, source_anchors[{episode, step, call_idx, sha}],
   support_anchors[], support_count, source_status, origin_episode, round, status: active|superseded, superseded_by}
Relation: {id, from, to, kind: requires|corrects|supports|contradicts, why, origin_episode}
  `A requires B`  : B must be delivered together with A (disclosure closure, not temporal order)
  `N corrects O`  : O is superseded by N (O is never delivered again; a reader citing O gets N)
  `A contradicts B`: unresolved conflict; both are delivered together
  `A supports B`  : weak association (never expands delivery)

Author   sees ONE finished episode (M0 call listing + deterministic E edges; outcome = official label on train, the
         agent's self-report on online dev/test streams, never a GT label) and the existing active D_clean nodes of the
         same apps; proposes records citing call idx numbers from the listing + typed relations / duplicate_of.
         The source_anchors (episode, step, call_idx, sha) are materialised deterministically from M0, never by the LLM.
Verifier 1. deterministic: kind/app/api exist in current API docs, >=1 anchor, every anchor resolves in M0 and at least
            one anchor is a call of the record's app, text length bounds, relation endpoints exist, no self loops;
         2. LLM rubric (separate call, sees the raw cited M0 calls): supported by the cited calls, durable (API behaviour,
            not one-off task data), specific; relation kind correct; duplicate really the same claim.
Offline: train 90 (`python -I clean_graph.py train`). Online: clean_episodes() on each finished round (no labels).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fenv  # noqa: E402

fenv.setup()
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
import llm  # noqa: E402
import memory as m1  # noqa: E402

KINDS = ("condition", "consequence", "procedure", "pitfall")
REL_KINDS = ("requires", "corrects", "supports", "contradicts")
GEN_AUTHOR = {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 4000}
GEN_VERIFY = {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 4000}
WAVE = 6
MAX_EXISTING = 30
MAX_CALL_LINES = 70

AUTHOR_SYS = """You are the AUTHOR of a durable memory graph for an AI agent that operates apps (amazon, spotify, gmail, venmo, \
phone, file_system, simple_note, splitwise, todoist, supervisor, ...) through Python API calls `apis.<app>.<api>(...)`.
You read ONE finished past episode (its raw API call log with call numbers #idx, and deterministic execution edges) and write \
at most 6 concise records that will help a future agent solve a DIFFERENT task with the same apps.

Record kinds:
- condition   : something that must hold / be done before an API call succeeds (auth, required arg, ordering).
- consequence : what a write call changes, or what goes wrong downstream if something is done/omitted.
- procedure   : a reliable multi-call recipe (which endpoints, which fields feed which args, pagination).
- pitfall     : an observed failure mode (error message) and the fix that worked.
Rules:
- Every record cites `anchors`: call numbers (#idx) from the listing that DIRECTLY evidence it (prefer the failing call and \
the call that fixed it). Never cite a number that is not in the listing.
- Durable API knowledge only: no task-specific names, amounts, dates, ids, passwords (generalise them).
- If the outcome is a failure or unknown, record only facts shown by explicit API responses, not the overall strategy.
- Do not restate generic facts already obvious from API docs; skip trivial records. Fewer, sharper records are better; [] is fine.
- Compare with EXISTING nodes: if a record states the same claim as an existing node, set "duplicate_of": "<node id>". \
Add relations between your records and/or existing nodes: "requires" (from must be delivered together with to, i.e. \
`to` is a precondition of `from`), "corrects" (from replaces an existing node that this evidence shows is wrong/outdated), \
"supports" (same direction, extra evidence), "contradicts" (unresolved conflict).
Reply with ONE JSON object only:
{"records":[{"key":"r1","kind":"pitfall","app":"amazon","apis":["place_order"],"text":"...","anchors":[23,25],\
"duplicate_of":null}],"relations":[{"from":"r1","to":"<record key or existing node id>","kind":"requires","why":"..."}]}"""

VERIFY_SYS = """You are the VERIFIER of proposed memory records for an API-using agent. For each proposed record you see the \
raw past API calls it cites. Accept a record only if ALL hold: (a) every factual claim is directly supported by the cited \
calls (status codes, error messages, arguments, responses) - no extrapolation; (b) it is durable API knowledge useful for \
other tasks, not one-off task data; (c) it is specific and actionable, not vague. For each relation accept only if its kind \
is correct for the two texts (requires = `to` is a precondition that must accompany `from`; corrects = `from` shows `to` is \
wrong/outdated; supports; contradicts). For each duplicate_of claim accept only if both state the same claim.
Think briefly; keep each "why" under 15 words. Reply with ONE JSON object only:
{"records":{"r1":{"ok":true,"why":"..."}},"relations":{"0":{"ok":false,"why":"..."}},"duplicates":{"r2":{"ok":true}}}"""


# ------------------------------------------------------------------ graph store
def gpath(name: str) -> Path:
    return fenv.INDEXF / f"dclean_{name}.json"


def epath(name: str) -> Path:
    return fenv.INDEXF / f"emb_dclean_{name}.json"


def empty_graph(name: str) -> dict:
    return {"name": name, "nodes": [], "relations": [], "next_node": 0, "next_rel": 0, "builds": []}


def load_graph(name: str) -> dict:
    p = gpath(name)
    return json.loads(p.read_text()) if p.exists() else empty_graph(name)


def save_graph(g: dict, vecs: dict) -> None:
    gpath(g["name"]).write_text(json.dumps(g, ensure_ascii=False, indent=0))
    epath(g["name"]).write_text(json.dumps(vecs))


def load_vecs(name: str) -> dict:
    p = epath(name)
    return json.loads(p.read_text()) if p.exists() else {}


def node_doc(n: dict) -> str:
    return f"{n['kind']} {n['app']} {' '.join(n.get('apis', []))} {n['text']}"


# ------------------------------------------------------------------ episode digest
def _args(c):
    a = {k: ix.mask(k, v) for k, v in (c.get("args") or {}).items()}
    return m1.trunc(json.dumps(a, ensure_ascii=False, default=str), 160)


def _msg(c):
    b = c.get("response_body")
    if c.get("status") != 200:
        m = b.get("message") or b.get("exception") if isinstance(b, dict) else b
        return m1.trunc(str(m), 160)
    return m1.trunc(json.dumps(b, ensure_ascii=False, default=str), 100)


def digest(ep: dict, status: str, E: list[dict]) -> tuple[str, set]:
    real = [c for c in ep["calls"] if c.get("app") and c.get("app") != "api_docs"]
    cited = {e[k]["call_idx"] for e in E for k in ixf.ANCHOR_KEYS if k in e}
    if len(real) > MAX_CALL_LINES:
        first, keep = set(), []
        for c in real:
            ep_key = (c["app"], c["api"])
            if c.get("status") != 200 or c["method"] in ix.WRITE or ep_key not in first or c["idx"] in cited:
                keep.append(c)
            first.add(ep_key)
        real = keep[:MAX_CALL_LINES]
    shown = {c["idx"] for c in real}
    lines = [f"Task instruction: {ep['specs']['instruction']}", f"Outcome: {status}", "", "API calls (#idx step app.api(args) -> status: message/response):"]
    lines += [f"#{c['idx']} s{c['step']} {c['app']}.{c['api']}({_args(c)}) -> {c.get('status')}: {_msg(c)}" for c in real]
    errs = [(s["step"], str(s["output"]).strip().splitlines()[-1][:160]) for s in ep["traj"].get("steps", [])
            if str(s.get("output", "")).startswith("Execution failed") and str(s["output"]).strip()]
    if errs:
        lines += ["", "Python-level execution errors (context only, not citable):"] + [f"step {s}: {m}" for s, m in errs[:6]]
    el = []
    for e in E:
        a = e["anchor"]["call_idx"]
        t = e["type"]
        if t == "precondition":
            el.append(f"[precondition] #{a} {e['app']}.{e['api']} failed '{m1.trunc(e['error_message'], 100)}' -> fixed at "
                      f"#{e['fix_anchor']['call_idx']} with arg diff {json.dumps(e['fix_diff'])}")
        elif t == "consequence" and e["tables"]:
            el.append(f"[consequence] #{a} {e['app']}.{e['api']} changed db tables {json.dumps(e['tables'])}")
        elif t == "auth_convention":
            el.append(f"[auth] #{a} {e['app']}.login args {json.dumps(e['arg_shape'])}")
        elif t == "pagination":
            el.append(f"[pagination] #{a}->#{e['next_anchor']['call_idx']} {e['app']}.{e['api']} returned page_limit={e['page_limit']} items, more pages followed")
        elif t == "handle_flow":
            el.append(f"[handle_flow] #{e['src_anchor']['call_idx']}->#{a} {e['src_app']}.{e['src_api']} `{e['src_field']}` -> {e['app']}.{e['api']}({e['arg']}=)")
        elif t == "completion_convention":
            el.append(f"[completion] #{a} supervisor.complete_task {'with answer' if e['answer_given'] else 'without answer'}")
    # keep the edge list bounded and deterministic: all preconditions/consequences/auth/completion, then the rest
    el = sorted(dict.fromkeys(el), key=lambda s: (not s.startswith(("[precondition]", "[consequence]", "[auth]", "[completion]")),))[:40]
    if el:
        lines += ["", "Deterministic execution edges E (derived from the log):"] + el
    return "\n".join(lines), shown | cited


def existing_block(g: dict, apps: set, query: str) -> tuple[str, list[str]]:
    cand = [n for n in g["nodes"] if n["status"] == "active" and n["app"] in apps]
    if len(cand) > MAX_EXISTING:
        bm = m1.BM25([node_doc(n) for n in cand])
        sc = bm.scores(query)
        order = sorted(range(len(cand)), key=lambda i: (-sc[i], cand[i]["id"]))[:MAX_EXISTING]
        cand = [cand[i] for i in sorted(order)]
    lines = [f"[{n['id']}] ({n['kind']}; {n['app']}: {', '.join(n.get('apis', []))}) {n['text']}" for n in cand]
    return ("EXISTING nodes for these apps:\n" + "\n".join(lines)) if lines else "EXISTING nodes for these apps: (none)", [n["id"] for n in cand]


def parse_json(s: str) -> dict | None:
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M)
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):          # first decodable object (handles trailing prose / several objects)
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(s[i:])
                if isinstance(obj, dict):
                    return obj
            except Exception:  # noqa: BLE001
                continue
    return None


# ------------------------------------------------------------------ author + verifier for one episode
def process_episode(g: dict, ep: dict, status: str, tag: dict) -> dict:
    E = [e for e in ixf.build_E_full(ep) if ixf.pin(e)]
    apps = set(ix.apps_called(ep["calls"])) | {"supervisor"}
    dig, shown = digest(ep, status, E)
    ex_block, ex_ids = existing_block(g, apps, dig[:2000])
    out = {"episode": ep["episode"], "status": status, "author_cost": 0.0, "verify_cost": 0.0, "proposed": 0,
           "proposed_relations": 0, "proposed_duplicates": 0, "det_reject": Counter(), "llm_reject": Counter(), "accepted": [],
           "accepted_relations": [], "accepted_duplicates": {}, "parse_fail": 0}
    r = llm.chat([{"role": "system", "content": AUTHOR_SYS}, {"role": "user", "content": f"{ex_block}\n\nEPISODE {ep['episode']}\n{dig}"}],
                 {**tag, "phase": "clean_author", "episode": ep["episode"]}, GEN_AUTHOR)
    out["author_cost"] = r["cost_usd"]
    prop = parse_json(r["content"])
    if prop is None:
        out["parse_fail"] += 1
        out["parse_fail_raw"] = {"who": "author", "finish": r.get("finish_reason"), "content": m1.trunc(r["content"], 400)}
        return out
    recs = [x for x in (prop.get("records") or []) if isinstance(x, dict)][:6]
    rels = [x for x in (prop.get("relations") or []) if isinstance(x, dict)][:12]
    out["proposed"], out["proposed_relations"] = len(recs), len(rels)
    out["proposed_duplicates"] = sum(1 for x in recs if x.get("duplicate_of"))
    by_idx = ixf.m0_by_idx(ep["episode"])
    nodes = {n["id"]: n for n in g["nodes"]}
    good = {}
    # ---- deterministic verification
    for x in recs:
        key = str(x.get("key") or f"r{len(good) + 1}")
        kind, app = x.get("kind"), x.get("app")
        apis = [str(a).split(".")[-1] for a in (x.get("apis") or [])][:4]
        text = str(x.get("text") or "").strip()
        try:
            anchors = sorted({int(str(a).lstrip("#")) for a in (x.get("anchors") or [])})
        except ValueError:
            anchors = []
        why = None
        if kind not in KINDS:
            why = "bad_kind"
        elif app not in fenv_apps():
            why = "unknown_app"
        elif any(ix.api_docs(app).get(a) is None for a in apis):
            why = "endpoint_not_in_docs"
        elif not (25 <= len(text) <= 450):
            why = "text_length"
        elif not anchors:
            why = "no_anchor"
        elif any(a not in by_idx or a not in shown for a in anchors):
            why = "anchor_unresolved"
        elif not any(by_idx[a].get("app") == app for a in anchors):
            why = "anchor_app_mismatch"
        if why:
            out["det_reject"][why] += 1
            out.setdefault("det_reject_examples", []).append({"why": why, "kind": kind, "app": app, "apis": apis, "anchors": anchors})
            continue
        dup = x.get("duplicate_of")
        if dup is not None and (dup not in nodes or nodes[dup]["app"] != app or dup not in ex_ids):
            out["det_reject"]["duplicate_target_invalid"] += 1
            dup = None
        good[key] = {"key": key, "kind": kind, "app": app, "apis": apis, "text": text, "anchors": anchors, "duplicate_of": dup}
    rel_ok = []
    for i, x in enumerate(rels):
        f, t, k = str(x.get("from")), str(x.get("to")), x.get("kind")
        valid_end = lambda e: e in good or (e in nodes and e in ex_ids)  # noqa: E731
        if k not in REL_KINDS:
            out["det_reject"]["rel_bad_kind"] += 1
        elif not (valid_end(f) and valid_end(t)) or f == t or (f not in good and t not in good):
            out["det_reject"]["rel_bad_endpoint"] += 1
        elif k == "corrects" and (f not in good or t not in nodes):
            out["det_reject"]["rel_corrects_must_target_existing"] += 1
        else:
            rel_ok.append((str(i), {"from": f, "to": t, "kind": k, "why": m1.trunc(str(x.get("why") or ""), 200)}))
    if not good:
        return out
    # ---- LLM rubric verification (separate call; sees raw cited calls)
    def raw(a):
        c = by_idx[a]
        return f"#{a} {c.get('app')}.{c.get('api')} args={_args(c)} -> {c.get('status')}: {m1.trunc(json.dumps(c.get('response_body'), ensure_ascii=False, default=str), 300)}"
    def txt(e):
        return good[e]["text"] if e in good else nodes[e]["text"]
    parts = ["PROPOSED RECORDS:"]
    for k, x in good.items():
        parts.append(f"[{k}] ({x['kind']}; {x['app']}: {', '.join(x['apis'])}) {x['text']}\n  cited calls:\n    " + "\n    ".join(raw(a) for a in x["anchors"][:4]))
        if x["duplicate_of"]:
            parts.append(f"  duplicate_of [{x['duplicate_of']}]: {nodes[x['duplicate_of']]['text']}")
    if rel_ok:
        parts.append("PROPOSED RELATIONS:")
        parts += [f"({i}) [{r['from']}] {m1.trunc(txt(r['from']), 160)}  --{r['kind']}-->  [{r['to']}] {m1.trunc(txt(r['to']), 160)}" for i, r in rel_ok]
    v = llm.chat([{"role": "system", "content": VERIFY_SYS}, {"role": "user", "content": f"Episode outcome: {status}\n" + "\n".join(parts)}],
                 {**tag, "phase": "clean_verify", "episode": ep["episode"]}, GEN_VERIFY)
    out["verify_cost"] = v["cost_usd"]
    ver = parse_json(v["content"])
    if ver is None:
        out["parse_fail"] += 1
        out["parse_fail_raw"] = {"who": "verifier", "finish": v.get("finish_reason"), "content": m1.trunc(v["content"], 400)}
        out["llm_reject"]["verifier_parse_fail"] += len(good)
        return out
    vr, vl, vd = ver.get("records") or {}, ver.get("relations") or {}, ver.get("duplicates") or {}
    acc_keys = set()
    for k, x in good.items():
        if not (vr.get(k) or {}).get("ok"):
            out["llm_reject"]["record_rejected"] += 1
            continue
        acc_keys.add(k)
        if x["duplicate_of"] and (vd.get(k) or {}).get("ok"):
            out["accepted_duplicates"][k] = x["duplicate_of"]
        x["source_anchors"] = [ixf.full_anchor(ep["episode"], a) for a in x["anchors"]]
        out["accepted"].append(x)
    for i, r in rel_ok:
        if not (vl.get(i) or {}).get("ok"):
            out["llm_reject"]["relation_rejected"] += 1
        elif (r["from"] in good and r["from"] not in acc_keys) or (r["to"] in good and r["to"] not in acc_keys):
            out["llm_reject"]["relation_endpoint_rejected"] += 1
        else:
            out["accepted_relations"].append(r)
    return out


_APPS = None


def fenv_apps():
    global _APPS
    if _APPS is None:
        _APPS = {p.stem for p in (ix.DATA / "api_docs" / "standard").glob("*.json")} - {"api_docs"}
    return _APPS


# ------------------------------------------------------------------ apply accepted proposals (deterministic)
def apply(g: dict, res: dict, id_prefix: str, round_idx: int) -> dict:
    nodes = {n["id"]: n for n in g["nodes"]}
    keymap, st = {}, Counter()
    for x in res["accepted"]:
        dup = res["accepted_duplicates"].get(x["key"])
        if dup and dup in nodes:
            n = nodes[dup]
            known = {(a["episode"], a["call_idx"]) for a in n["source_anchors"] + n["support_anchors"]}
            n["support_anchors"] += [a for a in x["source_anchors"] if (a["episode"], a["call_idx"]) not in known][:3]
            n["support_count"] += 1
            keymap[x["key"]] = dup
            st["merged_duplicates"] += 1
            continue
        nid = f"{id_prefix}N{g['next_node']}"
        g["next_node"] += 1
        n = {"id": nid, "kind": x["kind"], "app": x["app"], "apis": x["apis"], "text": x["text"],
             "source_anchors": x["source_anchors"], "support_anchors": [], "support_count": 1,
             "source_status": res["status"], "origin_episode": res["episode"], "round": round_idx,
             "status": "active", "superseded_by": None}
        g["nodes"].append(n)
        nodes[nid] = n
        keymap[x["key"]] = nid
        st["new_nodes"] += 1
    have = {(r["from"], r["to"], r["kind"]) for r in g["relations"]}
    for r in res["accepted_relations"]:
        f, t = keymap.get(r["from"], r["from"]), keymap.get(r["to"], r["to"])
        if f == t or f not in nodes or t not in nodes:
            st["rel_dropped_endpoint"] += 1
            continue
        if (f, t, r["kind"]) in have or (r["kind"] == "supports" and (f, t, "requires") in have):
            st["rel_deduplicated"] += 1
            continue
        if r["kind"] == "corrects":
            if nodes[t]["status"] != "active":
                st["rel_dropped_target_inactive"] += 1
                continue
            nodes[t]["status"], nodes[t]["superseded_by"] = "superseded", f
            st["superseded"] += 1
        g["relations"].append({"id": f"{id_prefix}R{g['next_rel']}", "from": f, "to": t, "kind": r["kind"], "why": r["why"],
                               "origin_episode": res["episode"]})
        g["next_rel"] += 1
        have.add((f, t, r["kind"]))
        st[f"rel_{r['kind']}"] += 1
    return dict(st)


def embed_new(g: dict, vecs: dict, tag: dict) -> int:
    todo = [n for n in g["nodes"] if n["id"] not in vecs]
    if todo:
        vs = llm.embed([node_doc(n) for n in todo], {**tag, "phase": "clean_embed"})
        for n, v in zip(todo, vs):
            nv = sum(x * x for x in v) ** 0.5 or 1.0
            vecs[n["id"]] = [x / nv for x in v]
    return len(todo)


def clean_episodes(base: str, name: str, exp: str, tids: list[str], status_of, id_prefix: str, round_idx: int,
                   tag: dict, log_path: Path | None = None) -> dict:
    """Incrementally clean episodes exp/tids into a copy of graph `base`, saved as graph `name`. status_of(ep) -> str."""
    g = load_graph(base) if base else empty_graph(name)
    vecs = dict(load_vecs(base)) if base else {}
    g = json.loads(json.dumps(g))
    g["name"] = name
    eps = [e for e in (ixf.load_episode(exp, t) for t in tids) if e is not None]
    t0 = time.time()
    agg = Counter()
    det, llmr, apl = Counter(), Counter(), Counter()
    for w in range(0, len(eps), WAVE):
        wave = eps[w:w + WAVE]
        snap = json.loads(json.dumps(g))
        with ThreadPoolExecutor(len(wave)) as ex:
            results = list(ex.map(lambda e: _safe(snap, e, status_of(e), tag), wave))
        for res in results:     # apply in deterministic (dataset) order
            st = apply(g, res, id_prefix, round_idx) if "error" not in res else {}
            agg["episodes"] += 1
            agg["errors"] += "error" in res
            for k in ("proposed", "proposed_relations", "proposed_duplicates", "parse_fail"):
                agg[k] += res.get(k, 0)
            agg["accepted_records"] += len(res.get("accepted", []))
            agg["accepted_relations"] += len(res.get("accepted_relations", []))
            agg["accepted_duplicates"] += len(res.get("accepted_duplicates", {}))
            det.update(res.get("det_reject", {}))
            llmr.update(res.get("llm_reject", {}))
            apl.update(st)
            agg["author_cost_usd"] += res.get("author_cost", 0.0)
            agg["verify_cost_usd"] += res.get("verify_cost", 0.0)
            if log_path:
                with log_path.open("a") as fh:
                    fh.write(json.dumps({**{k: (dict(v) if isinstance(v, Counter) else v) for k, v in res.items()}, "apply": st},
                                        ensure_ascii=False, default=str) + "\n")
    n_emb = embed_new(g, vecs, tag)
    build = {"base": base, "exp": exp, "n_episodes": len(eps), "round": round_idx, "wall_s": round(time.time() - t0, 1),
             **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in agg.items()}, "det_reject": dict(det),
             "llm_reject": dict(llmr), "apply": dict(apl), "embedded_nodes": n_emb,
             "nodes_total": len(g["nodes"]), "nodes_active": sum(n["status"] == "active" for n in g["nodes"]),
             "relations_total": len(g["relations"]), "relations_by_kind": dict(Counter(r["kind"] for r in g["relations"])),
             "nodes_by_kind": dict(Counter(n["kind"] for n in g["nodes"]))}
    p = agg["proposed"]
    build["accept_rate_records"] = round(agg["accepted_records"] / p, 4) if p else None
    pr = agg["proposed_relations"]
    build["accept_rate_relations"] = round(agg["accepted_relations"] / pr, 4) if pr else None
    g["builds"].append(build)
    save_graph(g, vecs)
    return build


def _safe(g, ep, status, tag):
    try:
        return process_episode(g, ep, status, tag)
    except llm.BudgetExceeded:
        raise
    except Exception as e:  # noqa: BLE001
        return {"episode": ep["episode"], "error": repr(e)[:500]}


def self_reported_status(ep: dict) -> str:
    return ix.build_D(ep, None)["status"]


# ------------------------------------------------------------------ retrieval over D_clean (shared by arms + branch)
class GraphIndex:
    def __init__(self, g: dict, vecs: dict):
        self.g = g
        self.nodes = g["nodes"]
        self.by_id = {n["id"]: n for n in self.nodes}
        self.vecs = vecs
        self.bm = m1.BM25([node_doc(n) for n in self.nodes]) if self.nodes else None
        self.nbr = {}
        for r in g["relations"]:
            self.nbr.setdefault(r["from"], []).append((r["kind"], "out", r["to"]))
            self.nbr.setdefault(r["to"], []).append((r["kind"], "in", r["from"]))

    def search(self, query: str, qvec=None, app=None, apps=None, k=5, active_only=True) -> list[str]:
        if not self.nodes:
            return []
        ok = [i for i, n in enumerate(self.nodes) if (not active_only or n["status"] == "active")
              and (app is None or n["app"] == app) and (apps is None or n["app"] in apps)]
        if not ok:
            return []
        b = self.bm.scores(query)
        rb = sorted(ok, key=lambda i: (-b[i], i))[:50]
        rankings = [[i for i in rb if b[i] > 0]]
        if qvec is not None:
            d = {i: sum(x * y for x, y in zip(qvec, self.vecs[self.nodes[i]["id"]])) for i in ok if self.nodes[i]["id"] in self.vecs}
            rankings.append(sorted(d, key=lambda i: (-d[i], i))[:50])
        return [self.nodes[i]["id"] for i in m1.rrf(rankings)][:k]


def train_status_fn():
    ev = json.loads((ix.RUN / "results" / "s1_nomem_train.eval.json").read_text())["individual"]

    def f(ep):   # train only: official labels are allowed for the offline memory (as in Stage 1/2)
        return "official_pass" if ev[ep["task_id"]]["success"] else "official_fail"
    return f


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default="train")
    a = ap.parse_args()
    ids = fenv.task_ids("train")[: a.limit or None]
    lp = fenv.INDEXF / f"cleanlog_{a.name}.jsonl"
    lp.unlink(missing_ok=True)
    b = clean_episodes("", a.name, "s1_nomem_train", ids, train_status_fn(), "T", 0,
                       {"arm": "clean", "exp": f"dclean_{a.name}"}, lp)
    print(json.dumps(b, indent=1))
    print(f"spent=${llm.spent():.4f}")
