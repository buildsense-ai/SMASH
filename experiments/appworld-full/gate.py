"""Layer 4: deterministic source verification + closure-aware withholding gate (+ v2 relevance gate and semantic verifier).

Every evidence item (a Branch brief, or a D_clean node the main loop wants to deliver) must pass:
  1. every cited source_anchor carries a sha, resolves in M0 by idx and matches that sha            (anchor_*)
  2. a Branch brief may only cite anchors that a tool actually returned in this branch run or that belong to the cited
     nodes                                                                                             (anchor_not_from_tools)
  3. every referenced endpoint exists in the current API docs (node app/apis, `apis.app.api` / `app.api` mentions in
     the claim) and every anchored successful call is still replayable under the current schema
                                                                                                       (endpoint_not_in_docs,
                                                                                                        anchor_not_replayable)
  4. closure-aware delivery (catslog react-memory-graph-contract "Required disclosure closure"):
       - `A requires B`: B's transitive required closure is delivered together with A, atomically; if any member is
         unverifiable or the closure exceeds MAX_CLOSURE the whole item is withheld          (closure_unverifiable / _over_budget)
       - `N corrects O` (O superseded): O is never delivered; a cited O is replaced by its active successor, or withheld
         if none verifies                                                                     (superseded_no_successor)
       - `A contradicts B`: B is co-delivered as an explicit conflict, or the item is withheld (conflict_unverifiable)
Full v2 (`verify_brief_v2`, Branch briefs only), applied after 1-4 in this order:
  5. relevance gate (deterministic): the claim must reference (claim text or its own D_clean nodes) at least one app.api that
     is an active/target endpoint of the current task (called, doc-inspected, or the trigger endpoint) (off_topic_endpoint);
     if cc v2.1 classified the task as a read-only `query` task, any referenced write endpoint (post/put/patch/delete) is
     withheld                                                                       (write_claim_on_query_task)
  6. claim-to-anchor semantic verification (catsco/deepseek-flash, D_clean Verifier rubric (a)): the claim must be directly
     supported by the exact raw M0 calls/responses it cites, without over-generalization or unstated assumptions; NO, a
     parse error or any verifier failure withholds the claim (fail-closed)          (semantic_unsupported)
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fenv  # noqa: E402

fenv.setup()
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402

MAX_CLOSURE = 4
APPS = {p.stem for p in (ix.DATA / "api_docs" / "standard").glob("*.json")}
API_MENTION = re.compile(r"(apis\.)?\b([a-z_]+)\.([a-z_]+)\b(\()?")
BARE_API = re.compile(r"\b([a-z]+(?:_[a-z]+)+)\b")
GEN_SEM = {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 1500}
SEM_RAW_CHARS = 1500
SEM_MAX_ANCHORS = 4
SEM_SYS = """You are the VERIFIER of a memory claim that a recall branch wants to show to an API-using agent. You see the claim \
and the exact raw past API calls (arguments, status, response) it cites. Rubric (same as the memory-record Verifier): accept \
only if every factual claim is directly supported by the cited calls (status codes, error messages, arguments, responses) - \
no extrapolation. Reject if the claim over-generalizes beyond what the cited calls show (e.g. 'always', 'every', 'union all \
sources', counts or fields not visible in the responses), relies on unstated assumptions, or recommends actions/endpoints \
whose effect the cited calls do not show. Think briefly. Reply with ONE JSON object only: {"supported": true|false, "why": "<15 words"}"""


def replayable(c: dict) -> bool:
    if c.get("status") != 200 or not c.get("app") or c.get("app") == "api_docs":
        return True
    d = ix.api_docs(c["app"]).get(c.get("api"))
    if d is None:
        return False
    params = {p["name"] for p in d["parameters"]}
    req = {p["name"] for p in d["parameters"] if p.get("required")}
    args = set(c.get("args") or {})
    return args <= params and req <= args


def check_anchor(a: dict):
    if not isinstance(a, dict) or "episode" not in a or "call_idx" not in a:
        return "anchor_malformed"
    ep = a["episode"]
    if not isinstance(ep, str) or ep.count("/") != 1 or not all(ep.split("/")):
        return "anchor_malformed"
    if not a.get("sha"):
        return "anchor_missing_sha"
    try:
        a = {**a, "call_idx": int(a["call_idx"])}
    except (TypeError, ValueError):
        return "anchor_malformed"
    c, why = ixf.resolve({k: v for k, v in a.items() if k != "step"})
    if c is None:
        return why
    if not replayable(c):
        return "anchor_not_replayable"
    return None


def mentioned_endpoints(text: str) -> list[tuple[str, str]]:
    """`apis.app.api`, `app.api(` or `app.some_api` (underscore) with a known app name; `amazon.com` is not a mention."""
    return [(a, b) for pre, a, b, paren in API_MENTION.findall(text or "")
            if a in APPS and a != "api_docs" and (pre or paren or "_" in b)]


def referenced_endpoints(text: str, extra_apps=()) -> set[tuple[str, str]]:
    """Explicit mentions (`mentioned_endpoints`) plus bare snake_case api names (`place_order`) that exist in the current docs
    of an app mentioned in the text or given in extra_apps."""
    refs = {(a, b) for a, b in mentioned_endpoints(text) if ix.api_docs(a).get(b) is not None}
    apps = {a for a, _ in refs} | {a for a in extra_apps if a in APPS and a != "api_docs"}
    for tok in set(BARE_API.findall(text or "")):
        for app in apps:
            if ix.api_docs(app).get(tok) is not None:
                refs.add((app, tok))
    return refs


def raw_call_line(c: dict) -> str:
    a = {k: ix.mask(k, v) for k, v in (c.get("args") or {}).items()}
    body = json.dumps(c.get("response_body"), ensure_ascii=False, default=str)
    if len(body) > SEM_RAW_CHARS:
        body = body[:SEM_RAW_CHARS] + f"...[+{len(body) - SEM_RAW_CHARS} chars]"
    return (f"{c.get('app')}.{c.get('api')}({json.dumps(a, ensure_ascii=False, default=str)}) -> status {c.get('status')}: "
            f"{body}")


def semantic_check(claim: str, raw_lines: list[str], tag: dict, chat=None) -> tuple[bool, str, float]:
    """One deepseek-flash call. -> (supported, why, cost_usd). Fail-closed: parse error / missing verdict -> False."""
    import llm
    from clean_graph import parse_json
    chat = chat or llm.chat
    user = f"CLAIM: {claim}\nCITED RAW PAST API CALLS:\n" + "\n".join(f"[{i + 1}] {x}" for i, x in enumerate(raw_lines))
    r = chat([{"role": "system", "content": SEM_SYS}, {"role": "user", "content": user}], {**tag, "phase": "branch_semverify"},
             GEN_SEM)
    obj = parse_json(r.get("content") or "")
    cost = float(r.get("cost_usd") or 0.0)
    if not isinstance(obj, dict) or not isinstance(obj.get("supported"), bool):
        return False, "parse_fail", cost
    return obj["supported"], str(obj.get("why", ""))[:200], cost


class Gate:
    def __init__(self, graph: dict):
        self.nodes = {n["id"]: n for n in graph.get("nodes", [])}
        self.req = defaultdict(list)
        self.conf = defaultdict(set)
        for r in graph.get("relations", []):
            if r["kind"] == "requires":
                self.req[r["from"]].append(r["to"])
            elif r["kind"] == "contradicts":
                self.conf[r["from"]].add(r["to"])
                self.conf[r["to"]].add(r["from"])
        self._node_cache: dict[str, str | None] = {}

    # ---- single node
    def node_problem(self, nid: str):
        if nid in self._node_cache:
            return self._node_cache[nid]
        n = self.nodes.get(nid)
        why = None
        if n is None:
            why = "unknown_node"
        elif n["app"] not in APPS or any(ix.api_docs(n["app"]).get(api) is None for api in n.get("apis", [])):
            why = "endpoint_not_in_docs"
        elif not n.get("source_anchors"):
            why = "no_anchor"
        else:
            for a in n["source_anchors"]:
                why = check_anchor(a)
                if why:
                    break
        self._node_cache[nid] = why
        return why

    def active(self, nid: str):
        """Follow corrects-supersession to the active head. -> (head_id | None, superseded: bool)."""
        seen, cur = set(), nid
        while cur in self.nodes and self.nodes[cur].get("status") == "superseded" and cur not in seen:
            seen.add(cur)
            cur = self.nodes[cur].get("superseded_by")
        if cur not in self.nodes or self.nodes[cur].get("status") != "active":
            return None, bool(seen)
        return cur, bool(seen)

    def closure(self, roots: list[str]):
        out, stack = [], list(roots)
        seen = set(roots)
        while stack:
            for t in self.req.get(stack.pop(), []):
                h, _ = self.active(t)
                if h is None:
                    return None, "closure_unverifiable"
                if h in seen:
                    continue
                if self.node_problem(h):
                    return None, "closure_unverifiable"
                seen.add(h)
                out.append(h)
                stack.append(h)
                if len(out) > MAX_CLOSURE:
                    return None, "closure_over_budget"
        return out, None

    def deliver_nodes(self, node_ids: list[str]):
        """Verified delivery of D_clean nodes: -> ({node_ids, closure, conflicts, notes}, None) | (None, reason)."""
        heads, notes = [], []
        for nid in node_ids:
            if nid not in self.nodes:
                return None, "unknown_node"
            h, sup = self.active(nid)
            if h is None:
                return None, "superseded_no_successor" if sup else "inactive_node"
            if sup:
                notes.append(f"{nid} superseded by {h} (corrects); delivered {h} instead")
            why = self.node_problem(h)
            if why:
                return None, why
            if h not in heads:
                heads.append(h)
        cl, why = self.closure(heads)
        if cl is None:
            return None, why
        conflicts = []
        for nid in heads + cl:
            for o in sorted(self.conf.get(nid, ())):
                if o in heads or o in cl or o in conflicts:
                    continue
                oh, _ = self.active(o)
                if oh is None:
                    continue   # the conflicting claim was itself corrected away
                if self.node_problem(oh):
                    return None, "conflict_unverifiable"
                conflicts.append(oh)
        return {"node_ids": heads, "closure": [self.nodes[i] for i in cl], "conflicts": [self.nodes[i] for i in conflicts],
                "notes": notes}, None

    # ---- Branch brief
    def verify_brief(self, brief: dict, seen: set):
        if not isinstance(brief, dict):
            return None, "malformed"
        anchors = brief.get("source_anchors") or []
        nids = [str(x) for x in (brief.get("node_ids") or [])]
        if not anchors and not nids:
            return None, "no_anchor"
        node_anchor_keys = {(a["episode"], a["call_idx"]) for nid in nids if nid in self.nodes
                            for a in self.nodes[nid].get("source_anchors", [])}
        for a in anchors:
            why = check_anchor(a)
            if why:
                return None, why
            key = (a["episode"], int(a["call_idx"]))
            if key not in seen and key not in node_anchor_keys:
                return None, "anchor_not_from_tools"
        for app, api in mentioned_endpoints(str(brief.get("claim", ""))):
            if ix.api_docs(app).get(api) is None:
                return None, "endpoint_not_in_docs"
        if nids:
            d, why = self.deliver_nodes(nids)
            if d is None:
                return None, why
        else:
            d = {"node_ids": [], "closure": [], "conflicts": [], "notes": []}
        return {"claim": str(brief.get("claim", ""))[:400], "source_anchors": anchors, **d}, None

    # ---- Full v2: relevance gate + claim-to-anchor semantic verification (Branch briefs only)
    def brief_endpoints(self, brief: dict, d: dict) -> set[tuple[str, str]]:
        own = [self.nodes[i] for i in d["node_ids"] if i in self.nodes]
        refs = referenced_endpoints(str(brief.get("claim", "")), [n["app"] for n in own])
        refs |= {(n["app"], api) for n in own for api in n.get("apis", [])}
        return refs

    def relevance(self, brief: dict, d: dict, targets, query_task: bool):
        refs = self.brief_endpoints(brief, d)
        if query_task and any(ix.api_method(a, b) in ix.WRITE for a, b in refs):
            return "write_claim_on_query_task"
        if not refs or not (refs & set(targets)):
            return "off_topic_endpoint"
        return None

    def cited_raw(self, d: dict) -> list[str]:
        anchors = list(d["source_anchors"]) or [a for i in d["node_ids"] for a in self.nodes[i].get("source_anchors", [])]
        out, seen = [], set()
        for a in anchors:
            key = (a["episode"], int(a["call_idx"]))
            if key in seen:
                continue
            seen.add(key)
            c, _ = ixf.resolve({k: v for k, v in {**a, "call_idx": int(a["call_idx"])}.items() if k != "step"})
            if c is not None:
                out.append(raw_call_line(c))
            if len(out) >= SEM_MAX_ANCHORS:
                break
        return out

    def verify_brief_v2(self, brief: dict, seen: set, targets, query_task: bool, semantic=None):
        """verify_brief (1-4) -> relevance gate (5) -> semantic verifier (6). semantic(claim, raw_lines) -> (ok, why, cost);
        None disables step 6. Returns (delivery | None, reason, info)."""
        d, why = self.verify_brief(brief, seen)
        if d is None:
            return None, why, {}
        why = self.relevance(brief, d, targets, query_task)
        if why:
            return None, why, {"refs": sorted(map(".".join, self.brief_endpoints(brief, d)))}
        if semantic is None:
            return d, None, {}
        raw = self.cited_raw(d)
        if not raw:
            return None, "semantic_unsupported", {"sem_why": "no_raw_anchor"}
        try:
            ok, sw, cost = semantic(d["claim"], raw)
        except Exception as e:  # noqa: BLE001  fail-closed (incl. BudgetExceeded)
            return None, "semantic_unsupported", {"sem_why": f"verifier_error:{type(e).__name__}"}
        if not ok:
            return None, "semantic_unsupported", {"sem_why": sw, "sem_cost": cost}
        return d, None, {"sem_why": sw, "sem_cost": cost}
