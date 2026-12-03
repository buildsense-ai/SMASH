"""catslog-faithful read-path gate (Steps 1-4 source re-proof only + Step 5 ordering/tagging; NO semantic or relevance veto).

Contract (catslog `docs/memory-graph-retrieval.md:70,86`, `agent_knowledge_closure_gate.go:14-24`, ADR 0020:70-77, blog.md:475):
  Input  = POINTERS only: D_clean / Feynman node ids and raw M0 call pointers (episode, call_idx). An optional `why` string
           from the Branch is a non-authoritative label; it is never rendered as evidence.
  Step 1 source      every node exists and is active (superseded -> its active successor), its app/apis exist in the
                     current API docs, every node anchor resolves in M0 by idx and matches its pinned sha; every M0 pointer
                     resolves and (if a sha was seen/supplied) matches it                       (unknown_node, anchor_*)
  Step 2 read-only   an M0 pointer must have been returned by a tool / Step-0 candidate in THIS branch run, a node pointer
                     must have been listed by a tool / Step-0 candidate (`seen_nodes`; None = not enforced, offline replay)
                                                                                                (not_read)
  Step 3 schema      anchored successful calls still replayable under the current API docs        (anchor_not_replayable)
  Step 4 closure     `requires` closure co-delivered atomically (<= MAX_CLOSURE), `contradicts` co-delivered,
                     `corrects`-superseded nodes never delivered                                   (closure_*, conflict_*)
  Step 5 ordering + tagging only: target endpoints first, then same-app, then analogies tagged `[analogous: app.api]`;
         write endpoints on a cc-v2.1 query task tagged `[write endpoint; task looks read-only]`; packed whole-item into
         BUDGET chars. Nothing that passed 1-4 is deleted for relevance; items beyond the budget are logged `over_budget`.
The rendered body is ONLY gate-read source text: node text (a draft written on the write path, labelled as such) + the raw
M0 call lines it cites + the requires closure. No LLM restatement is ever rendered (blog.md:475).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fenv  # noqa: E402

fenv.setup()
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
from gate import APPS, check_anchor, referenced_endpoints, replayable  # noqa: E402

MAX_CLOSURE = 4
NON_STATE_WRITES = {"login", "logout"}   # POST/DELETE auth calls: not task-state writes, never tagged as such
_APP_WORDS = {"simple_note": ("simple note", "simplenote", "note"), "file_system": ("file system", "file", "folder", "directory"),
              "phone": ("phone", "text message", "sms", "contact"), "amazon": ("amazon",), "gmail": ("gmail", "email")}


def mentioned_apps(instruction: str, allowed) -> set:
    """Apps named in the task instruction (word match). Used only for Step-5 tagging: an item whose app is neither named
    in the instruction nor touched by the agent yet is tagged [analogous: ...]. allowed_apps is NOT used as the active set
    (in AppWorld it lists every app, which made the analogy tag a no-op - smoke 5238afc_1)."""
    t = " " + re.sub(r"[^a-z0-9]+", " ", (instruction or "").lower()) + " "
    out = {"supervisor"}
    for a in allowed or ():
        words = _APP_WORDS.get(a, (a.replace("_", " "),))
        if any(f" {w} " in t or f" {w}s " in t for w in words):
            out.add(a)
    return out
BUDGET = 5000
RESP_CHARS = 260
SECRET = re.compile(r"pass|token|secret|otp|cvv|card_number", re.I)


def deep_mask(obj, depth=0):
    if depth > 8:
        return obj
    if isinstance(obj, dict):
        return {k: ("<secret>" if SECRET.search(str(k)) else deep_mask(v, depth + 1)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_mask(x, depth + 1) for x in obj]
    return obj


def m0_line(episode: str, c: dict, resp_chars: int = RESP_CHARS) -> str:
    a = deep_mask(c.get("args") or {})
    b = c.get("response_body")
    if c.get("status") != 200 and isinstance(b, dict):
        b = b.get("message") or b.get("exception") or b
    body = json.dumps(deep_mask(b), ensure_ascii=False, default=str)
    if len(body) > resp_chars:
        body = body[:resp_chars] + f"...[+{len(body) - resp_chars} chars]"
    return (f"{episode}#{c['idx']} {c.get('app')}.{c.get('api')}({json.dumps(a, ensure_ascii=False, default=str)[:200]}) "
            f"-> {c.get('status')}: {body}")


def node_endpoints(n: dict) -> set[tuple[str, str]]:
    out = {(n["app"], a) for a in n.get("apis", []) if a}
    for a in n.get("chain", []) or []:
        c = ixf.m0_by_idx(a["episode"]).get(a["call_idx"])
        if c and c.get("app") and c.get("app") != "api_docs":
            out.add((c["app"], c["api"]))
    return out


class FaithfulGate:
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
        self._np: dict[str, str | None] = {}

    # ---------------------------------------------------------------- Step 1 + 3 (node)
    def node_problem(self, nid: str):
        if nid in self._np:
            return self._np[nid]
        n = self.nodes.get(nid)
        why = None
        if n is None:
            why = "unknown_node"
        elif n["app"] not in APPS or any(ix.api_docs(n["app"]).get(a) is None for a in n.get("apis", []) if a):
            why = "endpoint_not_in_docs"
        elif not n.get("source_anchors"):
            why = "no_anchor"
        else:
            for a in list(n["source_anchors"]) + list(n.get("chain") or []):
                why = check_anchor(a)
                if why:
                    break
        self._np[nid] = why
        return why

    def active(self, nid: str):
        seen, cur = set(), nid
        while cur in self.nodes and self.nodes[cur].get("status") == "superseded" and cur not in seen:
            seen.add(cur)
            cur = self.nodes[cur].get("superseded_by")
        if cur not in self.nodes or self.nodes[cur].get("status") != "active":
            return None, bool(seen)
        return cur, bool(seen)

    def closure(self, roots: list[str]):
        out, stack, seen = [], list(roots), set(roots)
        while stack:
            for t in self.req.get(stack.pop(), []):
                h, _ = self.active(t)
                if h is None or self.node_problem(h):
                    return None, "closure_unverifiable"
                if h in seen:
                    continue
                seen.add(h)
                out.append(h)
                stack.append(h)
                if len(out) > MAX_CLOSURE:
                    return None, "closure_over_budget"
        return out, None

    # ---------------------------------------------------------------- Steps 1-4 for one pointer
    def check_node(self, nid: str, seen_nodes):
        nid = str(nid)
        if nid not in self.nodes:
            return None, "unknown_node"
        if seen_nodes is not None and nid not in seen_nodes:
            return None, "not_read"
        h, sup = self.active(nid)
        if h is None:
            return None, "superseded_no_successor" if sup else "inactive_node"
        why = self.node_problem(h)
        if why:
            return None, why
        cl, why = self.closure([h])
        if cl is None:
            return None, why
        conflicts = []
        for x in [h] + cl:
            for o in sorted(self.conf.get(x, ())):
                if o in cl or o == h or o in conflicts:
                    continue
                oh, _ = self.active(o)
                if oh is None:
                    continue
                if self.node_problem(oh):
                    return None, "conflict_unverifiable"
                conflicts.append(oh)
        return {"type": "node", "id": h, "asked": nid, "superseded_from": nid if sup else None, "closure": cl,
                "conflicts": conflicts}, None

    def check_call(self, ptr: dict, seen_calls):
        """ptr = {episode, call_idx[, sha]}; seen_calls: {(episode, idx): sha} returned by tools in this run (None = no check)."""
        if not isinstance(ptr, dict) or "episode" not in ptr or "call_idx" not in ptr:
            return None, "anchor_malformed"
        ep = ptr["episode"]
        if not isinstance(ep, str) or ep.count("/") != 1 or not all(ep.split("/")):
            return None, "anchor_malformed"
        try:
            idx = int(ptr["call_idx"])
        except (TypeError, ValueError):
            return None, "anchor_malformed"
        key = (ep, idx)
        if seen_calls is not None and key not in seen_calls:
            return None, "not_read"
        sha = ptr.get("sha") or (seen_calls or {}).get(key)
        c = ixf.m0_by_idx(ep).get(idx)
        if c is None:
            return None, "anchor_missing"
        if sha and ix.call_sha(c) != sha:
            return None, "anchor_hash_drift"
        if not replayable(c):
            return None, "anchor_not_replayable"
        return {"type": "call", "episode": ep, "call_idx": idx, "sha": ix.call_sha(c)}, None

    def check_edge(self, e: dict):
        """Deterministic E edge pointer (read by the Branch's Step-0 E lookup): every anchor re-proved (idx, sha, schema)."""
        anchors = [e[k] for k in ("anchor", "fix_anchor", "next_anchor", "src_anchor") if k in e]
        if not anchors:
            return None, "no_anchor"
        for a in anchors:
            why = check_anchor(a)
            if why:
                return None, why
        if ix.api_docs(e["app"]).get(e["api"]) is None:
            return None, "endpoint_not_in_docs"
        return {"type": "edge", "id": e["id"], "edge": e, "anchors": anchors}, None

    # ---------------------------------------------------------------- endpoints / rendering
    def item_endpoints(self, it: dict) -> set[tuple[str, str]]:
        if it["type"] == "edge":
            return {(it["edge"]["app"], it["edge"]["api"])}
        if it["type"] == "call":
            c = ixf.m0_by_idx(it["episode"])[it["call_idx"]]
            return {(c["app"], c["api"])} if c.get("app") and c.get("app") != "api_docs" else set()
        out = set()
        for nid in [it["id"]] + it["closure"]:
            out |= node_endpoints(self.nodes[nid])
        return out

    def render_node(self, nid: str, prefix: str, max_chain: int = 6) -> list[str]:
        n = self.nodes[nid]
        a = n["source_anchors"][0]
        meta = [n["kind"], n.get("scope") or ("durable" if n.get("layer") != "episode" else "episodic"), f"{n['app']}."
                + ("/".join(n.get("apis", [])) or "*")]
        if n.get("support_count", 1) > 1:
            meta.append(f"support {n['support_count']}")
        if n.get("source_status"):
            meta.append(n["source_status"])
        meta.append("draft")
        lines = [f"{prefix}[{nid} | {' | '.join(meta)} | src {a['episode']}#{a['call_idx']}] {n['text']}"]
        chain = list(n.get("chain") or [])[:max_chain] if n.get("layer") == "episode" else list(n["source_anchors"])[:1]
        for x in chain:
            c = ixf.m0_by_idx(x["episode"]).get(x["call_idx"])
            if c is not None:
                lines.append("      raw " + m0_line(x["episode"], c))
        return lines

    def render(self, it: dict, tags: list[str], label: str = "") -> str:
        tg = "".join(f"[{t}] " for t in tags)
        lab = f" (branch label, unverified: {label[:100]})" if label else ""
        if it["type"] == "call":
            c = ixf.m0_by_idx(it["episode"])[it["call_idx"]]
            return f"- {tg}raw past call {m0_line(it['episode'], c, 400)}{lab}"
        if it["type"] == "edge":
            e = it["edge"]
            extra = ""
            if e["type"] == "precondition":
                extra = f" fix arg diff {json.dumps(e['fix_diff'], ensure_ascii=False)[:200]}"
            elif e["type"] == "pagination":
                extra = f" page_limit={e['page_limit']} returned full, next page followed"
            elif e["type"] == "consequence":
                extra = f" db tables changed {json.dumps(e['tables'])[:160]}"
            elif e["type"] == "auth_convention":
                extra = f" login arg shape {json.dumps(e['arg_shape'])[:160]}"
            lines = [f"- {tg}[E {e['type']} {e['app']}.{e['api']} | {e.get('source_status', '?')}]{extra}"]
            for a in it["anchors"][:2]:
                c = ixf.m0_by_idx(a["episode"]).get(a["call_idx"])
                if c is not None:
                    lines.append("      raw " + m0_line(a["episode"], c, 200))
            return "\n".join(lines)
        lines = self.render_node(it["id"], f"- {tg}")
        if lab:
            lines[0] += lab
        if it["superseded_from"]:
            lines.append(f"    ({it['superseded_from']} superseded by {it['id']} via corrects)")
        for x in it["closure"]:
            lines += self.render_node(x, "    requires ", 3)
        for x in it["conflicts"]:
            lines += self.render_node(x, "    CONFLICTS WITH ", 2)
        return "\n".join(lines)

    # ---------------------------------------------------------------- Step 5
    def tags(self, it: dict, targets: set, active_apps: set, query_task: bool) -> tuple[int, list[str]]:
        eps = self.item_endpoints(it)
        tags = []
        if it["type"] == "node" and self.nodes[it["id"]].get("layer") == "episode":
            tags.append(f"past episode {self.nodes[it['id']].get('origin_episode', '?').split('/')[-1]}: "
                        f"{self.nodes[it['id']].get('source_status', '?')}")
        hit = eps & set(targets)
        same_app = {a for a, _ in eps} & set(active_apps)
        if hit:
            rank = 0
        elif same_app:
            rank = 1
        else:
            rank = 2
            if eps:
                tags.append("analogous: " + ", ".join(sorted(f"{a}.{b}" for a, b in eps))[:80])
        if query_task and any(ix.api_method(a, b) in ix.WRITE for a, b in eps
                              if (a, b) != ("supervisor", "complete_task") and b not in NON_STATE_WRITES):
            tags.append("write endpoint; task looks read-only")
        return rank, tags

    def gate(self, pointers: list[dict], seen_calls=None, seen_nodes=None, targets=(), active_apps=(), query_task=False,
             exclude=(), budget: int = BUDGET):
        """pointers: [{"node_id": id} | {"episode", "call_idx"[, "sha"]}, optional "why"]. exclude: keys already delivered
        (node ids, (episode, idx) tuples) -> candidate-level dedup. Returns (rendered_items, log)."""
        log = {"pointers": len(pointers), "withheld": Counter(), "passed_1_4": 0, "deduped": 0, "over_budget": 0,
               "delivered": [], "types": Counter(), "tags": Counter()}
        ok, keys = [], set()
        for i, p in enumerate(pointers):
            if "node_id" in p:
                it, why = self.check_node(p["node_id"], seen_nodes)
            elif "edge" in p:
                it, why = self.check_edge(p["edge"])
            else:
                it, why = self.check_call(p, seen_calls)
            if it is None:
                log["withheld"][why] += 1
                continue
            log["passed_1_4"] += 1
            key = self.key(it)
            cover = {key} | self.anchor_keys(it)
            if key in keys or key in exclude or (it["type"] != "call" and len(cover) > 1 and cover - {key} <= set(exclude) | keys):
                log["deduped"] += 1
                continue
            keys.add(key)
            rank, tags = self.tags(it, set(targets), set(active_apps), query_task)
            ok.append((rank, i, it, tags, str(p.get("why") or "")))
        ok.sort(key=lambda x: (x[0], x[1]))
        out, used = [], 0
        for rank, i, it, tags, label in ok:
            txt = self.render(it, tags, label)
            if used + len(txt) + 1 > budget:
                log["over_budget"] += 1
                continue
            used += len(txt) + 1
            out.append(txt)
            key = self.key(it)
            eps = sorted(f"{a}.{b}" for a, b in self.item_endpoints(it))
            typ = (f"node:{self.nodes[it['id']].get('layer', 'rule')}:{self.nodes[it['id']]['kind']}" if it["type"] == "node"
                   else f"E:{it['edge']['type']}" if it["type"] == "edge" else "m0_call")
            log["types"][typ] += 1
            for t in tags:
                log["tags"][t.split(":")[0]] += 1
            log["delivered"].append({"key": key if isinstance(key, str) else list(key), "type": typ, "rank": rank, "tags": tags,
                                     "endpoints": eps, "chars": len(txt), "values": self.values(it),
                                     "anchors": [list(k) for k in sorted(self.anchor_keys(it) or {key})]})
        return out, log

    def key(self, it: dict):
        return it["id"] if it["type"] in ("node", "edge") else (it["episode"], it["call_idx"])

    def anchor_keys(self, it: dict) -> set:
        if it["type"] == "node":
            n = self.nodes[it["id"]]
            return {(a["episode"], a["call_idx"]) for a in n["source_anchors"] + list(n.get("chain") or [])}
        if it["type"] == "edge":
            return {(a["episode"], a["call_idx"]) for a in it["anchors"]}
        return {(it["episode"], it["call_idx"])}

    def values(self, it: dict) -> list:
        """Literal argument values (non-secret strings 4..40 chars) of the raw calls the item renders (citation analysis)."""
        out = set()
        for ep, idx in sorted(self.anchor_keys(it)):
            c = ixf.m0_by_idx(ep).get(idx) or {}
            for k, v in (c.get("args") or {}).items():
                if isinstance(v, str) and 4 <= len(v) <= 40 and not SECRET.search(str(k)) and k != "access_token":
                    out.add(v)
        return sorted(out)[:12]
