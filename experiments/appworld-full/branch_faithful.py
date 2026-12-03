"""catslog-faithful async Recall Branch (ADR 0019 / 0023, blog.md:152-158, 314-316, 475).

* Exclusive divergent channel to memory: Feynman v2 nodes + E + raw M0 (what the main loop may see depends on the arm).
* Trigger at task_start; afterwards every new main-agent observation is streamed in as a CUE (new app, 4xx error, new
  endpoint called / doc-inspected). write_prep is NOT an async trigger (pre-action constraints stay synchronous: Det in
  B-hybrid; in A-faithful the Branch's own $0 Step 0 runs the same instant the cue arrives).
* Step 0 ($0, synchronous with the cue): deterministic candidates (Feynman hybrid search keyed by the cue, + E edge pointers
  when the arm gives the Branch exclusive E access) -> gate_faithful -> outbox immediately.
* LLM exploration (catsco/deepseek-flash): <= MAX_RUNS runs per task (task_start, then the first error/new-app cue batch),
  each <= 2 rounds. Round 1 may read (<= 3 tools) AND already submit; round 2 must submit_evidence and also sees the cues
  that arrived meanwhile. Every submit_evidence is gated and put in the outbox AS SOON AS it returns (partial delivery).
* Output = POINTERS only: submit_evidence(node_ids, calls[(episode, call_idx)], why_relevant). The gate renders the source
  (node text + raw M0 lines + requires closure); why_relevant is a non-authoritative label.
* Candidate-level dedup: anything already delivered (by the Branch, or by Det in B-hybrid) is excluded from the candidate
  lists, search results and the gate (`exclude`), never by telling the LLM to "look for what is missing".
* Observability per item: candidate -> read -> gated -> delivered(step) -> (cited, outcome: analysis).
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fv2env  # noqa: E402

fv2env.setup()
import index as ix  # noqa: E402
from gate_faithful import mentioned_apps  # noqa: E402
import index_full as ixf  # noqa: E402
import llm  # noqa: E402
import memory as m1  # noqa: E402
from branch_agent import _call_line, chat_raw  # noqa: E402
from clean_graph import parse_json  # noqa: E402

MAX_RUNS = 2
MAX_TOOLS = 3
MAX_PTRS = 4
N_CAND = 8
TOOL_CHARS = 2500
GEN = {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 1500}
R2_MODE = "json"   # forced | auto_hint | json. Probe on 4441ee9_1: forced -> model called search tools (0 delivered), auto_hint -> empty submit, json -> 7 gated
R2_HINT = ("Read budget exhausted. Now deliver: call submit_evidence with up to 4 node_ids and up to 4 calls you have seen "
           "above (empty lists if nothing is useful). Do not call any other tool.")
R2_JSON = ("Read budget exhausted. Reply with ONLY a JSON object {\"node_ids\": [...], \"calls\": [{\"episode\": ..., "
           "\"call_idx\": ...}]} selecting up to 4 nodes and 4 calls you have seen above (empty lists if nothing is useful).")

SYS = """You are a read-only memory RECALL BRANCH running beside a main agent that solves an app task with Python API calls \
(apis.<app>.<api>(...)). You have access to the experience memory: EPISODE records of past tasks (what was done, key \
calls, outcome incl. failures), durable RULE records, and the raw past API call logs. The main agent cannot see this memory; \
you choose what it sees. You only SELECT pointers - the system renders the exact source text for the main agent.
Useful evidence: past episodes of similar tasks (same apps / same kind of goal, incl. failures), failure->fix pairs, side \
effects of write calls, where argument values come from, pagination, completion conventions. Analogous evidence from another \
app is allowed (it will be tagged as an analogy).
You get at most 2 turns. Turn 1: you may call up to 3 read tools (search_memory, trace_execution, read_m0) and may ALREADY \
call submit_evidence for clearly relevant candidates (it is delivered immediately). Turn 2: call submit_evidence (again) \
with anything else worth delivering. At most 4 node_ids and 4 calls per submission; copy ids/episodes/call_idx exactly as \
shown; empty lists are fine."""

TOOLS = [
    {"type": "function", "function": {"name": "search_memory", "description": "Hybrid (BM25 + dense) search over the experience "
     "memory (episode + rule nodes) with 1-hop relations.", "parameters": {"type": "object", "properties": {
         "query": {"type": "string"}, "app": {"type": "string", "description": "optional app filter"},
         "layer": {"type": "string", "enum": ["episode", "rule"]}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "trace_execution", "description": "A past API call with neighbouring calls and its "
     "execution edges (4xx->200 fix diff, value flow, db side effects, pagination).", "parameters": {"type": "object",
     "properties": {"episode": {"type": "string"}, "call_idx": {"type": "integer"}}, "required": ["episode", "call_idx"]}}},
    {"type": "function", "function": {"name": "read_m0", "description": "Exact raw past API call + response.",
     "parameters": {"type": "object", "properties": {"episode": {"type": "string"}, "call_idx": {"type": "integer"}},
                    "required": ["episode", "call_idx"]}}},
    {"type": "function", "function": {"name": "submit_evidence", "description": "Deliver pointers to the main agent now.",
     "parameters": {"type": "object", "properties": {
         "node_ids": {"type": "array", "items": {"type": "string"}},
         "calls": {"type": "array", "items": {"type": "object", "properties": {"episode": {"type": "string"},
                                                                               "call_idx": {"type": "integer"}},
                                              "required": ["episode", "call_idx"]}},
         "why_relevant": {"type": "string", "description": "short label, not shown as evidence"}}, "required": ["node_ids"]}}},
]


def node_line(n: dict, text_chars: int = 420) -> str:
    anc = "; ".join(f"{a['episode']}#{a['call_idx']}" for a in (n.get("chain") or n["source_anchors"])[:4])
    return (f"[{n['id']}] ({n.get('layer', 'rule')}; {n['kind']}; {n['app']}: {', '.join(n.get('apis', []))}; "
            f"{n.get('source_status', '?')}; support {n.get('support_count', 1)}) {m1.trunc(n['text'], text_chars)} | calls {anc}")


class Tools:
    def __init__(self, br: "FaithfulBranch", tag: dict):
        self.br, self.tag = br, tag
        self.calls = Counter()

    def _see_node(self, n):
        self.br.seen_nodes.add(n["id"])
        for a in list(n["source_anchors"]) + list(n.get("chain") or []):
            self.br.seen_calls[(a["episode"], a["call_idx"])] = a.get("sha")

    def search_memory(self, query: str, app=None, layer=None, **_):
        self.calls["search_memory"] += 1
        q = str(query)[:300]
        v = llm.embed([q], {**self.tag, "phase": "branch_embed"})[0]
        nv = sum(x * x for x in v) ** 0.5 or 1.0
        ex = self.br.excluded_nodes()
        ids = self.br.fi.search(q, [x / nv for x in v], app=app or None, layer=layer or None, k=5, exclude=ex)
        if not ids:
            return "no matching nodes (or all already delivered)"
        out = []
        for nid in ids:
            n = self.br.fi.by_id[nid]
            self._see_node(n)
            out.append(node_line(n))
            for kind, d, other in self.br.fi.nbr.get(nid, [])[:4]:
                o = self.br.fi.by_id.get(other)
                if o and o["status"] == "active" and other not in ex:
                    self._see_node(o)
                    out.append(f"   {'--' + kind + '-->' if d == 'out' else '<--' + kind + '--'} {node_line(o, 200)}")
        return m1.trunc("\n".join(out), TOOL_CHARS)

    def _mark(self, ep, c):
        self.br.seen_calls[(ep, c["idx"])] = ix.call_sha(c)

    def trace_execution(self, episode: str, call_idx=None, **_):
        self.calls["trace_execution"] += 1
        calls = [c for c in ix.m0_calls(str(episode)) if c.get("app") and c.get("app") != "api_docs"]
        pos = next((i for i, c in enumerate(calls) if call_idx is not None and c["idx"] == int(call_idx)), None)
        if pos is None:
            return f"no API call {call_idx} in {episode}"
        c = calls[pos]
        out = ["TARGET " + _call_line(c), "neighbours:"]
        self._mark(episode, c)
        for x in calls[max(0, pos - 2):pos] + calls[pos + 1:pos + 4]:
            out.append("  " + _call_line(x))
            self._mark(episode, x)
        for e in self.br.E_by_anchor.get((episode, c["idx"]), [])[:8]:
            if e["type"] == "precondition":
                out.append(f"  precondition: '{m1.trunc(e['error_message'], 100)}' fixed at #{e['fix_anchor']['call_idx']} "
                           f"with arg diff {json.dumps(e['fix_diff'])}")
                fc = ixf.m0_by_idx(episode).get(e["fix_anchor"]["call_idx"])
                if fc:
                    self._mark(episode, fc)
            elif e["type"] == "consequence":
                out.append(f"  consequence: changed tables {json.dumps(e['tables'])}")
            elif e["type"] == "handle_flow":
                out.append(f"  value flow: {e['src_app']}.{e['src_api']} `{e['src_field']}` (#{e['src_anchor']['call_idx']}) -> {e['arg']}=")
            elif e["type"] == "pagination":
                out.append(f"  pagination: page_limit={e['page_limit']} full page, next at #{e['next_anchor']['call_idx']}")
        return m1.trunc("\n".join(out), TOOL_CHARS)

    def read_m0(self, episode: str, call_idx, **_):
        self.calls["read_m0"] += 1
        c = ixf.m0_by_idx(str(episode)).get(int(call_idx))
        if c is None:
            return f"no call {call_idx} in {episode}"
        self._mark(episode, c)
        return m1.trunc(_call_line(c) + "\nresponse: " + m1.trunc(json.dumps(c.get("response_body"), default=str, ensure_ascii=False), 1500),
                        TOOL_CHARS)

    def dispatch(self, name: str, args: dict) -> str:
        fn = {"search_memory": self.search_memory, "trace_execution": self.trace_execution, "read_m0": self.read_m0}.get(name)
        if fn is None:
            self.calls["invalid_tool"] += 1
            return f"unknown tool {name!r}"
        try:
            return fn(**(args or {}))
        except llm.BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001
            self.calls["tool_error"] += 1
            return f"tool error: {type(e).__name__}: {m1.trunc(str(e), 200)}"


class FaithfulBranch:
    """Per-arm object; reset() per task. Thread-safe outbox; all LLM work in one background thread."""

    def __init__(self, fi, gate, E_by_anchor: dict, qvecs: dict, e_step0: bool):
        self.fi, self.gate, self.E_by_anchor, self.qvecs, self.e_step0 = fi, gate, E_by_anchor, qvecs, e_step0
        self.pool = ThreadPoolExecutor(1)
        self.lock = threading.Lock()

    # ------------------------------------------------------------ per task
    def reset(self, ctx: dict, tag: dict, query_task: bool, external_exclude=None):
        self.ctx, self.tag, self.query_task = ctx, tag, query_task
        self.external_exclude = external_exclude or (lambda: set())
        self.outbox: list[dict] = []
        self.delivered: set = set()          # keys delivered or queued (node id, edge id, (episode, idx))
        self.seen_nodes: set = set()
        self.seen_calls: dict = {}
        self.targets: set = set()
        self.apps: set = set(ctx.get("allowed_apps") or [])       # retrieval scope
        self.active: set = mentioned_apps(ctx.get("instruction"), self.apps)   # tagging: named in instruction or touched
        self.pending: list[dict] = []        # cues not yet seen by an LLM run
        self.stream: list[dict] = []         # cues arriving while a run is in flight (fed into its round 2)
        self.inflight = None
        self.runs = 0
        self.log = {"cues": Counter(), "step0_candidates": 0, "step0_gated": 0, "llm_runs": 0, "llm_calls": 0, "tool_calls": Counter(),
                    "cost_usd": 0.0, "submitted_pointers": 0, "gated_items": 0, "withheld": Counter(), "deduped": 0,
                    "delivered_items": 0, "late_runs": 0, "late_items": 0, "parse_fail": 0, "latency_s": [], "items": [],
                    "runs": [], "block_chars": 0, "inject_steps": [], "streamed_cues_used": 0, "candidates_shown": 0}

    def excluded_nodes(self) -> set:
        return {k for k in self.delivered | self.external_exclude() if isinstance(k, str)}

    def _exclude(self) -> set:
        return self.delivered | self.external_exclude()

    def _gate(self, pointers: list[dict], origin: str, seen_calls=None, seen_nodes=None, step=None):
        with self.lock:
            tg, apps, ex = set(self.targets), set(self.active), self._exclude()
        items, lg = self.gate.gate(pointers, seen_calls=seen_calls, seen_nodes=seen_nodes, targets=tg, active_apps=apps,
                                   query_task=self.query_task, exclude=ex, budget=10 ** 9)
        with self.lock:
            self.log["withheld"].update(lg["withheld"])
            self.log["deduped"] += lg["deduped"]
            self.log["gated_items"] += len(items)
            for txt, meta in zip(items, lg["delivered"]):
                k = meta["key"] if isinstance(meta["key"], str) else tuple(meta["key"])
                self.delivered.add(k)
                self.outbox.append({"text": txt, "meta": {**meta, "origin": origin, "gated_at": time.time(), "cue_step": step}})
        return len(items)

    # ------------------------------------------------------------ Step 0 (deterministic, $0, synchronous)
    def step0(self, cue: dict, e_edges: list[dict]):
        kind = cue["kind"]
        qv = self.qvecs.get(self.ctx["task_id"])
        ex = self.excluded_nodes()
        if kind == "task_start":
            ids = self.fi.search(self.ctx["instruction"], qv, apps=self.apps | {"supervisor"}, k=3, exclude=ex)
        elif kind == "new_app":
            ids = self.fi.search(self.ctx["instruction"], qv, app=cue["app"], k=2, exclude=ex)
        elif kind == "error":
            ids = self.fi.search(f"{cue['api']} {cue['detail']}", None, app=cue["app"], kinds=("pitfall", "condition", "episode"), k=2,
                                 exclude=ex)
        else:
            ids = []
        ptrs = [{"node_id": i} for i in ids] + ([{"edge": e} for e in e_edges] if self.e_step0 else [])
        self.log["step0_candidates"] += len(ptrs)
        for i in ids:
            self.seen_nodes.add(i)
        n = self._gate(ptrs, "step0", seen_calls=None, seen_nodes=set(ids), step=cue.get("step"))
        self.log["step0_gated"] += n

    # ------------------------------------------------------------ cues
    def cue(self, cue: dict, e_edges: list[dict] | None = None):
        self.log["cues"][cue["kind"]] += 1
        if cue.get("endpoint"):
            with self.lock:
                self.targets.add(tuple(cue["endpoint"]))
        if cue.get("app"):
            with self.lock:
                self.apps.add(cue["app"])
                self.active.add(cue["app"])
        self.step0(cue, e_edges or [])
        if cue["kind"] == "endpoint":
            return                     # endpoint cues feed targets + Step 0 only
        with self.lock:
            if self.inflight is not None and not self.inflight.done():
                self.stream.append(cue)
                return
            self.pending.append(cue)
        self._maybe_launch()

    def _maybe_launch(self):
        with self.lock:
            if self.inflight is not None and not self.inflight.done():
                return
            if not self.pending or self.runs >= MAX_RUNS:
                return
            if self.runs >= 1 and not any(c["kind"] in ("error", "new_app") for c in self.pending):
                return
            cues, self.pending = self.pending, []
            self.runs += 1
            self.inflight = self.pool.submit(self._run, cues, self.runs)

    # ------------------------------------------------------------ LLM exploration (background thread)
    def _cue_text(self, c: dict) -> str:
        if c["kind"] == "task_start":
            return "task started"
        if c["kind"] == "error":
            return f"main agent got {c['detail']} from {c['app']}.{c['api']} (step {c.get('step')})"
        if c["kind"] == "new_app":
            return f"main agent started using the {c['app']} app (step {c.get('step')})"
        return f"{c['kind']}: {c.get('detail', '')}"

    def _run(self, cues: list[dict], run_no: int) -> dict:
        t0 = time.time()
        tag = {**self.tag, "phase": "branch", "branch_run": run_no}
        tools = Tools(self, tag)
        qv = self.qvecs.get(self.ctx["task_id"])
        q = self.ctx["instruction"] + " " + " ".join(f"{c.get('app', '')} {c.get('api', '')} {c.get('detail', '')}" for c in cues)
        cand = self.fi.search(q, qv, apps=self.apps | {"supervisor"}, k=N_CAND, exclude=self.excluded_nodes())
        for nid in cand:
            tools._see_node(self.fi.by_id[nid])
        with self.lock:
            tg = sorted(".".join(x) for x in self.targets)
        user = (f"Main agent goal: {self.ctx['instruction']}\nApps available to it: {', '.join(sorted(self.apps))}\n"
                f"Endpoints it has used so far: {', '.join(tg[:20]) or '(none yet)'}\n"
                f"Observations: " + "; ".join(self._cue_text(c) for c in cues) +
                "\nCandidates (not yet delivered):\n" + ("\n".join(node_line(self.fi.by_id[i]) for i in cand) or "(none)"))
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": user}]
        rec = {"run": run_no, "cues": [c["kind"] for c in cues], "candidates": cand, "submissions": [], "tools": [], "rounds": 0,
               "cost_usd": 0.0}
        self.log["candidates_shown"] += len(cand)
        n_tool = 0
        for rnd in (1, 2):
            if rnd == 2:
                with self.lock:
                    new, self.stream = self.stream, []
                if new:
                    self.log["streamed_cues_used"] += len(new)
                    msgs.append({"role": "user", "content": "New observations from the main agent meanwhile: "
                                 + "; ".join(self._cue_text(c) for c in new)})
            if rnd == 1 or R2_MODE == "forced":
                extra = {**GEN, "tools": TOOLS if rnd == 1 else TOOLS[3:],
                         "tool_choice": "auto" if rnd == 1 else {"type": "function", "function": {"name": "submit_evidence"}}}
            elif R2_MODE == "auto_hint":
                msgs.append({"role": "user", "content": R2_HINT})
                extra = {**GEN, "tools": TOOLS[3:], "tool_choice": "auto"}
            else:
                msgs.append({"role": "user", "content": R2_JSON})
                extra = dict(GEN)
            r = chat_raw(msgs, {**tag, "branch_round": rnd}, extra)
            rec["rounds"] += 1
            rec["cost_usd"] += r["cost_usd"]
            m = r["message"]
            calls = m.get("tool_calls") or []
            if not calls and rnd == 2:   # pointer payload written as plain JSON content instead of a tool call
                rec["r2_content"] = str(m.get("content") or "")[:300]
                mm = re.search(r"\{.*\}", str(m.get("content") or ""), re.S)
                try:
                    p = json.loads(mm.group(0)) if mm else None
                except Exception:  # noqa: BLE001
                    p = None
                if isinstance(p, dict) and ("node_ids" in p or "calls" in p):   # an explicit empty selection is valid
                    calls = [{"id": "content_submit", "function": {"name": "submit_evidence", "arguments": json.dumps(p)}}]
                    self.log["r2_coerced_submit"] = self.log.get("r2_coerced_submit", 0) + 1
            if not calls:
                self.log["parse_fail"] += 1
                break
            msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls,
                         **({"reasoning_content": m["reasoning_content"]} if m.get("reasoning_content") else {})})
            submitted = False
            for tc in calls:
                fn = tc.get("function") or {}
                name = fn.get("name")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:  # noqa: BLE001
                    args = {}
                    self.log["parse_fail"] += 1
                if rnd == 2:
                    rec.setdefault("r2_calls", []).append(str(name))
                if name != "submit_evidence" and rnd == 2 and isinstance(args, dict) and (args.get("node_ids") or args.get("calls")):
                    name = "submit_evidence"   # tool_choice forcing is not honoured by the gateway; accept the pointer payload
                    self.log["r2_coerced_submit"] = self.log.get("r2_coerced_submit", 0) + 1
                if name == "submit_evidence":
                    submitted = True
                    ptrs = [{"node_id": str(x), "why": str(args.get("why_relevant") or "")[:100]}
                            for x in (args.get("node_ids") or [])[:MAX_PTRS]]
                    ptrs += [{"episode": c.get("episode"), "call_idx": c.get("call_idx")} for c in (args.get("calls") or [])[:MAX_PTRS]
                             if isinstance(c, dict)]
                    self.log["submitted_pointers"] += len(ptrs)
                    n = self._gate(ptrs, f"llm_r{rnd}", seen_calls=dict(self.seen_calls), seen_nodes=set(self.seen_nodes))
                    rec["submissions"].append({"round": rnd, "pointers": len(ptrs), "gated": n, "t": round(time.time() - t0, 2)})
                    res = f"accepted {n} item(s) for delivery"
                elif n_tool >= MAX_TOOLS or rnd == 2:
                    res = "tool budget exhausted"
                else:
                    res = tools.dispatch(str(name), args if isinstance(args, dict) else {})
                    n_tool += 1
                    rec["tools"].append({"tool": name, "args": args, "chars": len(res)})
                msgs.append({"role": "tool", "tool_call_id": tc.get("id"), "content": res})
            if rnd == 1 and submitted and n_tool == 0:
                break                  # submitted directly from the candidate list; nothing new was read
        rec["latency_s"] = round(time.time() - t0, 2)
        rec["tool_calls"] = dict(tools.calls)
        return rec

    def _account(self, rec: dict, late: bool):
        L = self.log
        L["llm_runs"] += 1
        L["llm_calls"] += rec["rounds"]
        L["cost_usd"] += rec["cost_usd"]
        L["tool_calls"].update(rec.get("tool_calls") or {})
        L["latency_s"].append(rec.get("latency_s"))
        L["runs"].append({**{k: v for k, v in rec.items() if k != "tool_calls"}, "late": late})

    # ------------------------------------------------------------ main-loop side
    def drain(self, step: int, budget: int) -> tuple[str, list[dict]]:
        """Non-blocking: account a finished run, launch a queued one, and pop outbox items into one block <= budget."""
        if self.inflight is not None and self.inflight.done():
            fut, self.inflight = self.inflight, None
            try:
                self._account(fut.result(), False)
            except Exception as e:  # noqa: BLE001
                self.log["runs"].append({"error": repr(e)[:300]})
            with self.lock:
                if self.stream:
                    self.pending += self.stream
                    self.stream = []
            self._maybe_launch()
        lines, metas, used = [], [], 0
        with self.lock:
            keep = []
            for it in self.outbox:
                if used + len(it["text"]) + 1 <= budget:
                    lines.append(it["text"])
                    metas.append({**it["meta"], "delivered_step": step,
                                  "wait_s": round(time.time() - it["meta"]["gated_at"], 2)})
                    used += len(it["text"]) + 1
                else:
                    keep.append(it)
            self.outbox = keep
        for m in metas:
            m.pop("gated_at", None)
        self.log["items"] += metas
        self.log["delivered_items"] += len(metas)
        if lines:
            self.log["inject_steps"].append(step)
            self.log["block_chars"] += used
        return "\n".join(lines), metas

    def finish(self, wait_s: float = 90.0) -> dict:
        if self.inflight is not None:
            fut, self.inflight = self.inflight, None
            try:
                self._account(fut.result(timeout=wait_s), True)
            except Exception as e:  # noqa: BLE001
                self.log["runs"].append({"error": repr(e)[:300], "late": True})
            self.log["late_runs"] += 1
        with self.lock:
            self.log["late_items"] += len(self.outbox)
            self.log["undelivered_at_end"] = [{**it["meta"], "gated_at": None} for it in self.outbox]
            self.outbox = []
        d = dict(self.log)
        for k in ("cues", "tool_calls", "withheld"):
            d[k] = dict(d[k])
        d["cost_usd"] = round(d["cost_usd"], 6)
        d["pending_cues_unused"] = len(self.pending) + len(self.stream)
        return d
