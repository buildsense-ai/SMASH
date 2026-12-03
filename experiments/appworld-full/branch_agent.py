"""Layer 3: Async Recall Branch Agent (catsco/deepseek-flash, read-only tools, <= MAX_BRANCH_STEPS LLM turns).

Interface (catslog Branch contract): input = pinned seed anchors from the main loop (D_clean node ids / E edge ids with
their anchors; pointers, never treated as truth) + current goal + trigger context (task_start | new_app | 4xx error |
write_prep). Output = JSON list of evidence briefs {claim, node_ids, source_anchors[{episode, call_idx, sha}]}; every
brief is then re-verified by gate.Gate (Layer 4) before anything reaches the main agent.

Read-only tools:
  trace_execution(episode, call_idx | step)    E traversal at a past call: neighbouring M0 calls, 4xx->200 fix diff,
                                               handle_flow source, db consequence, pagination
  search_clean_graph(query, app=None, rel_type=None)   BM25 + dense (text-embedding-3-small) RRF over D_clean + 1-hop
                                               requires / corrects / supports / contradicts neighbours
  read_m0(episode, call_idx)                   exact lossless M0 call record + response (+ sha) for citation
Every (episode, call_idx) a tool returns is recorded in `seen`; the gate rejects briefs citing anything else.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fenv  # noqa: E402

fenv.setup()
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
import llm  # noqa: E402
import memory as m1  # noqa: E402
from clean_graph import parse_json  # noqa: E402

MAX_BRANCH_STEPS = 4          # LLM turns: <= 3 tool calls + 1 final
MAX_ITEMS = 4
TOOL_CHARS = 2500
GEN_BRANCH = {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 2000}

SYS = """You are a read-only memory RECALL BRANCH running beside a main agent that solves an app task with Python API calls \
(apis.<app>.<api>(...)). Find past evidence the main agent needs NOW: preconditions, failure consequences, fixes, procedures - \
especially non-obvious ones. Seeds are unverified pointers from the main loop; check them with the read-only tools \
(search_clean_graph, trace_execution, read_m0), then call submit_evidence exactly once.
Rules: at most 3 read-only tool calls; at most 4 evidence items; each claim <= 250 chars, concrete and actionable for the \
CURRENT situation; copy episode (the full '<experiment>/<task_id>' string) / call_idx / sha exactly from tool outputs; never invent ids, anchors or endpoints; submit an \
empty list if nothing relevant."""

_ANCHOR = {"type": "object", "properties": {"episode": {"type": "string", "description": "full episode id '<experiment>/<task_id>' "
                                                          "exactly as printed, e.g. 's1_nomem_train/82e2fac_2'"},
                                             "call_idx": {"type": "integer"}, "sha": {"type": "string"}},
           "required": ["episode", "call_idx", "sha"]}
TOOLS = [
    {"type": "function", "function": {"name": "search_clean_graph", "description": "Hybrid (BM25 + dense) search over the cleaned "
     "memory graph D_clean with 1-hop requires/corrects/supports/contradicts neighbours.", "parameters": {"type": "object",
     "properties": {"query": {"type": "string"}, "app": {"type": "string", "description": "optional app filter"},
                    "rel_type": {"type": "string", "enum": ["requires", "corrects", "supports", "contradicts"]}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "trace_execution", "description": "A past API call with neighbouring calls and its "
     "execution edges (4xx->200 fix diff, value flow, db side effects, pagination).", "parameters": {"type": "object",
     "properties": {"episode": {"type": "string"}, "call_idx": {"type": "integer"}}, "required": ["episode", "call_idx"]}}},
    {"type": "function", "function": {"name": "read_m0", "description": "Exact raw past API call + response (with sha) for citation.",
     "parameters": {"type": "object", "properties": {"episode": {"type": "string"}, "call_idx": {"type": "integer"}},
                    "required": ["episode", "call_idx"]}}},
    {"type": "function", "function": {"name": "submit_evidence", "description": "Final answer: evidence briefs for the main agent.",
     "parameters": {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
         "claim": {"type": "string"}, "node_ids": {"type": "array", "items": {"type": "string"}},
         "source_anchors": {"type": "array", "items": _ANCHOR}}, "required": ["claim", "source_anchors"]}}}, "required": ["items"]}}},
]


def chat_raw(messages: list[dict], tag: dict, extra: dict, max_retries: int = 4) -> dict:
    """llm.chat equivalent (same ledger, same budget check, same pricing) that returns the full message incl. tool_calls."""
    body = {"model": llm.LLM_MODEL, "messages": messages, **extra}
    assert body["model"] in llm.ALLOWED
    last = None
    for attempt in range(max_retries):
        llm.check_budget()
        status, env, dt = llm._post("/chat/completions", body)
        if status == 200 and isinstance(env, dict) and env.get("choices"):
            u = env.get("usage") or {}
            c = llm.cost(llm.LLM_MODEL, u)
            llm._log({"ts": time.time(), "model": llm.LLM_MODEL, "prompt_tokens": u.get("prompt_tokens", 0),
                      "cached_tokens": llm.cached_of(u), "completion_tokens": u.get("completion_tokens", 0),
                      "cost_usd": round(c, 8), "latency_s": round(dt, 3), "attempt": attempt, **tag, "raw_usage": u})
            return {"message": env["choices"][0]["message"], "cost_usd": c}
        last = (status, env)
        llm._log({"ts": time.time(), "model": llm.LLM_MODEL, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
                  "cost_usd": 0.0, "error": f"{status}: {str(env)[:300]}", "attempt": attempt, **tag})
        if status in (400, 401, 403, 404):
            break
        time.sleep(min(30, 3 * 2 ** attempt))
    raise RuntimeError(f"gateway failed: {last}")


def _call_line(c: dict) -> str:
    a = {k: ix.mask(k, v) for k, v in (c.get("args") or {}).items()}
    b = c.get("response_body")
    msg = (b.get("message") or b.get("exception")) if (c.get("status") != 200 and isinstance(b, dict)) else b
    return (f"#{c['idx']} s{c['step']} {c.get('app')}.{c.get('api')}({m1.trunc(json.dumps(a, default=str), 140)}) -> "
            f"{c.get('status')}: {m1.trunc(json.dumps(msg, default=str, ensure_ascii=False), 120)} [sha={ix.call_sha(c)}]")


class BranchTools:
    def __init__(self, gi, E_by_anchor: dict, tag: dict):
        self.gi, self.E_by_anchor, self.tag = gi, E_by_anchor, tag
        self.seen: set = set()
        self.calls = Counter()

    def _mark(self, ep, c):
        self.seen.add((ep, c["idx"]))

    def trace_execution(self, episode: str, call_idx=None, step=None, **_):
        self.calls["trace_execution"] += 1
        calls = [c for c in ix.m0_calls(str(episode)) if c.get("app") and c.get("app") != "api_docs"]
        if not calls:
            return f"unknown episode {episode!r}"
        pos = None
        if call_idx is not None:
            pos = next((i for i, c in enumerate(calls) if c["idx"] == int(call_idx)), None)
        elif step is not None:
            pos = next((i for i, c in enumerate(calls) if c["step"] == int(step)), None)
        if pos is None:
            return f"no API call {call_idx if call_idx is not None else 'at step ' + str(step)} in {episode}"
        c = calls[pos]
        out = [f"episode {episode} (task: {m1.trunc(json.loads((ix.DATA / 'tasks' / episode.split('/')[1] / 'specs.json').read_text())['instruction'], 160)})",
               "TARGET " + _call_line(c), "neighbours:"]
        for x in calls[max(0, pos - 2):pos] + calls[pos + 1:pos + 4]:
            out.append("  " + _call_line(x))
            self._mark(episode, x)
        self._mark(episode, c)
        edges = self.E_by_anchor.get((episode, c["idx"]), [])
        if edges:
            out.append("execution edges at this call:")
        for e in edges[:8]:
            t = e["type"]
            if t == "precondition":
                fx = e["fix_anchor"]
                out.append(f"  precondition: '{m1.trunc(e['error_message'], 100)}' fixed at #{fx['call_idx']} with arg diff {json.dumps(e['fix_diff'])}")
                fc = ixf.m0_by_idx(episode).get(fx["call_idx"])
                if fc:
                    out.append("    fix " + _call_line(fc))
                    self._mark(episode, fc)
            elif t == "consequence":
                out.append(f"  consequence: {e['app']}.{e['api']} changed tables {json.dumps(e['tables'])}")
            elif t == "handle_flow":
                out.append(f"  value flow: {e['src_app']}.{e['src_api']} `{e['src_field']}` (call #{e['src_anchor']['call_idx']}) -> {e['api']}({e['arg']}=)")
            elif t == "pagination":
                out.append(f"  pagination: page_limit={e['page_limit']} items returned, next page at #{e['next_anchor']['call_idx']}")
            elif t == "auth_convention":
                out.append(f"  auth: login args {json.dumps(e['arg_shape'])}")
            elif t == "completion_convention":
                out.append(f"  completion: complete_task {'with' if e['answer_given'] else 'without'} answer")
        return m1.trunc("\n".join(out), TOOL_CHARS)

    def search_clean_graph(self, query: str, app=None, rel_type=None, **_):
        self.calls["search_clean_graph"] += 1
        q = str(query)[:300]
        qv = llm.embed([q], {**self.tag, "phase": "branch_embed"})[0]
        n2 = sum(x * x for x in qv) ** 0.5 or 1.0
        ids = self.gi.search(q, [x / n2 for x in qv], app=app if app else None, k=5)
        if not ids:
            return "no matching nodes"
        out = []
        for nid in ids:
            n = self.gi.by_id[nid]
            anc = "; ".join(f"{a['episode']}#{a['call_idx']} sha={a['sha']}" for a in n["source_anchors"][:3])
            for a in n["source_anchors"]:
                self.seen.add((a["episode"], a["call_idx"]))
            out.append(f"[{nid}] ({n['kind']}; {n['app']}: {', '.join(n.get('apis', []))}; {n['status']}; support {n['support_count']}) "
                       f"{n['text']}\n   anchors: {anc}")
            for kind, d, other in self.gi.nbr.get(nid, [])[:6]:
                if rel_type and kind != rel_type:
                    continue
                o = self.gi.by_id.get(other)
                if o:
                    arrow = f"--{kind}-->" if d == "out" else f"<--{kind}--"
                    out.append(f"   {arrow} [{other}] ({o['status']}) {m1.trunc(o['text'], 140)}")
        return m1.trunc("\n".join(out), TOOL_CHARS)

    def read_m0(self, episode: str, call_idx, **_):
        self.calls["read_m0"] += 1
        c = ixf.m0_by_idx(str(episode)).get(int(call_idx))
        if c is None:
            return f"no call {call_idx} in {episode}"
        self._mark(episode, c)
        a = {k: ix.mask(k, v) for k, v in (c.get("args") or {}).items()}
        return m1.trunc(json.dumps({"episode": episode, "call_idx": c["idx"], "step": c["step"], "sha": ix.call_sha(c),
                                    "endpoint": f"{c.get('app')}.{c.get('api')}", "method": c["method"], "url": c["url"],
                                    "args": a, "status": c.get("status"),
                                    "response": m1.trunc(json.dumps(c.get("response_body"), default=str, ensure_ascii=False), 1200)},
                                   default=str, ensure_ascii=False), TOOL_CHARS)

    def dispatch(self, tool: str, args: dict) -> str:
        fn = {"trace_execution": self.trace_execution, "search_clean_graph": self.search_clean_graph, "read_m0": self.read_m0}.get(tool)
        if fn is None:
            self.calls["invalid_tool"] += 1
            return f"unknown tool {tool!r}; use trace_execution, search_clean_graph or read_m0"
        try:
            return fn(**(args or {}))
        except llm.BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001
            self.calls["tool_error"] += 1
            return f"tool error: {type(e).__name__}: {m1.trunc(str(e), 200)}"


def run_branch(gi, E_by_anchor: dict, goal: str, trigger: dict, seeds: list[str], tag: dict) -> dict:
    """One bounded branch run (native tool calling). Returns {proposals, seen, tool_calls, llm_calls, cost_usd, latency_s,
    parse_fail, transcript}."""
    t0 = time.time()
    tools = BranchTools(gi, E_by_anchor, tag)
    user = (f"Main agent goal: {goal}\nTrigger: {trigger['kind']} - {trigger.get('detail', '')}\n"
            f"Main agent step: {trigger.get('step', 0)}\nSeeds (unverified pointers):\n" + ("\n".join(seeds) if seeds else "(none)"))
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": user}]
    cost, n_llm, parse_fail, proposals, transcript, n_tool = 0.0, 0, 0, None, [], 0
    for step in range(1, MAX_BRANCH_STEPS + 1):
        last = step == MAX_BRANCH_STEPS or n_tool >= MAX_BRANCH_STEPS - 1
        extra = {**GEN_BRANCH, "tools": TOOLS[3:] if last else TOOLS,
                 "tool_choice": {"type": "function", "function": {"name": "submit_evidence"}} if last else "auto"}
        r = chat_raw(msgs, {**tag, "phase": "branch", "branch_step": step}, extra)
        cost += r["cost_usd"]
        n_llm += 1
        m = r["message"]
        calls = m.get("tool_calls") or []
        if not calls:      # plain-content answer: accept a JSON {"final"/"items": [...]} if present
            obj = parse_json(m.get("content") or "")
            if obj is not None and isinstance(obj.get("final", obj.get("items")), list):
                proposals = obj.get("final", obj.get("items"))
            else:
                parse_fail += 1
                transcript.append({"step": step, "no_tool_call": m1.trunc(m.get("content") or "", 300)})
            break
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls,
                     **({"reasoning_content": m["reasoning_content"]} if m.get("reasoning_content") else {})})
        for tc in calls:
            fn = tc.get("function") or {}
            name = fn.get("name")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:  # noqa: BLE001
                args, parse_fail = {}, parse_fail + 1
            if name == "submit_evidence":
                proposals = [p for p in (args.get("items") or []) if isinstance(p, dict)][:MAX_ITEMS]
                transcript.append({"step": step, "final": proposals})
                break
            if n_tool >= MAX_BRANCH_STEPS - 1:
                res = "tool budget exhausted; call submit_evidence now"
            else:
                res = tools.dispatch(str(name), args if isinstance(args, dict) else {})
                n_tool += 1
                transcript.append({"step": step, "tool": name, "args": args, "result_chars": len(res)})
            msgs.append({"role": "tool", "tool_call_id": tc.get("id"), "content": res})
        if proposals is not None:
            break
    return {"proposals": proposals or [], "seen": tools.seen, "tool_calls": dict(tools.calls), "llm_calls": n_llm,
            "cost_usd": cost, "latency_s": round(time.time() - t0, 2), "parse_fail": parse_fail, "transcript": transcript}
