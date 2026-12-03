"""PledgeMem-Full memory arms (same ReAct scaffold / tail-only injection as Stage 1/2, experiments/appworld-stage1/agent.py).

  llmclean   (full_llmclean_only_*): M0 + E (PledgeMem-Det v2.1 recall: diary, cc v2.1, precondition backtrace, auth,
             pagination, write-prep consequence; handle_flow fixed; idx-based anchor resolution) + D_clean nodes delivered
             by the main loop through the Layer 4 gate (task start, new app, 4xx, write-prep). NO branch agent.
  full       (full_pledgemem_*): llmclean + Async Recall Branch Agent (Layer 3) whose briefs pass the Layer 4 gate and
             are appended as a `Verified Branch Evidence` block at the tail of the next observation (never blocks).
  full2      (full_v2_pledgemem_*): full with (1) selective triggers - the branch runs ONLY on a 4xx error or write_prep
             (no task_start / new_app); (2) relevance gate - a brief must reference an active/target app.api of this task
             (called, doc-inspected or the trigger endpoint) and, on a cc-v2.1 `query` task, no write endpoint; (3) claim-to-
             anchor semantic verification (gate.semantic_check, fail-closed). Gating runs inside the branch thread.
Injection budget: Det + D_clean note <= NOTE_CHARS (5000 chars ~ 1.5K tokens, as Stage 1/2); branch block <= 5000 chars.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fenv  # noqa: E402

fenv.setup()
import cc21  # noqa: E402
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
import memory as m1  # noqa: E402
from branch_agent import run_branch  # noqa: E402
from clean_graph import GraphIndex, load_graph, load_vecs  # noqa: E402
from gate import Gate, replayable, semantic_check  # noqa: E402

INDEXF = fenv.INDEXF
NOTE_CHARS = m1.NOTE_CHARS
BRANCH_CHARS = 5000
BEGIN_DCLEAN_CHARS = 2000
MAX_BRANCH_CALLS = 4
LATE_WAIT_S = 90
load_jsonl = ixf.load_jsonl
trunc = m1.trunc


def render_node(n: dict, prefix: str = "") -> str:
    a = n["source_anchors"][0]
    return (f"{prefix}[{n['id']} | {n['kind']} | {n['app']}.{'/'.join(n.get('apis', [])) or '*'} | src {a['episode']}#{a['call_idx']}"
            f"{' +' + str(n['support_count'] - 1) + ' support' if n['support_count'] > 1 else ''}] {n['text']}")


def render_delivery(d: dict, lead: str) -> str:
    lines = [lead]
    for n in d["closure"]:
        lines.append(render_node(n, "    requires "))
    for n in d["conflicts"]:
        lines.append(render_node(n, "    CONFLICTS WITH "))
    for s in d["notes"]:
        lines.append(f"    ({s})")
    return "\n".join(lines)


class FullArm(m1.PledgeMemV2Arm):
    name = "pledgemem_full"

    def __init__(self, split: str, exp: str, r: int, branch: bool, graph_name: str, v2: bool = False):
        self.memory = "online"
        self.v2 = v2
        if v2:
            self.name = "pledgemem_full_v2"
        self.split, self.exp, self.branch_on = split, exp, branch
        self.D = load_jsonl(INDEXF / "D_train_full.jsonl")
        self.E = load_jsonl(INDEXF / "E_train_full.jsonl")
        assert self.E, "run index_full.py build-train first"
        if r > 0:
            self.D += load_jsonl(INDEXF / f"D_{exp}_r{r}.jsonl")
            self.E += load_jsonl(INDEXF / f"E_{exp}_r{r}.jsonl")
        self.by, self.auth, self.cc = defaultdict(list), defaultdict(list), []
        self.E_by_anchor = defaultdict(list)
        for e in self.E:
            self.by[(e["type"], e["app"], e["api"])].append(e)
            if e["type"] == "auth_convention":
                self.auth[e["app"]].append(e)
            if e["type"] == "completion_convention":
                self.cc.append(e)
            for k in ixf.ANCHOR_KEYS:
                if k in e:
                    self.E_by_anchor[(e[k]["episode"], e[k]["call_idx"])].append(e)
        self.dbm = m1.BM25([d["instruction"] for d in self.D])
        self.ccbm = m1.BM25([e["instruction"] for e in self.cc]) if self.cc else None
        self.graph_name = graph_name
        g = load_graph(graph_name)
        assert g["nodes"], f"empty D_clean graph {graph_name}"
        self.gi = GraphIndex(g, load_vecs(graph_name))
        self.gate = Gate(g)
        self.qvecs = json.loads((INDEXF / f"emb_queries_{split}.json").read_text())
        self.pool = ThreadPoolExecutor(1) if branch else None
        self.n_online_edges = len(self.E) - len(load_jsonl(INDEXF / "E_train_full.jsonl"))
        self.reset_task()

    # ------------------------------------------------------------ bookkeeping
    def reset_task(self):
        super().reset_task()
        self.log.update({"cc_decision": None, "cc_support": None, "online_edges_available": getattr(self, "n_online_edges", 0),
                         "graph": getattr(self, "graph_name", None),
                         "dclean_delivered": 0, "dclean_withheld": Counter(), "dclean_ids": [], "dclean_chars": 0,
                         "branch_calls": 0, "branch_llm_calls": 0, "branch_tool_calls": 0, "branch_tool_calls_by_tool": Counter(),
                         "branch_items_proposed": 0, "branch_items_verified": 0, "branch_items_delivered": 0,
                         "branch_items_withheld": Counter(), "branch_cost_usd": 0.0, "branch_late": 0, "branch_coalesced": 0,
                         "branch_dropped_at_end": 0, "branch_parse_fail": 0, "branch_latency_s": [], "branch_inject_steps": [],
                         "branch_block_chars": 0, "branch_runs": [],
                         "branch_triggers": Counter(), "branch_triggers_suppressed": Counter(),
                         "branch_semverify_calls": 0, "branch_semverify_cost_usd": 0.0, "query_task": None})
        self.targets: set = set()
        self.dshown: set = set()
        self.active_apps_d: set = set()
        self.inflight = None
        self.queued = None
        self.bshown: set = set()
        self.bnodes: set = set()
        self.ctx = None

    # ------------------------------------------------------------ idx-based source verification (Layer 1 fix 2)
    def _resolve(self, a, app, api, want):
        c, why = ixf.resolve(a)
        if c is None:
            return None, why
        if (c.get("app"), c.get("api")) != (app, api):
            return None, "anchor_endpoint_mismatch"
        if want == "4xx" and not ix.is_4xx(c):
            return None, "anchor_status_mismatch"
        if want == "200" and c.get("status") != 200:
            return None, "anchor_status_mismatch"
        if c.get("status") == 200 and not replayable(c):
            return None, "anchor_not_replayable_under_current_schema"
        return c, None

    @staticmethod
    def _anchor_ok(a: dict) -> bool:
        c = ixf.m0_by_idx(a["episode"]).get(a["call_idx"])
        return c is not None and c["step"] == a["step"]

    # ------------------------------------------------------------ cc v2.1 (identical to Stage 2 arms2.PledgeMemV21)
    def _ex_line(self, e, prefix="- "):
        call = f"complete_task(answer={e['answer_preview']})" if e["answer_given"] else "complete_task()"
        a = e["anchor"]
        return f"{prefix}[{a['episode']} call#{a['call_idx']} | {e['source_status']}] \"{trunc(e['instruction'], 110)}\" -> {call}"

    def _cc_note(self, instruction: str) -> str:
        form = cc21.form_key(instruction)
        self.log["cc_form"] = form
        ok = []
        for e in self.cc:
            r, why = self.verify(e)
            if r is None:
                self.log["cc_withheld"] += 1
                self.log["withheld"] += 1
                self.log["withheld_reasons"][why] += 1
            else:
                self.log["cc_verified"] += 1
                ok.append(e)
        passed = [e for e in ok if e["source_status"] == "official_pass"]
        d = cc21.decide(form, passed)
        self.log["cc_decision"], self.log["cc_support"] = d["decision"], d["support"]
        sc = self.ccbm.scores(instruction) if self.ccbm else []
        order = sorted(range(len(self.cc)), key=lambda i: (-sc[i], self.cc[i]["id"]))
        okid = {e["id"] for e in ok}
        good = ("official_pass", "self_reported_success")
        if d["decision"] == "abstain":
            ex = [self.cc[i] for i in order if self.cc[i]["id"] in okid and self.cc[i]["source_status"] in good and sc[i] > 0][:self.CC_EXAMPLES]
            if not ex:
                return ""
            lines = ["Completion convention: no rule given - too few verified past tasks share this instruction's surface form. "
                     "Nearest verified past cases (each traced to its raw complete_task log line):"]
            for e in ex:
                lines.append(self._ex_line(e))
                self.log["edge_ids"].append(e["id"])
            return "\n".join(lines)
        na, nq = d["stat"].get("action", 0), d["stat"].get("query", 0)
        verdict = ("called apis.supervisor.complete_task() with NO answer argument" if na > nq else
                   "called apis.supervisor.complete_task(answer=<minimal value>)")
        lines = [f"Completion convention (verified: each case traced to its raw past complete_task log line): "
                 f"this instruction is {form}-form; of {nq + na} verified past {form}-form tasks graded correct, "
                 f"{max(na, nq)} {verdict}" + (f" and {min(na, nq)} did the opposite." if min(na, nq) else ".")
                 + (" Passing an answer on a do-something task is graded as a failure." if na > nq else "")]
        shown = 0
        for i in order:
            e = self.cc[i]
            if e["id"] not in okid or cc21.form_key(e["instruction"]) != form or e["source_status"] not in good:
                continue
            lines.append(self._ex_line(e))
            self.log["edge_ids"].append(e["id"])
            shown += 1
            if shown >= self.CC_EXAMPLES:
                break
        for e in ok:
            if e["source_status"] == "official_fail" and cc21.form_key(e["instruction"]) == form and e["answer_given"] == (na > nq):
                lines.append(self._ex_line(e, "- counter-example "))
                self.log["edge_ids"].append(e["id"])
                break
        return "\n".join(lines)

    # ------------------------------------------------------------ D_clean delivery (main loop, deterministic)
    def _dclean(self, query: str, app=None, apps=None, api=None, kinds=None, k=2, qvec=None) -> list[str]:
        cand = self.gi.search(query, qvec, app=app, apps=apps, k=12)
        out = []
        for nid in cand:
            n = self.gi.by_id[nid]
            if nid in self.dshown or (api and api not in n.get("apis", [])) or (kinds and n["kind"] not in kinds):
                continue
            d, why = self.gate.deliver_nodes([nid])
            if d is None:
                self.log["dclean_withheld"][why] += 1
                continue
            for x in d["node_ids"] + [c["id"] for c in d["closure"]] + [c["id"] for c in d["conflicts"]]:
                self.dshown.add(x)
            self.log["dclean_delivered"] += 1
            self.log["dclean_ids"].append(nid)
            out.append(render_delivery(d, render_node(self.gi.by_id[d["node_ids"][0]], "- ")))
            if len(out) >= k:
                break
        return out

    def _seed_lines(self, node_ids: list[str], edges: list[dict]) -> list[str]:
        s = []
        for nid in node_ids[:5]:
            n = self.gi.by_id[nid]
            a = n["source_anchors"][0]
            s.append(f"node [{nid}] ({n['kind']}; {n['app']}) {trunc(n['text'], 140)} | anchor {a['episode']}#{a['call_idx']}")
        for e in edges[:4]:
            a = e["anchor"]
            s.append(f"edge <{e['id']}> {e['type']} {e['app']}.{e['api']} | anchor {a['episode']}#{a['call_idx']}")
        return s

    # ------------------------------------------------------------ async branch scheduling
    V2_TRIGGERS = ("error", "write_prep")

    def _trigger(self, kind: str, detail: str, step: int, seeds: list[str], endpoint=None):
        if not self.branch_on:
            return
        if self.v2 and kind not in self.V2_TRIGGERS:
            self.log["branch_triggers_suppressed"][kind] += 1
            return
        self.log["branch_triggers"][kind] += 1
        t = {"kind": kind, "detail": trunc(detail, 300), "step": step, "seeds": seeds, "endpoint": endpoint}
        if self.inflight is not None:
            if self.queued is not None:
                self.log["branch_coalesced"] += 1
            self.queued = t
            return
        self._submit(t)

    def _submit(self, t: dict):
        if self.log["branch_calls"] >= MAX_BRANCH_CALLS:
            self.log["branch_coalesced"] += 1
            return
        self.log["branch_calls"] += 1
        tag = {"arm": self.name, "exp": self.exp, "task_id": self.ctx["task_id"], "trigger": t["kind"]}
        known = sorted({x for x in self.dshown | self.bnodes if isinstance(x, str)})
        seeds = t["seeds"] + ([f"Already delivered to the main agent (do not repeat; look for what is missing): {', '.join(known[:20])}"]
                              if known else [])
        if self.v2:
            targets = frozenset(self.targets | ({tuple(t["endpoint"])} if t.get("endpoint") else set()))
            qt = self.log["cc_decision"] == "query"
            fut = self.pool.submit(self._branch_job_v2, self.ctx["instruction"], t, seeds, tag, targets, qt)
        else:
            fut = self.pool.submit(run_branch, self.gi, self.E_by_anchor, self.ctx["instruction"], t, seeds, tag)
        self.inflight = (t, fut)

    def _branch_job_v2(self, goal: str, t: dict, seeds: list[str], tag: dict, targets: frozenset, query_task: bool) -> dict:
        """Branch thread: run the branch, then gate every proposal (1-4 deterministic, 5 relevance, 6 semantic)."""
        res = run_branch(self.gi, self.E_by_anchor, goal, t, seeds, tag)
        acc = {"calls": 0, "cost": 0.0}

        def sem(claim, raw):
            acc["calls"] += 1
            ok, why, c = semantic_check(claim, raw, tag)
            acc["cost"] += c
            return ok, why, c
        gated = []
        for p in res["proposals"]:
            try:
                gated.append(self.gate.verify_brief_v2(p, res["seen"], targets, query_task, semantic=sem))
            except Exception as e:  # noqa: BLE001
                gated.append((None, f"gate_error:{type(e).__name__}", {}))
        res.update(gated=gated, sem_calls=acc["calls"], sem_cost_usd=acc["cost"], targets=sorted(map(".".join, targets)),
                   query_task=query_task)
        return res

    def _account(self, t: dict, res: dict, delivered_step):
        L = self.log
        L["branch_llm_calls"] += res["llm_calls"]
        L["branch_tool_calls"] += sum(v for k, v in res["tool_calls"].items() if k not in ("invalid_tool", "tool_error"))
        for k, v in res["tool_calls"].items():
            L["branch_tool_calls_by_tool"][k] += v
        L["branch_cost_usd"] += res["cost_usd"]
        L["branch_parse_fail"] += res["parse_fail"]
        L["branch_latency_s"].append(res["latency_s"])
        L["branch_items_proposed"] += len(res["proposals"])
        L["branch_semverify_calls"] += res.get("sem_calls", 0)
        L["branch_semverify_cost_usd"] += res.get("sem_cost_usd", 0.0)

    def _collect(self, step: int) -> str:
        """Non-blocking: if the in-flight branch finished, gate its briefs and render the evidence block."""
        if self.inflight is None or not self.inflight[1].done():
            return ""
        t, fut = self.inflight
        self.inflight = None
        try:
            res = fut.result()
        except Exception as e:  # noqa: BLE001  (incl. BudgetExceeded inside the branch thread)
            self.log["branch_runs"].append({"trigger": t["kind"], "step": t["step"], "error": repr(e)[:300]})
            res = None
        lines = []
        if res is not None:
            self._account(t, res, step)
            verdicts = []
            for i, p in enumerate(res["proposals"]):
                info = {}
                if "gated" in res:
                    d, why, info = res["gated"][i]
                else:
                    try:
                        d, why = self.gate.verify_brief(p, res["seen"])
                    except Exception as e:  # noqa: BLE001  the memory layer must never break the main loop
                        d, why = None, f"gate_error:{type(e).__name__}"
                if d is None:
                    self.log["branch_items_withheld"][why] += 1
                    verdicts.append({"withheld": why, "claim": trunc(str(p.get("claim", "")), 200), **info})
                    continue
                self.log["branch_items_verified"] += 1
                key = (tuple(d["node_ids"]), tuple((a["episode"], int(a["call_idx"])) for a in d["source_anchors"]))
                if key in self.bshown or (d["node_ids"] and all(n in self.dshown or n in self.bnodes for n in d["node_ids"])):
                    self.log["branch_items_withheld"]["already_delivered"] += 1
                    verdicts.append({"withheld": "already_delivered", "claim": trunc(d["claim"], 200)})
                    continue
                self.bshown.add(key)
                self.bnodes.update(d["node_ids"] + [n["id"] for n in d["closure"] + d["conflicts"]])
                src = ", ".join(f"{a['episode']}#{a['call_idx']}" for a in d["source_anchors"][:3]) or \
                    ", ".join(f"{n['source_anchors'][0]['episode']}#{n['source_anchors'][0]['call_idx']}"
                              for n in (self.gi.by_id[i] for i in d["node_ids"][:2]))
                ids = f"{'/'.join(d['node_ids'])} | " if d["node_ids"] else ""
                lines.append(render_delivery(d, f"- [{ids}src {src}] {d['claim']}"))
                verdicts.append({"delivered": True, "claim": trunc(d["claim"], 200), "node_ids": d["node_ids"], **info})
            self.log["branch_runs"].append({"trigger": t["kind"], "detail": t["detail"][:160], "step": t["step"],
                                            **({"targets": res["targets"], "query_task": res["query_task"]} if "gated" in res else {}),
                                            "collected_at_step": step, "tools": res["transcript"], "verdicts": verdicts,
                                            "cost_usd": round(res["cost_usd"], 6), "latency_s": res["latency_s"]})
        if self.queued is not None:
            q, self.queued = self.queued, None
            self._submit(q)
        block = m1.pack(lines, "Verified Branch Evidence (async recall; every item re-verified against raw past API logs, "
                               "closure-complete; unverifiable items withheld):\n", BRANCH_CHARS)
        if block:
            self.log["branch_items_delivered"] += sum(1 for ln in lines if ln in block)
            self.log["branch_inject_steps"].append(step)
            self.log["branch_block_chars"] += len(block)
        return block

    # ------------------------------------------------------------ hooks
    def begin(self, ctx):
        self.ctx = ctx
        note = super().begin(ctx)        # diary + cc v2.1 (Det)
        self.log["query_task"] = self.log["cc_decision"] == "query"
        qv = self.qvecs.get(ctx["task_id"])
        items = self._dclean(ctx["instruction"], apps=set(ctx["allowed_apps"]) | {"supervisor"}, k=3, qvec=qv)
        dn = m1.pack(items, "Cleaned memory (LLM-cleaned, Verifier-checked records; each traced to raw past API logs; "
                            "`requires` preconditions included):\n", BEGIN_DCLEAN_CHARS)
        self.log["dclean_chars"] += len(dn)
        out = note + ("\n\n" + dn.rstrip("\n") if dn else "")
        self.log["begin_chars"] = len(out)
        if self.branch_on:
            seeds = self.gi.search(ctx["instruction"], qv, apps=set(ctx["allowed_apps"]) | {"supervisor"}, k=5)
            self._trigger("task_start", "beginning the task", 0, self._seed_lines(seeds, []))
        return out

    def after_step(self, step, code, output, new_calls, rec):
        errs, prep, recall, dcl = [], [], [], []
        real = [c for c in new_calls if c.get("app") and c.get("app") != "api_docs"]
        session = [c for c in rec.calls if c.get("app") and c.get("app") != "api_docs"]
        for c in real:          # v2 relevance targets: endpoints this task has called or doc-inspected
            self.targets.add((c["app"], c.get("api")))
        for c in new_calls:
            a = c.get("args") or {}
            if c.get("app") == "api_docs" and c.get("api") == "show_api_doc" and a.get("app_name") and a.get("api_name"):
                self.targets.add((a["app_name"], a["api_name"]))
        for c in real:
            if not ix.is_4xx(c):
                continue
            sig = ix.error_sig(c)
            good = self._edges("precondition", c["app"], c["api"], 1, lambda e: e["error_sig"] == sig) or \
                self._edges("precondition", c["app"], c["api"], 1)
            for e, r in good:
                self.shown.add(e["id"])
                self.log["backtraces"] += 1
                errs.append(self._r_pre(e, r))
            prov = []
            for k, v in (c.get("args") or {}).items():
                if k in ix.SKIP_FLOW_ARGS or ix.flow_key(v) is None:
                    continue
                hit = ixf.find_source(k, v, [x for x in session if x["idx"] < c["idx"]])   # Layer 1 fix 1
                if hit is None and ix.flow_key(v)[0] == "i" and abs(v) < ixf.SMALL_INT and not ixf.is_id_key(k):
                    continue      # small non-id literal: provenance not traceable, say nothing (no false match)
                prov.append(f"{k}={trunc(json.dumps(v, default=str), 40)} <- this session call#{hit[0]['idx']} {hit[0]['app']}.{hit[0]['api']} `{hit[1]}`"
                            if hit else f"{k}={trunc(json.dumps(v, default=str), 40)} <- not found in any earlier API output this session")
            msg = c["response_body"].get("message") if isinstance(c["response_body"], dict) else c["response_body"]
            if prov:
                self.log["flow_provenance"] += 1
                errs.append(f"[session] call#{c['idx']} {c['app']}.{c['api']} -> {c['status']} \"{trunc(msg, 120)}\"; arg provenance: " + "; ".join(prov))
            dcl += self._dclean(f"{c['app']} {c['api']} {msg}", app=c["app"], api=c["api"], kinds=("pitfall", "condition"), k=2)
            pre = [e for e in self.by.get(("precondition", c["app"], c["api"]), [])][:3]
            nodes = self.gi.search(f"{c['api']} {msg}", app=c["app"], k=3)
            self._trigger("error", f"{c['app']}.{c['api']} -> {c['status']} {trunc(msg, 160)}", step, self._seed_lines(nodes, pre),
                          endpoint=(c["app"], c["api"]))
        for c in new_calls:
            if c.get("app") == "api_docs" and c.get("api") == "show_api_doc":
                a = c.get("args") or {}
                app, api = a.get("app_name"), a.get("api_name")
                if app and api and ix.api_method(app, api) in ix.WRITE:
                    for typ, k in (("precondition", 1), ("consequence", 1)):
                        for e, r in self._edges(typ, app, api, k):
                            self.shown.add(e["id"])
                            prep.append(self._r_pre(e, r) if typ == "precondition" else self._r_cons(e, r))
                    if (app, api, "dprep") not in self.dshown:
                        self.dshown.add((app, api, "dprep"))
                        dcl += self._dclean(f"{app} {api} {self.ctx['instruction']}", app=app, api=api,
                                            kinds=("condition", "consequence", "pitfall"), k=2)
                        nodes = self.gi.search(f"{api} {self.ctx['instruction']}", app=app, k=3)
                        cons = self.by.get(("consequence", app, api), [])[:2]
                        self._trigger("write_prep", f"about to call write endpoint {app}.{api}", step, self._seed_lines(nodes, cons),
                                      endpoint=(app, api))
        active = {(c["app"], c["api"]) for c in real}
        for c in new_calls:
            a = c.get("args") or {}
            app = a.get("app_name") if c.get("app") == "api_docs" else c.get("app")
            if c.get("app") == "api_docs" and c.get("api") not in ("show_api_doc", "show_api_descriptions"):
                continue
            if app and app not in ("supervisor", "api_docs"):
                if c.get("app") == "api_docs" and app not in self.active_apps:
                    self.active_apps.add(app)
                    logged_in = any(x["app"] == app and x["api"] == "login" and x["status"] == 200 for x in session)
                    if not logged_in:
                        for e, r in self._verified([e for e in self.auth.get(app, []) if e["id"] not in self.shown], 1):
                            self.shown.add(e["id"])
                            recall.append(self._r_auth(e, r))
                if app not in self.active_apps_d:
                    self.active_apps_d.add(app)
                    dcl += self._dclean(self.ctx["instruction"], app=app, kinds=("procedure", "condition"), k=2,
                                        qvec=self.qvecs.get(self.ctx["task_id"]))
                    nodes = self.gi.search(self.ctx["instruction"], self.qvecs.get(self.ctx["task_id"]), app=app, k=4)
                    self._trigger("new_app", f"main agent started using the {app} app", step, self._seed_lines(nodes, self.auth.get(app, [])[:1]))
            if c.get("app") == "api_docs" and a.get("api_name"):
                active.add((a.get("app_name"), a.get("api_name")))
        for app, api in sorted(active, key=str):
            if (app, api, "pag") not in self.shown:
                ok = self._edges("pagination", app, api, 1)
                if ok:
                    self.shown.add((app, api, "pag"))
                    for e, r in ok:
                        self.shown.add(e["id"])
                        recall.append(self._r_pag(e, r))
            if ix.api_method(app, api) in ix.WRITE and (app, api, "pre") not in self.shown:
                self.shown.add((app, api, "pre"))
                for e, r in self._edges("precondition", app, api, 1):
                    self.shown.add(e["id"])
                    recall.append(self._r_pre(e, r))
        items = [x for x in dcl] + [f"- {x}" for x in errs + prep + recall]
        note = m1.pack(items, "Verified notes (each traced to a raw past API log line; withheld if unverifiable):\n")
        if note:
            self.log["notes"] += 1
            self.log["note_chars"] += len(note)
            self.log["dclean_chars"] += sum(len(x) + 1 for x in dcl if x in note)
        try:
            block = self._collect(step)
        except Exception as e:  # noqa: BLE001  never let branch bookkeeping crash the task
            self.log["branch_runs"].append({"collect_error": repr(e)[:300], "step": step})
            block = ""
        return note + ("\n" if note and block else "") + block

    def task_log(self):
        if self.inflight is not None:     # task ended before the branch returned: account it, deliver nothing
            t, fut = self.inflight
            self.inflight = None
            try:
                res = fut.result(timeout=LATE_WAIT_S)
                self._account(t, res, None)
                self.log["branch_late"] += 1
                self.log["branch_runs"].append({"trigger": t["kind"], "step": t["step"], "late": True, "tools": res["transcript"],
                                                "cost_usd": round(res["cost_usd"], 6)})
            except Exception as e:  # noqa: BLE001
                self.log["branch_runs"].append({"trigger": t["kind"], "step": t["step"], "late": True, "error": repr(e)[:300]})
        if self.queued is not None:
            self.log["branch_dropped_at_end"] += 1
            self.queued = None
        d = dict(self.log)
        for k in ("withheld_reasons", "dclean_withheld", "branch_items_withheld", "branch_tool_calls_by_tool", "branch_triggers",
                  "branch_triggers_suppressed"):
            d[k] = dict(d[k])
        d["branch_cost_usd"] = round(d["branch_cost_usd"], 6)
        d["branch_semverify_cost_usd"] = round(d["branch_semverify_cost_usd"], 6)
        return d


def load_arm(arm: str, split: str, exp: str, r: int, graph_name: str):
    assert arm in ("llmclean", "full", "full2")
    return FullArm(split, exp, r, branch=(arm in ("full", "full2")), graph_name=graph_name, v2=(arm == "full2"))
