"""Feynman v2 arms (same ReAct scaffold, tail-only injection: begin = task-turn tail, after_step = observation tail).

Memory corpus for ALL three arms: M0 + E + Diary of train 90 + dev 57 (official labels, seed147) + this arm's own earlier
TC rounds (self-reported status, no labels); Feynman v2 graph fv2graph_seed147 (round 0) / fv2graph_<exp>_r<r>.

  llmclean  (fv2_llmclean_tc120)        main loop = Det v2.1 (diary, cc v2.1, precondition backtrace + session provenance,
            auth, pagination, write-prep precondition/consequence) + Feynman v2 nodes delivered by the main loop at task
            start / new app / 4xx / write-prep through gate_faithful (Steps 1-4 + tags). No Branch.
  faithful  (fv2_branch_faithful_tc120, A-faithful, ADR 0023) main loop = Diary + cc v2.1 ONLY. The Branch has exclusive
            access to E + Feynman v2 + M0: its Step 0 returns E edge POINTERS (rendered as raw M0 lines) + Feynman nodes.
  hybrid    (fv2_branch_hybrid_tc120, B-hybrid, A4) main loop = Det v2.1 synchronous checks (no Feynman nodes); the Branch
            explores Feynman v2 + M0 (+ E via trace_execution) asynchronously; candidate-level dedup against Det anchors.
Budgets: Det note <= 5000 chars per observation; Feynman/Branch block <= 5000 chars per observation, <= 2500 at task start.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fv2env  # noqa: E402

fv2env.setup()
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
import memory as m1  # noqa: E402
from arms_full import FullArm  # noqa: E402
from branch_faithful import FaithfulBranch  # noqa: E402
from feynman_v2 import FIndex, load_graph, load_vecs  # noqa: E402
from gate_faithful import FaithfulGate, mentioned_apps  # noqa: E402

INDEX = fv2env.INDEX
BLOCK = 5000
BEGIN_BLOCK = 2500
HDR_F = ("Experience memory (Feynman v2 drafts; each item = node text + the raw past API calls it cites, re-verified "
         "against the logs; tags are advisory - you judge applicability):\n")
HDR_B = ("Memory branch evidence (async recall; pointers re-verified against raw past API logs and rendered verbatim; "
         "tags are advisory - you judge applicability):\n")


class FV2Arm(FullArm):
    def __init__(self, mode: str, split: str, exp: str, r: int, graph: str):
        assert mode in ("llmclean", "faithful", "hybrid")
        self.mode, self.split, self.exp = mode, split, exp
        self.name = {"llmclean": "fv2_llmclean", "faithful": "fv2_branch_faithful", "hybrid": "fv2_branch_hybrid"}[mode]
        self.memory, self.v2, self.branch_on = "online", False, False
        self.D = ixf.load_jsonl(INDEX / "D_seed147.jsonl")
        self.E = ixf.load_jsonl(INDEX / "E_seed147.jsonl")
        assert self.E, "run run_feynman_v2.py seed-index first"
        n_seed = len(self.E)
        if r > 0:
            self.D += ixf.load_jsonl(INDEX / f"D_{exp}_r{r}.jsonl")
            self.E += ixf.load_jsonl(INDEX / f"E_{exp}_r{r}.jsonl")
        self.n_online_edges = len(self.E) - n_seed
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
        self.graph_name = graph
        g = load_graph(graph)
        assert g["nodes"], f"empty Feynman v2 graph {graph}"
        self.fi = FIndex(g, load_vecs(graph))
        self.gi = self.fi
        self.fg = FaithfulGate(g)
        self.qvecs = json.loads((INDEX / f"emb_queries_{split}.json").read_text())
        self.pool = None
        self.branch = (FaithfulBranch(self.fi, self.fg, self.E_by_anchor, self.qvecs, e_step0=(mode == "faithful"))
                       if mode in ("faithful", "hybrid") else None)
        self.reset_task()

    # ------------------------------------------------------------ bookkeeping
    def reset_task(self):
        m1.PledgeMemV2Arm.reset_task(self)
        self.log.update({"cc_decision": None, "cc_support": None, "online_edges_available": getattr(self, "n_online_edges", 0),
                         "graph": getattr(self, "graph_name", None), "mode": getattr(self, "mode", None), "query_task": None,
                         "fv2_items": [], "fv2_withheld": Counter(), "fv2_chars": 0, "det_anchor_keys": 0})
        self.targets: set = set()
        self.dshown: set = set()          # Feynman keys delivered by the main loop (llmclean)
        self.det_anchors: set = set()     # anchors of E edges Det delivered (hybrid dedup)
        self.active_apps_d: set = set()
        self._cued_ep: set = set()
        self.ctx = None

    def _shown_det(self, e: dict):
        self.shown.add(e["id"])
        self.det_anchors.add(e["id"])
        for k in ixf.ANCHOR_KEYS:
            if k in e:
                self.det_anchors.add((e[k]["episode"], e[k]["call_idx"]))

    # ------------------------------------------------------------ Feynman delivery through the main loop (llmclean)
    def _fv2(self, query, step, qvec=None, app=None, apps=None, kinds=None, k=2, budget=BLOCK) -> list[str]:
        ids = self.fi.search(query, qvec, app=app, apps=apps, kinds=kinds, k=k + 4, exclude=self.dshown)
        items, lg = self.fg.gate([{"node_id": i} for i in ids], seen_calls=None, seen_nodes=None, targets=self.targets,
                                 active_apps=self.active_apps_d | mentioned_apps(self.ctx["instruction"], self.ctx.get("allowed_apps")),
                                 query_task=bool(self.log["query_task"]), exclude=self.dshown, budget=budget)
        items, metas = items[:k], lg["delivered"][:k]
        self.log["fv2_withheld"].update(lg["withheld"])
        for m in metas:
            self.dshown.add(m["key"] if isinstance(m["key"], str) else tuple(m["key"]))
            self.log["fv2_items"].append({**m, "origin": "main_loop", "delivered_step": step})
        return items

    # ------------------------------------------------------------ Det E -> pointer edges (faithful Branch Step 0)
    def _e_ptrs(self, typ, app, api, k, pred=None) -> list[dict]:
        out = []
        for e, _r in self._edges(typ, app, api, k, pred):
            self.shown.add(e["id"])
            out.append(e)
        return out

    # ------------------------------------------------------------ hooks
    def begin(self, ctx):
        self.ctx = ctx
        note = m1.PledgeMemV2Arm.begin(self, ctx)          # diary + cc v2.1 (all arms)
        self.log["query_task"] = self.log["cc_decision"] == "query"
        qv = self.qvecs.get(ctx["task_id"])
        apps = set(ctx["allowed_apps"]) | {"supervisor"}
        block = ""
        if self.mode == "llmclean":
            items = self._fv2(ctx["instruction"], 0, qvec=qv, apps=apps, k=3, budget=BEGIN_BLOCK)
            block = m1.pack(items, HDR_F, BEGIN_BLOCK)
        else:
            tag = {"arm": self.name, "exp": self.exp, "task_id": ctx["task_id"]}
            ext = (lambda: self.det_anchors) if self.mode == "hybrid" else None
            self.branch.reset(ctx, tag, bool(self.log["query_task"]), ext)
            self.branch.cue({"kind": "task_start", "step": 0})
            txt, _ = self.branch.drain(0, BEGIN_BLOCK)
            block = (HDR_B + txt + "\n") if txt else ""
        self.log["fv2_chars"] += len(block)
        out = note + ("\n\n" + block.rstrip("\n") if block else "")
        self.log["begin_chars"] = len(out)
        return out

    def after_step(self, step, code, output, new_calls, rec):
        det = self.mode in ("llmclean", "hybrid")
        errs, prep, recall, fv = [], [], [], []
        real = [c for c in new_calls if c.get("app") and c.get("app") != "api_docs"]
        session = [c for c in rec.calls if c.get("app") and c.get("app") != "api_docs"]
        cues = []
        for c in real:
            self.targets.add((c["app"], c.get("api")))
        docs = []
        for c in new_calls:
            a = c.get("args") or {}
            if c.get("app") == "api_docs" and c.get("api") == "show_api_doc" and a.get("app_name") and a.get("api_name"):
                self.targets.add((a["app_name"], a["api_name"]))
                docs.append((a["app_name"], a["api_name"]))
        # ---- 4xx
        for c in real:
            if not ix.is_4xx(c):
                continue
            sig = ix.error_sig(c)
            msg = c["response_body"].get("message") if isinstance(c["response_body"], dict) else c["response_body"]
            if det:
                good = self._edges("precondition", c["app"], c["api"], 1, lambda e: e["error_sig"] == sig) or \
                    self._edges("precondition", c["app"], c["api"], 1)
                for e, r in good:
                    self._shown_det(e)
                    self.log["backtraces"] += 1
                    errs.append(self._r_pre(e, r))
                prov = []
                for k, v in (c.get("args") or {}).items():
                    if k in ix.SKIP_FLOW_ARGS or ix.flow_key(v) is None:
                        continue
                    hit = ixf.find_source(k, v, [x for x in session if x["idx"] < c["idx"]])
                    if hit is None and ix.flow_key(v)[0] == "i" and abs(v) < ixf.SMALL_INT and not ixf.is_id_key(k):
                        continue
                    prov.append(f"{k}={m1.trunc(json.dumps(v, default=str), 40)} <- this session call#{hit[0]['idx']} "
                                f"{hit[0]['app']}.{hit[0]['api']} `{hit[1]}`" if hit else
                                f"{k}={m1.trunc(json.dumps(v, default=str), 40)} <- not found in any earlier API output this session")
                if prov:
                    self.log["flow_provenance"] += 1
                    errs.append(f"[session] call#{c['idx']} {c['app']}.{c['api']} -> {c['status']} \"{m1.trunc(msg, 120)}\"; arg provenance: "
                                + "; ".join(prov))
            if self.mode == "llmclean":
                fv += self._fv2(f"{c['app']} {c['api']} {msg}", step, app=c["app"], kinds=("pitfall", "condition", "episode"), k=2)
            if self.branch:
                ee = []
                if self.mode == "faithful":
                    ee = self._e_ptrs("precondition", c["app"], c["api"], 1, lambda e: e["error_sig"] == sig) or \
                        self._e_ptrs("precondition", c["app"], c["api"], 1)
                cues.append(({"kind": "error", "app": c["app"], "api": c["api"], "endpoint": (c["app"], c["api"]),
                              "detail": f"{c['status']} {m1.trunc(msg, 160)}", "step": step}, ee))
        # ---- write-endpoint doc lookups (synchronous pre-action check; NOT a Branch trigger)
        for app, api in docs:
            if ix.api_method(app, api) not in ix.WRITE:
                continue
            if det:
                for typ in ("precondition", "consequence"):
                    for e, r in self._edges(typ, app, api, 1):
                        self._shown_det(e)
                        prep.append(self._r_pre(e, r) if typ == "precondition" else self._r_cons(e, r))
            if self.mode == "llmclean" and (app, api, "dprep") not in self.dshown:
                self.dshown.add((app, api, "dprep"))
                fv += self._fv2(f"{app} {api} {self.ctx['instruction']}", step, app=app,
                                kinds=("condition", "consequence", "pitfall"), k=2)
        # ---- new apps
        for c in new_calls:
            a = c.get("args") or {}
            app = a.get("app_name") if c.get("app") == "api_docs" else c.get("app")
            if c.get("app") == "api_docs" and c.get("api") not in ("show_api_doc", "show_api_descriptions"):
                continue
            if not app or app in ("supervisor", "api_docs"):
                continue
            if c.get("app") == "api_docs" and app not in self.active_apps:
                self.active_apps.add(app)
                logged_in = any(x["app"] == app and x["api"] == "login" and x["status"] == 200 for x in session)
                if det and not logged_in:
                    for e, r in self._verified([e for e in self.auth.get(app, []) if e["id"] not in self.shown], 1):
                        self._shown_det(e)
                        recall.append(self._r_auth(e, r))
            if app not in self.active_apps_d:
                self.active_apps_d.add(app)
                if self.mode == "llmclean":
                    fv += self._fv2(self.ctx["instruction"], step, qvec=self.qvecs.get(self.ctx["task_id"]), app=app, k=2)
                if self.branch:
                    ee = []
                    if self.mode == "faithful":
                        logged_in = any(x["app"] == app and x["api"] == "login" and x["status"] == 200 for x in session)
                        if not logged_in:
                            ee = [e for e, _ in self._verified([e for e in self.auth.get(app, []) if e["id"] not in self.shown], 1)]
                            for e in ee:
                                self.shown.add(e["id"])
                    cues.append(({"kind": "new_app", "app": app, "step": step}, ee))
        # ---- active endpoints: pagination + write preconditions
        active = {(c["app"], c["api"]) for c in real} | set(docs)
        for app, api in sorted(active, key=str):
            ee = []
            if (app, api, "pag") not in self.shown:
                if det:
                    ok = self._edges("pagination", app, api, 1)
                    if ok:
                        self.shown.add((app, api, "pag"))
                        for e, r in ok:
                            self._shown_det(e)
                            recall.append(self._r_pag(e, r))
                elif self.mode == "faithful":
                    ee += self._e_ptrs("pagination", app, api, 1)
                    if ee:
                        self.shown.add((app, api, "pag"))
            if ix.api_method(app, api) in ix.WRITE and (app, api, "pre") not in self.shown:
                self.shown.add((app, api, "pre"))
                if det:
                    for e, r in self._edges("precondition", app, api, 1):
                        self._shown_det(e)
                        recall.append(self._r_pre(e, r))
                elif self.mode == "faithful":
                    ee += self._e_ptrs("precondition", app, api, 1) + self._e_ptrs("consequence", app, api, 1)
            if self.branch and (ee or (app, api) not in self._cued_ep):
                self._cued_ep.add((app, api))
                cues.append(({"kind": "endpoint", "app": app, "api": api, "endpoint": (app, api), "step": step}, ee))
        # ---- assemble (Det note first, then Feynman / Branch block)
        note = ""
        if det:
            note = m1.pack([f"- {x}" for x in errs + prep + recall],
                           "Verified notes (each traced to a raw past API log line; withheld if unverifiable):\n")
            if note:
                self.log["notes"] += 1
                self.log["note_chars"] += len(note)
        block = ""
        if self.mode == "llmclean" and fv:
            block = m1.pack(fv, HDR_F, BLOCK)
        if self.branch:
            for cue, ee in cues:
                try:
                    self.branch.cue(cue, ee)
                except Exception as e:  # noqa: BLE001  the memory layer must never break the main loop
                    self.log.setdefault("branch_errors", []).append(repr(e)[:200])
            try:
                txt, _ = self.branch.drain(step, BLOCK)
            except Exception as e:  # noqa: BLE001
                txt = ""
                self.log.setdefault("branch_errors", []).append(repr(e)[:200])
            block = (HDR_B + txt + "\n") if txt else ""
        self.log["fv2_chars"] += len(block)
        return note + ("\n" if note and block else "") + block

    def task_log(self):
        d = dict(self.log)
        d["withheld_reasons"] = dict(d["withheld_reasons"])
        d["fv2_withheld"] = dict(d["fv2_withheld"])
        d["det_anchor_keys"] = len(self.det_anchors)
        if self.branch:
            d["branch"] = self.branch.finish()
        return d


def load_arm(mode: str, split: str, exp: str, r: int, graph: str):
    return FV2Arm(mode, split, exp, r, graph)
