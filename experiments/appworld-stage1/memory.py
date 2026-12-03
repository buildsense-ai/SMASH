"""Memory arms for AppWorld Stage 1. All arms share agent.py's ReAct scaffold; they may only append text at the
tail of the task turn (begin) or of an observation turn (after_step). Injection budget is matched:
NOTE_CHARS ~= 1.5K tokens per injection.

  nomem      : nothing
  bm25       : BM25 + dense (text-embedding-3-small) RRF over train diary + trajectory chunks, once at task start
  wikitrace  : LLM-distilled train insights carrying source trajectory ids (same hybrid retrieval, once at start)
               + in-loop drill-down helper show_past_trajectory(traj_id, step=None)
  pledgemem  : D + E (train + online dev stream, no dev labels); Step 2 intra-session E backtrace on 4xx /
               write-prep; Step 3 recall of cross-task edges for active endpoints with deterministic source
               verification (anchor must resolve in M0 and match the current app/endpoint signature),
               appended as "Verified notes" at the observation tail.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import index as ix
from agent import NoMem

RUN = ix.RUN
INDEX = ix.INDEX
NOTE_CHARS = 5000          # ~1.5K tokens (gateway tokenizer ~3.3-4 chars/token on this text)
TOK = re.compile(r"[a-z0-9_]+")


def toks(s: str) -> list[str]:
    return TOK.findall(s.lower())


class BM25:
    def __init__(self, docs: list[str], k1=1.5, b=0.75):
        self.docs = [toks(d) for d in docs]
        self.N = len(docs)
        self.avg = sum(map(len, self.docs)) / max(1, self.N)
        df = Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b

    def scores(self, q: str) -> list[float]:
        qt = toks(q)
        out = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for t in qt:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


def rrf(rankings: list[list[int]], k=60) -> list[int]:
    sc = defaultdict(float)
    for r in rankings:
        for pos, i in enumerate(r):
            sc[i] += 1 / (k + pos + 1)
    return sorted(sc, key=lambda i: -sc[i])


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def trunc(s: str, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n] + f"...[+{len(s) - n} chars]"


# ------------------------------------------------------------------ hybrid retrieval (bm25 + dense, RRF)
class Hybrid:
    def __init__(self, name: str, docs: list[str]):
        self.docs = docs
        self.bm25 = BM25(docs)
        self.vecs = json.loads((INDEX / f"emb_{name}.json").read_text())["vecs"]
        self.qvecs = json.loads((INDEX / "emb_queries_dev.json").read_text())["by_task"]

    def rank(self, task_id: str, query: str, k=50) -> list[int]:
        b = self.bm25.scores(query)
        rb = sorted(range(len(b)), key=lambda i: -b[i])[:k]
        q = self.qvecs[task_id]
        d = [sum(x * y for x, y in zip(q, v)) for v in self.vecs]
        rd = sorted(range(len(d)), key=lambda i: -d[i])[:k]
        return rrf([rb, rd])


def pack(items: list[str], header: str, budget: int = NOTE_CHARS) -> str:
    out, used = [], len(header)
    for it in items:
        if used + len(it) + 1 > budget:
            continue
        out.append(it)
        used += len(it) + 1
    return header + "\n".join(out) + "\n" if out else ""


# ------------------------------------------------------------------ BM25 + dense
def bm25_chunks() -> list[dict]:
    D = {d["task_id"]: d for d in load_jsonl(INDEX / "D_train.jsonl")}
    chunks = []
    for tid, d in D.items():
        ep = ix.load_episode("s1_nomem_train", tid)
        head = f"[past task {tid} | {d['status']}] {d['instruction']}"
        chunks.append({"tid": tid, "text": f"{head}\napps: {', '.join(d['apps'])}; writes: {json.dumps(d['write_ops_summary'])}; "
                                           f"signals: {json.dumps(d['self_check_signals'])}"})
        steps = ep["traj"]["steps"]
        for i in range(0, len(steps), 3):
            body = "\n".join(f"step {s['step']} code:\n{trunc(s['code'], 500)}\noutput: {trunc(s['output'], 250)}" for s in steps[i:i + 3])
            chunks.append({"tid": tid, "text": f"{head}\n{body}"})
    return chunks


class BM25Arm(NoMem):
    name = "bm25"

    def __init__(self):
        self.chunks = load_jsonl(INDEX / "chunks_bm25.jsonl")
        self.h = Hybrid("bm25", [c["text"] for c in self.chunks])

    def begin(self, ctx):
        order = self.h.rank(ctx["task_id"], ctx["instruction"])
        return "\n\n" + pack([f"- {trunc(self.chunks[i]['text'], 1600)}" for i in order],
                             "Notes retrieved from past tasks (may be incomplete or wrong):\n").rstrip("\n") if order else ""


# ------------------------------------------------------------------ WikiTrace-style
class WikiTraceArm(NoMem):
    name = "wikitrace"
    HELP = ("You may inspect the raw linked past trajectory of any insight by running "
            "`print(show_past_trajectory('<traj_id>', step=None))` (step=None lists all steps briefly).\n")

    def __init__(self):
        self.ins = load_jsonl(INDEX / "insights_wikitrace.jsonl")
        self.h = Hybrid("wikitrace", [f"{x['insight']} apps: {' '.join(x.get('apps', []))}" for x in self.ins])
        self.traj = {}
        for d in load_jsonl(INDEX / "D_train.jsonl"):
            ep = ix.load_episode("s1_nomem_train", d["task_id"])
            self.traj[d["task_id"]] = {"instruction": d["instruction"], "status": d["status"],
                                       "steps": [(s["step"], s["code"], s["output"]) for s in ep["traj"]["steps"]]}
        self.drill = []

    def reset_task(self):
        self.drill = []

    def namespace(self):
        traj, drill = self.traj, self.drill

        def show_past_trajectory(traj_id, step=None):
            drill.append({"traj_id": traj_id, "step": step})
            t = traj.get(str(traj_id))
            if t is None:
                return f"Unknown trajectory id {traj_id!r}. Known ids look like '{next(iter(traj))}'."
            if step is None:
                lines = [f"Trajectory {traj_id} ({t['status']}): {t['instruction']}"]
                lines += [f"step {s}: {trunc(c, 300)}\n  -> {trunc(o, 200)}" for s, c, o in t["steps"]]
                return trunc("\n".join(lines), 6000)
            for s, c, o in t["steps"]:
                if s == int(step):
                    return f"Trajectory {traj_id} step {s} code:\n{c}\noutput:\n{trunc(o, 4000)}"
            return f"No step {step} in {traj_id}"
        return {"show_past_trajectory": show_past_trajectory}

    def begin(self, ctx):
        order = self.h.rank(ctx["task_id"], ctx["instruction"])
        items = [f"- {x['insight']} (source: {x['traj_id']} steps {x.get('steps', [])})" for x in (self.ins[i] for i in order)]
        return "\n\n" + pack(items, "Insights distilled from past tasks:\n", NOTE_CHARS - len(self.HELP)).rstrip("\n") + "\n" + self.HELP.rstrip("\n")

    def task_log(self):
        return {"drill_downs": self.drill}


# ------------------------------------------------------------------ PledgeMem
class PledgeMemArm(NoMem):
    name = "pledgemem"

    def __init__(self, split: str, round_idx: int):
        self.D = load_jsonl(INDEX / "D_train.jsonl")
        self.E = load_jsonl(INDEX / "E_train.jsonl")
        if split == "dev" and round_idx > 0:
            self.D += load_jsonl(INDEX / f"D_dev_online_r{round_idx}.jsonl")
            self.E += load_jsonl(INDEX / f"E_dev_online_r{round_idx}.jsonl")
        self.by = defaultdict(list)
        for e in self.E:
            self.by[(e["type"], e["app"], e["api"])].append(e)
        self.auth = defaultdict(list)
        for e in self.E:
            if e["type"] == "auth_convention":
                self.auth[e["app"]].append(e)
        self.dbm = BM25([d["instruction"] for d in self.D])
        self.reset_task()

    def reset_task(self):
        self.shown: set = set()
        self.active_apps: set = set()
        self.log = {"verified": 0, "withheld": 0, "withheld_reasons": Counter(), "notes": 0, "note_chars": 0,
                    "backtraces": 0, "flow_provenance": 0, "edge_ids": []}

    # -------- deterministic source verification
    def _resolve(self, a: dict, app: str, api: str, want: str):
        calls = ix.m0_calls(a["episode"])
        if a["call_idx"] >= len(calls):
            return None, "anchor_missing"
        c = calls[a["call_idx"]]
        if c["idx"] != a["call_idx"] or c["step"] != a["step"]:
            return None, "anchor_step_mismatch"
        if (c.get("app"), c.get("api")) != (app, api):
            return None, "anchor_endpoint_mismatch"
        if want == "4xx" and not ix.is_4xx(c):
            return None, "anchor_status_mismatch"
        if want == "200" and c["status"] != 200:
            return None, "anchor_status_mismatch"
        return c, None

    @staticmethod
    def _anchor_ok(a: dict) -> bool:
        calls = ix.m0_calls(a["episode"])
        return a["call_idx"] < len(calls) and calls[a["call_idx"]]["idx"] == a["call_idx"] and calls[a["call_idx"]]["step"] == a["step"]

    def verify(self, e: dict):
        params = ix.api_params(e["app"], e["api"])
        if params is None:
            return None, "endpoint_not_in_current_docs"
        refs = set()
        if e["type"] == "precondition":
            fd = e["fix_diff"]
            refs = set(fd["added"]) | set(fd["removed"]) | set(fd["changed"])
        elif e["type"] in ("auth_convention",):
            refs = set(e["arg_shape"])
        elif e["type"] == "pagination":
            refs = {"page_index"} | ({"page_limit"} if e.get("default_page_limit") is not None else set())
        elif e["type"] == "handle_flow":
            refs = {e["arg"]}
        if not refs <= params:
            return None, "signature_mismatch"
        c, why = self._resolve(e["anchor"], e["app"], e["api"], "4xx" if e["type"] == "precondition" else "200")
        if c is None:
            return None, why
        extra = {}
        for k, want in (("fix_anchor", "200"), ("next_anchor", "200")):
            if k in e:
                c2, why = self._resolve(e[k], e["app"], e["api"], want)
                if c2 is None:
                    return None, why
                extra[k] = c2
        if e["type"] == "precondition" and ix.error_sig(c) != e["error_sig"]:
            return None, "error_sig_mismatch"
        return (c, extra), None

    def _verified(self, edges: list[dict], k: int) -> list[tuple]:
        good = []
        for e in sorted(edges, key=lambda e: (e["source_status"] not in ("official_pass", "self_reported_success"), e["id"])):
            r, why = self.verify(e)
            if r is None:
                self.log["withheld"] += 1
                self.log["withheld_reasons"][why] += 1
                continue
            self.log["verified"] += 1
            good.append((e, r))
            if len(good) >= k:
                break
        return good

    # -------- renderers
    @staticmethod
    def _args(c):
        return trunc(json.dumps({k: ix.mask(k, v) for k, v in (c.get("args") or {}).items()}, default=str), 220)

    def _r_pre(self, e, r):
        c, extra = r
        fx = extra["fix_anchor"]
        msg = c["response_body"].get("message") if isinstance(c["response_body"], dict) else c["response_body"]
        a = e["anchor"]
        btw = f"; calls in between: {', '.join(e['between'])}" if e["between"] else ""
        return (f"[{e['id']}] {e['app']}.{e['api']} past failure {a['episode']} step {a['step']} call#{a['call_idx']}: "
                f"args {self._args(c)} -> {c['status']} \"{trunc(msg, 160)}\"; fixed at step {fx['step']} call#{fx['idx']} "
                f"with arg diff {json.dumps(e['fix_diff'])}{btw} -> 200 [source task {e['source_status']}]")

    def _r_auth(self, e, r):
        return f"[{e['id']}] {e['app']} login convention (verified at {e['anchor']['episode']} call#{e['anchor']['call_idx']}): {json.dumps(e['arg_shape'])}"

    def _r_pag(self, e, r):
        return (f"[{e['id']}] {e['app']}.{e['api']} is paginated: a page returned exactly page_limit={e['page_limit']} items "
                f"(default {e['default_page_limit']}) and more pages followed in {e['anchor']['episode']} "
                f"(calls #{e['anchor']['call_idx']}->#{e['next_anchor']['call_idx']}); loop page_index until an empty/short page.")

    def _r_cons(self, e, r):
        return (f"[{e['id']}] {e['app']}.{e['api']} side effects (db diff at {e['anchor']['episode']} step {e['anchor']['step']}): "
                f"{json.dumps(e['tables'])}{'' if e['exact'] else ' (step had several writes)'}")

    def _r_flow(self, e, r):
        return (f"[{e['id']}] {e['app']}.{e['api']}({e['arg']}=...) value came from {e['src_app']}.{e['src_api']} field "
                f"`{e['src_field']}` in {e['anchor']['episode']}")

    def _edges(self, typ, app, api, k, pred=None):
        es = [e for e in self.by.get((typ, app, api), []) if (pred is None or pred(e)) and e["id"] not in self.shown]
        return self._verified(es, k)

    def begin(self, ctx):
        sc = self.dbm.scores(ctx["instruction"])
        order = [i for i in sorted(range(len(sc)), key=lambda i: -sc[i]) if sc[i] > 0][:3]
        items = []
        for i in order:
            d = self.D[i]
            ok = all(self._anchor_ok(a) for a in d["anchors"][:5])
            if not ok:
                self.log["withheld"] += 1
                self.log["withheld_reasons"]["diary_anchor_unresolved"] += 1
                continue
            items.append(f"- [{d['episode']} | {d['status']}] {d['instruction']} | apps: {', '.join(d['apps'])} | "
                         f"writes: {json.dumps(d['write_ops_summary'])}")
        note = pack(items, "Diary of similar past tasks (verified against raw logs):\n", 1500)
        return ("\n\n" + note.rstrip("\n")) if note else ""

    def after_step(self, step, code, output, new_calls, rec):
        errs, prep, recall = [], [], []
        real = [c for c in new_calls if c.get("app") and c.get("app") != "api_docs"]
        session = [c for c in rec.calls if c.get("app") and c.get("app") != "api_docs"]
        # ---- Step 2: intra-session E backtrace on 4xx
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
            # intra-session handle_flow provenance of the failing call's args
            prov = []
            for k, v in (c.get("args") or {}).items():
                fk = ix.flow_key(v)
                if k in ix.SKIP_FLOW_ARGS or fk is None:
                    continue
                src = next(((p, path) for p in reversed([x for x in session if x["idx"] < c["idx"] and x["status"] == 200])
                            for path, val in ix.leaves(p["response_body"]) if ix.flow_key(val) == fk), None)
                prov.append(f"{k}={trunc(json.dumps(v, default=str), 40)} <- this session call#{src[0]['idx']} {src[0]['app']}.{src[0]['api']} `{src[1]}`"
                            if src else f"{k}={trunc(json.dumps(v, default=str), 40)} <- not found in any earlier API output this session")
            if prov:
                self.log["flow_provenance"] += 1
                msg = c["response_body"].get("message") if isinstance(c["response_body"], dict) else c["response_body"]
                errs.append(f"[session] call#{c['idx']} {c['app']}.{c['api']} -> {c['status']} \"{trunc(msg, 120)}\"; arg provenance: " + "; ".join(prov))
        # ---- write-prep: doc lookups for write endpoints
        for c in new_calls:
            if c.get("app") == "api_docs" and c.get("api") == "show_api_doc":
                a = c.get("args") or {}
                app, api = a.get("app_name"), a.get("api_name")
                if app and api and ix.api_method(app, api) in ix.WRITE:
                    for typ, k in (("precondition", 1), ("consequence", 1)):
                        for e, r in self._edges(typ, app, api, k):
                            self.shown.add(e["id"])
                            prep.append(self._r_pre(e, r) if typ == "precondition" else self._r_cons(e, r))
        # ---- Step 3: recall cross-task edges for active apps / endpoints
        active = {(c["app"], c["api"]) for c in real}
        for c in new_calls:
            if c.get("app") == "api_docs" and c.get("api") in ("show_api_doc", "show_api_descriptions"):
                a = c.get("args") or {}
                if a.get("app_name") and a.get("app_name") not in ("supervisor", "api_docs"):
                    if a["app_name"] not in self.active_apps:
                        self.active_apps.add(a["app_name"])
                        logged_in = any(x["app"] == a["app_name"] and x["api"] == "login" and x["status"] == 200 for x in session)
                        if not logged_in:
                            ok = self._verified([e for e in self.auth.get(a["app_name"], []) if e["id"] not in self.shown], 1)
                            for e, r in ok:
                                self.shown.add(e["id"])
                                recall.append(self._r_auth(e, r))
                if a.get("api_name"):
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
        items = [f"- {x}" for x in errs + prep + recall]
        note = pack(items, "Verified notes (each traced to a raw past API log line; withheld if unverifiable):\n")
        if note:
            self.log["notes"] += 1
            self.log["note_chars"] += len(note)
        return note

    def task_log(self):
        d = dict(self.log)
        d["withheld_reasons"] = dict(d["withheld_reasons"])
        return d


# ------------------------------------------------------------------ PledgeMem v2 (Stage 1b)
ONLINE_V2_EXP = "s1b_pledgemem_online_dev"


class PledgeMemV2Arm(PledgeMemArm):
    """v1 + completion_convention edge + stricter source verification:
    every anchor must match its pinned content hash, handle_flow src_anchor is resolved too, and the anchored
    successful call must still be replayable under the current API docs (no unknown args, all required args present).
    memory: 'train-only' (D/E from train M0 only) or 'online' (train + earlier rounds of this run, no dev labels)."""
    name = "pledgemem_v2"
    CC_EXAMPLES = 2

    def __init__(self, split: str, round_idx: int, memory: str):
        assert memory in ("train-only", "online")
        self.memory = memory
        self.D = load_jsonl(INDEX / "D_train_v2.jsonl")
        self.E = load_jsonl(INDEX / "E_train_v2.jsonl")
        assert self.E, "build E_train_v2 first (index.py build ... --out train_v2 --v2)"
        if memory == "online" and split == "dev" and round_idx > 0:
            self.D += load_jsonl(INDEX / f"D_dev_s1b_online_r{round_idx}.jsonl")
            self.E += load_jsonl(INDEX / f"E_dev_s1b_online_r{round_idx}.jsonl")
        self.by = defaultdict(list)
        self.auth = defaultdict(list)
        self.cc = []
        for e in self.E:
            self.by[(e["type"], e["app"], e["api"])].append(e)
            if e["type"] == "auth_convention":
                self.auth[e["app"]].append(e)
            if e["type"] == "completion_convention":
                self.cc.append(e)
        self.dbm = BM25([d["instruction"] for d in self.D])
        self.ccbm = BM25([e["instruction"] for e in self.cc]) if self.cc else None
        self.reset_task()

    def reset_task(self):
        super().reset_task()
        self.log.update({"begin_chars": 0, "cc_verified": 0, "cc_withheld": 0, "cc_form": None})

    # -------- stricter deterministic source verification
    def _resolve(self, a, app, api, want):
        c, why = super()._resolve(a, app, api, want)
        if c is None:
            return c, why
        if "sha" in a and ix.call_sha(c) != a["sha"]:
            return None, "anchor_hash_drift"
        if c["status"] == 200:
            d = ix.api_docs(app).get(api)
            if d is None:
                return None, "endpoint_not_in_current_docs"
            params = {p["name"] for p in d["parameters"]}
            req = {p["name"] for p in d["parameters"] if p.get("required")}
            args = set(c.get("args") or {})
            if not args <= params or not req <= args:
                return None, "anchor_not_replayable_under_current_schema"
        return c, None

    def verify(self, e):
        if e["type"] == "completion_convention":
            params = ix.api_params("supervisor", "complete_task")
            if params is None:
                return None, "endpoint_not_in_current_docs"
            if "answer" not in params:
                return None, "signature_mismatch"
            c, why = self._resolve(e["anchor"], "supervisor", "complete_task", "200")
            if c is None:
                return None, why
            if ((c.get("args") or {}).get("answer") is not None) != e["answer_given"]:
                return None, "cc_answer_mismatch_with_anchor"
            return (c, {}), None
        r, why = super().verify(e)
        if r is None or e["type"] != "handle_flow":
            return r, why
        c2, why = self._resolve(e["src_anchor"], e["src_app"], e["src_api"], "200")
        if c2 is None:
            return None, why
        return r, None

    # -------- completion convention (task start; it must be known before the final complete_task call)
    def _cc_note(self, instruction: str) -> str:
        form = ix.instruction_form(instruction)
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
        if not passed:
            return ""
        stat = Counter((e["instruction_form"], e["kind"]) for e in passed)
        nq, na = stat[(form, "query")], stat[(form, "action")]
        verdict = ("called apis.supervisor.complete_task() with NO answer argument" if na > nq else
                   "called apis.supervisor.complete_task(answer=<minimal value>)")
        lines = [f"Completion convention (verified: each case traced to its raw past complete_task log line): "
                 f"this instruction is {form}-form; of {nq + na} verified past {form}-form tasks graded correct, "
                 f"{max(na, nq)} {verdict}"
                 + (f" and {min(na, nq)} did the opposite." if min(na, nq) else ".")
                 + (" Passing an answer on a do-something task is graded as a failure." if na > nq else "")]
        sc = self.ccbm.scores(instruction)
        order = sorted(range(len(self.cc)), key=lambda i: (-sc[i], self.cc[i]["id"]))
        okid = {e["id"] for e in ok}
        shown = 0
        for i in order:
            e = self.cc[i]
            if e["id"] not in okid or e["instruction_form"] != form or e["source_status"] not in ("official_pass", "self_reported_success"):
                continue
            call = f"complete_task(answer={e['answer_preview']})" if e["answer_given"] else "complete_task()"
            a = e["anchor"]
            lines.append(f"- [{a['episode']} call#{a['call_idx']} | {e['source_status']}] \"{trunc(e['instruction'], 110)}\" -> {call}")
            self.log["edge_ids"].append(e["id"])
            shown += 1
            if shown >= self.CC_EXAMPLES:
                break
        for e in ok:  # anchored counter-example: graded failure whose answer use contradicts the form's majority
            if e["source_status"] == "official_fail" and e["instruction_form"] == form and e["answer_given"] == (na > nq):
                call = f"complete_task(answer={e['answer_preview']})" if e["answer_given"] else "complete_task()"
                lines.append(f"- counter-example [{e['anchor']['episode']} call#{e['anchor']['call_idx']} | official_fail] "
                             f"\"{trunc(e['instruction'], 110)}\" -> {call}")
                self.log["edge_ids"].append(e["id"])
                break
        return "\n".join(lines)

    def begin(self, ctx):
        note = super().begin(ctx)
        cc = self._cc_note(ctx["instruction"])
        out = note + ("\n\n" + cc if cc else "")
        self.log["begin_chars"] = len(out)
        return out


def load_arm(arm, split, round_idx=0, memory=None):
    if arm == "nomem":
        return NoMem()
    if arm == "bm25":
        return BM25Arm()
    if arm == "wikitrace":
        return WikiTraceArm()
    if arm == "pledgemem":
        return PledgeMemArm(split, round_idx) if memory is None else PledgeMemV2Arm(split, round_idx, memory)
    raise ValueError(arm)


def accumulate_online(split: str, upto_round: int, v2: bool = False) -> dict:
    """Online stream: D/E from this run's episodes of rounds < upto_round, WITHOUT GT labels.
    v1: s1_pledgemem_<split> -> {split}_online_r*; v2: s1b_pledgemem_online_dev -> dev_s1b_online_r*."""
    exp = ONLINE_V2_EXP if v2 else f"s1_pledgemem_{split}"
    rp = RUN / "results" / f"{exp}.rounds.jsonl"
    rounds = [json.loads(l) for l in rp.read_text().splitlines() if l.strip()]
    tids = [t for r in rounds if r["round"] < upto_round for t in r["tasks"]]
    out = f"{split}_s1b_online_r{upto_round}" if v2 else f"{split}_online_r{upto_round}"
    return ix.build(exp, tids, None, out, v2=v2)
