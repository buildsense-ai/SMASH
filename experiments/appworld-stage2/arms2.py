"""Stage 2 memory arms (same ReAct scaffold / injection points as Stage 1, experiments/appworld-stage1/memory.py).

  nomem                 : nothing
  bm25 online           : BM25 + dense RRF over train-90 chunks (Stage 1 corpus) + chunks of THIS run's episodes from
                          earlier online rounds (self-reported status only, no evaluator labels); new chunks embedded
                          with text-embedding-3-small at each round boundary (logged)
  wikitrace online      : train-90 distilled insights (Stage 1) + insights distilled with catsco/deepseek-flash from THIS
                          run's earlier-round episodes (self-reported outcome only; every write-side call logged with
                          phase=distill_wikitrace_online) + show_past_trajectory() over train + earlier-round episodes
  pledgemem v2.1 online : D + E (train-90 v2 index + earlier-round episodes, $0 write) + deterministic source
                          verification + cc v2.1 (surface-form support / abstain, cc21.py)
  pledgemem v2.1 train-only : same, memory from train 90 only
All online arms share the round schedule of schedule(split) (6 contiguous rounds in official dataset order).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import s2env

s2env.setup()
import cc21  # noqa: E402
import index as ix  # noqa: E402
import llm  # noqa: E402
import memory as m1  # noqa: E402
import prep as p1  # noqa: E402
from agent import NoMem  # noqa: E402

INDEX1 = ix.INDEX          # Stage 1 train artifacts (read-only)
INDEX2 = s2env.INDEX2
N_ROUNDS = 6
load_jsonl = m1.load_jsonl
trunc = m1.trunc


def schedule(split: str, n_rounds: int = N_ROUNDS) -> list[list[str]]:
    ids = s2env.task_ids(split)
    return [ids[i * len(ids) // n_rounds:(i + 1) * len(ids) // n_rounds] for i in range(n_rounds)]


def tasks_before(split: str, r: int) -> list[str]:
    return [t for rr in schedule(split)[:r] for t in rr]


def load_episode(exp: str, tid: str) -> dict | None:
    """ix.load_episode with Stage 2 paths. Reads only M0 + specs.json (task inputs); never ground_truth/."""
    td = ix.task_dir(f"{exp}/{tid}")
    tp = td / "m0" / "trajectory.json"
    if not tp.exists():
        return None
    dd = td / "m0" / "db_diffs.jsonl"
    return {"episode": f"{exp}/{tid}", "task_id": tid, "traj": json.loads(tp.read_text()),
            "calls": list(ix.m0_calls(f"{exp}/{tid}")),
            "db_diffs": [json.loads(l) for l in dd.read_text().splitlines()] if dd.exists() else [],
            "specs": json.loads((ix.DATA / "tasks" / tid / "specs.json").read_text())}


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in rows))


def _hash(rows) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ online accumulation (round boundaries)
def _pin_by_idx(e: dict) -> bool:
    """Amendment 2: ix.pin_shas assumes M0 list position == call idx; on some test_challenge episodes M0 misses 1-3
    officially tracked requests, so pin by idx lookup instead. False (edge dropped) if an anchor idx is absent.
    The recall-time verifier is unchanged (positional), so anchors past such a gap are withheld there."""
    for k in ("anchor", "fix_anchor", "next_anchor", "src_anchor"):
        if k in e:
            a = e[k]
            c = {x["idx"]: x for x in ix.m0_calls(a["episode"])}.get(a["call_idx"])
            if c is None:
                return False
            e[k] = {**a, "sha": ix.call_sha(c)}
    return True


def build_pm(exp: str, tids: list[str], out: str) -> dict:
    """PledgeMem v2 D/E from this run's episodes (no labels: status = self_reported_* / incomplete). $0."""
    D, E = [], []
    dropped, gap_eps = 0, 0
    for t in tids:
        ep = load_episode(exp, t)
        if ep is None:
            continue
        gap_eps += any(c["idx"] != i for i, c in enumerate(ep["calls"]))
        d = ix.build_D(ep, None)
        D.append(d)
        for e in ix.build_E(ep) + ix.build_cc(ep):
            e["source_status"] = d["status"]
            if not _pin_by_idx(e):
                dropped += 1
                continue
            E.append(e)
    for i, e in enumerate(E):
        e["id"] = f"{out}:E{i}"
    _write_jsonl(INDEX2 / f"D_{out}.jsonl", D)
    _write_jsonl(INDEX2 / f"E_{out}.jsonl", E)
    st = {"episodes": len(D), "edges": dict(Counter(e["type"] for e in E)), "status": dict(Counter(d["status"] for d in D)),
          "m0_gap_episodes": gap_eps, "edges_dropped_unresolvable_anchor": dropped}
    (INDEX2 / f"stats_{out}.json").write_text(json.dumps(st, indent=1))
    return st


def _chunks_for(exp: str, tid: str) -> list[dict]:
    """Same chunk format as memory.bm25_chunks (Stage 1), status = self-reported (no labels)."""
    ep = load_episode(exp, tid)
    if ep is None:
        return []
    d = ix.build_D(ep, None)
    head = f"[past task {tid} | {d['status']}] {d['instruction']}"
    ch = [{"tid": tid, "text": f"{head}\napps: {', '.join(d['apps'])}; writes: {json.dumps(d['write_ops_summary'])}; "
                               f"signals: {json.dumps(d['self_check_signals'])}"}]
    steps = ep["traj"]["steps"]
    for i in range(0, len(steps), 3):
        body = "\n".join(f"step {s['step']} code:\n{trunc(s['code'], 500)}\noutput: {trunc(s['output'], 250)}" for s in steps[i:i + 3])
        ch.append({"tid": tid, "text": f"{head}\n{body}"})
    return ch


def _embed_cached(name: str, texts: list[str], tag: dict) -> list[list[float]]:
    p = INDEX2 / f"emb_{name}.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("hash") == _hash(texts):
            return d["vecs"]
    vecs = [p1.unit(v) for v in llm.embed(texts, tag)] if texts else []
    p.write_text(json.dumps({"n": len(vecs), "hash": _hash(texts), "vecs": vecs}))
    return vecs


def build_bm25_online(exp: str, split: str, r: int) -> dict:
    """Cumulative online chunks for round r = chunks of episodes in rounds < r; only round r-1 is embedded anew."""
    new = [c for t in schedule(split)[r - 1] for c in _chunks_for(exp, t)]
    prev = load_jsonl(INDEX2 / f"chunks_{exp}_r{r - 1}.jsonl") if r > 1 else []
    prev_v = json.loads((INDEX2 / f"emb_{exp}_r{r - 1}.json").read_text())["vecs"] if r > 1 else []
    nv = _embed_cached(f"{exp}_new_r{r}", [c["text"] for c in new],
                       {"phase": "embed_bm25_online", "arm": "bm25", "exp": exp, "round": r})
    _write_jsonl(INDEX2 / f"chunks_{exp}_r{r}.jsonl", prev + new)
    (INDEX2 / f"emb_{exp}_r{r}.json").write_text(json.dumps({"n": len(prev_v) + len(nv), "vecs": prev_v + nv}))
    return {"round": r, "new_chunks": len(new), "total_online_chunks": len(prev) + len(new)}


DISTILL_ONLINE = p1.DISTILL.replace("with its official outcome", "with its outcome as self-reported by the agent (NOT verified by any evaluator)") \
                           .replace("Official outcome: {status}", "Self-reported outcome (unverified): {status}")


def _distill_online(exp: str, tid: str) -> list[dict]:
    cache = INDEX2 / f"wt_{exp}" / f"{tid}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    ep = load_episode(exp, tid)
    if ep is None:
        return []
    d = ix.build_D(ep, None)
    body, used = [], 0
    for s in ep["traj"]["steps"]:
        t = f"[step {s['step']}]\n{trunc(s['code'], 600)}\n-> {trunc(s['output'], 300)}"
        if used + len(t) > 14000:
            body.append("[...remaining steps omitted]")
            break
        body.append(t)
        used += len(t)
    prompt = DISTILL_ONLINE.replace("{instruction}", d["instruction"]).replace("{status}", d["status"]).replace("{steps}", "\n".join(body))
    r = llm.chat([{"role": "user", "content": prompt}], {"phase": "distill_wikitrace_online", "arm": "wikitrace", "exp": exp, "task_id": tid},
                 {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 2500})
    m = re.search(r"\{.*\}", r["content"], flags=re.DOTALL)
    try:
        ins = json.loads(m.group(0))["insights"] if m else []
    except Exception:  # noqa: BLE001
        ins = []
    out = [{"traj_id": tid, "insight": str(x.get("insight", ""))[:600], "apps": x.get("apps", []), "steps": x.get("steps", []),
            "source_status": d["status"]} for x in ins[:5] if isinstance(x, dict) and x.get("insight")]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False))
    return out


def build_wikitrace_online(exp: str, split: str, r: int) -> dict:
    new_t = schedule(split)[r - 1]
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda t: _distill_online(exp, t), new_t))
    new = [x for o in outs for x in o]
    prev = load_jsonl(INDEX2 / f"insights_{exp}_r{r - 1}.jsonl") if r > 1 else []
    prev_v = json.loads((INDEX2 / f"emb_ins_{exp}_r{r - 1}.json").read_text())["vecs"] if r > 1 else []
    nv = _embed_cached(f"ins_{exp}_new_r{r}", [f"{x['insight']} apps: {' '.join(x.get('apps', []))}" for x in new],
                       {"phase": "embed_wikitrace_online", "arm": "wikitrace", "exp": exp, "round": r})
    _write_jsonl(INDEX2 / f"insights_{exp}_r{r}.jsonl", prev + new)
    (INDEX2 / f"emb_ins_{exp}_r{r}.json").write_text(json.dumps({"n": len(prev_v) + len(nv), "vecs": prev_v + nv}))
    return {"round": r, "new_insights": len(new), "from_trajectories": sum(1 for o in outs if o), "total_online_insights": len(prev) + len(new)}


def accumulate(arm: str, exp: str, split: str, r: int) -> dict:
    if arm == "pledgemem":
        return build_pm(exp, tasks_before(split, r), f"{exp}_r{r}")
    if arm == "bm25":
        return build_bm25_online(exp, split, r)
    if arm == "wikitrace":
        return build_wikitrace_online(exp, split, r)
    return {}


def query_embeddings(split: str) -> dict:
    ids = s2env.task_ids(split)
    texts = [json.loads((ix.DATA / "tasks" / t / "specs.json").read_text())["instruction"] for t in ids]
    vecs = _embed_cached(f"queries_{split}", texts, {"phase": f"embed_queries_{s2env.SPLIT_SHORT[split]}"})
    return dict(zip(ids, vecs))


# ------------------------------------------------------------------ arms
class Hybrid2:
    def __init__(self, docs: list[str], vecs: list[list[float]], qvecs: dict):
        assert len(docs) == len(vecs), (len(docs), len(vecs))
        self.docs, self.vecs, self.qvecs = docs, vecs, qvecs
        self.bm25 = m1.BM25(docs)

    def rank(self, task_id: str, query: str, k=50) -> list[int]:
        b = self.bm25.scores(query)
        rb = sorted(range(len(b)), key=lambda i: -b[i])[:k]
        q = self.qvecs[task_id]
        d = [sum(x * y for x, y in zip(q, v)) for v in self.vecs]
        rd = sorted(range(len(d)), key=lambda i: -d[i])[:k]
        return m1.rrf([rb, rd])


def _qvecs(split):
    return json.loads((INDEX2 / f"emb_queries_{split}.json").read_text())["vecs"]


class BM25Online(m1.BM25Arm):
    name = "bm25_online"

    def __init__(self, split, exp, r):
        self.chunks = load_jsonl(INDEX1 / "chunks_bm25.jsonl")
        vecs = json.loads((INDEX1 / "emb_bm25.json").read_text())["vecs"]
        self.n_online = 0
        if r > 0:
            on = load_jsonl(INDEX2 / f"chunks_{exp}_r{r}.jsonl")
            self.chunks += on
            vecs = vecs + json.loads((INDEX2 / f"emb_{exp}_r{r}.json").read_text())["vecs"]
            self.n_online = len(on)
        self.h = Hybrid2([c["text"] for c in self.chunks], vecs, dict(zip(s2env.task_ids(split), _qvecs(split))))

    def task_log(self):
        return {"online_chunks": self.n_online}


class WikiTraceOnline(m1.WikiTraceArm):
    name = "wikitrace_online"

    def __init__(self, split, exp, r):
        self.ins = load_jsonl(INDEX1 / "insights_wikitrace.jsonl")
        vecs = json.loads((INDEX1 / "emb_wikitrace.json").read_text())["vecs"]
        self.n_online = 0
        if r > 0:
            on = load_jsonl(INDEX2 / f"insights_{exp}_r{r}.jsonl")
            self.ins += on
            vecs = vecs + json.loads((INDEX2 / f"emb_ins_{exp}_r{r}.json").read_text())["vecs"]
            self.n_online = len(on)
        self.h = Hybrid2([f"{x['insight']} apps: {' '.join(x.get('apps', []))}" for x in self.ins], vecs,
                         dict(zip(s2env.task_ids(split), _qvecs(split))))
        self.traj = {}
        for d in load_jsonl(INDEX1 / "D_train.jsonl"):
            ep = ix.load_episode("s1_nomem_train", d["task_id"])
            self.traj[d["task_id"]] = {"instruction": d["instruction"], "status": d["status"],
                                       "steps": [(s["step"], s["code"], s["output"]) for s in ep["traj"]["steps"]]}
        for t in tasks_before(split, r):
            ep = load_episode(exp, t)
            if ep is not None:
                self.traj[t] = {"instruction": ep["specs"]["instruction"], "status": ix.build_D(ep, None)["status"],
                                "steps": [(s["step"], s["code"], s["output"]) for s in ep["traj"]["steps"]]}
        self.drill = []

    def task_log(self):
        return {"drill_downs": self.drill, "online_insights": self.n_online}


class PledgeMemV21(m1.PledgeMemV2Arm):
    """PledgeMem v2 (Stage 1b) with cc v2.1; Stage 2 online memory from INDEX2."""
    name = "pledgemem_v21"

    def __init__(self, split, exp, r, memory):
        assert memory in ("train-only", "online")
        self.memory = memory
        self.D = load_jsonl(INDEX1 / "D_train_v2.jsonl")
        self.E = load_jsonl(INDEX1 / "E_train_v2.jsonl")
        assert self.E
        if memory == "online" and r > 0:
            self.D += load_jsonl(INDEX2 / f"D_{exp}_r{r}.jsonl")
            self.E += load_jsonl(INDEX2 / f"E_{exp}_r{r}.jsonl")
        self.by = defaultdict(list)
        self.auth = defaultdict(list)
        self.cc = []
        for e in self.E:
            self.by[(e["type"], e["app"], e["api"])].append(e)
            if e["type"] == "auth_convention":
                self.auth[e["app"]].append(e)
            if e["type"] == "completion_convention":
                self.cc.append(e)
        self.dbm = m1.BM25([d["instruction"] for d in self.D])
        self.ccbm = m1.BM25([e["instruction"] for e in self.cc]) if self.cc else None
        self.n_online_edges = len(self.E) - len(load_jsonl(INDEX1 / "E_train_v2.jsonl"))
        self.reset_task()

    def reset_task(self):
        super().reset_task()
        self.log.update({"cc_decision": None, "cc_support": None, "online_edges_available": getattr(self, "n_online_edges", 0)})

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


def load_arm(arm: str, mode: str, split: str, exp: str, r: int):
    if arm == "nomem":
        return NoMem()
    rr = r if mode == "online" else 0
    if arm == "bm25":
        return BM25Online(split, exp, rr)
    if arm == "wikitrace":
        return WikiTraceOnline(split, exp, rr)
    if arm == "pledgemem":
        return PledgeMemV21(split, exp, rr, mode)
    raise ValueError(arm)
