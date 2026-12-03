"""$0-LLM PledgeMem artifacts from AppWorld trajectories.

M0 (immutable, written by m0.py during the run): <task_dir>/m0/{api_calls_full,step_map,db_diffs}.jsonl,
   <task_dir>/logs/environment_io.md, <task_dir>/dbs/*.jsonl
D  templated diary per episode (zero LLM calls)
E  deterministic typed execution edges, each pinned to anchor=(episode, step, call_idx):
   precondition(app.api) <- (error_sig, fix_diff)        4xx followed by 200 on the same endpoint
   auth_convention(app)  <- successful login arg shape
   pagination(app.api)   <- returned == page_limit and a subsequent page fetch
   handle_flow(A.field -> B.arg)                          literal value propagation
   consequence(write_call -> db_diff_tables)              per-step DB diff of a write call
   completion_convention(supervisor.complete_task)        [v2] answer given / omitted at the episode's final
                                                          complete_task call (action vs query task) + D outcome
v2 (--v2) also pins every anchor to a content hash (anchor_sha / *_sha) of the raw M0 call record, so that a
hash-drifted anchor is detectable at recall time.

  python -I index.py build --exp s1_nomem_train --eval runs/appworld-stage1/results/s1_nomem_train.eval.json --out train
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "runs" / "appworld-stage1"
OUTPUTS = RUN / "aw_root" / "experiments" / "outputs"
DATA = ROOT / "runs" / "bench-recon" / "appworld-check" / "data"
INDEX = RUN / "index"
WRITE = ("post", "put", "patch", "delete")
SKIP_FLOW_ARGS = {"access_token", "page_index", "page_limit"}
SQL_TABLE = re.compile(r'^\["(INSERT INTO|UPDATE|DELETE FROM)\s+(\w+)')


@lru_cache(maxsize=None)
def api_docs(app: str) -> dict:
    p = DATA / "api_docs" / "standard" / f"{app}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def api_params(app: str, api: str) -> set[str] | None:
    d = api_docs(app).get(api)
    return None if d is None else {p["name"] for p in d["parameters"]}


def api_method(app: str, api: str) -> str | None:
    d = api_docs(app).get(api)
    return None if d is None else d["method"].lower()


def page_limit_default(app: str, api: str) -> int | None:
    d = api_docs(app).get(api) or {}
    for p in d.get("parameters", []):
        if p["name"] == "page_limit":
            return p.get("default")
    return None


def task_dir(episode: str) -> Path:
    exp, tid = episode.split("/")
    return OUTPUTS / exp / "tasks" / tid


@lru_cache(maxsize=4096)
def m0_calls(episode: str) -> tuple:
    p = task_dir(episode) / "m0" / "api_calls_full.jsonl"
    if not p.exists():
        return ()
    return tuple(json.loads(l) for l in p.read_text().splitlines() if l.strip())


def load_episode(exp: str, tid: str) -> dict | None:
    td = OUTPUTS / exp / "tasks" / tid
    tp = td / "m0" / "trajectory.json"
    if not tp.exists():
        return None
    traj = json.loads(tp.read_text())
    dd = td / "m0" / "db_diffs.jsonl"
    specs = json.loads((DATA / "tasks" / tid / "specs.json").read_text())  # task inputs only (no ground truth)
    return {"episode": f"{exp}/{tid}", "task_id": tid, "traj": traj, "calls": list(m0_calls(f"{exp}/{tid}")),
            "db_diffs": [json.loads(l) for l in dd.read_text().splitlines()] if dd.exists() else [],
            "specs": specs}


def norm_msg(body) -> str:
    msg = body.get("message", "") if isinstance(body, dict) else str(body)
    msg = re.sub(r"\d+", "#", str(msg))
    msg = re.sub(r"'[^']*'|\"[^\"]*\"", "'*'", msg)
    return msg[:160]


def error_sig(c: dict) -> str:
    return f"{c['status']}:{norm_msg(c['response_body'])}"


def is_4xx(c: dict) -> bool:
    return 400 <= int(c.get("status") or 0) < 500


def short(v, n=80):
    s = json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."


SECRET = re.compile(r"pass|token|secret", re.I)


def mask(k, v):
    return "<secret>" if SECRET.search(str(k)) else v


def arg_diff(a: dict, b: dict) -> dict:
    a, b = a or {}, b or {}
    return {"added": {k: short(mask(k, b[k])) for k in b if k not in a},
            "removed": {k: short(mask(k, a[k])) for k in a if k not in b},
            "changed": {k: [short(mask(k, a[k])), short(mask(k, b[k]))] for k in a if k in b and a[k] != b[k]}}


def leaves(obj, path="", depth=0):
    if depth > 6:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{path}.{k}" if path else k, depth + 1)
    elif isinstance(obj, list):
        for x in obj[:200]:
            yield from leaves(x, f"{path}[]", depth + 1)
    else:
        yield path, obj


def flow_key(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return ("i", v)
    if isinstance(v, str) and len(v) >= 4:
        return ("s", v)
    return None


def anchor(ep, c):
    return {"episode": ep, "step": c["step"], "call_idx": c["idx"]}


def call_sha(c: dict) -> str:
    """Content hash of one raw M0 call record (idx, step, endpoint, args, status, response body)."""
    keep = {k: c.get(k) for k in ("idx", "step", "method", "url", "app", "api", "args", "data", "status", "response_body")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()[:16]


QUESTION = re.compile(r"^\s*(what|how|which|who|whom|whose|when|where|why|name|is|are|do|does|did|can|count|tell|find out)\b", re.I)


def instruction_form(instr: str) -> str:
    """Deterministic surface form of a task instruction (no labels): 'question' or 'imperative'."""
    s = instr.strip()
    return "question" if s.endswith("?") or QUESTION.match(s) else "imperative"


def build_cc(ep: dict) -> list[dict]:
    """completion_convention: the final successful supervisor.complete_task call of the episode."""
    ct = [c for c in ep["calls"] if c.get("app") == "supervisor" and c.get("api") == "complete_task" and c["status"] == 200]
    if not ct:
        return []
    c = ct[-1]
    ans = (c.get("args") or {}).get("answer")
    return [{"type": "completion_convention", "app": "supervisor", "api": "complete_task",
             "answer_given": ans is not None, "kind": "query" if ans is not None else "action",
             "answer_preview": short(ans, 60) if ans is not None else None,
             "self_status": (c.get("args") or {}).get("status", "success"),
             "instruction": ep["specs"]["instruction"], "instruction_form": instruction_form(ep["specs"]["instruction"]),
             "anchor": anchor(ep["episode"], c)}]


def pin_shas(e: dict) -> None:
    for k in ("anchor", "fix_anchor", "next_anchor", "src_anchor"):
        if k in e:
            a = e[k]
            calls = m0_calls(a["episode"])
            e[k] = {**a, "sha": call_sha(calls[a["call_idx"]])}


def apps_called(calls):
    return sorted({c.get("app") for c in calls if c.get("app") and c.get("app") not in ("api_docs",)})


def self_check(traj: dict, calls: list) -> dict:
    ct = [c for c in calls if c.get("app") == "supervisor" and c.get("api") == "complete_task" and c["status"] == 200]
    st = (ct[-1].get("args") or {}).get("status") if ct else None
    return {"completed": bool(traj.get("completed")), "complete_task_status": st or ("success" if ct else None),
            "answered": bool(ct and (ct[-1].get("args") or {}).get("answer") is not None),
            "n_steps": traj.get("n_steps"), "max_steps_hit": traj.get("n_steps", 0) >= 50 and not traj.get("completed"),
            "n_4xx": sum(is_4xx(c) for c in calls if c.get("app") != "api_docs"),
            "n_exec_errors": sum(1 for s in traj.get("steps", []) if str(s.get("output", "")).startswith("Execution failed"))}


def build_D(ep: dict, official: dict | None) -> dict:
    calls = ep["calls"]
    sc = self_check(ep["traj"], calls)
    if official is not None:
        status = "official_pass" if official.get("success") else "official_fail"
    else:  # online stream: no GT labels
        status = {"success": "self_reported_success", "fail": "self_reported_fail"}.get(sc["complete_task_status"], "incomplete")
    writes = [c for c in calls if c["method"] in WRITE and c.get("app") not in ("api_docs",) and c.get("api") not in ("login", "logout")]
    w = Counter(f"{c.get('app')}.{c.get('api')}:{c['status']}" for c in writes)
    return {"task_id": ep["task_id"], "episode": ep["episode"], "instruction": ep["specs"]["instruction"],
            "apps": apps_called(calls), "status": status, "self_check_signals": sc,
            "write_ops_summary": dict(w), "anchors": [anchor(ep["episode"], c) for c in writes][:30]}


def build_E(ep: dict) -> list[dict]:
    E = []
    epn, calls = ep["episode"], [c for c in ep["calls"] if c.get("app") and c.get("api")]
    sup = ep["specs"]["supervisor"]
    real = [c for c in calls if c["app"] != "api_docs"]
    # precondition: 4xx then later 200 on same endpoint
    for i, c in enumerate(real):
        if not is_4xx(c):
            continue
        for j in range(i + 1, len(real)):
            c2 = real[j]
            if (c2["app"], c2["api"]) == (c["app"], c["api"]) and c2["status"] == 200:
                between = [f"{x['app']}.{x['api']}" for x in real[i + 1:j]][:6]
                E.append({"type": "precondition", "app": c["app"], "api": c["api"], "error_sig": error_sig(c),
                          "error_message": str(c["response_body"].get("message") if isinstance(c["response_body"], dict) else c["response_body"])[:200],
                          "fix_diff": arg_diff(c.get("args"), c2.get("args")), "between": between,
                          "anchor": anchor(epn, c), "fix_anchor": anchor(epn, c2)})
                break
    # auth_convention: successful login arg shape
    for c in real:
        if c["api"] == "login" and c["status"] == 200:
            shape = {}
            for k, v in (c.get("args") or {}).items():
                if v == sup.get("email"):
                    shape[k] = "<supervisor.email>"
                elif v == sup.get("phone_number"):
                    shape[k] = "<supervisor.phone_number>"
                else:
                    src = None
                    for p in reversed([x for x in real if x["idx"] < c["idx"] and x["status"] == 200]):
                        if any(val == v for _, val in leaves(p["response_body"])):
                            src = f"{p['app']}.{p['api']}"
                            break
                    shape[k] = f"<from {src}>" if src else "<literal>"
            E.append({"type": "auth_convention", "app": c["app"], "api": "login", "arg_shape": shape, "anchor": anchor(epn, c)})
    # pagination
    for i, c in enumerate(real):
        if c["status"] != 200 or not isinstance(c["response_body"], list):
            continue
        lim = (c.get("args") or {}).get("page_limit", page_limit_default(c["app"], c["api"]))
        if lim is None or len(c["response_body"]) != lim:
            continue
        pi = (c.get("args") or {}).get("page_index", 0)
        nxt = next((x for x in real[i + 1:] if (x["app"], x["api"]) == (c["app"], c["api"])
                    and (x.get("args") or {}).get("page_index", 0) > pi), None)
        if nxt is not None:
            E.append({"type": "pagination", "app": c["app"], "api": c["api"], "page_limit": lim,
                      "default_page_limit": page_limit_default(c["app"], c["api"]),
                      "anchor": anchor(epn, c), "next_anchor": anchor(epn, nxt)})
    # handle_flow: literal value propagation
    seen = set()
    for i, c in enumerate(real):
        for k, v in (c.get("args") or {}).items():
            fk = flow_key(v)
            if k in SKIP_FLOW_ARGS or fk is None:
                continue
            for p in reversed(real[:i]):
                if p["status"] != 200:
                    continue
                hit = next((path for path, val in leaves(p["response_body"]) if flow_key(val) == fk), None)
                if hit is not None:
                    key = (p["app"], p["api"], hit, c["app"], c["api"], k)
                    if key not in seen:
                        seen.add(key)
                        E.append({"type": "handle_flow", "app": c["app"], "api": c["api"], "arg": k,
                                  "src_app": p["app"], "src_api": p["api"], "src_field": hit,
                                  "anchor": anchor(epn, c), "src_anchor": anchor(epn, p)})
                    break
    # consequence: write call -> tables changed in the same step for that app
    by_step = {}
    for d in ep["db_diffs"]:
        by_step.setdefault((d["step"], d["app"]), []).append(d)
    for c in real:
        if c["method"] not in WRITE or c["status"] != 200 or c["api"] in ("login", "logout"):
            continue
        tabs = Counter()
        for d in by_step.get((c["step"], c["app"]), []):
            for l in d["added"]:
                m = SQL_TABLE.match(l)
                if m:
                    tabs[f"{m.group(1).split()[0]} {m.group(2)}"] += 1
        same_step_writes = sum(1 for x in real if x["step"] == c["step"] and x["app"] == c["app"] and x["method"] in WRITE and x["status"] == 200)
        E.append({"type": "consequence", "app": c["app"], "api": c["api"], "tables": dict(tabs),
                  "exact": same_step_writes == 1, "anchor": anchor(epn, c)})
    for e in E:
        e["source_status"] = None  # filled by caller from D
    return E


def build(exp: str, task_ids: list[str], eval_individual: dict | None, out_name: str, v2: bool = False) -> dict:
    INDEX.mkdir(parents=True, exist_ok=True)
    D, E = [], []
    for tid in task_ids:
        ep = load_episode(exp, tid)
        if ep is None:
            continue
        d = build_D(ep, (eval_individual or {}).get(tid) if eval_individual is not None else None)
        D.append(d)
        for e in build_E(ep) + (build_cc(ep) if v2 else []):
            e["source_status"] = d["status"]
            if v2:
                pin_shas(e)
            E.append(e)
    for i, e in enumerate(E):
        e["id"] = f"{out_name}:E{i}"
    (INDEX / f"D_{out_name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in D))
    (INDEX / f"E_{out_name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in E))
    stats = {"episodes": len(D), "edges": dict(Counter(e["type"] for e in E)), "status": dict(Counter(d["status"] for d in D))}
    (INDEX / f"stats_{out_name}.json").write_text(json.dumps(stats, indent=1))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--exp", required=True)
    ap.add_argument("--split", required=True, choices=["train", "dev"])
    ap.add_argument("--eval", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--v2", action="store_true", help="add completion_convention edges + anchor content hashes")
    a = ap.parse_args()
    ids = [l.strip() for l in (DATA / "datasets" / f"{a.split}.txt").read_text().splitlines() if l.strip()]
    ev = json.loads(Path(a.eval).read_text())["individual"] if a.eval else None
    print(json.dumps(build(a.exp, ids, ev, a.out, v2=a.v2), indent=1))


if __name__ == "__main__":
    main()
