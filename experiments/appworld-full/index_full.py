"""Layer 1: lossless M0 + native deterministic execution index E (Stage 1 v2 index, two bugs fixed).

Fix 1 (handle_flow small-int false matches): an integer literal with |v| < SMALL_INT is only treated as a propagated
handle when BOTH the consuming argument name and the producing response field name are id-like
(`id`, `*_id`, `*_ids`). So `quantity=1` can never be traced to `[].delivery_days == 1`, while `product_id=12 <- [].id`
still is. Strings (len >= 4) and integers with |v| >= SMALL_INT behave exactly as in Stage 1.
Fix 2 (M0 idx gap): m0_full.M0RecorderFull records crashed requests; in addition every anchor here is resolved by idx
lookup (not list position), so older episodes that still have a gap resolve correctly.

D (templated diary) and all other E edge types are Stage 1 `index.build_D` / `index.build_E` / `index.build_cc` output.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fenv  # noqa: E402

fenv.setup()
import index as ix  # noqa: E402

SMALL_INT = 100
ANCHOR_KEYS = ("anchor", "fix_anchor", "next_anchor", "src_anchor")


def is_id_key(k: str) -> bool:
    k = str(k).split(".")[-1].replace("[]", "").lower()
    return k == "id" or k.endswith("_id") or k.endswith("_ids")


def flow_match(arg_key: str, v, src_path: str, val) -> bool:
    fk = ix.flow_key(v)
    if fk is None or ix.flow_key(val) != fk:
        return False
    if fk[0] == "i" and abs(v) < SMALL_INT:
        return is_id_key(arg_key) and is_id_key(src_path)
    return True


def find_source(arg_key: str, v, earlier: list[dict]):
    """Latest earlier successful call whose response contains a leaf matching (arg_key, v). -> (call, path) | None."""
    if arg_key in ix.SKIP_FLOW_ARGS or ix.flow_key(v) is None:
        return None
    for p in reversed(earlier):
        if p.get("status") != 200:
            continue
        for path, val in ix.leaves(p["response_body"]):
            if flow_match(arg_key, v, path, val):
                return p, path
    return None


def handle_flow_edges(ep: dict) -> list[dict]:
    epn = ep["episode"]
    real = [c for c in ep["calls"] if c.get("app") and c.get("api") and c["app"] != "api_docs"]
    E, seen = [], set()
    for i, c in enumerate(real):
        for k, v in (c.get("args") or {}).items():
            hit = find_source(k, v, real[:i])
            if hit is None:
                continue
            p, path = hit
            key = (p["app"], p["api"], path, c["app"], c["api"], k)
            if key in seen:
                continue
            seen.add(key)
            E.append({"type": "handle_flow", "app": c["app"], "api": c["api"], "arg": k, "src_app": p["app"],
                      "src_api": p["api"], "src_field": path, "anchor": ix.anchor(epn, c), "src_anchor": ix.anchor(epn, p)})
    return E


@lru_cache(maxsize=8192)
def m0_by_idx(episode: str) -> dict:
    return {c["idx"]: c for c in ix.m0_calls(episode)}


def resolve(a: dict):
    """Anchor -> raw M0 call (idx lookup) or (None, reason)."""
    c = m0_by_idx(a["episode"]).get(a.get("call_idx"))
    if c is None:
        return None, "anchor_missing"
    if a.get("step") is not None and c["step"] != a["step"]:
        return None, "anchor_step_mismatch"
    if a.get("sha") and ix.call_sha(c) != a["sha"]:
        return None, "anchor_hash_drift"
    return c, None


def full_anchor(episode: str, call_idx: int) -> dict | None:
    c = m0_by_idx(episode).get(call_idx)
    return None if c is None else {"episode": episode, "step": c["step"], "call_idx": c["idx"], "sha": ix.call_sha(c)}


def pin(e: dict) -> bool:
    for k in ANCHOR_KEYS:
        if k in e:
            fa = full_anchor(e[k]["episode"], e[k]["call_idx"])
            if fa is None:
                return False
            e[k] = fa
    return True


def build_E_full(ep: dict) -> list[dict]:
    return [e for e in ix.build_E(ep) if e["type"] != "handle_flow"] + handle_flow_edges(ep) + ix.build_cc(ep)


def load_episode(exp: str, tid: str) -> dict | None:
    """M0 + specs.json (task inputs only; never ground_truth/)."""
    td = ix.task_dir(f"{exp}/{tid}")
    tp = td / "m0" / "trajectory.json"
    if not tp.exists():
        return None
    dd = td / "m0" / "db_diffs.jsonl"
    return {"episode": f"{exp}/{tid}", "task_id": tid, "traj": json.loads(tp.read_text()),
            "calls": list(ix.m0_calls(f"{exp}/{tid}")),
            "db_diffs": [json.loads(l) for l in dd.read_text().splitlines()] if dd.exists() else [],
            "specs": json.loads((ix.DATA / "tasks" / tid / "specs.json").read_text())}


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in rows))


def build(exp: str, tids: list[str], eval_individual: dict | None, out: str) -> dict:
    """D/E for episodes; status = official label only when eval_individual is given (train), else self-reported."""
    D, E, dropped, gaps = [], [], 0, 0
    for t in tids:
        ep = load_episode(exp, t)
        if ep is None:
            continue
        gaps += any(c["idx"] != i for i, c in enumerate(ep["calls"]))
        d = ix.build_D(ep, (eval_individual or {}).get(t) if eval_individual is not None else None)
        D.append(d)
        for e in build_E_full(ep):
            e["source_status"] = d["status"]
            if not pin(e):
                dropped += 1
                continue
            E.append(e)
    for i, e in enumerate(E):
        e["id"] = f"{out}:E{i}"
    write_jsonl(fenv.INDEXF / f"D_{out}.jsonl", D)
    write_jsonl(fenv.INDEXF / f"E_{out}.jsonl", E)
    st = {"episodes": len(D), "edges": dict(Counter(e["type"] for e in E)), "status": dict(Counter(d["status"] for d in D)),
          "m0_gap_episodes": gaps, "edges_dropped_unresolvable_anchor": dropped}
    (fenv.INDEXF / f"stats_{out}.json").write_text(json.dumps(st, indent=1))
    return st


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-train"])
    a = ap.parse_args()
    ids = fenv.task_ids("train")
    ev = json.loads((ix.RUN / "results" / "s1_nomem_train.eval.json").read_text())["individual"]
    print(json.dumps(build("s1_nomem_train", ids, ev, "train_full"), indent=1))
