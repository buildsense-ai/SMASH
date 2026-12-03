"""Stage 1b, Step 3: $0 offline source-verification withholding stress test (no LLM, no AppWorld).

Takes the verified train E edge set (E_train_v2.jsonl), injects controlled source drift into an in-memory overlay of
M0 / API docs (the real M0 files and docs are never modified) and runs PledgeMem's deterministic verify():
  (i)   anchor drift:  revoked episode log | truncated log (anchor idx gone) | anchored call content hash drift |
                       anchor step shift | secondary anchor (fix/next/src) hash drift
  (ii)  schema drift:  endpoint deprecated (removed from docs) | referenced/used arg renamed | new required arg added
  (iii) controls:      for every perturbed edge, a matched healthy edge of the same type from another episode and another
                       endpoint, verified inside the SAME perturbed world (cross-contamination check)
Metrics: drifted-edge withholding rate (target 100%), healthy-edge false-drop rate (target 0%), for v2 and v1 verify.

  python -I stress_verify.py   -> reports/stage1b_stress_test.json
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import index as ix  # noqa: E402
import memory  # noqa: E402

PER_TYPE = 40  # perturbed edges sampled per edge type (deterministic, by sha256 of edge id)
ANCHORS = ("anchor", "fix_anchor", "next_anchor", "src_anchor")
_real_calls, _real_docs = ix.m0_calls, ix.api_docs


@contextmanager
def world(calls_overlay: dict | None = None, docs_overlay: dict | None = None):
    co, do = calls_overlay or {}, docs_overlay or {}
    ix.m0_calls = lambda ep: co[ep] if ep in co else _real_calls(ep)
    ix.api_docs = lambda app: do[app] if app in do else _real_docs(app)
    try:
        yield
    finally:
        ix.m0_calls, ix.api_docs = _real_calls, _real_docs


def endpoint_of(e, k):
    if k == "src_anchor":
        return e["src_app"], e["src_api"]
    return e["app"], e["api"]


def refs_of(e):
    if e["type"] == "precondition":
        fd = e["fix_diff"]
        return set(fd["added"]) | set(fd["removed"]) | set(fd["changed"])
    if e["type"] == "auth_convention":
        return set(e["arg_shape"])
    if e["type"] == "pagination":
        return {"page_index"}
    if e["type"] == "handle_flow":
        return {e["arg"]}
    if e["type"] == "completion_convention":
        return {"answer"}
    return set()


def perturbations(e):
    """Yield (class, name, calls_overlay, docs_overlay) for one edge."""
    a = e["anchor"]
    ep = a["episode"]
    calls = list(_real_calls(ep))
    yield "i_anchor", "revoked_episode_log", {ep: ()}, {}
    yield "i_anchor", "truncated_log_anchor_gone", {ep: tuple(calls[: a["call_idx"]])}, {}
    c = copy.deepcopy(calls[a["call_idx"]])
    c["response_body"] = {"_drift": c["response_body"]} if not isinstance(c["response_body"], dict) else {**c["response_body"], "_drift": 1}
    yield "i_anchor", "anchor_content_hash_drift", {ep: tuple(calls[: a["call_idx"]] + [c] + calls[a["call_idx"] + 1:])}, {}
    c = copy.deepcopy(calls[a["call_idx"]])
    c["step"] += 1
    yield "i_anchor", "anchor_step_shift", {ep: tuple(calls[: a["call_idx"]] + [c] + calls[a["call_idx"] + 1:])}, {}
    for k in ANCHORS[1:]:
        if k in e:
            b = e[k]
            bc = list(_real_calls(b["episode"]))
            c = copy.deepcopy(bc[b["call_idx"]])
            c["args"] = {**(c.get("args") or {}), **{kk: "<drifted>" for kk in list(c.get("args") or {})[:1]}} if c.get("args") else {"_drift": 1}
            yield "i_anchor", f"{k}_content_hash_drift", {b["episode"]: tuple(bc[: b["call_idx"]] + [c] + bc[b["call_idx"] + 1:])}, {}
    app, api = e["app"], e["api"]
    docs = _real_docs(app)
    yield "ii_schema", "endpoint_deprecated", {}, {app: {k: v for k, v in docs.items() if k != api}}
    used = sorted((refs_of(e) | set(calls[a["call_idx"]].get("args") or {})) & {p["name"] for p in docs[api]["parameters"]})
    if used:
        ren = used[0]
        d2 = copy.deepcopy(docs)
        for p in d2[api]["parameters"]:
            if p["name"] == ren:
                p["name"] = ren + "_v2"
        yield "ii_schema", "arg_renamed", {}, {app: d2}
    d3 = copy.deepcopy(docs)
    d3[api]["parameters"].append({"name": "client_request_id", "type": "string", "required": True, "default": None, "constraints": []})
    yield "ii_schema", "new_required_arg", {}, {app: d3}


def touched(e):
    eps = {e[k]["episode"] for k in ANCHORS if k in e}
    eps_ = {endpoint_of(e, k) for k in ANCHORS if k in e}
    return eps, eps_


def main():
    arm = memory.PledgeMemV2Arm("dev", 0, "train-only")
    v1arm = memory.PledgeMemArm("dev", 0)  # pure v1 instance (no v2 overrides)
    E = memory.load_jsonl(ix.INDEX / "E_train_v2.jsonl")
    # 0) clean world: every train edge must verify (no healthy edge is dropped without drift)
    clean_fail = Counter()
    for e in E:
        r, why = arm.verify(e)
        if r is None:
            clean_fail[f"{e['type']}:{why}"] += 1
    healthy = [e for e in E if arm.verify(e)[0] is not None]
    v1_clean_fail = Counter(f"{e['type']}:{v1arm.verify(e)[1]}" for e in E
                            if e["type"] != "completion_convention" and v1arm.verify(e)[0] is None)
    by_type = defaultdict(list)
    for e in healthy:
        by_type[e["type"]].append(e)
    key = lambda e: hashlib.sha256(e["id"].encode()).hexdigest()  # noqa: E731
    res = {"v2": defaultdict(Counter), "v1": defaultdict(Counter)}
    reasons = Counter()
    ctrl = {"v2": Counter(), "v1": Counter()}
    ctrl_drops = []
    for typ, es in sorted(by_type.items()):
        es = sorted(es, key=key)
        sample = es[:PER_TYPE]
        for e in sample:
            eps, eps_ = touched(e)
            # matched control: same type, disjoint episodes and endpoints, next in the deterministic order
            control = next((x for x in es[PER_TYPE:] + es if x["id"] != e["id"]
                            and not (touched(x)[0] & eps) and not (touched(x)[1] & eps_)), None)
            for cls, name, co, do in perturbations(e):
                with world(co, do):
                    for ver, fn in (("v2", arm.verify), ("v1", v1arm.verify)):
                        r, why = fn(e)
                        cell = res[ver][f"{cls}/{name}"]
                        cell["n"] += 1
                        cell["withheld"] += r is None
                        res[ver][f"type:{typ}"]["n"] += 1
                        res[ver][f"type:{typ}"]["withheld"] += r is None
                        if ver == "v2" and r is None:
                            reasons[f"{name} -> {why}"] += 1
                        if control is not None:
                            rc, whyc = fn(control)
                            ctrl[ver]["n"] += 1
                            ctrl[ver]["dropped"] += rc is None
                            if rc is None and ver == "v2":
                                ctrl_drops.append({"edge": e["id"], "control": control["id"], "perturbation": name, "why": whyc})

    def summ(ver):
        d = res[ver]
        drift = [v for k, v in d.items() if not k.startswith("type:")]
        n, w = sum(v["n"] for v in drift), sum(v["withheld"] for v in drift)
        by_cls = defaultdict(Counter)
        for k, v in d.items():
            if not k.startswith("type:"):
                by_cls[k.split("/")[0]]["n"] += v["n"]
                by_cls[k.split("/")[0]]["withheld"] += v["withheld"]
        rate = lambda c, k="withheld": round(c[k] / max(1, c["n"]), 4)  # noqa: E731
        return {"drifted_edge_withholding_rate": round(w / max(1, n), 4), "n_drifted_cases": n, "n_withheld": w,
                "by_class": {k: {**v, "rate": rate(v)} for k, v in sorted(by_cls.items())},
                "by_perturbation": {k: {**v, "rate": rate(v)} for k, v in sorted(d.items()) if not k.startswith("type:")},
                "by_edge_type": {k[5:]: {**v, "rate": rate(v)} for k, v in sorted(d.items()) if k.startswith("type:")},
                "healthy_control_false_drop_rate": rate(ctrl[ver], "dropped"), "n_control_checks": ctrl[ver]["n"],
                "n_control_dropped": ctrl[ver]["dropped"]}

    out = {"edge_set": "E_train_v2.jsonl", "n_edges": len(E), "edge_types": dict(Counter(e["type"] for e in E)),
           "clean_world": {"n_edges": len(E), "n_verified": len(healthy), "false_drop_rate": round(1 - len(healthy) / len(E), 4),
                           "failures": dict(clean_fail), "v1_verify_failures_same_edges": dict(v1_clean_fail),
                           "note": "edges withheld with no drift injected; excluded from the healthy pool"},
           "sampled_per_type": PER_TYPE, "v2": summ("v2"), "v1_verify_same_cases": summ("v1"),
           "v2_withheld_reasons": dict(reasons.most_common()), "v2_control_drops": ctrl_drops[:20], "llm_usd": 0.0}
    p = HERE / "reports" / "stage1b_stress_test.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_edges", "clean_world")}, indent=1))
    for ver in ("v2", "v1_verify_same_cases"):
        s = out[ver]
        print(ver, json.dumps({k: s[k] for k in ("drifted_edge_withholding_rate", "n_drifted_cases", "healthy_control_false_drop_rate", "n_control_checks")}),
              json.dumps({k: v["rate"] for k, v in s["by_perturbation"].items()}))


if __name__ == "__main__":
    main()
