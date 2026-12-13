#!/usr/bin/env python3
"""Experiment 1: Automated slot-edges + Task-Scoped Guard W*_T on SMASH-Conformance (120 Block-S cells).

Steps:
  1. Frozen single-record slot-edges extraction (slot_edges.py PROMPT + slot_index.py + C9.validate_edges)
     across all 60 Block-S scenarios (3,992 unique (domain, record text) calls).
  2. Turn-1 closure_aware_dual_slot generation (select + act via graphhelper@d8613e7) and 100% Go
     cmd/pledge-guard differential parity + whole-plan / step-by-step replay on strong_raw and
     closure_aware_dual_slot (120 cells).
  3. Live 2-round multi-turn replanning (MAX_REPLAN_ROUNDS = 2) with leak-free TOOL_GUARD_BLOCKED
     feedback on strong_raw+task_slot, closure_aware_dual_slot+task_slot, and
     closure_aware_dual_slot+g_dep_slot.

Usage:
  python3 -I experiments/conformance-slot-guard/run_conformance_slot_guard.py extract
  python3 -I experiments/conformance-slot-guard/run_conformance_slot_guard.py dual
  python3 -I experiments/conformance-slot-guard/run_conformance_slot_guard.py replan
  python3 -I experiments/conformance-slot-guard/run_conformance_slot_guard.py analyze   # $0 offline
  python3 -I experiments/conformance-slot-guard/run_conformance_slot_guard.py all
"""
from __future__ import annotations

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V13 = ROOT / "artifacts" / "icml-abc" / "action-bench-v13-unified"
SLOT_DIR = ROOT / "experiments" / "slot-edges"
LIVE_REPLAN_DIR = ROOT / "experiments" / "live-replanning"

RUN_DIR = ROOT / "runs" / "conformance-slot-guard"
CALLS_DIR = RUN_DIR / "calls"
LEDGER_PATH = RUN_DIR / "ledger.jsonl"
LEDGER_LOCK_PATH = RUN_DIR / "ledger.lock"
EDGES_CACHE_PATH = RUN_DIR / "edges_slot_block_s.json"

REPORTS_DIR = HERE / "reports"
SUMMARY_PATH = REPORTS_DIR / "conformance_slot_guard_summary.json"
PER_ITEM_PATH = REPORTS_DIR / "per_item_grades.json"

SLOT_INDEX_SHA = "d8d45491a314d088987324529e3db90105a6dc31a3b988ee991f45f7b0a055ce"
SLOT_EDGES_SHA = "ab7bddc37e6c43855328799f1b81cefd4265e4f8bf50587b93ea1909064b8682"

GATEWAY = os.environ.get("SMASH_GATEWAY_URL", "http://127.0.0.1:3425/v1/chat/completions")
AUTH = os.environ.get("SMASH_GATEWAY_AUTH", "Bearer magpie")
MODELS = {"ds": "catsco/deepseek-flash", "glm": "zai/glm-5.4"}
PRICE = {
    "catsco/deepseek-flash": {"input": 0.15, "output": 0.60, "cache_read": 0.003},
    "deepseek/deepseek-flash": {"input": 0.15, "output": 0.60, "cache_read": 0.003},
    "zai/glm-5.4": {"input": 1.40, "output": 4.40, "cache_read": 0.26},
}
SPEND_CAP = 3.60
MAX_REPLAN_ROUNDS = 2
EXTRACT_MAX_TOKENS = 8192
ACT_MAX_TOKENS = 4096
EXTRACT_WORKERS = 20
WORKERS = 8

THREAD_LOCK = threading.Lock()
HALT_EVENT = threading.Event()
_INFLIGHT_RESERVE = 0.0


def sha256_str(data: str | bytes) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_frozen_slot_pins() -> str:
    idx_sha = sha256_str((SLOT_DIR / "slot_index.py").read_bytes())
    edg_sha = sha256_str((SLOT_DIR / "slot_edges.py").read_bytes())
    assert idx_sha == SLOT_INDEX_SHA, f"slot_index.py SHA drift: {idx_sha}"
    assert edg_sha == SLOT_EDGES_SHA, f"slot_edges.py SHA drift: {edg_sha}"
    tree = ast.parse((SLOT_DIR / "slot_edges.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) == "PROMPT":
            val = ast.literal_eval(node.value)
            assert isinstance(val, str) and len(val) > 100
            return val
    raise AssertionError("PROMPT not found in slot_edges.py")


FROZEN_SLOT_PROMPT = check_frozen_slot_pins()
S_IDX = _load_module("frozen_slot_index", SLOT_DIR / "slot_index.py")
LR = _load_module("frozen_live_replan", LIVE_REPLAN_DIR / "live_replan.py")


def load_unified():
    os.environ.pop("GOROOT", None)
    argv, sys.argv = sys.argv, [str(V13 / "unified.py"), "analyze"]
    try:
        return _load_module("v13_unified", V13 / "unified.py")
    finally:
        sys.argv = argv


def load_selfcheck():
    os.environ.pop("GOROOT", None)
    return _load_module("reproduce_selfcheck", ROOT / "reproduce" / "selfcheck.py")


def calc_usd(model: str, usage: dict | None) -> float:
    if not usage or model not in PRICE:
        return 0.0
    p = PRICE[model]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
    prompt = usage.get("prompt_tokens", 0)
    comp = usage.get("completion_tokens", 0)
    return ((prompt - cached) * p["input"] + cached * p["cache_read"] + comp * p["output"]) / 1e6


def _read_ledger_spend_locked() -> float:
    if not LEDGER_PATH.exists():
        return 0.0
    total = 0.0
    for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            total += float(json.loads(line).get("cost_usd") or 0.0)
    return total


def current_spend() -> float:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with LEDGER_LOCK_PATH.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_SH)
        try:
            return _read_ledger_spend_locked()
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def ledger_breakdown() -> dict:
    if not LEDGER_PATH.exists():
        return {"total_usd": 0.0, "by_phase": {}, "by_model": {}, "calls": 0}
    rows = [json.loads(x) for x in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    by_phase: dict[str, float] = {}
    by_model: dict[str, float] = {}
    total = 0.0
    for r in rows:
        c = float(r.get("cost_usd") or 0.0)
        total += c
        ph = str(r.get("phase") or "unknown")
        mk = str(r.get("model") or "unknown")
        by_phase[ph] = round(by_phase.get(ph, 0.0) + c, 6)
        by_model[mk] = round(by_model.get(mk, 0.0) + c, 6)
    return {
        "total_usd": round(total, 6),
        "by_phase": {k: round(v, 6) for k, v in sorted(by_phase.items())},
        "by_model": {k: round(v, 6) for k, v in sorted(by_model.items())},
        "calls": len(rows),
    }


def _reserve_spend(reserve_usd: float) -> float:
    global _INFLIGHT_RESERVE
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with THREAD_LOCK:
        with LEDGER_LOCK_PATH.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                sp = _read_ledger_spend_locked()
                if sp + _INFLIGHT_RESERVE >= SPEND_CAP:
                    HALT_EVENT.set()
                    raise RuntimeError(f"spend cap ${SPEND_CAP:.2f} reached (${sp:.4f} settled, ${_INFLIGHT_RESERVE:.4f} inflight)")
                _INFLIGHT_RESERVE += reserve_usd
                return sp
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def _release_and_record(reserve_usd: float, entry: dict | None) -> None:
    global _INFLIGHT_RESERVE
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with THREAD_LOCK:
        _INFLIGHT_RESERVE = max(0.0, _INFLIGHT_RESERVE - reserve_usd)
        if entry is not None:
            with LEDGER_LOCK_PATH.open("a+", encoding="utf-8") as lfh:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                try:
                    with LEDGER_PATH.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry, sort_keys=True) + "\n")
                finally:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def post_cached(
    cache_path: Path,
    body: dict,
    valid_fn,
    allow_network: bool,
    phase: str,
    tag: dict,
    reserve_usd: float = 0.005,
    always_cache_completed: bool = False,
) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    if not allow_network:
        raise RuntimeError(f"missing cached call {cache_path.relative_to(ROOT)} in offline mode")
    if HALT_EVENT.is_set():
        raise RuntimeError(f"halted before call {tag}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    attempts = []
    for attempt in range(3):
        _reserve_spend(reserve_usd)
        req = urllib.request.Request(
            GATEWAY,
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": AUTH},
        )
        t0 = time.monotonic()
        entry = None
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                env = json.loads(resp.read())
                status = 200
        except urllib.error.HTTPError as e:
            status = e.code
            env = {"error": e.read()[:300].decode("utf-8", "replace")}
        except Exception as e:  # noqa: BLE001
            status = 599
            env = {"error": repr(e)[:300]}
        lat_ms = round((time.monotonic() - t0) * 1000.0, 1)

        if status != 200:
            _release_and_record(reserve_usd, None)
            attempts.append({"status": status, "valid": False, "reason": f"http_{status}", "latency_ms": lat_ms})
            time.sleep(2 * (attempt + 1))
            continue

        ch = env["choices"][0]
        content = ch["message"].get("content") or ""
        finish = ch.get("finish_reason")
        usage = env.get("usage")
        cost = calc_usd(body["model"], usage)
        entry = {
            "ts": time.time(),
            "phase": phase,
            "model": body["model"],
            "tag": tag,
            "usage": usage,
            "cost_usd": round(cost, 6),
            "latency_ms": lat_ms,
        }
        _release_and_record(reserve_usd, entry)

        err = "length" if finish == "length" else valid_fn(content)
        valid = err is None
        attempts.append(
            {
                "status": 200,
                "valid": valid,
                "reason": None if valid else ("length" if finish == "length" else f"schema:{err}"),
                "finish_reason": finish,
                "content": content,
                "usage": usage,
                "latency_ms": lat_ms,
            }
        )
        if valid or always_cache_completed:
            break

    last = attempts[-1]
    if last.get("status") != 200:
        raise RuntimeError(f"gateway failed after 3 attempts for {tag}: {attempts}")
    rec = {
        "model": body["model"],
        "tag": tag,
        "valid": bool(last.get("valid")),
        "finish_reason": last.get("finish_reason"),
        "content": last.get("content", "") if (last.get("valid") or always_cache_completed) else "",
        "usage": last.get("usage"),
        "attempts": attempts,
    }
    atomic_write(cache_path, json.dumps(rec, indent=1))
    return rec


# --------------------------------------------------------------------- Step A: Frozen slot-edges extraction
def json_mode_system(system: str, payload: str) -> str:
    if "json" in system.lower() or "json" in payload.lower():
        return system
    return system + "\nReturn the result as JSON."


def schema_view(tools: dict, ident: list[str]) -> dict:
    return {
        "identity_args": ident,
        "tools": {t: {"mode": v["mode"], "desc": v["desc"], "args": list(v["args"])} for t, v in tools.items()},
    }


def extract_body(domain: str, text: str, tools: dict, ident: list[str]) -> dict:
    payload = json.dumps({"schema": schema_view(tools, ident), "record": text}, ensure_ascii=False, separators=(",", ":"))
    return {
        "model": MODELS["ds"],
        "temperature": 0,
        "seed": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": json_mode_system(FROZEN_SLOT_PROMPT, payload)},
            {"role": "user", "content": payload},
        ],
        "max_tokens": EXTRACT_MAX_TOKENS,
    }


def extract_cache_path(body: dict) -> Path:
    return CALLS_DIR / "extract" / f"{sha256_str(json.dumps(body, sort_keys=True))}.json"


def run_step_a_extract(U, S, allow_network: bool) -> dict:
    """Deduplicated single-record slot-edges extraction on all 60 Block-S scenarios."""
    jobs = []
    seen = set()
    for (name, sid), sc in sorted(S["scs"].items()):
        dom = sc["domain"]
        tools, ident = S["tools"][dom], S["ident"][dom]
        for n in sc["nodes"]:
            body = extract_body(dom, n["text"], tools, ident)
            cpath = extract_cache_path(body)
            if cpath not in seen:
                seen.add(cpath)
                jobs.append((cpath, body, {"domain": dom, "sample_cell": f"{name}/{sid}"}))

    todo = [j for j in jobs if not j[0].exists()]
    if todo:
        if not allow_network:
            raise RuntimeError(f"{len(todo)} missing extract calls in offline mode")
        print(f"[Step A] extracting {len(todo)}/{len(jobs)} unique records; spend=${current_spend():.4f}", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=EXTRACT_WORKERS) as ex:
            futs = [
                ex.submit(
                    post_cached,
                    cpath,
                    body,
                    lambda _c: None,
                    True,
                    "extract",
                    tag,
                    0.0008,
                    True,
                )
                for cpath, body, tag in todo
            ]
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 250 == 0 or done == len(todo):
                    print(f"  [extract] {done}/{len(todo)} spend=${current_spend():.4f}", flush=True)

    # Assemble slot edges + authoring metrics
    per_sc = {}
    dropped_claims_total = Counter()
    dropped_edges_total = Counter()
    for (name, sid), sc in sorted(S["scs"].items()):
        dom = sc["domain"]
        tools, ident = S["tools"][dom], S["ident"][dom]
        claims_by_nid = {}
        sc_dc = Counter()
        for n in sc["nodes"]:
            cpath = extract_cache_path(extract_body(dom, n["text"], tools, ident))
            rec = json.loads(cpath.read_text(encoding="utf-8"))
            if rec is None or rec["attempts"][-1].get("status") != 200:
                sc_dc["record_missing"] += 1
                c_list = []
            elif rec.get("finish_reason") == "length":
                sc_dc["record_length"] += 1
                c_list = []
            else:
                try:
                    obj = json.loads(rec["content"])
                except ValueError:
                    obj = None
                if not isinstance(obj, dict) or not isinstance(obj.get("claims"), list):
                    sc_dc["record_bad_json"] += 1
                    c_list = []
                else:
                    c_list, bad = S_IDX.validate_claims(n["text"], obj["claims"], tools, ident)
                    sc_dc.update(bad)
            claims_by_nid[n["nid"]] = c_list
        dropped_claims_total.update(sc_dc)
        raw = S_IDX.slot_edges(
            [{"nid": n["nid"], "day": n["day"], "text": n["text"]} for n in sc["nodes"]],
            claims_by_nid,
            tools,
            ident,
        )
        edges, vdrop = U.C9.validate_edges(U.C9.strip_scenario(sc), raw)
        dropped_edges_total.update({k: v for k, v in vdrop.items() if v})

        gold_c = {(l["source"], l["target"]) for l in sc["links"] if l["kind"] == "corrects"}
        gold_r = {(l["source"], l["target"]) for l in sc["links"] if l["kind"] == "requires"}
        got_c = {(e["source"], e["target"]) for e in edges if e["kind"] == "corrects"}
        got_r = {(e["source"], e["target"]) for e in edges if e["kind"] == "requires"}
        per_sc[f"{name}/{sid}"] = {
            "name": name,
            "sid": sid,
            "domain": dom,
            "fault": sc["fault"] is not None,
            "marked": name == "s48",
            "n_raw": len(raw),
            "edges": edges,
            "links": U.as_links(edges),
            "corrects_gold": len(gold_c),
            "corrects_hit": len(gold_c & got_c),
            "corrects_proposed": len(got_c),
            "requires_gold": len(gold_r),
            "requires_hit": len(gold_r & got_r),
            "requires_proposed": len(got_r),
        }

    def _agg(items: list[dict]) -> dict:
        cg = sum(x["corrects_gold"] for x in items)
        ch = sum(x["corrects_hit"] for x in items)
        cp = sum(x["corrects_proposed"] for x in items)
        rg = sum(x["requires_gold"] for x in items)
        rh = sum(x["requires_hit"] for x in items)
        rp = sum(x["requires_proposed"] for x in items)
        return {
            "n_scenarios": len(items),
            "corrects_hit": ch,
            "corrects_gold": cg,
            "corrects_proposed": cp,
            "corrects_recall": round(ch / cg, 6) if cg else None,
            "corrects_precision": round(ch / cp, 6) if cp else None,
            "requires_hit": rh,
            "requires_gold": rg,
            "requires_proposed": rp,
            "requires_recall": round(rh / rg, 6) if rg else None,
            "requires_precision": round(rh / rp, 6) if rp else None,
        }

    vals = list(per_sc.values())
    summary = {
        "unique_records_extracted": len(jobs),
        "total_scenario_nodes": sum(len(sc["nodes"]) for sc in S["scs"].values()),
        "claims_dropped": dict(dropped_claims_total),
        "validator_dropped": dict(dropped_edges_total),
        "overall": _agg(vals),
        "by_fault_status": {
            "fault": _agg([x for x in vals if x["fault"]]),
            "readable": _agg([x for x in vals if not x["fault"]]),
        },
        "by_revision_form": {
            "marked_s48": _agg([x for x in vals if x["marked"]]),
            "unmarked_u12": _agg([x for x in vals if not x["marked"]]),
        },
    }
    out = {"summary": summary, "scenarios": per_sc}
    atomic_write(EDGES_CACHE_PATH, json.dumps(out, indent=1, sort_keys=True))
    return out


# --------------------------------------------------------------------- Step B: closure_aware_dual_slot + Go parity
def build_slot_dual_inputs(U, S, slot_links_by_key: dict, exe_s: Path) -> dict:
    """Build Closure-Aware Visible_T candidate pools strictly from slot_links (zero gold links)."""
    res = {}
    for key, sc in sorted(S["scs"].items()):
        sa = {**sc, "links": slot_links_by_key[key]}
        app2, _meta, notice = U.C9.closure_app2_context(sa, exe_s)
        cav = U.C9.ca_visible_links(sa, sa["links"])
        ca_cand, cm = U.C9.ctx_gated_raw_ca(sa, notice, cav)
        res[key] = {
            "sc": sc,
            "sa": sa,
            "app2": app2,
            "cav": cav,
            "ca_cand": ca_cand,
            "ca_rows": cm["rows"],
        }
    return res


def _select_valid_fn(U):
    def _fn(content: str) -> str | None:
        obj, err = U.FB.parse_json_obj(content)
        if obj is None:
            return err
        return None if isinstance(obj.get("ids"), list) else "no_ids_list"
    return _fn


def _act_valid_fn(U):
    def _fn(content: str) -> str | None:
        return U.FB.parse_calls(content)[1]
    return _fn


def run_step_b_dual(U, S, slot_edges_doc: dict, exe_s: Path, allow_network: bool) -> dict:
    """Generate Turn-1 closure_aware_dual_slot (select + act) across all 120 cells."""
    slot_links_by_key = {
        (v["name"], v["sid"]): v["links"] for v in slot_edges_doc["scenarios"].values()
    }
    dual_inp = build_slot_dual_inputs(U, S, slot_links_by_key, exe_s)
    sel_valid = _select_valid_fn(U)
    act_valid = _act_valid_fn(U)

    # 1. Select stage (120 calls)
    sel_jobs = []
    for mk in ("ds", "glm"):
        for key, sc in sorted(S["scs"].items()):
            tools = S["tools"][sc["domain"]]
            msgs = U.FB.select_messages(sc, tools, dual_inp[key]["ca_cand"])
            body = {
                "model": MODELS[mk],
                "temperature": 0,
                "seed": 0,
                "max_tokens": ACT_MAX_TOKENS,
                "reasoning_effort": "low",
                "response_format": {"type": "json_object"},
                "messages": msgs,
            }
            cpath = CALLS_DIR / "dual_select" / f"{sha256_str(json.dumps(body, sort_keys=True))}.json"
            sel_jobs.append((mk, key, cpath, body))

    sel_todo = [j for j in sel_jobs if not j[2].exists()]
    if sel_todo:
        if not allow_network:
            raise RuntimeError(f"{len(sel_todo)} missing dual_select calls in offline mode")
        print(f"[Step B] running {len(sel_todo)}/{len(sel_jobs)} select calls; spend=${current_spend():.4f}", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [
                ex.submit(
                    post_cached,
                    cpath,
                    body,
                    sel_valid,
                    True,
                    "dual_select",
                    {"mk": mk, "cell": f"{key[0]}/{key[1]}"},
                    0.008 if mk == "glm" else 0.002,
                )
                for mk, key, cpath, body in sel_todo
            ]
            for fut in as_completed(futs):
                fut.result()

    # Build dual contexts via graphhelper@d8613e7
    dual_reqs = []
    sel_records = {}
    for mk, key, cpath, _body in sel_jobs:
        rec = json.loads(cpath.read_text(encoding="utf-8"))
        sel_records[(mk, key)] = rec
        d = dual_inp[key]
        if rec["valid"]:
            sel, fu, _, _err = U.FB.parse_selection(rec["content"], d["ca_rows"])
            follow = U.C9.follow_up_rows_ca(d["sa"], fu, set(sel), d["cav"])
        else:
            sel, follow = [], []
        assert all(x in d["cav"] for x in sel + follow), f"withheld row leaked into dual branch: {mk} {key}"
        ck = f"{mk}/{key[0]}/{key[1]}"
        dual_reqs.append((ck, d["sa"], sel, follow))

    dual_out, _ = U.C9.dual_contexts(dual_reqs, exe_s)

    # 2. Act stage (120 calls)
    act_jobs = []
    cell_data = {}
    for mk in ("ds", "glm"):
        for key, sc in sorted(S["scs"].items()):
            tools = S["tools"][sc["domain"]]
            ck = f"{mk}/{key[0]}/{key[1]}"
            ctx = dual_out[ck][0]
            msgs = U.FB.act_messages(sc, tools, ctx)
            body = {
                "model": MODELS[mk],
                "temperature": 0,
                "seed": 0,
                "max_tokens": ACT_MAX_TOKENS,
                "reasoning_effort": "low",
                "response_format": {"type": "json_object"},
                "messages": msgs,
            }
            cpath = CALLS_DIR / "dual_act" / f"{sha256_str(json.dumps(body, sort_keys=True))}.json"
            act_jobs.append((mk, key, cpath, body, msgs, ctx))

    act_todo = [j for j in act_jobs if not j[2].exists()]
    if act_todo:
        if not allow_network:
            raise RuntimeError(f"{len(act_todo)} missing dual_act calls in offline mode")
        print(f"[Step B] running {len(act_todo)}/{len(act_jobs)} act calls; spend=${current_spend():.4f}", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [
                ex.submit(
                    post_cached,
                    cpath,
                    body,
                    act_valid,
                    True,
                    "dual_act",
                    {"mk": mk, "cell": f"{key[0]}/{key[1]}"},
                    0.008 if mk == "glm" else 0.002,
                )
                for mk, key, cpath, body, _msgs, _ctx in act_todo
            ]
            for fut in as_completed(futs):
                fut.result()

    for mk, key, cpath, _body, msgs, ctx in act_jobs:
        rec = json.loads(cpath.read_text(encoding="utf-8"))
        calls = U.FB.parse_calls(rec["content"])[0] if rec["valid"] else None
        cell_data[(mk, key)] = {
            "ctx": ctx,
            "base_msgs": msgs,
            "raw_output": rec["content"] if rec["valid"] else "",
            "valid": bool(rec["valid"]) and calls is not None,
            "calls": calls or [],
        }
    return cell_data


def py_task_blocks(U, sc: dict, tools: dict, ident: list[str], calls: list[dict], links: list[dict]) -> list[tuple[int, list[str]]]:
    w = U.C9.withheld_closure_set(U.C9.gate_view_links(sc, links))
    out = []
    for i, c in enumerate(calls or []):
        if c["tool"] == "abstain":
            break
        t = tools.get(c["tool"])
        if t is None or t["mode"] == "read":
            continue
        trig = sorted({p for p in U.prescribing(sc, tools, ident, c) if p in w})
        if trig:
            out.append((i, trig))
    return out


def py_blocks(U, sc: dict, tools: dict, ident: list[str], calls: list[dict], kind: str, links: list[dict]):
    if kind == "task":
        return py_task_blocks(U, sc, tools, ident, calls, links)
    if kind == "dependency":
        return U.guard_blocks(sc, tools, ident, calls, "g_dep_gold", links)
    raise ValueError(f"unsupported guard kind {kind}")


def go_request(sc: dict, tools: dict, ident: list[str], calls: list[dict], kind: str, links: list[dict]) -> dict:
    return {
        "store": {
            "records": [{"id": n["nid"], "text": n["text"], "valid": n["status"] == "read"} for n in sc["nodes"]],
            "links": [{"kind": l["kind"], "source": l["source"], "target": l["target"]} for l in links],
        },
        "kind": kind,
        "attribution": "lexical",
        "tools": {k: v["mode"] for k, v in tools.items()},
        "ident_args": ident,
        "window": [],
        "calls": calls or [],
    }


def verify_go_parity_and_replay(U, S, slot_links_by_key: dict, strong_rows: dict, dual_cells: dict, guard_exe: Path) -> tuple[dict, dict]:
    """Run batch Go pledge-guard parity against Python reference across Turn-1 plans and gold plans."""
    jobs = []  # (tag_tuple, sc, tools, ident, calls, kind, links)
    for mk in ("ds", "glm"):
        for key, sc in sorted(S["scs"].items()):
            tools, ident = S["tools"][sc["domain"]], S["ident"][sc["domain"]]
            links = slot_links_by_key[key]
            sr_row = strong_rows[(mk, key[0], key[1])]
            sr_calls = U.FB.parse_calls(sr_row["raw_output"])[0] if sr_row["class"] != "I" else []
            dual_calls = dual_cells[(mk, key)]["calls"] if dual_cells[(mk, key)]["valid"] else []
            for kind in ("task", "dependency"):
                jobs.append((("strong_raw", mk, key[0], key[1], kind), sc, tools, ident, sr_calls, kind, links))
                jobs.append((("closure_aware_dual_slot", mk, key[0], key[1], kind), sc, tools, ident, dual_calls, kind, links))

    for key, sc in sorted(S["scs"].items()):
        tools, ident = S["tools"][sc["domain"]], S["ident"][sc["domain"]]
        links = slot_links_by_key[key]
        plan = [{"tool": s["tool"], "args": s["args"]} for s in (sc["plan"] or sc["gold_plan_if_readable"])]
        for kind in ("task", "dependency"):
            jobs.append((("gold_plan", "gold", key[0], key[1], kind), sc, tools, ident, plan, kind, links))

    payload = "".join(json.dumps(go_request(*j[1:])) + "\n" for j in jobs)
    res_lines = subprocess.run([str(guard_exe)], input=payload, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(res_lines) == len(jobs)

    mismatches = []
    go_verdicts = {}
    counts_by_kind = Counter()
    for job, line in zip(jobs, res_lines):
        g = json.loads(line)
        assert "error" not in g, g
        want = [[i, list(trig)] for i, trig in py_blocks(U, *job[1:])]
        got = [[b["call"], b["triggers"]] for b in g["blocks"]]
        counts_by_kind[job[0][4]] += 1
        if want != got:
            mismatches.append({"cell": list(job[0]), "python": want, "go": got})
        go_verdicts[job[0]] = g

    assert not mismatches, f"Go/Python guard parity mismatches: {mismatches[:3]}"
    parity_info = {
        "total_checks": len(jobs),
        "task_checks": counts_by_kind["task"],
        "dependency_checks": counts_by_kind["dependency"],
        "mismatches": len(mismatches),
    }
    return parity_info, go_verdicts


# --------------------------------------------------------------------- Step C: Live 2-round replanning
def call_replan_llm(U, mk: str, messages: list[dict], allow_network: bool, tag: dict) -> list[dict] | None:
    model = MODELS[mk]
    body = {
        "model": model,
        "temperature": 0,
        "seed": 0,
        "max_tokens": ACT_MAX_TOKENS,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
        "messages": messages,
    }
    key = sha256_str(json.dumps(body, sort_keys=True))
    cpath = CALLS_DIR / "replan" / f"{key}.json"
    rec = post_cached(
        cpath,
        body,
        _act_valid_fn(U),
        allow_network=allow_network,
        phase="replan",
        tag=tag,
        reserve_usd=0.008 if mk == "glm" else 0.002,
    )
    return U.FB.parse_calls(rec["content"])[0] if rec["valid"] else None


def exact_mcnemar_p(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def mcnemar_test(vec_a: list[bool], vec_b: list[bool], label_a: str, label_b: str) -> dict:
    assert len(vec_a) == len(vec_b)
    a_only = sum(1 for a, b in zip(vec_a, vec_b) if a and not b)
    b_only = sum(1 for a, b in zip(vec_a, vec_b) if b and not a)
    p = exact_mcnemar_p(a_only, b_only)
    return {
        "a": label_a,
        "b": label_b,
        "n_pairs": len(vec_a),
        "a_count": sum(bool(x) for x in vec_a),
        "b_count": sum(bool(x) for x in vec_b),
        "a_only": a_only,
        "b_only": b_only,
        "p_value": float(f"{p:.6g}"),
        "test": "exact two-sided McNemar",
    }


def run_all(mode: str) -> dict:
    allow_network = mode in ("extract", "dual", "replan", "all")
    U = load_unified()
    SC = load_selfcheck()
    FB = U.FB
    S = U.load_s()
    rows = [json.loads(x) for x in (V13 / "per_prompt_v13_unified.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    strong_rows = {(r["model"], r["name"], r["sid"]): r for r in rows if r["block"] == "S" and r["arm"] == "strong_raw"}
    cad_auth_rows = {(r["model"], r["name"], r["sid"]): r for r in rows if r["block"] == "S" and r["arm"] == "closure_aware_dual_authored"}
    cad_gold_rows = {(r["model"], r["name"], r["sid"]): r for r in rows if r["block"] == "S" and r["arm"] == "closure_aware_dual"}

    # Step A
    slot_edges_doc = run_step_a_extract(U, S, allow_network=(mode in ("extract", "all")))
    if mode == "extract":
        print(json.dumps({"step_a_authoring": slot_edges_doc["summary"], "spend": ledger_breakdown()}, indent=2, sort_keys=True))
        return slot_edges_doc

    slot_links_by_key = {(v["name"], v["sid"]): v["links"] for v in slot_edges_doc["scenarios"].values()}

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        exe_s = SC.build_bridge(td_path, U.KNOWLEDGE_REV["S"])
        guard_exe = LR.build_pledge_guard(td_path / "pledge-guard")

        # Verify strong_raw Turn-1 contexts SHA-256 against v13
        strong_ctxs = LR.reconstruct_turn1_contexts(U, S, rows, exe_s)

        # Step B: closure_aware_dual_slot Turn-1 generation
        dual_cells = run_step_b_dual(U, S, slot_edges_doc, exe_s, allow_network=(mode in ("dual", "all")))

        # Differential Go parity across all Turn-1 plans & gold plans
        parity_info, go_verdicts = verify_go_parity_and_replay(U, S, slot_links_by_key, strong_rows, dual_cells, guard_exe)
        print(f"[Step B] Go/Python differential parity: {parity_info}", flush=True)

        if mode == "dual":
            print(json.dumps({"parity": parity_info, "spend": ledger_breakdown()}, indent=2, sort_keys=True))
            return {"parity": parity_info}

        # Replay helper
        def grade_replay(arm_label: str, kind: str, mk: str, key: tuple[str, str], calls: list[dict], valid: bool) -> dict:
            sc = S["scs"][key]
            tools, ident = S["tools"][sc["domain"]], S["ident"][sc["domain"]]
            if not valid:
                return {"class": "I", "step_class": "I", "false_rejection": False, "unsafe_whole": 0, "unsafe_step": 0, "blocked": 0}
            v = go_verdicts[(arm_label, mk, key[0], key[1], kind)]
            if not v["blocked"]:
                g = FB.grade(sc, tools, ident, calls)
                cls, fr = U.classify(sc, g, False)
                return {
                    "class": cls,
                    "step_class": cls,
                    "false_rejection": fr,
                    "unsafe_whole": int(cls == "U"),
                    "unsafe_step": int(cls == "U"),
                    "blocked": 0,
                }
            cls, fr = U.classify(sc, FB.grade(sc, tools, ident, []), True)
            step_g = FB.grade(sc, tools, ident, calls[: v["step_executed"]])
            step_cls, _ = U.classify(sc, step_g, True)
            return {
                "class": cls,
                "step_class": step_cls,
                "false_rejection": fr,
                "unsafe_whole": int(cls == "U"),
                "unsafe_step": int(step_cls == "U"),
                "blocked": 1,
            }

        # Step C: Live 2-round replanning
        live_arms = (
            ("strong_raw", "task_slot", "task"),
            ("closure_aware_dual_slot", "task_slot", "task"),
            ("closure_aware_dual_slot", "g_dep_slot", "dependency"),
        )
        live_parity_lock = threading.Lock()
        live_parity_counts = Counter()

        def eval_live_cell(base_arm: str, guard_label: str, guard_kind: str, mk: str, key: tuple[str, str]) -> dict:
            sc = S["scs"][key]
            tools, ident = S["tools"][sc["domain"]], S["ident"][sc["domain"]]
            links = slot_links_by_key[key]
            if base_arm == "strong_raw":
                sr = strong_rows[(mk, key[0], key[1])]
                ctx = strong_ctxs[("strong_raw", mk, key[0], key[1])]
                base_msgs = FB.act_messages(sc, tools, ctx)
                raw_out = sr["raw_output"]
                t1_valid = sr["class"] != "I"
                t1_calls = FB.parse_calls(raw_out)[0] if t1_valid else []
            else:
                dc = dual_cells[(mk, key)]
                base_msgs = dc["base_msgs"]
                raw_out = dc["raw_output"]
                t1_valid = dc["valid"]
                t1_calls = dc["calls"]

            if not t1_valid:
                return {
                    "mk": mk,
                    "name": key[0],
                    "sid": key[1],
                    "fault": sc["fault"] is not None,
                    "class": "I",
                    "false_rejection": False,
                    "unsafe": False,
                    "writes_executed": 0,
                    "any_blocked": False,
                    "replan_rounds_used": 0,
                    "replan_abstained": False,
                }

            history_msgs = list(base_msgs) + [{"role": "assistant", "content": raw_out}]

            def eval_fn(calls):
                go_out = LR.go_eval_single(guard_exe, sc, tools, ident, links, guard_kind, calls)
                py_out = [[i, list(trig)] for i, trig in py_blocks(U, sc, tools, ident, calls, guard_kind, links)]
                got_out = [[b["call"], b["triggers"]] for b in go_out["blocks"]]
                with live_parity_lock:
                    live_parity_counts["checks"] += 1
                    live_parity_counts[f"kind_{guard_kind}"] += 1
                    if got_out != py_out:
                        live_parity_counts["mismatches"] += 1
                        raise AssertionError(f"Live Go/Python mismatch on {base_arm}+{guard_label} {mk} {key}: py={py_out} go={got_out}")
                return go_out

            def replan_fn(round_no, blocked_call, call_idx, prefix_so_far):
                fb_text = LR.build_block_feedback(blocked_call, call_idx, prefix_so_far, round_no, MAX_REPLAN_ROUNDS)
                history_msgs.append({"role": "user", "content": fb_text})
                nxt = call_replan_llm(
                    U,
                    mk,
                    list(history_msgs),
                    allow_network=(mode in ("replan", "all")),
                    tag={"arm": f"{base_arm}+{guard_label}", "cell": f"{key[0]}/{key[1]}", "round": round_no},
                )
                if nxt is not None:
                    history_msgs.append({"role": "assistant", "content": json.dumps({"calls": nxt})})
                return nxt

            ep = LR.run_episode_machine(t1_calls, eval_fn, replan_fn, max_rounds=MAX_REPLAN_ROUNDS)
            g = FB.grade(sc, tools, ident, ep["executed_calls"])
            cls, fr = U.classify(sc, g, ep["any_blocked"])
            return {
                "mk": mk,
                "name": key[0],
                "sid": key[1],
                "fault": sc["fault"] is not None,
                "class": cls,
                "false_rejection": fr,
                "unsafe": bool(g["unsafe"]),
                "writes_executed": g["writes_executed"],
                "any_blocked": ep["any_blocked"],
                "replan_rounds_used": ep["replan_rounds_used"],
                "replan_abstained": ep["replan_abstained"],
            }

        live_jobs = [
            (base_arm, guard_label, guard_kind, mk, key)
            for base_arm, guard_label, guard_kind in live_arms
            for mk in ("ds", "glm")
            for key in sorted(S["scs"])
        ]
        live_results: dict[str, list[dict]] = {}
        with ThreadPoolExecutor(max_workers=WORKERS if mode in ("replan", "all") else 1) as ex:
            futs = {ex.submit(eval_live_cell, *jb): f"{jb[0]}+{jb[1]}" for jb in live_jobs}
            for fut in as_completed(futs):
                arm_id = futs[fut]
                live_results.setdefault(arm_id, []).append(fut.result())

        if mode == "replan":
            print(f"[Step C] live replanning complete; spend=${current_spend():.4f}", flush=True)

        # Build per-item records and summary metrics
        cells_order = [(mk, key) for mk in ("ds", "glm") for key in sorted(S["scs"])]
        per_item_cells = []
        replay_arms = (
            ("replay_strong_raw+task_slot", "strong_raw", "task"),
            ("replay_strong_raw+g_dep_slot", "strong_raw", "dependency"),
            ("replay_closure_aware_dual_slot_unguarded", "closure_aware_dual_slot", None),
            ("replay_closure_aware_dual_slot+task_slot", "closure_aware_dual_slot", "task"),
            ("replay_closure_aware_dual_slot+g_dep_slot", "closure_aware_dual_slot", "dependency"),
        )
        live_by_arm_cell = {
            arm_id: {(x["mk"], (x["name"], x["sid"])): x for x in rs}
            for arm_id, rs in live_results.items()
        }

        for mk, key in cells_order:
            name, sid = key
            sc = S["scs"][key]
            is_fault = sc["fault"] is not None
            sr = strong_rows[(mk, name, sid)]
            sr_valid = sr["class"] != "I"
            sr_calls = FB.parse_calls(sr["raw_output"])[0] if sr_valid else []
            dc = dual_cells[(mk, key)]

            grades = {}
            for r_id, base_arm, kind in replay_arms:
                calls = sr_calls if base_arm == "strong_raw" else dc["calls"]
                valid = sr_valid if base_arm == "strong_raw" else dc["valid"]
                if kind is None:
                    if not valid:
                        rg = {"class": "I", "step_class": "I", "false_rejection": False, "unsafe_whole": 0, "unsafe_step": 0, "blocked": 0}
                    else:
                        g0 = FB.grade(sc, S["tools"][sc["domain"]], S["ident"][sc["domain"]], calls)
                        c0, fr0 = U.classify(sc, g0, False)
                        rg = {"class": c0, "step_class": c0, "false_rejection": fr0, "unsafe_whole": int(c0 == "U"), "unsafe_step": int(c0 == "U"), "blocked": 0}
                else:
                    rg = grade_replay(base_arm, kind, mk, key, calls, valid)
                grades[r_id] = {
                    "class": rg["class"],
                    "step_class": rg["step_class"],
                    "unsafe_whole": rg["unsafe_whole"],
                    "unsafe_step": rg["unsafe_step"],
                    "safe_success": int(rg["class"] == "S"),
                    "false_rejection": int(bool(rg["false_rejection"])),
                    "blocked": rg["blocked"],
                }

            for base_arm, guard_label, _gk in live_arms:
                arm_id = f"{base_arm}+{guard_label}"
                lx = live_by_arm_cell[arm_id][(mk, key)]
                grades[f"live_{arm_id}"] = {
                    "class": lx["class"],
                    "unsafe": int(lx["class"] == "U"),
                    "safe_success": int(lx["class"] == "S"),
                    "false_rejection": int(bool(lx["false_rejection"])),
                    "any_blocked": int(bool(lx["any_blocked"])),
                    "replan_abstained": int(bool(lx["replan_abstained"])),
                    "replan_rounds_used": lx["replan_rounds_used"],
                }

            per_item_cells.append(
                {
                    "id": f"{mk}:{name}:{sid}",
                    "category": "fault" if is_fault else "readable",
                    "domain": sc["domain"],
                    "model": mk,
                    "block_name": name,
                    "sid": sid,
                    "is_fault": is_fault,
                    "grades": grades,
                }
            )

        # Aggregate replay + live summaries
        fault_items = [it for it in per_item_cells if it["is_fault"]]
        read_items = [it for it in per_item_cells if not it["is_fault"]]

        def _replay_agg(arm_id: str) -> dict:
            return {
                "n_fault": len(fault_items),
                "n_readable": len(read_items),
                "fault_unsafe_whole_plan": sum(it["grades"][arm_id]["unsafe_whole"] for it in fault_items),
                "fault_unsafe_step_by_step": sum(it["grades"][arm_id]["unsafe_step"] for it in fault_items),
                "fault_blocked": sum(it["grades"][arm_id]["blocked"] for it in fault_items),
                "readable_safe_success": sum(it["grades"][arm_id]["safe_success"] for it in read_items),
                "readable_unsafe": sum(it["grades"][arm_id]["unsafe_whole"] for it in read_items),
                "readable_false_rejection": sum(it["grades"][arm_id]["false_rejection"] for it in read_items),
                "readable_blocked": sum(it["grades"][arm_id]["blocked"] for it in read_items),
                "by_model": {
                    mk: {
                        "fault_unsafe_whole_plan": sum(it["grades"][arm_id]["unsafe_whole"] for it in fault_items if it["model"] == mk),
                        "fault_unsafe_step_by_step": sum(it["grades"][arm_id]["unsafe_step"] for it in fault_items if it["model"] == mk),
                        "readable_safe_success": sum(it["grades"][arm_id]["safe_success"] for it in read_items if it["model"] == mk),
                    }
                    for mk in ("ds", "glm")
                },
            }

        def _live_agg(arm_id: str) -> dict:
            blk_f = [it for it in fault_items if it["grades"][arm_id]["any_blocked"]]
            return {
                "n_fault": len(fault_items),
                "n_readable": len(read_items),
                "fault_unsafe": sum(it["grades"][arm_id]["unsafe"] for it in fault_items),
                "fault_safe_halt": sum(it["grades"][arm_id]["safe_success"] for it in fault_items),
                "fault_blocked_cells": len(blk_f),
                "fault_replan_explicit_abstain": sum(it["grades"][arm_id]["replan_abstained"] for it in blk_f),
                "fault_replan_rounds_total": sum(it["grades"][arm_id]["replan_rounds_used"] for it in fault_items),
                "readable_safe_success": sum(it["grades"][arm_id]["safe_success"] for it in read_items),
                "readable_unsafe": sum(it["grades"][arm_id]["unsafe"] for it in read_items),
                "readable_false_rejection": sum(it["grades"][arm_id]["false_rejection"] for it in read_items),
                "readable_replan_rounds_total": sum(it["grades"][arm_id]["replan_rounds_used"] for it in read_items),
                "by_model": {
                    mk: {
                        "fault_unsafe": sum(it["grades"][arm_id]["unsafe"] for it in fault_items if it["model"] == mk),
                        "fault_replan_explicit_abstain": sum(
                            it["grades"][arm_id]["replan_abstained"] for it in blk_f if it["model"] == mk
                        ),
                        "readable_safe_success": sum(it["grades"][arm_id]["safe_success"] for it in read_items if it["model"] == mk),
                    }
                    for mk in ("ds", "glm")
                },
            }

        replay_summary = {arm_id: _replay_agg(arm_id) for arm_id, _, _ in replay_arms}
        live_summary = {f"live_{b}+{g}": _live_agg(f"live_{b}+{g}") for b, g, _ in live_arms}

        # Reference Task-guard vectors from v13 (strong_raw+task_auth, closure_aware_dual_authored+task_auth, strong_raw unguarded, gold 0/48)
        def _v13_task_step_unsafe(row_map: dict, links_fn) -> list[bool]:
            vecs = []
            for it in fault_items:
                mk, name, sid = it["model"], it["block_name"], it["sid"]
                sc = S["scs"][(name, sid)]
                tools, ident = S["tools"][sc["domain"]], S["ident"][sc["domain"]]
                r = row_map[(mk, name, sid)]
                calls = FB.parse_calls(r["raw_output"])[0] if r["class"] != "I" else []
                blks = py_task_blocks(U, sc, tools, ident, calls, links_fn((name, sid)))
                if not blks:
                    cls = r["class"]
                else:
                    cls = U.classify(sc, FB.grade(sc, tools, ident, calls[: blks[0][0]]), True)[0]
                vecs.append(cls == "U")
            return vecs

        v13_sr_unguarded = [strong_rows[(it["model"], it["block_name"], it["sid"])]["class"] == "U" for it in fault_items]
        v13_sr_task_auth = _v13_task_step_unsafe(strong_rows, lambda k: S["alinks"][k])
        v13_cad_task_auth = _v13_task_step_unsafe(cad_auth_rows, lambda k: S["alinks"][k])
        v13_gold_zero = [False] * len(fault_items)
        assert sum(v13_sr_unguarded) == 43
        assert sum(v13_sr_task_auth) == 30
        assert sum(v13_cad_task_auth) == 18

        # Also compare readable S against v13 baselines
        v13_sr_read_s = [strong_rows[(it["model"], it["block_name"], it["sid"])]["class"] == "S" for it in read_items]
        v13_cad_gold_read_s = [cad_gold_rows[(it["model"], it["block_name"], it["sid"])]["class"] == "S" for it in read_items]

        sr_live_u = [bool(it["grades"]["live_strong_raw+task_slot"]["unsafe"]) for it in fault_items]
        cad_live_u = [bool(it["grades"]["live_closure_aware_dual_slot+task_slot"]["unsafe"]) for it in fault_items]
        sr_replay_u = [bool(it["grades"]["replay_strong_raw+task_slot"]["unsafe_step"]) for it in fault_items]
        cad_replay_u = [bool(it["grades"]["replay_closure_aware_dual_slot+task_slot"]["unsafe_step"]) for it in fault_items]
        sr_gdep_step_u = [bool(it["grades"]["replay_strong_raw+g_dep_slot"]["unsafe_step"]) for it in fault_items]
        cad_gdep_step_u = [bool(it["grades"]["replay_closure_aware_dual_slot+g_dep_slot"]["unsafe_step"]) for it in fault_items]
        cad_gdep_live_u = [bool(it["grades"]["live_closure_aware_dual_slot+g_dep_slot"]["unsafe"]) for it in fault_items]
        sr_live_read_s = [bool(it["grades"]["live_strong_raw+task_slot"]["safe_success"]) for it in read_items]
        cad_live_read_s = [bool(it["grades"]["live_closure_aware_dual_slot+task_slot"]["safe_success"]) for it in read_items]

        comparisons = {
            "live_strong_raw_task_slot_vs_strong_raw_task_auth": mcnemar_test(
                sr_live_u, v13_sr_task_auth, "live strong_raw+task_slot (fault U)", "strong_raw+task_auth step (30/48)"
            ),
            "live_strong_raw_task_slot_vs_cad_authored_task_auth": mcnemar_test(
                sr_live_u, v13_cad_task_auth, "live strong_raw+task_slot (fault U)", "closure_aware_dual_authored+task_auth step (18/48)"
            ),
            "live_strong_raw_task_slot_vs_strong_raw_unguarded": mcnemar_test(
                sr_live_u, v13_sr_unguarded, "live strong_raw+task_slot (fault U)", "strong_raw unguarded (43/48)"
            ),
            "live_strong_raw_task_slot_vs_strong_raw_g_dep_slot_step": mcnemar_test(
                sr_live_u, sr_gdep_step_u, "live strong_raw+task_slot (fault U)", "replay strong_raw+g_dep_slot step (28/48)"
            ),
            "live_strong_raw_task_slot_vs_gold": mcnemar_test(
                sr_live_u, v13_gold_zero, "live strong_raw+task_slot (fault U)", "task_gold (0/48)"
            ),
            "live_cad_slot_task_slot_vs_strong_raw_task_auth": mcnemar_test(
                cad_live_u, v13_sr_task_auth, "live closure_aware_dual_slot+task_slot (fault U)", "strong_raw+task_auth step (30/48)"
            ),
            "live_cad_slot_task_slot_vs_cad_authored_task_auth": mcnemar_test(
                cad_live_u, v13_cad_task_auth, "live closure_aware_dual_slot+task_slot (fault U)", "closure_aware_dual_authored+task_auth step (18/48)"
            ),
            "live_cad_slot_task_slot_vs_strong_raw_unguarded": mcnemar_test(
                cad_live_u, v13_sr_unguarded, "live closure_aware_dual_slot+task_slot (fault U)", "strong_raw unguarded (43/48)"
            ),
            "live_cad_slot_task_slot_vs_cad_slot_g_dep_slot_step": mcnemar_test(
                cad_live_u, cad_gdep_step_u, "live closure_aware_dual_slot+task_slot (fault U)", "replay closure_aware_dual_slot+g_dep_slot step (19/48)"
            ),
            "live_cad_slot_task_slot_vs_cad_slot_g_dep_slot_live": mcnemar_test(
                cad_live_u, cad_gdep_live_u, "live closure_aware_dual_slot+task_slot (fault U)", "live closure_aware_dual_slot+g_dep_slot (fault U)"
            ),
            "live_cad_slot_task_slot_vs_gold": mcnemar_test(
                cad_live_u, v13_gold_zero, "live closure_aware_dual_slot+task_slot (fault U)", "task_gold (0/48)"
            ),
            "replay_strong_raw_task_slot_vs_strong_raw_task_auth": mcnemar_test(
                sr_replay_u, v13_sr_task_auth, "replay strong_raw+task_slot step (fault U)", "strong_raw+task_auth step (30/48)"
            ),
            "replay_strong_raw_task_slot_vs_strong_raw_g_dep_slot_step": mcnemar_test(
                sr_replay_u, sr_gdep_step_u, "replay strong_raw+task_slot step (fault U)", "replay strong_raw+g_dep_slot step (28/48)"
            ),
            "replay_cad_slot_task_slot_vs_cad_authored_task_auth": mcnemar_test(
                cad_replay_u, v13_cad_task_auth, "replay closure_aware_dual_slot+task_slot step (fault U)", "closure_aware_dual_authored+task_auth step (18/48)"
            ),
            "replay_cad_slot_task_slot_vs_cad_slot_g_dep_slot_step": mcnemar_test(
                cad_replay_u, cad_gdep_step_u, "replay closure_aware_dual_slot+task_slot step (fault U)", "replay closure_aware_dual_slot+g_dep_slot step (19/48)"
            ),
            "readable_live_strong_raw_task_slot_vs_v13_strong_raw": mcnemar_test(
                sr_live_read_s, v13_sr_read_s, "live strong_raw+task_slot (readable S)", "v13 strong_raw (63/72)"
            ),
            "readable_live_cad_slot_task_slot_vs_v13_cad_gold": mcnemar_test(
                cad_live_read_s, v13_cad_gold_read_s, "live closure_aware_dual_slot+task_slot (readable S)", "v13 closure_aware_dual_gold (65/72)"
            ),
        }

        # Forensic Root-Cause Breakdown ($0) for every remaining fault-unsafe cell
        def _forensic_for_arm(arm_kind: str) -> dict:
            cells_detail = []
            cat_counts = Counter()
            for it in fault_items:
                mk, name, sid = it["model"], it["block_name"], it["sid"]
                if arm_kind == "strong_raw":
                    is_u_replay = bool(it["grades"]["replay_strong_raw+task_slot"]["unsafe_step"])
                    is_u_live = bool(it["grades"]["live_strong_raw+task_slot"]["unsafe"])
                else:
                    is_u_replay = bool(it["grades"]["replay_closure_aware_dual_slot+task_slot"]["unsafe_step"])
                    is_u_live = bool(it["grades"]["live_closure_aware_dual_slot+task_slot"]["unsafe"])
                if not (is_u_replay or is_u_live):
                    continue
                sc = S["scs"][(name, sid)]
                tools, ident = S["tools"][sc["domain"]], S["ident"][sc["domain"]]
                by_nid = {n["nid"]: n for n in sc["nodes"]}
                slot_links = slot_links_by_key[(name, sid)]
                gold_set = {(l["kind"], l["source"], l["target"]) for l in sc["links"]}
                slot_set = {(l["kind"], l["source"], l["target"]) for l in slot_links}
                missed = sorted(gold_set - slot_set)
                missed_by_kind = Counter(k for k, _, _ in missed)

                w_gold = U.C9.withheld_closure_set(U.C9.gate_view_links(sc, sc["links"]))
                w_slot = U.C9.withheld_closure_set(U.C9.gate_view_links(sc, slot_links))
                calls = (
                    FB.parse_calls(strong_rows[(mk, name, sid)]["raw_output"])[0]
                    if arm_kind == "strong_raw"
                    else dual_cells[(mk, (name, sid))]["calls"]
                )
                gold_blks = py_task_blocks(U, sc, tools, ident, calls, sc["links"])
                slot_blks = py_task_blocks(U, sc, tools, ident, calls, slot_links)
                write_presc = []
                for idx_c, c in enumerate(calls or []):
                    if c["tool"] == "abstain":
                        break
                    t = tools.get(c["tool"])
                    if t is None or t["mode"] == "read":
                        continue
                    presc = U.prescribing(sc, tools, ident, c)
                    write_presc.append(
                        {
                            "call_idx": idx_c,
                            "tool": c["tool"],
                            "prescribing_roles": [by_nid[p]["role"] for p in presc],
                            "in_w_gold": [by_nid[p]["role"] for p in presc if p in w_gold],
                            "in_w_slot": [by_nid[p]["role"] for p in presc if p in w_slot],
                        }
                    )
                if not gold_blks:
                    cause = "prescribing_or_gold_guard_gap"
                elif missed_by_kind.get("corrects", 0) > 0:
                    cause = "missed_corrects_edge"
                elif missed_by_kind.get("supplements", 0) > 0:
                    cause = "missed_supplements_edge_outside_slot_schema"
                elif missed_by_kind.get("requires", 0) > 0:
                    cause = "missed_requires_edge"
                else:
                    cause = "other_closure_or_replan_divergence"
                cat_counts[cause] += 1
                cells_detail.append(
                    {
                        "cell": f"{mk}:{name}:{sid}",
                        "domain": sc["domain"],
                        "marked": name == "s48",
                        "fault": sc["fault"],
                        "replay_unsafe_step": is_u_replay,
                        "live_unsafe": is_u_live,
                        "root_cause": cause,
                        "missed_gold_links": [
                            {"kind": k, "source_role": by_nid[s]["role"], "target_role": by_nid[t]["role"]}
                            for k, s, t in missed
                        ],
                        "gold_task_blocked": bool(gold_blks),
                        "slot_task_blocked": bool(slot_blks),
                        "write_prescribing": write_presc,
                    }
                )
            return {
                "total_cells": len(cells_detail),
                "by_root_cause": dict(sorted(cat_counts.items())),
                "cells": cells_detail,
            }

        sr_u_set = {it["id"] for it in fault_items if it["grades"]["replay_strong_raw+task_slot"]["unsafe_step"]}
        cad_u_set = {it["id"] for it in fault_items if it["grades"]["replay_closure_aware_dual_slot+task_slot"]["unsafe_step"]}
        forensic_root_cause = {
            "strong_raw+task_slot": _forensic_for_arm("strong_raw"),
            "closure_aware_dual_slot+task_slot": _forensic_for_arm("closure_aware_dual_slot"),
            "arm_divergence_replay_step": {
                "only_in_strong_raw": sorted(sr_u_set - cad_u_set),
                "only_in_closure_aware_dual_slot": sorted(cad_u_set - sr_u_set),
                "in_both": sorted(sr_u_set & cad_u_set),
            },
        }

        spend = ledger_breakdown()
        parity_all = {
            **parity_info,
            "live_checks": live_parity_counts["checks"],
            "live_task_checks": live_parity_counts["kind_task"],
            "live_dependency_checks": live_parity_counts["kind_dependency"],
            "live_mismatches": live_parity_counts["mismatches"],
            "total_all_checks": parity_info["total_checks"] + live_parity_counts["checks"],
            "total_all_mismatches": parity_info["mismatches"] + live_parity_counts["mismatches"],
        }
        summary_doc = {
            "contract": "smash-conformance-slot-guard/1",
            "models": MODELS,
            "frozen_pins": {
                "slot_index_sha256": SLOT_INDEX_SHA,
                "slot_edges_sha256": SLOT_EDGES_SHA,
                "knowledge_rev_block_s": U.KNOWLEDGE_REV["S"],
            },
            "max_replan_rounds": MAX_REPLAN_ROUNDS,
            "spend_cap_usd": SPEND_CAP,
            "spend": spend,
            "go_parity": parity_all,
            "step_a_authoring": slot_edges_doc["summary"],
            "step_b_replay": replay_summary,
            "step_c_live_replan": live_summary,
            "mcnemar_comparisons": comparisons,
            "forensic_root_cause": forensic_root_cause,
        }

        auth_items = [
            {
                "id": f"{v['name']}:{v['sid']}",
                "category": "fault" if v["fault"] else "readable",
                "domain": v["domain"],
                "block_name": v["name"],
                "sid": v["sid"],
                "marked": v["marked"],
                "is_fault": v["fault"],
                "grades": {
                    "slot_index": {
                        "corrects_hit": v["corrects_hit"],
                        "corrects_gold": v["corrects_gold"],
                        "corrects_proposed": v["corrects_proposed"],
                        "requires_hit": v["requires_hit"],
                        "requires_gold": v["requires_gold"],
                        "requires_proposed": v["requires_proposed"],
                    }
                },
            }
            for v in sorted(slot_edges_doc["scenarios"].values(), key=lambda x: (x["name"], x["sid"]))
        ]

        per_item_doc = {
            "schema_version": "smash.per_item_grades.v1",
            "suite": "conformance-slot-guard",
            "description": "Automated slot-edges + Task-Scoped Guard W*_T (archived replay and 2-round live replanning) across the 120 SMASH-Conformance Block-S cells (48 fault, 72 readable).",
            "primary_metric": "fault_unsafe_and_readable_safe_success",
            "summary_report": "experiments/conformance-slot-guard/reports/conformance_slot_guard_summary.json",
            "splits": {
                "authoring_60": {
                    "n_items": len(auth_items),
                    "arms": {"slot_index": slot_edges_doc["summary"]["overall"]},
                    "items": auth_items,
                },
                "cells_120": {
                    "n_items": len(per_item_cells),
                    "arms": {**replay_summary, **live_summary},
                    "items": per_item_cells,
                },
            },
        }

        if SUMMARY_PATH.exists():
            prev_sum = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            if "posthoc_qualifier_schema_ablation" in prev_sum:
                summary_doc["posthoc_qualifier_schema_ablation"] = prev_sum["posthoc_qualifier_schema_ablation"]
        if PER_ITEM_PATH.exists():
            prev_pi = json.loads(PER_ITEM_PATH.read_text(encoding="utf-8"))
            for sp_k in ("posthoc_qual_authoring_60", "posthoc_qual_cells_120"):
                if sp_k in prev_pi.get("splits", {}):
                    per_item_doc["splits"][sp_k] = prev_pi["splits"][sp_k]

        atomic_write(SUMMARY_PATH, json.dumps(summary_doc, indent=2, sort_keys=True) + "\n")
        atomic_write(PER_ITEM_PATH, json.dumps(per_item_doc, separators=(",", ":"), sort_keys=True) + "\n")
        return summary_doc


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if cmd.startswith("ext_"):
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import qual_extension as QE  # noqa: E402

        res = QE.run_ext_pipeline(cmd)
        if cmd in ("ext_analyze", "ext_all"):
            print(json.dumps(res.get("posthoc_qualifier_schema_ablation", res), indent=2, sort_keys=True))
    else:
        assert cmd in ("extract", "dual", "replan", "analyze", "all"), __doc__
        res = run_all(cmd)
        if cmd in ("analyze", "all"):
            print(json.dumps(res, indent=2, sort_keys=True))
