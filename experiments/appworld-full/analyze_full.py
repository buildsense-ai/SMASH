"""PledgeMem-Full analysis -> experiments/appworld-full/reports/full_pilot_summary.json ($0, reads ledger + results + M0).

Ground-truth files are read here for ANALYSIS ONLY (official eval JSON, difficulty metadata); never by any agent.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fenv  # noqa: E402

fenv.setup()
import llm  # noqa: E402

OUT = HERE / "reports" / "full_pilot_summary.json"
R1 = fenv.ROOT / "runs" / "appworld-stage1" / "results"
R2 = fenv.ROOT / "runs" / "appworld-stage2" / "results"
RF = fenv.RESULTSF
DEV_BASE = {"nomem (s1)": R1 / "s1_nomem_dev.eval.json", "nomem_rep2 (s1)": R1 / "s1_nomem_dev_rep2.eval.json",
            "bm25 (s1)": R1 / "s1_bm25_dev.eval.json", "wikitrace (s1)": R1 / "s1_wikitrace_dev.eval.json",
            "pledgemem_det_v1_online (s1)": R1 / "s1_pledgemem_dev.eval.json",
            "pledgemem_det_v2_online (s1b)": R1 / "s1b_pledgemem_online_dev.eval.json",
            "pledgemem_det_v2_trainonly (s1b)": R1 / "s1b_pledgemem_trainonly_dev.eval.json"}
TC_BASE = {"nomem (s2)": R2 / "s2_nomem_tc.eval.json", "nomem_rep2 (s2)": R2 / "s2_nomem_rep2_tc.eval.json",
           "bm25_online (s2)": R2 / "s2_bm25_online_tc.eval.json", "wikitrace_online (s2)": R2 / "s2_wikitrace_online_tc.eval.json",
           "pledgemem_det_v21_online (s2)": R2 / "s2_pledgemem_online_tc.eval.json"}
FULL = {"dev": {"full_llmclean_only_dev": RF / "full_llmclean_only_dev.eval.json", "full_pledgemem_dev": RF / "full_pledgemem_dev.eval.json"},
        "tc60": {"full_pledgemem_tc60": RF / "full_pledgemem_tc60.eval.json", "full_llmclean_only_tc60": RF / "full_llmclean_only_tc60.eval.json"}}


def ind(p: Path) -> dict | None:
    return json.loads(p.read_text())["individual"] if p.exists() else None


def kind(fs: list) -> str:
    return "answer_mismatch" if any(f["requirement"] == "assert answers match." for f in fs) else "execution_or_state"


def mcnemar(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def metrics(I: dict, tids: list[str]) -> dict:
    succ = {t: bool(I[t]["success"]) for t in tids if t in I}
    scen = defaultdict(list)
    for t, s in succ.items():
        scen[t.rsplit("_", 1)[0]].append(s)
    return {"n": len(succ), "TGC": round(100 * sum(succ.values()) / max(1, len(succ)), 1),
            "SGC": round(100 * sum(all(v) for v in scen.values()) / max(1, len(scen)), 1),
            "answer_mismatch_fails": sum(1 for t in succ if not succ[t] and kind(I[t]["failures"]) == "answer_mismatch")}


def paired(A: dict, B: dict, tids: list[str]) -> dict:
    w = [t for t in tids if t in A and t in B and A[t]["success"] and not B[t]["success"]]
    l = [t for t in tids if t in A and t in B and not A[t]["success"] and B[t]["success"]]
    wk = Counter(kind(B[t]["failures"]) for t in w)
    lk = Counter(kind(A[t]["failures"]) for t in l)
    ew, el = wk["execution_or_state"], lk["execution_or_state"]
    return {"wins": len(w), "losses": len(l), "p_mcnemar": round(mcnemar(len(w), len(l)), 4),
            "wins_by_opponent_failure": dict(wk), "losses_by_own_failure": dict(lk),
            "exec_state_only": {"wins": ew, "losses": el, "p": round(mcnemar(ew, el), 4)}, "win_tasks": w, "loss_tasks": l}


def ledger() -> dict:
    rows = [json.loads(l) for l in fenv.LEDGER.read_text().splitlines() if l.strip()]
    by_phase, by_exp_phase = defaultdict(lambda: Counter()), defaultdict(lambda: Counter())
    for r in rows:
        ph = r.get("phase", "?")
        for k in ("cost_usd", "prompt_tokens", "cached_tokens", "completion_tokens"):
            by_phase[ph][k] += r.get(k, 0) or 0
            by_exp_phase[(r.get("exp", "?"), ph)][k] += r.get(k, 0) or 0
        by_phase[ph]["calls"] += 1
        by_phase[ph]["errors"] += bool(r.get("error"))
    def fmt(c):
        return {"usd": round(c["cost_usd"], 4), "calls": c.get("calls"), "prompt_tokens": c["prompt_tokens"],
                "cache_hit": round(c["cached_tokens"] / c["prompt_tokens"], 4) if c["prompt_tokens"] else None,
                "completion_tokens": c["completion_tokens"], "errors": c.get("errors")}
    group = {"write_llm_cleaning": ("clean_author", "clean_verify", "clean_embed"), "branch_agent": ("branch", "branch_embed"),
             "main_agent": ("agent",)}
    grouped = {g: round(sum(by_phase[p]["cost_usd"] for p in ps), 4) for g, ps in group.items()}
    grouped["other (query embeddings, tool-call probe)"] = round(sum(c["cost_usd"] for p, c in by_phase.items()
                                                                     if not any(p in ps for ps in group.values())), 4)
    exps = sorted({e for e, _ in by_exp_phase})
    per_exp = {e: {p: fmt(c) for (ee, p), c in by_exp_phase.items() if ee == e} for e in exps}
    models = Counter(r["model"] for r in rows)
    return {"total_usd": round(sum(r.get("cost_usd", 0) for r in rows), 4), "hard_cap_usd": fenv.HARD_CAP,
            "stop_at_usd": fenv.STOP_AT, "records": len(rows), "models": dict(models),
            "errors": sum(bool(r.get("error")) for r in rows), "by_group_usd": grouped,
            "by_phase": {p: fmt(c) for p, c in sorted(by_phase.items())}, "by_exp_phase": per_exp}


def telemetry(exp: str, tids: list[str]) -> dict:
    agg, wd, bw, tools = Counter(), Counter(), Counter(), Counter()
    lat, cases = [], []
    for t in tids:
        p = fenv.OUTPUTSF / exp / "tasks" / t / "m0" / "trajectory.json"
        if not p.exists():
            continue
        tr = json.loads(p.read_text())
        ml = tr.get("memory_log") or {}
        agg["tasks"] += 1
        for k in ("verified", "withheld", "notes", "note_chars", "backtraces", "flow_provenance", "begin_chars", "dclean_delivered",
                  "dclean_chars", "branch_calls", "branch_llm_calls", "branch_tool_calls", "branch_items_proposed",
                  "branch_items_verified", "branch_items_delivered", "branch_late", "branch_coalesced", "branch_dropped_at_end",
                  "branch_parse_fail", "branch_block_chars"):
            agg[k] += ml.get(k, 0) or 0
        agg["branch_cost_usd"] += ml.get("branch_cost_usd", 0) or 0
        agg["tasks_with_branch_injection"] += bool(ml.get("branch_inject_steps"))
        wd.update(ml.get("dclean_withheld") or {})
        bw.update(ml.get("branch_items_withheld") or {})
        tools.update(ml.get("branch_tool_calls_by_tool") or {})
        lat += ml.get("branch_latency_s") or []
        u = [s["usage"] for s in tr["steps"]]
        agg["agent_prompt_tokens"] += sum(x.get("prompt_tokens", 0) for x in u)
        agg["agent_cached_tokens"] += sum(llm.cached_of(x) for x in u)
        agg["steps"] += len(tr["steps"])
    agg["branch_cost_usd"] = round(agg["branch_cost_usd"], 6)
    return {**dict(agg), "agent_cache_hit": round(agg["agent_cached_tokens"] / agg["agent_prompt_tokens"], 4) if agg["agent_prompt_tokens"] else None,
            "dclean_withheld": dict(wd), "branch_items_withheld": dict(bw), "branch_tool_calls_by_tool": dict(tools),
            "branch_latency_s_median": sorted(lat)[len(lat) // 2] if lat else None}


def graphs() -> dict:
    out = {}
    for p in sorted(fenv.INDEXF.glob("dclean_*.json")):
        g = json.loads(p.read_text())
        out[g["name"]] = {"nodes": len(g["nodes"]), "active": sum(n["status"] == "active" for n in g["nodes"]),
                          "superseded": sum(n["status"] == "superseded" for n in g["nodes"]),
                          "nodes_by_kind": dict(Counter(n["kind"] for n in g["nodes"])),
                          "nodes_by_app": dict(Counter(n["app"] for n in g["nodes"])),
                          "relations_by_kind": dict(Counter(r["kind"] for r in g["relations"])),
                          "merged_support": sum(n["support_count"] - 1 for n in g["nodes"]), "builds": g["builds"]}
    return out


def code_hashes() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(HERE.glob("*.py"))}


def main():
    dev_ids = fenv.task_ids("dev")
    tc60 = json.loads((fenv.INDEXF / "tc60_tasks.json").read_text())
    out = {"ledger": ledger(), "graphs": graphs(), "code_sha256_16": code_hashes(), "tc60_selection": tc60}
    for split, ids, base in (("dev", dev_ids, DEV_BASE), ("tc60", tc60["tasks"], TC_BASE)):
        I = {k: ind(p) for k, p in base.items()}
        F = {k: ind(p) for k, p in FULL[split].items()}
        blk = {"metrics": {k: metrics(v, ids) for k, v in {**I, **F}.items() if v}, "paired": {}, "telemetry": {}}
        for fk, fv in F.items():
            if not fv:
                continue
            blk["telemetry"][fk] = telemetry(fk, ids)
            for bk, bv in {**I, **{k: v for k, v in F.items() if k != fk}}.items():
                if bv:
                    blk["paired"][f"{fk} vs {bk}"] = paired(fv, bv, ids)
        if split == "tc60" and I.get("pledgemem_det_v21_online (s2)") and I.get("nomem (s2)"):
            blk["paired"]["pledgemem_det_v21_online (s2) vs nomem (s2) [same 60]"] = paired(I["pledgemem_det_v21_online (s2)"], I["nomem (s2)"], ids)
            blk["paired"]["nomem_rep2 (s2) vs nomem (s2) [noise floor, same 60]"] = paired(I["nomem_rep2 (s2)"], I["nomem (s2)"], ids)
        out[split] = blk
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"ledger_total": out["ledger"]["total_usd"], "by_group": out["ledger"]["by_group_usd"],
                      "dev": out["dev"]["metrics"], "tc60": out["tc60"]["metrics"]}, indent=1))


if __name__ == "__main__":
    main()
