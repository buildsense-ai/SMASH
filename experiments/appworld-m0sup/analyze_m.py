"""R33 analysis: paired nets (supp - diary, tasks of 138) per replicate, TGC/SGC, share of tasks with any 4xx,
supplement telemetry, stale-token check, spend; R24 §4 gates.   python -I analyze_m.py [--reps 1 2]"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bank  # noqa: E402
import split  # noqa: E402

RES = bank.RUNM / "results"


def arm_stats(exp: str, tids: list[str]) -> dict:
    ev = json.loads((RES / f"{exp}.eval.json").read_text())["individual"]
    succ = {t: bool(ev[t]["success"]) for t in tids if t in ev}
    four, four_app, tele = {}, {}, []
    for t in succ:
        d = bank.OUTPUTSM / exp / "tasks" / t / "m0"
        calls = [json.loads(l) for l in (d / "api_calls_full.jsonl").read_text().splitlines() if l.strip()]
        four[t] = any(400 <= int(c.get("status") or 0) < 500 for c in calls)
        four_app[t] = any(400 <= int(c.get("status") or 0) < 500 and c.get("app") != "api_docs" for c in calls)
        tr = json.loads((d / "trajectory.json").read_text())
        ml = tr.get("memory_log") or {}
        tele.append({"task_id": t, "n_steps": tr["n_steps"], "notes": ml.get("notes", 0), "note_chars": ml.get("note_chars", 0),
                     **{k: v for k, v in (ml.get("m0sup") or {}).items() if k != "blocks"}})
    return {"succ": succ, "4xx": four, "4xx_app": four_app, "tele": tele}


def sgc(succ: dict) -> float:
    sc = {}
    for t, s in succ.items():
        sc.setdefault(t.split("_")[0], []).append(s)
    full = [all(v) for v in sc.values() if len(v) == 3]
    return round(100 * sum(full) / len(full), 2) if full else float("nan")


def replicate(rep: int, tids: list[str]) -> dict:
    d, s = arm_stats(f"m0sup_diary_rep{rep}", tids), arm_stats(f"m0sup_supp_rep{rep}", tids)
    common = [t for t in tids if t in d["succ"] and t in s["succ"]]
    w = [t for t in common if s["succ"][t] and not d["succ"][t]]
    lo = [t for t in common if d["succ"][t] and not s["succ"][t]]
    st = s["tele"]
    ne = [x for x in st if x.get("injections", 0) > 0]
    out = {"tasks_paired": len(common), "net": len(w) - len(lo), "wins": w, "losses": lo}
    for name, a in (("diary", d), ("supp", s)):
        sc = {t: a["succ"][t] for t in common}
        out[name] = {"TGC": round(100 * sum(sc.values()) / len(sc), 2), "SGC": sgc(sc), "pass": sum(sc.values()),
                     "share_4xx": round(sum(a["4xx"][t] for t in common) / len(common), 4),
                     "share_4xx_app": round(sum(a["4xx_app"][t] for t in common) / len(common), 4),
                     "mean_steps": round(statistics.mean(x["n_steps"] for x in a["tele"]), 2)}
    rej = Counter()
    for x in st:
        rej.update(x.get("rejected", {}))
    out["supp_telemetry"] = {"tasks_with_supplement": len(ne), "share": round(len(ne) / len(st), 4),
                             "median_block_chars_nonempty": statistics.median([x["block_chars"] for x in ne]) if ne else 0,
                             "injections": sum(x.get("injections", 0) for x in st), "units_shown": sum(x.get("shown", 0) for x in st),
                             "units_listed": sum(x.get("listed", 0) for x in st), "units_rejected": dict(rej),
                             "secrets_masked": sum(x.get("secrets_masked", 0) for x in st), "pulls_show_m0": sum(x.get("pulls", 0) for x in st),
                             "stale_secret_reuse": sum(x.get("stale_secret_reuse", 0) for x in st),
                             "mask_placeholder_reuse": sum(x.get("mask_placeholder_reuse", 0) for x in st),
                             "tasks_stale_or_placeholder": [x["task_id"] for x in st if x.get("stale_secret_reuse") or x.get("mask_placeholder_reuse")]}
    return out


def spend() -> dict:
    by, settled, res, rel = Counter(), 0.0, set(), set()
    for l in bank.LEDGER.read_text().splitlines():
        r = json.loads(l)
        settled += r.get("cost_usd", 0.0)
        by[r.get("exp")] += r.get("cost_usd", 0.0)
        if r.get("kind") == "reserve":
            res.add(r["rid"])
        if r.get("kind") == "release":
            rel.add(r["rid"])
    return {"settled_usd": round(settled, 6), "by_exp": {k: round(v, 6) for k, v in by.items() if v}, "open_reservations": len(res - rel),
            "code_stop": bank.CODE_STOP, "hard_cap": bank.HARD_CAP}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, nargs="+", default=[1, 2])
    a = p.parse_args()
    tids = split.load()["tc_dev"]
    reps = {r: replicate(r, tids) for r in a.reps}
    nets = [reps[r]["net"] for r in a.reps]
    out = {"replicates": reps, "nets": nets, "spend": spend()}
    if len(nets) == 1:
        out["interim_kill"] = nets[0] <= -5
    else:
        tot = sum(nets)
        four_ok = all(reps[r]["supp"]["share_4xx"] <= reps[r]["diary"]["share_4xx"] for r in a.reps)
        out["sum_nets"] = tot
        out["verdict"] = "PASS" if (tot >= 6 and min(nets) >= 0 and four_ok) else "KILL" if tot <= -4 else "NEUTRAL"
        out["four_xx_not_higher_each_rep"] = four_ok
    stale = sum(reps[r]["supp_telemetry"]["stale_secret_reuse"] for r in a.reps)
    out["stale_token_kill_signal"] = stale > 0
    (bank.RUNM / f"analysis_reps{''.join(map(str, a.reps))}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
