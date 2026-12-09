#!/usr/bin/env python3
"""Fleet monitor: per-run-all task status, ledger rate and cost."""

import json
import sys
import time
import datetime
from pathlib import Path

UPSTREAM = Path("/Users/pi-dal/Developer/SMASH/runs/cl-bench/upstream")
LEDGER = Path("/Users/pi-dal/Developer/SMASH/runs/cl-bench/ledger.jsonl")


def parse_ts(ts):
    return datetime.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S%z").timestamp()


def main():
    print(f"=== cl-bench fleet monitor {time.strftime('%H:%M:%S')} ===")
    for run_dir in sorted((UPSTREAM / "final_results" / "runs").glob("*")):
        mf = run_dir / "manifest.json"
        if not mf.exists():
            continue
        try:
            d = json.load(open(mf))
        except Exception:
            continue
        if d.get("kind") != "run_all_manifest":
            continue
        tasks = d.get("tasks") or []
        parts = []
        for t in tasks:
            hl = t.get("headline") or {}
            rw = hl.get("total_reward")
            cg = hl.get("cumulative_gain")
            extra = f" R{rw:.2f}/G{cg:.3f}" if rw is not None else ""
            parts.append(f"{t['task'][:12]}:{t['status'][:4]}{extra}")
        print(f"{run_dir.name:<18} {d.get('status','?'):<10} " + " ".join(parts))

    if LEDGER.exists():
        lines = []
        for line in open(LEDGER):
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        ok = [l for l in lines if l.get("event") == "call_ok"]
        err = [l for l in lines if l.get("event") == "call_error"]
        now = time.time()
        r10 = [l for l in ok if "ts" in l and parse_ts(l["ts"]) > now - 600]
        cost = sum(l.get("cost_usd") or 0 for l in ok)
        by_model = {}
        for l in ok:
            m = l.get("model", "?")
            b = by_model.setdefault(m, [0, 0.0])
            b[0] += 1
            b[1] += l.get("cost_usd") or 0
        print(f"\nledger: {len(ok)} ok / {len(err)} err calls, total cost ${cost:.2f}")
        for m, (n, c) in sorted(by_model.items()):
            print(f"  {m}: {n} calls ${c:.2f}")
        print(f"rate last 10min: {len(r10)} calls ({len(r10)*6}/hr)")


if __name__ == "__main__":
    main()
