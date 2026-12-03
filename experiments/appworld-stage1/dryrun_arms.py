"""$0 dry run: replay recorded s1_nomem_dev episodes through each memory arm's hooks (no LLM, no AppWorld)
and report what would be injected (chars, verified/withheld counts).  python -I dryrun_arms.py [task_id ...]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import index as ix  # noqa: E402
import memory  # noqa: E402


class FakeRec:
    def __init__(self):
        self.calls = []


def main():
    tids = sys.argv[1:] or [p.name for p in sorted((ix.OUTPUTS / "s1_nomem_dev" / "tasks").iterdir())][:5]
    arms = {"bm25": memory.BM25Arm(), "wikitrace": memory.WikiTraceArm(), "pledgemem": memory.PledgeMemArm("dev", 0)}
    for tid in tids:
        ep = ix.load_episode("s1_nomem_dev", tid)
        if ep is None:
            continue
        ctx = {"task_id": tid, "instruction": ep["specs"]["instruction"]}
        print("=" * 100, "\n", tid, ep["specs"]["instruction"])
        for name, arm in arms.items():
            arm.reset_task()
            b = arm.begin(ctx)
            notes = []
            if name == "pledgemem":
                rec = FakeRec()
                for st in ep["traj"]["steps"]:
                    s, e = st["api_call_idx"]
                    new = [c for c in ep["calls"] if s <= c["idx"] < e]
                    rec.calls += new
                    n = arm.after_step(st["step"], st["code"], st["output"], new, rec)
                    if n:
                        notes.append((st["step"], n))
            print(f"--- {name}: begin {len(b)} chars; step-notes {len(notes)} ({sum(len(n) for _, n in notes)} chars)")
            print(b[:1200])
            for s, n in notes[:4]:
                print(f"  [after step {s}]\n{n[:1500]}")
            if hasattr(arm, "task_log"):
                print("  log:", json.dumps(arm.task_log(), default=str)[:400])


if __name__ == "__main__":
    main()
