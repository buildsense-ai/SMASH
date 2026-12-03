"""$0 dry run of PledgeMem v2 (Stage 1b): replay recorded s1_nomem_dev episodes through v1 and v2 (train-only)
hooks; no LLM, no AppWorld. Reports injected chars, verified/withheld counts and the completion-convention note.

  python -I dryrun_v2.py [--show task_id ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import index as ix  # noqa: E402
import memory  # noqa: E402


class FakeRec:
    def __init__(self):
        self.calls = []


def replay(arm, ep):
    arm.reset_task()
    b = arm.begin({"task_id": ep["task_id"], "instruction": ep["specs"]["instruction"]})
    rec, chars = FakeRec(), len(b)
    steps = ep["traj"]["steps"]
    for st in steps[:-1]:  # the note after the last step is never sent
        s, e = st["api_call_idx"]
        new = [c for c in ep["calls"] if s <= c["idx"] < e]
        rec.calls += new
        chars += len(arm.after_step(st["step"], st["code"], st["output"], new, rec) or "")
    return b, chars, arm.task_log()


def main():
    show = sys.argv[2:] if sys.argv[1:2] == ["--show"] else []
    tids = [l.strip() for l in (ix.DATA / "datasets" / "dev.txt").read_text().splitlines() if l.strip()]
    arms = {"v1": memory.PledgeMemArm("dev", 0), "v2_trainonly": memory.PledgeMemV2Arm("dev", 0, "train-only")}
    agg = {k: Counter() for k in arms}
    forms = Counter()
    for tid in tids:
        ep = ix.load_episode("s1_nomem_dev", tid)
        for k, arm in arms.items():
            b, chars, log = replay(arm, ep)
            agg[k]["tasks"] += 1
            agg[k]["inj_chars"] += chars
            agg[k]["begin_chars"] += len(b)
            agg[k]["verified"] += log["verified"]
            agg[k]["withheld"] += log["withheld"]
            for r, n in log["withheld_reasons"].items():
                agg[k][f"withheld:{r}"] += n
            if k == "v2_trainonly":
                forms[log["cc_form"]] += 1
                agg[k]["cc_verified"] += log["cc_verified"]
                agg[k]["cc_withheld"] += log["cc_withheld"]
            if tid in show and k == "v2_trainonly":
                print("=" * 80, tid, "\n", b, "\n")
    for k, c in agg.items():
        n = c["tasks"]
        print(k, json.dumps({**dict(c), "mean_inj_chars": round(c["inj_chars"] / n), "mean_begin_chars": round(c["begin_chars"] / n)}))
    print("dev instruction forms (no labels):", dict(forms))


if __name__ == "__main__":
    main()
