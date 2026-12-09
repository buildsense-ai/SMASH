"""R24 §4 Phase 0 ($0, no LLM): 7 tests. Writes runs/appworld-m0sup/phase0.json and, if all pass, prereg_r33.json
(code hashes that run_m.py re-checks before any paid call).   python -I test_m.py"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

OPENED: list[str] = []
sys.addaudithook(lambda ev, args: OPENED.append(str(args[0])) if ev == "open" and args and isinstance(args[0], (str, Path)) else None)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bank  # noqa: E402

bank.setup()
import arm_m  # noqa: E402
import arms2  # noqa: E402
import index as ix  # noqa: E402
import split  # noqa: E402

CODE = [HERE / f for f in ("split.py", "bank.py", "arm_m.py", "test_m.py", "run_m.py", "analyze_m.py")] + \
       [bank.S2 / f for f in ("s2env.py", "arms2.py", "cc21.py")] + \
       [bank.ROOT / "experiments" / "appworld-stage1" / f for f in ("agent.py", "m0.py", "index.py", "memory.py", "llm.py")] + \
       [bank.ROOT / "experiments" / "appworld-stage1" / "vendor_official" / "instructions.txt"]


def code_hashes() -> dict:
    return {str(p.relative_to(bank.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in CODE}


class FakeRec:
    def __init__(self):
        self.calls = []


def indep_secrets(ep: str) -> set:
    vals = set()
    p = ix.task_dir(ep) / "m0" / "api_calls_full.jsonl"
    for l in p.read_text().splitlines():
        c = json.loads(l)
        for k, v in (c.get("args") or {}).items():
            if any(w in k.lower() for w in ("pass", "token", "secret")) and isinstance(v, str) and len(v) >= arm_m.MIN_SECRET:
                vals.add(v)
        for path, v in ix.leaves(c.get("response_body")):
            if any(w in path.split(".")[-1].lower() for w in ("pass", "token", "secret")) and isinstance(v, str) and len(v) >= arm_m.MIN_SECRET:
                vals.add(v)
    return vals


_ALL: list = []


def all_bank_secrets(arm) -> list:
    if not _ALL:
        vals = set()
        for e in arm.dstatus:
            vals |= indep_secrets(e)
        _ALL.extend(sorted(vals, key=lambda v: (-len(v), v)))
    return _ALL


def expected_unit(ep: str, step: int, vals: list) -> str:
    tr = json.loads((ix.task_dir(ep) / "m0" / "trajectory.json").read_text())
    s = next(x for x in tr["steps"] if x["step"] == step)
    code, out = s["code"], s["output"]
    for v in vals:
        code, out = code.replace(v, arm_m.MASK), out.replace(v, arm_m.MASK)
    return f"code:\n{code}\noutput:\n{out}"


def main():
    sp = split.load()
    assert sp["sha256"] == split.make()["sha256"], "split drift"
    n0 = len(OPENED)
    man = bank.build()                                       # rebuild: must reproduce the frozen bank bytes
    old = json.loads((bank.INDEXM / "bank_manifest.json").read_text())
    off, on = arm_m.DetM(False), arm_m.DetM(True)
    res = {"tests": {}, "bank_sha256": man["sha256"], "bank_stats": man["stats"], "bank_reproducible": man["sha256"] == old["sha256"]}
    fails = {f"t{i}": [] for i in range(1, 8)}
    per_task = []
    for tid in sp["tc_dev"]:
        ep = arms2.load_episode(bank.SRC_EXP, tid)
        assert ep is not None, tid
        off.reset_task()
        on.reset_task()
        ctx = {"task_id": tid, "instruction": ep["specs"]["instruction"]}
        texts = [(0, off.begin(ctx), on.begin(ctx))]
        r1, r2 = FakeRec(), FakeRec()
        for st in ep["traj"]["steps"]:
            s, e = st["api_call_idx"]
            new = [c for c in ep["calls"] if s <= c["idx"] < e]
            r1.calls += new
            r2.calls += new
            texts.append((st["step"], off.after_step(st["step"], st["code"], st["output"], new, r1),
                          on.after_step(st["step"], st["code"], st["output"], new, r2)))
        sup_chars = 0
        blocks = iter(on.sup["blocks"])
        for step, a, b in texts:
            if not b.startswith(a):                                                   # T1 Diary bytes unchanged
                fails["t1"].append((tid, step))
                continue
            blk = b[len(a):]
            if not blk:
                continue
            rec = next(blocks)
            sup_chars += len(blk)
            if "...[+" in blk:                                                        # T3 no clip marker
                fails["t3"].append((tid, step))
            shown = [u for u in rec["units"] if u["shown"]]
            receipt = blk.rstrip("\n").splitlines()[-1]
            if not receipt.startswith(f"shown {len(shown)} of {len(rec['units'])} units · {len(rec['units']) - len(shown)} listed"):
                fails["t4"].append((tid, step, receipt))                              # T4 shown + listed == anchored
            if len(shown) > arm_m.INJ_UNITS or rec["unit_chars"] > arm_m.INJ_CHARS:  # T6 per-injection budget
                fails["t6"].append((tid, step, len(shown), rec["unit_chars"]))
            for u in shown:                                                           # T2 whole unit == masked M0 step
                body = expected_unit(u["episode"], u["step"], all_bank_secrets(on))
                hdr_ok = f" | {len(body)} chars, whole]\n{body}" in blk
                calls = {c["idx"]: c for c in ix.m0_calls(u["episode"])}
                diary = a
                an = [x for _, _, xs in on.units_for(diary) for x in xs if x["episode"] == u["episode"] and x["step"] == u["step"]]
                sha_ok = bool(an) and all(ix.call_sha(calls[x["call_idx"]]) == x["sha"] for x in an)
                leak = [v for v in all_bank_secrets(on) if v in blk]
                if not (hdr_ok and sha_ok and not leak):
                    fails["t2"].append((tid, step, u["episode"], u["step"], hdr_ok, sha_ok, len(leak)))
        lg = on.task_log()["m0sup"]
        if on.sup_chars > arm_m.TASK_CHARS:                                           # T6 per-task budget
            fails["t6"].append((tid, "task", on.sup_chars))
        if lg["anchored"] != lg["shown"] + lg["listed"]:
            fails["t4"].append((tid, "task", lg["anchored"], lg["shown"], lg["listed"]))
        per_task.append({"task_id": tid, "supp_block_chars": sup_chars, "unit_chars": on.sup_chars, "injections": lg["injections"],
                         "shown": lg["shown"], "listed": lg["listed"], "rejected": lg["rejected"], "secrets_masked": lg["secrets_masked"],
                         "already_shown": lg["already_shown"]})
    ev = [p for p in OPENED if p.endswith(".eval.json")]                        # T5 no *.eval.json opened
    fails["t5"] = ev
    ne = [p for p in per_task if p["supp_block_chars"] > 0]
    share = len(ne) / len(per_task)
    if share < 0.5:                                                                   # T7 dry-run coverage gate
        fails["t7"].append(f"non-empty share {share:.3f} < 0.50")
    names = {"t1": "Diary block byte-identical on/off", "t2": "delivered unit == masked M0 step, anchor hash verifies, no secret leak",
             "t3": "no ...[+ clip marker in supplement", "t4": "shown + listed == anchored (admitted) units",
             "t5": "no *.eval.json opened by bank.py / arm_m.py", "t6": "budgets 5,000 chars & 3 units / injection, 12,000 / task",
             "t7": "TC-dev replay: non-empty supplement on >= 50% of 138 tasks"}
    for k, v in fails.items():
        res["tests"][k] = {"name": names[k], "pass": not v, "n_fail": len(v), "examples": [str(x) for x in v[:5]]}
    tot = lambda k: sum(p[k] for p in per_task)  # noqa: E731
    rej = {}
    for p in per_task:
        for k, v in p["rejected"].items():
            rej[k] = rej.get(k, 0) + v
    res["dryrun"] = {"tasks": len(per_task), "non_empty": len(ne), "non_empty_share": round(share, 4),
                     "median_block_chars_nonempty": statistics.median([p["supp_block_chars"] for p in ne]) if ne else 0,
                     "median_block_chars_all": statistics.median([p["supp_block_chars"] for p in per_task]),
                     "mean_block_chars_all": round(statistics.mean([p["supp_block_chars"] for p in per_task]), 1),
                     "max_unit_chars_task": max(p["unit_chars"] for p in per_task),
                     "units_shown": tot("shown"), "units_listed": tot("listed"), "units_rejected": rej,
                     "already_shown_skips": tot("already_shown"), "secrets_masked": tot("secrets_masked"),
                     "injections": tot("injections"), "opened_files_checked": len(OPENED) - n0}
    res["all_pass"] = all(t["pass"] for t in res["tests"].values()) and res["bank_reproducible"]
    (bank.RUNM / "phase0.json").write_text(json.dumps({**res, "per_task": per_task}, indent=1))
    if res["all_pass"]:
        (bank.RUNM / "prereg_r33.json").write_text(json.dumps({"code_sha256": code_hashes(), "split_sha256": sp["sha256"],
                                                               "bank_sha256": man["sha256"]}, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["all_pass"] else 1)


if __name__ == "__main__":
    main()
