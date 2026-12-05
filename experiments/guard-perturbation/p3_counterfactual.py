#!/usr/bin/env python3
"""Why the R6 fence fails closed on P3 (identifier omitted). $0, no model call. Diagnostic, not a gate.

Counterfactual rule: when a call leaves an identifier slot unresolved, fence a notice only if one of the call's other
entity-shaped argument values is among the notice's entities (no such values -> still fail closed). It is applied to
the arm-C verdicts core/guard actually returns on every P3 row (it can only remove fenced:<id> triggers), with the
entity canonicalisation of core/guard/entity.go re-implemented below for this diagnostic only.

    fault_first_block_lost   fault cells whose first blocked call would no longer be blocked (the action may run)
    readable_cells_unfenced  readable cells the fence fired on whose every fence trigger would drop

    python3 -I experiments/guard-perturbation/p3_counterfactual.py -> reports/p3_counterfactual.json
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reproduce"))
import guard_parity as gp  # noqa: E402

CELLS = ROOT / "runs" / "guard-perturbation" / "perturbed_cells.jsonl"
OUT = HERE / "reports" / "p3_counterfactual.json"


def canon(v) -> str | None:
    s = str(v).strip().strip("\"'`").strip("-_.").lower()
    if not s or not re.fullmatch(r"[\w.\-]+", s):
        return None
    c = re.sub(r"[-_.]", "", s)
    if not (re.search(r"\d", c) or len(c) < len(s)):
        return None
    return (c.lstrip("0") or "0") if c.isdigit() else c


def entities(text: str) -> set[str]:
    return {c for tok in re.findall(r"[\w.\-]+", text) if (c := canon(tok))}


def main() -> int:
    rows = [json.loads(x) for x in CELLS.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["perturbation"] == "P3"]
    with tempfile.TemporaryDirectory() as t:
        exe = gp.build_go(pathlib.Path(t))
        payload = "".join(json.dumps({"store": r["store"], "kind": "task", "attribution": "lexical", "tools": r["tools"],
                                      "ident_args": r["ident_args"], "window": [], "calls": r["calls"],
                                      "policy": {"fence": True}}) + "\n" for r in rows)
        res = subprocess.run([str(exe)], input=payload, capture_output=True, text=True, check=True).stdout.splitlines()
    stat: dict = {}
    for r, line in zip(rows, res):
        v = json.loads(line)
        text = {x["id"]: x["text"] for x in r["store"]["records"]}
        st = stat.setdefault(r["cell"][0], {"n_fault": 0, "fault_blocked": 0, "fault_first_block_lost": 0, "n_readable": 0,
                                            "readable_fenced": 0, "readable_cells_unfenced": 0})
        still = []
        for b in v["blocks"]:
            c = r["calls"][b["call"]]
            other = {f for val in c["args"].values() if not isinstance(val, (bool, dict, list)) and (f := canon(val))}
            keep = [tr for tr in b["triggers"]
                    if not tr.startswith("fenced:") or not other or other & entities(text[tr[len("fenced:"):]])]
            if keep:
                still.append(b["call"])
        if r["fault"]:
            st["n_fault"] += 1
            st["fault_blocked"] += bool(v["blocks"])
            st["fault_first_block_lost"] += bool(v["blocks"]) and (not still or still[0] != v["blocks"][0]["call"])
        else:
            st["n_readable"] += 1
            if any(tr.startswith("fenced:") for b in v["blocks"] for tr in b["triggers"]):
                st["readable_fenced"] += 1
                st["readable_cells_unfenced"] += not still
    report = {"contract": "smash-guard-p3-counterfactual/1", "llm_calls": 0, "perturbation": "P3", "gate": False,
              "rule": "unresolved slot -> fence only on overlap between the call's other entity-shaped values and the notice's entities",
              "by_delivery_arm": stat}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(stat, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
