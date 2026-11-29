#!/usr/bin/env python3
"""Paired exact McNemar comparison: E2 M-layer hybrid (judged_b8192.jsonl) vs E0 arms (grades.jsonl), n=1,540."""
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
E2 = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent / "judged_b8192.jsonl"
E0 = ROOT / "runs" / "e0-locomo-judge" / "grades.jsonl"


def mcnemar(a: dict, b: dict, ids: list) -> dict:
    a_only = sum(1 for i in ids if a[i] > b[i])
    b_only = sum(1 for i in ids if b[i] > a[i])
    n = a_only + b_only
    k = min(a_only, b_only)
    exact_p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    return {
        "n_paired": len(ids),
        "both_correct": sum(1 for i in ids if a[i] and b[i]),
        "both_wrong": sum(1 for i in ids if not a[i] and not b[i]),
        "e2_only": a_only,
        "baseline_only": b_only,
        "exact_p": exact_p,
        "e2_acc": round(sum(a[i] for i in ids) / len(ids), 4),
        "baseline_acc": round(sum(b[i] for i in ids) / len(ids), 4),
    }


def main():
    e2_rows = {}
    for line in E2.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            e2_rows[r["task"]] = r["score"]

    e0: dict[str, dict] = {}
    for line in E0.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            e0.setdefault(r["arm"], {})[r["task"]] = r["score"]

    out = {}
    for arm in ("flat_rag_8k", "diary_only", "dual"):
        ids = sorted(set(e2_rows) & set(e0[arm]))
        out[f"e2_vs_{arm}"] = mcnemar(e2_rows, e0[arm], ids)

    report_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).resolve().parent / "mcnemar_vs_e0.json"
    report_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
