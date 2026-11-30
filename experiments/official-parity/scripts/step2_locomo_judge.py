#!/usr/bin/env python3
"""Step 2 (~$2 OpenAI): single unified gpt-4o-mini-2024-07-18 judge pass on LoCoMo Cat 1-4 (n=1,540 each).

Mem0/LoCoMo-standard verbatim J-protocol prompt (the exact template used in runs/e2-m-hybrid/judge_e2.py,
which is the upstream Mem0 J-protocol), max_tokens=100, temperature=0, strict `label` parsing,
parse_failures counted and reported.

Judged systems:
  gpt4omini_e2_8k, gpt4omini_e2_16k, gpt4omini_full_context   (new gpt-4o-mini reader arms, Step 1)
  flat_rag_8k, ds_e2_8k, ds_t1a_16k, ds_cellB, ds_cellD_full_context   (existing DeepSeek reader arms)

Outputs:
  runs/official-parity/judge_grades_locomo.jsonl  (resumable)
  runs/official-parity/locomo_official_parity_report.json
    per-system accuracy + Wilson 95% CIs + per-category, paired exact McNemar tests,
    Cohen's kappa vs openrouter/qwen qwen3.8-max on the DeepSeek arms,
    plus Cat 5 abstention scores for the 3 gpt-4o-mini reader arms (kept separate from Cat 1-4).
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import threading
import time
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs" / "official-parity"))

import run_e2 as e2  # noqa: E402
import parity_lib as pl  # noqa: E402

OUT = ROOT / "runs" / "official-parity"
JUDGE = "openai/gpt-4o-mini-2024-07-18"
PINNED = "gpt-4o-mini-2024-07-18"
LOCOMO_JSON = e2.LOCOMO_JSON

SYSTEMS = [
    "gpt4omini_e2_8k", "gpt4omini_e2_16k", "gpt4omini_full_context",
    "flat_rag_8k", "ds_e2_8k", "ds_t1a_16k", "ds_cellB", "ds_cellD_full_context",
]


def load_preds(system: str) -> dict[str, str]:
    out = {}
    if system == "flat_rag_8k":
        d = ROOT / "artifacts" / "pledgemem-bench" / "results" / "locomo" / "flat-rag-8k" / "predictions"
        for p in d.glob("original-*.json"):
            r = json.loads(p.read_text())
            out[r["task"]] = (r.get("text") or "").strip() if r.get("status") == "answered" else ""
        return out
    path_map = {
        "gpt4omini_e2_8k": OUT / "preds_gpt4omini_e2_8k.jsonl",
        "gpt4omini_e2_16k": OUT / "preds_gpt4omini_e2_16k.jsonl",
        "gpt4omini_full_context": OUT / "preds_gpt4omini_full_context.jsonl",
        "ds_e2_8k": ROOT / "runs" / "e2-m-hybrid" / "preds_b8192_catsco_deepseek-flash.jsonl",
        "ds_t1a_16k": ROOT / "runs" / "t1-upgrade" / "locomo" / "preds_t1_b16384.jsonl",
        "ds_cellB": ROOT / "runs" / "t2-oracle-and-reader" / "oracle" / "preds_cellB.jsonl",
        "ds_cellD_full_context": ROOT / "runs" / "t2-oracle-and-reader" / "oracle" / "preds_cellD.jsonl",
    }
    for l in path_map[system].read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            out[r["task"]] = (r.get("answer") or "").strip()
    return out


def strict_parse_label(raw: str) -> str | None:
    """Strict label parsing: JSON object with key 'label', or '"label": "X"' pattern.
    Returns None on parse failure (no fuzzy fallbacks — parse_failures are reported)."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    try:
        v = str(json.loads(cleaned).get("label", "")).strip().upper()
        if v in ("CORRECT", "WRONG"):
            return v
        return None
    except Exception:
        pass
    m = re.search(r'"label"\s*:\s*"(CORRECT|WRONG)"', cleaned, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def main():
    orig = json.loads(LOCOMO_JSON.read_text())
    qa_map = {}
    cat5_map = {}
    for c in orig:
        for i, q in enumerate(c["qa"]):
            task = f"original-{c['sample_id']}-{i}"
            if q["category"] in (1, 2, 3, 4):
                qa_map[task] = q
            elif q["category"] == 5:
                cat5_map[task] = q
    print(f"cat1-4: {len(qa_map)}, cat5: {len(cat5_map)}", flush=True)

    all_preds = {s: load_preds(s) for s in SYSTEMS}
    incomplete = []
    for s in SYSTEMS:
        cov = sum(1 for t in qa_map if t in all_preds[s])
        nonempty = sum(1 for t in qa_map if all_preds[s].get(t))
        print(f"  {s}: {cov}/{len(qa_map)} cat1-4 pred rows ({nonempty} non-empty)", flush=True)
        if cov < len(qa_map):
            incomplete.append((s, len(qa_map) - cov))
    if incomplete:
        raise SystemExit(f"HARD FAIL: incomplete prediction coverage {incomplete} — finish generation first")

    cache_path = OUT / "judge_grades_locomo.jsonl"
    cache: dict[tuple[str, str], dict] = {}
    for r in pl.load_jsonl(cache_path):
        cache[(r["system"], r["task"])] = r

    jobs = []
    for s in SYSTEMS:
        for task, q in sorted(qa_map.items()):
            if (s, task) in cache:
                continue
            jobs.append((s, task, q, all_preds[s].get(task, "")))
    print(f"judge: {len(cache)} cached, {len(jobs)} pending", flush=True)

    lock = threading.Lock()
    done = 0
    parse_failures = 0
    t0 = time.monotonic()

    def do_one(job):
        nonlocal parse_failures
        s, task, q, ans = job
        if not ans:
            return {"system": s, "task": task, "category": q["category"], "label": "WRONG", "score": 0,
                    "parse_failure": False, "note": "empty_prediction"}
        prompt = e2.JUDGE_PROMPT.format(question=q["question"], gold_answer=str(q.get("answer", "")), generated_answer=ans)
        pl.raise_if_cap()
        raw, usage, meta = pl.chat(
            pl.BASE_URL, JUDGE, [{"role": "user", "content": prompt}],
            temperature=0, max_tokens=100, timeout=90,
            pinned_suffix=PINNED, script="step2", stage="judge", key=f"{s}:{task}",
        )
        lbl = strict_parse_label(raw)
        pf = lbl is None
        if pf:
            lbl = "WRONG"
        return {"system": s, "task": task, "category": q["category"], "label": lbl,
                "score": 1 if lbl == "CORRECT" else 0, "parse_failure": pf,
                "judge_raw": raw[:300], "model": meta["model"]}

    if jobs:
        errs = 0
        with cache_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=14) as pool:
            futs = [pool.submit(do_one, j) for j in jobs]
            for f in as_completed(futs):
                try:
                    rec = f.result()
                    with lock:
                        cache[(rec["system"], rec["task"])] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if rec["parse_failure"]:
                            parse_failures += 1
                        if done % 800 == 0 or done == len(jobs):
                            print(f"  [judge] {done}/{len(jobs)} ({time.monotonic()-t0:.0f}s) parse_failures={parse_failures} spend=${pl.ledger_total_usd():.2f}", flush=True)
                except Exception as exc:
                    with lock:
                        errs += 1
                        print(f"  [judge ERR {errs}]: {exc}", flush=True)
        if errs:
            print(f"WARNING: {errs} judge errors — rerun to fill", flush=True)

    # qwen3.8-max reference grades for kappa (DeepSeek arms only)
    qwen_maps: dict[str, dict[str, int]] = {"flat_rag_8k": {}}
    for l in (ROOT / "runs" / "e0-locomo-judge" / "grades.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r["arm"] == "flat_rag_8k":
                qwen_maps["flat_rag_8k"][r["task"]] = r["score"]
    for s, p in [
        ("ds_e2_8k", ROOT / "runs" / "e2-m-hybrid" / "judged_b8192_catsco_deepseek-flash.jsonl"),
        ("ds_t1a_16k", ROOT / "runs" / "t1-upgrade" / "locomo" / "judged_t1_b16384.jsonl"),
        ("ds_cellB", ROOT / "runs" / "t2-oracle-and-reader" / "oracle" / "judged_cellB.jsonl"),
        ("ds_cellD_full_context", ROOT / "runs" / "t2-oracle-and-reader" / "oracle" / "judged_cellD.jsonl"),
    ]:
        qwen_maps[s] = {json.loads(l)["task"]: json.loads(l)["score"] for l in p.read_text().splitlines() if l.strip()}

    sys_scores: dict[str, dict[str, int]] = {}
    out_sys = {}
    for s in SYSTEMS:
        rows = [cache[(s, t)] for t in sorted(qa_map) if (s, t) in cache]
        n = len(rows)
        k = sum(r["score"] for r in rows)
        sys_scores[s] = {r["task"]: r["score"] for r in rows}
        by_cat = {}
        for cnum in (1, 2, 3, 4):
            sub = [r for r in rows if r["category"] == cnum]
            kc = sum(r["score"] for r in sub)
            by_cat[f"cat{cnum}"] = {"n": len(sub), "correct": kc,
                                    "accuracy": round(kc / len(sub), 4) if sub else 0.0,
                                    "wilson95": pl.wilson_ci(kc, len(sub))}
        pf = sum(1 for r in rows if r.get("parse_failure"))
        entry = {
            "n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0.0,
            "wilson95": pl.wilson_ci(k, n), "by_category": by_cat,
            "parse_failures": pf,
        }
        if s in qwen_maps:
            entry["cohens_kappa_vs_qwen38max"] = pl.cohen_kappa(sys_scores[s], qwen_maps[s])
        out_sys[s] = entry

    paired = {}
    for a, b in [
        ("gpt4omini_e2_8k", "flat_rag_8k"),
        ("gpt4omini_e2_8k", "ds_e2_8k"),
        ("gpt4omini_e2_16k", "gpt4omini_e2_8k"),
        ("gpt4omini_e2_16k", "ds_t1a_16k"),
        ("gpt4omini_full_context", "gpt4omini_e2_16k"),
        ("gpt4omini_full_context", "ds_cellD_full_context"),
        ("ds_e2_8k", "flat_rag_8k"),
        ("ds_t1a_16k", "ds_e2_8k"),
        ("ds_cellB", "ds_cellD_full_context"),
    ]:
        paired[f"{a}_vs_{b}"] = pl.paired_mcnemar(sys_scores[a], sys_scores[b])

    # Cat 5 abstention (kept separate) for gpt-4o-mini reader arms
    def is_abstention(ans: str) -> bool:
        low = (ans or "").lower()
        return "no information available" in low or "not mentioned" in low

    cat5_report = {}
    for s in ("gpt4omini_e2_8k", "gpt4omini_e2_16k", "gpt4omini_full_context"):
        rows = [t for t in sorted(cat5_map)]
        preds = all_preds[s]
        scored = [(t, 1 if is_abstention(preds.get(t, "")) else 0) for t in rows]
        k5 = sum(sc for _, sc in scored)
        cat5_report[s] = {
            "n": len(scored), "correct_abstentions": k5,
            "accuracy": round(k5 / len(scored), 4) if scored else 0.0,
            "wilson95": pl.wilson_ci(k5, len(scored)),
            "scorer": "upstream LoCoMo cat5 abstention scorer",
        }
    # T1-A baseline reference (Step 0)
    t1a_path = OUT / "t1a_cat5_baseline.json"
    if t1a_path.exists():
        cat5_report["t1a_deepseek_baseline_step0"] = json.loads(t1a_path.read_text())

    report = {
        "experiment": "Step 2: unified gpt-4o-mini-2024-07-18 LoCoMo judge pass (Cat 1-4, n=1540 per system)",
        "judge_model": JUDGE,
        "judge_prompt_sha256": pl.sha256_obj(e2.JUDGE_PROMPT),
        "judge_params": {"temperature": 0, "max_tokens": 100},
        "systems": out_sys,
        "paired_mcnemar": paired,
        "cat5_abstention": cat5_report,
        "parse_failures_total": sum(v["parse_failures"] for v in out_sys.values()),
        "openai_spend_usd_cumulative": round(pl.ledger_total_usd(), 2),
    }
    (OUT / "locomo_official_parity_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_category"} for k, v in out_sys.items()}, indent=2))
    print("STEP2 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
