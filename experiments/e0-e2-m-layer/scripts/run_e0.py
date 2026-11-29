#!/usr/bin/env python3
"""E0: Protocol-matched LoCoMo LLM-as-a-Judge rescoring (Cat 1-4, n=1,540) on archived predictions.

Zero answer-model reruns. Grades existing archived answers for:
  - flat_rag_8k
  - diary_only
  - dual
using standard LoCoMo J-protocol binary judge via local Magpie gateway.
Supports resumable JSONL cache and outputs Wilson 95% CIs + per-category breakdown.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import pathlib
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "artifacts" / "pledgemem-bench"
LOCOMO_JSON = ROOT / "runs" / "locomo-data" / "original" / "data" / "locomo10.json"

ARMS = {
    "flat_rag_8k": (BENCH / "results/locomo/flat-rag-8k", ""),
    "diary_only": (BENCH / "results/locomo/full-02", "-pledgemem_diary"),
    "dual": (BENCH / "results/locomo/full-02", "-pledgemem_dual"),
}

# Standard LoCoMo LLM-as-a-Judge prompt (aligned with Mem0 / LoCoMo J-protocol)
JUDGE_PROMPT = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
(1) a question (posed by one user to another user),
(2) a 'gold' (ground truth) answer,
(3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label"."""


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def call_judge(base_url: str, model: str, question: str, gold: str, pred: str, timeout: int = 45) -> dict:
    prompt = JUDGE_PROMPT.format(question=question, gold_answer=gold, generated_answer=pred)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 800,
        "reasoning_effort": "none",
    }
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"{base_url.rstrip('/')}/chat/completions",
                data=data,
                headers={"Content-Type": "application/json", "Authorization": "Bearer magpie"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw = (body["choices"][0]["message"].get("content") or "").strip()
            # Parse JSON (including fenced or embedded {"label": ...}) or fallback
            label = None
            import re as _re
            m_json = _re.search(r'\{\s*"label"\s*:\s*"(CORRECT|WRONG)"\s*\}', raw, _re.IGNORECASE)
            if m_json:
                label = m_json.group(1).upper()
            if label is None:
                cleaned = raw
                if cleaned.startswith("```"):
                    lines = cleaned.splitlines()
                    cleaned = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
                try:
                    obj = json.loads(cleaned)
                    v = str(obj.get("label", "")).strip().upper()
                    if v in ("CORRECT", "WRONG"):
                        label = v
                except Exception:
                    pass
            if label is None:
                up = raw.upper()
                has_c = "CORRECT" in up
                has_w = "WRONG" in up
                if has_c and not has_w:
                    label = "CORRECT"
                elif has_w and not has_c:
                    label = "WRONG"
            if label is None:
                raise ValueError(f"Unparseable judge output: {raw!r}")
            return {"label": label, "raw": raw, "model": body.get("model", model)}
        except Exception as exc:
            last_err = exc
            time.sleep(min(2 ** attempt, 6))
    raise RuntimeError(f"Judge failed after retries: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--judge-model", default="auto/gpt-5.4-mini")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--arms", nargs="+", default=list(ARMS.keys()))
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "runs/e0-locomo-judge")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "grades.jsonl"

    orig = json.loads(LOCOMO_JSON.read_text())
    qa_map = {}
    for c in orig:
        sid = c["sample_id"]
        for i, q in enumerate(c["qa"]):
            if q["category"] in (1, 2, 3, 4):
                qa_map[f"original-{sid}-{i}"] = q

    assert len(qa_map) == 1540, f"Expected 1540 Cat 1-4 questions, got {len(qa_map)}"

    # Load cache
    cache: dict[tuple[str, str], dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cache[(row["arm"], row["task"])] = row

    jobs = []
    for arm in args.arms:
        arm_dir, suffix = ARMS[arm]
        for task, q in sorted(qa_map.items()):
            if (arm, task) in cache:
                continue
            pred_path = arm_dir / "predictions" / f"{task}{suffix}.json"
            grade_path = arm_dir / "grades" / f"{task}{suffix}.json"
            pred = json.loads(pred_path.read_text())
            f1_grade = json.loads(grade_path.read_text())
            jobs.append((arm, task, q, pred, f1_grade))

    print(f"Loaded {len(cache)} cached grades; {len(jobs)} pending across arms={args.arms}", flush=True)

    lock = threading.Lock()
    done = 0
    errors = 0
    t0 = time.monotonic()

    def run_one(job):
        arm, task, q, pred, f1_grade = job
        status = pred["status"]
        text = (pred.get("text") or "").strip()
        if status != "answered" or not text:
            rec = {
                "arm": arm,
                "task": task,
                "category": q["category"],
                "status": status,
                "f1": f1_grade["score"],
                "label": "WRONG",
                "score": 0,
                "judge_model": "auto-non-answered",
            }
            return rec
        res = call_judge(args.base_url, args.judge_model, q["question"], str(q.get("answer", "")), text)
        return {
            "arm": arm,
            "task": task,
            "category": q["category"],
            "status": status,
            "f1": f1_grade["score"],
            "label": res["label"],
            "score": 1 if res["label"] == "CORRECT" else 0,
            "judge_model": res["model"],
        }

    if jobs:
        with cache_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_one, j) for j in jobs]
            for f in as_completed(futs):
                try:
                    rec = f.result()
                    with lock:
                        cache[(rec["arm"], rec["task"])] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if done % 200 == 0 or done == len(jobs):
                            dt = time.monotonic() - t0
                            print(f"Progress: {done}/{len(jobs)} ({dt:.1f}s, {done/max(dt,0.1):.1f} q/s)", flush=True)
                except Exception as exc:
                    with lock:
                        errors += 1
                        print(f"ERROR ({errors}): {exc}", flush=True)

    # Summarize
    report = {
        "protocol": "LoCoMo J-protocol (Cat 1-4, n=1540, standard binary LLM-as-a-Judge)",
        "judge_model": args.judge_model,
        "errors": errors,
        "arms": {},
    }
    for arm in args.arms:
        rows = [cache[(arm, t)] for t in sorted(qa_map) if (arm, t) in cache]
        n = len(rows)
        k = sum(r["score"] for r in rows)
        ans_rows = [r for r in rows if r["status"] == "answered"]
        k_ans = sum(r["score"] for r in ans_rows)
        by_cat = {}
        for c in (1, 2, 3, 4):
            sub = [r for r in rows if r["category"] == c]
            kc = sum(r["score"] for r in sub)
            by_cat[f"cat{c}"] = {
                "n": len(sub),
                "correct": kc,
                "accuracy": round(kc / len(sub), 4) if sub else 0.0,
                "wilson95": list(wilson_ci(kc, len(sub))),
                "meanF1": round(sum(r["f1"] for r in sub) / len(sub), 4) if sub else 0.0,
            }
        report["arms"][arm] = {
            "n": n,
            "correct": k,
            "accuracy": round(k / n, 4) if n else 0.0,
            "wilson95": list(wilson_ci(k, n)),
            "answered_n": len(ans_rows),
            "answered_accuracy": round(k_ans / len(ans_rows), 4) if ans_rows else 0.0,
            "meanF1_cat1_4": round(sum(r["f1"] for r in rows) / n, 4) if n else 0.0,
            "by_category": by_cat,
        }

    report_path = args.out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
