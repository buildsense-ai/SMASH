#!/usr/bin/env python3
"""Score any unjudged rows in runs/e2-m-hybrid/preds_<tag>.jsonl using E0-identical LLM-as-a-Judge."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import pathlib
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOCOMO_JSON = ROOT / "runs" / "locomo-data" / "original" / "data" / "locomo10.json"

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


def call_judge(base_url: str, model: str, question: str, gold: str, pred: str) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": JUDGE_PROMPT.format(question=question, gold_answer=gold, generated_answer=pred)}],
        "temperature": 0,
        "max_tokens": 600,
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
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw = (body["choices"][0]["message"].get("content") or "").strip()
            import re as _re
            m_json = _re.search(r'\{\s*"label"\s*:\s*"(CORRECT|WRONG)"\s*\}', raw, _re.IGNORECASE)
            if m_json:
                return m_json.group(1).upper()
            cleaned = raw
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                cleaned = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
            try:
                v = str(json.loads(cleaned).get("label", "")).strip().upper()
                if v in ("CORRECT", "WRONG"):
                    return v
            except Exception:
                pass
            up = raw.upper()
            if "CORRECT" in up and "WRONG" not in up:
                return "CORRECT"
            if "WRONG" in up and "CORRECT" not in up:
                return "WRONG"
            raise ValueError(f"Unparseable judge output: {raw!r}")
        except Exception as exc:
            last_err = exc
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Judge failed: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=pathlib.Path, default=ROOT / "runs/e2-m-hybrid/preds_b8192.jsonl")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs/e2-m-hybrid/judged_b8192.jsonl")
    ap.add_argument("--report", type=pathlib.Path, default=ROOT / "runs/e2-m-hybrid/report_b8192.json")
    ap.add_argument("--base-url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--judge-model", default="openrouter/qwen/qwen3.8-max")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    orig = json.loads(LOCOMO_JSON.read_text())
    qa_map = {f"original-{c['sample_id']}-{i}": q for c in orig for i, q in enumerate(c["qa"]) if q["category"] in (1, 2, 3, 4)}

    preds = {}
    for line in args.preds.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            preds[r["task"]] = r

    judged = {}
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                judged[r["task"]] = r

    # Pre-seed rows that already had a score in preds
    todo = []
    for t, r in preds.items():
        if t in judged:
            continue
        if r.get("score") is not None:
            judged[t] = r
        else:
            todo.append(r)

    print(f"Preds={len(preds)}, already judged={len(judged)}, to judge={len(todo)}", flush=True)
    lock = threading.Lock()
    done = 0

    def do_one(r):
        q = qa_map[r["task"]]
        ans = (r.get("answer") or "").strip()
        label = call_judge(args.base_url, args.judge_model, q["question"], str(q.get("answer", "")), ans) if ans else "WRONG"
        out_r = dict(r, label=label, score=1 if label == "CORRECT" else 0, judge_model=args.judge_model)
        return out_r

    if todo:
        with args.out.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(do_one, r) for r in todo]
            for f in as_completed(futs):
                res = f.result()
                with lock:
                    judged[res["task"]] = res
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 100 == 0 or done == len(todo):
                        print(f"Judged {done}/{len(todo)}", flush=True)

    rows = list(judged.values())
    n = len(rows)
    k = sum(r["score"] for r in rows)
    ev_rows = [r for r in rows if r.get("all_ev") is not None]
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
    report = {
        "n": n,
        "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "wilson95": list(wilson_ci(k, n)),
        "meanF1_cat1_4": round(sum(r["f1"] for r in rows) / n, 4) if n else 0.0,
        "all_ev_delivered": round(sum(1 for r in ev_rows if r["all_ev"]) / len(ev_rows), 4) if ev_rows else 0.0,
        "judge_model": args.judge_model,
        "by_category": by_cat,
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
