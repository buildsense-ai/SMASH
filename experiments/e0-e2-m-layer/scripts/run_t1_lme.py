#!/usr/bin/env python3
"""T1-B: LongMemEval-S heldout100 E2+ (16 kB + Rule-based Relative Time Hints + Selective Sub-query Decomposition).

Reuses runs/e2-longmemeval/emb_cache/*.npz (100/100 cached).
Evaluates with catsco/deepseek-flash + 3-pass majority openrouter/qwen/qwen4-max.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import json
import pathlib
import re
import sys
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs" / "e2-longmemeval"))
import run_e2 as e2  # noqa: E402
import run_e2_lme as lme  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "longmemeval"

TEMPORAL_MS_TRIGGER = re.compile(
    r"\b(how many|how much|how long|how old|how often|when|what (date|day|time|year|month|week)|"
    r"first|last|before|after|earlier|later|ago|since|until|between|order|sequence|"
    r"most recent(ly)?|previous(ly)?|in total|total|combined|altogether|days?|weeks?|months?|years?|"
    r"all|both|every|list|compare|difference|different)\b",
    re.IGNORECASE,
)

DECOMPOSE_SYSTEM = (
    "You decompose a user's question about their past conversations into 2 to 4 short, distinct "
    "keyword search queries so that every relevant event, update, or entity across different sessions is retrieved. "
    "Output ONLY a JSON array of 2-4 short strings."
)


def annotate_lme_time(text: str, dt: datetime) -> str:
    low = text.lower()
    hints = []
    if re.search(r"\byesterday\b", low):
        hints.append(f"yesterday={(dt - timedelta(days=1)).strftime('%Y-%m-%d')}")
    if re.search(r"\btomorrow\b", low):
        hints.append(f"tomorrow={(dt + timedelta(days=1)).strftime('%Y-%m-%d')}")
    if re.search(r"\blast week\b", low):
        hints.append(f"last week≈{(dt - timedelta(days=7)).strftime('%Y-%m-%d')}")
    if re.search(r"\bnext week\b", low):
        hints.append(f"next week≈{(dt + timedelta(days=7)).strftime('%Y-%m-%d')}")
    if not hints:
        return text
    return f"{text} [Date hints: {'; '.join(hints[:2])}]"


def decompose(base_url: str, model: str, question: str) -> list[str]:
    try:
        raw, _ = e2.call_chat(
            base_url,
            model,
            [{"role": "system", "content": DECOMPOSE_SYSTEM}, {"role": "user", "content": question}],
            max_tokens=160,
            reasoning_effort="none",
            timeout=30,
        )
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if m:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                return [str(x).strip() for x in arr if str(x).strip()][:4]
    except Exception:
        pass
    return []


def retrieve_lme_t1(
    question: str,
    qdate: datetime,
    q_vec: np.ndarray,
    sub_queries: list[str],
    sub_vecs: np.ndarray | None,
    units: list[dict],
    unit_vecs: np.ndarray,
    bm25: e2.BM25Index,
    budget_bytes: int,
) -> str:
    n = len(units)
    k_rrf = 40.0

    d0 = unit_vecs @ q_vec
    b0 = bm25.score(e2.tokenize(question))
    rd0 = np.empty(n, dtype=np.int32); rd0[np.argsort(-d0)] = np.arange(n)
    rb0 = np.empty(n, dtype=np.int32); rb0[np.argsort(-b0)] = np.arange(n)
    rrf = 1.0 / (k_rrf + rd0) + 0.85 / (k_rrf + rb0)

    if sub_queries and sub_vecs is not None and len(sub_vecs) == len(sub_queries):
        w = 0.70 / len(sub_queries)
        for sq, sv in zip(sub_queries, sub_vecs):
            ds = unit_vecs @ sv
            bs = bm25.score(e2.tokenize(sq))
            rds = np.empty(n, dtype=np.int32); rds[np.argsort(-ds)] = np.arange(n)
            rbs = np.empty(n, dtype=np.int32); rbs[np.argsort(-bs)] = np.arange(n)
            rrf += w * (1.0 / (k_rrf + rds) + 0.85 / (k_rrf + rbs))

    probe = lme.date_window_probe(question, qdate, units)
    if np.any(probe > 0):
        rrf += 0.008 * probe

    ranked = np.argsort(-rrf).tolist()
    selected: set[int] = set()
    used_bytes = 0
    for idx in ranked:
        sidx = units[idx]["session_idx"]
        block = [b for b in (idx - 1, idx, idx + 1) if 0 <= b < n and units[b]["session_idx"] == sidx]
        new_items = [b for b in block if b not in selected]
        if not new_items:
            continue
        add_bytes = sum(len((units[b]["render_t1"] + "\n").encode("utf-8")) for b in new_items)
        if used_bytes + add_bytes <= budget_bytes:
            selected.update(new_items)
            used_bytes += add_bytes
        elif idx not in selected:
            cb = len((units[idx]["render_t1"] + "\n").encode("utf-8"))
            if used_bytes + cb <= budget_bytes:
                selected.add(idx)
                used_bytes += cb
        if budget_bytes - used_bytes < 160:
            break

    ordered = sorted(selected)
    lines, last_sess = [], None
    for idx in ordered:
        u = units[idx]
        if u["session_idx"] != last_sess:
            if lines:
                lines.append("")
            lines.append(f"=== Session {u['session_id']} ({u['date_time']}) ===")
            last_sess = u["session_idx"]
        lines.append(f"{u['speaker']}: {u['text_t1']}")
    ctx = "\n".join(lines)
    while len(ctx.encode("utf-8")) > budget_bytes and ordered:
        ordered.pop()
        ctx = "\n".join(units[i]["render_t1"] for i in ordered)
    return ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-bytes", type=int, default=16384)
    ap.add_argument("--base-url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--embed-model", default="openrouter/qwen/qwen3-embedding-8b")
    ap.add_argument("--answer-model", default="catsco/deepseek-flash")
    ap.add_argument("--judge-model", default="openrouter/qwen/qwen4-max")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--judge-workers", type=int, default=10)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    raw_data = json.loads(lme.DATA.read_text())
    by_qid = {c["question_id"]: c for c in raw_data}
    heldout = json.loads(lme.HELDOUT.read_text())["questions"]
    cases = [by_qid[q["question_id"]] for q in heldout]

    emb_dir = ROOT / "runs/e2-longmemeval/emb_cache"
    pred_path = OUT / "preds_t1_heldout100.jsonl"
    preds: dict[str, dict] = {}
    if pred_path.exists():
        for l in pred_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                preds[r["question_id"]] = r

    pending = [c for c in cases if c["question_id"] not in preds]
    print(f"T1-B LongMemEval-S heldout100: {len(preds)} cached, {len(pending)} pending", flush=True)

    lock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def gen_one(c):
        qid = c["question_id"]
        q = c["question"]
        qdate = lme.parse_session_date(c["question_date"])
        units = lme.build_units(c)
        for u in units:
            dt = datetime.strptime(u["date_time"], "%Y-%m-%d %H:%M")
            u["text_t1"] = annotate_lme_time(u["text"], dt)
            u["render_t1"] = f"[{u['date_time']} | session {u['session_id']}] {u['speaker']}: {u['text_t1']}"
        unit_vecs = np.load(emb_dir / f"{qid}.npz")["vecs"]
        bm25 = e2.BM25Index([e2.tokenize(u["embed_text"]) for u in units])

        fired = bool(TEMPORAL_MS_TRIGGER.search(q))
        sub_qs = decompose(args.base_url, args.answer_model, q) if fired else []
        to_embed = [q] + sub_qs
        q_and_sub = e2.embed_texts(args.base_url, args.embed_model, to_embed, batch_size=16, workers=1)
        q_vec = q_and_sub[0]
        sub_vecs = q_and_sub[1:] if sub_qs else None

        ctx = retrieve_lme_t1(q, qdate, q_vec, sub_qs, sub_vecs, units, unit_vecs, bm25, args.budget_bytes)
        user_msg = (
            f"Current date: {qdate.strftime('%Y-%m-%d %H:%M')}\n\n"
            f"Past conversation excerpts:\n{ctx}\n\n"
            f"Question: {q}\nAnswer concisely:"
        )
        ans, usage = e2.call_chat(
            args.base_url,
            args.answer_model,
            [{"role": "system", "content": lme.ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
            max_tokens=1024,
            reasoning_effort="low",
            timeout=90,
        )
        return {
            "question_id": qid,
            "question_type": c["question_type"],
            "is_abs": qid.endswith("_abs"),
            "decomposed": fired,
            "sub_queries": sub_qs,
            "answer": ans,
            "ctx_bytes": len(ctx.encode("utf-8")),
            "usage": usage,
        }

    if pending:
        with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(gen_one, c) for c in pending]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    preds[rec["question_id"]] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 10 == 0 or done == len(pending):
                        print(f"  [gen] {done}/{len(pending)} ({time.monotonic()-t0:.0f}s)", flush=True)

    # 3-pass majority judge via openrouter/qwen/qwen4-max
    grade_path = OUT / "grades_t1_heldout100_3pass.jsonl"
    grades: dict[str, dict] = {}
    if grade_path.exists():
        for l in grade_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                grades[r["question_id"]] = r

    pending_g = [c for c in cases if c["question_id"] in preds and c["question_id"] not in grades]
    print(f"Judging T1-B (3-pass majority): {len(grades)} cached, {len(pending_g)} pending", flush=True)

    def judge_one(c):
        qid = c["question_id"]
        is_abs = qid.endswith("_abs")
        task_type = c["question_type"]
        resp = (preds[qid].get("answer") or "").strip()
        prompt = lme.get_anscheck_prompt(task_type, c["question"], str(c["answer"]), resp, abstention=is_abs)
        votes = []
        for _ in range(3):
            raw, _ = e2.call_chat(
                args.base_url,
                args.judge_model,
                [{"role": "user", "content": prompt}],
                max_tokens=100,
                reasoning_effort="none",
                timeout=45,
            )
            votes.append(1 if raw.strip().lower().startswith("yes") else 0)
        score = 1 if sum(votes) >= 2 else 0
        return {
            "question_id": qid,
            "question_type": task_type,
            "is_abs": is_abs,
            "votes": votes,
            "score": score,
        }

    if pending_g:
        done_g = 0
        with grade_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            futs = [pool.submit(judge_one, c) for c in pending_g]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    grades[rec["question_id"]] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_g += 1
                    if done_g % 10 == 0 or done_g == len(pending_g):
                        print(f"  [judge] {done_g}/{len(pending_g)}", flush=True)

    rows = [grades[c["question_id"]] for c in cases if c["question_id"] in grades]
    n = len(rows); k = sum(r["score"] for r in rows)
    ans_rows = [r for r in rows if not r["is_abs"]]
    groups = {}
    for gname, filt in [
        ("knowledge-update", lambda r: not r["is_abs"] and r["question_type"] == "knowledge-update"),
        ("temporal-reasoning", lambda r: not r["is_abs"] and r["question_type"] == "temporal-reasoning"),
        ("multi-session", lambda r: not r["is_abs"] and r["question_type"] == "multi-session"),
        ("abstention", lambda r: r["is_abs"]),
    ]:
        sub = [r for r in rows if filt(r)]
        kg = sum(r["score"] for r in sub)
        groups[gname] = {"n": len(sub), "correct": kg, "accuracy": round(kg / len(sub), 4) if sub else 0.0, "wilson95": list(e2.wilson_ci(kg, len(sub)))}
    report = {
        "experiment": "T1-B LongMemEval-S heldout100 E2+ (16 kB + relative-time hints + selective sub-query decomposition)",
        "answer_model": args.answer_model,
        "judge_model": args.judge_model,
        "judge_passes": 3,
        "decomposed_count": sum(1 for r in preds.values() if r.get("decomposed")),
        "n": n, "correct": k, "accuracy": round(k / n, 4),
        "wilson95": list(e2.wilson_ci(k, n)),
        "answerable": {"n": len(ans_rows), "correct": sum(r["score"] for r in ans_rows), "accuracy": round(sum(r["score"] for r in ans_rows) / len(ans_rows), 4)},
        "by_group": groups,
    }
    (OUT / "report_t1_heldout100.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
