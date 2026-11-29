#!/usr/bin/env python3
"""T1-A: LoCoMo E2+ (16 kB + Rule-based Relative Time Normalization + Selective Sub-query Decomposition).

Zero LLM write-time cost. Reuses runs/e2-m-hybrid/embeddings_cache.npz.
Evaluates full Cat 1-4 (n=1,540) with catsco/deepseek-flash + openrouter/qwen/qwen3.8-max.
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
import run_e2 as e2  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "locomo"

MULTIHOP_TRIGGER = re.compile(
    r"\b(both|all|how many|how long|how often|compare|before|after|since|until|between|"
    r"first|last|order|sequence|activities|places|hobbies|events|reasons|things|times|"
    r"moved|changed|different|would|could|likely|why)\b",
    re.IGNORECASE,
)

DECOMPOSE_SYSTEM = (
    "You decompose a multi-hop or temporal question about a conversation into 2 to 3 short, distinct "
    "keyword search queries to retrieve every piece of evidence needed. "
    "Keep names and key entities. Output ONLY a JSON array of 2-3 short strings."
)

WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def parse_locomo_date(dt_str: str) -> datetime | None:
    try:
        return datetime.strptime(dt_str.strip(), "%I:%M %p on %d %B, %Y")
    except Exception:
        return None


def annotate_relative_time(text: str, dt: datetime | None) -> str:
    """Zero-LLM rule-based relative time hints appended cleanly without altering original text."""
    if dt is None:
        return text
    low = text.lower()
    hints = []
    if re.search(r"\byesterday\b", low):
        hints.append(f"yesterday={(dt - timedelta(days=1)).strftime('%d %B %Y')}")
    if re.search(r"\btomorrow\b", low):
        hints.append(f"tomorrow={(dt + timedelta(days=1)).strftime('%d %B %Y')}")
    if re.search(r"\blast week\b", low):
        hints.append(f"last week≈{(dt - timedelta(days=7)).strftime('%d %B %Y')}")
    if re.search(r"\bnext week\b", low):
        hints.append(f"next week≈{(dt + timedelta(days=7)).strftime('%d %B %Y')}")
    if re.search(r"\blast month\b", low):
        m = dt.month - 1 or 12
        y = dt.year - (1 if dt.month == 1 else 0)
        hints.append(f"last month={datetime(y, m, 1).strftime('%B %Y')}")
    if re.search(r"\bnext month\b", low):
        m = (dt.month % 12) + 1
        y = dt.year + (1 if dt.month == 12 else 0)
        hints.append(f"next month={datetime(y, m, 1).strftime('%B %Y')}")
    if re.search(r"\blast year\b", low):
        hints.append(f"last year={dt.year - 1}")
    for m_wd in re.finditer(r"\blast (monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low):
        wd = WEEKDAYS[m_wd.group(1)]
        diff = (dt.weekday() - wd) % 7
        diff = diff if diff > 0 else 7
        hints.append(f"last {m_wd.group(1)}={(dt - timedelta(days=diff)).strftime('%d %B %Y')}")
    if not hints:
        return text
    return f"{text} [Date hints: {'; '.join(hints[:3])}]"


def decompose_query(base_url: str, model: str, question: str) -> list[str]:
    try:
        raw, _ = e2.call_chat(
            base_url,
            model,
            [{"role": "system", "content": DECOMPOSE_SYSTEM}, {"role": "user", "content": question}],
            max_tokens=150,
            reasoning_effort="none",
            timeout=30,
        )
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if m:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                return [str(x).strip() for x in arr if str(x).strip()][:3]
    except Exception:
        pass
    return []


def retrieve_t1(
    question: str,
    q_vec: np.ndarray,
    sub_queries: list[str],
    sub_vecs: np.ndarray | None,
    turns: list[dict],
    turn_vecs: np.ndarray,
    bm25: e2.BM25Index,
    budget_bytes: int,
) -> tuple[str, set[str]]:
    n = len(turns)
    k_rrf = 40.0

    # Primary query RRF
    d0 = turn_vecs @ q_vec
    b0 = bm25.score(e2.tokenize(question))
    rd0 = np.empty(n, dtype=np.int32); rd0[np.argsort(-d0)] = np.arange(n)
    rb0 = np.empty(n, dtype=np.int32); rb0[np.argsort(-b0)] = np.arange(n)
    rrf = 1.0 / (k_rrf + rd0) + 0.85 / (k_rrf + rb0)

    # Sub-query RRF fusion (gives multi-hop second-hop turns a dedicated lane)
    if sub_queries and sub_vecs is not None and len(sub_vecs) == len(sub_queries):
        w_sub = 0.55 / len(sub_queries)
        for sq, sv in zip(sub_queries, sub_vecs):
            ds = turn_vecs @ sv
            bs = bm25.score(e2.tokenize(sq))
            rds = np.empty(n, dtype=np.int32); rds[np.argsort(-ds)] = np.arange(n)
            rbs = np.empty(n, dtype=np.int32); rbs[np.argsort(-bs)] = np.arange(n)
            rrf += w_sub * (1.0 / (k_rrf + rds) + 0.85 / (k_rrf + rbs))

    # Date probe
    q_low = (question + " " + " ".join(sub_queries)).lower()
    q_months = {e2.MONTHS[w] for w in re.findall(r"[a-z]+", q_low) if w in e2.MONTHS}
    q_years = set(re.findall(r"\b20\d{2}\b", q_low))
    if q_months or q_years:
        probe = np.zeros(n, dtype=np.float32)
        for i, tr in enumerate(turns):
            dt_low = tr["date_time"].lower()
            if any(m in dt_low for m in q_months):
                probe[i] += 1.0
            if any(y in dt_low for y in q_years):
                probe[i] += 0.5
        rrf += 0.008 * probe

    ranked = np.argsort(-rrf).tolist()
    selected: set[int] = set()
    used_bytes = 0
    for idx in ranked:
        snum = turns[idx]["session_num"]
        block = [b for b in (idx - 1, idx, idx + 1) if 0 <= b < n and turns[b]["session_num"] == snum]
        new_items = [b for b in block if b not in selected]
        if not new_items:
            continue
        add_bytes = sum(len((turns[b]["render_t1"] + "\n").encode("utf-8")) for b in new_items)
        if used_bytes + add_bytes <= budget_bytes:
            selected.update(new_items)
            used_bytes += add_bytes
        elif idx not in selected:
            cb = len((turns[idx]["render_t1"] + "\n").encode("utf-8"))
            if used_bytes + cb <= budget_bytes:
                selected.add(idx)
                used_bytes += cb
        if budget_bytes - used_bytes < 140:
            break

    ordered = sorted(selected)
    lines, last_sess = [], None
    for idx in ordered:
        tr = turns[idx]
        if tr["session_num"] != last_sess:
            if lines:
                lines.append("")
            lines.append(f"=== Session {tr['session_num']} ({tr['date_time']}) ===")
            last_sess = tr["session_num"]
        lines.append(f"{tr['speaker']}: {tr['text_t1']}")
    ctx = "\n".join(lines)
    while len(ctx.encode("utf-8")) > budget_bytes and ordered:
        ordered.pop()
        ctx = "\n".join(turns[i]["render_t1"] for i in ordered)
    return ctx, {turns[i]["dia_id"] for i in ordered}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-bytes", type=int, default=16384)
    ap.add_argument("--base-url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--embed-model", default="openrouter/qwen/qwen3-embedding-8b")
    ap.add_argument("--answer-model", default="catsco/deepseek-flash")
    ap.add_argument("--judge-model", default="openrouter/qwen/qwen3.8-max")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--judge-workers", type=int, default=24)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    orig = json.loads(e2.LOCOMO_JSON.read_text())
    npz = np.load(ROOT / "runs/e2-m-hybrid/embeddings_cache.npz")
    turn_vecs_all, q_vecs_all = npz["turn_vecs"], npz["q_vecs"]

    conv_turns, conv_slices, qa_items = {}, {}, []
    offset = 0
    for c in orig:
        sid = c["sample_id"]
        turns = e2.extract_turns(c)
        for tr in turns:
            dt = parse_locomo_date(tr["date_time"])
            tr["text_t1"] = annotate_relative_time(tr["text"], dt)
            tr["render_t1"] = f"[{tr['date_time']}] {tr['speaker']}: {tr['text_t1']}"
        conv_turns[sid] = turns
        conv_slices[sid] = (offset, offset + len(turns))
        offset += len(turns)
        for i, q in enumerate(c["qa"]):
            if q["category"] in (1, 2, 3, 4):
                qa_items.append({
                    "task": f"original-{sid}-{i}",
                    "sample_id": sid,
                    "qa": q,
                    "question": q["question"],
                    "answer": str(q.get("answer", "")),
                    "category": q["category"],
                    "evidence": q.get("evidence", []),
                })

    conv_bm25 = {sid: e2.BM25Index([e2.tokenize(t["embed_text"]) for t in turns]) for sid, turns in conv_turns.items()}

    # Step 1: Selective decomposition for triggered questions (cached)
    decomp_path = OUT / "decompositions.jsonl"
    decomp_map: dict[str, list[str]] = {}
    if decomp_path.exists():
        for l in decomp_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                decomp_map[r["task"]] = r["sub_queries"]

    triggered = [it for it in qa_items if MULTIHOP_TRIGGER.search(it["question"])]
    pending_d = [it for it in triggered if it["task"] not in decomp_map]
    print(f"Selective decomposition triggered on {len(triggered)}/{len(qa_items)} ({len(triggered)/len(qa_items):.1%}); pending={len(pending_d)}", flush=True)

    if pending_d:
        lock = threading.Lock()
        with decomp_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(decompose_query, args.base_url, args.answer_model, it["question"]): it for it in pending_d}
            done = 0
            for f in as_completed(futs):
                it = futs[f]
                sqs = f.result()
                with lock:
                    decomp_map[it["task"]] = sqs
                    fout.write(json.dumps({"task": it["task"], "sub_queries": sqs}, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 150 == 0 or done == len(pending_d):
                        print(f"  Decomposed {done}/{len(pending_d)}", flush=True)

    # Step 2: Embed all unique sub-queries (cached)
    sub_emb_path = OUT / "sub_embeddings.npz"
    all_subs = []
    sub_slices: dict[str, tuple[int, int]] = {}
    for it in qa_items:
        sqs = decomp_map.get(it["task"], [])
        if sqs:
            s0 = len(all_subs)
            all_subs.extend(sqs)
            sub_slices[it["task"]] = (s0, len(all_subs))

    if sub_emb_path.exists() and len(np.load(sub_emb_path)["sub_vecs"]) == len(all_subs):
        sub_vecs_all = np.load(sub_emb_path)["sub_vecs"]
        print(f"Loaded cached sub-query embeddings: {sub_vecs_all.shape}", flush=True)
    else:
        print(f"Embedding {len(all_subs)} sub-queries...", flush=True)
        sub_vecs_all = e2.embed_texts(args.base_url, args.embed_model, all_subs) if all_subs else np.zeros((0, 4096), dtype=np.float32)
        np.savez_compressed(sub_emb_path, sub_vecs=sub_vecs_all)

    # Check offline recall
    all_hit, with_ev = 0, 0
    ch, ct = collections.Counter(), collections.Counter()
    contexts = {}
    all_ev_flags = {}
    for qi, it in enumerate(qa_items):
        sid = it["sample_id"]
        s0, s1 = conv_slices[sid]
        sqs = decomp_map.get(it["task"], [])
        svecs = sub_vecs_all[sub_slices[it["task"]][0]:sub_slices[it["task"]][1]] if it["task"] in sub_slices else None
        ctx, deliv = retrieve_t1(it["question"], q_vecs_all[qi], sqs, svecs, conv_turns[sid], turn_vecs_all[s0:s1], conv_bm25[sid], args.budget_bytes)
        contexts[it["task"]] = ctx
        flat_ev = [p for e in it["evidence"] for p in re.split(r"[;,\s]+", e.strip()) if p]
        if flat_ev:
            with_ev += 1; ct[it["category"]] += 1
            hit = all(e in deliv for e in flat_ev)
            all_ev_flags[it["task"]] = hit
            if hit: all_hit += 1; ch[it["category"]] += 1
        else:
            all_ev_flags[it["task"]] = None
    cats = ", ".join(f"cat{c}={ch[c]/ct[c]:.1%}" for c in (1, 2, 3, 4))
    print(f"[T1-A Offline Recall @ {args.budget_bytes} B] all_ev={all_hit}/{with_ev} ({all_hit/with_ev:.1%}) | {cats}", flush=True)

    # Step 3: Generate answers
    pred_path = OUT / f"preds_t1_b{args.budget_bytes}.jsonl"
    f1_fn = e2.upstream_f1()
    preds: dict[str, dict] = {}
    if pred_path.exists():
        for l in pred_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                preds[r["task"]] = r

    pending_p = [it for it in qa_items if it["task"] not in preds]
    print(f"Generating T1-A answers: {len(preds)} cached, {len(pending_p)} pending", flush=True)
    if pending_p:
        lock = threading.Lock()
        done, errs, t0 = 0, 0, time.monotonic()

        def gen_one(it):
            ctx = contexts[it["task"]]
            user_msg = f"Conversation excerpts:\n{ctx}\n\nQuestion: {it['question']}\nAnswer concisely:"
            ans, usage = e2.call_chat(
                args.base_url,
                args.answer_model,
                [{"role": "system", "content": e2.ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
                max_tokens=1024,
                reasoning_effort="low",
                timeout=90,
            )
            return {
                "task": it["task"],
                "category": it["category"],
                "answer": ans,
                "f1": f1_fn(it["qa"], ans) if ans else 0.0,
                "all_ev": all_ev_flags[it["task"]],
                "ctx_bytes": len(ctx.encode("utf-8")),
                "decomposed": bool(decomp_map.get(it["task"])),
                "usage": usage,
            }

        with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(gen_one, it) for it in pending_p]
            for f in as_completed(futs):
                try:
                    rec = f.result()
                    with lock:
                        preds[rec["task"]] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if done % 150 == 0 or done == len(pending_p):
                            dt = time.monotonic() - t0
                            print(f"  [gen] {done}/{len(pending_p)} ({dt:.1f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        errs += 1
                        print(f"  [gen ERR {errs}]: {exc}", flush=True)

    # Step 4: Judge with E0/E2-identical openrouter/qwen/qwen3.8-max
    sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
    import judge_e2 as je  # noqa: E402

    judged_path = OUT / f"judged_t1_b{args.budget_bytes}.jsonl"
    judged: dict[str, dict] = {}
    if judged_path.exists():
        for l in judged_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                judged[r["task"]] = r

    pending_j = [it for it in qa_items if it["task"] in preds and it["task"] not in judged]
    print(f"Judging T1-A: {len(judged)} cached, {len(pending_j)} pending", flush=True)
    if pending_j:
        lock = threading.Lock()
        done = 0

        def j_one(it):
            p = preds[it["task"]]
            ans = (p.get("answer") or "").strip()
            lbl = je.call_judge(args.base_url, args.judge_model, it["question"], it["answer"], ans) if ans else "WRONG"
            return dict(p, label=lbl, score=1 if lbl == "CORRECT" else 0, judge_model=args.judge_model)

        with judged_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            futs = [pool.submit(j_one, it) for it in pending_j]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    judged[rec["task"]] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 200 == 0 or done == len(pending_j):
                        print(f"  [judge] {done}/{len(pending_j)}", flush=True)

    rows = [judged[it["task"]] for it in qa_items if it["task"] in judged]
    n = len(rows)
    k = sum(r["score"] for r in rows)
    ev_rows = [r for r in rows if r.get("all_ev") is not None]
    by_cat = {}
    for c in (1, 2, 3, 4):
        sub = [r for r in rows if r["category"] == c]
        kc = sum(r["score"] for r in sub)
        by_cat[f"cat{c}"] = {
            "n": len(sub), "correct": kc,
            "accuracy": round(kc / len(sub), 4) if sub else 0.0,
            "wilson95": list(e2.wilson_ci(kc, len(sub))),
            "meanF1": round(sum(r["f1"] for r in sub) / len(sub), 4) if sub else 0.0,
        }
    report = {
        "experiment": f"T1-A LoCoMo E2+ (budget={args.budget_bytes} B + relative-time hints + selective sub-query decomposition)",
        "answer_model": args.answer_model,
        "judge_model": args.judge_model,
        "decomposed_rate": round(len(triggered) / len(qa_items), 4),
        "n": n, "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "wilson95": list(e2.wilson_ci(k, n)),
        "meanF1_cat1_4": round(sum(r["f1"] for r in rows) / n, 4) if n else 0.0,
        "all_ev_delivered": round(sum(1 for r in ev_rows if r["all_ev"]) / len(ev_rows), 4) if ev_rows else 0.0,
        "by_category": by_cat,
    }
    (OUT / f"report_t1_b{args.budget_bytes}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
