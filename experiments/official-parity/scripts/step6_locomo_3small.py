#!/usr/bin/env python3
"""Step 6: LoCoMo frozen E2 (8 kB) with 100% OpenAI stack:
  - Embeddings: openai/text-embedding-3-small (eliminates 8B-embedding confounder vs Mem0/EverMemOS)
  - Reader:     openai/gpt-4o-mini-2024-07-18 (temperature=0, verbatim 'No information available.')
  - Judge:      openai/gpt-4o-mini-2024-07-18 (Mem0 J-protocol on Cat 1-4 n=1,540; upstream scorer on Cat 5 n=446)

Asserts pinned model snapshot on every response and tracks exact USD spend.
"""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import pathlib
import re
import sys
import threading
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runs/e2-m-hybrid"))
import run_e2 as e2  # noqa: E402

BASE_URL = "http://127.0.0.1:3425/v1"
EMBED_MODEL = "openai/text-embedding-3-small"
READER_MODEL = "openai/gpt-4o-mini-2024-07-18"
JUDGE_MODEL = "openai/gpt-4o-mini-2024-07-18"

# Official OpenAI pricing per 1M tokens
PRICE_EMBED = 0.02
PRICE_MINI_IN = 0.15
PRICE_MINI_CACHED = 0.075
PRICE_MINI_OUT = 0.60

MEM0_J_PROMPT = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact(a: dict[str, int], b: dict[str, int]) -> dict:
    keys = sorted(set(a) & set(b))
    b_only = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
    c_only = sum(1 for k in keys if a[k] == 0 and b[k] == 1)
    n_disc = b_only + c_only
    p = 1.0 if n_disc == 0 else min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(min(b_only, c_only) + 1)) / (2 ** n_disc))
    return {"n": len(keys), "first_only": b_only, "second_only": c_only, "exact_p": p}


def usd_mini(usage: dict) -> float:
    pt = int(usage.get("prompt_tokens", 0) or 0)
    ct = int(usage.get("completion_tokens", 0) or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    uncached = max(0, pt - cached)
    return (uncached * PRICE_MINI_IN + cached * PRICE_MINI_CACHED + ct * PRICE_MINI_OUT) / 1e6


def call_pinned_chat(model: str, messages: list[dict], max_tokens: int = 256) -> tuple[str, dict, str]:
    payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    data = json.dumps(payload).encode("utf-8")
    pin = model.split("/")[-1]
    last_err = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                f"{BASE_URL}/chat/completions",
                data=data,
                headers={"Content-Type": "application/json", "Authorization": "Bearer magpie"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            actual = str(body.get("model", ""))
            if not actual.endswith(pin):
                raise RuntimeError(f"Model substitution detected: wanted *{pin}, got {actual}")
            txt = (body["choices"][0]["message"].get("content") or "").strip()
            return txt, body.get("usage") or {}, str(body.get("system_fingerprint") or "")
        except Exception as exc:
            last_err = exc
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"Chat failed: {last_err}")


def embed_3small(texts: list[str], batch_size: int = 128, workers: int = 8) -> tuple[np.ndarray, float]:
    batches = [(i, texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
    results: dict[int, list] = {}
    total_toks = 0
    lock = threading.Lock()

    def do_b(start: int, batch: list[str]):
        data = json.dumps({"model": EMBED_MODEL, "input": batch}).encode("utf-8")
        last_err = None
        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    f"{BASE_URL}/embeddings",
                    data=data,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer magpie"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                if "text-embedding-3-small" not in str(body.get("model", "")):
                    raise RuntimeError(f"Unexpected embed model: {body.get('model')}")
                items = sorted(body["data"], key=lambda x: x["index"])
                toks = int((body.get("usage") or {}).get("total_tokens", 0) or 0)
                return start, [it["embedding"] for it in items], toks
            except Exception as exc:
                last_err = exc
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"Embed failed: {last_err}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(do_b, s, b) for s, b in batches]
        for f in as_completed(futs):
            s, embs, toks = f.result()
            with lock:
                results[s] = embs
                total_toks += toks

    vecs = []
    for s, _ in batches:
        vecs.extend(results[s])
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.where(norms == 0, 1.0, norms)
    return arr, (total_toks * PRICE_EMBED) / 1e6


def main():
    orig = json.loads(e2.LOCOMO_JSON.read_text())
    conv_turns, conv_slices, all_turn_texts = {}, {}, []
    qa_items = []
    for c in orig:
        sid = c["sample_id"]
        turns = e2.extract_turns(c)
        conv_turns[sid] = turns
        s0 = len(all_turn_texts)
        all_turn_texts.extend([t["embed_text"] for t in turns])
        conv_slices[sid] = (s0, len(all_turn_texts))
        for i, q in enumerate(c["qa"]):
            qa_items.append({
                "task": f"original-{sid}-{i}",
                "sample_id": sid,
                "qa": q,
                "question": q["question"],
                "answer": str(q.get("answer", "")),
                "category": q["category"],
                "evidence": q.get("evidence", []),
            })

    emb_path = OUT / "locomo_emb_3small.npz"
    embed_usd = 0.0
    if emb_path.exists():
        npz = np.load(emb_path)
        turn_vecs_all, q_vecs_all = npz["turn_vecs"], npz["q_vecs"]
        print(f"Loaded cached 3-small embeddings: turns={turn_vecs_all.shape}, q={q_vecs_all.shape}", flush=True)
    else:
        print(f"Embedding {len(all_turn_texts)} turns + {len(qa_items)} questions via {EMBED_MODEL}...", flush=True)
        turn_vecs_all, u1 = embed_3small(all_turn_texts)
        q_vecs_all, u2 = embed_3small([it["question"] for it in qa_items])
        embed_usd = u1 + u2
        np.savez_compressed(emb_path, turn_vecs=turn_vecs_all, q_vecs=q_vecs_all)
        print(f"Saved {emb_path} (embed cost=${embed_usd:.4f})", flush=True)

    conv_bm25 = {sid: e2.BM25Index([e2.tokenize(t["embed_text"]) for t in turns]) for sid, turns in conv_turns.items()}

    # Generate all 1,986 answers with frozen E2 8 kB + gpt-4o-mini-2024-07-18
    pred_path = OUT / "preds_gpt4omini_e2_8k_3small.jsonl"
    preds = {}
    if pred_path.exists():
        for l in pred_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                preds[r["task"]] = r

    pending = [(qi, it) for qi, it in enumerate(qa_items) if it["task"] not in preds]
    print(f"Step 6 gen: {len(preds)} cached, {len(pending)} pending", flush=True)
    gen_usd = sum(r.get("usd", 0.0) for r in preds.values())
    lock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def gen_one(qi_it):
        qi, it = qi_it
        sid = it["sample_id"]
        s0, s1 = conv_slices[sid]
        ctx, deliv = e2.retrieve_hybrid(it["question"], q_vecs_all[qi], conv_turns[sid], turn_vecs_all[s0:s1], conv_bm25[sid], 8192)
        user_msg = f"Conversation excerpts:\n{ctx}\n\nQuestion: {it['question']}\nAnswer concisely:"
        ans, usage, fp = call_pinned_chat(
            READER_MODEL,
            [{"role": "system", "content": e2.ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
            max_tokens=256,
        )
        flat_ev = [p for e in it["evidence"] for p in re.split(r"[;,\s]+", e.strip()) if p]
        all_ev = all(e in deliv for e in flat_ev) if flat_ev else None
        return {
            "task": it["task"], "category": it["category"], "answer": ans,
            "all_ev": all_ev, "ctx_bytes": len(ctx.encode("utf-8")),
            "usd": usd_mini(usage), "usage": usage, "system_fingerprint": fp,
        }

    if pending:
        with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=24) as pool:
            futs = [pool.submit(gen_one, x) for x in pending]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    preds[rec["task"]] = rec
                    gen_usd += rec["usd"]
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 300 == 0 or done == len(pending):
                        print(f"  [gen] {done}/{len(pending)} ({time.monotonic()-t0:.1f}s, gen_usd=${gen_usd:.3f})", flush=True)

    # Judge Cat 1-4 (n=1,540) with gpt-4o-mini-2024-07-18 Mem0 J-protocol
    judge_path = OUT / "judged_gpt4omini_e2_8k_3small.jsonl"
    judged = {}
    if judge_path.exists():
        for l in judge_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                judged[r["task"]] = r

    cat14 = [it for it in qa_items if it["category"] in (1, 2, 3, 4)]
    pending_j = [it for it in cat14 if it["task"] not in judged]
    print(f"Step 6 judge: {len(judged)} cached, {len(pending_j)} pending", flush=True)
    judge_usd = sum(r.get("usd", 0.0) for r in judged.values())
    parse_failures = 0

    def judge_one(it):
        ans = (preds[it["task"]].get("answer") or "").strip()
        if not ans:
            return {"task": it["task"], "category": it["category"], "label": "WRONG", "score": 0, "usd": 0.0, "parse_ok": True}
        prompt = MEM0_J_PROMPT.format(question=it["question"], gold_answer=it["answer"], generated_answer=ans)
        raw, usage, _ = call_pinned_chat(JUDGE_MODEL, [{"role": "user", "content": prompt}], max_tokens=100)
        m = re.search(r'"label"\s*:\s*"(CORRECT|WRONG)"', raw, re.IGNORECASE)
        parse_ok = True
        if m:
            lbl = m.group(1).upper()
        else:
            up = raw.upper()
            if "CORRECT" in up and "WRONG" not in up:
                lbl = "CORRECT"
            elif "WRONG" in up and "CORRECT" not in up:
                lbl = "WRONG"
            else:
                lbl = "WRONG"
                parse_ok = False
        return {"task": it["task"], "category": it["category"], "label": lbl, "score": 1 if lbl == "CORRECT" else 0, "usd": usd_mini(usage), "parse_ok": parse_ok}

    if pending_j:
        done_j = 0
        with judge_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=24) as pool:
            futs = [pool.submit(judge_one, it) for it in pending_j]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    judged[rec["task"]] = rec
                    judge_usd += rec["usd"]
                    if not rec["parse_ok"]:
                        parse_failures += 1
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_j += 1
                    if done_j % 300 == 0 or done_j == len(pending_j):
                        print(f"  [judge] {done_j}/{len(pending_j)} (judge_usd=${judge_usd:.3f})", flush=True)

    # Cat 5 scoring (upstream literal abstention)
    cat5 = [it for it in qa_items if it["category"] == 5]
    c5_ok = sum(
        1 for it in cat5
        if ("no information available" in preds[it["task"]]["answer"].lower() or "not mentioned" in preds[it["task"]]["answer"].lower())
    )

    # Compare vs qwen3-embedding-8b gpt4omini_e2_8k
    qwen_emb_scores = {}
    for l in (OUT / "judge_grades_locomo.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if (r.get("arm") or r.get("system")) == "gpt4omini_e2_8k":
                qwen_emb_scores[r["task"]] = r["score"]
    oai_emb_scores = {t: r["score"] for t, r in judged.items()}

    rows = [judged[it["task"]] for it in cat14]
    k = sum(r["score"] for r in rows)
    ev_rows = [preds[it["task"]] for it in cat14 if preds[it["task"]].get("all_ev") is not None]
    by_cat = {}
    for c in (1, 2, 3, 4):
        sub = [r for r in rows if r["category"] == c]
        kc = sum(r["score"] for r in sub)
        by_cat[f"cat{c}"] = {"n": len(sub), "correct": kc, "accuracy": round(kc / len(sub), 4), "wilson95": wilson_ci(kc, len(sub))}

    report = {
        "experiment": "Step 6: LoCoMo frozen E2 (8 kB) 100% OpenAI stack (text-embedding-3-small + gpt-4o-mini-2024-07-18 reader & judge)",
        "embed_model": EMBED_MODEL,
        "reader_model": READER_MODEL,
        "judge_model": JUDGE_MODEL,
        "budget_bytes": 8192,
        "cat1_4": {
            "n": len(rows), "correct": k, "accuracy": round(k / len(rows), 4),
            "wilson95": wilson_ci(k, len(rows)),
            "all_ev_delivered": round(sum(1 for r in ev_rows if r["all_ev"]) / len(ev_rows), 4),
            "parse_failures": parse_failures,
            "by_category": by_cat,
            "mcnemar_vs_qwen3_emb_8b_82_34": mcnemar_exact(oai_emb_scores, qwen_emb_scores),
        },
        "cat5_adversarial": {
            "n": len(cat5), "correct": c5_ok, "accuracy": round(c5_ok / len(cat5), 4),
            "wilson95": wilson_ci(c5_ok, len(cat5)),
        },
        "spend_usd": {
            "embed": round(embed_usd, 4),
            "gen": round(gen_usd, 4),
            "judge": round(judge_usd, 4),
            "total": round(embed_usd + gen_usd + judge_usd, 4),
        },
    }
    (OUT / "locomo_gpt4omini_3small_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
