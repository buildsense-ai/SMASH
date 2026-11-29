#!/usr/bin/env python3
"""E2: Lossless M-layer Hybrid Retrieval Prototype (D-layer untouched) on LoCoMo (Cat 1-4, n=1,540).

Architecture (M-layer only, no Diary summarization):
  1. Turn-level verbatim M-layer units with explicit session date_time, speaker, text, and blip_caption.
  2. Dense embeddings (openrouter/qwen/qwen3-embedding-8b via Magpie) cached to disk (.npz),
     encoding each turn with its 1-turn local conversational context.
  3. BM25 lexical index (stemmed + speaker/date tokens).
  4. Date/entity probe boosting turns matching explicit months/years/speakers in the query.
  5. RRF fusion -> +/-1 neighbor window expansion -> chronological packing into byte budget (8 kB / 16 kB).
  6. Answer generation via jintao/group/deepseek-v4-1-flash-1017 (reasoning_effort=low).
  7. Dual evaluation: upstream LoCoMo Token F1 + E0-identical LLM-as-a-Judge (auto/gpt-5.4-mini).
"""
from __future__ import annotations

import argparse
import ast
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import io
import json
import math
import pathlib
import re
import string
import threading
import time
import urllib.request

import numpy as np
import regex
from nltk.stem import PorterStemmer

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOCOMO_ORIG = ROOT / "runs" / "locomo-data" / "original"
LOCOMO_JSON = LOCOMO_ORIG / "data" / "locomo10.json"

STEMMER = PorterStemmer()
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "through", "during", "before", "after",
    "above", "below", "between", "out", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "just",
    "don", "now", "what", "which", "who", "whom", "this", "that", "these", "those",
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she", "her",
    "it", "its", "they", "them", "their", "and", "but", "if", "or", "because",
    "about", "up", "down", "get", "got", "go", "went", "say", "said", "tell", "told",
}

MONTHS = {
    "january": "january", "jan": "january",
    "february": "february", "feb": "february",
    "march": "march", "mar": "march",
    "april": "april", "apr": "april",
    "may": "may",
    "june": "june", "jun": "june",
    "july": "july", "jul": "july",
    "august": "august", "aug": "august",
    "september": "september", "sep": "september", "sept": "september",
    "october": "october", "oct": "october",
    "november": "november", "nov": "november",
    "december": "december", "dec": "december",
}

ANSWER_SYSTEM = (
    "You are answering factual questions about a multi-session conversation between two people. "
    "Use ONLY the provided timestamped conversation excerpts. "
    "Pay careful attention to who said what and to the exact session dates to resolve relative time expressions "
    "(e.g., 'yesterday', 'last Friday', 'next month', 'two weeks ago') into specific dates/months/years. "
    "Give the shortest accurate answer supported by the excerpts. "
    "If the excerpts do not contain the answer, reply: No information available."
)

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


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if t in STOPWORDS and not t.isdigit():
            continue
        out.append(STEMMER.stem(t) if len(t) > 2 and t.isalpha() else t)
    return out


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def upstream_f1():
    tree = ast.parse((LOCOMO_ORIG / "task_eval/evaluation.py").read_text())
    keep = {"normalize_answer", "f1_score", "f1", "eval_question_answering"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    ns = dict(ps=PorterStemmer(), np=np, regex=regex, Counter=collections.Counter, string=string)
    exec(compile(tree, "evaluation.py", "exec"), ns)

    def score(qa: dict, text: str) -> float:
        with contextlib.redirect_stdout(io.StringIO()):
            return float(ns["eval_question_answering"]([{**qa, "answer": qa.get("answer", ""), "prediction": text}])[0][0])

    return score


def embed_texts(base_url: str, model: str, texts: list[str], batch_size: int = 64, workers: int = 8) -> np.ndarray:
    batches = [(i, texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
    results: dict[int, list] = {}
    done = 0
    lock = threading.Lock()

    def do_batch(start_idx: int, batch: list[str]):
        data = json.dumps({"model": model, "input": batch}).encode("utf-8")
        last_err = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    f"{base_url.rstrip('/')}/embeddings",
                    data=data,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer magpie"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                items = sorted(body["data"], key=lambda x: x["index"])
                return start_idx, [it["embedding"] for it in items]
            except Exception as exc:
                last_err = exc
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Embedding batch {start_idx} failed: {last_err}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(do_batch, s, b) for s, b in batches]
        for f in as_completed(futs):
            s, embs = f.result()
            with lock:
                results[s] = embs
                done += len(embs)
                if len(results) % 15 == 0 or len(results) == len(batches):
                    print(f"  Embedded {done}/{len(texts)}", flush=True)

    vecs = []
    for s, _ in batches:
        vecs.extend(results[s])
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


class BM25Index:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.N = len(docs_tokens)
        self.k1 = k1
        self.b = b
        self.doc_lens = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        self.avgdl = float(np.mean(self.doc_lens)) if self.N else 1.0
        self.df: dict[str, int] = collections.Counter()
        self.tfs: list[dict[str, int]] = []
        for toks in docs_tokens:
            tf = collections.Counter(toks)
            self.tfs.append(tf)
            for t in tf:
                self.df[t] += 1
        self.idf = {t: math.log((self.N - df + 0.5) / (df + 0.5) + 1.0) for t, df in self.df.items()}

    def score(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float32)
        if not query_tokens:
            return scores
        for t in set(query_tokens):
            idf = self.idf.get(t)
            if not idf:
                continue
            for i, tf_map in enumerate(self.tfs):
                tf = tf_map.get(t, 0)
                if tf:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_lens[i] / self.avgdl)
                    scores[i] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


def extract_turns(conv_item: dict) -> list[dict]:
    conv = conv_item["conversation"]
    sess_nums = sorted(
        int(k.split("_")[1])
        for k in conv
        if k.startswith("session_") and not k.endswith("_date_time") and isinstance(conv[k], list)
    )
    turns = []
    for snum in sess_nums:
        dt = conv.get(f"session_{snum}_date_time", "")
        sturns = conv[f"session_{snum}"]
        for pos, t in enumerate(sturns):
            txt = (t.get("text") or "").strip()
            cap = (t.get("blip_caption") or "").strip()
            body = f"{txt} [Image: {cap}]" if cap else txt
            turns.append({
                "global_idx": len(turns),
                "session_num": snum,
                "pos_in_session": pos,
                "date_time": dt,
                "dia_id": t["dia_id"],
                "speaker": t["speaker"],
                "text": body,
                "render": f"[{dt}] {t['speaker']}: {body}",
            })
    # Build contextualized embedding text (+/- 1 turn in same session)
    for i, tr in enumerate(turns):
        parts = [f"Date: {tr['date_time']}"]
        if i > 0 and turns[i - 1]["session_num"] == tr["session_num"]:
            parts.append(f"Prev - {turns[i - 1]['speaker']}: {turns[i - 1]['text'][:180]}")
        parts.append(f"{tr['speaker']}: {tr['text']}")
        if i + 1 < len(turns) and turns[i + 1]["session_num"] == tr["session_num"]:
            parts.append(f"Next - {turns[i + 1]['speaker']}: {turns[i + 1]['text'][:180]}")
        tr["embed_text"] = "\n".join(parts)
    return turns


def retrieve_hybrid(
    question: str,
    q_vec: np.ndarray,
    turns: list[dict],
    turn_vecs: np.ndarray,
    bm25: BM25Index,
    budget_bytes: int,
    neighbor_radius: int = 1,
) -> tuple[str, set[str]]:
    n = len(turns)
    dense_scores = turn_vecs @ q_vec  # cosine sim
    q_toks = tokenize(question)
    bm25_scores = bm25.score(q_toks)

    # Time / speaker probe boost
    q_low = question.lower()
    q_months = {MONTHS[w] for w in re.findall(r"[a-z]+", q_low) if w in MONTHS}
    q_years = set(re.findall(r"\b20\d{2}\b", q_low))
    probe_scores = np.zeros(n, dtype=np.float32)
    if q_months or q_years:
        for i, tr in enumerate(turns):
            dt_low = tr["date_time"].lower()
            if any(m in dt_low for m in q_months):
                probe_scores[i] += 1.0
            if any(y in dt_low for y in q_years):
                probe_scores[i] += 0.5

    # RRF fusion (dense weight 1.0, bm25 weight 0.85, date probe weight 0.35)
    dense_rank = np.empty(n, dtype=np.int32)
    dense_rank[np.argsort(-dense_scores)] = np.arange(n)

    bm25_rank = np.empty(n, dtype=np.int32)
    bm25_rank[np.argsort(-bm25_scores)] = np.arange(n)

    k_rrf = 40.0
    rrf = 1.0 / (k_rrf + dense_rank) + 0.85 / (k_rrf + bm25_rank)
    if np.any(probe_scores > 0):
        rrf += 0.008 * probe_scores

    ranked_indices = np.argsort(-rrf).tolist()

    # Greedy packing with +/- neighbor_radius expansion in same session
    selected: set[int] = set()
    used_bytes = 0
    for idx in ranked_indices:
        # Candidate block: idx + neighbors in same session
        block = [idx]
        if neighbor_radius > 0:
            snum = turns[idx]["session_num"]
            for d in range(1, neighbor_radius + 1):
                if idx - d >= 0 and turns[idx - d]["session_num"] == snum:
                    block.append(idx - d)
                if idx + d < n and turns[idx + d]["session_num"] == snum:
                    block.append(idx + d)
        new_items = [b for b in block if b not in selected]
        if not new_items:
            continue
        add_bytes = sum(len((turns[b]["render"] + "\n").encode("utf-8")) for b in new_items)
        if used_bytes + add_bytes <= budget_bytes:
            selected.update(new_items)
            used_bytes += add_bytes
        else:
            # Try adding just the center hit if it fits
            if idx not in selected:
                c_bytes = len((turns[idx]["render"] + "\n").encode("utf-8"))
                if used_bytes + c_bytes <= budget_bytes:
                    selected.add(idx)
                    used_bytes += c_bytes
            if budget_bytes - used_bytes < 120:
                break

    ordered = sorted(selected)
    # Group by session for cleaner chronology
    lines = []
    last_sess = None
    for idx in ordered:
        tr = turns[idx]
        if tr["session_num"] != last_sess:
            if lines:
                lines.append("")
            lines.append(f"=== Session {tr['session_num']} ({tr['date_time']}) ===")
            last_sess = tr["session_num"]
        lines.append(f"{tr['speaker']}: {tr['text']}")
    ctx = "\n".join(lines)
    # Guarantee hard byte cap
    while len(ctx.encode("utf-8")) > budget_bytes and ordered:
        ordered.pop()
        ctx = "\n".join(turns[i]["render"] for i in ordered)
    delivered = {turns[i]["dia_id"] for i in ordered}
    return ctx, delivered


def call_chat(base_url: str, model: str, messages: list[dict], max_tokens: int = 512, reasoning_effort: str | None = None, timeout: int = 60) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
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
            txt = (body["choices"][0]["message"].get("content") or "").strip()
            return txt, body.get("usage") or {}
        except Exception as exc:
            last_err = exc
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Chat failed after retries: {last_err}")


def call_judge(base_url: str, model: str, question: str, gold: str, pred: str) -> str:
    prompt = JUDGE_PROMPT.format(question=question, gold_answer=gold, generated_answer=pred)
    raw, _ = call_chat(base_url, model, [{"role": "user", "content": prompt}], max_tokens=200, reasoning_effort="none", timeout=45)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["recall", "generate", "judge", "full"], default="full")
    ap.add_argument("--budget-bytes", type=int, default=8192)
    ap.add_argument("--base-url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--embed-model", default="openrouter/qwen/qwen3-embedding-8b")
    ap.add_argument("--answer-model", default="jintao/group/deepseek-v4-1-flash-1017")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--judge-model", default="auto/gpt-5.4-mini")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "runs/e2-m-hybrid")
    args = ap.parse_args()
    model_tag = args.answer_model.replace("/", "_").replace(":", "_")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orig = json.loads(LOCOMO_JSON.read_text())

    # 1. Extract all turns & Cat 1-4 questions
    conv_turns: dict[str, list[dict]] = {}
    all_turn_texts = []
    conv_turn_slices: dict[str, tuple[int, int]] = {}
    qa_items = []

    for c in orig:
        sid = c["sample_id"]
        turns = extract_turns(c)
        conv_turns[sid] = turns
        start = len(all_turn_texts)
        all_turn_texts.extend([t["embed_text"] for t in turns])
        conv_turn_slices[sid] = (start, len(all_turn_texts))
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

    print(f"Loaded {len(conv_turns)} conversations, {len(all_turn_texts)} turns, {len(qa_items)} Cat 1-4 questions.", flush=True)

    # 2. Load or compute embeddings
    emb_path = args.out_dir / "embeddings_cache.npz"
    if emb_path.exists():
        npz = np.load(emb_path)
        turn_vecs_all = npz["turn_vecs"]
        q_vecs_all = npz["q_vecs"]
        print(f"Loaded cached embeddings: turns={turn_vecs_all.shape}, queries={q_vecs_all.shape}", flush=True)
    else:
        print("Computing turn embeddings...", flush=True)
        turn_vecs_all = embed_texts(args.base_url, args.embed_model, all_turn_texts)
        print("Computing question embeddings...", flush=True)
        q_vecs_all = embed_texts(args.base_url, args.embed_model, [it["question"] for it in qa_items])
        np.savez_compressed(emb_path, turn_vecs=turn_vecs_all, q_vecs=q_vecs_all)
        print(f"Saved embeddings to {emb_path}", flush=True)

    # 3. Build per-conversation BM25 indices
    conv_bm25 = {
        sid: BM25Index([tokenize(t["embed_text"]) for t in turns])
        for sid, turns in conv_turns.items()
    }

    # 4. Evaluate offline recall across budgets
    for b in sorted({args.budget_bytes, 8192, 16384}):
        all_hit, any_hit, with_ev = 0, 0, 0
        cat_hits = collections.Counter()
        cat_tot = collections.Counter()
        for qi, it in enumerate(qa_items):
            sid = it["sample_id"]
            s0, s1 = conv_turn_slices[sid]
            _, deliv = retrieve_hybrid(
                it["question"], q_vecs_all[qi], conv_turns[sid], turn_vecs_all[s0:s1], conv_bm25[sid], b
            )
            ev = [e.strip() for e in it["evidence"] if e.strip()]
            # Split multi-id strings like "D1:3; D2:4" if any
            flat_ev = []
            for e in ev:
                for part in re.split(r"[;,\s]+", e):
                    if part:
                        flat_ev.append(part)
            if flat_ev:
                with_ev += 1
                cat_tot[it["category"]] += 1
                if all(e in deliv for e in flat_ev):
                    all_hit += 1
                    cat_hits[it["category"]] += 1
                if any(e in deliv for e in flat_ev):
                    any_hit += 1
        cat_str = ", ".join(f"cat{c}={cat_hits[c]/cat_tot[c]:.1%}" for c in (1, 2, 3, 4))
        print(f"[Offline Recall @ {b} B] all_ev={all_hit}/{with_ev} ({all_hit/with_ev:.1%}), any_ev={any_hit}/{with_ev} ({any_hit/with_ev:.1%}) | {cat_str}", flush=True)

    if args.stage == "recall":
        return

    # 5. Full E2 run at args.budget_bytes
    run_tag = f"b{args.budget_bytes}" if args.answer_model == "jintao/group/deepseek-v4-1-flash-1017" else f"b{args.budget_bytes}_{model_tag}"
    pred_cache_path = args.out_dir / f"preds_{run_tag}.jsonl"
    f1_fn = upstream_f1()

    preds: dict[str, dict] = {}
    if pred_cache_path.exists():
        for line in pred_cache_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                preds[row["task"]] = row

    pending = [(qi, it) for qi, it in enumerate(qa_items) if it["task"] not in preds]
    print(f"E2 ({run_tag}): {len(preds)} cached, {len(pending)} pending via {args.answer_model} (eff={args.reasoning_effort})", flush=True)

    lock = threading.Lock()
    done = 0
    errors = 0
    t0 = time.monotonic()

    def run_one(qi_it):
        qi, it = qi_it
        sid = it["sample_id"]
        s0, s1 = conv_turn_slices[sid]
        ctx, deliv = retrieve_hybrid(
            it["question"], q_vecs_all[qi], conv_turns[sid], turn_vecs_all[s0:s1], conv_bm25[sid], args.budget_bytes
        )
        user_msg = f"Conversation excerpts:\n{ctx}\n\nQuestion: {it['question']}\nAnswer concisely:"
        ans, usage = call_chat(
            args.base_url,
            args.answer_model,
            [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
            max_tokens=1024,
            reasoning_effort=args.reasoning_effort,
            timeout=90,
        )
        f1 = f1_fn(it["qa"], ans) if ans else 0.0
        if args.stage == "generate":
            label, score = None, None
        else:
            label = call_judge(args.base_url, args.judge_model, it["question"], it["answer"], ans) if ans else "WRONG"
            score = 1 if label == "CORRECT" else 0
        flat_ev = [p for e in it["evidence"] for p in re.split(r"[;,\s]+", e.strip()) if p]
        all_ev = all(e in deliv for e in flat_ev) if flat_ev else None
        return {
            "task": it["task"],
            "category": it["category"],
            "answer": ans,
            "f1": f1,
            "label": label,
            "score": score,
            "all_ev": all_ev,
            "ctx_bytes": len(ctx.encode("utf-8")),
            "usage": usage,
        }

    if pending:
        with pred_cache_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_one, item) for item in pending]
            for f in as_completed(futs):
                try:
                    rec = f.result()
                    with lock:
                        preds[rec["task"]] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if done % 100 == 0 or done == len(pending):
                            dt = time.monotonic() - t0
                            scored = [r["score"] for r in preds.values() if r.get("score") is not None]
                            j_str = f"J-acc={sum(scored)/len(scored):.3f}" if scored else f"meanF1={sum(r['f1'] for r in preds.values())/len(preds):.3f}"
                            print(f"E2 Progress: {done}/{len(pending)} ({dt:.1f}s, {done/max(dt,0.1):.1f} q/s) | {j_str}", flush=True)
                except Exception as exc:
                    with lock:
                        errors += 1
                        print(f"E2 ERROR ({errors}): {exc}", flush=True)

    if args.stage == "generate":
        rows = [preds[it["task"]] for it in qa_items if it["task"] in preds]
        print(f"E2 generate done: {len(rows)}/{len(qa_items)}, errors={errors}, meanF1={sum(r['f1'] for r in rows)/len(rows):.4f}")
        return

    rows = [preds[it["task"]] for it in qa_items if it["task"] in preds]
    n = len(rows)
    k = sum(r["score"] for r in rows)
    ev_rows = [r for r in rows if r["all_ev"] is not None]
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
        "experiment": f"E2 M-layer lossless hybrid (budget={args.budget_bytes} B, D-layer untouched)",
        "answer_model": args.answer_model,
        "reasoning_effort": args.reasoning_effort,
        "embed_model": args.embed_model,
        "judge_model": args.judge_model,
        "n": n,
        "errors": errors,
        "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "wilson95": list(wilson_ci(k, n)),
        "meanF1_cat1_4": round(sum(r["f1"] for r in rows) / n, 4) if n else 0.0,
        "all_ev_delivered": round(sum(1 for r in ev_rows if r["all_ev"]) / len(ev_rows), 4) if ev_rows else 0.0,
        "by_category": by_cat,
    }
    out_report = args.out_dir / f"report_{run_tag}.json"
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
