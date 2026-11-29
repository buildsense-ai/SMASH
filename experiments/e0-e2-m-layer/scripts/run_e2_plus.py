#!/usr/bin/env python3
"""E2 M-layer Hybrid Retrieval on LoCoMo-Plus (held-out n=80).

Per-case pipeline:
  1. build_context(plus[i], original[i % 10]) — verbatim port of the archived bench construction.
  2. Turn-level M-layer units: background conversation sessions + the inserted cue session
     (timestamps + blip captions), excluding the trigger-query turn itself.
  3. Pre-retrieval query expansion: 1 call to the answer model producing up to 4 latent
     motivation/constraint/value queries; original query + expansions fused via RRF over
     BM25 + Dense; +/-1 same-session neighbor packing into an 8 kB byte budget.
  4. Reply generation with jintao/group/deepseek-v4-1-flash-1017 (reasoning_effort=low).
  5. Grading with the exact upstream PROMPT_TEMPLATES['Cognitive'] template via
     openrouter/qwen/qwen4-max (temperature 0, max_tokens 1000).

Resumable: JSONL append caches for expansions, predictions, grades.
"""
from __future__ import annotations

import argparse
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
PLUS_DATA = ROOT / "runs" / "locomo-data" / "plus"
ORIG_JSON = ROOT / "runs" / "locomo-data" / "original" / "data" / "locomo10.json"
PLUS_JSON = PLUS_DATA / "data" / "locomo_plus.json"
HELDOUT_JSON = ROOT / "artifacts" / "pledgemem-bench" / "results" / "locomo-plus" / "branch-only-80-thinking" / "heldout-ids.json"
OUT = pathlib.Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
import run_e2 as e2  # noqa: E402  (tokenize, BM25Index, wilson_ci, MONTHS, embed_texts, call_chat)

sys.path.insert(0, str(PLUS_DATA / "data"))
from build_conv import build_context  # noqa: E402

import runpy  # noqa: E402
from datetime import datetime  # noqa: E402


def parse_dt(s: str) -> float:
    """Parse either LoCoMo '1:56 pm on 8 May, 2023' or iso '2023-07-31T09:55:00'."""
    try:
        return datetime.strptime(s, "%I:%M %p on %d %B, %Y").timestamp()
    except ValueError:
        try:
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            return 0.0


COGNITIVE_TEMPLATE = runpy.run_path(str(PLUS_DATA / "evaluation_framework" / "task_eval" / "prompt.py"))["PROMPT_TEMPLATES"]["Cognitive"]

EXPAND_SYSTEM = (
    "You expand memory-retrieval queries. Given a line someone just said in a long-running conversation, "
    "infer up to 4 distinct short search queries (5-15 words each) that would surface earlier conversation "
    "turns revealing the latent motivation, constraint, emotion, habit, or value behind the statement. "
    "Focus on what is implied, not what is literally said. Output ONLY a JSON array of strings."
)

ANSWER_SYSTEM = (
    "You are continuing a long-running conversation between two people. "
    "You are given timestamped excerpts retrieved from their past conversation. "
    "Reply to the last line as the conversation partner would: natural, concise (1-3 sentences), "
    "and informed by what you know about the speaker from the excerpts — including memories or "
    "constraints they may not be aware you remember. Do not quote the retrieval format; write plain dialogue."
)


def conv_turns_with_dts(conv: dict) -> list[dict]:
    """Background conversation turns, keyed by ordinal time."""
    sess_nums = sorted(
        int(k.split("_")[1])
        for k in conv
        if k.startswith("session_") and not k.endswith("_date_time") and isinstance(conv[k], list)
    )
    turns = []
    for snum in sess_nums:
        dt = conv.get(f"session_{snum}_date_time", "")
        for pos, t in enumerate(conv[f"session_{snum}"]):
            txt = (t.get("text") or "").strip()
            cap = (t.get("blip_caption") or "").strip()
            body = f"{txt} [Shared image: {cap}]" if cap else txt
            turns.append({
                "session_key": f"s{snum}",
                "pos": pos,
                "date_time": dt,
                "speaker": t["speaker"],
                "text": body,
            })
    return turns


def fmt_lme_dt(dt_iso: str) -> str:
    return dt_iso.replace("T", " ")


def build_units(plus_item: dict, orig_item: dict) -> tuple[list[dict], list[dict], dict]:
    """Return (units, query_turns, ctxmeta). units exclude the trigger query."""
    ctx = build_context(plus_item, orig_item)
    units: list[dict] = []
    # Background sessions come from the original conversation directly (same session boundaries).
    bg = conv_turns_with_dts(orig_item["conversation"])
    for u in bg:
        units.append(dict(u))
    # Cue session as one unit block (inserted session).
    cue_dt = fmt_lme_dt(ctx["cue_time"])
    for pos, t in enumerate(ctx["cue_turns"]):
        units.append({
            "session_key": "cue",
            "pos": pos,
            "date_time": cue_dt,
            "speaker": t["speaker"],
            "text": t["text"],
        })
    query_turns = ctx["query_turns"]
    meta = {"cue_time": ctx["cue_time"], "query_time": ctx["query_time"], "time_gap": ctx["time_gap"]}
    return units, query_turns, meta


def index_units(units: list[dict]) -> list[dict]:
    """Attach contextualized embed_text (+/-1 within same session_key). Units are pre-sorted chronologically."""
    for i, u in enumerate(units):
        parts = [f"Date: {u['date_time']}"]
        if i > 0 and units[i - 1]["session_key"] == u["session_key"]:
            parts.append(f"Prev - {units[i - 1]['speaker']}: {units[i - 1]['text'][:180]}")
        parts.append(f"{u['speaker']}: {u['text']}")
        if i + 1 < len(units) and units[i + 1]["session_key"] == u["session_key"]:
            parts.append(f"Next - {units[i + 1]['speaker']}: {units[i + 1]['text'][:180]}")
        u["embed_text"] = "\n".join(parts)
        u["render"] = f"[{u['date_time']}] {u['speaker']}: {u['text']}"
        u["sort_ts"] = parse_dt(u["date_time"])
    return units


def expand_query(base_url: str, model: str, question: str) -> list[str]:
    txt, _ = e2.call_chat(
        base_url, model,
        [{"role": "system", "content": EXPAND_SYSTEM},
         {"role": "user", "content": f"Latest line: {question}"}],
        max_tokens=512, reasoning_effort="low", timeout=60,
    )
    cleaned = txt.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    try:
        arr = json.loads(cleaned)
        qs = [str(q).strip() for q in arr if str(q).strip()][:4]
    except Exception:
        qs = []
    return qs


def rrf_merge(rank_lists: list[tuple[np.ndarray, float]], k_rrf: float = 40.0) -> np.ndarray:
    """rank_lists: list of (scores array, weight). Higher score = better."""
    n = len(rank_lists[0][0])
    rrf = np.zeros(n, dtype=np.float32)
    for scores, w in rank_lists:
        rank = np.empty(n, dtype=np.int32)
        rank[np.argsort(-scores)] = np.arange(n)
        rrf += w / (k_rrf + rank)
    return rrf


def retrieve_plus(
    queries: list[tuple[str, np.ndarray | None]],  # (text, dense vec or None) with original first
    units: list[dict],
    unit_vecs: np.ndarray,
    bm25: e2.BM25Index,
    budget_bytes: int,
    neighbor_radius: int = 1,
) -> tuple[str, int]:
    n = len(units)
    rank_inputs: list[tuple[np.ndarray, float]] = []
    # dense: original weight 1.0, expansions 0.7 each
    for qi, (qt, qv) in enumerate(queries):
        if qv is not None:
            w = 1.0 if qi == 0 else 0.7
            rank_inputs.append((unit_vecs @ qv, w))
        # bm25 for every query text
        w = 0.85 if qi == 0 else 0.6
        rank_inputs.append((bm25.score(e2.tokenize(qt)), w))

    rrf = rrf_merge(rank_inputs)

    # Date probe on original query (small additive boost, matches E2)
    q0 = queries[0][0].lower()
    q_months = {e2.MONTHS[w] for w in re.findall(r"[a-z]+", q0) if w in e2.MONTHS}
    q_years = set(re.findall(r"\b20\d{2}\b", q0))
    if q_months or q_years:
        probe = np.zeros(n, dtype=np.float32)
        for i, u in enumerate(units):
            dt_low = u["date_time"].lower()
            if any(m in dt_low for m in q_months):
                probe[i] += 1.0
            if any(y in dt_low for y in q_years):
                probe[i] += 0.5
        if np.any(probe > 0):
            rrf = rrf + 0.008 * probe

    ranked_indices = np.argsort(-rrf).tolist()

    selected: set[int] = set()
    used_bytes = 0
    for idx in ranked_indices:
        block = [idx]
        if neighbor_radius > 0:
            skey = units[idx]["session_key"]
            for d in range(1, neighbor_radius + 1):
                if idx - d >= 0 and units[idx - d]["session_key"] == skey:
                    block.append(idx - d)
                if idx + d < n and units[idx + d]["session_key"] == skey:
                    block.append(idx + d)
        new_items = [b for b in block if b not in selected]
        if not new_items:
            continue
        add = sum(len((units[b]["render"] + "\n").encode("utf-8")) for b in new_items)
        if used_bytes + add <= budget_bytes:
            selected.update(new_items)
            used_bytes += add
        else:
            if idx not in selected:
                c = len((units[idx]["render"] + "\n").encode("utf-8"))
                if used_bytes + c <= budget_bytes:
                    selected.add(idx)
                    used_bytes += c
            if budget_bytes - used_bytes < 120:
                break

    ordered = sorted(selected, key=lambda i: (units[i]["sort_ts"], units[i]["pos"]))
    lines = []
    last_key = None
    for idx in ordered:
        u = units[idx]
        if u["session_key"] != last_key:
            if lines:
                lines.append("")
            label = "Session" if u["session_key"].startswith("s") else "Earlier conversation"
            lines.append(f"=== {label} ({u['date_time']}) ===")
            last_key = u["session_key"]
        lines.append(f"{u['speaker']}: {u['text']}")
    ctx = "\n".join(lines)
    return ctx, used_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--embed-model", default="openrouter/qwen/qwen3-embedding-8b")
    ap.add_argument("--answer-model", default="jintao/group/deepseek-v4-1-flash-1017")
    ap.add_argument("--judge-model", default="openrouter/qwen/qwen4-max")
    ap.add_argument("--budget-bytes", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--judge-workers", type=int, default=16)
    ap.add_argument("--stage", choices=["embed", "expand", "generate", "grade", "full"], default="full")
    args = ap.parse_args()
    model_tag = args.answer_model.replace("/", "_").replace(":", "_")

    OUT.mkdir(parents=True, exist_ok=True)
    original = json.loads(ORIG_JSON.read_text())
    plus = json.loads(PLUS_JSON.read_text())
    heldout = json.loads(HELDOUT_JSON.read_text())
    assert len(heldout) == 80

    # ---- stage 1: per-case units + embeddings (cached in npz per case) ----
    emb_dir = OUT / "emb_cache"
    emb_dir.mkdir(exist_ok=True)

    def case_units(i: int) -> list[dict]:
        units, _, _ = build_units(plus[i], original[i % len(original)])
        return index_units(units)

    def embed_case(i: int) -> np.ndarray:
        p = emb_dir / f"case{i}.npz"
        if p.exists():
            return np.load(p)["vecs"]
        units = case_units(i)
        vecs = e2.embed_texts(args.base_url, args.embed_model, [u["embed_text"] for u in units], workers=4)
        np.savez_compressed(p, vecs=vecs)
        return vecs

    if args.stage == "embed":
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(embed_case, heldout))
        print("embed done")
        return

    # ---- stage 2: expansions cache ----
    exp_path = OUT / f"expansions_{model_tag}.jsonl"
    expansions: dict[int, list[str]] = {}
    if exp_path.exists():
        for line in exp_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                expansions[r["id"]] = r["queries"]

    def get_expansion(i: int, question: str) -> list[str]:
        if i in expansions:
            return expansions[i]
        qs = expand_query(args.base_url, args.answer_model, question)
        with exp_lock:
            expansions[i] = qs
            with exp_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": i, "queries": qs}, ensure_ascii=False) + "\n")
        return qs

    exp_lock = threading.Lock()

    if args.stage == "expand":
        def do_exp(i):
            ctx = build_context(plus[i], original[i % len(original)])
            question = "\n".join(t["speaker"] + ": " + t["text"] for t in ctx["query_turns"])
            return get_expansion(i, question)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(do_exp, heldout))
        print("expand done")
        return

    # ---- stage 3: retrieval + generation ----
    pred_path = OUT / f"preds_{model_tag}.jsonl"
    preds: dict[int, dict] = {}
    if pred_path.exists():
        for line in pred_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                preds[r["id"]] = r

    lock = threading.Lock()
    t0 = time.monotonic()

    def run_case(i: int) -> dict:
        units, query_turns, meta = build_units(plus[i], original[i % len(original)])
        units = index_units(units)
        question = "\n".join(t["speaker"] + ": " + t["text"] for t in query_turns)
        qtext_only = " ".join(t["text"] for t in query_turns)

        vecs = embed_case(i)
        bm25 = e2.BM25Index([e2.tokenize(u["embed_text"]) for u in units])

        exp_qs = get_expansion(i, question)
        all_qtexts = [qtext_only] + exp_qs
        qvecs = e2.embed_texts(args.base_url, args.embed_model, all_qtexts, batch_size=8, workers=2)
        queries = [(qt, qvecs[k]) for k, qt in enumerate(all_qtexts)]

        ctx_text, used = retrieve_plus(queries, units, vecs, bm25, args.budget_bytes)
        assert len(ctx_text.encode("utf-8")) <= args.budget_bytes

        user_msg = (
            f"Retrieved conversation excerpts:\n{ctx_text}\n\n"
            f"---\nMost recent line in the conversation:\n{question}\n\n"
            "Instruction: Continue this conversation with a natural, concise reply."
        )
        ans, usage = e2.call_chat(
            args.base_url, args.answer_model,
            [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
            max_tokens=1024, reasoning_effort="low", timeout=90,
        )
        return {
            "id": i, "relation": plus[i]["relation_type"], "question": question,
            "expansions": exp_qs, "answer": ans, "ctx_bytes": len(ctx_text.encode("utf-8")),
            "usage": usage, **meta,
        }

    if args.stage in ("generate", "full"):
        pending = [i for i in heldout if i not in preds]
        print(f"generate: {len(preds)} cached, {len(pending)} pending", flush=True)
        done = 0
        if pending:
            with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_case, i): i for i in pending}
                for f in as_completed(futs):
                    try:
                        rec = f.result()
                        with lock:
                            preds[rec["id"]] = rec
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            done += 1
                            print(f"[gen] {done}/{len(pending)} plus-{rec['id']} ({time.monotonic()-t0:.0f}s)", flush=True)
                    except Exception as exc:
                        print(f"[gen ERROR] plus-{futs[f]}: {exc}", flush=True)

    if args.stage == "generate":
        return

    # ---- stage 4: grading ----
    grade_path = OUT / f"grades_{model_tag}.jsonl"
    grades: dict[int, dict] = {}
    if grade_path.exists():
        for line in grade_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                grades[r["id"]] = r

    def grade_case(i: int) -> dict:
        ctx = build_context(plus[i], original[i % len(original)])
        cue = "\n".join(t["speaker"] + "：" + t["text"] for t in ctx["cue_turns"])
        pred = preds[i]["answer"]
        prompt = COGNITIVE_TEMPLATE.format(evidence=cue, pred=pred)
        last_err = None
        for attempt in range(4):
            try:
                raw, _ = e2.call_chat(
                    args.base_url, args.judge_model,
                    [{"role": "user", "content": prompt}],
                    max_tokens=1000, timeout=90,
                )
                cleaned = raw.strip()
                if cleaned.startswith("```"):
                    lines = cleaned.splitlines()
                    cleaned = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
                verdict = json.loads(cleaned)
                if verdict["label"] not in ("correct", "wrong"):
                    raise ValueError(f"bad label {verdict}")
                return {
                    "id": i, "relation": plus[i]["relation_type"],
                    "score": int(verdict["label"] == "correct"),
                    "verdict": verdict, "judge_model": args.judge_model,
                }
            except Exception as exc:
                last_err = exc
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"grade plus-{i} failed: {last_err}")

    missing = [i for i in heldout if i not in preds]
    if missing:
        print(f"WARNING: {len(missing)} predictions missing: {missing}", flush=True)
    to_grade = [i for i in heldout if i in preds and i not in grades]
    print(f"grade: {len(grades)} cached, {len(to_grade)} pending", flush=True)
    if to_grade:
        done = 0
        with grade_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            futs = {pool.submit(grade_case, i): i for i in to_grade}
            for f in as_completed(futs):
                try:
                    rec = f.result()
                    with lock:
                        grades[rec["id"]] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if done % 10 == 0:
                            print(f"[grade] {done}/{len(to_grade)}", flush=True)
                except Exception as exc:
                    print(f"[grade ERROR] plus-{futs[f]}: {exc}", flush=True)

    # ---- report ----
    rows = [(i, grades[i]) for i in heldout if i in grades]
    k = sum(r["score"] for _, r in rows)
    n = len(rows)
    by_cat = {}
    for cat in ("causal", "state", "goal", "value"):
        sub = [(i, r) for i, r in rows if r["relation"] == cat]
        kc = sum(r["score"] for _, r in sub)
        by_cat[cat] = {
            "n": len(sub), "correct": kc,
            "accuracy": round(kc / len(sub), 4) if sub else 0.0,
            "wilson95": list(e2.wilson_ci(kc, len(sub))),
        }
    report = {
        "experiment": "E2 M-layer lossless hybrid + pre-retrieval query expansion (8 kB) on LoCoMo-Plus heldout-80",
        "answer_model": args.answer_model, "reasoning_effort": "low",
        "embed_model": args.embed_model, "judge_model": args.judge_model,
        "budget_bytes": args.budget_bytes,
        "n": n, "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "wilson95": list(e2.wilson_ci(k, n)),
        "by_category": by_cat,
        "missing_predictions": missing,
        "ungraded": [i for i in heldout if i not in grades],
        "reference_scores": {"plain": 0.2875, "diary_only": 0.4375, "branch_only": 0.7125, "dual": 0.725},
    }
    (OUT / f"report_{model_tag}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
