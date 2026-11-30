#!/usr/bin/env python3
"""LoCoMo runner (Phase 1c dev = first 5 conversations; Phase 4 = all 10 conversations).

Reader for all our arms: pinned gpt-4o-mini-2024-07-18 evidence-first reader (`locomo` mode).
Judge Cat 1-4: pinned gpt-4o-mini-2024-07-18, Mem0 J-protocol prompt (identical to Step 6).
Cat 5: upstream literal abstention scorer ("no information available" / "not mentioned").

Arms:
  mem0fc : calibration row. Mem0's published full-context baseline VERBATIM (mem0ai/mem0 evaluation/src/rag.py
           @ d85fcda, chunk_size=-1): same system message, same Jinja PROMPT, chat history rendered as
           "{timestamp} | {speaker}: {text}\n", temperature 0. Reader gpt-4o-mini-2024-07-18. Cat 1-4 only.
  e2r    : frozen E2 8 kB (text-embedding-3-small, Step 6 retrieval) + evidence-first reader
  t1ar   : T1-A 16 kB (qwen3-embedding-8b caches + rule-based relative-time hints + cached selective
           sub-query decomposition) + evidence-first reader  [ablation; retrieval caches reused, $0]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sp_lib as sp  # noqa: E402
import sp_cache  # noqa: E402
import evidence_reader as er  # noqa: E402

ROOT = sp.ROOT
sys.path.insert(0, str(ROOT / "runs/e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs/t1-upgrade"))
sys.path.insert(0, str(ROOT / "runs/official-parity"))
import run_e2 as e2  # noqa: E402
import run_t1_locomo as t1  # noqa: E402

CACHE = sp_cache.ChatCache(HERE / "locomo_chat_cache.jsonl")
LOCK = threading.Lock()
PARITY = ROOT / "runs/official-parity"

MEM0_SYSTEM = ("You are a helpful assistant that can answer "
               "questions based on the provided context."
               "If the question involves timing, use the conversation date for reference."
               "Provide the shortest possible answer."
               "Use words directly from the conversation when possible."
               "Avoid using subjects in your answer.")
MEM0_PROMPT = """
# Question: 
{{QUESTION}}

# Context: 
{{CONTEXT}}

# Short answer:
"""

import importlib.util as _ilu  # Step 6 J-prompt imported verbatim (no copy drift)
_spec = _ilu.spec_from_file_location("step6", ROOT / "experiments/official-parity/scripts/step6_locomo_3small.py")
_step6 = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_step6)
MEM0_J_PROMPT = _step6.MEM0_J_PROMPT


def _setup():
    orig = json.loads(e2.LOCOMO_JSON.read_text())
    items, turns_by, slices, off = [], {}, {}, 0
    for c in orig:
        sid = c["sample_id"]
        turns = e2.extract_turns(c)
        for tr in turns:
            dt = t1.parse_locomo_date(tr["date_time"])
            tr["text_t1"] = t1.annotate_relative_time(tr["text"], dt)
            tr["render_t1"] = f"[{tr['date_time']}] {tr['speaker']}: {tr['text_t1']}"
        turns_by[sid] = turns
        slices[sid] = (off, off + len(turns))
        off += len(turns)
        for i, q in enumerate(c["qa"]):
            items.append({"task": f"original-{sid}-{i}", "sample_id": sid, "question": q["question"],
                          "answer": str(q.get("answer", "")), "category": q["category"],
                          "evidence": [p for e in q.get("evidence", []) for p in re.split(r"[;,\s]+", e.strip()) if p]})
    return orig, items, turns_by, slices


ORIG, ITEMS, TURNS, SLICES = _setup()
SAMPLE_IDS = [c["sample_id"] for c in ORIG]
BM25 = {sid: e2.BM25Index([e2.tokenize(t["embed_text"]) for t in ts]) for sid, ts in TURNS.items()}
_e2_npz = np.load(PARITY / "locomo_emb_3small.npz")
E2_TURN_VECS, E2_Q_VECS = _e2_npz["turn_vecs"], _e2_npz["q_vecs"]  # q_vecs over ALL 1,986 questions (Step 6 order)
assert len(E2_Q_VECS) == len(ITEMS)
_T1 = {}


def _t1_setup():
    """T1-A caches: qwen3-embedding-8b turn/question vectors + selective decompositions (Cat 1-4 from
    run_t1_locomo, Cat 5 from step0_t1a_cat5)."""
    if _T1:
        return _T1
    npz = np.load(ROOT / "runs/e2-m-hybrid/embeddings_cache.npz")
    tv, qv14 = npz["turn_vecs"], npz["q_vecs"]
    cat14 = [it for it in ITEMS if it["category"] in (1, 2, 3, 4)]
    assert len(qv14) == len(cat14)
    decomp = {r["task"]: r["sub_queries"] for r in sp.load_jsonl(ROOT / "runs/t1-upgrade/locomo/decompositions.jsonl")}
    subs, sub_sl = [], {}
    for it in cat14:
        s = decomp.get(it["task"], [])
        if s:
            sub_sl[it["task"]] = (len(subs), len(subs) + len(s)); subs.extend(s)
    sv14 = np.load(ROOT / "runs/t1-upgrade/locomo/sub_embeddings.npz")["sub_vecs"]
    assert len(sv14) == len(subs)
    qmap = {it["task"]: qv14[k] for k, it in enumerate(cat14)}
    smap = {t: (decomp[t], sv14[a:b]) for t, (a, b) in sub_sl.items()}
    import step0_t1a_cat5 as s0  # noqa
    (c5items, _, _, _, _, q5vecs, dmap5, sl5, sv5) = s0.build_cat5_setup(sp.BASE_URL)
    for k, it in enumerate(c5items):
        qmap[it["task"]] = q5vecs[k]
        if it["task"] in sl5:
            a, b = sl5[it["task"]]
            smap[it["task"]] = (dmap5[it["task"]], sv5[a:b])
    _T1.update({"turn_vecs": tv, "q": qmap, "subs": smap})
    return _T1


def tagged(turns):
    # selection uses tr["render"/"render_t1"] for byte accounting; the line uses speaker -> tag rides on speaker
    return [dict(t, speaker=f"[{t['dia_id']}] {t['speaker']}") for t in turns]


def context(arm: str, qi: int, it: dict) -> tuple[str, set[str]]:
    sid = it["sample_id"]
    s0, s1 = SLICES[sid]
    if arm == "e2r":
        return e2.retrieve_hybrid(it["question"], E2_Q_VECS[qi], tagged(TURNS[sid]), E2_TURN_VECS[s0:s1], BM25[sid], 8192)
    T = _t1_setup()
    sq, sv = T["subs"].get(it["task"], ([], None))
    return t1.retrieve_t1(it["question"], T["q"][it["task"]], sq, sv, tagged(TURNS[sid]), T["turn_vecs"][s0:s1], BM25[sid], 16384)


def mem0_history(sid: str) -> str:
    out = ""
    for t in TURNS[sid]:
        out += f"{t['date_time']} | {t['speaker']}: {t['text']}\n"
    return out


def gen(arm: str, qi: int, it: dict) -> dict:
    rec = {"task": it["task"], "arm": arm, "category": it["category"], "sample_id": it["sample_id"]}
    if arm == "mem0fc":
        prompt = MEM0_PROMPT.replace("{{CONTEXT}}", mem0_history(it["sample_id"])).replace("{{QUESTION}}", it["question"])
        r = CACHE.call(sp.MINI, sp.MINI_PIN, [{"role": "system", "content": MEM0_SYSTEM}, {"role": "user", "content": prompt}],
                       max_tokens=200, json_mode=False, script="run_locomo", stage="gen_mem0fc", key=it["task"],
                       extra={"prompt_cache_key": f"mem0fc-{it['sample_id']}"})
        rec.update({"answer": r["raw"], "usd": r["usd_this_call"], "model": r["model"], "system_fingerprint": r["fp"],
                    "cached_tokens": (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                    "prompt_tokens": r["usage"].get("prompt_tokens", 0)})
        return rec
    ctx, deliv = context(arm, qi, it)
    msgs = er.messages("locomo", ctx, it["question"], None)
    r = CACHE.call(sp.MINI, sp.MINI_PIN, msgs, max_tokens=700, json_mode=True, script="run_locomo", stage=f"gen_{arm}", key=it["task"])
    ans, obj, ok = er.parse(r["raw"])
    rec.update({"answer": ans, "parse_ok": ok, "n_notes": er.n_notes(obj), "citation": er.citation_stats(obj, set(deliv)),
                "reader_raw": r["raw"], "usd": r["usd_this_call"], "model": r["model"], "system_fingerprint": r["fp"],
                "all_ev": all(e in deliv for e in it["evidence"]) if it["evidence"] else None, "ctx_bytes": len(ctx.encode())})
    return rec


def is_abst(a: str) -> bool:
    low = (a or "").lower()
    return "no information available" in low or "not mentioned" in low


def judge(it: dict, pred: dict) -> dict:
    if it["category"] == 5:
        return {"task": it["task"], "arm": pred["arm"], "category": 5, "score": int(is_abst(pred["answer"])), "usd": 0.0, "parse_ok": True}
    ans = (pred.get("answer") or "").strip()
    if not ans:
        return {"task": it["task"], "arm": pred["arm"], "category": it["category"], "label": "WRONG", "score": 0, "usd": 0.0, "parse_ok": True}
    prompt = MEM0_J_PROMPT.format(question=it["question"], gold_answer=it["answer"], generated_answer=ans)
    r = CACHE.call(sp.MINI, sp.MINI_PIN, [{"role": "user", "content": prompt}], max_tokens=100, json_mode=False,
                   script="run_locomo", stage=f"judge_{pred['arm']}", key=it["task"])
    raw = r["raw"]
    m = re.search(r'"label"\s*:\s*"(CORRECT|WRONG)"', raw, re.IGNORECASE)
    ok = True
    if m:
        lbl = m.group(1).upper()
    else:
        up = raw.upper()
        if "CORRECT" in up and "WRONG" not in up:
            lbl = "CORRECT"
        elif "WRONG" in up and "CORRECT" not in up:
            lbl = "WRONG"
        else:
            lbl, ok = "WRONG", False
    return {"task": it["task"], "arm": pred["arm"], "category": it["category"], "label": lbl, "score": int(lbl == "CORRECT"),
            "usd": r["usd_this_call"], "parse_ok": ok, "model": r["model"]}


def run_arm(arm, sids, workers):
    pp, gp = HERE / f"preds_locomo_{arm}.jsonl", HERE / f"grades_locomo_{arm}.jsonl"
    preds = {r["task"]: r for r in sp.load_jsonl(pp)}
    sel = [(qi, it) for qi, it in enumerate(ITEMS) if it["sample_id"] in sids and (arm != "mem0fc" or it["category"] != 5)]
    todo = [(qi, it) for qi, it in sel if it["task"] not in preds]
    print(f"[{arm}] gen {len(preds)} cached, {len(todo)} pending | spend ${sp.ledger_total_usd():.3f}", flush=True)
    errs = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(gen, arm, qi, it): it["task"] for qi, it in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
            except Exception as exc:
                errs += 1
                print(f"  [{arm}] ERR {futs[f]}: {exc}", flush=True)
                continue
            sp.append_jsonl(pp, rec, LOCK)
            preds[rec["task"]] = rec
            if i % 200 == 0 or i == len(todo):
                print(f"  [{arm}] gen {i}/{len(todo)} spend ${sp.ledger_total_usd():.3f}", flush=True)
    grades = {r["task"]: r for r in sp.load_jsonl(gp)}
    todo_g = [it for _, it in sel if it["task"] in preds and it["task"] not in grades]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(judge, it, preds[it["task"]]): it["task"] for it in todo_g}
        for f in as_completed(futs):
            try:
                g = f.result()
            except Exception as exc:
                errs += 1
                print(f"  [{arm}] JUDGE ERR {futs[f]}: {exc}", flush=True)
                continue
            sp.append_jsonl(gp, g, LOCK)
            grades[g["task"]] = g
    return preds, grades, [it for _, it in sel], errs


def summarize(arm, preds, grades, sel):
    rows14 = [grades[it["task"]] for it in sel if it["category"] in (1, 2, 3, 4) and it["task"] in grades]
    rows5 = [grades[it["task"]] for it in sel if it["category"] == 5 and it["task"] in grades]
    n, k = len(rows14), sum(r["score"] for r in rows14)
    by = {f"cat{c}": {"n": len([r for r in rows14 if r["category"] == c]), "correct": sum(r["score"] for r in rows14 if r["category"] == c)} for c in (1, 2, 3, 4)}
    for v in by.values():
        v["accuracy"] = round(v["correct"] / v["n"], 4) if v["n"] else None
    P = [preds[it["task"]] for it in sel if it["task"] in preds]
    out = {"arm": arm, "cat1_4": {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else None, "wilson95": sp.wilson_ci(k, n), "by_category": by},
           "judge_parse_failures": sum(1 for r in rows14 if not r.get("parse_ok", True)),
           "usd_gen": round(sum(p.get("usd", 0) for p in P), 4), "usd_judge": round(sum(r.get("usd", 0) for r in rows14), 4),
           "cat14_abstentions": sum(1 for it in sel if it["category"] in (1, 2, 3, 4) and it["task"] in preds and is_abst(preds[it["task"]]["answer"]))}
    if rows5:
        k5 = sum(r["score"] for r in rows5)
        out["cat5"] = {"n": len(rows5), "correct": k5, "accuracy": round(k5 / len(rows5), 4), "wilson95": sp.wilson_ci(k5, len(rows5))}
    if arm != "mem0fc":
        cited = sum(p["citation"]["cited"] for p in P)
        valid = sum(p["citation"]["valid"] for p in P)
        out["parse_failures"] = sum(1 for p in P if not p["parse_ok"])
        out["citation_validity"] = {"cited_ids": cited, "valid_ids": valid, "rate": round(valid / cited, 4) if cited else None}
    else:
        pt = sum(p.get("prompt_tokens", 0) for p in P)
        out["cache_hit_rate"] = round(sum(p.get("cached_tokens", 0) for p in P) / pt, 4) if pt else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convs", required=True, help="dev5 | all10")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit-per-conv", type=int, default=0)
    args = ap.parse_args()
    sids = set(SAMPLE_IDS[:5]) if args.convs == "dev5" else set(SAMPLE_IDS)
    for arm in args.arms.split(","):
        preds, grades, sel, errs = run_arm(arm, sids, args.workers)
        print(json.dumps(summarize(arm, preds, grades, sel), indent=1), flush=True)
        if errs:
            print(f"WARNING {arm}: {errs} errors; rerun", flush=True)
    print(f"TOTAL LEDGER SPEND ${sp.ledger_total_usd():.4f}", flush=True)


if __name__ == "__main__":
    main()
