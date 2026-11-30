#!/usr/bin/env python3
"""Step 7: LoCoMo-Plus FULL 401-question official gpt-4o-2024-08-06 parity + heldout-80 cross-judge calibration.

1. Full 401 Q (100% aligned with ACL 2026 LoCoMo-Plus protocol: gpt-4o reader + gpt-4o Cognitive judge):
   - Reuses LoCoMo background conversation embeddings (text-embedding-3-small) from step6 + embeds per-case cue turns.
   - E2 M-layer Hybrid (8 kB) + 1-shot latent query expansion (gpt-4o-mini-2024-07-18).
   - Generates replies with pinned openai/gpt-4o-2024-08-06 (temperature=0).
   - Grades with exact upstream PROMPT_TEMPLATES['Cognitive'] via pinned openai/gpt-4o-2024-08-06.
   - Reports full 401 Q (comparable to ACL'26 baselines: GPT-4o Full 41.9%, Mem0 41.4%, A-Mem 42.4%, Gemini-2.5-Pro 45.7%)
     AND the heldout-80 slice separately.
2. Cross-judge calibration on archived heldout-80 predictions (branch_only 71.25% & dual 72.50% under qwen4-max):
   - Rescores both with pinned openai/gpt-4o-2024-08-06 and reports Cohen's kappa vs qwen4-max.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import pathlib
import re
import runpy
import sys
import threading
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent
PLUS_DATA = ROOT / "runs/locomo-data/plus"
ORIG_JSON = ROOT / "runs/locomo-data/original/data/locomo10.json"
PLUS_JSON = PLUS_DATA / "data/locomo_plus.json"
HELDOUT_JSON = ROOT / "artifacts/pledgemem-bench/results/locomo-plus/branch-only-80-thinking/heldout-ids.json"

sys.path.insert(0, str(ROOT / "runs/e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs/e2-locomo-plus"))
import run_e2 as e2  # noqa: E402
import run_e2_plus as lp  # noqa: E402

BASE_URL = "http://127.0.0.1:3425/v1"
EMBED_MODEL = "openai/text-embedding-3-small"
EXPAND_MODEL = "openai/gpt-4o-mini-2024-07-18"
READER_MODEL = "openai/gpt-4o-2024-08-06"
JUDGE_MODEL = "openai/gpt-4o-2024-08-06"

PRICE_EMBED = 0.02
PRICE_MINI_IN, PRICE_MINI_OUT = 0.15, 0.60
PRICE_4O_IN, PRICE_4O_CACHED, PRICE_4O_OUT = 2.50, 1.25, 10.00

COGNITIVE_TEMPLATE = runpy.run_path(str(PLUS_DATA / "evaluation_framework/task_eval/prompt.py"))["PROMPT_TEMPLATES"]["Cognitive"]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def cohen_kappa(a: dict[str, int], b: dict[str, int]) -> dict:
    keys = sorted(set(a) & set(b))
    n = len(keys)
    tp = sum(1 for k in keys if a[k] == 1 and b[k] == 1)
    tn = sum(1 for k in keys if a[k] == 0 and b[k] == 0)
    fp = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
    fn = sum(1 for k in keys if a[k] == 0 and b[k] == 1)
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    return {"n": n, "agreement": round(po, 4), "kappa": round((po - pe) / (1.0 - pe) if pe < 1 else 1.0, 4), "gpt4o_only": fp, "qwen4max_only": fn}


def usd_chat(model: str, usage: dict) -> float:
    pt = int(usage.get("prompt_tokens", 0) or 0)
    ct = int(usage.get("completion_tokens", 0) or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    uncached = max(0, pt - cached)
    if "4o-mini" in model:
        return (uncached * PRICE_MINI_IN + cached * 0.075 + ct * PRICE_MINI_OUT) / 1e6
    return (uncached * PRICE_4O_IN + cached * PRICE_4O_CACHED + ct * PRICE_4O_OUT) / 1e6


def call_pinned_chat(model: str, messages: list[dict], max_tokens: int = 300) -> tuple[str, dict]:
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
                raise RuntimeError(f"Model substitution: wanted *{pin}, got {actual}")
            txt = (body["choices"][0]["message"].get("content") or "").strip()
            return txt, body.get("usage") or {}
        except Exception as exc:
            last_err = exc
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"Chat failed: {last_err}")


def embed_3small(texts: list[str], batch_size: int = 128) -> tuple[np.ndarray, float]:
    vecs = []
    toks = 0
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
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
                items = sorted(body["data"], key=lambda x: x["index"])
                vecs.extend([it["embedding"] for it in items])
                toks += int((body.get("usage") or {}).get("total_tokens", 0) or 0)
                break
            except Exception as exc:
                last_err = exc
                time.sleep(min(2 ** attempt, 10))
        else:
            raise RuntimeError(f"Embed failed: {last_err}")
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1.0, norms), (toks * PRICE_EMBED) / 1e6


def format_units_with_embed_text(units: list[dict]):
    for i, u in enumerate(units):
        parts = [f"Date: {u['date_time']}"]
        if i > 0 and units[i - 1]["session_key"] == u["session_key"]:
            parts.append(f"Prev - {units[i - 1]['speaker']}: {units[i - 1]['text'][:180]}")
        parts.append(f"{u['speaker']}: {u['text']}")
        if i + 1 < len(units) and units[i + 1]["session_key"] == u["session_key"]:
            parts.append(f"Next - {units[i + 1]['speaker']}: {units[i + 1]['text'][:180]}")
        u["embed_text"] = "\n".join(parts)
        u["render"] = f"[{u['date_time']}] {u['speaker']}: {u['text']}"


def parse_cog_label(raw: str) -> str:
    m = re.search(r'"label"\s*:\s*"(correct|wrong)"', raw, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    low = raw.lower()
    if "correct" in low and "wrong" not in low:
        return "correct"
    return "wrong"


def main():
    orig = json.loads(ORIG_JSON.read_text())
    plus = json.loads(PLUS_JSON.read_text())
    heldout_ids = set(json.loads(HELDOUT_JSON.read_text()))

    # Wait briefly if step6 is still writing locomo_emb_3small.npz, or compute background conv vectors independently
    bg_emb_path = OUT / "locomo_plus_bg_3small.npz"
    bg_units_by_idx = []
    bg_texts = []
    bg_slices = []
    for ci, o_item in enumerate(orig):
        bg = lp.conv_turns_with_dts(o_item["conversation"])
        format_units_with_embed_text(bg)
        s0 = len(bg_texts)
        bg_texts.extend([u["embed_text"] for u in bg])
        bg_slices.append((s0, len(bg_texts)))
        bg_units_by_idx.append(bg)

    embed_usd = 0.0
    if bg_emb_path.exists():
        bg_vecs_all = np.load(bg_emb_path)["bg_vecs"]
    else:
        print(f"Embedding {len(bg_texts)} LoCoMo-Plus background turns via {EMBED_MODEL}...", flush=True)
        bg_vecs_all, u = embed_3small(bg_texts)
        embed_usd += u
        np.savez_compressed(bg_emb_path, bg_vecs=bg_vecs_all)
        print(f"Saved {bg_emb_path} (${u:.4f})", flush=True)

    # Pre-build all 401 cases and embed all cue turns in one batched pass
    all_cases = []
    cue_texts = []
    cue_slices = []
    for cid, p_item in enumerate(plus):
        ci = cid % len(orig)
        ctx = lp.build_context(p_item, orig[ci])
        cue_dt = lp.fmt_lme_dt(ctx["cue_time"])
        cue_units = [{"session_key": "cue", "pos": pos, "date_time": cue_dt, "speaker": t["speaker"], "text": (t.get("text") or "").strip()} for pos, t in enumerate(ctx["cue_turns"])]
        format_units_with_embed_text(cue_units)
        s0 = len(cue_texts)
        cue_texts.extend([u["embed_text"] for u in cue_units])
        cue_slices.append((s0, len(cue_texts)))
        all_cases.append((cid, ci, p_item, ctx, cue_units))

    cue_emb_path = OUT / "locomo_plus_cues_3small.npz"
    if cue_emb_path.exists():
        cue_vecs_all = np.load(cue_emb_path)["cue_vecs"]
    else:
        print(f"Embedding {len(cue_texts)} cue turns across {len(plus)} cases...", flush=True)
        cue_vecs_all, u = embed_3small(cue_texts)
        embed_usd += u
        np.savez_compressed(cue_emb_path, cue_vecs=cue_vecs_all)

    # Pre-compute BM25 for background conversations (fast)
    bg_toks_by_ci = [[e2.tokenize(u["embed_text"]) for u in bg] for bg in bg_units_by_idx]

    # Step 7A: Generate all 401 LoCoMo-Plus replies via gpt-4o-2024-08-06
    pred_path = OUT / "preds_locomo_plus_401_gpt4o.jsonl"
    preds = {}
    if pred_path.exists():
        for l in pred_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                preds[r["task"]] = r

    pending = [x for x in all_cases if f"plus-{x[0]}" not in preds]
    print(f"Step 7A LoCoMo-Plus 401 gen ({READER_MODEL}): {len(preds)} cached, {len(pending)} pending", flush=True)
    gen_usd = sum(r.get("usd", 0.0) for r in preds.values())
    lock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def gen_one(case_tuple):
        cid, ci, p_item, ctx, cue_units = case_tuple
        task = f"plus-{cid}"
        units = bg_units_by_idx[ci] + cue_units
        b0, b1 = bg_slices[ci]
        c0, c1 = cue_slices[cid]
        unit_vecs = np.vstack([bg_vecs_all[b0:b1], cue_vecs_all[c0:c1]])
        bm25 = e2.BM25Index(bg_toks_by_ci[ci] + [e2.tokenize(u["embed_text"]) for u in cue_units])
        q_text = "\n".join(f"{t['speaker']}: {t['text']}" for t in ctx["query_turns"])

        # 1-shot query expansion via gpt-4o-mini-2024-07-18
        exp_raw, exp_u = call_pinned_chat(EXPAND_MODEL, [{"role": "system", "content": lp.EXPAND_SYSTEM}, {"role": "user", "content": q_text}], max_tokens=160)
        exp_qs = []
        m_arr = re.search(r"\[.*\]", exp_raw, re.DOTALL)
        if m_arr:
            try:
                exp_qs = [str(x).strip() for x in json.loads(m_arr.group(0)) if str(x).strip()][:4]
            except Exception:
                pass
        all_qs = [q_text] + exp_qs
        q_vecs, q_emb_u = embed_3small(all_qs, batch_size=16)

        n = len(units)
        rrf = np.zeros(n, dtype=np.float32)
        for qi, (qt, qv) in enumerate(zip(all_qs, q_vecs)):
            w = 1.0 if qi == 0 else 0.75
            ds = unit_vecs @ qv
            bs = bm25.score(e2.tokenize(qt))
            rd = np.empty(n, dtype=np.int32); rd[np.argsort(-ds)] = np.arange(n)
            rb = np.empty(n, dtype=np.int32); rb[np.argsort(-bs)] = np.arange(n)
            rrf += w * (1.0 / (40.0 + rd) + 0.85 / (40.0 + rb))

        ranked = np.argsort(-rrf).tolist()
        sel, used = set(), 0
        for idx in ranked:
            sk = units[idx]["session_key"]
            blk = [b for b in (idx - 1, idx, idx + 1) if 0 <= b < n and units[b]["session_key"] == sk]
            new_b = [b for b in blk if b not in sel]
            if not new_b:
                continue
            add = sum(len((units[b]["render"] + "\n").encode("utf-8")) for b in new_b)
            if used + add <= 8192:
                sel.update(new_b); used += add
            elif idx not in sel:
                cb = len((units[idx]["render"] + "\n").encode("utf-8"))
                if used + cb <= 8192:
                    sel.add(idx); used += cb
            if 8192 - used < 140:
                break
        ordered = sorted(sel)
        ctx_str = "\n".join(units[i]["render"] for i in ordered)
        while len(ctx_str.encode("utf-8")) > 8192 and ordered:
            ordered.pop()
            ctx_str = "\n".join(units[i]["render"] for i in ordered)

        cue_hit = any(units[i]["session_key"] == "cue" for i in ordered)
        user_msg = f"Past conversation excerpts:\n{ctx_str}\n\nCurrent conversation:\n{q_text}\n\nReply naturally and concisely:"
        ans, ans_u = call_pinned_chat(READER_MODEL, [{"role": "system", "content": lp.ANSWER_SYSTEM}, {"role": "user", "content": user_msg}], max_tokens=256)
        cost = usd_chat(EXPAND_MODEL, exp_u) + q_emb_u + usd_chat(READER_MODEL, ans_u)
        return {
            "task": task, "case_id": cid, "category": p_item.get("relation_type", "unknown").lower(),
            "in_heldout80": cid in heldout_ids, "cue_in_ctx": cue_hit,
            "answer": ans, "usd": cost,
        }

    if pending:
        with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(gen_one, x) for x in pending]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    preds[rec["task"]] = rec
                    gen_usd += rec["usd"]
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 50 == 0 or done == len(pending):
                        print(f"  [plus gen] {done}/{len(pending)} ({time.monotonic()-t0:.1f}s, usd=${gen_usd:.3f})", flush=True)

    # Step 7B: Judge all 401 with official gpt-4o-2024-08-06 Cognitive template
    grade_path = OUT / "grades_locomo_plus_401_gpt4o.jsonl"
    grades = {}
    if grade_path.exists():
        for l in grade_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                grades[r["task"]] = r

    pending_g = [x for x in all_cases if f"plus-{x[0]}" not in grades]
    print(f"Step 7B LoCoMo-Plus 401 judge ({JUDGE_MODEL}): {len(grades)} cached, {len(pending_g)} pending", flush=True)
    judge_usd = sum(r.get("usd", 0.0) for r in grades.values())

    def judge_one(case_tuple):
        cid, ci, p_item, ctx, _ = case_tuple
        task = f"plus-{cid}"
        cue = "\n".join(t["speaker"] + "：" + t["text"] for t in ctx["cue_turns"])
        prompt = COGNITIVE_TEMPLATE.format(evidence=cue, pred=preds[task]["answer"])
        raw, u = call_pinned_chat(JUDGE_MODEL, [{"role": "user", "content": prompt}], max_tokens=250)
        lbl = parse_cog_label(raw)
        return {
            "task": task, "case_id": cid, "category": preds[task]["category"],
            "in_heldout80": cid in heldout_ids, "label": lbl, "score": 1 if lbl == "correct" else 0,
            "usd": usd_chat(JUDGE_MODEL, u),
        }

    if pending_g:
        done_g = 0
        with grade_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(judge_one, x) for x in pending_g]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    grades[rec["task"]] = rec
                    judge_usd += rec["usd"]
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_g += 1
                    if done_g % 50 == 0 or done_g == len(pending_g):
                        print(f"  [plus judge] {done_g}/{len(pending_g)} (usd=${judge_usd:.3f})", flush=True)

    # Step 7C: Cross-judge archived heldout-80 branch_only & dual with gpt-4o-2024-08-06 for Cohen's kappa
    cal_path = OUT / "grades_locomo_plus_archived80_gpt4o.jsonl"
    cal = {}
    if cal_path.exists():
        for l in cal_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                cal[(r["arm"], r["task"])] = r

    bench_dir = ROOT / "artifacts/pledgemem-bench/results/locomo-plus"
    arm_pred_dirs = {
        "archived_branch_only": (bench_dir / "branch-only-80-thinking/predictions", "-pledgemem_branch_only.json"),
        "archived_dual": (bench_dir / "branch-only-80/frozen-predictions", "-pledgemem_dual.json"),
    }
    arm_qwen_dirs = {
        "archived_branch_only": (bench_dir / "branch-only-80-thinking/grades-qwen4max", "-pledgemem_branch_only.json"),
        "archived_dual": (bench_dir / "branch-only-80/grades-qwen4max", "-pledgemem_dual.json"),
    }
    cal_jobs = []
    for arm, (pdir, suf) in arm_pred_dirs.items():
        for cid in sorted(heldout_ids):
            task = f"plus-{cid}"
            if (arm, task) in cal:
                continue
            pp = pdir / f"{task}{suf}"
            if pp.exists():
                cal_jobs.append((arm, cid, json.loads(pp.read_text())["text"]))

    cal_usd = sum(r.get("usd", 0.0) for r in cal.values())
    if cal_jobs:
        print(f"Step 7C cross-judging {len(cal_jobs)} archived heldout-80 predictions with {JUDGE_MODEL}...", flush=True)
        case_by_cid = {x[0]: x for x in all_cases}

        def do_cal(j):
            arm, cid, txt = j
            _, _, _, ctx, _ = case_by_cid[cid]
            cue = "\n".join(t["speaker"] + "：" + t["text"] for t in ctx["cue_turns"])
            prompt = COGNITIVE_TEMPLATE.format(evidence=cue, pred=txt)
            raw, u = call_pinned_chat(JUDGE_MODEL, [{"role": "user", "content": prompt}], max_tokens=250)
            lbl = parse_cog_label(raw)
            return {"arm": arm, "task": f"plus-{cid}", "case_id": cid, "label": lbl, "score": 1 if lbl == "correct" else 0, "usd": usd_chat(JUDGE_MODEL, u)}

        with cal_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=12) as pool:
            for f in as_completed([pool.submit(do_cal, j) for j in cal_jobs]):
                rec = f.result()
                with lock:
                    cal[(rec["arm"], rec["task"])] = rec
                    cal_usd += rec["usd"]
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()

    def summarize(rows):
        n = len(rows); k = sum(r["score"] for r in rows)
        by_cat = {}
        for cat in ("causal", "state", "goal", "value"):
            sub = [r for r in rows if r["category"] == cat]
            kc = sum(r["score"] for r in sub)
            by_cat[cat] = {"n": len(sub), "correct": kc, "accuracy": round(kc / len(sub), 4) if sub else 0.0, "wilson95": wilson_ci(kc, len(sub))}
        return {"n": n, "correct": k, "accuracy": round(k / n, 4), "wilson95": wilson_ci(k, n), "by_category": by_cat}

    all_rows = [grades[f"plus-{cid}"] for cid in range(len(plus))]
    ho_rows = [r for r in all_rows if r["in_heldout80"]]

    cal_summary = {}
    for arm, (qdir, suf) in arm_qwen_dirs.items():
        gpt_map = {f"plus-{cid}": cal[(arm, f"plus-{cid}")]["score"] for cid in sorted(heldout_ids) if (arm, f"plus-{cid}") in cal}
        qwen_map = {}
        for cid in sorted(heldout_ids):
            qp = qdir / f"plus-{cid}{suf}"
            if qp.exists():
                qwen_map[f"plus-{cid}"] = json.loads(qp.read_text())["score"]
        k_gpt = sum(gpt_map.values())
        cal_summary[arm] = {
            "n": len(gpt_map), "gpt4o_correct": k_gpt, "gpt4o_accuracy": round(k_gpt / len(gpt_map), 4) if gpt_map else 0.0,
            "wilson95": wilson_ci(k_gpt, len(gpt_map)),
            "vs_qwen4max": cohen_kappa(gpt_map, qwen_map) if gpt_map and qwen_map else {},
        }

    report = {
        "experiment": "Step 7: LoCoMo-Plus FULL 401 official gpt-4o-2024-08-06 parity (E2 M-Hybrid 8 kB + query expansion) + archived heldout-80 gpt-4o cross-judge",
        "embed_model": EMBED_MODEL,
        "reader_model": READER_MODEL,
        "judge_model": JUDGE_MODEL,
        "full_401": summarize(all_rows),
        "heldout_80_slice": summarize(ho_rows),
        "cue_in_ctx_rate_401": round(sum(1 for cid in range(len(plus)) if preds[f"plus-{cid}"]["cue_in_ctx"]) / len(plus), 4),
        "archived_heldout80_gpt4o_rejudge": cal_summary,
        "acl2026_published_baselines_401": {
            "standard_rag": 0.298, "mem0": 0.414, "gpt4o_full_context": 0.419,
            "a_mem": 0.424, "secom": 0.426, "gemini_2_5_pro_1m": 0.457,
        },
        "spend_usd": {
            "embed": round(embed_usd, 4), "gen": round(gen_usd, 4),
            "judge_401": round(judge_usd, 4), "cal_80": round(cal_usd, 4),
            "total": round(embed_usd + gen_usd + judge_usd + cal_usd, 4),
        },
    }
    (OUT / "locomo_plus_official_401_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
