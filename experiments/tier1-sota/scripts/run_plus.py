#!/usr/bin/env python3
"""LoCoMo-Plus runner (Phase 1a dev on heldout-80; Phase 2 frozen run on the 321 Branch-unseen questions).

Arms (all readers = pinned gpt-4o-2024-08-06 evidence-first reader in `plus` mode; judge = pinned
gpt-4o-2024-08-06 with the exact upstream PROMPT_TEMPLATES['Cognitive']):
  e2r    : E2 M-Hybrid 8 kB (Step 7 retrieval: query + 1-shot gpt-4o-mini expansion) + evidence-first reader
  br4o   : Selective Iterative Branch (gpt-4o controller) + E2 fill to 8 kB + evidence-first reader
  brmini : Selective Iterative Branch (gpt-4o-mini controller) + E2 fill to 8 kB + evidence-first reader

Usage:
  run_plus.py --split heldout80 --arms e2r,br4o,brmini
  run_plus.py --split unseen321 --arms <winner> --confirm-prereg      (requires committed preregistration)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sp_lib as sp  # noqa: E402
import sp_cache  # noqa: E402
import plus_common as pc  # noqa: E402
import evidence_reader as er  # noqa: E402
import branch_search as bs  # noqa: E402

ROOT = sp.ROOT
PREREG = ROOT / "experiments" / "tier1-sota" / "preregistration_plus321.json"
EXP_CACHE = HERE / "plus_e2_rank_cache.jsonl"
CACHE = sp_cache.ChatCache(HERE / "plus_chat_cache.jsonl")
LOCK = threading.Lock()
READER_MAX_TOKENS = 700


def check_prereg():
    if not PREREG.exists():
        raise SystemExit("HARD FAIL: preregistration_plus321.json missing")
    r = subprocess.run(["git", "log", "--oneline", "-1", "--", str(PREREG.relative_to(ROOT))], capture_output=True, text=True, cwd=ROOT)
    if not r.stdout.strip():
        raise SystemExit("HARD FAIL: preregistration_plus321.json not committed")
    r2 = subprocess.run(["git", "status", "--porcelain", "--", str(PREREG.relative_to(ROOT))], capture_output=True, text=True, cwd=ROOT)
    if r2.stdout.strip():
        raise SystemExit("HARD FAIL: preregistration_plus321.json has uncommitted modifications")
    pre = json.loads(PREREG.read_text())
    for rel, want in pre["frozen_code_sha256"].items():
        got = sp.sha256_file(ROOT / rel) if (ROOT / rel).exists() else sp.sha256_file(HERE / pathlib.Path(rel).name)
        if got != want:
            raise SystemExit(f"HARD FAIL: frozen file hash mismatch for {rel}")
    return pre


def e2_rank(cid: int) -> dict:
    """Step-7-identical E2 ranking (query + gpt-4o-mini expansion), cached per case."""
    with LOCK:
        if not hasattr(e2_rank, "rows"):
            e2_rank.rows = {r["cid"]: r for r in sp.load_jsonl(EXP_CACHE)}
        if cid in e2_rank.rows:
            return e2_rank.rows[cid]
    ix = pc.case_index(cid)
    raw, usage, _ = sp.chat(sp.MINI, sp.MINI_PIN, [{"role": "system", "content": pc.EXPAND_SYSTEM}, {"role": "user", "content": ix["q_text"]}],
                            max_tokens=160, script="run_plus", stage="expand", key=f"plus-{cid}")
    exp_qs = pc.parse_expansion(raw)
    qs = [ix["q_text"]] + exp_qs
    qv = sp.embed(qs, script="run_plus", stage="expand_embed")
    rrf = pc.rrf_scores(ix, qs, qv, [1.0] + [0.75] * len(exp_qs))
    rec = {"cid": cid, "expansions": exp_qs, "ranked": np.argsort(-rrf)[:600].tolist()}
    with LOCK:
        e2_rank.rows[cid] = rec
        with open(EXP_CACHE, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def embed_queries(qs):
    return sp.embed(qs, script="run_plus", stage="branch_embed")


def reader(ix, ctx_str: str, delivered: list[int], key: str, stage: str) -> dict:
    msgs = er.messages("plus", ctx_str, ix["q_text"], ix["qdate"])
    r = CACHE.call(sp.GPT4O, sp.GPT4O_PIN, msgs, max_tokens=READER_MAX_TOKENS, json_mode=True,
                   script="run_plus", stage=stage, key=key)
    ans, obj, ok = er.parse(r["raw"])
    cit = er.citation_stats(obj, {ix["units"][i]["tid"] for i in delivered})
    return {"answer": ans, "parse_ok": ok, "n_notes": er.n_notes(obj), "citation": cit, "raw": r["raw"],
            "usd": r["usd_this_call"], "cache_hit": r["cache_hit"], "model": r["model"], "fp": r["fp"],
            "finish_reason": r["finish_reason"]}


def gen(arm: str, cid: int) -> dict:
    ix = pc.case_index(cid)
    units = ix["units"]
    rk = e2_rank(cid)
    key = f"plus-{cid}"
    rec = {"task": key, "cid": cid, "arm": arm, "category": ix["category"]}
    usd = 0.0
    if arm == "e2r":
        sel = pc.e2_select(ix, rk["ranked"], pc.BUDGET)
        ctx = pc.render(ix, sel)
        delivered = sel
    else:
        model, pin = (sp.GPT4O, sp.GPT4O_PIN) if arm == "br4o" else (sp.MINI, sp.MINI_PIN)
        b = bs.run_branch(bs.PlusAdapter(ix, embed_queries), ix["q_text"], ix["qdate"], model=model, pin=pin,
                          script="run_plus", key=f"{arm}-{key}")
        usd += b["usd"]
        ev = b["evidence"]
        ev_block = "\n".join(units[i]["line"] for i in sorted(ev, key=lambda i: units[i]["chron"]))
        ev_bytes = sum(len((units[i]["render"] + "\n").encode("utf-8")) for i in ev)
        fill = pc.e2_select(ix, rk["ranked"], max(0, pc.BUDGET - ev_bytes), exclude=set(ev))
        if ev:
            ctx = (f"Memory search result (earlier turn(s) selected as most relevant; link: {b['link']}):\n{ev_block}\n\n"
                   f"Other retrieved excerpts:\n{pc.render(ix, fill)}")
        else:
            ctx = pc.render(ix, fill)
        delivered = sorted(set(ev) | set(fill))
        rec.update({"branch_evidence": [units[i]["tid"] for i in ev], "branch_link": b["link"], "branch_trace": b["trace"],
                    "branch_usd": b["usd"], "branch_finished": b["finished"],
                    "branch_cue_hit": any(units[i]["session_key"] == "cue" for i in ev)})
    r = reader(ix, ctx, delivered, key, f"reader_{arm}")
    usd += r["usd"]
    rec.update({"answer": r["answer"], "parse_ok": r["parse_ok"], "n_notes": r["n_notes"], "citation": r["citation"],
                "reader_raw": r["raw"], "reader_cache_hit": r["cache_hit"], "model": r["model"], "system_fingerprint": r["fp"],
                "finish_reason": r["finish_reason"], "cue_in_ctx": any(units[i]["session_key"] == "cue" for i in delivered),
                "ctx_bytes": len(ctx.encode("utf-8")), "reply_words": len(r["answer"].split()), "usd": usd})
    return rec


def judge(rec: dict) -> dict:
    ix = pc.case_index(rec["cid"])
    prompt = pc.COGNITIVE_TEMPLATE.format(evidence=ix["cue_judge"], pred=rec["answer"])
    r = CACHE.call(sp.GPT4O, sp.GPT4O_PIN, [{"role": "user", "content": prompt}], max_tokens=250, json_mode=False,
                   script="run_plus", stage=f"judge_{rec['arm']}", key=rec["task"])
    import re
    m = re.search(r'"label"\s*:\s*"(correct|wrong)"', r["raw"], re.IGNORECASE)
    if m:
        lbl, ok = m.group(1).lower(), True
    else:
        low = r["raw"].lower()
        ok = ("correct" in low) != ("wrong" in low)
        lbl = "correct" if ("correct" in low and "wrong" not in low) else "wrong"
    return {"task": rec["task"], "cid": rec["cid"], "arm": rec["arm"], "category": rec["category"], "label": lbl,
            "score": 1 if lbl == "correct" else 0, "judge_parse_ok": ok, "judge_raw": r["raw"][:400], "usd": r["usd_this_call"],
            "model": r["model"]}


def run_arm(arm: str, cids: list[int], workers: int):
    pred_path = HERE / f"preds_plus_{arm}.jsonl"
    grade_path = HERE / f"grades_plus_{arm}.jsonl"
    preds = {r["cid"]: r for r in sp.load_jsonl(pred_path)}
    todo = [c for c in cids if c not in preds]
    print(f"[{arm}] gen: {len(preds)} cached, {len(todo)} pending | spend ${sp.ledger_total_usd():.3f}", flush=True)
    errs = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(gen, arm, c): c for c in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
            except (sp.PinnedModelError, sp.SpendCapError):
                raise
            except Exception as exc:
                errs += 1
                print(f"  [{arm}] ERR plus-{futs[f]}: {exc}", flush=True)
                continue
            sp.append_jsonl(pred_path, rec, LOCK)
            preds[rec["cid"]] = rec
            if i % 20 == 0 or i == len(todo):
                print(f"  [{arm}] gen {i}/{len(todo)} spend ${sp.ledger_total_usd():.3f}", flush=True)
    grades = {r["cid"]: r for r in sp.load_jsonl(grade_path)}
    todo_g = [c for c in cids if c in preds and c not in grades]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(judge, preds[c]): c for c in todo_g}
        for f in as_completed(futs):
            try:
                g = f.result()
            except (sp.PinnedModelError, sp.SpendCapError):
                raise
            except Exception as exc:
                errs += 1
                print(f"  [{arm}] JUDGE ERR plus-{futs[f]}: {exc}", flush=True)
                continue
            sp.append_jsonl(grade_path, g, LOCK)
            grades[g["cid"]] = g
    return preds, grades, errs


def summarize(arm, preds, grades, cids) -> dict:
    rows = [grades[c] for c in cids if c in grades]
    n, k = len(rows), sum(r["score"] for r in rows)
    by_cat = {}
    for cat in ("causal", "state", "goal", "value"):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {"n": len(sub), "correct": sum(r["score"] for r in sub)}
    P = [preds[c] for c in cids if c in preds]
    words = [p["reply_words"] for p in P]
    cited = sum(p["citation"]["cited"] for p in P)
    valid = sum(p["citation"]["valid"] for p in P)
    out = {"arm": arm, "n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0.0, "wilson95": sp.wilson_ci(k, n),
           "by_category": by_cat, "cue_in_ctx_rate": round(sum(p["cue_in_ctx"] for p in P) / len(P), 4) if P else 0,
           "parse_failures": sum(1 for p in P if not p["parse_ok"]),
           "judge_parse_failures": sum(1 for r in rows if not r.get("judge_parse_ok", True)),
           "citation_validity": {"cited_ids": cited, "valid_ids": valid, "rate": round(valid / cited, 4) if cited else None,
                                 "answers_all_valid": sum(1 for p in P if p["citation"]["all_valid"]),
                                 "answers_with_citations": sum(1 for p in P if p["citation"]["cited"])},
           "reply_words": {"mean": round(statistics.mean(words), 1) if words else 0, "median": statistics.median(words) if words else 0,
                           "p90": sorted(words)[int(0.9 * (len(words) - 1))] if words else 0, "max": max(words) if words else 0,
                           "over_60": sum(1 for w in words if w > 60)},
           "usd_gen": round(sum(p["usd"] for p in P), 4), "usd_judge": round(sum(r["usd"] for r in rows), 4)}
    if arm != "e2r":
        out["branch_cue_hit_rate"] = round(sum(1 for p in P if p.get("branch_cue_hit")) / len(P), 4) if P else 0
        out["branch_nonempty_rate"] = round(sum(1 for p in P if p.get("branch_evidence")) / len(P), 4) if P else 0
        out["branch_mean_rounds"] = round(statistics.mean(p["branch_trace"]["rounds"] for p in P), 2) if P else 0
        out["branch_usd"] = round(sum(p.get("branch_usd", 0) for p in P), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["heldout80", "unseen321"])
    ap.add_argument("--arms", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--confirm-prereg", action="store_true")
    args = ap.parse_args()
    C = pc.corpus()
    held = C["heldout"]
    if args.split == "heldout80":
        cids = held
    else:
        if not args.confirm_prereg:
            raise SystemExit("unseen321 requires --confirm-prereg after committing the preregistration")
        pre = check_prereg()
        cids = sorted(pre["unseen_ids"])
        assert len(cids) == 321 and not set(cids) & set(held)
    if args.limit:
        cids = cids[: args.limit]
    for arm in args.arms.split(","):
        preds, grades, errs = run_arm(arm, cids, args.workers)
        s = summarize(arm, preds, grades, cids)
        print(json.dumps(s, indent=1), flush=True)
        if errs:
            print(f"WARNING {arm}: {errs} errors; rerun to fill", flush=True)
    print(f"TOTAL LEDGER SPEND ${sp.ledger_total_usd():.4f}", flush=True)


if __name__ == "__main__":
    main()
