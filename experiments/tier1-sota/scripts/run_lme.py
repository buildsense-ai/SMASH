#!/usr/bin/env python3
"""LongMemEval-S runner (Phase 1b dev on seen-254; Phase 3 frozen second-use holdout on unseen-246).

Reader: pinned gpt-4o-2024-08-06 evidence-first reader (`lme` mode). Judge: pinned gpt-4o-2024-08-06 with the
verbatim official evaluate_qa.py prompts (run_e2_lme.get_anscheck_prompt), max_tokens=10.

Arms:
  e2r      : frozen E2 16 kB selection (identical to Step 4) + evidence-first reader
  optav2r  : rank-aware Opt A' v2 (trunc 200 B, rank_k frozen in p0_k_audit on seen-254) + evidence-first reader
  selbr    : selective 1-round Branch on top of --base arm. Trigger (fixed before any run): aggregation /
             multi-session cue in the question (AGG_RE) OR the base pass returned empty notes. Non-triggered
             questions keep the base answer unchanged. Branch controller: --branch-model (mini|4o).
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

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sp_lib as sp  # noqa: E402
import sp_cache  # noqa: E402
import lme_common as lc  # noqa: E402
import opta_v2_packer as pk  # noqa: E402
import evidence_reader as er  # noqa: E402
import branch_search as bs  # noqa: E402

CACHE = sp_cache.ChatCache(HERE / "lme_chat_cache.jsonl")
LOCK = threading.Lock()
BUDGET = 16384
RANK_K = 5          # frozen by p0_k_audit.json (seen-254 only)
TRUNC = 200
READER_MAX_TOKENS = 1000
AGG_RE = re.compile(r"\b(how many|how much|in total|total|altogether|combined|number of|count|sum|average|"
                    r"all the|each of|every|list)\b", re.IGNORECASE)
GROUPS = ("knowledge-update", "temporal-reasoning", "multi-session", "single-session-user",
          "single-session-assistant", "single-session-preference", "abstention")


def base_selection(qid: str, mode: str, budget: int = BUDGET, exclude: set[int] | None = None):
    units, vecs, bm25, qdate = lc.prep(qid)
    q = lc.dataset()[qid]["question"]
    sel, tr, _ = pk.select(q, lc.qvecs()[qid], qdate, units, vecs, bm25, budget,
                           mode="e2" if mode == "e2r" else "opta_v2", trunc_bytes=TRUNC, rank_k=RANK_K)
    if exclude:
        sel = set(sel) - set(exclude)
        tr = set(tr) - set(exclude)
    return sel, tr


def read(qid: str, ctx: str, delivered: list[int], stage: str) -> dict:
    case = lc.dataset()[qid]
    _, _, _, qdate = lc.prep(qid)
    msgs = er.messages("lme", ctx, case["question"], qdate.strftime("%Y-%m-%d %H:%M"))
    r = CACHE.call(sp.GPT4O, sp.GPT4O_PIN, msgs, max_tokens=READER_MAX_TOKENS, json_mode=True,
                   script="run_lme", stage=stage, key=qid)
    ans, obj, ok = er.parse(r["raw"])
    return {"answer": ans, "parse_ok": ok, "n_notes": er.n_notes(obj),
            "citation": er.citation_stats(obj, {f"t{i}" for i in delivered}), "reader_raw": r["raw"],
            "usd": r["usd_this_call"], "cache_hit": r["cache_hit"], "model": r["model"],
            "system_fingerprint": r["fp"], "finish_reason": r["finish_reason"]}


def gen(arm: str, qid: str, base_preds: dict | None, branch_model: str) -> dict:
    units, vecs, bm25, qdate = lc.prep(qid)
    case = lc.dataset()[qid]
    rec = {"question_id": qid, "arm": arm, "group": lc.group_of(qid)}
    if arm in ("e2r", "optav2r"):
        sel, tr = base_selection(qid, arm)
        ctx, ordered = pk.render_tagged(units, sel, tr, TRUNC)
        gold = [i for i, u in enumerate(units) if u["has_answer"]]
        r = read(qid, ctx, ordered, f"reader_{arm}")
        rec.update(r)
        rec.update({"ctx_bytes": len(ctx.encode()), "n_truncated": len(tr),
                    "gold_full": sum(1 for g in gold if g in sel and g not in tr), "n_gold": len(gold)})
        return rec
    # selective Branch on top of base arm
    base = base_preds[qid]
    triggered = bool(AGG_RE.search(case["question"])) or base["n_notes"] == 0
    rec.update({"base_arm": base["arm"], "triggered": triggered})
    if not triggered:
        rec.update({k: base[k] for k in ("answer", "parse_ok", "n_notes", "citation", "model", "system_fingerprint")})
        rec.update({"usd": 0.0, "reused_base": True})
        return rec
    model, pin = (sp.MINI, sp.MINI_PIN) if branch_model == "mini" else (sp.GPT4O, sp.GPT4O_PIN)
    adapter = bs.LmeAdapter(units, vecs, bm25, lambda qs: sp.embed(qs, script="run_lme", stage="branch_embed"))
    b = bs.run_branch(adapter, case["question"], qdate.strftime("%Y-%m-%d %H:%M"), model=model, pin=pin,
                      script="run_lme", key=f"selbr-{qid}", max_rounds=1)
    ev = b["evidence"]
    ev_bytes = sum(len((units[i]["render"] + "\n").encode()) for i in ev)
    sel, tr = base_selection(qid, base["arm"], max(0, BUDGET - ev_bytes), exclude=set(ev))
    new_ev = [i for i in ev]
    ctx_rest, ordered = pk.render_tagged(units, sel, tr, TRUNC)
    if ev:
        ev_lines = "\n".join(f"[t{i}] [{units[i]['date_time']} | session {units[i]['session_id']}] {units[i]['speaker']}: {units[i]['text']}"
                             for i in sorted(ev, key=lambda i: (units[i]["ts"], units[i]["pos"])))
        ctx = (f"Memory search result (turns found by a targeted search; link: {b['link']}):\n{ev_lines}\n\n"
               f"Other retrieved excerpts:\n{ctx_rest}")
    else:
        ctx = ctx_rest
    r = read(qid, ctx, sorted(set(ordered) | set(new_ev)), "reader_selbr")
    rec.update(r)
    rec.update({"usd": r["usd"] + b["usd"], "branch_evidence": [f"t{i}" for i in ev], "branch_link": b["link"],
                "branch_trace": b["trace"], "branch_usd": b["usd"], "reused_base": False, "ctx_bytes": len(ctx.encode())})
    return rec


def judge(rec: dict) -> dict:
    qid = rec["question_id"]
    case = lc.dataset()[qid]
    is_abs = "_abs" in qid
    prompt = lc.lme.get_anscheck_prompt(case["question_type"], case["question"], str(case["answer"]), rec["answer"], abstention=is_abs)
    r = CACHE.call(sp.GPT4O, sp.GPT4O_PIN, [{"role": "user", "content": prompt}], max_tokens=10, json_mode=False,
                   script="run_lme", stage=f"judge_{rec['arm']}", key=qid)
    return {"question_id": qid, "arm": rec["arm"], "group": rec["group"], "raw": r["raw"][:50],
            "score": 1 if r["raw"].strip().lower().startswith("yes") else 0, "usd": r["usd_this_call"], "model": r["model"]}


def tag_of(arm, base, bmodel):
    return arm if arm != "selbr" else f"selbr_{base}_{bmodel}"


def run_arm(arm, qids, workers, base, bmodel):
    tag = tag_of(arm, base, bmodel)
    pp, gp = HERE / f"preds_lme_{tag}.jsonl", HERE / f"grades_lme_{tag}.jsonl"
    preds = {r["question_id"]: r for r in sp.load_jsonl(pp)}
    base_preds = {r["question_id"]: r for r in sp.load_jsonl(HERE / f"preds_lme_{base}.jsonl")} if arm == "selbr" else None
    if arm == "selbr":
        miss = [q for q in qids if q not in base_preds]
        if miss:
            raise SystemExit(f"base arm {base} missing {len(miss)} predictions")
    todo = [q for q in qids if q not in preds]
    print(f"[{tag}] gen {len(preds)} cached, {len(todo)} pending | spend ${sp.ledger_total_usd():.3f}", flush=True)
    errs = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(gen, arm, q, base_preds, bmodel): q for q in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
            except Exception as exc:
                errs += 1
                print(f"  [{tag}] ERR {futs[f]}: {exc}", flush=True)
                continue
            sp.append_jsonl(pp, rec, LOCK)
            preds[rec["question_id"]] = rec
            if i % 25 == 0 or i == len(todo):
                print(f"  [{tag}] gen {i}/{len(todo)} spend ${sp.ledger_total_usd():.3f}", flush=True)
    grades = {r["question_id"]: r for r in sp.load_jsonl(gp)}
    todo_g = [q for q in qids if q in preds and q not in grades]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(judge, preds[q]): q for q in todo_g}
        for f in as_completed(futs):
            try:
                g = f.result()
            except Exception as exc:
                errs += 1
                print(f"  [{tag}] JUDGE ERR {futs[f]}: {exc}", flush=True)
                continue
            sp.append_jsonl(gp, g, LOCK)
            grades[g["question_id"]] = g
    return tag, preds, grades, errs


def summarize(tag, preds, grades, qids):
    rows = [grades[q] for q in qids if q in grades]
    n, k = len(rows), sum(r["score"] for r in rows)
    by = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["group"]][0] += 1
        by[r["group"]][1] += r["score"]
    P = [preds[q] for q in qids if q in preds]
    cited = sum(p["citation"]["cited"] for p in P)
    valid = sum(p["citation"]["valid"] for p in P)
    out = {"arm": tag, "n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0, "wilson95": sp.wilson_ci(k, n),
           "by_group": {g: {"n": by[g][0], "correct": by[g][1]} for g in GROUPS if by[g][0]},
           "parse_failures": sum(1 for p in P if not p["parse_ok"]),
           "citation_validity": {"cited_ids": cited, "valid_ids": valid, "rate": round(valid / cited, 4) if cited else None},
           "usd_gen": round(sum(p.get("usd", 0) for p in P), 4), "usd_judge": round(sum(r["usd"] for r in rows), 4)}
    if P and "triggered" in P[0]:
        out["triggered"] = sum(1 for p in P if p.get("triggered"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["seen254", "unseen246"])
    ap.add_argument("--arms", required=True)
    ap.add_argument("--base", default="e2r")
    ap.add_argument("--branch-model", default="mini", choices=["mini", "4o"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--confirm-frozen", action="store_true")
    args = ap.parse_args()
    seen, unseen = lc.splits()
    if args.split == "unseen246":
        if not args.confirm_frozen:
            raise SystemExit("unseen246 requires --confirm-frozen (Phase 3 freeze record committed)")
        fz = json.loads((sp.ROOT / "experiments/tier1-sota/freeze_lme.json").read_text())
        for rel, want in fz["frozen_code_sha256"].items():
            if sp.sha256_file(HERE / pathlib.Path(rel).name) != want:
                raise SystemExit(f"HARD FAIL: frozen hash mismatch {rel}")
    qids = seen if args.split == "seen254" else unseen
    if args.limit:
        qids = qids[: args.limit]
    for arm in args.arms.split(","):
        tag, preds, grades, errs = run_arm(arm, qids, args.workers, args.base, args.branch_model)
        print(json.dumps(summarize(tag, preds, grades, qids), indent=1), flush=True)
        if errs:
            print(f"WARNING {tag}: {errs} errors; rerun", flush=True)
    print(f"TOTAL LEDGER SPEND ${sp.ledger_total_usd():.4f}", flush=True)


if __name__ == "__main__":
    main()
