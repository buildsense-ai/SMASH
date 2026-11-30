#!/usr/bin/env python3
"""Stage runner for LoCoMo-Plus v2 (heldout-80 gates P2a/P2b and the pre-registered P3 run).

  run_stage.py p2a            selector only on heldout-80; gate cue_selected >= 46/80
  run_stage.py p2b            reader + official judge on heldout-80 (requires P2a PASS); gate >= 44/80
  run_stage.py p3 --confirm-prereg   abduction -> window -> selector -> reader -> judge on the 321
                              (requires committed, unmodified preregistration_plus321.json with matching hashes)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402
import p1_abduction as P1  # noqa: E402
import pipeline as PL  # noqa: E402

ROOT = L.ROOT
PREREG = ROOT / "experiments" / "tier1-sota" / "preregistration_plus321.json"
LK = threading.Lock()
P2A_GATE, P2B_GATE = 46, 44


def check_prereg() -> dict:
    rel = str(PREREG.relative_to(ROOT))
    if not PREREG.exists():
        raise SystemExit("HARD FAIL: preregistration missing")
    if not subprocess.run(["git", "log", "--oneline", "-1", "--", rel], capture_output=True, text=True, cwd=ROOT).stdout.strip():
        raise SystemExit("HARD FAIL: preregistration not committed")
    if subprocess.run(["git", "status", "--porcelain", "--", rel], capture_output=True, text=True, cwd=ROOT).stdout.strip():
        raise SystemExit("HARD FAIL: preregistration modified after commit")
    pre = json.loads(PREREG.read_text())
    for name, want in pre["frozen_code_sha256"].items():
        if L.sp.sha256_file(HERE / name) != want:
            raise SystemExit(f"HARD FAIL: frozen file hash mismatch: {name}")
    return pre


def pmap(fn, items, workers, label):
    out, errs = {}, 0
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(fn, c): c for c in items}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                out[futs[f]] = f.result()
            except (L.sp.PinnedModelError, L.sp.SpendCapError):
                raise
            except Exception as exc:
                errs += 1
                print(f"  [{label}] ERR plus-{futs[f]}: {exc}", flush=True)
            if k % 40 == 0:
                print(f"  [{label}] {k}/{len(items)} spend ${L.ledger_total():.4f}", flush=True)
    return out, errs


def stage_select(cids, tag, workers):
    abd = P1.run_abduction(cids, L.DATA / f"p1_abduction_{tag}.jsonl", workers)
    miss = [c for c in cids if c not in abd]
    if miss:
        raise SystemExit(f"abduction incomplete ({len(miss)}); rerun to refill")
    vec = P1.embed_hypotheses(abd, cids, L.DATA / "p1_hyp_vecs.npz")
    path = L.DATA / f"sel_{tag}.jsonl"
    done = {r["cid"]: r for r in L.sp.load_jsonl(path)}
    todo = [c for c in cids if c not in done]
    wins = {c: PL.window(c, abd[c], vec) for c in todo}
    print(f"[selector] {len(done)} cached, {len(todo)} pending", flush=True)

    def one(c):
        rec = {"cid": c, "window": wins[c], **PL.select(c, wins[c])}
        L.sp.append_jsonl(path, rec, LK)
        return rec
    new, errs = pmap(one, todo, workers, "selector")
    done.update(new)
    return done, abd, errs


def summarize_sel(S, cids):
    rows = [S[c] for c in cids if c in S]
    return {"n": len(rows), "cue_in_window": sum(r["cue_in_window"] for r in rows),
            "cue_selected": sum(r["cue_selected"] for r in rows),
            "empty_selection": sum(1 for r in rows if not r["selected_units"]),
            "invalid_selection_counted_empty": sum(1 for r in rows if r["selection_error"]),
            "multi_selection": sum(1 for r in rows if len(r["selected_units"]) > 1),
            "cue_selected_given_in_window": f"{sum(r['cue_selected'] for r in rows)}/{sum(r['cue_in_window'] for r in rows)}",
            "selector_usd": round(sum(r["usd"] for r in rows), 4)}


def stage_read_judge(S, cids, tag, workers):
    path = L.DATA / f"preds_{tag}.jsonl"
    gpath = L.DATA / f"grades_{tag}.jsonl"
    P = {r["cid"]: r for r in L.sp.load_jsonl(path)}
    G = {r["cid"]: r for r in L.sp.load_jsonl(gpath)}

    def rd(c):
        rec = {"cid": c, "task": f"plus-{c}", "category": L.pc.case_index(c)["category"],
               "cue_selected": S[c]["cue_selected"], **PL.read(c, S[c]["selected_units"])}
        L.sp.append_jsonl(path, rec, LK)
        return rec
    new, e1 = pmap(rd, [c for c in cids if c not in P], workers, "reader")
    P.update(new)

    def jd(c):
        g = {"cid": c, "task": f"plus-{c}", "category": P[c]["category"], **L.judge(c, P[c]["answer"], f"judge_{tag}")}
        L.sp.append_jsonl(gpath, g, LK)
        return g
    newg, e2 = pmap(jd, [c for c in cids if c in P and c not in G], workers, "judge")
    G.update(newg)
    return P, G, e1 + e2


def summarize_rj(P, G, cids):
    rows = [(P[c], G[c]) for c in cids if c in P and c in G]
    n, k = len(rows), sum(g["score"] for _, g in rows)
    words = [p["reply_words"] for p, _ in rows]
    by_cat = {}
    for cat in ("causal", "state", "goal", "value"):
        sub = [g for p, g in rows if p["category"] == cat]
        by_cat[cat] = {"n": len(sub), "correct": sum(g["score"] for g in sub)}
    fb = [(p, g) for p, g in rows if p["fallback"]]
    sel = [(p, g) for p, g in rows if not p["fallback"]]
    return {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0.0, "wilson95": L.sp.wilson_ci(k, n),
            "by_category": by_cat,
            "fallback": {"n": len(fb), "correct": sum(g["score"] for _, g in fb),
                         "cue_in_fallback_ctx": sum(p["cue_in_reader_ctx"] for p, _ in fb)},
            "selected_path": {"n": len(sel), "correct": sum(g["score"] for _, g in sel),
                              "cue_selected": sum(p["cue_selected"] for p, _ in sel),
                              "correct_when_cue_selected": sum(g["score"] for p, g in sel if p["cue_selected"]),
                              "correct_when_wrong_quote": sum(g["score"] for p, g in sel if not p["cue_selected"])},
            "reply_words": {"mean": round(statistics.mean(words), 1) if words else 0, "median": statistics.median(words) if words else 0,
                            "max": max(words) if words else 0, "over_60": sum(1 for w in words if w > 60)},
            "reply_sentences_over_3": sum(1 for p, _ in rows if p["reply_sentences"] > 3),
            "judge_parse_failures": sum(1 for _, g in rows if not g["judge_parse_ok"]),
            "models": sorted({p["model"] for p, _ in rows} | {g["model"] for _, g in rows}),
            "usd_reader": round(sum(p["usd"] for p, _ in rows), 4), "usd_judge": round(sum(g["usd"] for _, g in rows), 4)}


def step7_reply_words(cids):
    import re  # noqa: F401
    S7 = {r["case_id"]: r for r in L.sp.load_jsonl(ROOT / "runs/official-parity/preds_locomo_plus_401_gpt4o.jsonl")}
    w = [len(S7[c]["answer"].split()) for c in cids if c in S7]
    return {"mean": round(statistics.mean(w), 1), "median": statistics.median(w), "max": max(w), "over_60": sum(1 for x in w if x > 60)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["p2a", "p2b", "p3"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--confirm-prereg", action="store_true")
    a = ap.parse_args()
    held = L.pc.corpus()["heldout"]
    if a.stage == "p2a":
        S, _, errs = stage_select(held, "heldout80", a.workers)
        s = summarize_sel(S, held)
        s.update(gate=f"cue_selected >= {P2A_GATE}/80", gate_pass=s["cue_selected"] >= P2A_GATE and s["n"] == 80,
                 errors=errs, ledger_total_usd=round(L.ledger_total(), 4))
        (L.DATA / "p2a_report.json").write_text(json.dumps(s, indent=1) + "\n")
        print(json.dumps(s, indent=1))
        print("P2a GATE:", "PASS" if s["gate_pass"] else "FAIL")
    elif a.stage == "p2b":
        p2a = json.loads((L.DATA / "p2a_report.json").read_text())
        if not p2a["gate_pass"]:
            raise SystemExit("P2a did not pass; P2b is not allowed")
        S = {r["cid"]: r for r in L.sp.load_jsonl(L.DATA / "sel_heldout80.jsonl")}
        P, G, errs = stage_read_judge(S, held, "heldout80", a.workers)
        s = summarize_rj(P, G, held)
        s7 = step7_reply_words(held)
        s.update(step7_e2_reply_words_heldout80=s7, gate=f"correct >= {P2B_GATE}/80",
                 length_guardrail="0 replies > 60 words",
                 gate_pass=s["correct"] >= P2B_GATE and s["n"] == 80 and s["reply_words"]["over_60"] == 0,
                 errors=errs, ledger_total_usd=round(L.ledger_total(), 4))
        (L.DATA / "p2b_report.json").write_text(json.dumps(s, indent=1) + "\n")
        print(json.dumps(s, indent=1))
        print("P2b GATE:", "PASS" if s["gate_pass"] else "FAIL")
    else:
        if not a.confirm_prereg:
            raise SystemExit("p3 requires --confirm-prereg")
        pre = check_prereg()
        cids = sorted(pre["unseen_ids"])
        assert len(cids) == 321 and not set(cids) & set(held)
        S, _, e0 = stage_select(cids, "unseen321", a.workers)
        miss = [c for c in cids if c not in S]
        if miss:
            raise SystemExit(f"selector incomplete ({len(miss)}); rerun to refill (429 refills only)")
        P, G, e1 = stage_read_judge(S, cids, "unseen321", a.workers)
        s = {"selection": summarize_sel(S, cids), "read_judge": summarize_rj(P, G, cids), "errors": e0 + e1,
             "ledger_total_usd": round(L.ledger_total(), 4)}
        (L.DATA / "p3_raw_summary.json").write_text(json.dumps(s, indent=1) + "\n")
        print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
