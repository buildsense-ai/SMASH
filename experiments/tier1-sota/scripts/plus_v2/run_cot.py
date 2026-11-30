#!/usr/bin/env python3
"""Stage runner for the LoCoMo-Plus v2 CoT-selector push (heldout-80 dev gates, then pre-registered 321 run).

  run_cot.py p2a [--variant v1|v2]   CoT selector on the cached P1 heldout-80 windows; gate cue_selected >= 50/80
                                     (one refinement v2 is allowed only if v1 < 50; final < 48 => STOP)
  run_cot.py p2b                     clean reader + official gpt-4o Cognitive judge on heldout-80 (needs P2a-cot PASS);
                                     gate >= 46/80 (>= 44/80 if cue_selected >= 54/80) and 0 replies > 60 words
  run_cot.py p3 --confirm-prereg     abduction -> 12-lane window -> CoT selector -> reader -> judge on the 321
                                     (requires the committed, unmodified preregistration_plus321.json; hashes checked)
  run_cot.py pilot                   stopped-at-gate report on heldout-80 only -> plus_v2_cot_pilot_report.json ($0)
  run_cot.py report                  final statistics (heldout-80, port-unseen-321, full-401) -> plus_v2_cot_401_report.json

Ledger: runs/plus-v2/openai_spend_ledger_cot.jsonl (fresh), hard cap $9.00 with in-flight margin.
heldout-80 is DEV data for this design (the selector prompt was written after seeing P2a there); the primary
endpoint is the 321 port-unseen questions.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402
import p1_abduction as P1  # noqa: E402
import pipeline as PL  # noqa: E402
import cot_selector as CS  # noqa: E402
import run_stage as RS  # noqa: E402  (pmap, stage_read_judge, summarize_* reused unchanged)

sp = L.sp
# ---- fresh ledger and the $9.00 hard cap for this push ----
sp.LEDGER_PATH = L.DATA / "openai_spend_ledger_cot.jsonl"
sp.CAP_USD = 9.00
sp.SAFETY_MARGIN = 0.25
sp._ledger_state.update(offset=0, total=0.0)

ROOT = L.ROOT
EXP = ROOT / "experiments" / "tier1-sota"
PREREG = EXP / "preregistration_plus321.json"
REPORT = EXP / "plus_v2_cot_401_report.json"
P2A_GATE, P2A_STOP, P2B_GATE, P2B_GATE_RELAXED, P2B_RELAX_IF_SEL = 50, 48, 46, 44, 54
BASELINES = {"acl26_best_gemini25pro_1m": (183, 401), "acl26_gpt4o_full_context": (168, 401)}  # 45.7%, 41.9%
FROZEN = ["pv2_lib.py", "p1_abduction.py", "pipeline.py", "cot_selector.py", "run_stage.py", "run_cot.py"]
SYSTEMS = {"v1": CS.COT_SYSTEM}


def two_prop_z(k1, n1, k2, n2) -> dict:
    p1, p2, p = k1 / n1, k2 / n2, (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    return {"k": k1, "n": n1, "acc": round(p1, 4), "baseline_k": k2, "baseline_n": n2, "baseline_acc": round(p2, 4),
            "z": round(z, 3), "p_one_sided": 0.5 * math.erfc(z / math.sqrt(2)), "p_two_sided": math.erfc(abs(z) / math.sqrt(2))}


def cached_windows() -> dict[int, list[int]]:
    return {r["cid"]: r["split_window"] for r in sp.load_jsonl(L.DATA / "p1_windows_heldout80.jsonl")}


def run_selector(cids, wins, tag, variant, workers):
    path = L.DATA / f"sel_cot_{variant}_{tag}.jsonl"
    done = {r["cid"]: r for r in sp.load_jsonl(path)}
    todo = [c for c in cids if c not in done]
    print(f"[selector_cot {variant}] {len(done)} cached, {len(todo)} pending, ledger ${L.ledger_total():.4f}", flush=True)

    def one(c):
        rec = {"cid": c, "variant": variant, "window": wins[c],
               **CS.select_cot(c, wins[c], system=SYSTEMS[variant], stage=f"selector_cot_{variant}")}
        sp.append_jsonl(path, rec, RS.LK)
        return rec
    new, errs = RS.pmap(one, todo, workers, f"selector_cot_{variant}")
    done.update(new)
    return done, errs


def summarize_sel(S, cids):
    s = RS.summarize_sel(S, cids)
    rows = [S[c] for c in cids if c in S]
    s.update(cue_selected_first=sum(r["cue_selected_first"] for r in rows),
             finish_length=sum(1 for r in rows if r.get("finish_reason") == "length"),
             by_category={cat: {"n": sum(1 for c in cids if L.pc.case_index(c)["category"] == cat),
                                "cue_in_window": sum(S[c]["cue_in_window"] for c in cids if c in S and L.pc.case_index(c)["category"] == cat),
                                "cue_selected": sum(S[c]["cue_selected"] for c in cids if c in S and L.pc.case_index(c)["category"] == cat)}
                          for cat in ("causal", "state", "goal", "value")})
    return s


def p2a(variant, workers):
    held = L.pc.corpus()["heldout"]
    wins = cached_windows()
    assert sorted(wins) == sorted(held), "cached heldout-80 windows incomplete"
    # determinism check: the cached P1 windows must be reproducible from the cached abduction + vectors ($0)
    abd = {r["cid"]: r for r in sp.load_jsonl(L.DATA / "p1_abduction_heldout80.jsonl")}
    vec = P1.embed_hypotheses(abd, held, L.DATA / "p1_hyp_vecs.npz")
    mism = [c for c in held if PL.window(c, abd[c], vec) != wins[c]]
    if mism:
        raise SystemExit(f"cached windows not reproducible: {mism}")
    S, errs = run_selector(held, wins, "heldout80", variant, workers)
    s = summarize_sel(S, held)
    s.update(variant=variant, gate=f"cue_selected >= {P2A_GATE}/80", gate_pass=s["cue_selected"] >= P2A_GATE and s["n"] == 80,
             stop_rule=f"< {P2A_STOP}/80 after the single allowed refinement => STOP", errors=errs,
             p2a_bare_reference={"cue_selected": 26, "empty_selection": 52},
             ledger_cot_usd=round(L.ledger_total(), 4))
    (L.DATA / f"p2a_cot_{variant}_report.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))
    print(f"P2a-cot {variant} GATE:", "PASS" if s["gate_pass"] else "FAIL")


def passing_variant() -> str:
    for v in sorted(SYSTEMS, reverse=True):
        p = L.DATA / f"p2a_cot_{v}_report.json"
        if p.exists() and json.loads(p.read_text())["gate_pass"]:
            return v
    raise SystemExit("no P2a-cot variant passed; P2b is not allowed")


def p2b(workers):
    v = passing_variant()
    held = L.pc.corpus()["heldout"]
    S = {r["cid"]: r for r in sp.load_jsonl(L.DATA / f"sel_cot_{v}_heldout80.jsonl")}
    P, G, errs = RS.stage_read_judge(S, held, "cot_heldout80", workers)
    s = RS.summarize_rj(P, G, held)
    cue_sel = sum(S[c]["cue_selected"] for c in held)
    gate = P2B_GATE_RELAXED if cue_sel >= P2B_RELAX_IF_SEL else P2B_GATE
    s.update(variant=v, cue_selected=cue_sel, step7_e2_reply_words_heldout80=RS.step7_reply_words(held),
             gate=f"correct >= {gate}/80 (46, or 44 if cue_selected >= 54) and 0 replies > 60 words",
             gate_pass=s["correct"] >= gate and s["n"] == 80 and s["reply_words"]["over_60"] == 0,
             errors=errs, ledger_cot_usd=round(L.ledger_total(), 4))
    (L.DATA / "p2b_cot_report.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))
    print("P2b-cot GATE:", "PASS" if s["gate_pass"] else "FAIL")


def check_prereg() -> dict:
    rel = str(PREREG.relative_to(ROOT))
    if not PREREG.exists():
        raise SystemExit("HARD FAIL: preregistration missing")
    if not subprocess.run(["git", "log", "--oneline", "-1", "--", rel], capture_output=True, text=True, cwd=ROOT).stdout.strip():
        raise SystemExit("HARD FAIL: preregistration not committed")
    for f in [rel] + [str((HERE / n).relative_to(ROOT)) for n in FROZEN]:
        if subprocess.run(["git", "status", "--porcelain", "--", f], capture_output=True, text=True, cwd=ROOT).stdout.strip():
            raise SystemExit(f"HARD FAIL: {f} modified after the pre-registration commit")
    pre = json.loads(PREREG.read_text())
    for name, want in pre["frozen_code_sha256"].items():
        if sp.sha256_file(HERE / name) != want:
            raise SystemExit(f"HARD FAIL: frozen file hash mismatch: {name}")
    return pre


def p3(workers):
    pre = check_prereg()
    v = pre["selector_variant"]
    held = L.pc.corpus()["heldout"]
    cids = sorted(pre["port_unseen_ids"])
    assert len(cids) == 321 and not set(cids) & set(held)
    abd = P1.run_abduction(cids, L.DATA / "p1_abduction_unseen321.jsonl", workers)
    miss = [c for c in cids if c not in abd]
    if miss:
        raise SystemExit(f"abduction incomplete ({len(miss)}); rerun to refill (429 refills only)")
    vec = P1.embed_hypotheses(abd, cids, L.DATA / "p1_hyp_vecs.npz")
    wins = {c: PL.window(c, abd[c], vec) for c in cids}
    S, e0 = run_selector(cids, wins, "unseen321", v, workers)
    miss = [c for c in cids if c not in S]
    if miss:
        raise SystemExit(f"selector incomplete ({len(miss)}); rerun to refill (429 refills only)")
    P, G, e1 = RS.stage_read_judge(S, cids, "cot_unseen321", workers)
    s = {"selection": summarize_sel(S, cids), "read_judge": RS.summarize_rj(P, G, cids), "errors": e0 + e1,
         "ledger_cot_usd": round(L.ledger_total(), 4)}
    (L.DATA / "p3_cot_raw_summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))


def report():
    pre = json.loads(PREREG.read_text())
    v = pre["selector_variant"]
    held = L.pc.corpus()["heldout"]
    un = sorted(pre["port_unseen_ids"])
    S = {r["cid"]: r for r in sp.load_jsonl(L.DATA / f"sel_cot_{v}_heldout80.jsonl")}
    S.update({r["cid"]: r for r in sp.load_jsonl(L.DATA / f"sel_cot_{v}_unseen321.jsonl")})
    P = {r["cid"]: r for t in ("cot_heldout80", "cot_unseen321") for r in sp.load_jsonl(L.DATA / f"preds_{t}.jsonl")}
    G = {r["cid"]: r for t in ("cot_heldout80", "cot_unseen321") for r in sp.load_jsonl(L.DATA / f"grades_{t}.jsonl")}
    step7 = {r["case_id"]: r["score"] for r in sp.load_jsonl(ROOT / "runs/official-parity/grades_locomo_plus_401_gpt4o.jsonl")}
    full = sorted(held + un)
    assert len(full) == 401 and all(c in G for c in full), "missing grades"

    def block(cids):
        rj = RS.summarize_rj(P, G, cids)
        k, n = rj["correct"], rj["n"]
        mine = {c: G[c]["score"] for c in cids}
        rj.update(selection=summarize_sel(S, cids),
                  z_vs_baselines={b: two_prop_z(k, n, *kn) for b, kn in BASELINES.items()},
                  mcnemar_vs_step7_e2_gpt4o=sp.paired_mcnemar(mine, {c: step7[c] for c in cids}),
                  step7_e2_gpt4o_correct=sum(step7[c] for c in cids),
                  step7_e2_reply_words=RS.step7_reply_words(cids),
                  citation_validity=citation_validity(cids))
        return rj
    ledger = sp.load_jsonl(sp.LEDGER_PATH)
    by_stage = {}
    for r in ledger:
        b = by_stage.setdefault(r["stage"], {"calls": 0, "usd": 0.0})
        b["calls"] += 1
        b["usd"] = round(b["usd"] + r["usd"], 6)
    rep = {"experiment": "LoCoMo-Plus v2: faithful 12-lane HyDE window + Reasoning-First CoT selector + clean gpt-4o reader, "
                         "official gpt-4o-2024-08-06 Cognitive judge (pre-registered 321 port-unseen run)",
           "selector_variant": v, "preregistration": str(PREREG.relative_to(ROOT)),
           "primary_endpoint_port_unseen_321": block(un), "secondary_endpoint_full_401": block(full),
           "dev_heldout_80": block(held),
           "gates": {k: json.loads((L.DATA / f).read_text()) for k, f in
                     (("p2a_cot", f"p2a_cot_{v}_report.json"), ("p2b_cot", "p2b_cot_report.json"))},
           "spend": {"cap_usd": sp.CAP_USD, "total_usd": round(sum(r["usd"] for r in ledger), 6), "by_stage": by_stage,
                     "models_seen": sorted({r["model"] for r in ledger})},
           "models": {"pinned": [sp.GPT4O, sp.EMBED]},
           "per_case": [{"cid": c, "category": P[c]["category"], "split": "heldout80" if c in held else "unseen321",
                         "cue_in_window": S[c]["cue_in_window"], "cue_selected": S[c]["cue_selected"],
                         "fallback": P[c]["fallback"], "reply_words": P[c]["reply_words"], "score": G[c]["score"],
                         "step7_e2_score": step7[c]} for c in full]}
    REPORT.write_text(json.dumps(rep, indent=1) + "\n")
    for k in ("primary_endpoint_port_unseen_321", "secondary_endpoint_full_401", "dev_heldout_80"):
        b = rep[k]
        print(k, b["correct"], "/", b["n"], b["accuracy"], "z vs 45.7%:", b["z_vs_baselines"]["acl26_best_gemini25pro_1m"],
              "mcnemar:", b["mcnemar_vs_step7_e2_gpt4o"])
    print("spend", rep["spend"]["total_usd"])


def citation_validity(cids) -> dict:
    """Selected indices are validated against the window (out-of-range => invalid => empty); report the counts."""
    rows = [S_ for c in cids for S_ in [_SEL_CACHE.get(c)] if S_]
    return {"n": len(rows), "invalid_output_counted_empty": sum(1 for r in rows if r["selection_error"]),
            "selected_in_range": sum(1 for r in rows if not r["selection_error"] and r["selected_units"])}


_SEL_CACHE: dict = {}


def pilot():
    """$0 archival of the heldout-80 dev gates when the staged run stops before P3."""
    held = L.pc.corpus()["heldout"]
    v = "v1"
    S = {r["cid"]: r for r in sp.load_jsonl(L.DATA / f"sel_cot_{v}_heldout80.jsonl")}
    bare = {r["cid"]: r for r in sp.load_jsonl(L.DATA / "sel_heldout80.jsonl")}
    P = {r["cid"]: r for r in sp.load_jsonl(L.DATA / "preds_cot_heldout80.jsonl")}
    G = {r["cid"]: r for r in sp.load_jsonl(L.DATA / "grades_cot_heldout80.jsonl")}
    step7 = {r["case_id"]: r["score"] for r in sp.load_jsonl(ROOT / "runs/official-parity/grades_locomo_plus_401_gpt4o.jsonl")}
    p2a_r = json.loads((L.DATA / f"p2a_cot_{v}_report.json").read_text())
    p2b_r = json.loads((L.DATA / "p2b_cot_report.json").read_text())
    paths = {}
    for c in held:
        s = S[c]
        k = ("cue_first" if s["cue_selected_first"] else "cue_second_only" if s["cue_selected"] else "no_cue") + \
            ("_two_quotes" if len(s["selected_units"]) > 1 else "_one_quote")
        b = paths.setdefault(k, {"n": 0, "correct": 0})
        b["n"] += 1
        b["correct"] += G[c]["score"]
    bare_cue = [c for c in held if bare[c]["cue_selected"]]
    ledger = sp.load_jsonl(sp.LEDGER_PATH)
    by_stage = {}
    for r in ledger:
        b = by_stage.setdefault(r["stage"], {"calls": 0, "usd": 0.0})
        b["calls"] += 1
        b["usd"] = round(b["usd"] + r["usd"], 6)
    rep = {
        "experiment": "LoCoMo-Plus v2 CoT-selector push: Reasoning-First JSON selector (gpt-4o-2024-08-06) on the cached "
                      "P1 heldout-80 12-lane 8 kB windows -> clean gpt-4o reader -> official gpt-4o Cognitive judge",
        "result": "STOPPED AT P2b-cot (hard gate failed: 40/80 < 44/80). P2a-cot passed (57/80 cue selected). No "
                  "pre-registration was written and no API call was made on any of the 321 port-unseen questions.",
        "gates": {
            "P2a_cot": {"rule": "cue_selected >= 50/80 (one refinement allowed if < 50; final < 48 => STOP)",
                        "cue_selected": p2a_r["cue_selected"], "cue_in_window": p2a_r["cue_in_window"],
                        "cue_selected_first": p2a_r["cue_selected_first"], "empty_selection": p2a_r["empty_selection"],
                        "two_quote_selections": p2a_r["multi_selection"], "invalid_output": p2a_r["invalid_selection_counted_empty"],
                        "by_category": p2a_r["by_category"], "refinements_used": 0, "pass": p2a_r["gate_pass"],
                        "bare_selection_reference": {"cue_selected": 26, "empty_selection": 52}},
            "P2b_cot": {"rule": "correct >= 46/80, or >= 44/80 if cue_selected >= 54/80 (applies: 57); 0 replies > 60 words",
                        "correct": p2b_r["correct"], "n": p2b_r["n"], "accuracy": p2b_r["accuracy"], "wilson95": p2b_r["wilson95"],
                        "by_category": p2b_r["by_category"], "fallback": p2b_r["fallback"],
                        "reply_words": p2b_r["reply_words"], "step7_e2_reply_words": p2b_r["step7_e2_reply_words_heldout80"],
                        "reply_sentences_over_3": p2b_r["reply_sentences_over_3"],
                        "judge_parse_failures": p2b_r["judge_parse_failures"], "pass": p2b_r["gate_pass"]},
        },
        "diagnostic_heldout80": {
            "correct_by_selection_path": paths,
            "correct_when_cue_selected": p2b_r["selected_path"]["correct_when_cue_selected"],
            "correct_when_cue_not_selected": p2b_r["selected_path"]["correct_when_wrong_quote"],
            "archived_deepseek_branch_reference": "52/55 correct when the cue was the selected quote (one quote)",
            "cases_bare_selector_had_cue": {"n": len(bare_cue), "cot_correct": sum(G[c]["score"] for c in bare_cue)},
            "vs_step7_e2_gpt4o_heldout80": {"step7_correct": sum(step7[c] for c in held),
                                            "mcnemar": sp.paired_mcnemar({c: G[c]["score"] for c in held}, {c: step7[c] for c in held})},
            "interpretation": [
                "Selection is fixed by the reasoning phase: cue selected 57/80 (was 26/80), 0 empty selections, 0 invalid outputs.",
                "The bottleneck moved to reading: the clean reader converts 39/57 cue-selected cases (68%) versus 52/55 "
                "in the archived DeepSeek Branch. 73/80 selections carry two quotes; the second quote is usually a "
                "distractor that competes with the cue in the reply.",
                "Not attempted (post hoc after the P2b gate on dev data): single-quote selection, reader prompt changes. "
                "Either needs a fresh dev gate and a pre-registered 321 run."],
        },
        "spend": {"cap_usd": sp.CAP_USD, "ledger": "runs/plus-v2/openai_spend_ledger_cot.jsonl (gitignored)",
                  "total_usd": round(sum(r["usd"] for r in ledger), 6), "by_stage": by_stage,
                  "models_seen": sorted({r["model"] for r in ledger}), "calls_on_321": 0},
        "honesty_notes": [
            "heldout-80 is dev data for this selector: the prompt was written after seeing the bare P2a failure there.",
            "The P2b-cot gate was set before running; 40/80 is reported as a stop, not rescued.",
            "50.0% on heldout-80 is a dev-set number and is not comparable to full-401 published results."],
        "files": {"scripts": "experiments/tier1-sota/scripts/plus_v2/{cot_selector.py,run_cot.py}",
                  "per_case": "runs/plus-v2/{sel_cot_v1_heldout80,preds_cot_heldout80,grades_cot_heldout80}.jsonl (gitignored)"},
        "per_case": [{"cid": c, "category": P[c]["category"], "cue_in_window": S[c]["cue_in_window"],
                      "selected_pos": S[c]["selected_pos"], "cue_positions": S[c]["cue_positions"],
                      "cue_selected": S[c]["cue_selected"], "bare_cue_selected": bare[c]["cue_selected"],
                      "reply_words": P[c]["reply_words"], "score": G[c]["score"], "step7_e2_score": step7[c]} for c in held],
    }
    out = EXP / "plus_v2_cot_pilot_report.json"
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("result", "spend")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["p2a", "p2b", "p3", "pilot", "report"])
    ap.add_argument("--variant", default="v1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--confirm-prereg", action="store_true")
    a = ap.parse_args()
    if a.stage == "p2a":
        if a.variant != "v1":
            prev = json.loads((L.DATA / "p2a_cot_v1_report.json").read_text())
            if prev["gate_pass"]:
                raise SystemExit("v1 passed; no refinement allowed")
        p2a(a.variant, a.workers)
    elif a.stage == "p2b":
        p2b(a.workers)
    elif a.stage == "pilot":
        pilot()
    elif a.stage == "p3":
        if not a.confirm_prereg:
            raise SystemExit("p3 requires --confirm-prereg")
        p3(a.workers)
    else:
        pre = json.loads(PREREG.read_text())
        v = pre["selector_variant"]
        for t in ("heldout80", "unseen321"):
            _SEL_CACHE.update({r["cid"]: r for r in sp.load_jsonl(L.DATA / f"sel_cot_{v}_{t}.jsonl")})
        report()


if __name__ == "__main__":
    main()
