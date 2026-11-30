#!/usr/bin/env python3
"""LoCoMo-Plus v2 final push: 1-quote link-aware CoT reader (P2b-v2) on cached heldout-80, then the
pre-registered 321 port-unseen run.

  run_final.py p2b                     P2b-v2 reader + official gpt-4o Cognitive judge on heldout-80, reusing the
                                       cached P1 windows and P2a-cot v1 selections ($0 upstream).
                                       Gate: >= 48/80, or >= 46/80 with >= 80% correct on top-1 cue hits;
                                       always 0 replies > 60 words.
  run_final.py prereg                  write preregistration_plus321.json (needs P2b-v2 PASS; no API calls)
  run_final.py p3 --confirm-prereg     abduction -> 12-lane window -> CoT selector -> 1-quote CoT reader -> judge
                                       on the 321 (requires the committed, unmodified pre-registration)
  run_final.py report                  final statistics -> plus_v2_final_401_report.json
  run_final.py pilot                   stopped-at-gate archival -> plus_v2_final_pilot_report.json ($0)

Ledger: runs/plus-v2/openai_spend_ledger_final.jsonl (fresh); hard cap $8.00 with a $0.25 in-flight margin.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402
import p1_abduction as P1  # noqa: E402
import pipeline as PL  # noqa: E402
import cot_selector as CS  # noqa: E402
import cot_reader as CR  # noqa: E402
import run_stage as RS  # noqa: E402
import run_cot as RC  # noqa: E402  (run_selector, summarize_sel, two_prop_z, BASELINES reused unchanged)

sp = L.sp
# ---- fresh ledger and the $8.00 hard cap for this push (set AFTER run_cot import, which sets its own) ----
sp.LEDGER_PATH = L.DATA / "openai_spend_ledger_final.jsonl"
sp.CAP_USD = 8.00
sp.SAFETY_MARGIN = 0.25
sp._ledger_state.update(offset=0, total=0.0)

ROOT = L.ROOT
EXP = ROOT / "experiments" / "tier1-sota"
PREREG = EXP / "preregistration_plus321.json"
REPORT = EXP / "plus_v2_final_401_report.json"
PILOT = EXP / "plus_v2_final_pilot_report.json"
GATE, GATE_RELAXED, RELAX_COND = 48, 46, 0.80
VARIANT = "v1"
FROZEN = ["pv2_lib.py", "p1_abduction.py", "pipeline.py", "cot_selector.py", "run_stage.py", "run_cot.py",
          "cot_reader.py", "run_final.py"]
SHARED = [ROOT / "runs/sota-push/sp_lib.py", ROOT / "runs/sota-push/sp_cache.py", ROOT / "runs/sota-push/plus_common.py"]
STEP7_GRADES = ROOT / "runs/official-parity/grades_locomo_plus_401_gpt4o.jsonl"
TAG = "cot1q"


def stage_read_judge(S, cids, tag, workers):
    path, gpath = L.DATA / f"preds_{TAG}_{tag}.jsonl", L.DATA / f"grades_{TAG}_{tag}.jsonl"
    P = {r["cid"]: r for r in sp.load_jsonl(path)}
    G = {r["cid"]: r for r in sp.load_jsonl(gpath)}

    def rd(c):
        rec = {"cid": c, "task": f"plus-{c}", "category": L.pc.case_index(c)["category"], **CR.read(c, S[c])}
        sp.append_jsonl(path, rec, RS.LK)
        return rec
    new, e1 = RS.pmap(rd, [c for c in cids if c not in P], workers, "reader_cot1q")
    P.update(new)

    def jd(c):
        g = {"cid": c, "task": f"plus-{c}", "category": P[c]["category"], **L.judge(c, P[c]["answer"], f"judge_{TAG}_{tag}")}
        sp.append_jsonl(gpath, g, RS.LK)
        return g
    newg, e2 = RS.pmap(jd, [c for c in cids if c in P and c not in G], workers, "judge")
    G.update(newg)
    return P, G, e1 + e2


def summarize(P, G, cids) -> dict:
    s = RS.summarize_rj(P, G, cids)
    rows = [(P[c], G[c]) for c in cids if c in P and c in G]
    top1 = [(p, g) for p, g in rows if p["cue_selected_first"]]
    s.update(top1_cue={"n": len(top1), "correct": sum(g["score"] for _, g in top1),
                       "conditional_accuracy": round(sum(g["score"] for _, g in top1) / len(top1), 4) if top1 else 0.0},
             top1_not_cue={"n": len(rows) - len(top1), "correct": sum(g["score"] for p, g in rows if not p["cue_selected_first"])},
             reader_parse_failures=sum(1 for p, _ in rows if not p.get("reader_parse_ok", True)),
             hypothesis_missing=sum(1 for p, _ in rows if not p["fallback"] and not p.get("hypothesis_given")),
             link_missing=sum(1 for p, _ in rows if not p["fallback"] and not p.get("link_given")),
             reader_finish_length=sum(1 for p, _ in rows if p.get("finish_reason") == "length"))
    return s


def load_sel(tag) -> dict:
    return {r["cid"]: r for r in sp.load_jsonl(L.DATA / f"sel_cot_{VARIANT}_{tag}.jsonl")}


def p2b(workers):
    held = L.pc.corpus()["heldout"]
    S = load_sel("heldout80")
    assert sorted(S) == sorted(held), "cached P2a-cot heldout-80 selections incomplete"
    # P1 windows frozen: the cached selector windows must equal the cached P1 windows ($0)
    wins = RC.cached_windows()
    assert all(S[c]["window"] == wins[c] for c in held), "selector windows differ from cached P1 windows"
    P, G, errs = stage_read_judge(S, held, "heldout80", workers)
    s = summarize(P, G, held)
    cond = s["top1_cue"]["conditional_accuracy"]
    ok_len = s["reply_words"]["over_60"] == 0
    passed = s["n"] == 80 and ok_len and (s["correct"] >= GATE or (s["correct"] >= GATE_RELAXED and cond >= RELAX_COND))
    s.update(step7_e2_reply_words_heldout80=RS.step7_reply_words(held),
             previous_p2b_cot_2quote_plain={"correct": 40, "n": 80, "correct_on_top1_cue": 38, "top1_cue": 54},
             gate=f"correct >= {GATE}/80, or >= {GATE_RELAXED}/80 with conditional accuracy on top-1 cue hits >= 80%; "
                  "0 replies > 60 words",
             gate_pass=passed, errors=errs, ledger_final_usd=round(L.ledger_total(), 4))
    (L.DATA / "p2b_v2_report.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))
    print("P2b-v2 GATE:", "PASS" if passed else "FAIL")


def prereg():
    g = json.loads((L.DATA / "p2b_v2_report.json").read_text())
    if not g["gate_pass"]:
        raise SystemExit("P2b-v2 did not pass; no pre-registration allowed")
    C = L.pc.corpus()
    held = C["heldout"]
    un = sorted(set(range(len(C["cases"]))) - set(held))
    assert len(un) == 321
    touched = [f.name for f in L.DATA.glob("*unseen321*")]
    if touched:
        raise SystemExit(f"321 files already exist: {touched}")
    pre = {
        "title": "LoCoMo-Plus 321 port-unseen run: faithful 12-lane HyDE window + Reasoning-First CoT selector + "
                 "1-quote link-aware CoT reader (P2b-v2), official gpt-4o-2024-08-06 Cognitive judge",
        "written_before_any_api_call_on_the_321": True,
        "pipeline": ["P1 abduction (gpt-4o-2024-08-06 JSON, 6 hypotheses: kind, keywords, past_message)",
                     "12-lane 8 kB evidence window (6 FTS5 BM25 keyword lanes + 6 text-embedding-3-small past_message lanes)",
                     "P2a-cot Reasoning-First JSON selector, variant v1 (gpt-4o-2024-08-06, max_tokens 450)",
                     "P2b-v2 1-quote link-aware CoT reader (gpt-4o-2024-08-06, json_object, max_tokens 220): only "
                     "selected_indices[:1] + implicit_hypothesis + top-1 candidate_review link; only 'reply' is judged",
                     "official PROMPT_TEMPLATES['Cognitive'] judge (gpt-4o-2024-08-06)"],
        "selector_variant": VARIANT,
        "frozen_code_sha256": {n: sp.sha256_file(HERE / n) for n in FROZEN},
        "shared_untracked_libs_sha256": {str(p.relative_to(ROOT)): sp.sha256_file(p) for p in SHARED},
        "models": {"chat": sp.GPT4O, "embedding": sp.EMBED, "response_model_pinning": "every call; mismatch aborts"},
        "port_unseen_ids": un, "n_port_unseen": len(un), "heldout80_dev_ids": sorted(held),
        "id_provenance_disclosure": (
            "tuning-ids.json from the earlier v3->v4 runs is unrecoverable, so the 321 are 'port-unseen' (0 prior API "
            "calls under this v2 pipeline: no abduction, selector, reader or judge call on them) rather than "
            "pristine-unseen; earlier non-v2 systems (e.g. Step 7 E2, archived Branch) have been run on all 401."),
        "dev_disclosure": ("heldout-80 is dev data for this design: the CoT selector prompt was written after the bare "
                           "P2a failure and the 1-quote reader after the P2b-cot stop (40/80), both on heldout-80."),
        "p2b_v2_dev_gate": {k: g[k] for k in ("correct", "n", "accuracy", "top1_cue", "reply_words", "gate", "gate_pass")},
        "primary_endpoint": {
            "metric": "accuracy (official Cognitive judge) on the 321 port-unseen questions",
            "tests": ["two-proportion z-test vs ACL'26 best published baseline 45.7% (183/401, Gemini-2.5-Pro 1M), one-sided",
                      "paired exact McNemar vs Step 7 E2 gpt-4o on the same 321 (runs/official-parity/grades_locomo_plus_401_gpt4o.jsonl)"],
            "alpha": 0.05},
        "secondary_endpoint": {
            "metric": "pooled full-401 accuracy (heldout-80 dev P2b-v2 + 321)",
            "tests": ["two-proportion z-test vs 45.7% (183/401) and vs gpt-4o full-context 41.9% (168/401)",
                      "paired exact McNemar vs Step 7 E2 gpt-4o (36.91%, 148/401)"]},
        "also_reported": ["per-category (causal, state, goal, value)", "cue-in-window", "top-1 cue selected",
                          "fallback count", "reply-length stats", "selector/reader/judge parse failures"],
        "guardrails": {"reply_words_over_60": 0, "no_content_retries": "temperature-0 cached calls; only HTTP 429/network refills",
                       "empty_selection": "frozen E2 fallback reader (pipeline.read(cid, [])), counted separately",
                       "spend_cap_usd": sp.CAP_USD, "ledger": "runs/plus-v2/openai_spend_ledger_final.jsonl"},
        "run_once": "the 321 are run once; results are reported whatever they are",
    }
    PREREG.write_text(json.dumps(pre, indent=1) + "\n")
    print(f"wrote {PREREG.relative_to(ROOT)}: {len(un)} ids, frozen hashes for {len(FROZEN)} files")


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
    for name, want in pre["shared_untracked_libs_sha256"].items():
        if sp.sha256_file(ROOT / name) != want:
            raise SystemExit(f"HARD FAIL: shared lib hash mismatch: {name}")
    return pre


def p3(workers):
    pre = check_prereg()
    held = L.pc.corpus()["heldout"]
    cids = sorted(pre["port_unseen_ids"])
    assert len(cids) == 321 and not set(cids) & set(held)
    abd = P1.run_abduction(cids, L.DATA / "p1_abduction_unseen321.jsonl", workers)
    miss = [c for c in cids if c not in abd]
    if miss:
        raise SystemExit(f"abduction incomplete ({len(miss)}); rerun to refill (429 refills only)")
    vec = P1.embed_hypotheses(abd, cids, L.DATA / "p1_hyp_vecs.npz")
    wins = {c: PL.window(c, abd[c], vec) for c in cids}
    S, e0 = RC.run_selector(cids, wins, "unseen321", VARIANT, workers)
    miss = [c for c in cids if c not in S]
    if miss:
        raise SystemExit(f"selector incomplete ({len(miss)}); rerun to refill (429 refills only)")
    P, G, e1 = stage_read_judge(S, cids, "unseen321", workers)
    s = {"selection": RC.summarize_sel(S, cids), "read_judge": summarize(P, G, cids), "errors": e0 + e1,
         "ledger_final_usd": round(L.ledger_total(), 4)}
    (L.DATA / "p3_final_raw_summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))


def spend_block():
    ledger = sp.load_jsonl(sp.LEDGER_PATH)
    by_stage = {}
    for r in ledger:
        b = by_stage.setdefault(r["stage"], {"calls": 0, "usd": 0.0})
        b["calls"] += 1
        b["usd"] = round(b["usd"] + r["usd"], 6)
    return {"cap_usd": sp.CAP_USD, "ledger": "runs/plus-v2/openai_spend_ledger_final.jsonl (gitignored)",
            "total_usd": round(sum(r["usd"] for r in ledger), 6), "by_stage": by_stage,
            "models_seen": sorted({r["model"] for r in ledger})}


def report():
    pre = json.loads(PREREG.read_text())
    held = L.pc.corpus()["heldout"]
    un = sorted(pre["port_unseen_ids"])
    S = {**load_sel("heldout80"), **load_sel("unseen321")}
    P = {r["cid"]: r for t in ("heldout80", "unseen321") for r in sp.load_jsonl(L.DATA / f"preds_{TAG}_{t}.jsonl")}
    G = {r["cid"]: r for t in ("heldout80", "unseen321") for r in sp.load_jsonl(L.DATA / f"grades_{TAG}_{t}.jsonl")}
    step7 = {r["case_id"]: r["score"] for r in sp.load_jsonl(STEP7_GRADES)}
    full = sorted(held + un)
    assert len(full) == 401 and all(c in G for c in full), "missing grades"

    def block(cids):
        rj = summarize(P, G, cids)
        k, n = rj["correct"], rj["n"]
        sel = RC.summarize_sel(S, cids)
        rj.update(selection={**sel, "selector_parse_failures": sel["invalid_selection_counted_empty"]},
                  z_vs_baselines={b: RC.two_prop_z(k, n, *kn) for b, kn in RC.BASELINES.items()},
                  mcnemar_vs_step7_e2_gpt4o=sp.paired_mcnemar({c: G[c]["score"] for c in cids}, {c: step7[c] for c in cids}),
                  step7_e2_gpt4o_correct=sum(step7[c] for c in cids),
                  step7_e2_reply_words=RS.step7_reply_words(cids))
        return rj
    rep = {"experiment": "LoCoMo-Plus v2 final: faithful 12-lane HyDE window + Reasoning-First CoT selector + 1-quote "
                         "link-aware CoT reader (P2b-v2), official gpt-4o-2024-08-06 Cognitive judge "
                         "(pre-registered 321 port-unseen run)",
           "preregistration": str(PREREG.relative_to(ROOT)), "selector_variant": VARIANT,
           "primary_endpoint_port_unseen_321": block(un), "secondary_endpoint_full_401": block(full),
           "dev_heldout_80": block(held),
           "gates": {"p2a_cot": json.loads((L.DATA / f"p2a_cot_{VARIANT}_report.json").read_text()),
                     "p2b_v2": json.loads((L.DATA / "p2b_v2_report.json").read_text())},
           "spend": spend_block(), "models": {"pinned": [sp.GPT4O, sp.EMBED]},
           "honesty_notes": [pre["id_provenance_disclosure"], pre["dev_disclosure"],
                             "full-401 pools 80 dev questions (reader/selector designed on them) with the 321; the "
                             "321 port-unseen accuracy is the primary, pre-registered endpoint."],
           "per_case": [{"cid": c, "category": P[c]["category"], "split": "heldout80" if c in held else "unseen321",
                         "cue_in_window": S[c]["cue_in_window"], "cue_selected": S[c]["cue_selected"],
                         "cue_selected_first": S[c]["cue_selected_first"], "fallback": P[c]["fallback"],
                         "reader_parse_ok": P[c].get("reader_parse_ok", True), "reply_words": P[c]["reply_words"],
                         "score": G[c]["score"], "step7_e2_score": step7[c]} for c in full]}
    REPORT.write_text(json.dumps(rep, indent=1) + "\n")
    for k in ("primary_endpoint_port_unseen_321", "secondary_endpoint_full_401", "dev_heldout_80"):
        b = rep[k]
        print(k, b["correct"], "/", b["n"], b["accuracy"], "z:", {x: (y["z"], f"{y['p_one_sided']:.2e}") for x, y in b["z_vs_baselines"].items()},
              "mcnemar:", b["mcnemar_vs_step7_e2_gpt4o"])
    print("spend", rep["spend"]["total_usd"])


def pilot():
    """$0 archival when the run stops at the P2b-v2 gate (no pre-registration, no call on the 321)."""
    held = L.pc.corpus()["heldout"]
    S = load_sel("heldout80")
    P = {r["cid"]: r for r in sp.load_jsonl(L.DATA / f"preds_{TAG}_heldout80.jsonl")}
    G = {r["cid"]: r for r in sp.load_jsonl(L.DATA / f"grades_{TAG}_heldout80.jsonl")}
    G_old = {r["cid"]: r["score"] for r in sp.load_jsonl(L.DATA / "grades_cot_heldout80.jsonl")}
    step7 = {r["case_id"]: r["score"] for r in sp.load_jsonl(STEP7_GRADES)}
    g = json.loads((L.DATA / "p2b_v2_report.json").read_text())
    top1 = [c for c in held if S[c]["cue_selected_first"]]
    diag = {"top1_cue": len(top1), "top1_cue_correct_new": sum(G[c]["score"] for c in top1),
            "top1_cue_correct_old_2quote_plain": sum(G_old[c] for c in top1),
            "top1_cue_both_correct": sum(1 for c in top1 if G[c]["score"] and G_old[c]),
            "top1_cue_new_only": sum(1 for c in top1 if G[c]["score"] and not G_old[c]),
            "top1_cue_old_only": sum(1 for c in top1 if G_old[c] and not G[c]["score"]),
            "top1_cue_wrong_new": [c for c in top1 if not G[c]["score"]],
            "ceiling_note": "a 1-quote reader can only score on the 54/80 cases whose top-1 quote is the cue "
                            "(+1 non-cue hit observed); the 48/80 gate needed >= 47/54 conversions",
            "interpretation": [
                "Dropping the 2nd quote and passing the selector's hypothesis + link did not raise conversion: 37/54 "
                "top-1 cue hits correct (68.5%) vs 38/54 with the 2-quote plain reader; replies got shorter "
                "(mean 33.3 vs 37.7 words).",
                "In the inspected judge rationales (cases 43, 46, 47, 52, 53, 140) the reply alludes to the memory "
                "vaguely or to a neighbouring consequence (e.g. 'what happened on the metro', 'stopping caffeine') "
                "and the official Cognitive judge rules it does not link to the specific cue detail. The bottleneck "
                "is reply specificity under the judge, not quote dilution.",
                "Not attempted (would be post hoc on dev data after a failed gate): prompting the reader to name the "
                "cue's concrete detail. Any such change needs fresh dev data and a new pre-registration."]}
    rep = {"experiment": "LoCoMo-Plus v2 P2b-v2: 1-quote link-aware CoT reader on cached heldout-80 (P1 + P2a-cot frozen)",
           "result": f"STOPPED AT P2b-v2 ({g['correct']}/80; gate: {g['gate']}). No pre-registration was written and "
                     "no API call was made on any of the 321 port-unseen questions.",
           "p2b_v2": g,
           "diagnostic_heldout80": diag,
           "vs_p2b_cot_2quote_plain_heldout80": sp.paired_mcnemar({c: G[c]["score"] for c in held}, G_old),
           "vs_step7_e2_gpt4o_heldout80": sp.paired_mcnemar({c: G[c]["score"] for c in held}, {c: step7[c] for c in held}),
           "spend": {**spend_block(), "calls_on_321": 0},
           "per_case": [{"cid": c, "category": P[c]["category"], "cue_selected_first": S[c]["cue_selected_first"],
                         "reply_words": P[c]["reply_words"], "score": G[c]["score"], "p2b_cot_score": G_old[c],
                         "step7_e2_score": step7[c]} for c in held]}
    PILOT.write_text(json.dumps(rep, indent=1) + "\n")
    print(rep["result"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["p2b", "prereg", "p3", "report", "pilot"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--confirm-prereg", action="store_true")
    a = ap.parse_args()
    if a.stage == "p3" and not a.confirm_prereg:
        raise SystemExit("p3 requires --confirm-prereg")
    {"p2b": lambda: p2b(a.workers), "prereg": prereg, "p3": lambda: p3(a.workers),
     "report": report, "pilot": pilot}[a.stage]()


if __name__ == "__main__":
    main()
