#!/usr/bin/env python3
"""LoCoMo-Plus v2 Concrete-Detail reader push: fresh dev40 -> pre-registered test281 -> homogeneous full-401.

  run_sota.py split                    deterministic stratified split of the 321 port-unseen ids ($0):
                                       dev40 (10 per relation_type, seed 20261130) + sealed test281
  run_sota.py dev40                    P1 abduction -> 12-lane window -> P2a-cot v1 selector -> Concrete-Detail
                                       1-quote reader -> official gpt-4o Cognitive judge on dev40 ONLY.
                                       Go gate: >= 23/40 AND >= 78% correct on top-1 cue hits AND 0 replies > 60
                                       words AND mean reply <= 45 words. Anything else => STOP (no test281 call).
  run_sota.py prereg                   write preregistration_plus281.json (needs dev40 Go; no API calls)
  run_sota.py prereg --override-dev40-boundary
                                       explicit, user-authorized, disclosed override of the dev40 boundary miss
                                       (22/40 vs gate 23/40 with every other gate check passing); recorded verbatim
                                       as dev40_override in the pre-registration
  run_sota.py p3 --confirm-prereg      run once on test281 (full pipeline) + the same frozen reader on the cached
                                       heldout-80 P2a-cot selections (homogeneous full-401); needs the committed,
                                       unmodified pre-registration (hashes checked)
  run_sota.py report                   final statistics -> experiments/tier1-sota/plus_v2_sota_401_report.json
  run_sota.py pilot                    stopped-at-dev40 archival -> experiments/tier1-sota/plus_v2_sota_dev40_report.json

Ledger: runs/plus-v2/openai_spend_ledger_sota.jsonl (dev40; hard cap $7.50); the test281 + heldout-80 reader pass
(p3) writes a fresh per-call ledger runs/plus-v2/openai_spend_ledger_281.jsonl with a hard cap of $6.00 (both with a
$0.25 in-flight margin).
Seal: every chat call is keyed plus-<cid>; until the pre-registration check passes, a call keyed to any test281 id
raises immediately (no request is sent).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402
import p1_abduction as P1  # noqa: E402
import pipeline as PL  # noqa: E402
import cot_selector as CS  # noqa: E402,F401
import cot_reader as CR  # noqa: E402,F401
import concrete_reader as CDR  # noqa: E402
import run_stage as RS  # noqa: E402
import run_cot as RC  # noqa: E402  (run_selector, summarize_sel, two_prop_z, BASELINES reused unchanged)

sp = L.sp
# ---- fresh ledger and the $7.50 hard cap (set AFTER run_cot import, which sets its own) ----
sp.LEDGER_PATH = L.DATA / "openai_spend_ledger_sota.jsonl"
sp.CAP_USD = 7.50
sp.SAFETY_MARGIN = 0.25
sp._ledger_state.update(offset=0, total=0.0)

ROOT = L.ROOT
EXP = ROOT / "experiments" / "tier1-sota"
SPLIT = EXP / "plus_sota_split.json"
PREREG = EXP / "preregistration_plus281.json"
REPORT = EXP / "plus_v2_sota_401_report.json"
PILOT = EXP / "plus_v2_sota_dev40_report.json"
GATE_REPORT = L.DATA / "dev40_concrete_gate_report.json"
SEED, PER_CAT, CATS = 20261130, 10, ("causal", "state", "goal", "value")
GATE, GATE_COND, MAX_WORDS, MAX_MEAN_WORDS = 23, 0.78, 60, 45.0
VARIANT = "v1"
TAG = "concrete"
FROZEN = ["pv2_lib.py", "p1_abduction.py", "pipeline.py", "cot_selector.py", "cot_reader.py", "concrete_reader.py",
          "run_stage.py", "run_cot.py", "run_sota.py"]
UPSTREAM_FROZEN = ["pv2_lib.py", "p1_abduction.py", "pipeline.py", "cot_selector.py", "cot_reader.py",
                   "run_stage.py", "run_cot.py"]
SHARED = [ROOT / "runs/sota-push/sp_lib.py", ROOT / "runs/sota-push/sp_cache.py", ROOT / "runs/sota-push/plus_common.py"]
STEP7_GRADES = ROOT / "runs/official-parity/grades_locomo_plus_401_gpt4o.jsonl"
VEC_PATH = L.DATA / "p1_hyp_vecs_sota.npz"
LEDGER_SOTA = L.DATA / "openai_spend_ledger_sota.jsonl"
LEDGER_281 = L.DATA / "openai_spend_ledger_281.jsonl"
CAP_281 = 6.00
DEV40_OVERRIDE = {"measured": "22/40 (55.0%)", "original_go_gate": "23/40 (57.5%)",
                  "conditional_top1_acc": "22/28 (78.6%, passed >=78% gate)", "authorized_before_test281": True}


def use_ledger_281():
    sp.LEDGER_PATH = LEDGER_281
    sp.CAP_USD = CAP_281
    sp.SAFETY_MARGIN = 0.25
    sp._ledger_state.update(offset=0, total=0.0)


def ids_sha(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


# ---------------------------------------------------------------- seal on test281
_UNSEALED = {"ok": False}
_raw_chat = L.chat


def _sealed_chat(messages, *, max_tokens, json_mode, stage, key):
    if not _UNSEALED["ok"] and SPLIT.exists():
        cid = int(key.split("-")[1]) if key.startswith("plus-") else None
        if cid in set(json.loads(SPLIT.read_text())["test281"]):
            raise SystemExit(f"SEAL VIOLATION: {stage} call on test281 id {cid} before the pre-registration check")
    return _raw_chat(messages, max_tokens=max_tokens, json_mode=json_mode, stage=stage, key=key)


L.chat = _sealed_chat  # PL / CS / CR / P1 / CDR all resolve L.chat at call time


# ---------------------------------------------------------------- step 0: split ($0)
def port_unseen() -> list[int]:
    C = L.pc.corpus()
    un = sorted(set(range(len(C["cases"]))) - set(C["heldout"]))
    assert len(un) == 321
    return un


def split():
    if SPLIT.exists():
        raise SystemExit(f"{SPLIT.name} already exists; the split is written once")
    un = port_unseen()
    rng = random.Random(SEED)
    dev = []
    for cat in CATS:
        pool = sorted(c for c in un if L.pc.case_index(c)["category"] == cat)
        dev += rng.sample(pool, PER_CAT)
    dev = sorted(dev)
    test = sorted(set(un) - set(dev))
    assert len(dev) == 40 and len(test) == 281
    rec = {"method": f"random.Random({SEED}); for relation_type in {list(CATS)}: sample({PER_CAT}) from the sorted "
                     "port-unseen ids of that type; test281 = the remaining port-unseen ids",
           "seed": SEED, "dev40": dev, "test281": test, "dev40_sha256": ids_sha(dev), "test281_sha256": ids_sha(test),
           "port_unseen_321_sha256": ids_sha(un),
           "dev40_by_category": {cat: sum(1 for c in dev if L.pc.case_index(c)["category"] == cat) for cat in CATS},
           "test281_by_category": {cat: sum(1 for c in test if L.pc.case_index(c)["category"] == cat) for cat in CATS}}
    SPLIT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("dev40", "test281")}, indent=1))


def load_split() -> dict:
    s = json.loads(SPLIT.read_text())
    assert ids_sha(s["dev40"]) == s["dev40_sha256"] and ids_sha(s["test281"]) == s["test281_sha256"]
    return s


# ---------------------------------------------------------------- shared stages
def upstream(cids, tag, workers):
    abd = P1.run_abduction(cids, L.DATA / f"p1_abduction_{tag}.jsonl", workers)
    miss = [c for c in cids if c not in abd]
    if miss:
        raise SystemExit(f"abduction incomplete ({len(miss)}); rerun to refill (429 refills only)")
    vec = P1.embed_hypotheses(abd, cids, VEC_PATH)
    wins = {c: PL.window(c, abd[c], vec) for c in cids}
    S, errs = RC.run_selector(cids, wins, tag, VARIANT, workers)
    miss = [c for c in cids if c not in S]
    if miss:
        raise SystemExit(f"selector incomplete ({len(miss)}); rerun to refill (429 refills only)")
    return abd, S, errs


def stage_read_judge(S, cids, tag, workers):
    path, gpath = L.DATA / f"preds_{TAG}_{tag}.jsonl", L.DATA / f"grades_{TAG}_{tag}.jsonl"
    P = {r["cid"]: r for r in sp.load_jsonl(path)}
    G = {r["cid"]: r for r in sp.load_jsonl(gpath)}

    def rd(c):
        rec = {"cid": c, "task": f"plus-{c}", "category": L.pc.case_index(c)["category"], **CDR.read(c, S[c])}
        sp.append_jsonl(path, rec, RS.LK)
        return rec
    new, e1 = RS.pmap(rd, [c for c in cids if c not in P], workers, CDR.STAGE)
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


def step7() -> dict:
    return {r["case_id"]: r["score"] for r in sp.load_jsonl(STEP7_GRADES)}


def git_dirty(files) -> list[str]:
    return [f for f in files if subprocess.run(["git", "status", "--porcelain", "--", f], capture_output=True,
                                               text=True, cwd=ROOT).stdout.strip()]


# ---------------------------------------------------------------- step 1: dev40
def dev40(workers):
    s = load_split()
    dirty = git_dirty([str((HERE / n).relative_to(ROOT)) for n in UPSTREAM_FROZEN])
    if dirty:
        raise SystemExit(f"upstream stages must be frozen (unmodified vs HEAD): {dirty}")
    dev = s["dev40"]
    assert not set(dev) & set(s["test281"]) and not set(dev) & set(L.pc.corpus()["heldout"])
    _, S, e0 = upstream(dev, "dev40", workers)
    P, G, e1 = stage_read_judge(S, dev, "dev40", workers)
    r = summarize(P, G, dev)
    cond = r["top1_cue"]["conditional_accuracy"]
    rw = r["reply_words"]
    checks = {"n_40": r["n"] == 40, f"correct_ge_{GATE}": r["correct"] >= GATE,
              f"top1_cue_conditional_ge_{GATE_COND}": cond >= GATE_COND,
              f"replies_over_{MAX_WORDS}_eq_0": rw["over_60"] == 0, f"mean_words_le_{MAX_MEAN_WORDS}": rw["mean"] <= MAX_MEAN_WORDS}
    s7 = step7()
    rep = {"split": {"dev40_sha256": s["dev40_sha256"], "test281_sha256": s["test281_sha256"]},
           "selection": RC.summarize_sel(S, dev), "read_judge": r,
           "gate": f"correct >= {GATE}/40 AND conditional accuracy on top-1 cue hits >= {GATE_COND:.0%} AND 0 replies > "
                   f"{MAX_WORDS} words AND mean reply <= {MAX_MEAN_WORDS:g} words; otherwise STOP",
           "gate_checks": checks, "gate_pass": all(checks.values()), "errors": e0 + e1,
           "vs_step7_e2_gpt4o_dev40": sp.paired_mcnemar({c: G[c]["score"] for c in dev}, {c: s7[c] for c in dev}),
           "step7_e2_reply_words_dev40": RS.step7_reply_words(dev),
           "ledger_sota_usd": round(L.ledger_total(), 4)}
    GATE_REPORT.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    print("dev40 GO GATE:", "PASS" if rep["gate_pass"] else "FAIL -> STOP")


# ---------------------------------------------------------------- step 2: pre-registration + run
def prereg(override=False):
    g = json.loads(GATE_REPORT.read_text())
    if not g["gate_pass"]:
        ok_others = all(v for k, v in g["gate_checks"].items() if not k.startswith("correct_ge_"))
        boundary = g["read_judge"]["correct"] == GATE - 1 and g["read_judge"]["n"] == 40
        if not (override and ok_others and boundary):
            raise SystemExit("dev40 Go gate did not pass; no pre-registration allowed "
                             "(--override-dev40-boundary only covers a 22/40 miss with every other check passing)")
    s = load_split()
    touched = [f.name for f in L.DATA.glob("*test281*")]
    keys = set()
    for lp in sorted(L.DATA.glob("openai_spend_ledger*.jsonl")) + [L.DATA / "plus_v2_chat_cache.jsonl"]:
        if lp.exists():
            keys |= {json.loads(l).get("key", "") for l in open(lp) if l.strip()}
    hit = sorted(c for c in s["test281"] if f"plus-{c}" in keys)
    if touched or hit:
        raise SystemExit(f"test281 already touched: files={touched} ledger_ids={hit[:10]}")
    held = L.pc.corpus()["heldout"]
    pre = {
        "title": "LoCoMo-Plus test281 Tier-1 run: faithful 12-lane HyDE window + Reasoning-First CoT selector (v1) + "
                 "Concrete-Detail 1-quote reader, official gpt-4o-2024-08-06 Cognitive judge",
        "written_before_any_api_call_on_test281": True,
        "pipeline": ["P1 abduction (gpt-4o-2024-08-06 JSON, 6 hypotheses: kind, keywords, past_message) -- frozen",
                     "12-lane 8 kB evidence window (6 FTS5 BM25 keyword lanes + 6 text-embedding-3-small past_message lanes) -- frozen",
                     "P2a-cot Reasoning-First JSON selector, variant v1 (gpt-4o-2024-08-06, max_tokens 450) -- frozen",
                     "Concrete-Detail 1-quote reader (gpt-4o-2024-08-06, json_object, max_tokens 220): only "
                     "selected_indices[:1] + implicit_hypothesis + top-1 link; output {concrete_detail, reply}; only "
                     "'reply' is judged; empty selection => frozen E2 fallback reader, counted separately",
                     "official PROMPT_TEMPLATES['Cognitive'] judge (gpt-4o-2024-08-06)"],
        "dev40_override": (DEV40_OVERRIDE if not g["gate_pass"] else None),
        "dev40_override_disclosure": (
            "The dev40 Go gate (>= 23/40) was missed by one question (22/40); every other gate check passed "
            "(top-1 cue conditional 22/28 = 78.6% >= 78%, 0 replies > 60 words, mean reply 43.1 <= 45 words; paired "
            "exact McNemar vs Step 7 E2 gpt-4o on dev40 22 vs 11, p = 0.019). The user explicitly authorized "
            "proceeding to test281 BEFORE any test281 API call; this override is disclosed here and in every report. "
            "No pipeline component was changed after dev40 (run_sota.py only gained this flag, the split hash and "
            "the separate $6.00 test281 ledger).") if not g["gate_pass"] else None,
        "frozen_code_sha256": {n: sp.sha256_file(HERE / n) for n in FROZEN},
        "split_file_sha256": sp.sha256_file(SPLIT),
        "shared_untracked_libs_sha256": {str(p.relative_to(ROOT)): sp.sha256_file(p) for p in SHARED},
        "models": {"chat": sp.GPT4O, "embedding": sp.EMBED, "response_model_pinning": "every call; mismatch aborts"},
        "split": {"file": str(SPLIT.relative_to(ROOT)), "method": s["method"], "seed": s["seed"],
                  "dev40_ids": s["dev40"], "dev40_sha256": s["dev40_sha256"],
                  "test281_ids": s["test281"], "test281_sha256": s["test281_sha256"],
                  "port_unseen_321_sha256": s["port_unseen_321_sha256"], "heldout80_ids": sorted(held)},
        "id_provenance_disclosure": (
            "tuning-ids.json from the earlier v3->v4 runs is unrecoverable, so test281 is 'port-unseen' (0 prior API "
            "calls under this v2 pipeline: no abduction, selector, reader or judge call) rather than pristine-unseen; "
            "earlier non-v2 systems (Step 7 E2, archived Branch) have been run on all 401. test281 was never touched "
            "during heldout-80 tuning (P2a-cot selector, P2b/P2b-v2 readers) or dev40 tuning (Concrete-Detail reader)."),
        "dev_disclosure": ("heldout-80 is dev data for the selector (written after P2a) and the reader bottleneck "
                           "diagnosis (P2b-v2); dev40 is the fresh split on which the Concrete-Detail reader was "
                           "validated (single prompt, no iteration)."),
        "dev40_go_gate": {"gate": g["gate"], "gate_checks": g["gate_checks"], "gate_pass": g["gate_pass"],
                          "correct": g["read_judge"]["correct"], "n": g["read_judge"]["n"],
                          "top1_cue": g["read_judge"]["top1_cue"], "reply_words": g["read_judge"]["reply_words"]},
        "primary_endpoint": {
            "metric": "accuracy (official Cognitive judge) on test281",
            "tests": ["two-proportion z-test vs ACL'26 best published baseline 45.7% (183/401, Gemini-2.5-Pro 1M), one-sided",
                      "two-proportion z-test two-sided p also reported",
                      "paired exact McNemar vs Step 7 E2 gpt-4o on the same 281 (runs/official-parity/grades_locomo_plus_401_gpt4o.jsonl)"],
            "alpha": 0.05},
        "secondary_endpoints": {
            "port_unseen_321": "dev40 + test281 accuracy",
            "full_401": ("homogeneous: the same frozen concrete_reader.py run on the cached heldout-80 P2a-cot v1 "
                         "selections (~$0.26), pooled with dev40 + test281, so all 401 use one identical frozen pipeline"),
            "tests": ["two-proportion z-test vs 45.7% (183/401) and vs gpt-4o full-context 41.9% (168/401)",
                      "paired exact McNemar vs Step 7 E2 gpt-4o (36.91%, 148/401)"]},
        "also_reported": ["per-category (causal, state, goal, value)", "cue-in-window", "top-1 cue selected",
                          "conditional accuracy on top-1 cue hits", "fallback count", "reply-length stats",
                          "selector/reader/judge parse failures"],
        "guardrails": {"reply_words_over_60": 0, "no_content_retries": "temperature-0 cached calls; only HTTP 429/network refills",
                       "spend_cap_usd": CAP_281, "in_flight_margin_usd": 0.25,
                       "ledger": "runs/plus-v2/openai_spend_ledger_281.jsonl (fresh, per call)",
                       "models_only": [sp.GPT4O, sp.EMBED]},
        "run_once": "test281 is run once; results are reported whatever they are",
    }
    PREREG.write_text(json.dumps(pre, indent=1) + "\n")
    print(f"wrote {PREREG.relative_to(ROOT)}: test281 {s['test281_sha256'][:12]}, frozen hashes for {len(FROZEN)} files")


def check_prereg() -> dict:
    rel = str(PREREG.relative_to(ROOT))
    if not PREREG.exists():
        raise SystemExit("HARD FAIL: preregistration missing")
    if not subprocess.run(["git", "log", "--oneline", "-1", "--", rel], capture_output=True, text=True, cwd=ROOT).stdout.strip():
        raise SystemExit("HARD FAIL: preregistration not committed")
    dirty = git_dirty([rel, str(SPLIT.relative_to(ROOT))] + [str((HERE / n).relative_to(ROOT)) for n in FROZEN])
    if dirty:
        raise SystemExit(f"HARD FAIL: modified after the pre-registration commit: {dirty}")
    pre = json.loads(PREREG.read_text())
    for name, want in pre["frozen_code_sha256"].items():
        if sp.sha256_file(HERE / name) != want:
            raise SystemExit(f"HARD FAIL: frozen file hash mismatch: {name}")
    if sp.sha256_file(SPLIT) != pre["split_file_sha256"]:
        raise SystemExit("HARD FAIL: split file hash mismatch")
    for name, want in pre["shared_untracked_libs_sha256"].items():
        if sp.sha256_file(ROOT / name) != want:
            raise SystemExit(f"HARD FAIL: shared lib hash mismatch: {name}")
    return pre


def p3(workers):
    pre = check_prereg()
    use_ledger_281()
    _UNSEALED["ok"] = True
    test = pre["split"]["test281_ids"]
    held = L.pc.corpus()["heldout"]
    assert len(test) == 281 and ids_sha(test) == pre["split"]["test281_sha256"] and not set(test) & set(held)
    _, S, e0 = upstream(test, "test281", workers)
    P, G, e1 = stage_read_judge(S, test, "test281", workers)
    # homogeneous full-401: the same frozen reader on the cached heldout-80 P2a-cot v1 selections
    SH = {r["cid"]: r for r in sp.load_jsonl(L.DATA / f"sel_cot_{VARIANT}_heldout80.jsonl")}
    assert sorted(SH) == sorted(held), "cached heldout-80 selections incomplete"
    wins = RC.cached_windows()
    assert all(SH[c]["window"] == wins[c] for c in held), "heldout-80 selector windows differ from cached P1 windows"
    PH, GH, e2 = stage_read_judge(SH, held, "heldout80", workers)
    s = {"test281": summarize(P, G, test), "heldout80": summarize(PH, GH, held), "errors": e0 + e1 + e2,
         "ledger_sota_usd": round(L.ledger_total(), 4)}
    (L.DATA / "p3_sota_raw_summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))


# ---------------------------------------------------------------- archival
def spend_block(path=None, cap=None):
    path = path or sp.LEDGER_PATH
    ledger = sp.load_jsonl(path)
    by_stage = {}
    for r in ledger:
        b = by_stage.setdefault(r["stage"], {"calls": 0, "usd": 0.0})
        b["calls"] += 1
        b["usd"] = round(b["usd"] + r["usd"], 6)
    return {"cap_usd": cap or sp.CAP_USD, "ledger": f"runs/plus-v2/{path.name} (gitignored)",
            "total_usd": round(sum(r["usd"] for r in ledger), 6), "n_calls": len(ledger), "by_stage": by_stage,
            "models_seen": sorted({r["model"] for r in ledger})}


def _load(kind, tags):
    out = {}
    for t in tags:
        out.update({r["cid"]: r for r in sp.load_jsonl(L.DATA / f"{kind}_{TAG}_{t}.jsonl")})
    return out


def report():
    pre = json.loads(PREREG.read_text())
    held = L.pc.corpus()["heldout"]
    dev, test = pre["split"]["dev40_ids"], pre["split"]["test281_ids"]
    S = {r["cid"]: r for t in ("heldout80", "dev40", "test281") for r in sp.load_jsonl(L.DATA / f"sel_cot_{VARIANT}_{t}.jsonl")}
    P, G = _load("preds", ("heldout80", "dev40", "test281")), _load("grades", ("heldout80", "dev40", "test281"))
    s7 = step7()
    full = sorted(held + dev + test)
    assert len(full) == 401 and all(c in G for c in full), "missing grades"

    def block(cids):
        rj = summarize(P, G, cids)
        k, n = rj["correct"], rj["n"]
        sel = RC.summarize_sel(S, cids)
        for cat, b in rj["by_category"].items():
            b.update(accuracy=round(b["correct"] / b["n"], 4) if b["n"] else 0.0, wilson95=sp.wilson_ci(b["correct"], b["n"]),
                     cue_in_window=sel["by_category"][cat]["cue_in_window"],
                     cue_selected=sel["by_category"][cat]["cue_selected"])
        rj["top1_cue"]["wilson95"] = sp.wilson_ci(rj["top1_cue"]["correct"], rj["top1_cue"]["n"])
        rj.update(selection={**sel, "cue_selected_first": sum(S[c]["cue_selected_first"] for c in cids),
                             "selector_parse_failures": sel["invalid_selection_counted_empty"]},
                  z_vs_baselines={b: RC.two_prop_z(k, n, *kn) for b, kn in RC.BASELINES.items()},
                  mcnemar_vs_step7_e2_gpt4o=sp.paired_mcnemar({c: G[c]["score"] for c in cids}, {c: s7[c] for c in cids}),
                  step7_e2_gpt4o_correct=sum(s7[c] for c in cids),
                  step7_e2_reply_words=RS.step7_reply_words(cids))
        return rj
    hashes_now = {n: sp.sha256_file(HERE / n) for n in FROZEN}
    rep = {"experiment": "LoCoMo-Plus v2 SOTA: faithful 12-lane HyDE window + Reasoning-First CoT selector + "
                         "Concrete-Detail 1-quote reader, official gpt-4o-2024-08-06 Cognitive judge "
                         "(fresh dev40 gate -> pre-registered test281 -> homogeneous full-401)",
           "preregistration": str(PREREG.relative_to(ROOT)), "selector_variant": VARIANT,
           "dev40_override": pre.get("dev40_override"), "dev40_override_disclosure": pre.get("dev40_override_disclosure"),
           "frozen_hashes_match_prereg": hashes_now == pre["frozen_code_sha256"],
           "primary_endpoint_test281": block(test),
           "secondary_endpoint_port_unseen_321": block(sorted(dev + test)),
           "secondary_endpoint_full_401": block(full),
           "dev40": block(dev), "heldout80_dev": block(held),
           "dev40_gate": json.loads(GATE_REPORT.read_text())["gate_checks"],
           "spend": {"test281_plus_heldout80_reader": spend_block(LEDGER_281, CAP_281),
                     "dev40": spend_block(LEDGER_SOTA, 7.50),
                     "total_usd": round(sum(r["usd"] for p in (LEDGER_281, LEDGER_SOTA) for r in sp.load_jsonl(p)), 6)},
           "models": {"pinned": [sp.GPT4O, sp.EMBED]},
           "honesty_notes": [pre["id_provenance_disclosure"], pre["dev_disclosure"],
                             "full-401 pools 80 heldout dev questions (selector designed and reader bottleneck diagnosed "
                             "on them) and 40 dev40 questions (reader validated on them) with test281; test281 accuracy "
                             "is the primary, pre-registered endpoint.",
                             "Empty selections use the frozen P2b E2 fallback reader (plain reader on the Step 7 E2 "
                             "context), counted under fallback; all other replies come from the Concrete-Detail reader."],
           "per_case": [{"cid": c, "category": P[c]["category"],
                         "split": "heldout80" if c in held else ("dev40" if c in dev else "test281"),
                         "cue_in_window": S[c]["cue_in_window"], "cue_selected": S[c]["cue_selected"],
                         "cue_selected_first": S[c]["cue_selected_first"], "fallback": P[c]["fallback"],
                         "reader_parse_ok": P[c].get("reader_parse_ok", True), "reply_words": P[c]["reply_words"],
                         "score": G[c]["score"], "step7_e2_score": s7[c]} for c in full]}
    REPORT.write_text(json.dumps(rep, indent=1) + "\n")
    for k in ("primary_endpoint_test281", "secondary_endpoint_port_unseen_321", "secondary_endpoint_full_401", "dev40", "heldout80_dev"):
        b = rep[k]
        print(k, b["correct"], "/", b["n"], b["accuracy"], "z:", {x: (y["z"], f"{y['p_one_sided']:.2e}") for x, y in b["z_vs_baselines"].items()},
              "mcnemar:", b["mcnemar_vs_step7_e2_gpt4o"], "words:", b["reply_words"])
    print("spend", rep["spend"]["test281_plus_heldout80_reader"]["total_usd"], "total", rep["spend"]["total_usd"], "hashes match:", rep["frozen_hashes_match_prereg"])


def pilot():
    """$0 archival when the run stops at the dev40 gate (no pre-registration, no call on test281)."""
    g = json.loads(GATE_REPORT.read_text())
    s = load_split()
    dev = s["dev40"]
    P, G = _load("preds", ("dev40",)), _load("grades", ("dev40",))
    S = {r["cid"]: r for r in sp.load_jsonl(L.DATA / f"sel_cot_{VARIANT}_dev40.jsonl")}
    s7 = step7()
    rep = {"experiment": "LoCoMo-Plus v2 Concrete-Detail 1-quote reader on the fresh dev40 split (P1 + P2a-cot frozen)",
           "result": f"STOPPED AT THE dev40 GO GATE ({g['read_judge']['correct']}/40; gate: {g['gate']}). No "
                     "pre-registration was written and no API call was made on any of the 281 test281 questions.",
           "split": {k: s[k] for k in ("method", "seed", "dev40", "dev40_sha256", "test281_sha256", "dev40_by_category")},
           "dev40_gate": g, "spend": {**spend_block(), "calls_on_test281": 0},
           "per_case": [{"cid": c, "category": P[c]["category"], "cue_in_window": S[c]["cue_in_window"],
                         "cue_selected_first": S[c]["cue_selected_first"], "fallback": P[c]["fallback"],
                         "concrete_detail": P[c].get("concrete_detail"), "reply": P[c]["answer"],
                         "reply_words": P[c]["reply_words"], "score": G[c]["score"], "step7_e2_score": s7[c]} for c in dev]}
    PILOT.write_text(json.dumps(rep, indent=1) + "\n")
    print(rep["result"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["split", "dev40", "prereg", "p3", "report", "pilot"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--confirm-prereg", action="store_true")
    ap.add_argument("--override-dev40-boundary", action="store_true",
                    help="prereg only: record the explicit user-authorized dev40 22/40 boundary override")
    a = ap.parse_args()
    if a.stage == "p3" and not a.confirm_prereg:
        raise SystemExit("p3 requires --confirm-prereg")
    {"split": split, "dev40": lambda: dev40(a.workers), "prereg": lambda: prereg(a.override_dev40_boundary), "p3": lambda: p3(a.workers),
     "report": report, "pilot": pilot}[a.stage]()


if __name__ == "__main__":
    main()
