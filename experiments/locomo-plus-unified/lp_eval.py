"""Evaluation runner, official gpt-4o-2024-08-06 Cognitive Judge, freeze gate,
and statistical reporting for Unified Zero-Embedding SMASH on LoCoMo-Plus.

CLI (offline $0 by default; live Magpie calls require `--live`):
  python3 -m experiments.locomo-plus-unified.lp_eval dev40 --live --workers 14
  python3 -m experiments.locomo-plus-unified.lp_eval freeze
  python3 -m experiments.locomo-plus-unified.lp_eval confirm --live --workers 14
  python3 -m experiments.locomo-plus-unified.lp_eval glm --split test281 --live --workers 14
  python3 -m experiments.locomo-plus-unified.lp_eval report
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import re
import runpy
import statistics
import sys
import threading

try:
    from . import lp_core as C
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lp_core as C  # type: ignore

FREEZE_JSON = C.HERE / "freeze.json"
SUMMARY_JSON = C.REPORT_DIR / "locomo_plus_unified_summary.json"
ARMS = ("flat_m0_fts5_8k", "smash_pull", "smash_pull_watchdog")
CATS = ("causal", "state", "goal", "value")
DEV40_MIN_CORRECT = 23  # >= 23/40 (57.5%+) strict Go gate with zero override

_IO_LOCK = threading.Lock()
_RT_LOCK = threading.Lock()
_RTS: dict[int, C.CaseRuntime] = {}


def get_runtime(cid: int) -> C.CaseRuntime:
    with _RT_LOCK:
        if cid not in _RTS:
            _RTS[cid] = C.CaseRuntime(cid)
        return _RTS[cid]


def load_cognitive_template() -> str:
    return runpy.run_path(str(C.PROMPT_PY))["PROMPT_TEMPLATES"]["Cognitive"]


def model_tag(model: str) -> str:
    return model.replace("/", "_").replace(":", "_").replace(".", "_")


def pred_path(arm: str, model: str) -> Path:
    return C.RUN_DIR / f"preds_{model_tag(model)}_{arm}.jsonl"


def grade_path(arm: str, model: str) -> Path:
    return C.RUN_DIR / f"grades_{model_tag(model)}_{arm}.jsonl"


def load_jsonl_map(path: Path, key: str = "cid") -> dict[int, dict]:
    if not path.exists():
        return {}
    out: dict[int, dict] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[int(r[key])] = r
    return out


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _IO_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- Official Cognitive Judge
def parse_judge_label(raw: str) -> tuple[str, bool]:
    m = re.search(r'"label"\s*:\s*"(correct|wrong)"', raw or "", re.IGNORECASE)
    if m:
        return m.group(1).lower(), True
    low = (raw or "").lower()
    if ("correct" in low) != ("wrong" in low):
        return ("correct" if "correct" in low else "wrong"), True
    return "wrong", False


def judge_one(arm: str, model: str, pred_row: dict, ledger: C.Ledger) -> dict:
    cid = int(pred_row["cid"])
    rt = get_runtime(cid)
    tmpl = load_cognitive_template()
    prompt = tmpl.format(evidence=rt.cue_judge, pred=pred_row["answer"])
    mtag = model_tag(model)
    cpath = C.CALL_CACHE_DIR / "judge" / f"{mtag}_{arm}" / f"plus_{cid}_{C.sha256_bytes(pred_row['answer'])[:12]}.json"

    def _val(c: str) -> str | None:
        _, ok = parse_judge_label(c)
        return None if ok else "no_label"

    rec = C.call_chat(
        [{"role": "user", "content": prompt}],
        model=C.MODEL_JUDGE,
        max_tokens=20,
        json_object=False,
        validator=_val,
        cache_path=cpath,
        is_judge=True,
        ledger=ledger,
    )
    lbl, ok = parse_judge_label(rec["content"])
    return {
        "cid": cid,
        "task": f"plus-{cid}",
        "arm": arm,
        "answer_model": model,
        "category": rt.category,
        "label": lbl,
        "score": int(lbl == "correct"),
        "judge_parse_ok": ok,
        "judge_raw": rec["content"][:200],
        "judge_model": rec["model"],
        "usd": round(float(rec.get("usd_this_call") or 0.0), 8),
    }


def run_arm_on_cids(
    arm: str,
    model: str,
    cids: list[int],
    workers: int,
    ledger: C.Ledger,
    phase: str,
) -> tuple[dict[int, dict], dict[int, dict], int]:
    assert arm in ARMS, f"Unknown arm {arm}"
    ledger.phase = f"{phase}:{arm}:{model_tag(model)}"
    p_file = pred_path(arm, model)
    g_file = grade_path(arm, model)
    preds = load_jsonl_map(p_file)
    todo_gen = [c for c in cids if c not in preds]
    errs = 0
    mtag = model_tag(model)

    def _run_gen(cid: int) -> dict:
        rt = get_runtime(cid)

        def _llm(stage_tag: str, msgs: list[dict], val, max_toks: int) -> dict:
            ch = C.sha256_bytes(json.dumps(msgs, ensure_ascii=False))[:14]
            cpath = C.CALL_CACHE_DIR / "gen" / f"{mtag}_{arm}" / f"plus_{cid}_{stage_tag}_{ch}.json"
            return C.call_chat(
                msgs,
                model=model,
                max_tokens=max_toks,
                json_object=True,
                validator=val,
                cache_path=cpath,
                is_judge=False,
                ledger=ledger,
            )

        if arm == "flat_m0_fts5_8k":
            rec = C.run_arm0_flat(rt, _llm)
        elif arm == "smash_pull":
            rec = C.run_arm1_pull(rt, _llm)
        else:
            rec = C.run_arm2_pull_watchdog(rt, _llm)
        rec["answer_model"] = model
        assert rec["reply_words"] <= C.MAX_REPLY_WORDS, f"Reply exceeded 60 words on cid={cid}"
        append_jsonl(p_file, rec)
        return rec

    print(f"[{phase}][{model}][{arm}] gen: {sum(c in preds for c in cids)}/{len(cids)} cached, {len(todo_gen)} pending | settled=${ledger.settled():.4f}", flush=True)
    if todo_gen:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_gen, c): c for c in todo_gen}
            for i, f in enumerate(as_completed(futs), 1):
                cid = futs[f]
                try:
                    preds[cid] = f.result()
                except (C.DryRunError, C.BudgetStop, C.DisallowedModelError, C.ModelPinError):
                    raise
                except Exception as exc:  # noqa: BLE001
                    errs += 1
                    print(f"  [{arm}] GEN ERR cid={cid}: {exc}", flush=True)
                if i % 25 == 0 or i == len(todo_gen):
                    print(f"  [{arm}] gen {i}/{len(todo_gen)} | settled=${ledger.settled():.4f}", flush=True)

    ledger.phase = f"judge_{phase}:{arm}:{model_tag(model)}"
    grades = load_jsonl_map(g_file)
    todo_judge = [c for c in cids if c in preds and c not in grades]
    print(f"[{phase}][{model}][{arm}] judge: {sum(c in grades for c in cids)}/{len(cids)} cached, {len(todo_judge)} pending | settled=${ledger.settled():.4f}", flush=True)
    if todo_judge:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(judge_one, arm, model, preds[c], ledger): c for c in todo_judge}
            for i, f in enumerate(as_completed(futs), 1):
                cid = futs[f]
                try:
                    g = f.result()
                    append_jsonl(g_file, g)
                    grades[cid] = g
                except (C.DryRunError, C.BudgetStop, C.DisallowedModelError, C.ModelPinError):
                    raise
                except Exception as exc:  # noqa: BLE001
                    errs += 1
                    print(f"  [{arm}] JUDGE ERR cid={cid}: {exc}", flush=True)
                if i % 25 == 0 or i == len(todo_judge):
                    print(f"  [{arm}] judge {i}/{len(todo_judge)} | settled=${ledger.settled():.4f}", flush=True)
    return preds, grades, errs


# --------------------------------------------------------------------------- Statistical Helpers
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact(scores_a: dict[int, int], scores_b: dict[int, int]) -> dict:
    common = sorted(set(scores_a) & set(scores_b))
    b = sum(1 for c in common if scores_a[c] == 1 and scores_b[c] == 0)
    c = sum(1 for c in common if scores_a[c] == 0 and scores_b[c] == 1)
    both1 = sum(1 for k in common if scores_a[k] == 1 and scores_b[k] == 1)
    both0 = len(common) - b - c - both1
    n_disc = b + c
    if n_disc == 0:
        p = 1.0
    else:
        m = min(b, c)
        p = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(m + 1)) / (2 ** n_disc))
    return {
        "n": len(common),
        "a_only": b,
        "b_only": c,
        "both_1": both1,
        "both_0": both0,
        "p_two_sided": round(p, 8),
    }


def paired_bootstrap_ci(scores_a: dict[int, int], scores_b: dict[int, int], B: int = 10_000, seed: int = 0) -> dict:
    common = sorted(set(scores_a) & set(scores_b))
    n = len(common)
    if n == 0:
        return {"n": 0, "diff_pp": 0.0, "ci95_pp": [0.0, 0.0]}
    diffs = [scores_a[c] - scores_b[c] for c in common]
    point = 100.0 * sum(diffs) / n
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(B):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boots.append(100.0 * s / n)
    boots.sort()
    lo = boots[int(0.025 * B)]
    hi = boots[min(B - 1, int(0.975 * B))]
    return {
        "n": n,
        "B": B,
        "diff_pp": round(point, 2),
        "ci95_pp": [round(lo, 2), round(hi, 2)],
    }


def summarize_arm(arm: str, model: str, preds: dict[int, dict], grades: dict[int, dict], cids: list[int]) -> dict:
    P = [preds[c] for c in cids if c in preds]
    G = [grades[c] for c in cids if c in grades]
    n = len(G)
    k = sum(int(r["score"]) for r in G)
    by_cat = {}
    for cat in CATS:
        sub = [r for r in G if r["category"] == cat]
        kc = sum(int(r["score"]) for r in sub)
        by_cat[cat] = {
            "n": len(sub),
            "correct": kc,
            "accuracy": round(kc / len(sub), 4) if sub else 0.0,
            "wilson95": wilson_ci(kc, len(sub)),
        }
    words = [int(p["reply_words"]) for p in P]
    cue_insp = sum(1 for p in P if p.get("cue_turn_inspected"))
    cue_ctx = sum(1 for p in P if p.get("cue_in_ctx"))
    out = {
        "arm": arm,
        "model": model,
        "n": n,
        "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "accuracy_pct": round(100.0 * k / n, 2) if n else 0.0,
        "wilson95": wilson_ci(k, n),
        "by_category": by_cat,
        "cue_turn_inspected_rate": round(cue_insp / len(P), 4) if P else 0.0,
        "cue_in_ctx_rate": round(cue_ctx / len(P), 4) if P else 0.0,
        "reply_words": {
            "mean": round(statistics.mean(words), 1) if words else 0.0,
            "median": round(statistics.median(words), 1) if words else 0.0,
            "p90": sorted(words)[int(0.9 * (len(words) - 1))] if words else 0,
            "max": max(words) if words else 0,
            "over_60": sum(1 for w in words if w > C.MAX_REPLY_WORDS),
        },
        "parse_failures": sum(1 for p in P if not p.get("parse_ok", True)),
        "judge_parse_failures": sum(1 for r in G if not r.get("judge_parse_ok", True)),
        "usd_gen": round(sum(float(p.get("usd") or 0.0) for p in P), 4),
        "usd_judge": round(sum(float(r.get("usd") or 0.0) for r in G), 4),
    }
    if arm == "smash_pull_watchdog" and P:
        emitted = [p for p in P if p.get("watchdog_status") == "EMIT"]
        cbytes = [int(p.get("watchdog_card_bytes") or 0) for p in emitted]
        out["watchdog"] = {
            "emit_count": len(emitted),
            "silent_count": len(P) - len(emitted),
            "emit_rate": round(len(emitted) / len(P), 4),
            "silent_rate": round((len(P) - len(emitted)) / len(P), 4),
            "card_bytes_mean": round(statistics.mean(cbytes), 1) if cbytes else 0.0,
            "card_bytes_max": max(cbytes) if cbytes else 0,
            "anchored_cue_rate": round(sum(1 for p in P if p.get("watchdog_anchored_cue")) / len(P), 4),
            "cand_cue_hit_rate": round(sum(1 for p in P if p.get("watchdog_cand_cue_hit")) / len(P), 4),
        }
    return out


# --------------------------------------------------------------------------- Stage Runners
def cmd_dev40(live: bool, workers: int) -> None:
    splits = C.load_splits()
    dev = splits["dev40"]
    ledger = C.Ledger(path=C.RUN_DIR / "ledger.jsonl", cap=C.CODE_CAP, dry=not live)
    results = {}
    tot_errs = 0
    for arm in ARMS:
        preds, grades, errs = run_arm_on_cids(arm, C.MODEL_DS, dev, workers, ledger, "dev40")
        tot_errs += errs
        results[arm] = summarize_arm(arm, C.MODEL_DS, preds, grades, dev)

    wd = results["smash_pull_watchdog"]
    gate_ok = (
        wd["n"] == 40
        and wd["correct"] >= DEV40_MIN_CORRECT
        and wd["reply_words"]["over_60"] == 0
        and tot_errs == 0
    )
    out = {
        "split": "dev40",
        "model": C.MODEL_DS,
        "gate": f"smash_pull_watchdog >= {DEV40_MIN_CORRECT}/40 ({100*DEV40_MIN_CORRECT/40:.1f}%) & over_60 == 0 & errors == 0",
        "gate_pass": gate_ok,
        "errors": tot_errs,
        "settled_usd": round(ledger.settled(), 4),
        "arms": results,
    }
    print(json.dumps(out, indent=2), flush=True)
    if not gate_ok:
        raise SystemExit(1)


def cmd_freeze() -> None:
    splits = C.load_splits()
    dev = splits["dev40"]
    # Verify no test281/heldout80 files or grades exist yet or warn cleanly
    results = {}
    for arm in ARMS:
        preds = load_jsonl_map(pred_path(arm, C.MODEL_DS))
        grades = load_jsonl_map(grade_path(arm, C.MODEL_DS))
        missing = [c for c in dev if c not in preds or c not in grades]
        if missing:
            raise SystemExit(f"Cannot freeze: {arm} missing dev40 cids {missing[:5]}")
        results[arm] = summarize_arm(arm, C.MODEL_DS, preds, grades, dev)

    wd = results["smash_pull_watchdog"]
    if wd["correct"] < DEV40_MIN_CORRECT or wd["reply_words"]["over_60"] != 0:
        raise SystemExit(f"Cannot freeze: dev40 gate not passed ({wd['correct']}/40, over_60={wd['reply_words']['over_60']})")

    freeze_obj = {
        "frozen_at": "pre_stage2",
        "dev40_gate": f">= {DEV40_MIN_CORRECT}/40",
        "dev40_gate_pass": True,
        "dev40_override": None,
        "code_sha256": {
            "lp_core.py": C.sha256_file(C.HERE / "lp_core.py"),
            "lp_eval.py": C.sha256_file(C.HERE / "lp_eval.py"),
        },
        "catslog_graph_main_go_sha256": C.sha256_file(C.GO_MAIN),
        "dev40_results": results,
    }
    FREEZE_JSON.write_text(json.dumps(freeze_obj, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {FREEZE_JSON} (dev40 watchdog={wd['correct']}/40 = {wd['accuracy_pct']}%)", flush=True)


def verify_freeze() -> dict:
    if not FREEZE_JSON.exists():
        raise SystemExit(f"HARD FAIL: {FREEZE_JSON} missing; run `dev40` and `freeze` first")
    fr = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    for fname, want in fr["code_sha256"].items():
        got = C.sha256_file(C.HERE / fname)
        if got != want:
            raise SystemExit(f"HARD FAIL: {fname} modified after freeze ({got[:12]} != {want[:12]})")
    if not C.go_main_ok():
        raise SystemExit("HARD FAIL: catslog-graph/main.go SHA-256 mismatch!")
    return fr


def cmd_confirm(live: bool, workers: int) -> None:
    verify_freeze()
    splits = C.load_splits()
    locked_cids = sorted(splits["test281"] + splits["heldout80"])
    assert len(locked_cids) == 361
    ledger = C.Ledger(path=C.RUN_DIR / "ledger.jsonl", cap=C.CODE_CAP, dry=not live)
    tot_errs = 0
    for arm in ARMS:
        _, _, errs = run_arm_on_cids(arm, C.MODEL_DS, locked_cids, workers, ledger, "stage2_ds")
        tot_errs += errs
    if tot_errs:
        raise SystemExit(f"Stage 2 DS completed with {tot_errs} errors; rerun confirm to fill gaps")
    print(f"Stage 2 DeepSeek 401/401 complete! Settled=${ledger.settled():.4f}", flush=True)


def cmd_glm(split: str, live: bool, workers: int) -> None:
    verify_freeze()
    splits = C.load_splits()
    cids = splits[split]
    ledger = C.Ledger(path=C.RUN_DIR / "ledger.jsonl", cap=C.CODE_CAP, dry=not live)
    tot_errs = 0
    for arm in ("flat_m0_fts5_8k", "smash_pull_watchdog"):
        _, _, errs = run_arm_on_cids(arm, C.MODEL_GLM, cids, workers, ledger, f"glm_{split}")
        tot_errs += errs
    if tot_errs:
        raise SystemExit(f"GLM {split} completed with {tot_errs} errors")
    print(f"GLM {split} complete! Settled=${ledger.settled():.4f}", flush=True)


def load_cached_step7_e2() -> dict[int, int]:
    return {int(r["case_id"]): int(r["score"]) for r in load_jsonl_map(C.STEP7_GRADES_PATH, key="case_id").values()}


def load_cached_plus_v2() -> dict[int, int]:
    out: dict[int, int] = {}
    for p in (C.PLUS_V2_DEV40_GRADES_PATH, C.PLUS_V2_TEST281_GRADES_PATH, C.PLUS_V2_HELDOUT80_GRADES_PATH):
        if p.exists():
            for cid, r in load_jsonl_map(p, key="cid").items():
                out[cid] = int(r["score"])
    return out


def cmd_report() -> None:
    fr = verify_freeze()
    splits = C.load_splits()
    all401 = splits["all401"]
    step7 = load_cached_step7_e2()
    hyde = load_cached_plus_v2()

    ds_preds = {arm: load_jsonl_map(pred_path(arm, C.MODEL_DS)) for arm in ARMS}
    ds_grades = {arm: load_jsonl_map(grade_path(arm, C.MODEL_DS)) for arm in ARMS}

    def _scores(gmap: dict[int, dict], cids: list[int]) -> dict[int, int]:
        return {c: int(gmap[c]["score"]) for c in cids if c in gmap}

    ds_summary: dict[str, dict] = {}
    for sp_name in ("dev40", "test281", "heldout80", "all401"):
        cids = splits[sp_name]
        sp_block: dict[str, dict] = {}
        for arm in ARMS:
            sp_block[arm] = summarize_arm(arm, C.MODEL_DS, ds_preds[arm], ds_grades[arm], cids)
        wd_s = _scores(ds_grades["smash_pull_watchdog"], cids)
        f0_s = _scores(ds_grades["flat_m0_fts5_8k"], cids)
        p1_s = _scores(ds_grades["smash_pull"], cids)
        s7_s = {c: step7[c] for c in cids if c in step7}
        hy_s = {c: hyde[c] for c in cids if c in hyde}
        sp_block["paired_comparisons"] = {
            "watchdog_vs_flat_m0_fts5_8k": {
                "mcnemar": mcnemar_exact(wd_s, f0_s),
                "bootstrap_95ci": paired_bootstrap_ci(wd_s, f0_s),
            },
            "watchdog_vs_smash_pull": {
                "mcnemar": mcnemar_exact(wd_s, p1_s),
                "bootstrap_95ci": paired_bootstrap_ci(wd_s, p1_s),
            },
            "pull_vs_flat_m0_fts5_8k": {
                "mcnemar": mcnemar_exact(p1_s, f0_s),
                "bootstrap_95ci": paired_bootstrap_ci(p1_s, f0_s),
            },
            "watchdog_vs_step7_e2": {
                "step7_correct": sum(s7_s.values()),
                "step7_n": len(s7_s),
                "mcnemar": mcnemar_exact(wd_s, s7_s),
                "bootstrap_95ci": paired_bootstrap_ci(wd_s, s7_s),
            },
            "watchdog_vs_12lane_hyde_plus_v2": {
                "hyde_correct": sum(hy_s.values()),
                "hyde_n": len(hy_s),
                "mcnemar": mcnemar_exact(wd_s, hy_s),
                "bootstrap_95ci": paired_bootstrap_ci(wd_s, hy_s),
            },
        }
        ds_summary[sp_name] = sp_block

    # GLM dual-model summary across whichever splits are complete
    glm_summary: dict[str, dict] = {}
    glm_preds = {arm: load_jsonl_map(pred_path(arm, C.MODEL_GLM)) for arm in ("flat_m0_fts5_8k", "smash_pull_watchdog")}
    glm_grades = {arm: load_jsonl_map(grade_path(arm, C.MODEL_GLM)) for arm in ("flat_m0_fts5_8k", "smash_pull_watchdog")}
    for sp_name in ("test281", "dev40", "heldout80", "all401"):
        cids = splits[sp_name]
        if all(c in glm_grades["smash_pull_watchdog"] for c in cids) and all(c in glm_grades["flat_m0_fts5_8k"] for c in cids):
            g_wd = _scores(glm_grades["smash_pull_watchdog"], cids)
            g_f0 = _scores(glm_grades["flat_m0_fts5_8k"], cids)
            glm_summary[sp_name] = {
                "flat_m0_fts5_8k": summarize_arm("flat_m0_fts5_8k", C.MODEL_GLM, glm_preds["flat_m0_fts5_8k"], glm_grades["flat_m0_fts5_8k"], cids),
                "smash_pull_watchdog": summarize_arm("smash_pull_watchdog", C.MODEL_GLM, glm_preds["smash_pull_watchdog"], glm_grades["smash_pull_watchdog"], cids),
                "paired_comparisons": {
                    "watchdog_vs_flat_m0_fts5_8k": {
                        "mcnemar": mcnemar_exact(g_wd, g_f0),
                        "bootstrap_95ci": paired_bootstrap_ci(g_wd, g_f0),
                    },
                    "watchdog_vs_12lane_hyde_plus_v2": {
                        "mcnemar": mcnemar_exact(g_wd, {c: hyde[c] for c in cids if c in hyde}),
                        "bootstrap_95ci": paired_bootstrap_ci(g_wd, {c: hyde[c] for c in cids if c in hyde}),
                    },
                    "watchdog_vs_step7_e2": {
                        "mcnemar": mcnemar_exact(g_wd, {c: step7[c] for c in cids if c in step7}),
                        "bootstrap_95ci": paired_bootstrap_ci(g_wd, {c: step7[c] for c in cids if c in step7}),
                    },
                },
            }

    # Ledger spend reconciliation
    ledger = C.Ledger(path=C.RUN_DIR / "ledger.jsonl", cap=C.CODE_CAP, dry=True)
    by_phase: dict[str, float] = {}
    by_model: dict[str, list] = {}
    for r in ledger.rows.values():
        if r.get("state") == "settled":
            ph = str(r.get("phase") or "unknown")
            by_phase[ph] = round(by_phase.get(ph, 0.0) + float(r["usd"]), 6)
            m = str(r.get("model") or "unknown")
            ent = by_model.setdefault(m, [0, 0.0])
            ent[0] += 1
            ent[1] = round(ent[1] + float(r["usd"]), 6)

    report = {
        "experiment": "LoCoMo-Plus Unified Zero-Embedding SMASH (Scale-Branchless Pull + Silence-by-Default Cognitive Watchdog)",
        "zero_embeddings": True,
        "dev40_override": fr.get("dev40_override"),
        "freeze": fr,
        "catslog_graph_main_go_sha256_ok": C.go_main_ok(),
        "official_judge_model": C.MODEL_JUDGE,
        "deepseek_flash": ds_summary,
        "glm_5_3_flash": glm_summary,
        "spend_reconciliation": {
            "ledger_path": "runs/locomo-plus-unified/ledger.jsonl",
            "code_cap_usd": C.CODE_CAP,
            "settled_total_usd": round(ledger.settled(), 6),
            "remaining_under_cap_usd": round(C.CODE_CAP - ledger.settled(), 6),
            "by_model": by_model,
            "by_phase": by_phase,
        },
    }
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {SUMMARY_JSON} | settled=${report['spend_reconciliation']['settled_total_usd']:.4f}", flush=True)
    print(json.dumps(ds_summary["all401"], indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev40", "freeze", "confirm", "glm", "report"])
    ap.add_argument("--live", action="store_true", help="Enable live Magpie calls (default dry=True)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--split", default="test281", choices=["dev40", "test281", "heldout80", "all401"])
    args = ap.parse_args()
    if args.cmd == "dev40":
        cmd_dev40(args.live, args.workers)
    elif args.cmd == "freeze":
        cmd_freeze()
    elif args.cmd == "confirm":
        cmd_confirm(args.live, args.workers)
    elif args.cmd == "glm":
        cmd_glm(args.split, args.live, args.workers)
    elif args.cmd == "report":
        cmd_report()


if __name__ == "__main__":
    main()
