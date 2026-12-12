#!/usr/bin/env python3
"""Full 480-Probe Held-Out BEAM (100K / 500K / 1M) Evaluation of $0 Deterministic D_det
(Main Loop + Default-Silent Asynchronous Recall Branch) and Unified 100K->10M Scaling Report.

Resolves both remaining reviewer consistency points:
  1. Makes $0 write-time, zero-embedding Deterministic D_det (`det_dgraph_96k`, T_fold = 96,000 B)
     the primary BEAM 100K-1M configuration across all 480 virgin held-out probes (200 @ 100K,
     80 @ 500K, 200 @ 1M), replacing the more expensive $0.20/conv LLM-diary D_llm in the main table
     while retaining D_llm as a step-saving write-cost comparison arm.
  2. Deconfounds the 100K -> 500K -> 1M -> 10M scaling curve by evaluating the exact same $0
     deterministic D_det architecture (and same-backbone multi-step M0-FTS5 control) across all
     680 probes spanning 10^5 to 10^7 tokens.

Sharded CLI (supports 3 parallel zero-contention scale workers):
  python3 -I experiments/beam-unified/run_det_480_full.py dry-check
  python3 -I experiments/beam-unified/run_det_480_full.py run-scale 100k --live
  python3 -I experiments/beam-unified/run_det_480_full.py run-scale 500k --live
  python3 -I experiments/beam-unified/run_det_480_full.py run-scale 1m   --live
  python3 -I experiments/beam-unified/run_det_480_full.py report
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import importlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

UC = importlib.import_module("experiments.beam-unified.unified_core")
UP = importlib.import_module("experiments.beam-unified.unified_pull")
DVL = importlib.import_module("experiments.beam-unified.run_det_vs_llm_spine")
WB = importlib.import_module("experiments.beam-watchdog.watchdog_branch")

CACHE_480_DIR = ROOT / "runs" / "beam-unified" / "cache_det_480"
SUMMARY_480_OUT = HERE / "reports" / "beam_det_480_summary.json"
BEAM_10M_FTS5_JSON = ROOT / "experiments" / "beam-10m" / "reports" / "beam_10m_m0_fts5_summary.json"
BEAM_WD_SUMMARY_JSON = ROOT / "experiments" / "beam-watchdog" / "reports" / "beam_watchdog_summary.json"

SCALE_CAPS_USD: dict[str, float] = {
    "100k": 2.40,
    "500k": 1.60,
    "1m": 3.40,
}
SCALE_WORKERS: dict[str, int] = {
    "100k": 10,
    "500k": 8,
    "1m": 10,
}


def make_scale_ledger(scale: str, *, dry: bool = True) -> DVL.DetAblationLedger:
    return DVL.DetAblationLedger(
        path=CACHE_480_DIR / f"ledger_{scale}.jsonl",
        lock_path=CACHE_480_DIR / f"ledger_{scale}.lock",
        cap=SCALE_CAPS_USD[scale],
        dry=dry,
    )


def _all_virgin_pids_for_scale(scale: str) -> list[str]:
    convs = DVL.load_beam_convs(scale, DVL.VIRGIN_SPLITS[scale])
    return [p["probe_id"] for p in UC.extract_probes(convs)]


def _is_abstain_answer(ans: str, mode: str) -> bool:
    if mode == "abstain":
        return True
    low = (ans or "").lower()
    return (
        "was not mentioned in our conversation" in low
        or "never mentioned in our conversation" in low
        or "no mention in the conversation" in low
        or "cannot answer based on our conversation" in low
    )


def _count_false_abstentions(rows: dict[str, dict]) -> list[str]:
    out: list[str] = []
    for pid, r in sorted(rows.items()):
        if r["cat"] != "abstention" and _is_abstain_answer(r.get("answer", ""), r.get("mode", "")):
            if float(r["item"]) < 0.5:
                out.append(pid)
    return out


def run_full_scale(scale: str, *, live: bool = False, workers: int | None = None) -> dict:
    """Run $0 D_det Main Loop + Asynchronous Recall Branch across all virgin held-out probes of `scale`."""
    assert scale in ("100k", "500k", "1m"), scale
    assert UC.go_main_ok(), f"catslog-graph/main.go hash mismatch: {UC.go_main_sha()}"
    w = workers or SCALE_WORKERS[scale]

    convs = DVL.load_beam_convs(scale, DVL.VIRGIN_SPLITS[scale])
    probes = UC.extract_probes(convs)
    target_pids = [p["probe_id"] for p in probes]
    probes_by_id = {p["probe_id"]: p for p in probes}

    out_path = CACHE_480_DIR / "results" / f"det_480_{scale}.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if (
            existing.get("status") == "complete"
            and existing.get("det_spine_version") == DVL.DET_SPINE_VERSION
            and sorted(existing.get("loop_rows", {}).keys()) == sorted(target_pids)
            and sorted(existing.get("branch_rows", {}).keys()) == sorted(target_pids)
        ):
            print(f"[det_480 {scale}] cached complete ({len(target_pids)} probes)", flush=True)
            return existing

    if not live:
        raise UC.DryRunCall(f"run_full_scale({scale}) requires --live")

    ledger = make_scale_ledger(scale, dry=False)
    phase_loop = f"det480_loop_{scale}"
    call_dir_loop = CACHE_480_DIR / "calls" / phase_loop
    readonly_60_dir = DVL.CACHE_DIR / "calls" / f"beam_det_dgraph_96k_{scale}"

    # 1. Build $0 deterministic D_det for every virgin conversation in this scale ($0.0000 LLM, 0 embeddings)
    t_start = time.monotonic()
    settled_before = ledger.settled()
    det_diaries: dict[str, dict] = {}
    rts_loop: dict[str, DVL.DeterministicDGraphRuntime] = {}
    rts_wd: dict[str, WB.WatchdogRuntime] = {}

    try:
        for c in convs:
            cid = str(c["conversation_id"])
            dd = DVL.build_deterministic_dgraph(c)
            det_diaries[cid] = dd
            rts_loop[cid] = DVL.DeterministicDGraphRuntime(c, dd, l1_inline_budget=UP.L1_INLINE_BUDGET)
            rts_wd[cid] = WB.WatchdogRuntime(c, dd)
        assert abs(ledger.settled() - settled_before) < 1e-12, "D_det indexing must spend $0.0000!"

        # Check if 60-probe slice rows already exist in cache_det_vs_llm/results/ so we can reuse exact answers+scores
        cached_60_rows: dict[str, dict] = {}
        c60_file = DVL.CACHE_DIR / "results" / f"beam_det_dgraph_96k_{scale}.json"
        if c60_file.exists():
            c60_doc = json.loads(c60_file.read_text(encoding="utf-8"))
            if c60_doc.get("status") == "complete" and c60_doc.get("det_spine_version") == DVL.DET_SPINE_VERSION:
                cached_60_rows = dict(c60_doc.get("rows") or {})

        # Partial checkpoint support so interrupted runs resume cleanly
        partial_loop_path = CACHE_480_DIR / "results" / f"partial_loop_{scale}.json"
        partial_loop: dict[str, dict] = {}
        if partial_loop_path.exists():
            try:
                partial_loop = json.loads(partial_loop_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                partial_loop = {}

        ledger.phase = phase_loop
        first_by_cid: dict[str, dict] = {}
        for p in probes:
            first_by_cid.setdefault(p["conv_id"], p)
        warm_pids = {p["probe_id"] for p in first_by_cid.values()}

        answers: dict[str, str] = {}
        teles: dict[str, dict] = {}
        errors: dict[str, str] = {}
        stop = threading.Event()
        ckpt_lock = threading.Lock()

        for pid, r60 in cached_60_rows.items():
            if pid in probes_by_id:
                answers[pid] = r60["answer"]
                teles[pid] = {
                    k: r60[k]
                    for k in r60
                    if k not in ("cat", "cid", "off", "item", "answer", "question", "scale", "cluster_id")
                }
                teles[pid]["is_warmup_probe"] = pid in warm_pids

        for pid, rp in partial_loop.items():
            if pid in probes_by_id and pid not in answers:
                answers[pid] = rp["answer"]
                teles[pid] = rp["tele"]

        todo_probes = [p for p in probes if p["probe_id"] not in answers]
        todo_warm = [p for p in todo_probes if p["probe_id"] in warm_pids]
        todo_rest = [p for p in todo_probes if p["probe_id"] not in warm_pids]

        def _run_one_loop(p: dict) -> None:
            pid = p["probe_id"]
            if stop.is_set():
                errors[pid] = "skipped_after_stop"
                return
            rt = rts_loop[p["conv_id"]]

            def _mc(step: int, msgs: list[dict], validator: Callable[[str], str | None]) -> dict:
                body = DVL.make_glm_reader_body(msgs, max_tokens=16384)
                fn = f"{pid}_s{step}_{UC.sha256_hex(json.dumps(body))[:12]}.json"
                cpath = call_dir_loop / fn
                fb = (readonly_60_dir / fn,) if readonly_60_dir.exists() else ()
                return DVL.call_cached_llm(cpath, body, validator=validator, readonly_fallbacks=fb, ledger=ledger)

            try:
                ans, tele = UP.answer(rt, p, _mc)
                tele["l2_bytes"] = UC.nb(rt.l2_spine)
                tele["n_det_nodes"] = len(rt.nodes)
                tele["n_det_edges"] = len(rt.edges)
                tele["is_warmup_probe"] = pid in warm_pids
                with ckpt_lock:
                    answers[pid] = ans
                    teles[pid] = tele
                    partial_loop[pid] = {"answer": ans, "tele": tele}
                    if len(partial_loop) % 10 == 0:
                        partial_loop_path.parent.mkdir(parents=True, exist_ok=True)
                        partial_loop_path.write_text(json.dumps(partial_loop), encoding="utf-8")
            except (UC.BudgetStop, UC.DryRunCall) as exc:
                errors[pid] = f"{type(exc).__name__}: {exc}"
                stop.set()
            except Exception as exc:  # noqa: BLE001
                errors[pid] = repr(exc)[:300]

        print(
            f"[{phase_loop}] total={len(probes)}, reused_cached={len(answers)}, "
            f"todo_warm={len(todo_warm)}, todo_rest={len(todo_rest)} (workers={w})...",
            flush=True,
        )
        if todo_warm:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(w, len(todo_warm))) as ex:
                list(ex.map(_run_one_loop, todo_warm))
        if todo_rest and not stop.is_set():
            with concurrent.futures.ThreadPoolExecutor(max_workers=w) as ex:
                list(ex.map(_run_one_loop, todo_rest))

        partial_loop_path.parent.mkdir(parents=True, exist_ok=True)
        partial_loop_path.write_text(json.dumps(partial_loop), encoding="utf-8")

        for err in errors.values():
            if err.startswith("BudgetStop:"):
                raise UC.BudgetStop(err)
            if err.startswith("DryRunCall:"):
                raise UC.DryRunCall(err)
        if errors:
            raise RuntimeError(f"Loop errors in {scale}: {dict(list(errors.items())[:5])}")

        # Score Loop probes (reuse exact cached scores for the 20 cached 60-slice probes, score remaining 180/60)
        unscored_probes = [p for p in probes if p["probe_id"] not in cached_60_rows]
        scored_all: dict[str, dict] = {
            pid: {
                "cat": cached_60_rows[pid]["cat"],
                "cid": cached_60_rows[pid]["cid"],
                "off": float(cached_60_rows[pid]["off"]),
                "item": float(cached_60_rows[pid]["item"]),
            }
            for pid in cached_60_rows
            if pid in probes_by_id
        }
        if unscored_probes:
            ledger.phase = f"{phase_loop}_judge"
            unscored_ans = {p["probe_id"]: answers[p["probe_id"]] for p in unscored_probes}
            scored_new = DVL.score_probes_beam(scale, unscored_probes, unscored_ans, ledger=ledger, workers=w)
            scored_all.update(scored_new)

        loop_rows: dict[str, dict] = {}
        for p in probes:
            pid = p["probe_id"]
            loop_rows[pid] = {
                **scored_all[pid],
                **teles[pid],
                "answer": answers[pid],
                "question": p["question"],
                "scale": scale,
                "cluster_id": f"{scale}:c{scored_all[pid]['cid']}",
            }

        s_loop = DVL.summarize_beam_rows(loop_rows)
        print(
            f"[{phase_loop}] DONE | item={s_loop['per_item']:.2f}% off={s_loop['official']:.2f}% | "
            f"steps={s_loop['telemetry']['steps_mean']:.2f} kv={s_loop['telemetry']['kv_cache_pct']:.1f}% | "
            f"settled=${ledger.settled():.4f}",
            flush=True,
        )

        # 2. Asynchronous Recall Branch (`WatchdogRuntime` over the exact same $0 `det_diary`)
        phase_wd = f"det480_branch_{scale}"
        ledger.phase = phase_wd
        wsig = WB.watchdog_sig(enable_premise=True, enable_omission=True)
        call_dir_wd = CACHE_480_DIR / "calls" / f"{phase_wd}_{wsig}"

        decisions: dict[str, dict] = {}
        wd_errors: dict[str, str] = {}
        wd_stop = threading.Event()

        def _run_one_wd(pid: str) -> None:
            if wd_stop.is_set():
                wd_errors[pid] = "skipped_after_stop"
                return
            r = loop_rows[pid]
            wrt = rts_wd[str(r["cid"])]
            step_idx = [0]

            def _wd_mc(msgs: list[dict], validator: Callable[[str], str | None]) -> dict:
                step_idx[0] += 1
                body = DVL.make_glm_reader_body(msgs, max_tokens=8192)
                cpath = call_dir_wd / f"{pid}_w{step_idx[0]}_{UC.sha256_hex(json.dumps(body))[:12]}.json"
                return DVL.call_cached_llm(cpath, body, validator=validator, ledger=ledger)

            try:
                decisions[pid] = WB.run_watchdog_on_probe(
                    wrt,
                    r,
                    model_call=_wd_mc,
                    enable_premise=True,
                    enable_omission=True,
                )
            except (UC.BudgetStop, UC.DryRunCall) as exc:
                wd_errors[pid] = f"{type(exc).__name__}: {exc}"
                wd_stop.set()
            except Exception as exc:  # noqa: BLE001
                wd_errors[pid] = repr(exc)[:300]

        with concurrent.futures.ThreadPoolExecutor(max_workers=w) as ex:
            list(ex.map(_run_one_wd, sorted(loop_rows.keys())))

        for err in wd_errors.values():
            if err.startswith("BudgetStop:"):
                raise UC.BudgetStop(err)
            if err.startswith("DryRunCall:"):
                raise UC.DryRunCall(err)
        if wd_errors:
            raise RuntimeError(f"Branch errors in {scale}: {dict(list(wd_errors.items())[:5])}")

        changed_pids = sorted(pid for pid, d in decisions.items() if d["edited"])
        scored_changed: dict[str, dict] = {}
        if changed_pids:
            ledger.phase = f"{phase_wd}_judge"
            ch_probes = [probes_by_id[pid] for pid in changed_pids]
            ch_ans = {pid: decisions[pid]["answer"] for pid in changed_pids}
            scored_changed = DVL.score_probes_beam(scale, ch_probes, ch_ans, ledger=ledger, workers=w)

        branch_rows: dict[str, dict] = {}
        flips_detail: dict[str, dict] = {}
        for pid, r in loop_rows.items():
            d = decisions[pid]
            if pid in scored_changed:
                nr = {
                    **r,
                    "off": float(scored_changed[pid]["off"]),
                    "item": float(scored_changed[pid]["item"]),
                    "answer": d["answer"],
                    "mode": d["mode"],
                    "watchdog_action": d["action_taken"],
                    "watchdog_trigger": d["trigger_type"],
                    "watchdog_edited": True,
                }
                flips_detail[pid] = {
                    "cat": r["cat"],
                    "trigger_type": d["trigger_type"],
                    "action_taken": d["action_taken"],
                    "loop_item": round(float(r["item"]), 4),
                    "branch_item": round(float(nr["item"]), 4),
                    "loop_off": round(float(r["off"]), 4),
                    "branch_off": round(float(nr["off"]), 4),
                    "delta_item": round(float(nr["item"]) - float(r["item"]), 4),
                }
            else:
                nr = {
                    **r,
                    "watchdog_action": d["action_taken"],
                    "watchdog_trigger": d["trigger_type"],
                    "watchdog_edited": False,
                }
            branch_rows[pid] = nr

        n = len(loop_rows)
        n_trig = sum(1 for d in decisions.values() if d["triggered"])
        n_prem = sum(1 for d in decisions.values() if d["trigger_type"] == "PREMISE")
        n_omis = sum(1 for d in decisions.values() if d["trigger_type"] == "OMISSION")
        loop_fa = _count_false_abstentions(loop_rows)
        branch_fa = _count_false_abstentions(branch_rows)
        induced_fa = sorted(set(branch_fa) - set(loop_fa))

        s_branch = DVL.summarize_beam_rows(branch_rows)
        doc = {
            "status": "complete",
            "scale": scale,
            "det_spine_version": DVL.DET_SPINE_VERSION,
            "wsig": wsig,
            "write_llm_usd": 0.0,
            "external_embeddings": 0,
            "n_probes": n,
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "loop_summary": s_loop,
            "branch_summary": s_branch,
            "branch_trigger_stats": {
                "n": n,
                "silent": n - n_trig,
                "triggered": n_trig,
                "premise_triggered": n_prem,
                "omission_triggered": n_omis,
                "total_edits": len(changed_pids),
                "silent_pct": round(100.0 * (n - n_trig) / max(1, n), 2),
                "triggered_pct": round(100.0 * n_trig / max(1, n), 2),
                "edited_pct": round(100.0 * len(changed_pids) / max(1, n), 2),
                "loop_false_abstention_count": len(loop_fa),
                "branch_false_abstention_count": len(branch_fa),
                "branch_induced_false_abstention_count": len(induced_fa),
                "branch_induced_false_abstentions": induced_fa,
            },
            "flips_detail": flips_detail,
            "spend_reconciliation": ledger.spend_summary(),
            "loop_rows": loop_rows,
            "branch_rows": branch_rows,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(
            f"[{phase_wd}] COMPLETE in {doc['elapsed_s']}s | "
            f"Loop={s_loop['per_item']:.2f}/{s_loop['official']:.2f} -> "
            f"+Branch={s_branch['per_item']:.2f}/{s_branch['official']:.2f} | "
            f"silent={doc['branch_trigger_stats']['silent_pct']:.1f}% induced_FA={len(induced_fa)} | "
            f"scale_settled=${ledger.settled():.4f}",
            flush=True,
        )
        return doc
    finally:
        for r in rts_loop.values():
            r.close()
        for r in rts_wd.values():
            r.close()


def run_dry_check() -> dict:
    assert UC.go_main_ok(), f"catslog-graph/main.go hash mismatch: {UC.go_main_sha()}"
    counts = {sc: len(_all_virgin_pids_for_scale(sc)) for sc in ("100k", "500k", "1m")}
    assert counts == {"100k": 200, "500k": 80, "1m": 200}, counts

    # Verify dry-mode ledger safety & WatchdogRuntime compatibility on 1 conversation
    dry_ledger = make_scale_ledger("500k", dry=True)
    blocked = False
    try:
        dry_ledger.reserve(DVL.make_glm_reader_body([{"role": "user", "content": "hi"}]))
    except UC.DryRunCall:
        blocked = True
    assert blocked, "DryRunCall must block dry ledger"

    c60 = json.loads((DVL.CACHE_DIR / "results" / "beam_det_dgraph_96k_500k.json").read_text(encoding="utf-8"))
    pid, sample_row = next(iter(c60["rows"].items()))
    conv = DVL.load_beam_convs("500k", [str(sample_row["cid"])])[0]
    dd = DVL.build_deterministic_dgraph(conv)
    with DVL.DeterministicDGraphRuntime(conv, dd) as lrt, WB.WatchdogRuntime(conv, dd) as wrt:
        assert lrt.l1_inline is True
        aud = WB.audit_watchdog_triggers(wrt, sample_row, enable_premise=True, enable_omission=True)
        assert aud["trigger"] in ("SILENT", "PREMISE", "OMISSION")

    print(
        f"[dry-check] PASS ($0.0000 spend): go_main_ok=True, virgin probe counts={counts} (sum=480), "
        f"DeterministicDGraphRuntime + WatchdogRuntime drop-in verified",
        flush=True,
    )
    return {"ok": True, "counts": counts}


def build_full_480_report() -> dict:
    """Aggregate all 480 virgin held-out probes (100K/500K/1M) + 200 BEAM-10M probes ($0 D_det)."""
    assert UC.go_main_ok(), f"catslog-graph/main.go hash mismatch: {UC.go_main_sha()}"

    all_pids = {sc: _all_virgin_pids_for_scale(sc) for sc in ("100k", "500k", "1m")}
    m0_by_scale = DVL.load_cached_anchor_rows(DVL.CACHED_M0_FILES, all_pids, has_l1_inline=False, has_pins=False)
    llm_loop_by_scale = DVL.load_cached_anchor_rows(
        DVL.CACHED_FULL_PULL_FILES, all_pids, has_l1_inline=True, has_pins=True
    )
    bw_ref = json.loads(BEAM_WD_SUMMARY_JSON.read_text(encoding="utf-8"))

    det_loop_by_scale: dict[str, dict[str, dict]] = {}
    det_branch_by_scale: dict[str, dict[str, dict]] = {}
    trig_by_scale: dict[str, dict] = {}
    spend_by_scale: dict[str, dict] = {}
    flips_by_scale: dict[str, dict] = {}

    for sc in ("100k", "500k", "1m"):
        p = CACHE_480_DIR / "results" / f"det_480_{sc}.json"
        assert p.exists(), f"Missing {p}; run `run-scale {sc} --live` first"
        doc = json.loads(p.read_text(encoding="utf-8"))
        assert doc.get("status") == "complete" and sorted(doc["loop_rows"].keys()) == sorted(all_pids[sc])
        det_loop_by_scale[sc] = doc["loop_rows"]
        det_branch_by_scale[sc] = doc["branch_rows"]
        trig_by_scale[sc] = doc["branch_trigger_stats"]
        spend_by_scale[sc] = doc["spend_reconciliation"]
        flips_by_scale[sc] = doc["flips_detail"]

    # Verify exact 60-probe slice parity against `beam_det_vs_llm_spine_summary.json` (85.13 / 81.40)
    slice60_pids = DVL.load_exact_60_probe_ids()
    slice60_pool = DVL.pool_beam_rows(
        {sc: {pid: det_loop_by_scale[sc][pid] for pid in slice60_pids[sc]} for sc in ("100k", "500k", "1m")}
    )
    s60 = DVL.summarize_beam_rows(slice60_pool)
    assert abs(s60["per_item"] - 85.13) < 0.02 and abs(s60["official"] - 81.40) < 0.02, f"60-probe drift: {s60}"

    m0_pooled = DVL.pool_beam_rows(m0_by_scale)
    det_loop_pooled = DVL.pool_beam_rows(det_loop_by_scale)
    det_branch_pooled = DVL.pool_beam_rows(det_branch_by_scale)
    llm_loop_pooled = DVL.pool_beam_rows(llm_loop_by_scale)

    tot_n = sum(trig_by_scale[sc]["n"] for sc in ("100k", "500k", "1m"))
    tot_silent = sum(trig_by_scale[sc]["silent"] for sc in ("100k", "500k", "1m"))
    tot_trig = sum(trig_by_scale[sc]["triggered"] for sc in ("100k", "500k", "1m"))
    tot_prem = sum(trig_by_scale[sc]["premise_triggered"] for sc in ("100k", "500k", "1m"))
    tot_omis = sum(trig_by_scale[sc]["omission_triggered"] for sc in ("100k", "500k", "1m"))
    tot_edits = sum(trig_by_scale[sc]["total_edits"] for sc in ("100k", "500k", "1m"))
    tot_induced_fa = sum(trig_by_scale[sc]["branch_induced_false_abstention_count"] for sc in ("100k", "500k", "1m"))

    b10_fts = json.loads(BEAM_10M_FTS5_JSON.read_text(encoding="utf-8"))

    llm_write_by_scale = {
        "100k": {
            "n_conversations": 10,
            "n_probes": 200,
            "write_calls": 188,
            "prompt_tokens": 1393432,
            "cached_tokens": 20992,
            "completion_tokens": 835662,
            "write_usd_total": 0.707326,
            "write_cost_per_conv_usd": 0.070733,
            "write_usd_per_probe_k20": 0.003537,
        },
        "500k": {
            "n_conversations": 4,
            "n_probes": 80,
            "write_calls": 171,
            "prompt_tokens": 1205329,
            "cached_tokens": 25600,
            "completion_tokens": 952845,
            "write_usd_total": 0.748743,
            "write_cost_per_conv_usd": 0.187186,
            "write_usd_per_probe_k20": 0.009359,
        },
        "1m": {
            "n_conversations": 10,
            "n_probes": 200,
            "write_calls": 745,
            "prompt_tokens": 5768065,
            "cached_tokens": 254720,
            "completion_tokens": 4169973,
            "write_usd_total": 3.32975,
            "write_cost_per_conv_usd": 0.332975,
            "write_usd_per_probe_k20": 0.016649,
        },
        "pooled_480": {
            "n_conversations": 24,
            "n_probes": 480,
            "write_calls": 1104,
            "prompt_tokens": 8366826,
            "cached_tokens": 301312,
            "completion_tokens": 5958480,
            "write_usd_total": 4.785819,
            "write_cost_per_conv_usd": 0.199409,
            "write_usd_per_probe_k20": 0.00997,
        },
    }

    by_scale_out: dict[str, dict] = {}
    for sc in ("100k", "500k", "1m"):
        sm0 = DVL.summarize_beam_rows(m0_by_scale[sc])
        sdl = DVL.summarize_beam_rows(det_loop_by_scale[sc])
        sdb = DVL.summarize_beam_rows(det_branch_by_scale[sc])
        sll = DVL.summarize_beam_rows(llm_loop_by_scale[sc])
        sc_w_conv = llm_write_by_scale[sc]["write_cost_per_conv_usd"]
        by_scale_out[sc] = {
            "n_probes": len(all_pids[sc]),
            "arms": {
                "m0_fts5_pull_glm": {"write_cost_per_conv_usd": 0.0, **sm0},
                "smash_det_loop_glm": {"write_cost_per_conv_usd": 0.0, **sdl},
                "smash_det_plus_branch_glm": {"write_cost_per_conv_usd": 0.0, **sdb},
                "ref_llm_diary_loop_glm": {"write_cost_per_conv_usd": sc_w_conv, **sll},
                "ref_llm_diary_plus_branch_glm": {
                    "write_cost_per_conv_usd": sc_w_conv,
                    "per_item": bw_ref["virgin_by_scale"][sc]["arms"]["smash_pull_plus_watchdog_glm"]["per_item"],
                    "official": bw_ref["virgin_by_scale"][sc]["arms"]["smash_pull_plus_watchdog_glm"]["official"],
                },
            },
            "branch_trigger_stats": trig_by_scale[sc],
            "flips_detail": flips_by_scale[sc],
            "paired_comparisons": {
                "det_loop_vs_m0_fts5": DVL.compare_beam_arms(det_loop_by_scale[sc], m0_by_scale[sc]),
                "det_plus_branch_vs_m0_fts5": DVL.compare_beam_arms(det_branch_by_scale[sc], m0_by_scale[sc]),
                "det_plus_branch_vs_det_loop": DVL.compare_beam_arms(det_branch_by_scale[sc], det_loop_by_scale[sc]),
                "det_loop_vs_llm_diary_loop": DVL.compare_beam_arms(det_loop_by_scale[sc], llm_loop_by_scale[sc]),
            },
        }

    sm0_pool = DVL.summarize_beam_rows(m0_pooled)
    sdl_pool = DVL.summarize_beam_rows(det_loop_pooled)
    sdb_pool = DVL.summarize_beam_rows(det_branch_pooled)
    sll_pool = DVL.summarize_beam_rows(llm_loop_pooled)

    # Deconfounded 4-tier scaling curve under the IDENTICAL $0 D_det + fixed 96 kB folding rule (680 probes total)
    unified_scaling_curve = {
        "100k_heldout_200": {
            "m0_fts5": [sm0_pool if False else by_scale_out["100k"]["arms"]["m0_fts5_pull_glm"]["per_item"], by_scale_out["100k"]["arms"]["m0_fts5_pull_glm"]["official"]],
            "det_loop": [by_scale_out["100k"]["arms"]["smash_det_loop_glm"]["per_item"], by_scale_out["100k"]["arms"]["smash_det_loop_glm"]["official"]],
            "det_branch": [by_scale_out["100k"]["arms"]["smash_det_plus_branch_glm"]["per_item"], by_scale_out["100k"]["arms"]["smash_det_plus_branch_glm"]["official"]],
            "net_gain_branch_vs_fts5_pp": [
                by_scale_out["100k"]["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]["delta_per_item_pp"],
                by_scale_out["100k"]["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]["delta_official_pp"],
            ],
            "cluster_ci95_per_item_pp": by_scale_out["100k"]["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]["paired_per_item"]["cluster_ci95_pp"],
            "l1_inline_pct": 100.0,
        },
        "500k_heldout_80": {
            "m0_fts5": [by_scale_out["500k"]["arms"]["m0_fts5_pull_glm"]["per_item"], by_scale_out["500k"]["arms"]["m0_fts5_pull_glm"]["official"]],
            "det_loop": [by_scale_out["500k"]["arms"]["smash_det_loop_glm"]["per_item"], by_scale_out["500k"]["arms"]["smash_det_loop_glm"]["official"]],
            "det_branch": [by_scale_out["500k"]["arms"]["smash_det_plus_branch_glm"]["per_item"], by_scale_out["500k"]["arms"]["smash_det_plus_branch_glm"]["official"]],
            "net_gain_branch_vs_fts5_pp": [
                by_scale_out["500k"]["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]["delta_per_item_pp"],
                by_scale_out["500k"]["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]["delta_official_pp"],
            ],
            "cluster_ci95_per_item_pp": by_scale_out["500k"]["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]["paired_per_item"]["cluster_ci95_pp"],
            "l1_inline_pct": 100.0,
        },
        "1m_heldout_200": {
            "m0_fts5": [by_scale_out["1m"]["arms"]["m0_fts5_pull_glm"]["per_item"], by_scale_out["1m"]["arms"]["m0_fts5_pull_glm"]["official"]],
            "det_loop": [by_scale_out["1m"]["arms"]["smash_det_loop_glm"]["per_item"], by_scale_out["1m"]["arms"]["smash_det_loop_glm"]["official"]],
            "det_branch": [by_scale_out["1m"]["arms"]["smash_det_plus_branch_glm"]["per_item"], by_scale_out["1m"]["arms"]["smash_det_plus_branch_glm"]["official"]],
            "net_gain_branch_vs_fts5_pp": [
                by_scale_out["1m"]["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]["delta_per_item_pp"],
                by_scale_out["1m"]["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]["delta_official_pp"],
            ],
            "cluster_ci95_per_item_pp": by_scale_out["1m"]["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]["paired_per_item"]["cluster_ci95_pp"],
            "l1_inline_pct": 100.0,
        },
        "10m_heldout_160": {
            "m0_fts5": [
                b10_fts["heldout_160"]["arms"]["m0_fts5_pull"]["per_item_mean"],
                b10_fts["heldout_160"]["arms"]["m0_fts5_pull"]["official_per_item_mean"],
            ],
            "det_loop": [
                b10_fts["heldout_160"]["arms"]["smash_det_pull"]["per_item_mean"],
                b10_fts["heldout_160"]["arms"]["smash_det_pull"]["official_per_item_mean"],
            ],
            "det_branch": [
                b10_fts["heldout_160"]["arms"]["smash_det_pull_plus_watchdog"]["per_item_mean"],
                b10_fts["heldout_160"]["arms"]["smash_det_pull_plus_watchdog"]["official_per_item_mean"],
            ],
            "net_gain_branch_vs_fts5_pp": [
                b10_fts["heldout_160"]["paired_comparisons"]["smash_det_pull_plus_watchdog_vs_m0_fts5_pull"]["delta_per_item_mean"],
                b10_fts["heldout_160"]["paired_comparisons"]["smash_det_pull_plus_watchdog_vs_m0_fts5_pull"]["delta_official_per_item_mean"],
            ],
            "cluster_ci95_per_item_pp": b10_fts["heldout_160"]["paired_comparisons"]["smash_det_pull_plus_watchdog_vs_m0_fts5_pull"]["paired_item"]["cluster_ci95"],
            "l1_inline_pct": 0.0,
        },
        "10m_full_200": {
            "m0_fts5": [
                b10_fts["full_200"]["arms"]["m0_fts5_pull"]["per_item_mean"],
                b10_fts["full_200"]["arms"]["m0_fts5_pull"]["official_per_item_mean"],
            ],
            "det_loop": [
                b10_fts["full_200"]["arms"]["smash_det_pull"]["per_item_mean"],
                b10_fts["full_200"]["arms"]["smash_det_pull"]["official_per_item_mean"],
            ],
            "det_branch": [
                b10_fts["full_200"]["arms"]["smash_det_pull_plus_watchdog"]["per_item_mean"],
                b10_fts["full_200"]["arms"]["smash_det_pull_plus_watchdog"]["official_per_item_mean"],
            ],
            "net_gain_branch_vs_fts5_pp": [
                b10_fts["full_200"]["paired_comparisons"]["smash_det_pull_plus_watchdog_vs_m0_fts5_pull"]["delta_per_item_mean"],
                b10_fts["full_200"]["paired_comparisons"]["smash_det_pull_plus_watchdog_vs_m0_fts5_pull"]["delta_official_per_item_mean"],
            ],
            "cluster_ci95_per_item_pp": b10_fts["full_200"]["paired_comparisons"]["smash_det_pull_plus_watchdog_vs_m0_fts5_pull"]["paired_item"]["cluster_ci95"],
            "l1_inline_pct": 0.0,
        },
    }

    total_new_settled = round(sum(spend_by_scale[sc]["settled_usd"] for sc in ("100k", "500k", "1m")), 4)

    summary = {
        "schema_version": "smash.beam_det_480_summary.v1",
        "experiment": "beam-480-full-zero-write-deterministic-dgraph",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_embeddings": True,
        "zero_scale_branches": True,
        "write_time_llm_calls": 0,
        "write_time_llm_usd": 0.0,
        "det_spine_version": DVL.DET_SPINE_VERSION,
        "t_fold_bytes": UP.L1_INLINE_BUDGET,
        "pin_budget_bytes": UP.PIN_BUDGET,
        "go_main_sha256": UC.go_main_sha(),
        "go_main_sha256_ok": UC.go_main_ok(),
        "slice60_repro_parity_verified": {
            "per_item": s60["per_item"],
            "official": s60["official"],
            "expected": [85.13, 81.40],
        },
        "virgin_480_pooled": {
            "n_probes": 480,
            "n_conversations": 24,
            "arms": {
                "m0_fts5_pull_glm": {"write_cost_per_conv_usd": 0.0, **sm0_pool},
                "smash_det_loop_glm": {"write_cost_per_conv_usd": 0.0, **sdl_pool},
                "smash_det_plus_branch_glm": {"write_cost_per_conv_usd": 0.0, **sdb_pool},
                "ref_llm_diary_loop_glm": {
                    "write_cost_per_conv_usd": llm_write_by_scale["pooled_480"]["write_cost_per_conv_usd"],
                    **sll_pool,
                },
                "ref_llm_diary_plus_branch_glm": {
                    "write_cost_per_conv_usd": llm_write_by_scale["pooled_480"]["write_cost_per_conv_usd"],
                    "per_item": bw_ref["virgin_480_pooled"]["arms"]["smash_pull_plus_watchdog_glm"]["per_item"],
                    "official": bw_ref["virgin_480_pooled"]["arms"]["smash_pull_plus_watchdog_glm"]["official"],
                },
            },
            "branch_trigger_stats": {
                "n": tot_n,
                "silent": tot_silent,
                "triggered": tot_trig,
                "premise_triggered": tot_prem,
                "omission_triggered": tot_omis,
                "total_edits": tot_edits,
                "silent_pct": round(100.0 * tot_silent / tot_n, 2),
                "triggered_pct": round(100.0 * tot_trig / tot_n, 2),
                "edited_pct": round(100.0 * tot_edits / tot_n, 2),
                "branch_induced_false_abstention_count": tot_induced_fa,
            },
            "paired_comparisons": {
                "det_loop_vs_m0_fts5": DVL.compare_beam_arms(det_loop_pooled, m0_pooled),
                "det_plus_branch_vs_m0_fts5": DVL.compare_beam_arms(det_branch_pooled, m0_pooled),
                "det_plus_branch_vs_det_loop": DVL.compare_beam_arms(det_branch_pooled, det_loop_pooled),
                "det_loop_vs_llm_diary_loop": DVL.compare_beam_arms(det_loop_pooled, llm_loop_pooled),
            },
        },
        "virgin_by_scale": by_scale_out,
        "deconfounded_100k_to_10m_scaling_curve": unified_scaling_curve,
        "per_item_grades_ref": {
            "path": "experiments/beam-unified/reports/per_item_grades.json",
            "splits": ["det_480_100k", "det_480_500k", "det_480_1m", "det_480_pooled"],
        },
        "spend_reconciliation": {
            "write_time_index_llm_usd": 0.0,
            "new_420_plus_branch_settled_usd": total_new_settled,
            "reused_60_slice_settled_usd": 0.6897,
            "by_scale": spend_by_scale,
            "llm_diary_write_spend_by_scale": llm_write_by_scale,
        },
    }

    SUMMARY_480_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_480_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    per_item_out = ROOT / "experiments/beam-unified/reports/per_item_grades.json"
    pig_doc = (
        json.loads(per_item_out.read_text(encoding="utf-8"))
        if per_item_out.exists()
        else {
            "schema_version": "smash.per_item_grades.v1",
            "suite": "beam-unified",
            "primary_metric": "per_item_and_official",
            "summary_report": "experiments/beam-unified/reports/beam_unified_summary.json",
            "splits": {},
        }
    )
    arm_keys = ["m0_fts5_pull_glm", "smash_det_loop_glm", "smash_det_plus_branch_glm", "ref_llm_diary_loop_glm"]

    def _clean_arm(a: dict) -> dict:
        return {
            "per_item": a["per_item"],
            "official": a["official"],
            "cats_per_item": a["cats_per_item"],
            "cats_official": a["cats_official"],
        }

    def _grade_entry(sc: str, pid: str) -> dict:
        return {
            "m0_fts5_pull_glm": {
                "per_item": round(float(m0_by_scale[sc][pid]["item"]), 6),
                "official": round(float(m0_by_scale[sc][pid]["off"]), 6),
            },
            "smash_det_loop_glm": {
                "per_item": round(float(det_loop_by_scale[sc][pid]["item"]), 6),
                "official": round(float(det_loop_by_scale[sc][pid]["off"]), 6),
            },
            "smash_det_plus_branch_glm": {
                "per_item": round(float(det_branch_by_scale[sc][pid]["item"]), 6),
                "official": round(float(det_branch_by_scale[sc][pid]["off"]), 6),
            },
            "ref_llm_diary_loop_glm": {
                "per_item": round(float(llm_loop_by_scale[sc][pid]["item"]), 6),
                "official": round(float(llm_loop_by_scale[sc][pid]["off"]), 6),
            },
        }

    pooled_items: list[dict] = []
    for sc in ("100k", "500k", "1m"):
        sc_items = []
        for pid in all_pids[sc]:
            cid_s = str(det_loop_by_scale[sc][pid]["cid"])
            cat_s = DVL.CAT_ABBR[det_loop_by_scale[sc][pid]["cat"]]
            g = _grade_entry(sc, pid)
            sc_items.append({"id": pid, "category": cat_s, "cid": cid_s, "grades": g})
            pooled_items.append({"id": f"{sc}:{pid}", "scale": sc, "category": cat_s, "cid": f"{sc}:c{cid_s}", "grades": g})
        pig_doc["splits"][f"det_480_{sc}"] = {
            "n_items": len(sc_items),
            "arms": {ak: _clean_arm(by_scale_out[sc]["arms"][ak]) for ak in arm_keys},
            "items": sc_items,
        }
    pig_doc["splits"]["det_480_pooled"] = {
        "n_items": len(pooled_items),
        "arms": {ak: _clean_arm(summary["virgin_480_pooled"]["arms"][ak]) for ak in arm_keys},
        "items": pooled_items,
    }
    pig_doc["description"] = (
        "Per-probe BEAM grades (official Kendall-tau / item score) across 100K, 500K, 1M, "
        "pooled 480 ($0 D_det primary and $0.20/conv D_llm control), 13-conv 500K pools, and 10M diagnostic pilot."
    )
    per_item_out.write_text(json.dumps(pig_doc, separators=(",", ":")) + "\n", encoding="utf-8")

    print(f"[report] Wrote {SUMMARY_480_OUT.relative_to(ROOT)} ({SUMMARY_480_OUT.stat().st_size:,} B)", flush=True)
    print(
        f"  Pooled 480 ($0 D_det): M0-FTS5={sm0_pool['per_item']:.2f}/{sm0_pool['official']:.2f} | "
        f"Loop={sdl_pool['per_item']:.2f}/{sdl_pool['official']:.2f} | "
        f"+Branch={sdb_pool['per_item']:.2f}/{sdb_pool['official']:.2f} "
        f"(vs D_llm $0.20/conv: {sll_pool['per_item']:.2f}/{sll_pool['official']:.2f})",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit("Usage: run_det_480_full.py <dry-check|run-scale <100k|500k|1m>|report> [--live]")
    live = "--live" in args
    pos = [a for a in args if a != "--live"]
    cmd = pos[0]

    if cmd == "dry-check":
        run_dry_check()
    elif cmd == "run-scale":
        if len(pos) < 2:
            raise SystemExit("Usage: run_det_480_full.py run-scale <100k|500k|1m> [--live]")
        run_full_scale(pos[1], live=live)
    elif cmd == "report":
        build_full_480_report()
    else:
        raise SystemExit(f"Unknown command: {cmd!r}")


if __name__ == "__main__":
    main()
