"""Benchmark runner, Dev-Gate validator, Virgin 480 evaluator, and Summary Report generator
for `experiments/beam-watchdog/`.

CLI usage (offline `$0` commands run with `LEDGER.dry = True`; live Magpie commands require `--live`):
  python3 -I experiments/beam-watchdog/run_watchdog.py audit-dev
  python3 -I experiments/beam-watchdog/run_watchdog.py dev-watchdog --live
  python3 -I experiments/beam-watchdog/run_watchdog.py virgin-watchdog --live
  python3 -I experiments/beam-watchdog/run_watchdog.py virgin-m0-fts5 all --live
  python3 -I experiments/beam-watchdog/run_watchdog.py report
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import statistics
import sys
import threading
import time
from pathlib import Path

try:
    from . import watchdog_branch as WB
    from . import watchdog_core as WC
except ImportError:  # pragma: no cover - direct CLI invocation
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    import importlib

    WC = importlib.import_module("experiments.beam-watchdog.watchdog_core")  # type: ignore[assignment]
    WB = importlib.import_module("experiments.beam-watchdog.watchdog_branch")  # type: ignore[assignment]

DEV_GATE_LOCK_FILE = WC.RES_DIR / "dev_gate_lock.json"
SUMMARY_JSON_FILE = WC.REPORT_DIR / "beam_watchdog_summary.json"


# --------------------------------------------------------------------------- Cached Dataset & Baseline Loaders ($0)
def _pool_rows_by_scale(by_scale: dict[str, dict[str, dict]]) -> dict[str, dict]:
    pooled: dict[str, dict] = {}
    for scale in ("100k", "500k", "1m"):
        for pid, r in by_scale.get(scale, {}).items():
            pooled[f"{scale}:{pid}"] = {
                **r,
                "scale": scale,
                "orig_probe_id": pid,
                "off": float(r["off"]),
                "item": float(r["item"]),
                "cluster_id": f"{scale}:c{r['cid']}",
            }
    return pooled


def load_cached_virgin_r50_and_hist() -> dict:
    r50_by_scale: dict[str, dict[str, dict]] = {}
    hist_by_scale: dict[str, dict[str, dict]] = {}
    for scale in ("100k", "500k", "1m"):
        d50 = json.loads(WC.VIRGIN_R50_PULL_FILES[scale].read_text(encoding="utf-8"))
        assert d50.get("status") == "complete", f"R50 {scale} not complete"
        b50 = json.loads(WC.VIRGIN_HIST_BASE_FILES[scale].read_text(encoding="utf-8"))["rows"]
        r50_by_scale[scale] = {
            pid: {**r, "off": float(r["off"]), "item": float(r["item"]), "cluster_id": f"{scale}:c{r['cid']}"}
            for pid, r in d50["rows"].items()
        }
        hist_by_scale[scale] = {
            pid: {**r, "off": float(r["off"]), "item": float(r["item"]), "cluster_id": f"{scale}:c{r['cid']}"}
            for pid, r in b50.items()
        }
    return {
        "r50_by_scale": r50_by_scale,
        "hist_by_scale": hist_by_scale,
        "r50_pooled": _pool_rows_by_scale(r50_by_scale),
        "hist_pooled": _pool_rows_by_scale(hist_by_scale),
    }


def load_cached_dev_pull() -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for scale in ("100k", "500k", "1m"):
        d = json.loads(WC.DEV_CACHED_PULL_FILES[scale].read_text(encoding="utf-8"))
        out[scale] = {
            pid: {**r, "off": float(r["off"]), "item": float(r["item"]), "cluster_id": f"{scale}:c{r['cid']}"}
            for pid, r in d["rows"].items()
        }
    return out


def build_watchdog_runtimes(scale: str, cids: list[str] | tuple[str, ...]) -> tuple[list[dict], list[dict], dict[str, WB.WatchdogRuntime]]:
    convs = WC.load_convs(scale, cids)
    probes = WC.extract_probes(convs)
    rts: dict[str, WB.WatchdogRuntime] = {}
    for c in convs:
        cid = str(c["conversation_id"])
        diary = WC.load_diary(scale, cid)
        rts[cid] = WB.WatchdogRuntime(c, diary)
    return convs, probes, rts


def build_m0_runtimes(scale: str, cids: list[str] | tuple[str, ...]) -> tuple[list[dict], list[dict], dict[str, WB.M0FTS5Runtime]]:
    convs = WC.load_convs(scale, cids)
    probes = WC.extract_probes(convs)
    rts = {str(c["conversation_id"]): WB.M0FTS5Runtime(c) for c in convs}
    return convs, probes, rts


# --------------------------------------------------------------------------- $0 Offline Dev Trigger Audit
def audit_dev_trigger_rates() -> dict:
    dev_rows = load_cached_dev_pull()
    by_scale: dict[str, dict] = {}
    tot_n = tot_silent = tot_prem = tot_omis = 0
    missed_abs_tot = missed_abs_flagged = 0

    for scale in ("100k", "500k", "1m"):
        rows = dev_rows[scale]
        cids = WC.DEV_SPLITS[scale]
        _, _, rts = build_watchdog_runtimes(scale, cids)
        try:
            s_cnt = p_cnt = o_cnt = 0
            m_tot = m_flg = 0
            flagged_pids = []
            for pid, r in sorted(rows.items()):
                aud = WB.audit_watchdog_triggers(rts[str(r["cid"])], r, enable_premise=True, enable_omission=True)
                trig = aud["trigger"]
                if trig == "SILENT":
                    s_cnt += 1
                elif trig == "PREMISE":
                    p_cnt += 1
                    flagged_pids.append((pid, "PREMISE", aud["reasons"]))
                else:
                    o_cnt += 1
                    flagged_pids.append((pid, "OMISSION", aud["reasons"]))
                if r["cat"] == "abstention" and r.get("mode") == "direct" and float(r["item"]) < 1.0:
                    m_tot += 1
                    if trig == "PREMISE":
                        m_flg += 1
            n = len(rows)
            by_scale[scale] = {
                "n": n,
                "silent": s_cnt,
                "premise": p_cnt,
                "omission": o_cnt,
                "silent_pct": round(100.0 * s_cnt / n, 2),
                "triggered_pct": round(100.0 * (p_cnt + o_cnt) / n, 2),
                "missed_direct_abs_flagged": f"{m_flg}/{m_tot}",
                "flagged": flagged_pids,
            }
            tot_n += n
            tot_silent += s_cnt
            tot_prem += p_cnt
            tot_omis += o_cnt
            missed_abs_tot += m_tot
            missed_abs_flagged += m_flg
        finally:
            for rt in rts.values():
                rt.close()

    return {
        "total_probes": tot_n,
        "silent": tot_silent,
        "premise": tot_prem,
        "omission": tot_omis,
        "silent_pct": round(100.0 * tot_silent / max(1, tot_n), 2),
        "triggered_pct": round(100.0 * (tot_prem + tot_omis) / max(1, tot_n), 2),
        "missed_direct_abs_flagged": missed_abs_flagged,
        "missed_direct_abs_total": missed_abs_tot,
        "by_scale": by_scale,
    }


# --------------------------------------------------------------------------- Watchdog Split Executor
def _execute_watchdog_on_split(
    tag_prefix: str,
    scale: str,
    cids: tuple[str, ...],
    pull_rows: dict[str, dict],
    enable_premise: bool = True,
    enable_omission: bool = True,
) -> dict:
    assert WC.go_main_ok(), f"main.go hash mismatch: {WC.go_main_sha()}"
    phase = f"{tag_prefix}_{scale}"
    WC.LEDGER.phase = phase
    wsig = WB.watchdog_sig(enable_premise=enable_premise, enable_omission=enable_omission)
    call_dir = WC.RUN_DIR / "calls" / f"watchdog_{wsig}" / tag_prefix / scale

    convs, probes, rts = build_watchdog_runtimes(scale, cids)
    probes_by_id = {p["probe_id"]: p for p in probes}
    decisions: dict[str, dict] = {}
    errors: dict[str, str] = {}
    stop = threading.Event()

    def one(pid: str) -> None:
        if stop.is_set():
            errors[pid] = "skipped_after_stop"
            return
        r = pull_rows[pid]
        rt = rts[str(r["cid"])]
        step_idx = [0]

        def model_call(msgs: list[dict], validator) -> dict:
            step_idx[0] += 1
            cpath = call_dir / f"{pid}_w{step_idx[0]}.json"
            return WC.glm_call(cpath, msgs, effort="max", json_object=True, validator=validator, max_tokens=8192)

        try:
            decisions[pid] = WB.run_watchdog_on_probe(
                rt,
                r,
                model_call=model_call,
                enable_premise=enable_premise,
                enable_omission=enable_omission,
            )
        except (WC.BudgetStop, WC.DryRunCall) as e:
            errors[pid] = f"{type(e).__name__}: {e}"
            stop.set()
        except Exception as e:  # noqa: BLE001
            errors[pid] = repr(e)[:300]

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=WC.WORKERS) as ex:
            list(ex.map(one, sorted(pull_rows.keys())))

        for pid, err in errors.items():
            if err.startswith("DryRunCall:"):
                raise WC.DryRunCall(err)
            if err.startswith("BudgetStop:"):
                raise WC.BudgetStop(err)
        if errors:
            raise RuntimeError(f"Watchdog errors on {phase}: {dict(list(errors.items())[:5])}")

        # Score ONLY probes whose answer changed; copy cached Pull scores verbatim for all unchanged probes
        changed_pids = sorted(pid for pid, d in decisions.items() if d["edited"])
        scored_changed: dict[str, dict] = {}
        if changed_pids:
            WC.LEDGER.phase = f"{phase}_judge"
            changed_probes = [probes_by_id[pid] for pid in changed_pids]
            changed_answers = {pid: decisions[pid]["answer"] for pid in changed_pids}
            scored_changed = WC.score_probes(scale, convs, changed_probes, changed_answers)

        wd_rows: dict[str, dict] = {}
        premise_only_rows: dict[str, dict] = {}
        omission_only_rows: dict[str, dict] = {}
        for pid, r in pull_rows.items():
            d = decisions[pid]
            if pid in scored_changed:
                new_row = {
                    **r,
                    "off": float(scored_changed[pid]["off"]),
                    "item": float(scored_changed[pid]["item"]),
                    "answer": d["answer"],
                    "mode": d["mode"],
                    "watchdog_action": d["action_taken"],
                    "watchdog_trigger": d["trigger_type"],
                    "watchdog_edited": True,
                }
            else:
                new_row = {
                    **r,
                    "watchdog_action": d["action_taken"],
                    "watchdog_trigger": d["trigger_type"],
                    "watchdog_edited": False,
                }
            wd_rows[pid] = new_row
            premise_only_rows[pid] = new_row if d["trigger_type"] == "PREMISE" else {**r, "watchdog_edited": False}
            omission_only_rows[pid] = new_row if d["trigger_type"] == "OMISSION" else {**r, "watchdog_edited": False}

        n = len(pull_rows)
        n_trig = sum(1 for d in decisions.values() if d["triggered"])
        n_prem = sum(1 for d in decisions.values() if d["trigger_type"] == "PREMISE")
        n_omis = sum(1 for d in decisions.values() if d["trigger_type"] == "OMISSION")
        n_veto = sum(1 for d in decisions.values() if d["action_taken"] == "VETO_ABSTAIN")
        n_rev = sum(1 for d in decisions.values() if d["action_taken"] == "REVISED_DELTA")

        flips_detail = {}
        for pid in changed_pids:
            flips_detail[pid] = {
                "cat": pull_rows[pid]["cat"],
                "trigger_type": decisions[pid]["trigger_type"],
                "action_taken": decisions[pid]["action_taken"],
                "pull_item": round(float(pull_rows[pid]["item"]), 4),
                "wd_item": round(float(wd_rows[pid]["item"]), 4),
                "pull_off": round(float(pull_rows[pid]["off"]), 4),
                "wd_off": round(float(wd_rows[pid]["off"]), 4),
                "delta_item": round(float(wd_rows[pid]["item"]) - float(pull_rows[pid]["item"]), 4),
                "delta_card": decisions[pid].get("delta_card"),
                "watchdog_reason": decisions[pid].get("watchdog_reason"),
            }

        out = {
            "status": "complete",
            "phase": phase,
            "scale": scale,
            "cids": list(cids),
            "wsig": wsig,
            "enable_premise": enable_premise,
            "enable_omission": enable_omission,
            "n_probes": n,
            "trigger_stats": {
                "n": n,
                "silent": n - n_trig,
                "triggered": n_trig,
                "premise_triggered": n_prem,
                "omission_triggered": n_omis,
                "veto_abstain_edits": n_veto,
                "revised_delta_edits": n_rev,
                "total_edits": len(changed_pids),
                "silent_pct": round(100.0 * (n - n_trig) / max(1, n), 2),
                "triggered_pct": round(100.0 * n_trig / max(1, n), 2),
                "edited_pct": round(100.0 * len(changed_pids) / max(1, n), 2),
            },
            "flips_detail": flips_detail,
            "decisions": decisions,
            "rows": wd_rows,
            "premise_only_rows": premise_only_rows,
            "omission_only_rows": omission_only_rows,
            "spend_usd": round(WC.LEDGER.settled(prefix=phase), 4),
        }
        WC.RES_DIR.mkdir(parents=True, exist_ok=True)
        (WC.RES_DIR / f"{phase}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out
    finally:
        for rt in rts.values():
            rt.close()


# --------------------------------------------------------------------------- Dev Gate Validation (260 Dev Probes)
def evaluate_dev_watchdog(live: bool = False) -> dict:
    """Validate Watchdog on cached R43 (100K/500K dev) + R48 (1M dev) = 260 dev probes BEFORE Virgin 480."""
    if not live:
        raise WC.DryRunCall("evaluate_dev_watchdog blocked: pass live=True (--live) to enable paid API calls")
    prev_dry = WC.LEDGER.dry
    WC.LEDGER.dry = False
    try:
        dev_pull = load_cached_dev_pull()
        split_res: dict[str, dict] = {}
        wd_both_by_scale: dict[str, dict] = {}
        wd_prem_by_scale: dict[str, dict] = {}
        wd_omis_by_scale: dict[str, dict] = {}

        for scale in ("100k", "500k", "1m"):
            res = _execute_watchdog_on_split(
                "dev_wd",
                scale,
                WC.DEV_SPLITS[scale],
                dev_pull[scale],
                enable_premise=True,
                enable_omission=True,
            )
            split_res[scale] = res
            wd_both_by_scale[scale] = res["rows"]
            wd_prem_by_scale[scale] = res["premise_only_rows"]
            wd_omis_by_scale[scale] = res["omission_only_rows"]

        pull_pooled = _pool_rows_by_scale(dev_pull)
        both_pooled = _pool_rows_by_scale(wd_both_by_scale)
        prem_pooled = _pool_rows_by_scale(wd_prem_by_scale)
        omis_pooled = _pool_rows_by_scale(wd_omis_by_scale)

        comp_both = WC.compare_arms(both_pooled, pull_pooled)
        comp_prem = WC.compare_arms(prem_pooled, pull_pooled)
        comp_omis = WC.compare_arms(omis_pooled, pull_pooled)

        # Trigger (b) Omission Dev Gate: keep enabled ONLY if net >= 0 on BOTH metrics AND 0 regressions (losses == 0)
        omis_regressions = comp_omis["paired_per_item"]["losses"] + comp_omis["paired_official"]["losses"]
        keep_omission = (
            comp_omis["delta_per_item"] >= 0.0
            and comp_omis["delta_official"] >= 0.0
            and omis_regressions == 0
        )

        selected_pooled = both_pooled if keep_omission else prem_pooled
        selected_comp = comp_both if keep_omission else comp_prem

        # Check Watchdog-induced and overall false-abstention rate on non-ABS dev probes (Hard Gate <= 1.0%)
        non_abs_pids = [pid for pid, r in selected_pooled.items() if r["cat"] != "abstention"]
        pull_false_abs = {
            pid for pid in non_abs_pids if WC.is_abstain(pull_pooled[pid].get("answer"), pull_pooled[pid].get("mode"))
        }
        sel_false_abs = {
            pid
            for pid in non_abs_pids
            if WC.is_abstain(selected_pooled[pid].get("answer"), selected_pooled[pid].get("mode"))
        }
        wd_induced_false_abs = sorted(sel_false_abs - pull_false_abs)
        wd_induced_false_abs_rate = round(100.0 * len(wd_induced_false_abs) / max(1, len(non_abs_pids)), 2)
        total_false_abs_rate = round(100.0 * len(sel_false_abs) / max(1, len(non_abs_pids)), 2)

        # Notice: R43 500K dev reader ALREADY had 2 pre-existing false abstentions (`c1_if_1`, `c2_tr_0`) out of 234 (0.85%)
        # before Watchdog ran! Both induced rate AND total rate must be <= 1.0%!
        hard_gate_pass = (
            wd_induced_false_abs_rate <= 1.0
            and total_false_abs_rate <= 1.0
            and selected_comp["delta_per_item"] > 0.0
            and selected_comp["delta_official"] > 0.0
        )

        tot_n = sum(split_res[s]["trigger_stats"]["n"] for s in ("100k", "500k", "1m"))
        tot_prem_t = sum(split_res[s]["trigger_stats"]["premise_triggered"] for s in ("100k", "500k", "1m"))
        tot_omis_t = sum(split_res[s]["trigger_stats"]["omission_triggered"] for s in ("100k", "500k", "1m"))
        eff_trig = (tot_prem_t + tot_omis_t) if keep_omission else tot_prem_t

        lock_doc = {
            "status": "complete",
            "hard_dev_gate_pass": hard_gate_pass,
            "locked_enable_premise": True,
            "locked_enable_omission": keep_omission,
            "n_dev_probes": tot_n,
            "n_non_abs_dev_probes": len(non_abs_pids),
            "watchdog_induced_false_abstentions": wd_induced_false_abs,
            "watchdog_induced_false_abstention_rate_pct": wd_induced_false_abs_rate,
            "total_false_abstentions": sorted(sel_false_abs),
            "total_false_abstention_rate_pct": total_false_abs_rate,
            "effective_trigger_stats": {
                "n": tot_n,
                "silent": tot_n - eff_trig,
                "triggered": eff_trig,
                "silent_pct": round(100.0 * (tot_n - eff_trig) / max(1, tot_n), 2),
                "triggered_pct": round(100.0 * eff_trig / max(1, tot_n), 2),
                "premise_triggered": tot_prem_t,
                "omission_triggered": tot_omis_t if keep_omission else 0,
            },
            "selected_vs_dev_pull": selected_comp,
            "premise_only_vs_dev_pull": comp_prem,
            "omission_only_vs_dev_pull": {
                "delta_per_item": comp_omis["delta_per_item"],
                "delta_official": comp_omis["delta_official"],
                "wins_per_item": comp_omis["paired_per_item"]["wins"],
                "losses_per_item": comp_omis["paired_per_item"]["losses"],
                "keep_omission_decision": keep_omission,
            },
            "by_scale": {
                s: {
                    "trigger_stats": split_res[s]["trigger_stats"],
                    "flips_detail": split_res[s]["flips_detail"],
                    "vs_pull": WC.compare_arms(
                        split_res[s]["rows"] if keep_omission else split_res[s]["premise_only_rows"],
                        dev_pull[s],
                    ),
                }
                for s in ("100k", "500k", "1m")
            },
            "spend_dev_usd": round(WC.LEDGER.settled(prefix="dev_wd"), 4),
            "go_main_sha256": WC.go_main_sha(),
        }
        DEV_GATE_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        DEV_GATE_LOCK_FILE.write_text(json.dumps(lock_doc, indent=1), encoding="utf-8")
        return lock_doc
    finally:
        WC.LEDGER.dry = prev_dry


# --------------------------------------------------------------------------- Locked Virgin 480 Watchdog Evaluation
def run_virgin_watchdog(live: bool = False, require_dev_gate_file: Path = DEV_GATE_LOCK_FILE) -> dict:
    if not require_dev_gate_file.exists():
        raise RuntimeError(f"Refusing Virgin 480 Watchdog before Dev Gate lock exists: {require_dev_gate_file}")
    gate = json.loads(require_dev_gate_file.read_text(encoding="utf-8"))
    if not gate.get("hard_dev_gate_pass"):
        raise RuntimeError(f"Refusing Virgin 480 Watchdog: Hard Dev Gate failed: {gate}")

    enable_premise = bool(gate["locked_enable_premise"])
    enable_omission = bool(gate["locked_enable_omission"])
    if not live:
        raise WC.DryRunCall("run_virgin_watchdog blocked: pass live=True (--live) to enable paid API calls")

    prev_dry = WC.LEDGER.dry
    WC.LEDGER.dry = False
    try:
        virgin = load_cached_virgin_r50_and_hist()
        out_by_scale: dict[str, dict] = {}
        for scale in ("100k", "500k", "1m"):
            f_cached = WC.RES_DIR / f"virgin_wd_{scale}.json"
            if f_cached.exists():
                existing = json.loads(f_cached.read_text(encoding="utf-8"))
                if (
                    existing.get("status") == "complete"
                    and existing.get("enable_premise") == enable_premise
                    and existing.get("enable_omission") == enable_omission
                ):
                    out_by_scale[scale] = existing
                    continue
            out_by_scale[scale] = _execute_watchdog_on_split(
                "virgin_wd",
                scale,
                WC.VIRGIN_SPLITS[scale],
                virgin["r50_by_scale"][scale],
                enable_premise=enable_premise,
                enable_omission=enable_omission,
            )
        return out_by_scale
    finally:
        WC.LEDGER.dry = prev_dry


# --------------------------------------------------------------------------- Gap 1: Virgin 480 Same-Backbone $0-Write M0-FTS5 Pull
def run_virgin_m0_fts5_split(scale: str, live: bool = False, workers: int = WC.WORKERS) -> dict:
    assert scale in ("100k", "500k", "1m"), scale
    assert WC.go_main_ok(), f"main.go hash mismatch: {WC.go_main_sha()}"
    if not live:
        raise WC.DryRunCall("run_virgin_m0_fts5_split blocked: pass live=True (--live) to enable paid API calls")
    out_file = WC.RES_DIR / f"m0_fts5_{scale}.json"
    cids = list(WC.VIRGIN_SPLITS[scale])
    sig = WB.m0_fts5_sig()
    if out_file.exists():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        if existing.get("status") == "complete" and existing.get("cids") == cids and existing.get("sig") == sig:
            return existing

    prev_dry = WC.LEDGER.dry
    if live:
        WC.LEDGER.dry = False
    phase = f"m0_{scale}"
    WC.LEDGER.phase = phase
    call_dir = WC.RUN_DIR / "calls" / f"main_m0_fts5_{sig}" / scale

    convs, probes, rts = build_m0_runtimes(scale, cids)
    answers: dict[str, str] = {}
    teles: dict[str, dict] = {}
    errors: dict[str, str] = {}
    stop = threading.Event()

    def one(p: dict) -> None:
        pid = p["probe_id"]
        if stop.is_set():
            errors.setdefault(pid, "skipped_after_stop")
            return
        rt = rts[p["conv_id"]]

        def model_call(step: int, msgs: list[dict], validator) -> dict:
            suffix = "forced" if step > WB.MAX_TOOL_ROUNDS_M0 else f"s{step}"
            return WC.glm_call(
                call_dir / f"{pid}_{suffix}.json",
                msgs,
                effort="max",
                json_object=True,
                validator=validator,
                max_tokens=16384,
            )

        try:
            answers[pid], teles[pid] = WB.answer_m0_fts5(rt, p, model_call=model_call)
        except (WC.BudgetStop, WC.DryRunCall) as e:
            errors[pid] = f"{type(e).__name__}: {e}"
            stop.set()
        except Exception as e:  # noqa: BLE001
            errors[pid] = repr(e)[:300]

    try:
        t0 = time.monotonic()
        # 1 warm-up probe per conversation in parallel to prime [SYSTEM_M0_FTS5, manifest] KV cache
        first_by_cid: dict[str, dict] = {}
        for p in probes:
            first_by_cid.setdefault(p["conv_id"], p)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(first_by_cid))) as ex:
            list(ex.map(one, first_by_cid.values()))
        warm_ids = {p["probe_id"] for p in first_by_cid.values()}
        rest = [p for p in probes if p["probe_id"] not in warm_ids]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, rest))

        for err in errors.values():
            if err.startswith("DryRunCall:"):
                raise WC.DryRunCall(err)

        out: dict = {
            "variant": "M0_FTS5",
            "scale": scale,
            "phase": phase,
            "cids": cids,
            "sig": sig,
            "system_sha256": WC.sha256_hex(WB.SYSTEM_M0_FTS5),
            "n_probes": len(probes),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "errors": errors,
            "go_main_sha256": WC.go_main_sha(),
        }
        if errors:
            out["status"] = "incomplete"
            out["n_completed"] = len(answers)
        else:
            WC.LEDGER.phase = f"{phase}_judge"
            scored = WC.score_probes(scale, convs, probes, answers)
            gold = WC.gold_turns_for_convs(convs, {cid: rt.m0 for cid, rt in rts.items()})
            q_by_pid = {p["probe_id"]: p["question"] for p in probes}
            rows = {}
            for pid, sr in scored.items():
                rows[pid] = {
                    **sr,
                    **teles[pid],
                    "answer": answers[pid],
                    "gold": gold.get(pid, []),
                    "question": q_by_pid[pid],
                    "cluster_id": f"{scale}:c{sr['cid']}",
                }
            out["status"] = "complete"
            out["rows"] = rows
        out["spend_phase_usd"] = round(WC.LEDGER.settled(prefix=phase), 4)
        out["spend_total_usd"] = round(WC.LEDGER.settled(), 4)
        WC.RES_DIR.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out
    finally:
        for rt in rts.values():
            rt.close()
        WC.LEDGER.dry = prev_dry


# --------------------------------------------------------------------------- Final Summary & Bootstrap CI Builder ($0)
def _reader_telemetry(rows: dict[str, dict]) -> dict:
    pt = sum(int(r.get("prompt_tokens") or 0) for r in rows.values())
    ct = sum(int(r.get("cached_tokens") or 0) for r in rows.values())
    comp = sum(int(r.get("completion_tokens") or 0) for r in rows.values())
    tools = collections.Counter(t for r in rows.values() for t in (r.get("tools") or []))
    modes = collections.Counter(r.get("mode") for r in rows.values())
    return {
        "n_probes": len(rows),
        "prefix_cache_pct": round(100.0 * ct / max(1, pt), 1),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "completion_tokens": comp,
        "reader_usd": round(sum(float(r.get("usd") or 0.0) for r in rows.values()), 4),
        "steps_mean": round(statistics.mean(int(r.get("steps") or 1) for r in rows.values()), 2),
        "forced_finals": sum(1 for r in rows.values() if r.get("forced_final")),
        "tools": dict(tools),
        "modes": dict(modes),
    }


def build_summary_report() -> dict:
    assert WC.go_main_ok(), f"main.go hash mismatch: {WC.go_main_sha()}"
    virgin = load_cached_virgin_r50_and_hist()
    dev_lock = json.loads(DEV_GATE_LOCK_FILE.read_text(encoding="utf-8"))

    m0_by_scale: dict[str, dict[str, dict]] = {}
    m0_tele_by_scale: dict[str, dict] = {}
    wd_by_scale: dict[str, dict[str, dict]] = {}
    wd_stats_by_scale: dict[str, dict] = {}
    wd_flips_by_scale: dict[str, dict] = {}

    for scale in ("100k", "500k", "1m"):
        m0_doc = json.loads((WC.RES_DIR / f"m0_fts5_{scale}.json").read_text(encoding="utf-8"))
        assert m0_doc.get("status") == "complete", f"m0_fts5_{scale} incomplete"
        m0_by_scale[scale] = {
            pid: {**r, "off": float(r["off"]), "item": float(r["item"]), "cluster_id": f"{scale}:c{r['cid']}"}
            for pid, r in m0_doc["rows"].items()
        }
        m0_tele_by_scale[scale] = _reader_telemetry(m0_by_scale[scale])

        wd_doc = json.loads((WC.RES_DIR / f"virgin_wd_{scale}.json").read_text(encoding="utf-8"))
        assert wd_doc.get("status") == "complete", f"virgin_wd_{scale} incomplete"
        wd_by_scale[scale] = {
            pid: {**r, "off": float(r["off"]), "item": float(r["item"]), "cluster_id": f"{scale}:c{r['cid']}"}
            for pid, r in wd_doc["rows"].items()
        }
        wd_stats_by_scale[scale] = wd_doc["trigger_stats"]
        wd_flips_by_scale[scale] = wd_doc["flips_detail"]

    m0_pooled = _pool_rows_by_scale(m0_by_scale)
    r50_pooled = virgin["r50_pooled"]
    wd_pooled = _pool_rows_by_scale(wd_by_scale)
    hist_pooled = virgin["hist_pooled"]

    tot_n = sum(wd_stats_by_scale[s]["n"] for s in ("100k", "500k", "1m"))
    tot_trig = sum(wd_stats_by_scale[s]["triggered"] for s in ("100k", "500k", "1m"))
    tot_prem = sum(wd_stats_by_scale[s]["premise_triggered"] for s in ("100k", "500k", "1m"))
    tot_omis = sum(wd_stats_by_scale[s]["omission_triggered"] for s in ("100k", "500k", "1m"))
    tot_veto = sum(wd_stats_by_scale[s]["veto_abstain_edits"] for s in ("100k", "500k", "1m"))
    tot_rev = sum(wd_stats_by_scale[s]["revised_delta_edits"] for s in ("100k", "500k", "1m"))
    tot_edit = sum(wd_stats_by_scale[s]["total_edits"] for s in ("100k", "500k", "1m"))

    pooled_trigger_stats = {
        "n": tot_n,
        "silent": tot_n - tot_trig,
        "triggered": tot_trig,
        "premise_triggered": tot_prem,
        "omission_triggered": tot_omis,
        "veto_abstain_edits": tot_veto,
        "revised_delta_edits": tot_rev,
        "total_edits": tot_edit,
        "silent_pct": round(100.0 * (tot_n - tot_trig) / max(1, tot_n), 2),
        "triggered_pct": round(100.0 * tot_trig / max(1, tot_n), 2),
        "edited_pct": round(100.0 * tot_edit / max(1, tot_n), 2),
    }

    def bundle_comparisons(
        hist_r: dict[str, dict],
        m0_r: dict[str, dict],
        pull_r: dict[str, dict],
        wd_r: dict[str, dict],
    ) -> dict:
        return {
            "arms": {
                "hist_deepseek_push": WC.summarize_rows(hist_r),
                "m0_fts5_pull_glm": WC.summarize_rows(m0_r),
                "smash_pull_glm": WC.summarize_rows(pull_r),
                "smash_pull_plus_watchdog_glm": WC.summarize_rows(wd_r),
            },
            "comparisons": {
                "1_smash_pull_vs_m0_fts5_pull": WC.compare_arms(pull_r, m0_r, B=10_000, seed=0),
                "2_smash_pull_plus_watchdog_vs_smash_pull": WC.compare_arms(wd_r, pull_r, B=10_000, seed=0),
                "3a_smash_pull_plus_watchdog_vs_m0_fts5_pull": WC.compare_arms(wd_r, m0_r, B=10_000, seed=0),
                "3b_smash_pull_plus_watchdog_vs_hist_deepseek_push": WC.compare_arms(wd_r, hist_r, B=10_000, seed=0),
                "4_smash_pull_vs_hist_deepseek_push": WC.compare_arms(pull_r, hist_r, B=10_000, seed=0),
            },
        }

    splits_summary = {
        scale: {
            **bundle_comparisons(
                virgin["hist_by_scale"][scale],
                m0_by_scale[scale],
                virgin["r50_by_scale"][scale],
                wd_by_scale[scale],
            ),
            "m0_fts5_telemetry": m0_tele_by_scale[scale],
            "watchdog_trigger_stats": wd_stats_by_scale[scale],
            "watchdog_flips_detail": wd_flips_by_scale[scale],
        }
        for scale in ("100k", "500k", "1m")
    }

    # Also compute equal-scale-weight 3-scale bootstrap CIs alongside probe-weighted 480-probe pooled CIs
    eq_scale_bootstrap = {
        "smash_pull_vs_m0_fts5_pull": {
            m: WC.paired_bootstrap(
                [(virgin["r50_by_scale"][s], m0_by_scale[s]) for s in ("100k", "500k", "1m")],
                m,
                B=10_000,
                seed=0,
            )
            for m in ("item", "off")
        },
        "smash_pull_plus_watchdog_vs_smash_pull": {
            m: WC.paired_bootstrap(
                [(wd_by_scale[s], virgin["r50_by_scale"][s]) for s in ("100k", "500k", "1m")],
                m,
                B=10_000,
                seed=0,
            )
            for m in ("item", "off")
        },
        "smash_pull_plus_watchdog_vs_m0_fts5_pull": {
            m: WC.paired_bootstrap(
                [(wd_by_scale[s], m0_by_scale[s]) for s in ("100k", "500k", "1m")],
                m,
                B=10_000,
                seed=0,
            )
            for m in ("item", "off")
        },
        "smash_pull_plus_watchdog_vs_hist_deepseek_push": {
            m: WC.paired_bootstrap(
                [(wd_by_scale[s], virgin["hist_by_scale"][s]) for s in ("100k", "500k", "1m")],
                m,
                B=10_000,
                seed=0,
            )
            for m in ("item", "off")
        },
    }

    summary = {
        "experiment": "beam-watchdog",
        "models": {
            "reader_and_watchdog": WC.GLM,
            "reader_effort": "max",
            "official_beam_judge": WC.DS,
            "gateway": WC.MAGPIE_URL,
        },
        "signatures": {
            "m0_fts5_sig": WB.m0_fts5_sig(),
            "m0_fts5_system_sha256": WC.sha256_hex(WB.SYSTEM_M0_FTS5),
            "watchdog_sig": WB.watchdog_sig(
                enable_premise=bool(dev_lock["locked_enable_premise"]),
                enable_omission=bool(dev_lock["locked_enable_omission"]),
            ),
            "go_main_sha256": WC.go_main_sha(),
            "go_main_ok": WC.go_main_ok(),
        },
        "dev_gate": dev_lock,
        "virgin_480_pooled": {
            **bundle_comparisons(hist_pooled, m0_pooled, r50_pooled, wd_pooled),
            "equal_scale_3split_bootstrap": eq_scale_bootstrap,
            "m0_fts5_telemetry": _reader_telemetry(m0_pooled),
            "watchdog_trigger_stats": pooled_trigger_stats,
        },
        "virgin_by_scale": splits_summary,
        "spend_and_ledger_reconciliation": WC.spend_summary(),
    }
    WC.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- CLI Entrypoint
def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit("Usage: run_watchdog.py <audit-dev|dev-watchdog|virgin-watchdog|virgin-m0-fts5|report> [--live]")
    live = "--live" in args
    pos = [a for a in args if a != "--live"]
    cmd = pos[0]

    if cmd == "audit-dev":
        print(json.dumps(audit_dev_trigger_rates(), indent=2))
        return
    if cmd == "dev-watchdog":
        res = evaluate_dev_watchdog(live=live)
        print(
            json.dumps(
                {
                    "hard_dev_gate_pass": res["hard_dev_gate_pass"],
                    "locked_enable_omission": res["locked_enable_omission"],
                    "watchdog_induced_false_abstention_rate_pct": res["watchdog_induced_false_abstention_rate_pct"],
                    "total_false_abstention_rate_pct": res["total_false_abstention_rate_pct"],
                    "effective_trigger_stats": res["effective_trigger_stats"],
                    "delta_per_item": res["selected_vs_dev_pull"]["delta_per_item"],
                    "delta_official": res["selected_vs_dev_pull"]["delta_official"],
                    "omission_only": res["omission_only_vs_dev_pull"],
                    "spend_dev_usd": res["spend_dev_usd"],
                },
                indent=2,
            )
        )
        return
    if cmd == "virgin-watchdog":
        res = run_virgin_watchdog(live=live)
        print(
            json.dumps(
                {
                    s: {
                        "trigger_stats": res[s]["trigger_stats"],
                        "flips_detail": res[s]["flips_detail"],
                        "spend_usd": res[s]["spend_usd"],
                    }
                    for s in ("100k", "500k", "1m")
                },
                indent=2,
            )
        )
        return
    if cmd == "virgin-m0-fts5":
        target = pos[1] if len(pos) > 1 else "all"
        scales = ("100k", "500k", "1m") if target == "all" else (target,)
        for sc in scales:
            r = run_virgin_m0_fts5_split(sc, live=live)
            s_m0 = WC.summarize_rows(r["rows"]) if r.get("status") == "complete" else {}
            print(
                json.dumps(
                    {
                        "scale": sc,
                        "status": r["status"],
                        "elapsed_s": r.get("elapsed_s"),
                        "per_item": s_m0.get("per_item"),
                        "official": s_m0.get("official"),
                        "nine_cat_ex_eo": s_m0.get("nine_cat_ex_eo"),
                        "spend_phase_usd": r.get("spend_phase_usd"),
                        "spend_total_usd": r.get("spend_total_usd"),
                    },
                    indent=2,
                ),
                flush=True,
            )
        return
    if cmd == "report":
        rep = build_summary_report()
        p = rep["virgin_480_pooled"]
        print(
            json.dumps(
                {
                    "summary_file": str(SUMMARY_JSON_FILE),
                    "pooled_arms": {
                        k: [v["per_item"], v["official"], v["nine_cat_ex_eo"]]
                        for k, v in p["arms"].items()
                    },
                    "watchdog_trigger_stats": p["watchdog_trigger_stats"],
                    "spend": rep["spend_and_ledger_reconciliation"],
                },
                indent=2,
            )
        )
        return
    raise SystemExit(f"Unknown subcommand: {cmd!r}")


if __name__ == "__main__":
    main()
