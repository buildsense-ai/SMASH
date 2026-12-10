"""Runner, Dev-40 Gate, Freeze Lock, Heldout-160 Evaluator, and Report Generator for BEAM-10M.

CLI usage (offline `$0` commands run with `LEDGER.dry = True`; live Magpie commands require `--live`):
  python3 -I experiments/beam-10m/run_beam10m.py verify-spine
  python3 -I experiments/beam-10m/run_beam10m.py dev-40 --live
  python3 -I experiments/beam-10m/run_beam10m.py freeze
  python3 -I experiments/beam-10m/run_beam10m.py heldout-160 --live
  python3 -I experiments/beam-10m/run_beam10m.py report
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
    from . import beam10m_core as BC
    from . import beam10m_spine as SP
    from . import beam10m_watchdog as WD
except ImportError:  # pragma: no cover - direct CLI invocation
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    import importlib

    BC = importlib.import_module("experiments.beam-10m.beam10m_core")  # type: ignore[assignment]
    SP = importlib.import_module("experiments.beam-10m.beam10m_spine")  # type: ignore[assignment]
    WD = importlib.import_module("experiments.beam-10m.beam10m_watchdog")  # type: ignore[assignment]

FREEZE_FILE = BC.HERE / "freeze.json"
SUMMARY_FILE = BC.REPORT_DIR / "beam_10m_summary.json"
PER_ITEM_FILE = BC.REPORT_DIR / "per_item_grades.json"


def _build_runtimes(cids: tuple[str, ...], persist_db: bool = True) -> tuple[list[dict], list[dict], dict[str, SP.Beam10MRuntime]]:
    convs = BC.load_beam_10m_convs(cids)
    probes = BC.extract_probes(convs)
    rts: dict[str, SP.Beam10MRuntime] = {}
    for c in convs:
        cid = str(c["conversation_id"])
        dbp = (BC.DB_DIR / f"conv_{cid}.sqlite") if persist_db else None
        rts[cid] = SP.Beam10MRuntime(c, db_path=dbp)
    return convs, probes, rts


def verify_spine_all() -> dict:
    """$0 offline verification of Deterministic Segmented-L2 Spine across all 10 conversations."""
    t0 = time.monotonic()
    convs, probes, rts = _build_runtimes(BC.ALL_CIDS, persist_db=True)
    try:
        stats = []
        for cid in BC.ALL_CIDS:
            rt = rts[cid]
            sb = rt.spine["spine_bytes"]
            assert sb <= SP.SPINE_FRAME_MAX_BYTES, f"conv {cid} spine_bytes={sb} > {SP.SPINE_FRAME_MAX_BYTES}"
            # Verify prefix stability across probes of the same conversation
            conv_probes = [p for p in probes if p["conv_id"] == cid]
            assert len(conv_probes) == 20, f"conv {cid} expected 20 probes, got {len(conv_probes)}"
            m0 = SP.step0_messages(rt, conv_probes[0])
            m1 = SP.step0_messages(rt, conv_probes[-1])
            assert m0[0]["content"] == m1[0]["content"]
            prefix = m0[0]["content"] + "\n" + rt.spine_frame
            assert m0[1]["content"].startswith(rt.spine_frame)
            assert m1[1]["content"].startswith(rt.spine_frame)
            stats.append(
                {
                    "conv_id": cid,
                    "batches": len(rt.batches),
                    "turns": len(rt.turns),
                    "epochs": len(rt.spine["epochs"]),
                    "l1_nodes": len(rt.spine["l1_nodes"]),
                    "spine_bytes": sb,
                    "prefix_bytes": BC.nb(prefix),
                }
            )
        return {
            "status": "ok",
            "write_time_llm_usd": 0.0,
            "external_embeddings": 0,
            "n_convs": len(convs),
            "n_probes": len(probes),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "convs": stats,
        }
    finally:
        for rt in rts.values():
            rt.close()


def _run_pull_split(split_name: str, cids: tuple[str, ...], live: bool = False) -> dict:
    prev_dry = BC.LEDGER.dry
    BC.LEDGER.dry = not live
    phase = f"{split_name}_pull"
    BC.LEDGER.phase = phase
    sig = SP.pull_sig()
    call_dir = BC.CALLS_DIR / f"pull_{sig}" / split_name
    out_file = BC.RES_DIR / f"{split_name}_pull.json"

    t0 = time.monotonic()
    convs, probes, rts = _build_runtimes(cids, persist_db=True)
    answers: dict[str, str] = {}
    teles: dict[str, dict] = {}
    errors: dict[str, str] = {}
    stop = threading.Event()
    lock = threading.Lock()

    def one(pr: dict) -> None:
        if stop.is_set():
            with lock:
                errors[pr["probe_id"]] = "skipped_after_stop"
            return
        pid = pr["probe_id"]
        rt = rts[pr["conv_id"]]

        def model_call(step: int, msgs: list[dict], validator) -> dict:
            cpath = call_dir / f"{pid}_s{step}.json"
            return BC.glm_call(cpath, msgs, effort="max", json_object=True, validator=validator, max_tokens=16384)

        try:
            ans, tele = SP.answer_probe_pull(rt, pr, model_call)
            with lock:
                answers[pid] = ans
                teles[pid] = tele
        except (BC.BudgetStop, BC.DryRunCall) as e:
            with lock:
                errors[pid] = f"{type(e).__name__}: {e}"
            stop.set()
        except Exception as e:  # noqa: BLE001
            with lock:
                errors[pid] = repr(e)[:300]

    try:
        # Warm the KV-cache prefix cleanly on the first probe of each conversation before fanning out
        first_by_cid: dict[str, dict] = {}
        for pr in probes:
            first_by_cid.setdefault(pr["conv_id"], pr)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(BC.WORKERS, max(1, len(first_by_cid)))) as ex:
            list(ex.map(one, first_by_cid.values()))

        warm_ids = {p["probe_id"] for p in first_by_cid.values()}
        rest = [p for p in probes if p["probe_id"] not in warm_ids]
        with concurrent.futures.ThreadPoolExecutor(max_workers=BC.WORKERS) as ex:
            list(ex.map(one, rest))

        for err in errors.values():
            if err.startswith("DryRunCall:"):
                raise BC.DryRunCall(err)
            if err.startswith("BudgetStop:"):
                raise BC.BudgetStop(err)
        if errors:
            raise RuntimeError(f"Pull errors on {split_name}: {dict(list(errors.items())[:5])}")

        BC.LEDGER.phase = f"{phase}_judge"
        scored = BC.score_probes_10m(probes, answers)
        gold = BC.gold_turns_for_convs(convs, {cid: rt.m0 for cid, rt in rts.items()})
        q_by_pid = {p["probe_id"]: p["question"] for p in probes}
        rows = {}
        for pid, sr in scored.items():
            rows[pid] = {
                **sr,
                **teles[pid],
                "answer": answers[pid],
                "gold": gold.get(pid, []),
                "question": q_by_pid[pid],
                "split": split_name,
            }
        out = {
            "status": "complete",
            "variant": "smash_det_pull",
            "split": split_name,
            "cids": list(cids),
            "sig": sig,
            "system_sha256": BC.sha256_hex(SP.SYSTEM_10M_PULL),
            "n_probes": len(probes),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "spend_phase_usd": round(BC.LEDGER.settled(prefix=phase), 4),
            "spend_total_usd": round(BC.LEDGER.settled(), 4),
            "rows": rows,
        }
        BC.RES_DIR.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out
    finally:
        for rt in rts.values():
            rt.close()
        BC.LEDGER.dry = prev_dry


def _run_watchdog_split(split_name: str, cids: tuple[str, ...], pull_doc: dict, live: bool = False) -> dict:
    prev_dry = BC.LEDGER.dry
    BC.LEDGER.dry = not live
    phase = f"{split_name}_wd"
    BC.LEDGER.phase = phase
    wsig = WD.watchdog_sig()
    call_dir = BC.CALLS_DIR / f"wd_{wsig}" / split_name
    out_file = BC.RES_DIR / f"{split_name}_wd.json"

    t0 = time.monotonic()
    convs, probes, rts = _build_runtimes(cids, persist_db=True)
    probes_by_id = {p["probe_id"]: p for p in probes}
    pull_rows = pull_doc["rows"]
    decisions: dict[str, dict] = {}
    errors: dict[str, str] = {}
    stop = threading.Event()
    lock = threading.Lock()

    def one(pid: str) -> None:
        if stop.is_set():
            with lock:
                errors[pid] = "skipped_after_stop"
            return
        r = pull_rows[pid]
        rt = rts[str(r["cid"])]
        step_idx = [0]

        def model_call(msgs: list[dict], validator) -> dict:
            step_idx[0] += 1
            cpath = call_dir / f"{pid}_w{step_idx[0]}.json"
            return BC.glm_call(cpath, msgs, effort="max", json_object=True, validator=validator, max_tokens=8192)

        try:
            d = WD.run_watchdog_on_probe(rt, r, model_call=model_call)
            with lock:
                decisions[pid] = d
        except (BC.BudgetStop, BC.DryRunCall) as e:
            with lock:
                errors[pid] = f"{type(e).__name__}: {e}"
            stop.set()
        except Exception as e:  # noqa: BLE001
            with lock:
                errors[pid] = repr(e)[:300]

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=BC.WORKERS) as ex:
            list(ex.map(one, sorted(pull_rows.keys())))

        for err in errors.values():
            if err.startswith("DryRunCall:"):
                raise BC.DryRunCall(err)
            if err.startswith("BudgetStop:"):
                raise BC.BudgetStop(err)
        if errors:
            raise RuntimeError(f"Watchdog errors on {split_name}: {dict(list(errors.items())[:5])}")

        changed_pids = sorted(pid for pid, d in decisions.items() if d["edited"])
        scored_changed: dict[str, dict] = {}
        if changed_pids:
            BC.LEDGER.phase = f"{phase}_judge"
            changed_probes = [probes_by_id[pid] for pid in changed_pids]
            changed_answers = {pid: decisions[pid]["answer"] for pid in changed_pids}
            scored_changed = BC.score_probes_10m(changed_probes, changed_answers)

        wd_rows: dict[str, dict] = {}
        for pid, r in pull_rows.items():
            d = decisions[pid]
            if pid in scored_changed:
                wd_rows[pid] = {
                    **r,
                    "off": float(scored_changed[pid]["off"]),
                    "item": float(scored_changed[pid]["item"]),
                    "answer": d["answer"],
                    "mode": d["mode"],
                    "watchdog_fired": True,
                    "watchdog_trigger": d["trigger_type"],
                    "watchdog_action": d["action_taken"],
                    "watchdog_edited": True,
                }
            else:
                wd_rows[pid] = {
                    **r,
                    "watchdog_fired": bool(d["triggered"]),
                    "watchdog_trigger": d["trigger_type"],
                    "watchdog_action": d["action_taken"],
                    "watchdog_edited": False,
                }

        n = len(pull_rows)
        n_trig = sum(1 for d in decisions.values() if d["triggered"])
        trig_counts = collections.Counter(d["trigger_type"] for d in decisions.values())
        act_counts = collections.Counter(d["action_taken"] for d in decisions.values())
        flips_detail = {
            pid: {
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
            for pid in changed_pids
        }

        out = {
            "status": "complete",
            "variant": "smash_det_pull_plus_watchdog",
            "split": split_name,
            "cids": list(cids),
            "wsig": wsig,
            "n_probes": n,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "trigger_stats": {
                "n": n,
                "silent": n - n_trig,
                "triggered": n_trig,
                "silent_pct": round(100.0 * (n - n_trig) / max(1, n), 2),
                "triggered_pct": round(100.0 * n_trig / max(1, n), 2),
                "by_trigger": dict(trig_counts),
                "by_action": dict(act_counts),
                "edited": len(changed_pids),
            },
            "flips_detail": flips_detail,
            "spend_phase_usd": round(BC.LEDGER.settled(prefix=phase), 4),
            "spend_total_usd": round(BC.LEDGER.settled(), 4),
            "rows": wd_rows,
        }
        out_file.write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out
    finally:
        for rt in rts.values():
            rt.close()
        BC.LEDGER.dry = prev_dry


def _reader_telemetry(rows: dict[str, dict]) -> dict:
    pt = sum(int(r.get("prompt_tokens") or 0) for r in rows.values())
    ct = sum(int(r.get("cached_tokens") or 0) for r in rows.values())
    comp = sum(int(r.get("completion_tokens") or 0) for r in rows.values())
    reas = sum(int(r.get("reasoning_tokens") or 0) for r in rows.values())
    tools = collections.Counter(t for r in rows.values() for t in (r.get("tools") or []))
    modes = collections.Counter(r.get("mode") for r in rows.values())
    return {
        "n_probes": len(rows),
        "kv_cache_hit_pct": round(100.0 * ct / max(1, pt), 2),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "completion_tokens": comp,
        "reasoning_tokens": reas,
        "reader_usd": round(sum(float(r.get("usd") or 0.0) for r in rows.values()), 4),
        "steps_mean": round(statistics.mean(int(r.get("steps") or 1) for r in rows.values()), 2),
        "tool_calls_mean": round(statistics.mean(int(r.get("tool_calls") or 0) for r in rows.values()), 2),
        "forced_finals": sum(1 for r in rows.values() if r.get("forced_final")),
        "mean_spine_bytes": round(statistics.mean(int(r.get("spine_bytes") or 0) for r in rows.values()), 1),
        "mean_step0_bytes": round(statistics.mean(int(r.get("step0_bytes") or 0) for r in rows.values()), 1),
        "tools": dict(tools),
        "modes": dict(modes),
    }


def write_freeze_lock() -> dict:
    dev_wd_path = BC.RES_DIR / "dev_40_wd.json"
    dev_pull_path = BC.RES_DIR / "dev_40_pull.json"
    assert dev_pull_path.exists() and dev_wd_path.exists(), "Run dev-40 first before freezing."
    pull_doc = json.loads(dev_pull_path.read_text(encoding="utf-8"))
    wd_doc = json.loads(dev_wd_path.read_text(encoding="utf-8"))
    pull_sum = BC.summarize_rows(pull_doc["rows"])
    wd_sum = BC.summarize_rows(wd_doc["rows"])

    wd_induced_fa = sorted(
        pid
        for pid, r in wd_doc["rows"].items()
        if r["cat"] != "abstention"
        and BC.is_abstain(r.get("answer"), r.get("mode"))
        and not BC.is_abstain(pull_doc["rows"][pid].get("answer"), pull_doc["rows"][pid].get("mode"))
    )

    freeze = {
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dev_cids": list(BC.DEV_CIDS),
        "heldout_cids": list(BC.HELDOUT_CIDS),
        "models": {
            "reader_and_watchdog": BC.GLM,
            "reader_effort": "max",
            "official_beam_judge": BC.DS,
            "gateway": "magpie-local",
        },
        "signatures": {
            "spine_version": SP.SPINE_VERSION,
            "pull_sig": SP.pull_sig(),
            "system_pull_sha256": BC.sha256_hex(SP.SYSTEM_10M_PULL),
            "watchdog_sig": WD.watchdog_sig(),
            "watchdog_version": WD.WATCHDOG_VERSION,
        },
        "locked_params": {
            "subblocks_per_batch": 5,
            "n_epochs_target": 20,
            "spine_frame_max_bytes": SP.SPINE_FRAME_MAX_BYTES,
            "page_turns_bytes": SP.PAGE_TURNS,
            "scan_budget_bytes": SP.SCAN_BUDGET,
            "browse_budget_bytes": SP.BROWSE_BUDGET,
            "list_sess_budget_bytes": SP.LIST_SESS_BUDGET,
            "search_m0_top": SP.SEARCH_M0_TOP,
            "frame_k": SP.FRAME_K,
            "max_tool_rounds": SP.MAX_TOOL_ROUNDS,
            "delta_card_max_bytes": WD.DELTA_CARD_MAX_BYTES,
            "enable_premise": True,
            "enable_abstain_rescue": True,
            "enable_omission": True,
        },
        "dev_40_gate": {
            "pull_summary": pull_sum,
            "watchdog_summary": wd_sum,
            "pull_telemetry": _reader_telemetry(pull_doc["rows"]),
            "watchdog_trigger_stats": wd_doc["trigger_stats"],
            "watchdog_induced_false_abstentions": wd_induced_fa,
            "watchdog_induced_false_abstention_count": len(wd_induced_fa),
        },
    }
    FREEZE_FILE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    return freeze


def _load_pilot_baselines() -> dict:
    out = {}
    for name, rel in (
        ("r51_llm_diary_dev40", BC.ROOT / "runs" / "beam-r51-10m" / "results" / "s1b_smash_10m.json"),
        ("r52b_llm_diary_dev40", BC.ROOT / "runs" / "beam-r52b-10m" / "results" / "s1b_r52_10m.json"),
    ):
        if rel.exists():
            d = json.loads(rel.read_text(encoding="utf-8"))
            rows = d["rows"]
            out[name] = {
                "summary": BC.summarize_rows(rows),
                "spend_phase_usd": d.get("spend_phase"),
                "spend_total_usd": d.get("spend_total"),
            }
    return out


def _split_bundle(pull_rows: dict[str, dict], wd_rows: dict[str, dict], wd_stats: dict) -> dict:
    pull_s = BC.summarize_rows(pull_rows)
    wd_s = BC.summarize_rows(wd_rows)
    wd_induced_fa = sorted(
        pid
        for pid, r in wd_rows.items()
        if r["cat"] != "abstention"
        and BC.is_abstain(r.get("answer"), r.get("mode"))
        and not BC.is_abstain(pull_rows[pid].get("answer"), pull_rows[pid].get("mode"))
    )
    return {
        "arms": {
            "smash_det_pull": pull_s,
            "smash_det_pull_plus_watchdog": wd_s,
        },
        "watchdog_vs_pull": {
            "delta_per_item_mean": round(wd_s["per_item_mean"] - pull_s["per_item_mean"], 2),
            "delta_macro10_per_item": round(wd_s["macro10_per_item"] - pull_s["macro10_per_item"], 2),
            "delta_official_macro10": round(wd_s["official_macro10"] - pull_s["official_macro10"], 2),
            "paired_item": BC.paired_bootstrap(wd_rows, pull_rows, "item", B=10_000, seed=0),
            "paired_off": BC.paired_bootstrap(wd_rows, pull_rows, "off", B=10_000, seed=0),
        },
        "telemetry": _reader_telemetry(pull_rows),
        "watchdog_stats": {
            **wd_stats,
            "watchdog_induced_false_abstentions": wd_induced_fa,
            "watchdog_induced_false_abstention_count": len(wd_induced_fa),
        },
    }


def build_reports() -> tuple[dict, dict]:
    dev_pull = json.loads((BC.RES_DIR / "dev_40_pull.json").read_text(encoding="utf-8"))
    dev_wd = json.loads((BC.RES_DIR / "dev_40_wd.json").read_text(encoding="utf-8"))
    ho_pull = json.loads((BC.RES_DIR / "heldout_160_pull.json").read_text(encoding="utf-8"))
    ho_wd = json.loads((BC.RES_DIR / "heldout_160_wd.json").read_text(encoding="utf-8"))

    full_pull_rows = {**dev_pull["rows"], **ho_pull["rows"]}
    full_wd_rows = {**dev_wd["rows"], **ho_wd["rows"]}

    def combine_wd_stats(s1: dict, s2: dict) -> dict:
        n = s1["n"] + s2["n"]
        trig = s1["triggered"] + s2["triggered"]
        by_t = collections.Counter(s1["by_trigger"]) + collections.Counter(s2["by_trigger"])
        by_a = collections.Counter(s1["by_action"]) + collections.Counter(s2["by_action"])
        return {
            "n": n,
            "silent": n - trig,
            "triggered": trig,
            "silent_pct": round(100.0 * (n - trig) / max(1, n), 2),
            "triggered_pct": round(100.0 * trig / max(1, n), 2),
            "by_trigger": dict(by_t),
            "by_action": dict(by_a),
            "edited": s1["edited"] + s2["edited"],
        }

    full_wd_stats = combine_wd_stats(dev_wd["trigger_stats"], ho_wd["trigger_stats"])
    pilots = _load_pilot_baselines()

    summary = {
        "experiment": "beam-10m",
        "architecture": "H = (M0, E, D_det) Deterministic Segmented-L2 Spine + FTS5 Pull + Silence-by-Default Watchdog",
        "write_time_llm_cost_usd": 0.0,
        "external_embeddings": 0,
        "models": {
            "reader_and_watchdog": BC.GLM,
            "reader_effort": "max",
            "official_beam_judge": BC.DS,
            "gateway": "magpie-local",
        },
        "signatures": {
            "spine_version": SP.SPINE_VERSION,
            "pull_sig": SP.pull_sig(),
            "system_pull_sha256": BC.sha256_hex(SP.SYSTEM_10M_PULL),
            "watchdog_sig": WD.watchdog_sig(),
        },
        "dev_40": {
            **_split_bundle(dev_pull["rows"], dev_wd["rows"], dev_wd["trigger_stats"]),
            "pilot_20wave_llm_diary_baselines": pilots,
            "flips_detail": dev_wd["flips_detail"],
        },
        "heldout_160": {
            **_split_bundle(ho_pull["rows"], ho_wd["rows"], ho_wd["trigger_stats"]),
            "flips_detail": ho_wd["flips_detail"],
        },
        "full_200": _split_bundle(full_pull_rows, full_wd_rows, full_wd_stats),
        "spend_and_ledger_reconciliation": BC.spend_summary(),
    }

    # Build sanitized per_item_grades.json (smash.per_item_grades.v1) compatible with verify_per_item_recompute.py
    def _grade_item(cid: str, cat: str, idx: int) -> dict:
        pid = f"c{cid}_{cat}_{idx}"
        split = "dev_40" if cid in BC.DEV_CIDS else "heldout_160"
        pr = full_pull_rows[pid]
        wr = full_wd_rows[pid]
        p_item = round(float(pr["item"]), 6)
        p_off = round(float(pr["off"]), 6)
        w_item = round(float(wr["item"]), 6)
        w_off = round(float(wr["off"]), 6)
        return {
            "id": pid,
            "probe_id": pid,
            "conv_id": str(cid),
            "split": split,
            "category": cat,
            "pull_score": p_item,
            "pull_official_score": p_off,
            "pull_plus_watchdog_score": w_item,
            "pull_plus_watchdog_official_score": w_off,
            "watchdog_fired": bool(wr.get("watchdog_fired", False)),
            "watchdog_trigger": str(wr.get("watchdog_trigger") or "SILENT"),
            "watchdog_action": str(wr.get("watchdog_action") or "SILENT"),
            "grades": {
                "smash_det_pull": {"per_item": p_item, "official": p_off},
                "smash_det_pull_plus_watchdog": {"per_item": w_item, "official": w_off},
            },
        }

    grades = [_grade_item(cid, cat, idx) for cid in BC.ALL_CIDS for cat in BC.CATS for idx in range(2)]
    dev_grades = [g for g in grades if g["split"] == "dev_40"]
    ho_grades = [g for g in grades if g["split"] == "heldout_160"]

    def _split_arms(sp_key: str) -> dict:
        arms = summary[sp_key]["arms"]
        return {
            "smash_det_pull": {
                "per_item": arms["smash_det_pull"]["per_item_mean"],
                "official": arms["smash_det_pull"]["official_per_item_mean"],
            },
            "smash_det_pull_plus_watchdog": {
                "per_item": arms["smash_det_pull_plus_watchdog"]["per_item_mean"],
                "official": arms["smash_det_pull_plus_watchdog"]["official_per_item_mean"],
            },
        }

    per_item_doc = {
        "schema_version": "smash.per_item_grades.v1",
        "suite": "beam-10m",
        "experiment": "beam-10m",
        "dataset": "beam_10m",
        "reader_model": BC.GLM,
        "judge_model": BC.DS,
        "write_time_llm_cost_usd": 0.0,
        "external_embeddings": 0,
        "n_probes": len(grades),
        "categories": list(BC.CATS),
        "splits": {
            "dev_40": {"n_items": len(dev_grades), "arms": _split_arms("dev_40"), "items": dev_grades},
            "heldout_160": {"n_items": len(ho_grades), "arms": _split_arms("heldout_160"), "items": ho_grades},
            "full_200": {"n_items": len(grades), "arms": _split_arms("full_200"), "items": grades},
        },
        "checksum_headlines": {
            "full_200_pull_per_item_mean": summary["full_200"]["arms"]["smash_det_pull"]["per_item_mean"],
            "full_200_pull_macro10_per_item": summary["full_200"]["arms"]["smash_det_pull"]["macro10_per_item"],
            "full_200_wd_per_item_mean": summary["full_200"]["arms"]["smash_det_pull_plus_watchdog"]["per_item_mean"],
            "full_200_wd_macro10_per_item": summary["full_200"]["arms"]["smash_det_pull_plus_watchdog"]["macro10_per_item"],
            "heldout_160_wd_per_item_mean": summary["heldout_160"]["arms"]["smash_det_pull_plus_watchdog"]["per_item_mean"],
            "dev_40_wd_per_item_mean": summary["dev_40"]["arms"]["smash_det_pull_plus_watchdog"]["per_item_mean"],
        },
        "probes": grades,
    }

    BC.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    PER_ITEM_FILE.write_text(json.dumps(per_item_doc, indent=2), encoding="utf-8")
    return summary, per_item_doc


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit("Usage: run_beam10m.py <verify-spine|dev-40|freeze|heldout-160|report> [--live]")
    live = "--live" in args
    pos = [a for a in args if a != "--live"]
    cmd = pos[0]

    if cmd == "verify-spine":
        print(json.dumps(verify_spine_all(), indent=2))
        return
    if cmd == "dev-40":
        p_res = _run_pull_split("dev_40", BC.DEV_CIDS, live=live)
        w_res = _run_watchdog_split("dev_40", BC.DEV_CIDS, p_res, live=live)
        print(
            json.dumps(
                {
                    "dev_40_pull": BC.summarize_rows(p_res["rows"]),
                    "dev_40_wd": BC.summarize_rows(w_res["rows"]),
                    "telemetry": _reader_telemetry(p_res["rows"]),
                    "watchdog_stats": w_res["trigger_stats"],
                    "flips_detail": w_res["flips_detail"],
                    "pilot_baselines": _load_pilot_baselines(),
                    "spend": BC.spend_summary(),
                },
                indent=2,
            )
        )
        return
    if cmd == "freeze":
        print(json.dumps(write_freeze_lock(), indent=2))
        return
    if cmd == "heldout-160":
        assert FREEZE_FILE.exists(), "freeze.json missing! Run dev-40 and freeze before heldout-160."
        fr = json.loads(FREEZE_FILE.read_text(encoding="utf-8"))
        assert fr["signatures"]["pull_sig"] == SP.pull_sig(), "pull_sig changed after freeze!"
        assert fr["signatures"]["watchdog_sig"] == WD.watchdog_sig(), "watchdog_sig changed after freeze!"
        p_res = _run_pull_split("heldout_160", BC.HELDOUT_CIDS, live=live)
        w_res = _run_watchdog_split("heldout_160", BC.HELDOUT_CIDS, p_res, live=live)
        print(
            json.dumps(
                {
                    "heldout_160_pull": BC.summarize_rows(p_res["rows"]),
                    "heldout_160_wd": BC.summarize_rows(w_res["rows"]),
                    "telemetry": _reader_telemetry(p_res["rows"]),
                    "watchdog_stats": w_res["trigger_stats"],
                    "spend": BC.spend_summary(),
                },
                indent=2,
            )
        )
        return
    if cmd == "report":
        summary, per_item = build_reports()
        print(
            json.dumps(
                {
                    "summary_file": str(SUMMARY_FILE),
                    "per_item_file": str(PER_ITEM_FILE),
                    "dev_40": summary["dev_40"]["arms"],
                    "heldout_160": summary["heldout_160"]["arms"],
                    "full_200": summary["full_200"]["arms"],
                    "full_200_telemetry": summary["full_200"]["telemetry"],
                    "full_200_watchdog": summary["full_200"]["watchdog_stats"],
                    "spend": summary["spend_and_ledger_reconciliation"],
                },
                indent=2,
            )
        )
        return
    raise SystemExit(f"Unknown command: {cmd!r}")


if __name__ == "__main__":
    main()
