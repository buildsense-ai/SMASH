#!/usr/bin/env python3
"""Cap-matched `4-round, 16,000 B/page` SMASH control on LongMemEval-M (`holdout_120`).

Eliminates the search-cap asymmetry between primary `SMASH` (`6` tool rounds, `24,000 B` page cap)
and `iter_dense_m0` (`4` tool rounds, `16,000 B` `ReadReceipt` page cap) on `LongMemEval-M`
`holdout_120` across both `catsco/deepseek-flash` and `zai/glm-5.3-flash`, judged by the identical
pinned `openai/gpt-4o-2024-08-06` official `evaluate_qa.py` judge:

  - Zero external embeddings (`assert_no_embeddings`), `$0` deterministic write index;
  - `MAX_TOOL_ROUNDS = 4` (up to `5` LLM loop steps, `No-Step-0-Final`), matching `iter_dense_m0`;
  - `MATCHED_MAX_OBS_BYTES = 16_000` across every tool (`read_turns`, `scan_timeline`, `search_m0`,
    `date_diff`), matching `iter_dense_m0`'s `READ_SESSION_MAX_BYTES = 16_000`;
  - Leaves every frozen code file, `freeze.json`, and existing report byte-for-byte untouched;
  - Commits sanitized per-item grades and step/tool-call/token telemetry for both primary `6r/24k`
    and cap-matched `4r/16k` runs in `experiments/longmemeval-m/reports/lme_m_matched_4r16k_summary.json`.

Default mode is `$0` offline (`dry=True`); pass `--live` to execute against the local gateway.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lme_m_core as C  # noqa: E402
import lme_m_eval as E  # noqa: E402
from experiments import read_receipt_paging as RRP  # noqa: E402

VERSION = "smash-lme-m-matched-4r16k-v1"
MATCHED_MAX_TOOL_ROUNDS = 4
MATCHED_MAX_LLM_STEPS = MATCHED_MAX_TOOL_ROUNDS + 1
MATCHED_MAX_OBS_BYTES = 16_000
HARD_CAP_USD = 2.00

MATCHED_LEDGER_PATH = C.RUN_DIR / "ledger_matched_4r16k.jsonl"
MATCHED_CALLS_DIR = C.RUN_DIR / "calls_matched_4r16k"
REPORT_OUT = C.REPORT_DIR / "lme_m_matched_4r16k_summary.json"

SYSTEM_SMASH_PULL_4R16K = (
    E.SYSTEM_SMASH_PULL.replace(
        "You have at most 6 tool steps, then you must answer:",
        "You have at most 4 tool steps, then you must answer:",
    )
    .replace(
        "up to 24,000 bytes per page;",
        "up to 16,000 bytes per page;",
    )
    .replace(
        "(<= 32,000 B).",
        "(<= 16,000 B).",
    )
)


def verify_frozen_files_untouched() -> dict:
    """Assert every frozen code file, manifest, report, and dataset split is byte-intact."""
    freeze = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
    assert C.go_main_ok(), f"catslog-graph/main.go hash mismatch: {C.go_main_sha()}"
    expected_protected = {
        HERE / "lme_m_core.py": {"158bcea37dfce6c60889ba13e1b93903839f54bbe1b74156abf1c85ecf73a0d7"},
        HERE / "lme_m_eval.py": {
            "de554505f993a2b9d660e4363bbf18f1893c2bfc5a6a05904f57adcf7fa2ceae",
            "a4b38e4ae9a86809703e517ba24005719f104174a0bde5112d3d6f931af18eae",
        },
        HERE / "freeze.json": {"21b32534156e8293a8b65d3d22c1df4cb42988d9d877663cfbad566ab21a9a85"},
        HERE / "test_lme_m.py": {
            "b3d23393c1ffe9784d6622f570f533ae9604fd3d0265814664cdff1951b0705a",
            "573fc771b0d1d19fa05a280799186d3cec6ae9b01de3de489426ce9c467b50a9",
        },
        HERE / "reports" / "lme_m_unified_summary.json": {
            "9cbb8b223b4c8078c811dd08dc071dbe3301a87d97c709942c2eb9d63922bebb",
        },
        HERE / "reports" / "lme_m_dense_hybrid_summary.json": {
            "2b3d0c5e9fdd7f2d654975d5f690125f4aefffcdef7a2c120769f3fec1ffa71a",
        },
        HERE / "reports" / "lme_m_iter_dense_summary.json": {
            "2798060d8175fff10f871f36bc46e1801acec5c903ea08e4285211830adc37c5",
        },
        HERE / "reports" / "per_item_grades.json": {
            "7eec8b3a8dc01f17f9b83256981ead9d83113c48e3dd5f726c7d9095ababa790",
        },
    }
    for p, allowed_shas in expected_protected.items():
        actual_sha = C.sha256_file(p)
        assert actual_sha in allowed_shas, f"Protected file {p.name} modified: {actual_sha}"
    if C.RUN_DIR.exists():
        for fname, expected_sha in freeze["data_hashes"].items():
            fpath = C.RUN_DIR / fname
            if fpath.exists():
                actual_sha = C.sha256_file(fpath)
                assert actual_sha == expected_sha, f"Frozen data {fname} modified: {actual_sha} != {expected_sha}"
    return freeze


class Matched4r16kRuntime(E.LongMemEvalRuntime):
    """Identical deterministic hypergraph runtime with hard `<= 16,000 B` per-tool observation cap."""

    def units(self, ti: int, page_bytes: int = MATCHED_MAX_OBS_BYTES) -> list:
        return RRP.turn_units(ti, self.render_turn(self.turns[ti]), self._chunks, page_bytes)

    def read_turns(
        self,
        idxs,
        cursor: str | None,
        st: dict,
        include_session: bool = False,
    ) -> tuple[str, list[int]]:
        bad: list = []
        if cursor and cursor in st.get("cursors", {}) and st["cursors"][cursor][0] == "t":
            want_u = st["cursors"].pop(cursor)[1]
        else:
            want = []
            for x in idxs if isinstance(idxs, list) else []:
                try:
                    ti = int(x)
                except (TypeError, ValueError):
                    bad.append(x)
                    continue
                if 0 <= ti < len(self.turns):
                    if include_session:
                        bn = self.turns[ti]["batch_num"]
                        for s_ti in self.turns_by_batch.get(bn, ()):
                            if s_ti not in want:
                                want.append(s_ti)
                    elif ti not in want:
                        want.append(ti)
                else:
                    bad.append(x)
            bad_note = f"\n[invalid turn_indices ignored: {bad[:8]}]" if bad else ""
            eff_budget = MATCHED_MAX_OBS_BYTES - C.nb(bad_note)
            want_u = [u for ti in sorted(want)[:40] for u in self.units(ti, page_bytes=eff_budget)]
        if not want_u:
            return f"read_turns error: give turn_indices in 0..{len(self.turns) - 1} (or a valid cursor).", []
        bad_note = f"\n[invalid turn_indices ignored: {bad[:8]}]" if bad else ""
        eff_budget = MATCHED_MAX_OBS_BYTES - C.nb(bad_note)
        txt, shown = self.page("t", want_u, self.render_unit, st, page_bytes=eff_budget)
        if bad_note:
            txt += bad_note
        assert C.nb(txt) <= MATCHED_MAX_OBS_BYTES, f"read_turns exceeded 16,000 B: {C.nb(txt)}"
        return txt, self.whole_turns(shown)

    def scan_timeline(
        self,
        start_batch=None,
        end_batch=None,
        query: str | None = None,
        batch=None,
        batch_range=None,
    ) -> str:
        raw = super().scan_timeline(start_batch, end_batch, query, batch, batch_range)
        if C.nb(raw) <= MATCHED_MAX_OBS_BYTES:
            return raw
        out: list[str] = []
        used = 0
        cap_footer = "[scan_timeline capped at 16,000 B]"
        limit = MATCHED_MAX_OBS_BYTES - C.nb(cap_footer) - 2
        for ln in raw.splitlines():
            if used + C.nb(ln) + 1 > limit:
                out.append(cap_footer)
                break
            out.append(ln)
            used += C.nb(ln) + 1
        clipped = "\n".join(out)
        assert C.nb(clipped) <= MATCHED_MAX_OBS_BYTES
        return clipped

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        obs, shown = super().tool(obj, st)
        if C.nb(obs) > MATCHED_MAX_OBS_BYTES:
            obs = C.clip_utf8(obs, MATCHED_MAX_OBS_BYTES)
        assert C.nb(obs) <= MATCHED_MAX_OBS_BYTES, f"Tool {obj.get('action')} exceeded 16,000 B: {C.nb(obs)}"
        return obs, shown


def step0_messages_smash_pull_4r16k(rt: Matched4r16kRuntime) -> tuple[list[dict], dict]:
    msgs, meta = E.step0_messages_smash_pull(rt)
    msgs[0] = {"role": "system", "content": SYSTEM_SMASH_PULL_4R16K}
    return msgs, meta


def answer_smash_pull_4r16k(
    rt: Matched4r16kRuntime,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    """Identical SMASH pull loop capped at `4` tool rounds (`5` LLM steps) and `<= 16,000 B` per page."""
    st = {
        "default_scope": "all" if E.YOU_ASST_RE.search(rt.question) else "user",
        "question": rt.question,
    }
    msgs, s0_meta = step0_messages_smash_pull_4r16k(rt)
    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(MATCHED_MAX_TOOL_ROUNDS + 1):
        validator = E.make_smash_pull_validator(step)
        rec = model_call(step, msgs, validator)
        recs.append(rec)
        try:
            obj = C.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": (
                        "Step-0 final is disallowed: verify evidence with at least one tool "
                        '(search_m0, read_turns, scan_timeline, or date_diff) before emitting "final".'
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == MATCHED_MAX_TOOL_ROUNDS:
            rec_f = model_call(
                step + 1,
                msgs + [{"role": "user", "content": E.FORCE_FINAL}],
                E.make_smash_pull_validator(step + 1),
            )
            recs.append(rec_f)
            forced = True
            try:
                final = C.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        obs, shown = rt.tool(obj, st)
        obs_b = C.nb(obs)
        assert obs_b <= MATCHED_MAX_OBS_BYTES, f"obs_bytes {obs_b} > {MATCHED_MAX_OBS_BYTES}"
        delivered.extend(shown)
        trace.append(
            {
                "step": step,
                "action": obj.get("action"),
                "args": {k: v for k, v in obj.items() if k != "action"},
                "obs_bytes": obs_b,
                "turns": shown,
            }
        )
        left = MATCHED_MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{MATCHED_MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
                    + (
                        'Continue: emit ONE JSON object (a tool call or "final").'
                        if left
                        else 'No tool steps left: emit the "final" JSON object now.'
                    )
                ),
            }
        ]

    final = final if isinstance(final, dict) else {}
    mode = str(final.get("mode") or "direct")
    if mode not in ("direct", "chronological_update", "abstain"):
        mode = "direct"
    resp = str(final.get("response") or "").strip()

    deliv_sorted = sorted(set(delivered))
    deliv_sids = rt.sessions_for_turns(deliv_sorted)
    gold_set = set(rt.answer_session_ids)
    usage = [r.get("usage") or {} for r in recs]

    real_tool_calls = sum(1 for t in trace if t["action"] != "rejected_step0_final")
    assert real_tool_calls <= MATCHED_MAX_TOOL_ROUNDS, f"Exceeded 4 tool rounds: {real_tool_calls}"

    return resp, {
        **s0_meta,
        "steps": len(recs),
        "tool_calls": len(trace),
        "real_tool_calls": real_tool_calls,
        "max_obs_bytes": max((t["obs_bytes"] for t in trace), default=0),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "delivered_turns": deliv_sorted,
        "delivered_session_ids": deliv_sids,
        "gold_any_hit": bool(gold_set & set(deliv_sids)),
        "gold_all_hit": bool(gold_set) and (gold_set <= set(deliv_sids)),
        "forced_final": forced,
        "mode": mode,
        "prompt_tokens": sum(u.get("prompt_tokens", 0) or 0 for u in usage),
        "cached_tokens": sum(
            ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
            for u in usage
        ),
        "completion_tokens": sum(u.get("completion_tokens", 0) or 0 for u in usage),
        "usd": round(sum(float(r.get("usd") or 0.0) for r in recs), 8),
    }


def run_matched_arm(
    arm: str,
    model: str,
    qids: list[str],
    items_by_id: dict[str, dict],
    ledger: C.Ledger,
    workers: int = C.WORKERS,
    pull_preds: dict[str, dict] | None = None,
) -> dict[str, dict]:
    m_slug = "ds" if model == C.DS else "glm"
    tag = f"holdout120_matched4r16k_{arm}_{m_slug}"
    pred_path = C.RUN_DIR / f"preds_{tag}.jsonl"
    preds = E._load_jsonl_map(pred_path)
    pending = [q for q in qids if q not in preds]
    print(f"[{tag}] {len(preds)} cached, {len(pending)} pending", flush=True)
    if not pending:
        return preds

    if arm == "smash_pull_watchdog":
        assert pull_preds is not None and all(q in pull_preds for q in qids)

    ledger.phase = tag
    write_lock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def _run_one(qid: str) -> dict:
        item = items_by_id[qid]
        t_q0 = time.monotonic()
        with Matched4r16kRuntime(item) as rt:
            if arm == "smash_pull":
                def _mc(step, msgs, val):
                    b = E._make_body(model, msgs, max_tokens=2048 if model == C.GLM else 1024, json_object=True)
                    cp = MATCHED_CALLS_DIR / tag / f"{qid}_s{step}_{C.sha256_hex(json.dumps(b))[:16]}.json"
                    return C.call_llm(b, cache_path=cp, validator=val, ledger=ledger)

                ans, meta = answer_smash_pull_4r16k(rt, _mc)
                return {
                    "question_id": qid,
                    "question_type": item["question_type"],
                    "is_abs": "_abs" in qid,
                    "arm": arm,
                    "model": model,
                    "answer": ans,
                    "query_wall_ms": round((time.monotonic() - t_q0) * 1000.0, 2),
                    **meta,
                }

            if arm == "smash_pull_watchdog":
                assert pull_preds is not None
                pr = pull_preds[qid]
                wd_recs: list[dict] = []

                def _mc(subphase, msgs, val):
                    b = E._make_body(model, msgs, max_tokens=1536 if model == C.GLM else 512, json_object=True)
                    cp = MATCHED_CALLS_DIR / tag / f"{qid}_{subphase}_{C.sha256_hex(json.dumps(b))[:16]}.json"
                    rec = C.call_llm(b, cache_path=cp, validator=val, ledger=ledger)
                    wd_recs.append(rec)
                    return rec

                wd_res = E.run_watchdog_on_probe(rt, pr, _mc)
                wd_usage = [r.get("usage") or {} for r in wd_recs]
                return {
                    "question_id": qid,
                    "question_type": item["question_type"],
                    "is_abs": "_abs" in qid,
                    "arm": arm,
                    "model": model,
                    "pull_usd": pr.get("usd", 0.0),
                    "total_usd": round(float(pr.get("usd") or 0.0) + wd_res["usd"], 8),
                    "wd_steps": len(wd_recs),
                    "wd_prompt_tokens": sum(u.get("prompt_tokens", 0) or 0 for u in wd_usage),
                    "wd_cached_tokens": sum(
                        ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
                        for u in wd_usage
                    ),
                    "wd_completion_tokens": sum(u.get("completion_tokens", 0) or 0 for u in wd_usage),
                    "query_wall_ms": round((time.monotonic() - t_q0) * 1000.0, 2),
                    **wd_res,
                }

            raise ValueError(f"Unsupported arm: {arm}")

    with pred_path.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one, q): q for q in pending}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            with write_lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                preds[rec["question_id"]] = rec
                done += 1
                if done % 15 == 0 or done == len(pending):
                    print(
                        f"  [{tag}] {done}/{len(pending)} ({time.monotonic() - t0:.1f}s) settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    return preds


def judge_matched_arm(
    arm: str,
    model: str,
    qids: list[str],
    items_by_id: dict[str, dict],
    preds: dict[str, dict],
    ledger: C.Ledger,
    workers: int = C.WORKERS,
) -> dict[str, dict]:
    m_slug = "ds" if model == C.DS else "glm"
    tag = f"holdout120_matched4r16k_{arm}_{m_slug}"
    grade_path = C.RUN_DIR / f"grades_{tag}.jsonl"
    grades = E._load_jsonl_map(grade_path)
    todo = [q for q in qids if q not in grades]
    print(f"[judge {tag}] {len(grades)} cached, {len(todo)} pending", flush=True)
    if not todo:
        return grades

    ledger.phase = f"judge_{tag}"
    write_lock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def _judge_one(qid: str) -> dict:
        item = items_by_id[qid]
        pred_ans = str(preds[qid]["answer"])
        is_abs = "_abs" in qid
        prompt = C.get_anscheck_prompt(
            item["question_type"],
            item["question"],
            str(item["answer"]),
            pred_ans,
            abstention=is_abs,
        )
        body = E._make_body(C.JUDGE, [{"role": "user", "content": prompt}], max_tokens=10, json_object=False)
        cp = MATCHED_CALLS_DIR / f"judge_{tag}" / f"{qid}_{C.sha256_hex(prompt)[:16]}.json"
        rec = C.call_llm(body, cache_path=cp, validator=lambda c: None if c.strip() else "empty", ledger=ledger)
        raw = str(rec.get("content") or "").strip()
        label = 1 if "yes" in raw.lower() else 0
        return {
            "question_id": qid,
            "question_type": item["question_type"],
            "is_abs": is_abs,
            "raw": raw[:50],
            "score": label,
            "judge_model": rec["model"],
            "usd": rec.get("usd", 0.0),
        }

    with grade_path.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_judge_one, q): q for q in todo}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            with write_lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                grades[rec["question_id"]] = rec
                done += 1
                if done % 30 == 0 or done == len(todo):
                    print(
                        f"  [judge {tag}] {done}/{len(todo)} ({time.monotonic() - t0:.1f}s) settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    return grades


def _check_sanitization(text: str) -> None:
    patterns = (
        ("local_user_path", r"/Users/"),
        ("bearer_token", r"Bearer\s+"),
        ("sk_api_key", r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{8,}"),
        ("internal_host", r"https?://|127\.0\.0\.1|\blocalhost\b"),
    )
    for label, pat in patterns:
        if re.search(pat, text):
            raise RuntimeError(f"Sanitization check failed on generated report: {label}")


def _telemetry_from_rows(rows: list[dict], prefix: str) -> dict:
    n = len(rows)
    steps = [int(r[f"{prefix}_loop_steps"]) for r in rows]
    wd_total_steps = [int(r[f"{prefix}_total_steps_with_watchdog"]) for r in rows]
    tcs = [int(r[f"{prefix}_tool_calls"]) for r in rows]
    max_obs = [int(r[f"{prefix}_max_obs_bytes"]) for r in rows]
    obs_gt16k = sum(int(r[f"{prefix}_obs_gt_16000_calls"]) for r in rows)
    total_calls = sum(tcs)
    pt = sum(int(r[f"{prefix}_loop_prompt_tokens"]) for r in rows) / n
    ct = sum(int(r[f"{prefix}_loop_cached_tokens"]) for r in rows) / n
    ot = sum(int(r[f"{prefix}_loop_completion_tokens"]) for r in rows) / n
    pt_wd = sum(int(r[f"{prefix}_total_prompt_tokens_with_watchdog"]) for r in rows) / n
    ct_wd = sum(int(r[f"{prefix}_total_cached_tokens_with_watchdog"]) for r in rows) / n
    ot_wd = sum(int(r[f"{prefix}_total_completion_tokens_with_watchdog"]) for r in rows) / n
    loop_usd = sum(float(r[f"{prefix}_loop_usd"]) for r in rows) / n
    total_usd = sum(float(r[f"{prefix}_total_usd_with_watchdog"]) for r in rows) / n

    dist_tc = {str(k): sum(1 for x in tcs if x == k) for k in sorted(set(tcs))}
    return {
        "n": n,
        "loop_steps_mean": round(sum(steps) / n, 2),
        "plus_branch_steps_mean": round(sum(wd_total_steps) / n, 2),
        "tool_calls_mean": round(sum(tcs) / n, 2),
        "tool_calls_histogram": dist_tc,
        "items_le_4_tool_rounds": sum(1 for x in tcs if x <= 4),
        "items_gt_4_tool_rounds": sum(1 for x in tcs if x > 4),
        "forced_final_count": sum(1 for r in rows if r[f"{prefix}_forced_final"]),
        "max_obs_bytes_observed": max(max_obs, default=0),
        "obs_gt_16000_calls": obs_gt16k,
        "total_tool_calls": total_calls,
        "loop_prompt_tokens_mean": round(pt, 1),
        "loop_cached_tokens_mean": round(ct, 1),
        "loop_completion_tokens_mean": round(ot, 1),
        "loop_kv_cache_pct": round(100.0 * ct / pt, 2) if pt > 0 else 0.0,
        "plus_branch_prompt_tokens_mean": round(pt_wd, 1),
        "plus_branch_cached_tokens_mean": round(ct_wd, 1),
        "plus_branch_completion_tokens_mean": round(ot_wd, 1),
        "plus_branch_kv_cache_pct": round(100.0 * ct_wd / pt_wd, 2) if pt_wd > 0 else 0.0,
        "loop_query_usd_per_item": round(loop_usd, 6),
        "plus_branch_query_usd_per_item": round(total_usd, 6),
    }


def _load_6r24k_wd_token_extras(tag: str, qids: list[str]) -> dict[str, tuple[int, int, int, int]]:
    """Recover exact per-item watchdog call counts and tokens from `runs/longmemeval-m/calls/<tag>/`."""
    cdir = C.CALLS_DIR / tag
    out: dict[str, tuple[int, int, int, int]] = {q: (0, 0, 0, 0) for q in qids}
    if not cdir.exists():
        return out
    by_q: dict[str, list[Path]] = collections.defaultdict(list)
    for fp in sorted(cdir.glob("*.json")):
        stem = fp.stem
        for sub in ("_premise_", "_omission_", "_revise_"):
            if sub in stem:
                by_q[stem.split(sub, 1)[0]].append(fp)
                break
    for q, files in by_q.items():
        if q not in out:
            continue
        st = 0
        pt = 0
        ct = 0
        ot = 0
        for fp in files:
            rec = json.loads(fp.read_text(encoding="utf-8"))
            u = rec.get("usage") or {}
            st += 1
            pt += int(u.get("prompt_tokens", 0) or 0)
            ct += int(
                (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                or u.get("prompt_cache_hit_tokens")
                or 0
            )
            ot += int(u.get("completion_tokens", 0) or 0)
        out[q] = (st, pt, ct, ot)
    return out


def build_matched_report(ledger: C.Ledger) -> dict:
    verify_frozen_files_untouched()
    splits = json.loads(C.SPLIT_FILE.read_text(encoding="utf-8"))
    holdout_120: list[str] = splits["holdout_120"]

    iter_rep = json.loads((C.REPORT_DIR / "lme_m_iter_dense_summary.json").read_text(encoding="utf-8"))
    unif_rep = json.loads((C.REPORT_DIR / "lme_m_unified_summary.json").read_text(encoding="utf-8"))
    iter_by_id = {x["id"]: x for x in iter_rep["per_item_holdout_120"]}

    # Load 4r16k matched predictions & grades
    m_pull_ds = E._load_jsonl_map(C.RUN_DIR / "preds_holdout120_matched4r16k_smash_pull_ds.jsonl")
    m_wd_ds = E._load_jsonl_map(C.RUN_DIR / "preds_holdout120_matched4r16k_smash_pull_watchdog_ds.jsonl")
    g_pull_ds = E._load_jsonl_map(C.RUN_DIR / "grades_holdout120_matched4r16k_smash_pull_ds.jsonl")
    g_wd_ds = E._load_jsonl_map(C.RUN_DIR / "grades_holdout120_matched4r16k_smash_pull_watchdog_ds.jsonl")

    m_pull_glm = E._load_jsonl_map(C.RUN_DIR / "preds_holdout120_matched4r16k_smash_pull_glm.jsonl")
    m_wd_glm = E._load_jsonl_map(C.RUN_DIR / "preds_holdout120_matched4r16k_smash_pull_watchdog_glm.jsonl")
    g_pull_glm = E._load_jsonl_map(C.RUN_DIR / "grades_holdout120_matched4r16k_smash_pull_glm.jsonl")
    g_wd_glm = E._load_jsonl_map(C.RUN_DIR / "grades_holdout120_matched4r16k_smash_pull_watchdog_glm.jsonl")

    # Load primary 6r24k predictions & grades (read-only) to commit full per-item provenance
    p6_pull_ds = E._load_jsonl_map(C.RUN_DIR / "preds_holdout120_smash_pull_ds.jsonl")
    p6_wd_ds = E._load_jsonl_map(C.RUN_DIR / "preds_holdout120_smash_pull_watchdog_ds.jsonl")
    g6_pull_ds = E._load_jsonl_map(C.RUN_DIR / "grades_holdout120_smash_pull_ds.jsonl")
    g6_wd_ds = E._load_jsonl_map(C.RUN_DIR / "grades_holdout120_smash_pull_watchdog_ds.jsonl")

    p6_pull_glm = E._load_jsonl_map(C.RUN_DIR / "preds_holdout120_smash_pull_glm.jsonl")
    p6_wd_glm = E._load_jsonl_map(C.RUN_DIR / "preds_holdout120_smash_pull_watchdog_glm.jsonl")
    g6_wd_glm = E._load_jsonl_map(C.RUN_DIR / "grades_holdout120_smash_pull_watchdog_glm.jsonl")

    wd6_tok_ds = _load_6r24k_wd_token_extras("holdout120_smash_pull_watchdog_ds", holdout_120)
    wd6_tok_glm = _load_6r24k_wd_token_extras("holdout120_smash_pull_watchdog_glm", holdout_120)

    per_item_rows: list[dict] = []
    for q in holdout_120:
        it_row = iter_by_id[q]
        cat = "abstention" if "_abs" in q else it_row["question_type"]

        # 4r16k DS & GLM
        mp_d = m_pull_ds[q]
        mw_d = m_wd_ds[q]
        mp_g = m_pull_glm[q]
        mw_g = m_wd_glm[q]
        assert mp_d["max_obs_bytes"] <= MATCHED_MAX_OBS_BYTES
        assert mp_g["max_obs_bytes"] <= MATCHED_MAX_OBS_BYTES
        assert mp_d["tool_calls"] <= MATCHED_MAX_TOOL_ROUNDS
        assert mp_g["tool_calls"] <= MATCHED_MAX_TOOL_ROUNDS

        # 6r24k DS & GLM
        p6_d = p6_pull_ds[q]
        w6_d = p6_wd_ds[q]
        p6_g = p6_pull_glm[q]
        w6_g = p6_wd_glm[q]
        wd6_st_d, wd6_pt_d, wd6_ct_d, wd6_ot_d = wd6_tok_ds[q]
        wd6_st_g, wd6_pt_g, wd6_ct_g, wd6_ot_g = wd6_tok_glm[q]

        p6_d_obs = [int(t.get("obs_bytes", 0)) for t in p6_d.get("trace", [])]
        p6_g_obs = [int(t.get("obs_bytes", 0)) for t in p6_g.get("trace", [])]

        per_item_rows.append(
            {
                "id": q,
                "category": cat,
                "question_type": it_row["question_type"],
                "is_abs": bool("_abs" in q),
                # Cap-matched 4r/16k DS
                "m4_ds_loop_score": int(g_pull_ds[q]["score"]),
                "m4_ds_watchdog_score": int(g_wd_ds[q]["score"]),
                "m4_ds_loop_steps": int(mp_d["steps"]),
                "m4_ds_total_steps_with_watchdog": int(mp_d["steps"]) + int(mw_d.get("wd_steps", 0)),
                "m4_ds_tool_calls": int(mp_d["tool_calls"]),
                "m4_ds_forced_final": bool(mp_d.get("forced_final", False)),
                "m4_ds_max_obs_bytes": int(mp_d["max_obs_bytes"]),
                "m4_ds_obs_gt_16000_calls": sum(1 for t in mp_d["trace"] if int(t["obs_bytes"]) > MATCHED_MAX_OBS_BYTES),
                "m4_ds_loop_prompt_tokens": int(mp_d["prompt_tokens"]),
                "m4_ds_loop_cached_tokens": int(mp_d["cached_tokens"]),
                "m4_ds_loop_completion_tokens": int(mp_d["completion_tokens"]),
                "m4_ds_total_prompt_tokens_with_watchdog": int(mp_d["prompt_tokens"]) + int(mw_d.get("wd_prompt_tokens", 0)),
                "m4_ds_total_cached_tokens_with_watchdog": int(mp_d["cached_tokens"]) + int(mw_d.get("wd_cached_tokens", 0)),
                "m4_ds_total_completion_tokens_with_watchdog": int(mp_d["completion_tokens"]) + int(mw_d.get("wd_completion_tokens", 0)),
                "m4_ds_loop_usd": round(float(mp_d["usd"]), 8),
                "m4_ds_total_usd_with_watchdog": round(float(mw_d["total_usd"]), 8),
                "m4_ds_watchdog_triggered": bool(mw_d["triggered"]),
                "m4_ds_watchdog_edited": bool(mw_d["edited"]),
                # Cap-matched 4r/16k GLM
                "m4_glm_loop_score": int(g_pull_glm[q]["score"]),
                "m4_glm_watchdog_score": int(g_wd_glm[q]["score"]),
                "m4_glm_loop_steps": int(mp_g["steps"]),
                "m4_glm_total_steps_with_watchdog": int(mp_g["steps"]) + int(mw_g.get("wd_steps", 0)),
                "m4_glm_tool_calls": int(mp_g["tool_calls"]),
                "m4_glm_forced_final": bool(mp_g.get("forced_final", False)),
                "m4_glm_max_obs_bytes": int(mp_g["max_obs_bytes"]),
                "m4_glm_obs_gt_16000_calls": sum(1 for t in mp_g["trace"] if int(t["obs_bytes"]) > MATCHED_MAX_OBS_BYTES),
                "m4_glm_loop_prompt_tokens": int(mp_g["prompt_tokens"]),
                "m4_glm_loop_cached_tokens": int(mp_g["cached_tokens"]),
                "m4_glm_loop_completion_tokens": int(mp_g["completion_tokens"]),
                "m4_glm_total_prompt_tokens_with_watchdog": int(mp_g["prompt_tokens"]) + int(mw_g.get("wd_prompt_tokens", 0)),
                "m4_glm_total_cached_tokens_with_watchdog": int(mp_g["cached_tokens"]) + int(mw_g.get("wd_cached_tokens", 0)),
                "m4_glm_total_completion_tokens_with_watchdog": int(mp_g["completion_tokens"]) + int(mw_g.get("wd_completion_tokens", 0)),
                "m4_glm_loop_usd": round(float(mp_g["usd"]), 8),
                "m4_glm_total_usd_with_watchdog": round(float(mw_g["total_usd"]), 8),
                "m4_glm_watchdog_triggered": bool(mw_g["triggered"]),
                "m4_glm_watchdog_edited": bool(mw_g["edited"]),
                # Primary 6r/24k DS & GLM per-item provenance
                "p6_ds_loop_score": int(g6_pull_ds[q]["score"]),
                "p6_ds_watchdog_score": int(g6_wd_ds[q]["score"]),
                "p6_ds_loop_steps": int(p6_d["steps"]),
                "p6_ds_total_steps_with_watchdog": int(p6_d["steps"]) + wd6_st_d,
                "p6_ds_tool_calls": int(p6_d["tool_calls"]),
                "p6_ds_forced_final": bool(p6_d.get("forced_final", False)),
                "p6_ds_max_obs_bytes": max(p6_d_obs, default=0),
                "p6_ds_obs_gt_16000_calls": sum(1 for b in p6_d_obs if b > MATCHED_MAX_OBS_BYTES),
                "p6_ds_loop_prompt_tokens": int(p6_d["prompt_tokens"]),
                "p6_ds_loop_cached_tokens": int(p6_d["cached_tokens"]),
                "p6_ds_loop_completion_tokens": int(p6_d["completion_tokens"]),
                "p6_ds_total_prompt_tokens_with_watchdog": int(p6_d["prompt_tokens"]) + wd6_pt_d,
                "p6_ds_total_cached_tokens_with_watchdog": int(p6_d["cached_tokens"]) + wd6_ct_d,
                "p6_ds_total_completion_tokens_with_watchdog": int(p6_d["completion_tokens"]) + wd6_ot_d,
                "p6_ds_loop_usd": round(float(p6_d["usd"]), 8),
                "p6_ds_total_usd_with_watchdog": round(float(w6_d["total_usd"]), 8),
                "p6_glm_watchdog_score": int(g6_wd_glm[q]["score"]),
                "p6_glm_loop_steps": int(p6_g["steps"]),
                "p6_glm_total_steps_with_watchdog": int(p6_g["steps"]) + wd6_st_g,
                "p6_glm_tool_calls": int(p6_g["tool_calls"]),
                "p6_glm_forced_final": bool(p6_g.get("forced_final", False)),
                "p6_glm_max_obs_bytes": max(p6_g_obs, default=0),
                "p6_glm_obs_gt_16000_calls": sum(1 for b in p6_g_obs if b > MATCHED_MAX_OBS_BYTES),
                "p6_glm_loop_prompt_tokens": int(p6_g["prompt_tokens"]),
                "p6_glm_loop_cached_tokens": int(p6_g["cached_tokens"]),
                "p6_glm_loop_completion_tokens": int(p6_g["completion_tokens"]),
                "p6_glm_total_prompt_tokens_with_watchdog": int(p6_g["prompt_tokens"]) + wd6_pt_g,
                "p6_glm_total_cached_tokens_with_watchdog": int(p6_g["cached_tokens"]) + wd6_ct_g,
                "p6_glm_total_completion_tokens_with_watchdog": int(p6_g["completion_tokens"]) + wd6_ot_g,
                "p6_glm_loop_usd": round(float(p6_g["usd"]), 8),
                "p6_glm_total_usd_with_watchdog": round(float(w6_g["total_usd"]), 8),
                # Reference baselines
                "iter_dense_4r16k_ds_score": int(it_row["ds"]["score"]),
                "iter_dense_4r16k_ds_steps": int(it_row["ds"]["steps"]),
                "iter_dense_4r16k_ds_tool_calls": int(it_row["ds"]["tool_calls"]),
                "iter_dense_4r16k_glm_score": int(it_row["glm"]["score"]),
                "iter_dense_4r16k_glm_steps": int(it_row["glm"]["steps"]),
                "iter_dense_4r16k_glm_tool_calls": int(it_row["glm"]["tool_calls"]),
                "flat_m0_fts5_16k_ds_score": int(it_row["baseline_grades"]["flat_m0_fts5_16k_ds"]),
                "dense_hybrid_m0_16k_ds_score": int(it_row["baseline_grades"]["dense_hybrid_m0_16k_ds"]),
                "flat_m0_fts5_16k_glm_score": int(it_row["baseline_grades"]["flat_m0_fts5_16k_glm"]),
                "dense_hybrid_m0_16k_glm_score": int(it_row["baseline_grades"]["dense_hybrid_m0_16k_glm"]),
            }
        )

    # Paired statistical tests
    def _vec(field: str) -> dict[str, int]:
        return {r["id"]: int(r[field]) for r in per_item_rows}

    ds_pull_sum = E.summarize_arm(holdout_120, m_pull_ds, g_pull_ds)
    ds_wd_sum = E.summarize_arm(holdout_120, m_wd_ds, g_wd_ds)
    glm_pull_sum = E.summarize_arm(holdout_120, m_pull_glm, g_pull_glm)
    glm_wd_sum = E.summarize_arm(holdout_120, m_wd_glm, g_wd_glm)

    m4_ds_tel = _telemetry_from_rows(per_item_rows, "m4_ds")
    m4_glm_tel = _telemetry_from_rows(per_item_rows, "m4_glm")
    p6_ds_tel = _telemetry_from_rows(per_item_rows, "p6_ds")
    p6_glm_tel = _telemetry_from_rows(per_item_rows, "p6_glm")

    iter_ds_pt = float(iter_rep["deepseek_flash"]["holdout_120"]["pareto_telemetry"]["prompt_tokens_mean"])
    iter_glm_pt = float(iter_rep["glm53_flash_cross_family"]["holdout_120"]["pareto_telemetry"]["prompt_tokens_mean"])

    # Cross-check primary 6r24k against frozen unified summary
    assert p6_ds_tel["tool_calls_mean"] == unif_rep["stage2_holdout120_deepseek"]["overall_120"]["smash_pull"]["mean_tool_calls"]
    assert p6_ds_tel["loop_prompt_tokens_mean"] == unif_rep["stage2_holdout120_deepseek"]["overall_120"]["smash_pull"]["mean_prompt_tokens"]

    report = {
        "experiment": "LongMemEval-M Cap-Matched 4-Round, 16,000 B/Page Zero-Embedding SMASH Control",
        "version": VERSION,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_integrity_verified": True,
        "go_main_sha256": C.go_main_sha(),
        "go_main_intact": C.go_main_ok(),
        "judge_model": C.JUDGE,
        "zero_embeddings": True,
        "write_time_llm_usd": 0.0,
        "recipe": {
            "max_tool_rounds": MATCHED_MAX_TOOL_ROUNDS,
            "max_llm_steps": MATCHED_MAX_LLM_STEPS,
            "max_obs_bytes": MATCHED_MAX_OBS_BYTES,
            "no_step0_final": True,
            "matched_baseline": "iter_dense_m0 (MAX_TOOL_ROUNDS=4, READ_SESSION_MAX_BYTES=16000)",
        },
        "deepseek_flash": {
            "model": C.DS,
            "n": len(holdout_120),
            "smash_pull_4r16k": ds_pull_sum,
            "smash_pull_watchdog_4r16k": ds_wd_sum,
            "telemetry_4r16k": {
                **m4_ds_tel,
                "prompt_token_reduction_vs_iter_dense_loop_pct": round(
                    100.0 * (1.0 - m4_ds_tel["loop_prompt_tokens_mean"] / iter_ds_pt), 2
                ),
                "prompt_token_reduction_vs_iter_dense_plus_branch_pct": round(
                    100.0 * (1.0 - m4_ds_tel["plus_branch_prompt_tokens_mean"] / iter_ds_pt), 2
                ),
            },
            "paired_tests_120": {
                "smash_4r16k_loop_vs_iter_dense_m0": {
                    "mcnemar": C.paired_mcnemar(_vec("m4_ds_loop_score"), _vec("iter_dense_4r16k_ds_score")),
                    "bootstrap": C.paired_bootstrap_ci(_vec("m4_ds_loop_score"), _vec("iter_dense_4r16k_ds_score")),
                },
                "smash_4r16k_watchdog_vs_iter_dense_m0": {
                    "mcnemar": C.paired_mcnemar(_vec("m4_ds_watchdog_score"), _vec("iter_dense_4r16k_ds_score")),
                    "bootstrap": C.paired_bootstrap_ci(_vec("m4_ds_watchdog_score"), _vec("iter_dense_4r16k_ds_score")),
                },
                "smash_4r16k_watchdog_vs_oneshot_dense_m0": {
                    "mcnemar": C.paired_mcnemar(_vec("m4_ds_watchdog_score"), _vec("dense_hybrid_m0_16k_ds_score")),
                    "bootstrap": C.paired_bootstrap_ci(_vec("m4_ds_watchdog_score"), _vec("dense_hybrid_m0_16k_ds_score")),
                },
                "smash_4r16k_watchdog_vs_primary_6r24k_watchdog": {
                    "mcnemar": C.paired_mcnemar(_vec("m4_ds_watchdog_score"), _vec("p6_ds_watchdog_score")),
                    "bootstrap": C.paired_bootstrap_ci(_vec("m4_ds_watchdog_score"), _vec("p6_ds_watchdog_score")),
                },
            },
        },
        "glm53_flash": {
            "model": C.GLM,
            "n": len(holdout_120),
            "smash_pull_4r16k": glm_pull_sum,
            "smash_pull_watchdog_4r16k": glm_wd_sum,
            "telemetry_4r16k": {
                **m4_glm_tel,
                "prompt_token_reduction_vs_iter_dense_loop_pct": round(
                    100.0 * (1.0 - m4_glm_tel["loop_prompt_tokens_mean"] / iter_glm_pt), 2
                ),
                "prompt_token_reduction_vs_iter_dense_plus_branch_pct": round(
                    100.0 * (1.0 - m4_glm_tel["plus_branch_prompt_tokens_mean"] / iter_glm_pt), 2
                ),
            },
            "paired_tests_120": {
                "smash_4r16k_loop_vs_iter_dense_m0": {
                    "mcnemar": C.paired_mcnemar(_vec("m4_glm_loop_score"), _vec("iter_dense_4r16k_glm_score")),
                    "bootstrap": C.paired_bootstrap_ci(_vec("m4_glm_loop_score"), _vec("iter_dense_4r16k_glm_score")),
                },
                "smash_4r16k_watchdog_vs_iter_dense_m0": {
                    "mcnemar": C.paired_mcnemar(_vec("m4_glm_watchdog_score"), _vec("iter_dense_4r16k_glm_score")),
                    "bootstrap": C.paired_bootstrap_ci(_vec("m4_glm_watchdog_score"), _vec("iter_dense_4r16k_glm_score")),
                },
                "smash_4r16k_watchdog_vs_oneshot_dense_m0": {
                    "mcnemar": C.paired_mcnemar(_vec("m4_glm_watchdog_score"), _vec("dense_hybrid_m0_16k_glm_score")),
                    "bootstrap": C.paired_bootstrap_ci(_vec("m4_glm_watchdog_score"), _vec("dense_hybrid_m0_16k_glm_score")),
                },
                "smash_4r16k_watchdog_vs_primary_6r24k_watchdog": {
                    "mcnemar": C.paired_mcnemar(_vec("m4_glm_watchdog_score"), _vec("p6_glm_watchdog_score")),
                    "bootstrap": C.paired_bootstrap_ci(_vec("m4_glm_watchdog_score"), _vec("p6_glm_watchdog_score")),
                },
            },
        },
        "primary_6r24k_telemetry": {
            "deepseek_flash": {
                **p6_ds_tel,
                "prompt_token_reduction_vs_iter_dense_loop_pct": round(
                    100.0 * (1.0 - p6_ds_tel["loop_prompt_tokens_mean"] / iter_ds_pt), 2
                ),
                "prompt_token_reduction_vs_iter_dense_plus_branch_pct": round(
                    100.0 * (1.0 - p6_ds_tel["plus_branch_prompt_tokens_mean"] / iter_ds_pt), 2
                ),
            },
            "glm53_flash": {
                **p6_glm_tel,
                "prompt_token_reduction_vs_iter_dense_loop_pct": round(
                    100.0 * (1.0 - p6_glm_tel["loop_prompt_tokens_mean"] / iter_glm_pt), 2
                ),
                "prompt_token_reduction_vs_iter_dense_plus_branch_pct": round(
                    100.0 * (1.0 - p6_glm_tel["plus_branch_prompt_tokens_mean"] / iter_glm_pt), 2
                ),
            },
        },
        "spend_ledger": ledger.spend_summary(),
        "per_item_holdout_120": per_item_rows,
    }

    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    _check_sanitization(rendered)
    REPORT_OUT.write_text(rendered, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LongMemEval-M Cap-Matched 4r/16kB SMASH Control")
    ap.add_argument("cmd", choices=["dry-check", "run-all", "report"])
    ap.add_argument("--live", action="store_true", help="Enable live API calls (default $0 dry mode)")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    args = ap.parse_args(argv)

    verify_frozen_files_untouched()
    ledger = C.Ledger(path=MATCHED_LEDGER_PATH, cap=HARD_CAP_USD, dry=not args.live)

    if args.cmd == "dry-check":
        print("OK: frozen integrity verified, dry=True enforced, 4r/16kB contract ready.")
        return 0

    splits = json.loads(C.SPLIT_FILE.read_text(encoding="utf-8"))
    qids = splits["holdout_120"]
    items = C.load_lme_m_items()

    if args.cmd == "run-all":
        for model in (C.DS, C.GLM):
            p_pull = run_matched_arm("smash_pull", model, qids, items, ledger, workers=args.workers)
            p_wd = run_matched_arm(
                "smash_pull_watchdog",
                model,
                qids,
                items,
                ledger,
                workers=args.workers,
                pull_preds=p_pull,
            )
            judge_matched_arm("smash_pull", model, qids, items, p_pull, ledger, workers=args.workers)
            judge_matched_arm("smash_pull_watchdog", model, qids, items, p_wd, ledger, workers=args.workers)
        rep = build_matched_report(ledger)
        print(
            json.dumps(
                {
                    "ds_loop": rep["deepseek_flash"]["smash_pull_4r16k"]["accuracy"],
                    "ds_watchdog": rep["deepseek_flash"]["smash_pull_watchdog_4r16k"]["accuracy"],
                    "ds_telemetry": rep["deepseek_flash"]["telemetry_4r16k"],
                    "glm_loop": rep["glm53_flash"]["smash_pull_4r16k"]["accuracy"],
                    "glm_watchdog": rep["glm53_flash"]["smash_pull_watchdog_4r16k"]["accuracy"],
                    "glm_telemetry": rep["glm53_flash"]["telemetry_4r16k"],
                    "spend": rep["spend_ledger"]["settled_usd"],
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "report":
        rep = build_matched_report(ledger)
        print("Wrote", REPORT_OUT, "settled_usd=", rep["spend_ledger"]["settled_usd"])
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
