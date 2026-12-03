"""Freeze the Stage 2 pre-registration ($0; must run BEFORE any test_challenge / test_normal call).

  python -I prereg.py   -> experiments/appworld-stage1/reports/stage2_prereg.json (+ reports/stage2_cc21_loo_train90.json)

Contents: code SHA256, arm definitions, online round schedule (task lists + hashes), primary / secondary endpoints,
statistics (exact two-sided McNemar, Holm-Bonferroni family), budget rules, and the cc v2.1 leave-one-out result on
train 90 (the only validation of cc v2.1; no dev / test data used). Refuses to overwrite an existing file.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s2env  # noqa: E402

s2env.setup()
import arms2  # noqa: E402
import cc21  # noqa: E402
import index as ix  # noqa: E402
import run2  # noqa: E402

REPORTS = s2env.S1 / "reports"


def loo():
    ids = [l.strip() for l in (ix.DATA / "datasets" / "train.txt").read_text().splitlines() if l.strip()]
    gold = {t: ("query" if json.loads((ix.DATA / "tasks" / t / "ground_truth" / "answer.json").read_text()) is not None else "action")
            for t in ids}   # train labels only
    instr = {t: json.loads((ix.DATA / "tasks" / t / "specs.json").read_text())["instruction"] for t in ids}
    E = arms2.load_jsonl(arms2.INDEX1 / "E_train_v2.jsonl")
    pm = arms2.PledgeMemV21("test_challenge", "none", 0, "train-only")
    return cc21.loo_train90(E, gold, instr, verify=pm.verify)


def main():
    out = REPORTS / "stage2_prereg.json"
    assert not out.exists(), f"{out} is frozen; refusing to overwrite"
    L = loo()
    (REPORTS / "stage2_cc21_loo_train90.json").write_text(json.dumps(L, indent=1))
    sched = {s: arms2.schedule(s) for s in s2env.SPLITS}
    fam = []
    for s in ("tc", "tn"):
        fam += [f"{s}:bm25_online_vs_nomem", f"{s}:wikitrace_online_vs_nomem", f"{s}:pledgemem_online_vs_bm25_online",
                f"{s}:pledgemem_online_vs_wikitrace_online", f"{s}:pledgemem_online_vs_pledgemem_trainonly"]
    fam.insert(5, "tn:pledgemem_online_vs_nomem")
    pr = {
        "title": "AppWorld Stage 2 pre-registration (TC 417 + TN 168, Option C, 100% catsco/deepseek-flash)",
        "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "frozen_before_any_test_call": True,
        "models": {"llm": "catsco/deepseek-flash via http://127.0.0.1:3425/v1 (only LLM)",
                   "embedding": "openai/text-embedding-3-small (bm25+dense, wikitrace retrieval)"},
        "generation": {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 4096, "max_steps": 50,
                       "appworld_random_seed": 100, "scaffold": "official simplified_react_code_agent re-implementation (agent.py)"},
        "evaluator": "official appworld.evaluator.evaluate_dataset (appworld==0.1.3.post1)",
        "budget": {"ledger": "runs/appworld-stage2/ledger_stage2.jsonl (every LLM + embedding call incl. WikiTrace write-side distillation)",
                   "hard_cap_usd": s2env.HARD_CAP, "new_calls_refused_at_usd": s2env.STOP_AT,
                   "step3_gate": f"a Step 3 arm starts only if spent + projected arm cost (measured per-task cost of the matching "
                                 f"Step 1/2 arm x1.25) < ${s2env.STEP3_GATE:.2f}; otherwise skipped",
                   "price_usd_per_M": {"catsco/deepseek-flash": {"input": 0.15, "output": 0.6, "cache_read": 0.003},
                                       "openai/text-embedding-3-small": {"input": 0.02}}},
        "memory_sources": {"train": "train 90 No-Mem episodes s1_nomem_train (runs/appworld-stage1, official train labels allowed)",
                           "online": "this run's own earlier-round episodes; status only self_reported_success / self_reported_fail / incomplete "
                                     "from the agent's own complete_task call; ZERO evaluator labels, no ground_truth/ reads"},
        "online_schedule": {"rule": "6 contiguous rounds in official dataset file order; identical for every online arm; round r memory = "
                                    "train 90 + episodes of rounds < r of the same run; memory frozen within a round",
                            "rounds": {s: [len(r) for r in v] for s, v in sched.items()},
                            "tasks": sched,
                            "sha256": {s: hashlib.sha256(json.dumps(v).encode()).hexdigest() for s, v in sched.items()}},
        "arms": {
            "s2_nomem_{tc,tn}": "No-Mem rep1",
            "s2_bm25_online_{tc,tn}": "BM25 + dense (text-embedding-3-small) RRF over train-90 diary/trajectory chunks + online chunks; "
                                      "<=5000 chars injected once at task start",
            "s2_wikitrace_online_{tc,tn}": "WikiTrace-style: train-90 distilled insights + insights distilled (catsco/deepseek-flash, "
                                           "logged write cost) from earlier-round episodes with self-reported outcome; hybrid retrieval, "
                                           "<=5000 chars at task start + show_past_trajectory(traj_id, step) drill-down over train + online trajectories",
            "s2_pledgemem_online_{tc,tn}": "PledgeMem v2.1: D + typed E (precondition, auth_convention, pagination, handle_flow, consequence, "
                                           "completion_convention) from train 90 + earlier rounds, $0 write LLM, deterministic anchor/hash/schema "
                                           "source verification, intra-session 4xx backtrace + handle_flow provenance; cc v2.1 abstain rule",
            "s2_nomem_rep2_{tc,tn}": "No-Mem replicate 2 (noise floor) [Step 3, budget-gated]",
            "s2_pledgemem_trainonly_{tc,tn}": "PledgeMem v2.1 with train-90 memory only [Step 3, budget-gated]"},
        "cc_v21": {"rule": cc21.__doc__.strip(), "MIN_SUPPORT": cc21.MIN_SUPPORT, "MIN_AGREE": cc21.MIN_AGREE,
                   "validation": "leave-one-out on train 90 only ($0); no dev/test tuning",
                   "loo_train90": L["loo"], "leave_scenario_out_train90": L["leave_scenario_out"],
                   "full": "experiments/appworld-stage1/reports/stage2_cc21_loo_train90.json"},
        "endpoints": {
            "primary": {"id": "tc:pledgemem_online_vs_nomem", "metric": "official task success (TGC) on test_challenge 417",
                        "test": "exact two-sided McNemar on paired task outcomes", "alpha": 0.05},
            "secondary_family_holm": {"tests": fam, "test": "exact two-sided McNemar", "correction": "Holm-Bonferroni over the family, alpha 0.05",
                                      "note": "comparisons whose arm was not run (budget gate) are dropped from the family and reported as not run"},
            "descriptive": ["SGC (official)", "lenient TGC (all failures labelled no_op_pass)", "difficulty-stratified TGC (metadata difficulty 1/2/3)",
                            "combined 585 TGC", "No-Mem rep2 vs rep1 flips (noise floor)", "online per-round TGC curve",
                            "mean interactions, injected chars, input/cached/output tokens, USD (write + read) per arm",
                            "401 / 422 / pagination-miss / answer-mismatch / no_op_pass diagnostics, PledgeMem mechanism counters"]},
        "dryrun": {"script": "experiments/appworld-stage2/dryrun2.py ($0, stubbed gateway, recorded dev episodes, checks only that code runs)"},
        "code_sha256": run2.code_hashes(),
    }
    out.write_text(json.dumps(pr, indent=1, ensure_ascii=False))
    out.chmod(0o444)
    print(json.dumps({"loo": L["loo"], "leave_scenario_out": L["leave_scenario_out"], "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}, indent=1))


if __name__ == "__main__":
    main()
