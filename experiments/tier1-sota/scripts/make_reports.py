#!/usr/bin/env python3
"""Build the final Tier-1 SOTA-push reports ($0, offline) from runs/sota-push/*.jsonl into experiments/tier1-sota/."""
from __future__ import annotations

import collections
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sp_lib as sp  # noqa: E402

ROOT = sp.ROOT
DEST = ROOT / "experiments" / "tier1-sota"
PAR = ROOT / "runs" / "official-parity"
L = sp.load_jsonl


def by(path, key, val="score"):
    return {r[key]: r[val] for r in L(path)}


def acc(k, n):
    return {"correct": k, "n": n, "accuracy": round(k / n, 4) if n else None, "wilson95": sp.wilson_ci(k, n)}


# ------------------------------------------------------------------ LoCoMo-Plus (Phase 1a)
def plus_report():
    import plus_common as pc
    import run_plus as rp
    held = pc.corpus()["heldout"]
    arms = {}
    for arm in ("e2r", "br4o", "brmini"):
        P = {r["cid"]: r for r in L(HERE / f"preds_plus_{arm}.jsonl")}
        G = {r["cid"]: r for r in L(HERE / f"grades_plus_{arm}.jsonl")}
        arms[arm] = rp.summarize(arm, P, G, held)
        cc = collections.Counter()
        for c in held:
            k = "cue_in_ctx" if P[c]["cue_in_ctx"] else "cue_missing"
            cc[k + "_n"] += 1
            cc[k + "_correct"] += G[c]["score"]
        arms[arm]["by_cue_presence"] = dict(cc)
    plainP = {r["cid"]: r for r in L(HERE / "preds_plus_br4o_plain.jsonl")}
    plainG = by(HERE / "grades_plus_br4o_plain.jsonl", "cid")
    w = [plainP[c]["reply_words"] for c in held]
    arms["br4o_plain"] = {"arm": "br4o_plain (Branch gpt-4o evidence reused + Step 7 plain reader)", **acc(sum(plainG[c] for c in held), len(held)),
                          "reply_words": {"mean": round(statistics.mean(w), 1), "median": statistics.median(w), "max": max(w)}}
    st7 = by(PAR / "grades_locomo_plus_401_gpt4o.jsonl", "case_id")
    st7p = {r["case_id"]: r for r in L(PAR / "preds_locomo_plus_401_gpt4o.jsonl")}
    w7 = [len(st7p[c]["answer"].split()) for c in held]
    arch = {r["case_id"]: r["score"] for r in L(PAR / "grades_locomo_plus_archived80_gpt4o.jsonl") if r["arm"] == "archived_branch_only"}
    G = {a: by(HERE / f"grades_plus_{a}.jsonl", "cid") for a in ("e2r", "br4o", "brmini")}
    s7 = {c: st7[c] for c in held}
    k4 = sum(G["br4o"][c] for c in held)
    return {
        "experiment": "Tier-1 SOTA push, Phase 1a: LoCoMo-Plus heldout-80 dev pilot (2x2 recall x use + controller selection)",
        "split": "heldout-80 (dev: archived Branch was run and inspected here)",
        "reader_model": sp.GPT4O, "judge": sp.GPT4O + " exact upstream PROMPT_TEMPLATES['Cognitive']",
        "reader_template": "evidence-first-v1 (Phase 1a ran before the single LME-triggered template revision)",
        "two_by_two": {
            "E2 8kB + Step7 plain reader (Step 7 baseline)": acc(sum(s7.values()), 80),
            "E2 8kB + evidence-first reader (e2r)": acc(sum(G["e2r"][c] for c in held), 80),
            "Branch(gpt-4o) + Step7 plain reader (br4o_plain)": acc(sum(plainG[c] for c in held), 80),
            "Branch(gpt-4o) + evidence-first reader (br4o)": acc(k4, 80),
            "Branch(gpt-4o-mini) + evidence-first reader (brmini)": acc(sum(G["brmini"][c] for c in held), 80),
        },
        "arms": arms,
        "step7_baseline_reply_words": {"mean": round(statistics.mean(w7), 1), "median": statistics.median(w7), "max": max(w7)},
        "paired_mcnemar": {
            "br4o_vs_e2r": sp.paired_mcnemar(G["br4o"], G["e2r"]),
            "br4o_vs_step7_e2": sp.paired_mcnemar(G["br4o"], s7),
            "e2r_vs_step7_e2": sp.paired_mcnemar(G["e2r"], s7),
            "br4o_vs_brmini": sp.paired_mcnemar(G["br4o"], G["brmini"]),
            "br4o_vs_archived_deepseek_branch_only_rejudged_gpt4o": sp.paired_mcnemar(G["br4o"], arch),
        },
        "archived_deepseek_branch_only_gpt4o_rejudge": acc(sum(arch.values()), len(arch)),
        "gates": {"go": ">= 44/80", "kill": "< 38/80", "observed_best": f"{k4}/80 (br4o)",
                  "decision": "KILL - Plus Phase 2 (321 unseen) NOT run; no API call was made on any of the 321 Branch-unseen questions",
                  "controller_rule": "mini within <=3 questions of 4o? " + str(abs(k4 - sum(G['brmini'][c] for c in held)) <= 3)},
        "diagnosis": ("Use lever works: with the cue in context the evidence-first reader answers 28/47 (E2) and 36/52 (Branch) correctly. "
                      "Recall lever failed in the port: Branch(gpt-4o) raised cue-in-context only 58.75% -> 65.0% and selected the cue "
                      "in 25/80 cases; the archived deepseek Branch (different search backend: Pi/Obelisk window reader, 8 kB windows) "
                      "scored 53/80 on the same 80 under the same gpt-4o judge (paired McNemar p=0.0015 vs br4o)."),
    }


# ------------------------------------------------------------------ LongMemEval-S (Phase 1b + 3)
def lme_report():
    import lme_common as lc
    seen, unseen = lc.splits()
    allq = seen + unseen
    groups = ("knowledge-update", "temporal-reasoning", "multi-session", "single-session-user",
              "single-session-assistant", "single-session-preference", "abstention")

    def summ(m, ids):
        c = collections.defaultdict(lambda: [0, 0])
        for q in ids:
            c[lc.group_of(q)][0] += 1
            c[lc.group_of(q)][1] += m[q]
        k = sum(m[q] for q in ids)
        return {**acc(k, len(ids)), "by_group": {g: {"correct": c[g][1], "n": c[g][0]} for g in groups if c[g][0]}}

    st4 = {t: by(PAR / f"grades_lme500_{t}.jsonl", "question_id") for t in ("e2_gpt4o", "opta_gpt4o", "e2_ds", "opta_ds")}
    dev = {}
    for tag, path in (("v1/e2r", HERE / "v1_reader/grades_lme_e2r.jsonl"), ("v1/optav2r", HERE / "v1_reader/grades_lme_optav2r.jsonl"),
                      ("v2/e2r", HERE / "grades_lme_e2r.jsonl"), ("v2/optav2r", HERE / "grades_lme_optav2r.jsonl"),
                      ("v2/selbr_optav2r_mini", HERE / "grades_lme_selbr_optav2r_mini.jsonl")):
        m = by(path, "question_id")
        dev[tag] = summ(m, seen)
    G = by(HERE / "grades_lme_optav2r.jsonl", "question_id")
    P = {r["question_id"]: r for r in L(HERE / "preds_lme_optav2r.jsonl")}
    sel = {r["question_id"]: r for r in L(HERE / "preds_lme_selbr_optav2r_mini.jsonl")}
    pops = {}
    for name, ids in (("seen254_dev", seen), ("unseen246_second_use_holdout", unseen), ("full500", allq)):
        pops[name] = {"tier1_optav2r_evidence_first_v2": summ(G, ids),
                      "step4_e2_gpt4o_baseline": summ(st4["e2_gpt4o"], ids),
                      "step4_optA_gpt4o": summ(st4["opta_gpt4o"], ids),
                      "step4_e2_deepseek_tier2": summ(st4["e2_ds"], ids),
                      "mcnemar_vs_step4_e2_gpt4o": sp.paired_mcnemar({q: G[q] for q in ids}, {q: st4["e2_gpt4o"][q] for q in ids}),
                      "mcnemar_vs_step4_optA_gpt4o": sp.paired_mcnemar({q: G[q] for q in ids}, {q: st4["opta_gpt4o"][q] for q in ids})}
    full = pops["full500"]["tier1_optav2r_evidence_first_v2"]
    cited = sum(P[q]["citation"]["cited"] for q in allq)
    valid = sum(P[q]["citation"]["valid"] for q in allq)
    return {
        "experiment": "Tier-1 SOTA push, Phase 1b (dev seen-254) + Phase 3 (frozen run on unseen-246 second-use holdout): LongMemEval-S",
        "reader": sp.GPT4O + " evidence-first-v2, json_object, max_tokens 1000", "judge": sp.GPT4O + " official evaluate_qa.py prompts",
        "frozen_config": "experiments/tier1-sota/freeze_lme.json (committed 062c2a30 before any unseen-246 call)",
        "rank_k_audit_seen254": json.loads((HERE / "p0_k_audit.json").read_text()),
        "phase1b_dev_seen254": dev,
        "phase1b_selbr_triggered": sum(1 for q in seen if sel[q].get("triggered")),
        "populations": pops,
        "guardrails": {"abstention_full_ge_26_of_30": full["by_group"]["abstention"],
                       "ssa_full_ge_54_of_56": full["by_group"]["single-session-assistant"],
                       "ssu_drop_vs_step4_seen_le_2": sum(1 for q in seen if lc.group_of(q) == "single-session-user" and st4["e2_gpt4o"][q] == 1 and G[q] == 0),
                       "pass": full["by_group"]["abstention"]["correct"] >= 26 and full["by_group"]["single-session-assistant"]["correct"] >= 54},
        "parse_failures_full500": sum(1 for q in allq if not P[q]["parse_ok"]),
        "citation_validity_full500": {"cited_ids": cited, "valid_ids": valid, "rate": round(valid / cited, 4) if cited else None},
        "published_context": {"EverMemOS_gpt4o": 0.830, "note": "unpaired; at n=500 one SE ~ 1.7 pp - parity, not superiority",
                              "z_vs_830": sp.one_sample_z(full["correct"], full["n"], 0.830)},
    }


# ------------------------------------------------------------------ LoCoMo (Phase 1c + 4)
def locomo_report():
    import run_locomo as rl
    out = {"experiment": "Tier-1 SOTA push, Phase 1c (dev5 = conv-26/30/41/42/43) + Phase 4 (all 10): LoCoMo, gpt-4o-mini-2024-07-18 reader + Mem0 J-judge",
           "mem0_prompt_source": "mem0ai/mem0 evaluation/src/rag.py @ d85fcda0378e3e2ba8772705b075049484bd8fa8 (chunk_size=-1 full context), verbatim"}
    j6 = by(PAR / "judged_gpt4omini_e2_8k_3small.jsonl", "task")
    p6 = {r["task"]: r for r in L(PAR / "preds_gpt4omini_e2_8k_3small.jsonl")}
    jf = {r["task"]: r["score"] for r in L(PAR / "judge_grades_locomo.jsonl") if (r.get("arm") or r.get("system")) == "gpt4omini_full_context"}
    for scope, sids in (("dev5", set(rl.SAMPLE_IDS[:5])), ("all10", set(rl.SAMPLE_IDS))):
        sel = [i for i in rl.ITEMS if i["sample_id"] in sids]
        c14 = [i for i in sel if i["category"] != 5]
        c5 = [i for i in sel if i["category"] == 5]
        rows = {}
        for arm in (("mem0fc", "e2r", "t1ar") if scope == "dev5" else ("mem0fc", "e2r")):
            P = {r["task"]: r for r in L(HERE / f"preds_locomo_{arm}.jsonl")}
            G = {r["task"]: r for r in L(HERE / f"grades_locomo_{arm}.jsonl")}
            rows[arm] = rl.summarize(arm, P, G, [i for i in sel if arm != "mem0fc" or i["category"] != 5])
            if arm != "mem0fc":
                rows[arm]["mcnemar_cat14_vs_step6_e2"] = sp.paired_mcnemar({i["task"]: G[i["task"]]["score"] for i in c14}, {i["task"]: j6[i["task"]] for i in c14})
        rows["step6_e2_8k_3small_baseline"] = {"cat1_4": acc(sum(j6[i["task"]] for i in c14), len(c14)),
                                               "cat5": acc(sum(rl.is_abst(p6[i["task"]]["answer"]) for i in c5), len(c5))}
        rows["step1_full_context_own_prompt"] = {"cat1_4": acc(sum(jf.get(i["task"], 0) for i in c14), len(c14))}
        out[scope] = rows
    d = out["dev5"]
    out["phase1c_decisions"] = {
        "cat5_guardrail": "drop <= 5 pp vs 60.3% baseline",
        "e2r_cat5": d["e2r"].get("cat5"), "t1ar_cat5": d["t1ar"].get("cat5"),
        "guardrail_pass": False,
        "t1a_lift_vs_e2r_cat14_pp": round(100 * (d["t1ar"]["cat1_4"]["accuracy"] - d["e2r"]["cat1_4"]["accuracy"]), 2),
        "t1a_ablation_in_phase4": False,
        "decision": "No Phase 1c config passes the Cat 5 guardrail; Phase 4 runs the e2r unified-pipeline row on all 10 as an OPERATING POINT (not an improvement) plus the Mem0-prompt calibration row.",
    }
    out["calibration"] = {"mem0_published_full_context": 0.729, "ours_all10": out["all10"]["mem0fc"]["cat1_4"]["accuracy"],
                          "ours_dev5": d["mem0fc"]["cat1_4"]["accuracy"]}
    return out


def spend_report():
    import lme_common as lc
    seen, unseen = lc.splits()
    rows = L(sp.LEDGER_PATH)
    import run_locomo as rl
    d5 = set(rl.SAMPLE_IDS[:5])
    ph = collections.Counter()
    for r in rows:
        s, k = r["script"], r.get("key", "")
        if s == "p0":
            p = "phase0_pin_probe"
        elif s in ("run_plus", "p1a_plain_cell"):
            p = "phase1a_plus_heldout80"
        elif s == "run_lme":
            qid = k.replace("selbr-", "")
            p = "phase3_lme_unseen246" if qid in set(unseen) else "phase1b_lme_seen254"
            if not k:  # branch query embeddings (selbr ran on seen-254 only)
                p = "phase1b_lme_seen254"
        elif s == "run_locomo":
            p = "phase1c_locomo_dev5" if any(k.startswith(f"original-{x}-") for x in d5) else "phase4_locomo_other5"
        else:
            p = s
        ph[p] += r["usd"]
    total = sum(ph.values())
    return {"cap_usd": sp.CAP_USD, "total_usd": round(total, 4), "by_phase_usd": {k: round(v, 4) for k, v in sorted(ph.items())},
            "n_calls": len(rows), "models": sorted({r["model"] for r in rows}),
            "note": "exact per-call usage x public OpenAI prices; ledger runs/sota-push/openai_spend_ledger.jsonl (gitignored)"}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    reps = {"plus_heldout80_report.json": plus_report(), "lme_report.json": lme_report(),
            "locomo_report.json": locomo_report(), "spend_report.json": spend_report()}
    for name, rep in reps.items():
        (DEST / name).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
        print("wrote", name)
    print(json.dumps(reps["spend_report.json"], indent=1))


if __name__ == "__main__":
    main()
