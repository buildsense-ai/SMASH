#!/usr/bin/env python3
"""Phase 0 ($0): choose rank_k for opta_v2 on LongMemEval-S seen-254 ONLY via offline gold-turn audit.
Also verifies that opta_v2_packer.select(mode='e2') reproduces the frozen E2 selection exactly."""
import json, pathlib, sys, collections
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "official-parity"))
import lme_common as lc
import opta_v2_packer as pk
import opta_packer as frozen

seen, unseen = lc.splits()
ds = lc.dataset(); qv = lc.qvecs()
KS = [0, 5, 10, 20, 30, 50, 100, 10**9]
agg = {k: collections.Counter() for k in KS}
agg_e2 = collections.Counter()
mismatch = 0
for qid in seen:
    units, vecs, bm25, qdate = lc.prep(qid)
    q = ds[qid]["question"]
    # parity check vs frozen module
    _, _, det = frozen.select_and_pack(q, qv[qid], qdate, units, vecs, bm25, 16384, mode="e2", trunc_bytes=1, hit_cap=0)
    sel_e2, tr_e2, _ = pk.select(q, qv[qid], qdate, units, vecs, bm25, 16384, mode="e2")
    if set(det["selected"]) != sel_e2:
        mismatch += 1
    gold = [i for i, u in enumerate(units) if u["has_answer"]]
    grp = lc.group_of(qid)
    def acc(c, sel, tr):
        c["n"] += 1
        if gold:
            c["with_gold"] += 1
            c["gold_turns"] += len(gold)
            c["delivered"] += sum(1 for g in gold if g in sel)
            c["full"] += sum(1 for g in gold if g in sel and g not in tr)
            c["all_full"] += all(g in sel and g not in tr for g in gold)
            if grp == "single-session-assistant":
                c["ssa_all_full"] += all(g in sel and g not in tr for g in gold); c["ssa_n"] += 1
            if grp in ("multi-session", "temporal-reasoning"):
                c["mstr_all_full"] += all(g in sel and g not in tr for g in gold); c["mstr_n"] += 1
        c["units_selected"] += len(sel)
    acc(agg_e2, sel_e2, tr_e2)
    for k in KS:
        sel, tr, _ = pk.select(q, qv[qid], qdate, units, vecs, bm25, 16384, mode="opta_v2", trunc_bytes=200, rank_k=k)
        acc(agg[k], sel, tr)

def summ(c):
    return {"gold_turn_full_rate": round(c["full"]/c["gold_turns"],4), "gold_turn_delivered_rate": round(c["delivered"]/c["gold_turns"],4),
            "q_all_gold_full": round(c["all_full"]/c["with_gold"],4), "ssa_all_full": f'{c["ssa_all_full"]}/{c["ssa_n"]}',
            "mstr_all_full": f'{c["mstr_all_full"]}/{c["mstr_n"]}', "mean_units": round(c["units_selected"]/c["n"],1)}
rep = {"split": "seen-254 (dev only)", "e2_parity_mismatches": mismatch, "e2": summ(agg_e2), "opta_v2": {str(k): summ(agg[k]) for k in KS}}
print(json.dumps(rep, indent=1))
pathlib.Path(__file__).with_name("p0_k_audit.json").write_text(json.dumps(rep, indent=1))
