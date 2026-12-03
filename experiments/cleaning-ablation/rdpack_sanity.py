"""$0 cross-benchmark sanity checks for rdpack (Rule R). Offline only: never calls a model or the embedding API.

  runs/.venv/bin/python -I experiments/cleaning-ablation/rdpack_sanity.py
Writes experiments/cleaning-ablation/reports/rdpack_sanity_zero_cost.json

LME seen-254: same units/ranking as runs/sota-push/p0_k_audit.py (= tier1-sota/scripts copy) (E2 rank_units), gold-turn audit.
LoCoMo: cleaning-ablation LoCoMo retrieval (cached text-embedding-3-small for conv-26/conv-41) + pack_a0 vs rdpack;
        share of utterances > S bytes over all 10 conversations (text only).
"""
from __future__ import annotations

import collections
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import rdpack_core as R  # noqa: E402

T1 = ROOT / "runs" / "sota-push"  # byte-identical copies of tier1-sota/scripts/{lme_common,opta_v2_packer}.py (their ROOT resolves here)
sys.path.insert(0, str(T1))


def ans_cov(answer: str, question: str, pack_tokens: set[str]):
    need = {t for t in set(R.tok(answer)) - set(R.tok(question)) - R.STOP if len(t) > 2}
    if len(need) < 2:
        return None
    return sum(t in pack_tokens for t in need) / len(need) >= 0.6


# ------------------------------------------------------------------ LongMemEval-S seen-254
def lme_audit() -> dict:
    import lme_common as lc
    import opta_v2_packer as pk

    seen, _ = lc.splits()
    ds = lc.dataset()
    qv = lc.qvecs()
    arms = ("e2", "rdpack")
    agg = {a: collections.Counter() for a in arms}
    ssa_detail = []
    ksweep = {k: collections.Counter() for k in (3, 5, 10)}
    for qid in seen:
        units, vecs, bm25, qdate = lc.prep(qid)
        q = ds[qid]["question"]
        ans = str(ds[qid]["answer"])
        gold = [i for i, u in enumerate(units) if u["has_answer"]]
        grp = lc.group_of(qid)
        # E2 (frozen) selection for paired content comparison
        sel_e2, _, _ = pk.select(q, qv[qid], qdate, units, vecs, bm25, 16384, mode="e2")
        e2_text = "\n".join(units[i]["render"] for i in sorted(sel_e2))
        # rdpack on the same ranking
        order = pk.rank_units(q, qv[qid], qdate, units, vecs, bm25)
        idf = R.idf_table([u["text"] for u in units])

        def render(idx, full, units=units, q=q, idf=idf):
            u = units[idx]
            if full:
                return u["render"], {idx}, {idx}
            body, is_full = R.qwin(u["text"], q, idf)
            if is_full:
                return u["render"], {idx}, {idx}
            return f"[{u['date_time']} | session {u['session_id']}] {u['speaker']} [excerpt]: {body}", set(), {idx}

        for kk in (3, 5, 10):  # diagnostic only (does NOT change the frozen K=1 BEAM rule)
            _, _, st_k, _, _ = R.pack(order, render, budget=16384, k_full=kk, sep_bytes=1)
            ck = ksweep[kk]
            if gold:
                ck["with_gold"] += 1
                ck["all_full"] += all(g in st_k for g in gold)
                if grp == "single-session-assistant":
                    ck["ssa_n"] += 1
                    ck["ssa_all_full"] += all(g in st_k for g in gold)
        sel, chosen, strict, lenient, _ = R.pack(order, render, budget=16384, sep_bytes=1)
        rd_text = "\n".join(chosen[i] for i in sel)
        for arm, full_set, deliv, text, nsel in (("e2", set(sel_e2), set(sel_e2), e2_text, len(sel_e2)),
                                                 ("rdpack", strict, lenient, rd_text, len(sel))):
            c = agg[arm]
            c["n"] += 1
            c["units"] += nsel
            cov = ans_cov(ans, q, set(R.tok(text)))
            if cov is not None:
                c["cov_n"] += 1
                c["cov_hit"] += int(cov)
            if not gold:
                continue
            c["with_gold"] += 1
            c["gold_turns"] += len(gold)
            c["delivered"] += sum(g in deliv for g in gold)
            c["full"] += sum(g in full_set for g in gold)
            af = all(g in full_set for g in gold)
            ad = all(g in deliv for g in gold)
            c["all_full"] += af
            c["all_deliv"] += ad
            if grp == "single-session-assistant":
                c["ssa_n"] += 1
                c["ssa_all_full"] += af
                c["ssa_all_deliv"] += ad
                if cov is not None:
                    c["ssa_cov_n"] += 1
                    c["ssa_cov_hit"] += int(cov)
                if arm == "rdpack":
                    ssa_detail.append({"qid": qid, "gold_ranks": [order.index(g) for g in gold],
                                       "gold_bytes": [len(units[g]["text"].encode()) for g in gold],
                                       "all_full": af, "all_delivered": ad, "answer_cov": cov})
            if grp in ("multi-session", "temporal-reasoning"):
                c["mstr_n"] += 1
                c["mstr_all_full"] += af

    def summ(c):
        return {"gold_turn_full_rate": round(c["full"] / c["gold_turns"], 4),
                "gold_turn_delivered_rate": round(c["delivered"] / c["gold_turns"], 4),
                "q_all_gold_full": round(c["all_full"] / c["with_gold"], 4),
                "q_all_gold_delivered": round(c["all_deliv"] / c["with_gold"], 4),
                "ssa_all_full": f'{c["ssa_all_full"]}/{c["ssa_n"]}',
                "ssa_all_delivered_incl_window": f'{c["ssa_all_deliv"]}/{c["ssa_n"]}',
                "ssa_answer_token_cov": f'{c["ssa_cov_hit"]}/{c["ssa_cov_n"]}',
                "mstr_all_full": f'{c["mstr_all_full"]}/{c["mstr_n"]}',
                "answer_token_cov": f'{c["cov_hit"]}/{c["cov_n"]}',
                "mean_units": round(c["units"] / c["n"], 1)}

    out = {a: summ(agg[a]) for a in arms}
    rd = agg["rdpack"]
    k5 = json.loads((ROOT / "experiments" / "tier1-sota" / "k_audit_seen254.json").read_text())["opta_v2"]["5"]
    return {
        "available": True,
        "split": "LongMemEval-S seen-254 (dev only; preregistration.json seen_ids)",
        "n_questions": len(seen),
        "ranking": "frozen E2 rank_units (BM25 0.85 + dense text-embedding-3-small RRF k=40 + date probe), cached vectors",
        "rdpack_params": {"K": R.K_FULL, "S_bytes": R.S_BYTES, "pack_bytes": 16384, "neighbours": "none", "role_agnostic": True},
        "results": out,
        "reference_frozen_opta_v2_K5_from_k_audit_seen254": k5,
        "gate_ssa_all_full_ge_15_of_16": {"value": out["rdpack"]["ssa_all_full"], "pass": rd["ssa_all_full"] >= 15},
        "gate_q_all_gold_full_ge_0.89": {"value": out["rdpack"]["q_all_gold_full"], "pass": rd["all_full"] / rd["with_gold"] >= 0.89},
        "diagnostic_k_sweep_rdpack_S300": {str(k): {"ssa_all_full": f'{c["ssa_all_full"]}/{c["ssa_n"]}',
                                                    "q_all_gold_full": round(c["all_full"] / c["with_gold"], 4)}
                                            for k, c in ksweep.items()},
        "ssa_detail_rdpack": ssa_detail,
        "notes": "full = gold unit delivered verbatim; delivered_incl_window counts a query-matched 300 B excerpt as delivered. "
                 "answer_token_cov = >=60% of non-stopword answer tokens (len>2, not in question) appear in the pack (proxy).",
    }


# ------------------------------------------------------------------ LoCoMo
def locomo_audit() -> dict:
    spec = importlib.util.spec_from_file_location("ca", HERE / "cleaning_ablation.py")
    ca = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, sys.argv[:1]
    spec.loader.exec_module(ca)
    sys.argv = argv
    data = json.loads((ROOT / "runs" / "locomo-data" / "original" / "data" / "locomo10.json").read_text(encoding="utf-8"))
    by = {c["sample_id"]: c for c in data}
    LRUN = ROOT / "runs" / "cleaning-ablation" / "locomo"

    def turns_of(item):
        conv = item["conversation"]
        sess = sorted(int(k.split("_")[1]) for k in conv
                      if k.startswith("session_") and not k.endswith("_date_time") and isinstance(conv[k], list))
        out = []
        for s in sess:
            dt = conv.get(f"session_{s}_date_time", "")
            for pos, t in enumerate(conv[f"session_{s}"]):
                txt = (t.get("text") or "").strip()
                cap = (t.get("blip_caption") or "").strip()
                body = f"{txt} [Image: {cap}]" if cap else txt
                head = f"[Session {s} | {dt} | {t['dia_id']}] {t['speaker']}"
                out.append({"turn_idx": len(out), "dia_id": t["dia_id"], "head": head, "body": body,
                            "text": f"{head}: {body}", "msg_ids": [len(out)]})
        return out

    def cached_vecs(texts, name):  # cache-only: refuse to call the API
        obj = json.loads((LRUN / "embeddings" / f"{name}.json").read_text())
        assert obj["key"] == ca.sha(json.dumps(texts, ensure_ascii=False)), f"embedding cache key mismatch: {name}"
        return obj["vecs"]

    # share of long utterances over all 10 conversations (text only)
    lens = [len(t["body"].encode()) for item in data for t in turns_of(item)]
    share = {"n_utterances": len(lens), "gt_300B": sum(x > 300 for x in lens),
             "share_gt_300B": round(sum(x > 300 for x in lens) / len(lens), 4),
             "mean_bytes": round(sum(lens) / len(lens), 1)}

    res = {}
    for budget in (8192, 16384):
        ca.PACK_BYTES = budget
        agg = {a: collections.Counter() for a in ("A0", "rdpack", "paired")}
        n_trunc_units = 0
        n_sel_units = 0
        for cid in ("conv-26", "conv-41"):
            item = by[cid]
            turns = turns_of(item)
            tt = [t["text"] for t in turns]
            bm = ca.BM25(tt)
            tv = cached_vecs(tt, f"turns_{cid}")
            probes = [(qi, q) for qi, q in enumerate(item["qa"]) if q.get("category") in (1, 2, 3, 4)]
            qvs = cached_vecs([q["question"] for _, q in probes], f"queries_{cid}")
            idf = R.idf_table(tt)
            d2i = {t["dia_id"]: t["turn_idx"] for t in turns}
            for k, (qi, q) in enumerate(probes):
                order = ca.argsort_desc(ca.rrf_ranks([bm.scores(q["question"]), ca.dot_scores(tv, qvs[k])]))
                _, a0_ids, a0_sel = ca.pack_a0(turns, order)

                def render(idx, full, turns=turns, q=q, idf=idf):
                    t = turns[idx]
                    if full:
                        return t["text"], {idx}, {idx}
                    body, is_full = R.qwin(t["body"], q["question"], idf)
                    if is_full:
                        return t["text"], {idx}, {idx}
                    return f"{t['head']} [excerpt]: {body}", set(), {idx}

                sel, _, strict, lenient, _ = R.pack(order, render, budget=budget)
                n_sel_units += len(sel)
                n_trunc_units += len(lenient - strict)
                gold = {d2i[d] for d in (q.get("evidence") or []) if d in d2i}
                if not gold:
                    continue
                for arm, full_s, deliv in (("A0", a0_ids, a0_ids), ("rdpack", strict, lenient)):
                    c = agg[arm]
                    c["n"] += 1
                    c["any_deliv"] += bool(gold & deliv)
                    c["all_deliv"] += gold <= deliv
                    c["all_full"] += gold <= full_s
                    c["gold_turns"] += len(gold)
                    c["gold_full"] += len(gold & full_s)
                agg["paired"]["rd_full_not_a0"] += (gold <= strict) and not (gold <= a0_ids)
                agg["paired"]["a0_not_rd_full"] += (gold <= a0_ids) and not (gold <= strict)
        res[str(budget)] = {
            arm: {"n_q_with_evidence": c["n"], "all_gold_full": c["all_full"], "all_gold_delivered": c["all_deliv"],
                  "any_gold_delivered": c["any_deliv"], "gold_turn_full_rate": round(c["gold_full"] / c["gold_turns"], 4)}
            for arm, c in agg.items() if arm != "paired"}
        res[str(budget)]["paired_all_gold_full"] = dict(agg["paired"])
        res[str(budget)]["rdpack_share_of_selected_units_excerpted"] = round(n_trunc_units / max(1, n_sel_units), 4)
    return {"available": True, "slice": "LoCoMo-10 conv-26 + conv-41, categories 1-4 (same slice as locomo_noregression.py)",
            "ranking": "cleaning-ablation LoCoMo A0 retrieval (BM25 + cached text-embedding-3-small RRF k=40); A0 = pack_a0 (+-1 neighbours)",
            "long_utterance_share_all_10": share, "by_budget": res}


def main():
    rep = {"cost_usd": 0.0, "lme_seen254": lme_audit(), "locomo": locomo_audit()}
    out = HERE / "reports" / "rdpack_sanity_zero_cost.json"
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps({k: (v if k != "lme_seen254" else {kk: vv for kk, vv in v.items() if kk != "ssa_detail_rdpack"})
                      for k, v in rep.items()}, indent=1))


if __name__ == "__main__":
    main()
