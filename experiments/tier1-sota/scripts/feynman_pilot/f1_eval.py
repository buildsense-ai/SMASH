#!/usr/bin/env python3
"""$0 evaluation of the F1 Feynman-vs-Dense pilot (no network: urlopen is blocked; reads cached cards,
cached gpt-4o P1 queries, cached 3-small vectors).

Arms (per hypothesis j = 1..6; lanes interleaved [a_j, b_j] exactly as the frozen pv2_lib window):
  arm1_bm25_12        BM25(turn; keywords) x6 + BM25(turn; past_message) x6          (0 embeddings, 0 write LLM)
  arm2_bm25_dense     BM25(turn; keywords) + dense(turn; past_message)               (frozen split, 0 write LLM)
  dense_only_6        dense(turn; past_message) x6                                   (completeness)
  arm3_bm25_cards     BM25(turn; keywords) + BM25(card; past_message)                (substitution, 0 embeddings)
  arm3b_cards_tags    as arm3, card and query sides carry closed-vocabulary tag tokens
  arm4_complement     BM25(turn + card; keywords) + dense(turn; past_message)        (complementarity)
  diag_cards_only_6   BM25(card; past_message) x6                                    (diagnostic)
  diag_arm3_noquote   as arm3 with the card quote removed from the card document     (diagnostic)
Card text is index-only: every window is packed from verbatim source turns (600-char cap, 8,192 B).

Usage: f1_eval.py --splits heldout80,dev40 [--locomo] [--archived] --out <report.json>
"""
import argparse
import collections
import json
import pathlib
import re
import sys
import urllib.request


def _blocked(*a, **k):
    raise RuntimeError("NETWORK BLOCKED: f1_eval is $0 offline")


urllib.request.urlopen = _blocked
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import fp_lib as F  # noqa: E402

L, sp = F.L, F.sp
ARMS = ["arm1_bm25_12", "arm2_bm25_dense", "dense_only_6", "arm3_bm25_cards", "arm3b_cards_tags", "arm4_complement",
        "diag_cards_only_6", "diag_arm3_noquote"]
GATES = {  # frozen before F1 (fable_feynman_reply.md section 4); primary = heldout-80, cached gpt-4o P1 queries
    "substitution_go": "arm3 or arm3b >= 69/80 AND that arm's cue-top-5 >= 50/80 AND >= 35/40 on dev40",
    "substitution_kill": "arm3 AND arm3b both <= 60/80",
    "substitution_partial": "otherwise (61-68): no F2 for arm 3",
    "complement_go": "arm4 >= 75/80 AND arm4 cue-top-5 >= 60/80",
    "task_contract_substitution_go": "arm3 >= 69/80 (feynman_pilot_task.md; Fable's gate above is binding and stricter)",
    "neither_go": "STOP at F1: no test281, no F2",
}


def vectors() -> dict:
    vec = {}
    for f in ("p1_hyp_vecs.npz", "p1_hyp_vecs_sota.npz"):
        z = np.load(L.DATA / f, allow_pickle=False)
        vec.update(zip(z["texts"].tolist(), z["vecs"]))
    return vec


def windows_for(cid, hyps, qtags, vec, store):
    W = L.window_index(cid)
    CI = F.card_index(cid, store)
    kw = [h["keywords"] for h in hyps]
    pm = [h["past_message"] for h in hyps]
    vp = [vec[t] for t in pm]
    pm_tag = [p + " " + " ".join(F.tag_token(t) for t in tg) for p, tg in zip(pm, qtags)]
    bt_kw = [L.fts_ranked(W, q) for q in kw]
    bt_pm = [L.fts_ranked(W, q) for q in pm]
    dn = [L.dense_ranked(W, v) for v in vp]
    card = [F.fts_on(CI["card"], q) for q in pm]
    return W, {
        "arm1_bm25_12": F.window(W, bt_kw + bt_pm),
        "arm2_bm25_dense": F.window(W, F.interleave(bt_kw, dn)),
        "dense_only_6": F.window(W, dn),
        "arm3_bm25_cards": F.window(W, F.interleave(bt_kw, card)),
        "arm3b_cards_tags": F.window(W, F.interleave(bt_kw, [F.fts_on(CI["card_tag"], q) for q in pm_tag])),
        "arm4_complement": F.window(W, F.interleave([F.fts_on(CI["turn_card"], q) for q in kw], dn)),
        "diag_cards_only_6": F.window(W, card),
        "diag_arm3_noquote": F.window(W, F.interleave(bt_kw, [F.fts_on(CI["card_noquote"], q) for q in pm])),
    }


def summarize(per: list[dict], arms: list[str]) -> dict:
    out = {}
    n = len(per)
    for a in arms:
        hits = [r for r in per if r[a]["cue_in"]]
        pos = [r[a]["first_pos"] for r in hits]
        cat = collections.Counter(r["category"] for r in hits)
        out[a] = {"cue_in_window": len(hits), "n": n, "wilson95": sp.wilson_ci(len(hits), n),
                  "cue_top1": sum(p == 0 for p in pos), "cue_top3": sum(p < 3 for p in pos), "cue_top5": sum(p < 5 for p in pos),
                  "median_first_pos": float(np.median(pos)) if pos else None,
                  "by_category": {c: cat.get(c, 0) for c in ("causal", "state", "goal", "value")},
                  "mean_records": round(float(np.mean([r[a]["n_records"] for r in per])), 2),
                  "misses": sorted(r["cid"] for r in per if not r[a]["cue_in"])}
    return out


def eval_split(name, cids, rows, qtags, vec, store, arms=ARMS):
    per = []
    for cid in cids:
        W, wins = windows_for(cid, rows[cid]["hypotheses"], qtags.get(cid, [[]] * 6), vec, store)
        rec = {"cid": cid, "category": W["ix"]["category"]}
        for a in arms:
            rec[a] = {"cue_in": L.cue_in(W, wins[a]), "first_pos": F.first_cue_pos(W, wins[a]), "n_records": len(wins[a])}
        per.append(rec)
    cats = collections.Counter(r["category"] for r in per)
    summ = summarize(per, arms)
    paired = {}
    for a, b in (("arm3_bm25_cards", "arm2_bm25_dense"), ("arm3b_cards_tags", "arm2_bm25_dense"),
                 ("arm4_complement", "arm2_bm25_dense"), ("arm3_bm25_cards", "arm1_bm25_12")):
        paired[f"{a}_vs_{b}"] = sp.paired_mcnemar({r["cid"]: int(r[a]["cue_in"]) for r in per},
                                                  {r["cid"]: int(r[b]["cue_in"]) for r in per})
    return {"n": len(per), "categories": dict(cats), "arms": summ, "paired_mcnemar": paired}, per


def archived_replay(store) -> dict:
    """Same arms under the 480 archived DeepSeek collect_evidence queries (one text per lane pair)."""
    held = L.pc.corpus()["heldout"]
    arch = L.archived_queries()
    vecs = np.load(L.DATA / "p0_archived_query_vecs.npz")["vecs"]
    flat = [(cid, j, q) for cid in held for j, q in enumerate(arch[cid])]
    assert len(flat) == len(vecs)
    by = {}
    for (cid, _, _), v in zip(flat, vecs):
        by.setdefault(cid, []).append(v)
    per = []
    names = ["arm1_bm25_6", "arm2_bm25_dense", "arm3_bm25_cards", "arm4_complement"]
    for cid in held:
        W, CI, qs = L.window_index(cid), F.card_index(cid, store), arch[cid]
        bt = [L.fts_ranked(W, q) for q in qs]
        dn = [L.dense_ranked(W, v) for v in by[cid]]
        wins = {"arm1_bm25_6": F.window(W, bt), "arm2_bm25_dense": F.window(W, F.interleave(bt, dn)),
                "arm3_bm25_cards": F.window(W, F.interleave(bt, [F.fts_on(CI["card"], q) for q in qs])),
                "arm4_complement": F.window(W, F.interleave([F.fts_on(CI["turn_card"], q) for q in qs], dn))}
        rec = {"cid": cid, "category": W["ix"]["category"]}
        for a in names:
            rec[a] = {"cue_in": L.cue_in(W, wins[a]), "first_pos": F.first_cue_pos(W, wins[a]), "n_records": len(wins[a])}
        per.append(rec)
    s = summarize(per, names)
    for a in s:
        s[a].pop("misses")
    return {"note": "480 archived DeepSeek (thinking=low) queries; each query feeds both lanes of its pair; "
                    "reference values: arm1 = 54, arm2 = 71 (P0)", "arms": s}


def locomo_delivery(store) -> dict:
    """LoCoMo all-gold-evidence delivery at 8 kB (Fable's offline replay), adding card-based rankings built from
    the SAME background cards. Raw question is the only query (cached 3-small question vectors)."""
    import run_e2 as e2
    orig = json.loads(e2.LOCOMO_JSON.read_text())
    C = L.pc.corpus()
    assert [o["sample_id"] for o in orig] == [o["sample_id"] for o in C["orig"]]
    z = np.load(L.pc.PARITY / "locomo_emb_3small.npz")
    TV, QV = z["turn_vecs"], z["q_vecs"]

    def pack(turns, ranked, budget=8192):
        n, sel, used = len(turns), set(), 0
        for idx in ranked:
            s = turns[idx]["session_num"]
            blk = [idx] + [b for b in (idx - 1, idx + 1) if 0 <= b < n and turns[b]["session_num"] == s]
            new = [b for b in blk if b not in sel]
            if not new:
                continue
            add = sum(len((turns[b]["render"] + "\n").encode()) for b in new)
            if used + add <= budget:
                sel.update(new); used += add
            else:
                if idx not in sel:
                    c = len((turns[idx]["render"] + "\n").encode())
                    if used + c <= budget:
                        sel.add(idx); used += c
                if budget - used < 120:
                    break
        return {turns[i]["dia_id"] for i in sel}

    def ranks(score):
        r = np.empty(len(score), dtype=np.int32); r[np.argsort(-score)] = np.arange(len(score)); return r

    names = ["bm25", "dense", "hybrid_bm25_dense", "cards_only", "hybrid_bm25_cards", "hybrid_bm25card_dense"]
    res = {k: collections.defaultdict(lambda: [0, 0]) for k in names}
    qi = t0 = 0
    for ci, c in enumerate(orig):
        turns = e2.extract_turns(c); n = len(turns)
        tv = TV[t0:t0 + n]; t0 += n
        cards = {}
        for k, rec in store.items():
            if k.startswith(f"bg:{ci}:"):
                for cd in rec["cards"]:
                    cards.setdefault((int(k.split(":")[2][1:]), cd["turn"]), []).append(cd)
        docs = [F.card_docs(cards.get((t["session_num"], t["pos_in_session"]), [])) for t in turns]
        bm = e2.BM25Index([e2.tokenize(t["embed_text"]) for t in turns])
        bmc = e2.BM25Index([e2.tokenize(d) for d in docs])
        bmtc = e2.BM25Index([e2.tokenize(t["embed_text"] + " " + d) for t, d in zip(turns, docs)])
        id2i = {t["dia_id"]: i for i, t in enumerate(turns)}
        for q in c["qa"]:
            qv = QV[qi]; qi += 1
            ev = [p for e in q.get("evidence", []) for p in re.split(r"[;,\s]+", e.strip()) if p]
            ev = [e for e in ev if e in id2i]
            if not ev:
                continue
            qt = e2.tokenize(q["question"])
            d, b, cb, tcb = tv @ qv, bm.score(qt), bmc.score(qt), bmtc.score(qt)
            dr, br, cr, tcr = ranks(d), ranks(b), ranks(cb), ranks(tcb)
            rk = {"bm25": np.argsort(-b), "dense": np.argsort(-d), "cards_only": np.argsort(-cb),
                  "hybrid_bm25_dense": np.argsort(-(1 / (40.0 + dr) + 0.85 / (40.0 + br))),
                  "hybrid_bm25_cards": np.argsort(-(1 / (40.0 + cr) + 0.85 / (40.0 + br))),
                  "hybrid_bm25card_dense": np.argsort(-(1 / (40.0 + dr) + 0.85 / (40.0 + tcr)))}
            for k in names:
                ok = all(e in pack(turns, rk[k].tolist()) for e in ev)
                res[k][q["category"]][0] += ok; res[k][q["category"]][1] += 1
    assert qi == len(QV) and t0 == len(TV)
    out = {}
    for k in names:
        t = [sum(res[k][c][0] for c in (1, 2, 3, 4)), sum(res[k][c][1] for c in (1, 2, 3, 4))]
        out[k] = {"cat1_4": f"{t[0]}/{t[1]}", "cat1_4_rate": round(t[0] / t[1], 4),
                  **{f"cat{c}": f"{res[k][c][0]}/{res[k][c][1]}" for c in (1, 2, 3, 4, 5)},
                  "cat1_rate": round(res[k][1][0] / res[k][1][1], 4)}
    a3 = out["hybrid_bm25_cards"]
    out["spend_gate"] = {"rule": "pay for a LoCoMo reader run only if the card substitution (hybrid_bm25_cards) "
                                 "delivers all gold evidence on >= 82.5% of Cat 1-4 AND >= 46% of Cat 1",
                         "pass": a3["cat1_4_rate"] >= 0.825 and a3["cat1_rate"] >= 0.46}
    return out


def card_stats(store, cue_cids) -> dict:
    bg = [r for k, r in store.items() if k.startswith("bg:")]
    cue = [store[f"cue:{c}"] for c in cue_cids]

    def agg(recs):
        st = collections.Counter()
        for r in recs:
            st.update({k: v for k, v in r["stats"].items() if isinstance(v, (int, bool)) and k != "parse_ok"})
        turns = sum(r["n_turns"] for r in recs)
        carded = sum(len({c["turn"] for c in r["cards"]}) for r in recs)
        cards = [c for r in recs for c in r["cards"]]
        lens = [len(F.card_docs([c])) for c in cards]
        fatal = sum(st[k] for k in st if k.startswith("rej_"))
        return {"sessions": len(recs), "turns": turns, "writer_calls": sum(r["calls"] for r in recs),
                "session_splits": sum(r["splits"] for r in recs),
                "parse_failures": sum(1 for r in recs if not r["stats"]["parse_ok"]),
                "cards_returned": st["cards_returned"], "cards_valid": len(cards),
                "card_validation_pass_rate": round(len(cards) / max(1, st["cards_returned"]), 4),
                "rejections": {k: st[k] for k in sorted(st) if k.startswith("rej_")}, "cards_rejected": fatal,
                "item_level_drops": {k: st[k] for k in sorted(st) if k.startswith("item_")}, "extra_keys": st["extra_keys"],
                "carded_turns": carded, "card_rate": round(carded / max(1, turns), 4),
                "mean_card_chars": round(float(np.mean(lens)), 1) if lens else 0.0,
                "mean_tags_per_card": round(float(np.mean([len(c["tags"]) for c in cards])), 2) if cards else 0.0}

    b, c = agg(bg), agg(cue)
    leak = {"card_rate_ratio_cue_over_bg": round(c["card_rate"] / max(1e-9, b["card_rate"]), 3),
            "mean_card_chars_ratio_cue_over_bg": round(c["mean_card_chars"] / max(1e-9, b["mean_card_chars"]), 3)}
    leak["pass_ratio_le_1_5"] = all(v <= 1.5 for v in leak.values())
    return {"background": b, "cue": c, "all": agg(bg + cue), "leak_check": leak}


def spend_summary() -> dict:
    rows = sp.load_jsonl(sp.LEDGER_PATH)
    by = collections.defaultdict(lambda: {"calls": 0, "usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0})
    for r in rows:
        k = f"{r['stage']}|{r['model']}"
        by[k]["calls"] += 1; by[k]["usd"] += r["usd"]
        by[k]["prompt_tokens"] += r["prompt_tokens"]; by[k]["completion_tokens"] += r["completion_tokens"]
    models = sorted({r["model"] for r in rows})
    return {"ledger": "runs/feynman-pilot/openai_spend_ledger.jsonl", "calls": len(rows),
            "total_usd": round(sum(r["usd"] for r in rows), 6), "hard_cap_usd": sp.CAP_USD,
            "models": models, "by_stage": {k: {**v, "usd": round(v["usd"], 6)} for k, v in sorted(by.items())}}


def gates(h: dict, d: dict | None) -> dict:
    A = h["arms"]
    sub = {}
    for a in ("arm3_bm25_cards", "arm3b_cards_tags"):
        sub[a] = {"heldout80": A[a]["cue_in_window"], "top5": A[a]["cue_top5"],
                  "dev40": d["arms"][a]["cue_in_window"] if d else None}
        sub[a]["go"] = bool(sub[a]["heldout80"] >= 69 and sub[a]["top5"] >= 50 and d is not None and sub[a]["dev40"] >= 35)
    sgo = any(v["go"] for v in sub.values())
    kill = all(v["heldout80"] <= 60 for v in sub.values())
    cgo = A["arm4_complement"]["cue_in_window"] >= 75 and A["arm4_complement"]["cue_top5"] >= 60
    verdict = ("SUBSTITUTION_GO" if sgo else "SUBSTITUTION_KILL" if kill else "SUBSTITUTION_PARTIAL")
    return {"rules": GATES, "substitution": sub, "substitution_go": sgo, "substitution_kill": kill,
            "substitution_verdict": verdict,
            "task_contract_substitution_go": A["arm3_bm25_cards"]["cue_in_window"] >= 69,
            "complement": {"heldout80": A["arm4_complement"]["cue_in_window"], "top5": A["arm4_complement"]["cue_top5"],
                           "go": cgo},
            "complement_go": cgo, "any_go": sgo or cgo,
            "decision": ("PROCEED to F1b (pre-registered test281)" if (sgo or cgo) else
                         "STOP at F1: neither GO gate passed; no test281 card generation, no F2")}


DISCLOSURES = [
    "heldout-80 has served as the dev set for five earlier addenda: every F1 number here is exploratory. No "
    "confirmatory test281 number exists because no GO gate passed (test281 cue cards were never generated).",
    "Card text is index-only. Every window is packed from verbatim source turns, so a wrong card can cause a wrong "
    "retrieval but never a wrong fact in context.",
    "Leak check (Fable: cue/background ratio <= 1.5) FAILS on card rate. The writer carded 71% of cue turns vs 25% of "
    "background turns; mean card length is matched. Cue sessions are 1-2 turn inserts built around one durable "
    "disclosure, so the gap is structural rather than a trigger leak (the writer never sees a trigger). It favours "
    "the card arms, so the substitution KILL is conservative.",
    "The writer prompt (verbatim from Fable) lists 'goal' and 'value' among durable information types, two of the "
    "four LoCoMo-Plus relation types. The tag vocabulary contains none of the four.",
    "Validation: a card is rejected on a bad turn ordinal, a missing quote, a quote over 300 bytes, or a quote that is "
    "not an exact substring after plain(). Over-long questions/implies and out-of-vocabulary tags are dropped item "
    "by item and counted; the card itself is kept.",
    "4 of 272 background sessions returned JSON without a valid cards list (finish_reason stop, no truncation); each "
    "was re-written as two contiguous halves and the parent output was discarded.",
    "LoCoMo card rows reuse Fable's RRF (k=40, BM25 weight 0.85) with the card ranking in place of the dense "
    "ranking. About 75% of turns carry no card, so their card ranks are arbitrary ties. That is why "
    "hybrid_bm25_cards is below BM25 alone; it reflects card coverage, not a tuned fusion.",
    "Arm 1 in the primary table keeps the pv2_lib lane order kw x6 then pm x6 (the reported 43/80). Arms 2-4 "
    "interleave the two lanes per hypothesis, exactly as the frozen split window.",
]


def headline(rep: dict) -> dict:
    h = rep["splits"]["heldout80"]["arms"]
    g = rep["gates"]
    f = lambda a: f"{h[a]['cue_in_window']}/80 (top-5 {h[a]['cue_top5']})"  # noqa: E731
    return {"verdict": f"{g['substitution_verdict']}; complement {'GO' if g['complement_go'] else 'not GO'}; {g['decision']}",
            "heldout80_cue_in_window": {"arm1_bm25_only": f("arm1_bm25_12"), "arm2_bm25_3small": f("arm2_bm25_dense"),
                                        "dense_only": f("dense_only_6"), "arm3_bm25_cards": f("arm3_bm25_cards"),
                                        "arm3b_cards_tags": f("arm3b_cards_tags"), "arm4_bm25_3small_cards": f("arm4_complement")},
            "total_openai_usd": rep["spend"]["total_usd"],
            "reading": ("Write-time LLM index cards do not replace the dense lane. Swapping the 6 dense lanes for 6 BM25 "
                        "card lanes loses 18 cues on heldout-80 (73 -> 55) and gains none, though cards still add 12 "
                        "cues over BM25 alone (43 -> 55). As a complement, cards add 3 cues over the frozen split "
                        "(73 -> 76, McNemar p = 0.25) without moving cue top-5 (55). That only matches dense-only "
                        "(76/80), so it misses the pre-registered bar.")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="heldout80,dev40")
    ap.add_argument("--locomo", action="store_true")
    ap.add_argument("--archived", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    store = F.load_cards()
    vec = vectors()
    split = json.loads((F.ROOT / "experiments/tier1-sota/plus_sota_split.json").read_text())
    cids = {"heldout80": L.pc.corpus()["heldout"], "dev40": split["dev40"], "test281": split["test281"]}
    rep = {"splits": {}}
    detail = []
    for s in a.splits.split(","):
        rows = {r["cid"]: r for r in sp.load_jsonl(L.DATA / f"p1_abduction_{s}.jsonl")}
        qt = {r["cid"]: r["tags"] for r in sp.load_jsonl(F.OUT / f"qtags_{s}.jsonl")}
        assert set(rows) == set(cids[s]) and set(qt) == set(cids[s]), s
        rep["splits"][s], per = eval_split(s, cids[s], rows, qt, vec, store)
        detail += [{"split": s, **r} for r in per]
        print(f"== {s} (n={len(per)})")
        for k, v in rep["splits"][s]["arms"].items():
            print(f"  {k:20s} {v['cue_in_window']:3d}/{v['n']}  top1={v['cue_top1']:2d} top5={v['cue_top5']:2d}  {v['by_category']}")
    cue_cids = [c for s in a.splits.split(",") for c in cids[s]]
    rep["cards"] = card_stats(store, cue_cids)
    if "heldout80" in rep["splits"]:
        rep["gates"] = gates(rep["splits"]["heldout80"], rep["splits"].get("dev40"))
    if a.archived:
        rep["archived_deepseek_queries_heldout80"] = archived_replay(store)
    if a.locomo:
        rep["locomo_evidence_delivery_8kb"] = locomo_delivery(store)
    rep["spend"] = spend_summary()
    if "gates" in rep:
        rep = {"title": "F1 pilot: can BM25 + LLM Feynman index cards replace dense embeddings? (LoCoMo-Plus retrieval-only)",
               "headline": headline(rep), "disclosures": DISCLOSURES,
               "freeze": "experiments/tier1-sota/feynman_f1_freeze.json (committed before any paid call)",
               "writer_model": F.WRITER_MODEL, "embedding_model_reused": "text-embedding-3-small (cached vectors, $0)",
               "not_run": ["test281 card generation and retrieval confirmation (F1b)", "F2 end-to-end (selector/reader/judge)",
                           "LoCoMo / LongMemEval-S reader runs"], **rep}
    pathlib.Path(a.out).write_text(json.dumps(rep, indent=2) + "\n")
    with open(F.OUT / "f1_detail.jsonl", "w") as f:
        for r in detail:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({k: rep[k] for k in ("gates", "spend") if k in rep}, indent=1)[:3000])


if __name__ == "__main__":
    main()
