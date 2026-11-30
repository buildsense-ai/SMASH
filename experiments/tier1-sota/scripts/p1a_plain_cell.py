#!/usr/bin/env python3
"""Phase 1a 2x2 completion cell ($~0.6): Branch(gpt-4o controller) evidence REUSED from preds_plus_br4o.jsonl
+ Step 7 plain reader (lp.ANSWER_SYSTEM, gpt-4o-2024-08-06, max_tokens 256) on the same 8 kB context.
Context is rebuilt exactly as in run_plus.gen (evidence block + E2 fill); the reader prompt is Step 7's."""
import json, sys, pathlib, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sp_lib as sp, plus_common as pc, run_plus as rp
HERE = rp.HERE; held = pc.corpus()["heldout"]
br = {r["cid"]: r for r in sp.load_jsonl(HERE / "preds_plus_br4o.jsonl")}
out_p, out_g = HERE / "preds_plus_br4o_plain.jsonl", HERE / "grades_plus_br4o_plain.jsonl"
done = {r["cid"] for r in sp.load_jsonl(out_p)}
L = threading.Lock()
def one(cid):
    ix = pc.case_index(cid); units = ix["units"]; b = br[cid]
    ev = [ix["tid2idx"][t] for t in b["branch_evidence"]]
    rk = rp.e2_rank(cid)
    ev_bytes = sum(len((units[i]["render"] + "\n").encode()) for i in ev)
    fill = pc.e2_select(ix, rk["ranked"], max(0, pc.BUDGET - ev_bytes), exclude=set(ev))
    ev_block = "\n".join(units[i]["line"] for i in sorted(ev, key=lambda i: units[i]["chron"]))
    ctx = (f"Memory search result (earlier turn(s) selected as most relevant; link: {b['branch_link']}):\n{ev_block}\n\n"
           f"Other retrieved excerpts:\n{pc.render(ix, fill)}") if ev else pc.render(ix, fill)
    user = f"Past conversation excerpts:\n{ctx}\n\nCurrent conversation:\n{ix['q_text']}\n\nReply naturally and concisely:"
    r = rp.CACHE.call(sp.GPT4O, sp.GPT4O_PIN, [{"role": "system", "content": pc.lp.ANSWER_SYSTEM}, {"role": "user", "content": user}],
                      max_tokens=256, json_mode=False, script="p1a_plain_cell", stage="reader_plain", key=f"plus-{cid}")
    rec = {"task": f"plus-{cid}", "cid": cid, "arm": "br4o_plain", "category": ix["category"], "answer": r["raw"],
           "usd": r["usd_this_call"], "reply_words": len(r["raw"].split()), "cue_in_ctx": b["cue_in_ctx"],
           "parse_ok": True, "n_notes": None, "citation": {"cited": 0, "valid": 0, "all_valid": None}}
    sp.append_jsonl(out_p, rec, L)
    g = rp.judge(rec); sp.append_jsonl(out_g, g, L)
with ThreadPoolExecutor(6) as pool:
    list(pool.map(one, [c for c in held if c not in done]))
G = {r["cid"]: r["score"] for r in sp.load_jsonl(out_g)}
print("br4o_plain", sum(G.values()), "/", len(G), "spend", round(sp.ledger_total_usd(), 4))
