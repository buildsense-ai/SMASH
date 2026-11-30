#!/usr/bin/env python3
"""P1: HyDE + keywords abduction probe (gpt-4o-2024-08-06, JSON) and faithful 12-lane window.

Per case: one abduction call -> 6 hypotheses {kind, keywords, past_message}. Primary window ("split"):
keywords feed the 6 FTS5 BM25 lanes, past_message embeddings (3-small) feed the 6 dense lanes.
Diagnostics (no extra chat calls): past_message for both lane types; keywords for both lane types.
Hard gate (pre-stated): split cue-in-window >= threshold from p0_report.json (60/80). No selector/reader/judge.

Usage: p1_abduction.py --split heldout80|unseen321 [--workers 8]
       (unseen321 is only reachable through p3_run.py after the committed pre-registration)
"""
import argparse
import json
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402

KINDS = ("causal", "state", "goal", "value")
LK = threading.Lock()


def parse_abduction(raw: str):
    try:
        obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except Exception:
        return None, [], False
    hyps = []
    for h in (obj.get("hypotheses") or [])[:6] if isinstance(obj, dict) else []:
        if not isinstance(h, dict):
            continue
        kw = h.get("keywords")
        kw = " ".join(map(str, kw)) if isinstance(kw, list) else str(kw or "")
        pm = str(h.get("past_message") or "")
        kw, pm = kw.strip()[:192], pm.strip()[:192]
        if kw or pm:
            hyps.append({"kind": str(h.get("kind") or ""), "keywords": kw or pm, "past_message": pm or kw})
    return (obj.get("update") if isinstance(obj, dict) else None), hyps, True


def abduce(cid: int) -> dict:
    ix = L.pc.case_index(cid)
    msgs = [{"role": "system", "content": L.ABDUCTION_SYSTEM}, {"role": "user", "content": f"Update:\n{ix['q_text']}"}]
    r = L.chat(msgs, max_tokens=800, json_mode=True, stage="abduction", key=f"plus-{cid}")
    upd, hyps, ok = parse_abduction(r["raw"])
    return {"cid": cid, "raw": r["raw"], "parse_ok": ok, "update": upd, "hypotheses": hyps, "n_hyp": len(hyps),
            "usd": r["usd_this_call"], "model": r["model"], "fp": r["fp"], "finish_reason": r["finish_reason"],
            "cache_hit": r["cache_hit"]}


def run_abduction(cids, path: pathlib.Path, workers: int) -> dict:
    rows = {r["cid"]: r for r in L.sp.load_jsonl(path)}
    todo = [c for c in cids if c not in rows]
    print(f"[abduction] {len(rows)} cached, {len(todo)} pending, spend ${L.ledger_total():.4f}", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(abduce, c): c for c in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
            except (L.sp.PinnedModelError, L.sp.SpendCapError):
                raise
            except Exception as exc:
                print(f"  ERR plus-{futs[f]}: {exc}", flush=True)
                continue
            L.sp.append_jsonl(path, rec, LK)
            rows[rec["cid"]] = rec
            if k % 20 == 0:
                print(f"  {k}/{len(todo)} spend ${L.ledger_total():.4f}", flush=True)
    return rows


def embed_hypotheses(rows: dict, cids, vec_path: pathlib.Path):
    """Embed past_message and keywords strings (3-small), cached on disk by text."""
    import numpy as np
    cache = {}
    if vec_path.exists():
        z = np.load(vec_path, allow_pickle=False)
        cache = dict(zip(z["texts"].tolist(), z["vecs"]))
    need = sorted({t for c in cids for h in rows[c]["hypotheses"] for t in (h["past_message"], h["keywords"])} - set(cache))
    if need:
        vecs = L.embed(need, stage="p1_embed_hypotheses")
        cache.update(zip(need, vecs))
        texts = sorted(cache)
        np.savez_compressed(vec_path, texts=np.array(texts), vecs=np.vstack([cache[t] for t in texts]))
    return cache


def windows_for(cid: int, rec: dict, vec: dict) -> dict:
    import numpy as np
    W = L.window_index(cid)
    hyps = rec["hypotheses"]
    if not hyps:  # invalid abduction: fall back to the update itself as the only query (counted)
        q = L.pc.case_index(cid)["q_text"][:192]
        hyps = [{"keywords": q, "past_message": q}]
        vq = L.embed([q], stage="p1_embed_fallback")
        vec = {**vec, q: vq[0]}
    kw = [h["keywords"] for h in hyps]
    pm = [h["past_message"] for h in hyps]
    v_pm = np.vstack([vec[t] for t in pm])
    v_kw = np.vstack([vec[t] for t in kw])
    split = L.evidence_window(W, kw, v_pm)
    return {"split": split, "sentence_both": L.evidence_window(W, pm, v_pm), "keywords_both": L.evidence_window(W, kw, v_kw),
            "W": W}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="heldout80", choices=["heldout80"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    held = L.pc.corpus()["heldout"]
    p0 = json.loads((L.DATA / "p0_report.json").read_text())
    gate = p0["P1_gate_threshold"]
    rows = run_abduction(held, L.DATA / "p1_abduction_heldout80.jsonl", a.workers)
    missing = [c for c in held if c not in rows]
    if missing:
        raise SystemExit(f"abduction incomplete: {missing} (rerun to refill; 429 refills only)")
    vec = embed_hypotheses(rows, held, L.DATA / "p1_hyp_vecs.npz")
    res = {"split": 0, "sentence_both": 0, "keywords_both": 0}
    per = []
    win_log = L.DATA / "p1_windows_heldout80.jsonl"
    win_log.unlink(missing_ok=True)
    for cid in held:
        w = windows_for(cid, rows[cid], vec)
        W = w.pop("W")
        row = {"cid": cid, "n_hyp": rows[cid]["n_hyp"], "kinds": [h["kind"] for h in rows[cid]["hypotheses"]]}
        for k in res:
            hit = L.cue_in(W, w[k])
            res[k] += int(hit)
            row[k] = hit
        row["split_records"] = len(w["split"])
        per.append(row)
        L.sp.append_jsonl(win_log, {"cid": cid, "split_window": w["split"],
                                    "cue_positions": [p for p, i in enumerate(w["split"]) if W["is_cue"][i]]}, LK)
    kinds = {}
    for c in held:
        for h in rows[c]["hypotheses"]:
            kinds[h["kind"]] = kinds.get(h["kind"], 0) + 1
    usd = sum(r["usd"] for r in rows.values())
    passed = res["split"] >= gate
    rep = {"step": "P1 HyDE + keywords abduction probe (gpt-4o-2024-08-06) on heldout-80",
           "n": len(held), "cue_in_window": res, "primary": "split", "gate_threshold": gate,
           "P0_ceiling_12lane": p0["P0_ceiling_12lane"], "gate_pass": passed,
           "parse_failures": sum(1 for c in held if not rows[c]["parse_ok"]),
           "cases_with_fewer_than_6_hypotheses": sum(1 for c in held if rows[c]["n_hyp"] < 6),
           "hypothesis_kinds": kinds, "abduction_usd": round(usd, 4),
           "ledger_total_usd": round(L.ledger_total(), 4),
           "pinned_models_seen": sorted({r["model"] for r in rows.values()}),
           "per_case": per}
    (L.DATA / "p1_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "per_case"}, indent=1))
    print("P1 GATE:", "PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
