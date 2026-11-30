#!/usr/bin/env python3
"""Generate verbatim-anchored Feynman index cards (gpt-4o-mini-2024-07-18) and arm-3b query tags.

Usage:
  f1_cards.py --split f1        # 272 background sessions (10 base LoCoMo conversations) + heldout-80 + dev40 cues
  f1_cards.py --split test281   # 281 test cue sessions; refuses to run unless the pre-registration is committed

Writes (gitignored): runs/feynman-pilot/cards_sessions.jsonl, qtags_<split>.jsonl, fp_chat_cache.jsonl,
openai_spend_ledger.jsonl. Stage sub-cap (F1 $0.60, F1b $0.70 cumulative) on top of the $2.00 hard cap.
"""
import argparse
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fp_lib as F  # noqa: E402

L, sp = F.L, F.sp
LK = threading.Lock()
STAGE_CAP = {"f1": 0.60, "test281": 0.70}  # cumulative ledger USD at which the stage aborts


def split_cids(name: str) -> list[int]:
    split = json.loads((F.ROOT / "experiments/tier1-sota/plus_sota_split.json").read_text())
    return {"heldout80": L.pc.corpus()["heldout"], "dev40": split["dev40"], "test281": split["test281"]}[name]


def require_committed_prereg() -> None:
    p = "experiments/tier1-sota/preregistration_feynman_281.json"
    log = subprocess.run(["git", "log", "--format=%H", "--", p], cwd=F.ROOT, capture_output=True, text=True).stdout.split()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", p], cwd=F.ROOT, capture_output=True, text=True).stdout.strip()
    if not log or dirty:
        sys.exit(f"REFUSING test281: {p} must be committed (and unmodified) before any test281 card generation")
    print(f"[prereg] committed at {log[0][:12]}", flush=True)


def guard(stage_cap: float) -> float:
    tot = sp.raise_if_cap()
    if tot >= stage_cap:
        raise sp.SpendCapError(f"STAGE SUB-CAP: ${tot:.4f} >= ${stage_cap:.2f}. Aborting.")
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["f1", "test281"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.split == "test281":
        require_committed_prereg()
        tag_splits = ["test281"]
        sessions = [F.cue_session(c) for c in split_cids("test281")]
    else:
        tag_splits = ["heldout80", "dev40"]
        sessions = F.bg_sessions() + [F.cue_session(c) for s in tag_splits for c in split_cids(s)]
    cap = STAGE_CAP[a.split]
    path = F.OUT / "cards_sessions.jsonl"
    done = set(F.load_cards())
    todo = [s for s in sessions if s["skey"] not in done]
    print(f"[cards] {len(sessions)} sessions, {len(sessions) - len(todo)} cached, {len(todo)} pending; "
          f"ledger ${sp.ledger_total_usd():.4f} (stage cap ${cap:.2f}, hard cap ${sp.CAP_USD:.2f})", flush=True)

    def job(s):
        guard(cap)
        return F.write_cards(s, stage=f"cards_{a.split}")

    n = 0
    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(job, s): s["skey"] for s in todo}
        for f in as_completed(futs):
            rec = f.result()  # PinnedModelError / SpendCapError propagate and abort
            sp.append_jsonl(path, rec, LK)
            n += 1
            if n % 25 == 0 or n == len(todo):
                print(f"[cards] {n}/{len(todo)} ledger ${sp.ledger_total_usd():.4f}", flush=True)

    for s in tag_splits:
        rows = L.sp.load_jsonl(L.DATA / f"p1_abduction_{s}.jsonl")
        qp = F.OUT / f"qtags_{s}.jsonl"
        have = {r["cid"] for r in sp.load_jsonl(qp)}
        pend = [r for r in rows if r["cid"] not in have]

        def tjob(r, s=s):
            guard(cap)
            pm = [h["past_message"] for h in r["hypotheses"]]
            return {"cid": r["cid"], "tags": F.query_tags(r["cid"], pm, stage=f"qtags_{s}")}

        with ThreadPoolExecutor(a.workers) as pool:
            for f in as_completed([pool.submit(tjob, r) for r in pend]):
                sp.append_jsonl(qp, f.result(), LK)
        print(f"[qtags] {s}: {len(rows)} cases ({len(pend)} new); ledger ${sp.ledger_total_usd():.4f}", flush=True)
    print(f"[done] ledger total ${sp.ledger_total_usd():.4f}", flush=True)


if __name__ == "__main__":
    main()
