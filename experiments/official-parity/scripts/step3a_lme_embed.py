#!/usr/bin/env python3
"""Step 3a (~$1.5 OpenAI): embed all 500 LongMemEval-S haystacks with openai/text-embedding-3-small.

- Turn-level M-layer units identical to run_e2_lme.build_units (contextualized embed_text).
- Any single unit whose embed_text exceeds ~7,500 tokens (approximated 3.9 chars/token, conservative)
  is truncated to head+tail before embedding so 8,191-token code dumps never fail.
- Cache: per-question npz under runs/official-parity/lme_emb_3small/{qid}.npz (vecs + unit count);
  question embeddings in runs/official-parity/lme_emb_questions/qvecs.npz (with ids array).
- Resumable: skips cached questions; usage written to shared ledger.
"""
from __future__ import annotations

import sys
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "e2-longmemeval"))
sys.path.insert(0, str(ROOT / "runs" / "official-parity"))

import run_e2_lme as lme  # noqa: E402
import parity_lib as pl  # noqa: E402

OUT = ROOT / "runs" / "official-parity"
EMB_DIR = OUT / "lme_emb_3small"
QVEC_DIR = OUT / "lme_emb_questions"
EMB_DIR.mkdir(parents=True, exist_ok=True)
QVEC_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "openai/text-embedding-3-small"
PINNED = "text-embedding-3-small"
MAX_CHARS = int(7000 * 3.2)  # conservative char approximation of the 7,500-token limit (timestamped transcripts skew low chars/token)
BATCH = 48
WORKERS = 4
EMBED_RETRIES = 10


def truncate_for_embed(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    half = MAX_CHARS // 2 - 40
    return text[:half] + "\n... [middle truncated for embedding] ...\n" + text[-half:]


def embed_batch(texts: list[str], stage: str) -> list[list[float]]:
    vecs, usage = pl.embed(
        pl.BASE_URL, MODEL, texts, script="step3a", stage=stage, pinned_suffix=PINNED, timeout=180, retries=EMBED_RETRIES,
    )
    return vecs


def embed_units_for(qid: str, units: list[dict]) -> np.ndarray:
    """Embed all units of one question in batches; returns (n,1536) normalized."""
    texts = [truncate_for_embed(u["embed_text"]) for u in units]
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        out.extend(embed_batch(texts[i:i + BATCH], f"units_{qid}"))
    arr = np.asarray(out, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def main():
    dataset = lme.json.loads(lme.DATA.read_text())
    print(f"{len(dataset)} cases", flush=True)

    # Phase 1: per-question unit embeddings
    def case_units(case):
        return lme.build_units(case)

    todo = []
    for case in dataset:
        qid = case["question_id"]
        p = EMB_DIR / f"{qid}.npz"
        if p.exists():
            try:
                z = np.load(p)
                if len(z["vecs"]) == int(z["n_units"]):
                    continue
            except Exception:
                pass
        todo.append(case)
    print(f"unit embeddings: {len(dataset) - len(todo)} cached, {len(todo)} pending", flush=True)

    lock = threading.Lock()
    done = 0
    errs = 0
    t0 = time.monotonic()

    def do_case(case):
        qid = case["question_id"]
        units = case_units(case)
        vecs = embed_units_for(qid, units)
        p = EMB_DIR / f"{qid}.npz"
        tmp = EMB_DIR / f".{qid}.tmp.npz"
        np.savez_compressed(tmp, vecs=vecs, n_units=len(units))
        tmp.replace(p)
        return qid, len(units)

    if todo:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = {pool.submit(do_case, c): c["question_id"] for c in todo}
            for f in as_completed(futs):
                try:
                    qid, nu = f.result()
                    with lock:
                        done += 1
                        if done % 10 == 0 or done == len(todo):
                            dt = time.monotonic() - t0
                            print(f"  [units] {done}/{len(todo)} questions ({dt:.0f}s) spend=${pl.ledger_total_usd():.2f}", flush=True)
                except Exception as exc:
                    with lock:
                        errs += 1
                        print(f"  [units ERR {errs}] {futs[f]}: {exc}", flush=True)

    # Phase 2: question embeddings (one vector per question, order-independent ids array)
    qvec_path = QVEC_DIR / "qvecs.npz"
    existing: dict[str, int] = {}
    ids: list[str] = []
    vecs_list: list[list[float]] = []
    if qvec_path.exists():
        z = np.load(qvec_path)
        ids = list(z["ids"])
        vecs_list = [list(map(float, row)) for row in z["vecs"]]
        existing = {qid: i for i, qid in enumerate(ids)}
    missing = [c for c in dataset if c["question_id"] not in existing]
    print(f"question embeddings: {len(existing)} cached, {len(missing)} pending", flush=True)
    if missing:
        texts = [truncate_for_embed(c["question"]) for c in missing]
        all_new: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            all_new.extend(embed_batch(texts[i:i + BATCH], "questions"))
        for c, v in zip(missing, all_new):
            ids.append(c["question_id"])
            vecs_list.append(v)
        arr = np.asarray(vecs_list, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = arr / norms
        np.savez_compressed(qvec_path, vecs=arr, ids=np.array(ids))
    print(f"STEP3A COMPLETE errors={errs} spend=${pl.ledger_total_usd():.2f}", flush=True)


if __name__ == "__main__":
    main()
