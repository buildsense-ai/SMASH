#!/usr/bin/env python3
"""LongMemEval-S data access shared by the SOTA-push LME scripts (offline, $0)."""
from __future__ import annotations

import functools
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "e2-longmemeval"))
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
import run_e2 as e2  # noqa: E402
import run_e2_lme as lme  # noqa: E402

PARITY = ROOT / "runs" / "official-parity"
EMB_DIR = PARITY / "lme_emb_3small"          # reused text-embedding-3-small unit caches (identical units)
QVEC_PATH = PARITY / "lme_emb_questions" / "qvecs.npz"
PREREG = ROOT / "experiments" / "official-parity" / "preregistration.json"


@functools.lru_cache(maxsize=1)
def dataset() -> dict:
    return {x["question_id"]: x for x in json.loads(lme.DATA.read_text())}


@functools.lru_cache(maxsize=1)
def splits() -> tuple[list[str], list[str]]:
    p = json.loads(PREREG.read_text())
    return sorted(p["seen_ids"]), sorted(p["unseen_ids"])


@functools.lru_cache(maxsize=1)
def qvecs() -> dict:
    z = np.load(QVEC_PATH)
    return {qid: z["vecs"][i] for i, qid in enumerate(list(z["ids"]))}


def group_of(qid: str) -> str:
    return "abstention" if "_abs" in qid else dataset()[qid]["question_type"]


@functools.lru_cache(maxsize=600)
def prep(qid: str):
    case = dataset()[qid]
    units = lme.build_units(case)
    vecs = np.load(EMB_DIR / f"{qid}.npz")["vecs"]
    assert len(vecs) == len(units), qid
    for u in units:
        t = case["haystack_sessions"][u["session_idx"]][u["pos"]]
        u["has_answer"] = bool(t.get("has_answer"))
    bm25 = e2.BM25Index([e2.tokenize(u["embed_text"]) for u in units])
    return units, vecs, bm25, lme.parse_session_date(case["question_date"])
