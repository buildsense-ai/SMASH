#!/usr/bin/env python3
"""Step 3c: compute the exact disjoint unseen/seen LongMemEval-S ID split and write the
pre-registration document. MUST be committed before any API call on any unseen LME question.

Scan rule (exact, pinned here):
- Scan PROVENANCE.json plus every text file under artifacts/ and runs/ for LME question IDs,
  with regex r'\bgpt4_[0-9a-z]{8}(?:_abs)?\b|\b[0-9a-f]{8}(?:_abs)?\b'
- EXCLUDING: artifacts/icml-abc/ (an external-benchmark archive whose ID lists are dataset
  definitions/split manifests rather than evaluation exposure — matches the ~252/~248 expectation
  documented in the Opus-approved plan), and runs/longmemeval-data/ (the dataset definitions),
  and runs/official-parity/ (this pipeline's own outputs).
- A question is SEEN if its ID appears anywhere else; otherwise UNSEEN.
"""
from __future__ import annotations

import json
import pathlib
import sys
import collections
import os

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "official-parity"))
import parity_lib as pl  # noqa: E402

OUT = ROOT / "runs" / "official-parity"
EXPERIMENTS = ROOT / "experiments" / "official-parity"


def scan_ids():
    lme = json.loads((ROOT / "runs" / "longmemeval-data" / "longmemeval_s_cleaned.json").read_text())
    lme_ids = {x["question_id"] for x in lme}
    qtype = {x["question_id"]: x["question_type"] for x in lme}
    pat = pl.LME_ID_PATTERN
    hits_by_id = collections.defaultdict(set)
    files = [ROOT / "PROVENANCE.json"]
    for base in ("runs", "artifacts"):
        for dirpath, dirs, fnames in os.walk(ROOT / base):
            for fn in fnames:
                p = pathlib.Path(dirpath) / fn
                rel = str(p.relative_to(ROOT))
                if rel.startswith("runs/longmemeval-data/"):
                    continue
                if rel.startswith("artifacts/icml-abc/"):
                    continue
                if rel.startswith("runs/official-parity/"):
                    continue
                files.append(p)
    for f in files:
        try:
            if f.stat().st_size > 400_000_000:
                continue
            if f.suffix in (".npz", ".npy", ".png", ".jpg", ".pdf", ".gz", ".parquet"):
                continue
            text = f.read_text(errors="ignore")
        except Exception:
            continue
        for t in set(pat.findall(text)) & lme_ids:
            hits_by_id[t].add(str(f.relative_to(ROOT)))
    return lme_ids, qtype, hits_by_id


def main():
    lme_ids, qtype, hits_by_id = scan_ids()
    seen = sorted(lme_ids & set(hits_by_id))
    unseen = sorted(lme_ids - set(hits_by_id))
    print(f"seen={len(seen)} unseen={len(unseen)}")

    def breakdown(ids):
        c = collections.Counter()
        for i in ids:
            c["abstention" if "_abs" in i else qtype[i]] += 1
        return dict(sorted(c.items()))

    bu, bs = breakdown(unseen), breakdown(seen)
    print("unseen:", bu)
    print("seen:", bs)

    freeze = json.loads((OUT / "opta_freeze.json").read_text())
    fc = freeze["frozen_config"]

    prereg = {
        "schema": "official-parity-preregistration-v1",
        "created_utc": __import__('time').strftime("%Y-%m-%dT%H:%M:%SZ", __import__('time').gmtime()),
        "frozen_opta_config": {
            "mode": fc["mode"],
            "trunc_bytes": fc["trunc_bytes"],
            "hit_cap": fc["hit_cap"],
            "budget_bytes": fc["budget_bytes"],
            "neighbor_radius": fc["neighbor_radius"],
            "retrieval": "frozen E2 M-Hybrid: BM25 + dense openai/text-embedding-3-small + date-window probe RRF, k_rrf=40, weights 1.0/0.85/0.008",
            "packer_module": fc["packer_module"],
            "packer_sha256": fc["packer_sha256"],
        },
        "frozen_e2_config": {
            "mode": "e2",
            "budget_bytes": fc["budget_bytes"],
            "neighbor_radius": fc["neighbor_radius"],
            "retrieval": "identical to frozen Opt A' — the ONLY difference is packing",
            "packer_module": fc["packer_module"],
            "packer_sha256": fc["packer_sha256"],
        },
        "scan_rule": {
            "regex": r"\bgpt4_[0-9a-z]{8}(?:_abs)?\b|\b[0-9a-f]{8}(?:_abs)?\b",
            "scanned": ["PROVENANCE.json", "artifacts/**", "runs/**"],
            "excluded": ["artifacts/icml-abc/**", "runs/longmemeval-data/**", "runs/official-parity/**"],
            "rationale": "artifacts/icml-abc is an external-benchmark archive whose ID lists are dataset/split manifests (not evaluation exposure of this project's pipeline); runs/longmemeval-data is the dataset definition itself.",
        },
        "unseen_ids": unseen,
        "seen_ids": seen,
        "unseen_sha256": pl.sha256_obj(unseen),
        "seen_sha256": pl.sha256_obj(seen),
        "counts": {"unseen": len(unseen), "seen": len(seen), "unseen_breakdown": bu, "seen_breakdown": bs},
        "primary_endpoint": {
            "name": "unseen MS+TR paired exact McNemar (OptA' vs E2)",
            "population": "unseen questions of type multi-session or temporal-reasoning (non-abstention)",
            "test": "two-sided exact McNemar on per-question correct/incorrect, arms paired by question_id",
            "reader": "catsco/deepseek-flash reasoning_effort=low (primary reader, $0 OpenAI)",
        },
        "guardrail": {
            "name": "unseen SSA must not lose more than 2 questions",
            "population": "unseen single-session-assistant (non-abstention)",
            "criterion": "net_loss = (E2 correct & OptA wrong) - (OptA correct & E2 wrong) <= 2",
        },
        "secondary_reporting": [
            "full 500-question gpt-4o-2024-08-06 reader + judge comparison rows for both arms (comparability row vs LongMemEval ICLR 2025), split into unseen/seen in the appendix",
            "unseen/seen/full breakdown for all 6 question types + all 30 _abs abstention questions",
            "exact measured OpenAI USD spend (prompt + cached + completion)",
        ],
        "models": {
            "primary_reader": "catsco/deepseek-flash (reasoning_effort=low)",
            "official_reader": "openai/gpt-4o-2024-08-06 (temperature=0, max_tokens=512)",
            "judge": "openai/gpt-4o-2024-08-06 (temperature=0, max_tokens=10), official evaluate_qa.py prompts",
            "embeddings": "openai/text-embedding-3-small",
        },
    }

    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    out_path = EXPERIMENTS / "preregistration.json"
    out_path.write_text(json.dumps(prereg, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out_path}")
    print("COMMIT THIS FILE BEFORE ANY UNSEEN LME API CALL.", flush=True)


if __name__ == "__main__":
    main()
