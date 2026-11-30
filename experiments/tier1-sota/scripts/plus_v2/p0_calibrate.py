#!/usr/bin/env python3
"""P0: text-embedding-3-small ceiling calibration (~$0.0001).

Embed the 480 archived DeepSeek (thinking=low) collect_evidence queries (80 x 6) with pinned
text-embedding-3-small and replay the faithful 12-lane window on our cached LoCoMo-Plus index.
Reports cue-in-window /80 for the 12-lane window (primary) and lane ablations (diagnostic).
"""
import json
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402

OUT = L.DATA / "p0_report.json"
QV = L.DATA / "p0_archived_query_vecs.npz"


def main():
    import numpy as np
    C = L.pc.corpus()
    held = C["heldout"]
    arch = L.archived_queries()
    assert sorted(arch) == sorted(held), "archived predictions must cover heldout-80"
    flat = [(cid, j, q) for cid in held for j, q in enumerate(arch[cid])]
    if QV.exists():
        vecs = np.load(QV)["vecs"]
    else:
        vecs = L.embed([q for _, _, q in flat], stage="p0_embed_archived_queries")
        np.savez_compressed(QV, vecs=vecs)
    assert len(vecs) == len(flat)
    by = {}
    for (cid, j, q), v in zip(flat, vecs):
        by.setdefault(cid, []).append(v)
    res = {k: 0 for k in ("w12_fts_dense", "w6_fts_only", "w6_dense_only", "w12_e2bm25_dense", "w6_e2bm25_only",
                          "archived_window_cue", "archived_selected_cue")}
    per = []
    for cid in held:
        W = L.window_index(cid)
        qs, qv = arch[cid], np.vstack(by[cid])
        w12 = L.evidence_window(W, qs, qv)
        row = {"cid": cid, "n_queries": len(qs),
               "w12_fts_dense": L.cue_in(W, w12), "w12_records": len(w12),
               "w6_fts_only": L.cue_in(W, L.evidence_window(W, qs, None, use_dense=False)),
               "w6_dense_only": L.cue_in(W, L.evidence_window(W, [], qv, use_bm25=False)),
               "w12_e2bm25_dense": L.cue_in(W, L.evidence_window(W, qs, qv, bm25_fn=L.bm25_e2_ranked)),
               "w6_e2bm25_only": L.cue_in(W, L.evidence_window(W, qs, None, bm25_fn=L.bm25_e2_ranked, use_dense=False))}
        tr = L.archived_trace(cid)
        cue_txt = [u["text"][:40] for u in C["cases"][cid]["cue_units"] if u["text"]]
        hit = lambda recs: any(any(c in r.get("text", "") for c in cue_txt) for r in recs)  # noqa: E731
        row["archived_window_cue"] = hit(tr["window"])
        row["archived_selected_cue"] = hit(tr["selected"])
        for k in res:
            res[k] += int(bool(row[k]))
        per.append(row)
    p0 = res["w12_fts_dense"]
    gate = 60 if p0 >= 62 else p0 - 2
    rep = {"step": "P0 3-small ceiling calibration (archived DeepSeek queries replayed on our index)",
           "n": len(held), "n_queries_embedded": len(flat),
           "cue_in_window": res, "P0_ceiling_12lane": p0,
           "P1_gate_threshold": gate,
           "P1_gate_rule": "cue-in-window >= 60/80, or >= P0_ceiling - 2 if P0_ceiling < 62",
           "notes": ["primary = w12_fts_dense: faithful 12-lane window (FTS5 porter BM25 lane + 3-small dense lane per query, "
                     "depth 48, session-diversified, zip_longest, 600-char cap, 8,192 B compact-JSON cap, no neighbours)",
                     "archived_window_cue / archived_selected_cue: cue text found in the archived run's own window / selection "
                     "(archived embedder, archived corpus)",
                     "w*_e2bm25*: diagnostic, Step 7 Python BM25 instead of FTS5"],
           "spend_usd_ledger_total": round(L.ledger_total(), 6),
           "per_case": per}
    OUT.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "per_case"}, indent=1))


if __name__ == "__main__":
    main()
