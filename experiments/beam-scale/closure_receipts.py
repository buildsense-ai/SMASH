"""R5a S3 — ClosureReceipt replay over the 1,400 archived BEAM-scale catslog seed lists ($0, no LLM).

For every 500K/1M probe (conversations 1-35): rebuild the cached diary runtime (diary cache only; every
LLM entry point raises), recompute the 12 ranked closure seeds exactly as answer_probe_catslog_scale
does, and run them through `catslog-graph receipts` (receipt.go, which only CALLS the frozen
QueryClosure). Pass only if the R4 census is reproduced exactly and the delivered closure equals the
cached answer trace on 1,400/1,400.

beam_scale.py and catslog-graph/main.go are frozen and are not modified; main.go's SHA-256 is asserted
against every existing freeze manifest (beam-catslog, beam-scale; beam-v2 once it exists) before anything runs. The receipts binary is built into a temporary
directory, so the archived runs/beam-scale/bin/catslog-graph is never touched.

Usage (repo root):  python3 experiments/beam-scale/closure_receipts.py
Writes experiments/beam-scale/reports/closure_receipts.json (summary) and, if the directory exists,
tmp/2026-12-05-arch-sota-review/r5a-artifacts/closure_receipts_per_probe.json.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GO_DIR = ROOT / "experiments" / "beam-catslog" / "cmd" / "catslog-graph"
FREEZES = [ROOT / "experiments" / d / "freeze.json" for d in ("beam-catslog", "beam-scale", "beam-v2")]
OUT_SUMMARY = HERE / "reports" / "closure_receipts.json"
OUT_PER_PROBE = ROOT / "tmp" / "2026-12-05-arch-sota-review" / "r5a-artifacts" / "closure_receipts_per_probe.json"
TOPK = 5

# Census targets (R4 l5_census.json); the replay must reproduce them exactly.
EXPECT = {
    "probes": 1400,
    "top5_slots": 7000,
    "top5_dropped": 3059,
    "probes_with_top5_drop": 1309,
    "budget_exceeded": {"500k": 237, "1m": 82},
    "stage_error": 0,
    "delivered_matches_cache": 1400,
}


def main_go_sha() -> str:
    return hashlib.sha256((GO_DIR / "main.go").read_bytes()).hexdigest()


def assert_main_go_frozen() -> str:
    sha = main_go_sha()
    for f in FREEZES:
        if not f.exists():
            continue
        pinned = json.loads(f.read_text(encoding="utf-8")).get("catslog_graph_go_sha256")
        assert pinned in (None, sha), f"main.go sha256 {sha} != {f} pin {pinned}"
    return sha


def build_receipts_binary(dst: Path) -> Path:
    env = os.environ.copy()
    env.pop("GOROOT", None)
    mise_go = subprocess.run(["mise", "which", "go"], capture_output=True, text=True)
    if mise_go.returncode == 0 and mise_go.stdout.strip():
        env["PATH"] = f"{Path(mise_go.stdout.strip()).parent}:{env.get('PATH', '')}"
    out = dst / "catslog-graph-receipts"
    subprocess.run(["go", "build", "-o", str(out), "."], cwd=str(GO_DIR), env=env, check=True)
    return out


def load_beam_scale():
    spec = importlib.util.spec_from_file_location("beam_scale_r5a", HERE / "beam_scale.py")
    bs = importlib.util.module_from_spec(spec)
    saved, sys.argv = sys.argv, sys.argv[:1]
    spec.loader.exec_module(bs)
    sys.argv = saved

    def _no_llm(*a, **k):
        raise RuntimeError("LLM call attempted during $0 receipt replay")

    bs.llm_call_strict = _no_llm
    for mod in (bs.fe, bs.bc, bs.bs):
        for name in ("llm_call", "llm_call_strict", "llm_json_call", "chat", "call_llm", "post", "call"):
            if hasattr(mod, name):
                setattr(mod, name, _no_llm)
    return bs


def main() -> int:
    sha = assert_main_go_frozen()
    bs = load_beam_scale()
    sig = bs.catslog_config_sig()
    cache = bs.RUN / "calls" / f"ans_catslog_{sig}"
    rows = []
    with tempfile.TemporaryDirectory() as td:
        binp = build_receipts_binary(Path(td))
        for split in ("500k", "1m"):
            cids = bs.SPLITS[split]["dev_ids"] + bs.SPLITS[split]["ho_ids"]
            for conv in bs.load_split_convs(split, cids):
                rt = bs.prepare_catslog_runtime_scale(conv, split)
                probes = bs.extract_probes([conv])
                reqs = [{
                    "name": p["probe_id"],
                    "ranked_seeds": bs.rank_diary_closure_seeds_lex(
                        nodes=rt["diary"]["nodes"], diary_bm25=rt["diary_bm25"],
                        diary_bm25_stem=rt["diary_bm25_stem"], q=p["question"], limit=12),
                    "budget_bytes": bs.CLOSURE_BUDGET_BYTES,
                } for p in probes]
                proc = subprocess.run([str(binp), "receipts"], text=True, capture_output=True,
                                      input=json.dumps({"corpus": rt["diary"]["corpus_spec"], "closures": reqs}, ensure_ascii=False))
                if proc.returncode != 0:
                    raise RuntimeError(f"receipts rc={proc.returncode}: {proc.stderr[:600]}")
                resp = json.loads(proc.stdout)
                for p, res, rc in zip(probes, resp["closure_results"], resp["closure_receipts"]):
                    assert res["name"] == p["probe_id"]
                    cached = json.loads((cache / split / f"{p['probe_id']}.json").read_text(encoding="utf-8"))["trace"]
                    rendered = len(bs.bc.render_closure_result(res, rt["meta_by_nid"]).encode("utf-8"))
                    rows.append({
                        "split": split, "probe_id": p["probe_id"], "category": p["category"],
                        "outcome": rc["outcome"], "legacy_outcome": rc["legacy_outcome"],
                        "used_bytes": rc["used_bytes"], "delivered_nodes": rc["delivered_nodes"],
                        "unbounded_nodes": rc["unbounded_nodes"], "unbounded_bytes": rc["unbounded_bytes"],
                        "top5_dropped": rc["top5_dropped"], "dropped_seeds": rc["dropped_seeds"],
                        "seeds": [[s["rank"], s["status"], s.get("solo_bytes", 0), s["fits_alone"]] for s in rc["seeds"]],
                        "matches_cache": (cached.get("closure_outcome") == res["outcome"]
                                          and cached.get("closure_nodes") == len(res.get("nodes") or [])
                                          and cached.get("closure_bytes") == rendered),
                    })
                print(f"  {split} conv {conv['conversation_id']}: {len(probes)} receipts", flush=True)

    def summarize(rs):
        statuses = collections.Counter(st for r in rs for _, st, _, _ in r["seeds"])
        top5 = collections.Counter(st for r in rs for rank, st, _, _ in r["seeds"] if rank <= TOPK)
        n = max(1, len(rs))
        return {
            "probes": len(rs),
            "receipt_outcomes": dict(collections.Counter(r["outcome"] for r in rs)),
            "legacy_outcomes": dict(collections.Counter(r["legacy_outcome"] for r in rs)),
            "seed_statuses": dict(statuses),
            "top5_slots": sum(top5.values()),
            "top5_dropped": top5["dropped_budget"],
            "top5_drop_rate": round(top5["dropped_budget"] / max(1, sum(top5.values())), 4),
            "probes_with_top5_drop": sum(r["top5_dropped"] > 0 for r in rs),
            "probes_with_top5_drop_rate": round(sum(r["top5_dropped"] > 0 for r in rs) / n, 4),
            "budget_exceeded": sum(r["outcome"] == "budget_exceeded" for r in rs),
            "budget_exceeded_rate": round(sum(r["outcome"] == "budget_exceeded" for r in rs) / n, 4),
            "rank1_dropped": sum(any(rank == 1 and st == "dropped_budget" for rank, st, _, _ in r["seeds"]) for r in rs),
            "dropped_seed_fits_alone": sum(1 for r in rs for _, st, _, fits in r["seeds"] if st == "dropped_budget" and fits),
            "stage_error": statuses["stage_error"],
            "mean_delivered_nodes": round(sum(r["delivered_nodes"] for r in rs) / n, 4),
            "mean_unbounded_nodes": round(sum(r["unbounded_nodes"] for r in rs) / n, 4),
            "max_used_bytes": max((r["used_bytes"] for r in rs), default=0),
            "delivered_matches_cache": sum(r["matches_cache"] for r in rs),
        }

    summary = {"version": "closure-receipt/1", "policy": "greedy_skip/1", "llm_calls": 0,
               "main_go_sha256": sha, "config_sig": sig, "closure_budget_bytes": bs.CLOSURE_BUDGET_BYTES,
               "overall": summarize(rows),
               "500k": summarize([r for r in rows if r["split"] == "500k"]),
               "1m": summarize([r for r in rows if r["split"] == "1m"])}
    o = summary["overall"]
    checks = {
        "probes": o["probes"] == EXPECT["probes"],
        "top5_slots": o["top5_slots"] == EXPECT["top5_slots"],
        "top5_dropped": o["top5_dropped"] == EXPECT["top5_dropped"],
        "probes_with_top5_drop": o["probes_with_top5_drop"] == EXPECT["probes_with_top5_drop"],
        "budget_exceeded_500k": summary["500k"]["budget_exceeded"] == EXPECT["budget_exceeded"]["500k"],
        "budget_exceeded_1m": summary["1m"]["budget_exceeded"] == EXPECT["budget_exceeded"]["1m"],
        "stage_error": o["stage_error"] == EXPECT["stage_error"],
        "delivered_matches_cache": o["delivered_matches_cache"] == EXPECT["delivered_matches_cache"],
        "main_go_unchanged": main_go_sha() == sha,
    }
    summary["census_reproduced"] = all(checks.values())
    summary["checks"] = checks
    OUT_SUMMARY.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if OUT_PER_PROBE.parent.exists():
        OUT_PER_PROBE.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0 if summary["census_reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
