#!/usr/bin/env python3
"""P2a FAIL diagnostic ($0, no model calls): why the gpt-4o selector missed the cue.

Inputs: sel_heldout80.jsonl (P2a), p1_abduction_heldout80.jsonl, archived DeepSeek branch-only traces,
Step 7 / port grades for context. Output: p2a_diagnostic.json
"""
import json
import pathlib
import statistics
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402


def main():
    C = L.pc.corpus()
    held = C["heldout"]
    S = {r["cid"]: r for r in L.sp.load_jsonl(L.DATA / "sel_heldout80.jsonl")}
    arch_sel = {}
    arch_win = {}
    for cid in held:
        tr = L.archived_trace(cid)
        cue_txt = [u["text"][:40] for u in C["cases"][cid]["cue_units"] if u["text"]]
        hit = lambda recs: any(any(c in r.get("text", "") for c in cue_txt) for r in recs)  # noqa: E731
        arch_sel[cid] = hit(tr["selected"])
        arch_win[cid] = hit(tr["window"])
    rows = [S[c] for c in held]
    empty = [r for r in rows if not r["selected_units"]]
    wrong = [r for r in rows if r["selected_units"] and not r["cue_selected"]]
    first_cue_pos = [min(r["cue_positions"]) for r in rows if r["cue_positions"]]
    cat = {c: L.pc.case_index(c)["category"] for c in held}
    by_cat = {}
    for k in ("causal", "state", "goal", "value"):
        sub = [S[c] for c in held if cat[c] == k]
        by_cat[k] = {"n": len(sub), "cue_in_window": sum(r["cue_in_window"] for r in sub),
                     "cue_selected": sum(r["cue_selected"] for r in sub), "empty": sum(1 for r in sub if not r["selected_units"])}
    both = Counter((arch_sel[c], S[c]["cue_selected"]) for c in held)
    rep = {
        "step": "P2a diagnostic (gpt-4o-2024-08-06 selector, verbatim archived SELECTION contract)",
        "outcome": {"cue_in_window": sum(r["cue_in_window"] for r in rows), "cue_selected": sum(r["cue_selected"] for r in rows),
                    "empty_selection": len(empty), "wrong_quote_selected": len(wrong),
                    "invalid_output": sum(1 for r in rows if r["selection_error"]),
                    "empty_with_cue_in_window": sum(1 for r in empty if r["cue_in_window"]),
                    "conditional_selection_rate": round(sum(r["cue_selected"] for r in rows) / max(1, sum(r["cue_in_window"] for r in rows)), 3)},
        "archived_deepseek_reference": {"cue_in_own_window": sum(arch_win.values()), "cue_selected": sum(arch_sel.values()),
                                        "conditional_selection_rate": round(sum(arch_sel.values()) / max(1, sum(arch_win.values())), 3),
                                        "note": "DeepSeek-flash thinking=low, one Branch agent (abduction + selection in one context), archived embedder"},
        "paired_vs_archived_selection": {"both_selected_cue": both[(True, True)], "archived_only": both[(True, False)],
                                         "gpt4o_only": both[(False, True)], "neither": both[(False, False)]},
        "cue_position_in_window": {"median_first_cue_index": statistics.median(first_cue_pos) if first_cue_pos else None,
                                   "first_cue_in_top5": sum(1 for p in first_cue_pos if p < 5),
                                   "mean_window_records": round(statistics.mean(r["n_window"] for r in rows), 1)},
        "by_category": by_cat,
        "gate_math": ("P2b needs >= 44/80. With quote-only reading (archived: 52/55 correct when the cue is the selected "
                      "quote, 1/25 otherwise), 26 selected cues bound the selected path at ~25; the remaining 19 would have "
                      "to come from the E2 fallback on 52 empty selections, i.e. a 37% fallback hit rate. P2a's gate (46) "
                      "exists so this is not attempted."),
        "interpretation": [
            "Retrieval is no longer the bottleneck: HyDE + keywords abduction put the cue in the window 73/80 (> P0 ceiling 71 "
            "with archived DeepSeek queries).",
            "The bottleneck moved to selection: gpt-4o returns [] for most windows that contain the cue. The verbatim contract "
            "is deliberately fail-closed ('If the link requires a missing premise, return []'; 'Shared topics alone are weak "
            "evidence'), and gpt-4o at temperature 0 without a reasoning phase applies it far more conservatively than "
            "DeepSeek with thinking=low did.",
            "Not attempted (would be post hoc on heldout-80 after seeing the gate): loosening the contract, adding a reasoning "
            "field, or switching the controller to DeepSeek. Any of these needs a new pre-registered dev/test split."],
        "examples_empty_with_cue": [{"cid": r["cid"], "cue_positions": r["cue_positions"][:3], "raw": r["raw"][:160]}
                                    for r in empty if r["cue_in_window"]][:8],
        "examples_wrong_quote": [{"cid": r["cid"], "raw": r["raw"][:200]} for r in wrong][:5],
        "ledger_total_usd": round(L.ledger_total(), 4),
    }
    (L.DATA / "p2a_diagnostic.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if not k.startswith("examples")}, indent=1))


if __name__ == "__main__":
    main()
