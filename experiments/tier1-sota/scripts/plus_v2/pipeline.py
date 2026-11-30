#!/usr/bin/env python3
"""LoCoMo-Plus v2 faithful 12-lane HyDE pipeline (frozen after P2b; hashed in the P3 pre-registration).

  1. abduction  gpt-4o-2024-08-06 JSON: 6 hypotheses {kind, keywords, past_message}   (p1_abduction.abduce)
  2. window     12 lanes: FTS5 BM25(keywords) + 3-small dense(past_message), archived evidence_window()
  3. selector   gpt-4o-2024-08-06 with the verbatim archived SELECTION contract; input = the archived Branch
                request {question, seeds: []} + the numbered window [{index, day, role, text}]; NO current date.
                Output validated by the archived selections(); invalid output counts as an empty selection.
  4. reader     gpt-4o-2024-08-06 clean main reader (archived branch-only main system prompt + length contract
                <= 3 sentences, <= 60 words, <= 1 memory), input = archived prompt {question, asOf, instruction}
                + "Retrieved historical records: {sources, branchStatus}" with ONLY the selected record(s).
                Pre-stated fallback when the selection is empty: the same reader on the Step 7 E2 8 kB context
                (query + one gpt-4o-2024-08-06 expansion call, RRF, +/-1 packing), counted separately.
  5. judge      gpt-4o-2024-08-06 with the exact upstream PROMPT_TEMPLATES['Cognitive'].
No content retries: a cached temperature-0 call is never re-issued; only HTTP 429/network errors are refilled.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402
import p1_abduction as P1  # noqa: E402

SELECTOR_MAX_TOKENS = 300
# Output-schema line added after a P2a smoke test (case 41) in which gpt-4o keyed the quote as "text";
# the archived Pi tool schema supplied this key implicitly. Interface fix only; SELECTION stays verbatim.
SELECTOR_FORMAT = 'Output format: [{"index": <integer>, "quote": "<short verbatim excerpt of that record>"}] or [].'
READER_MAX_TOKENS = 160


def window(cid: int, abd: dict, vec: dict) -> list[int]:
    w = P1.windows_for(cid, abd, vec)
    return w["split"]


def select(cid: int, win: list[int]) -> dict:
    W = L.window_index(cid)
    ix = W["ix"]
    view, rows = L.selector_view(W, win)
    request = L.encode({"question": ix["q_text"], "seeds": []})
    msgs = [{"role": "system", "content": L.SELECTION},
            {"role": "user", "content": f"{request}\n\ncollect_evidence result (numbered original message excerpts):\n{view}"
                                        f"\n\n{SELECTOR_FORMAT}"}]
    r = L.chat(msgs, max_tokens=SELECTOR_MAX_TOKENS, json_mode=False, stage="selector", key=f"plus-{cid}")
    try:
        sel = L.selections(r["raw"], rows)
        err = None
    except Exception as exc:  # invalid selection => empty (pre-stated)
        sel, err = [], str(exc)[:200]
    chosen = [win[k] for k in sel]
    return {"selected_pos": sel, "selected_units": chosen, "selection_error": err, "raw": r["raw"],
            "cue_selected": L.cue_in(W, chosen), "cue_in_window": L.cue_in(W, win),
            "cue_positions": [p for p, i in enumerate(win) if W["is_cue"][i]], "n_window": len(win),
            "usd": r["usd_this_call"], "model": r["model"], "fp": r["fp"]}


def e2_fallback_context(cid: int) -> tuple[list[int], dict]:
    ix = L.pc.case_index(cid)
    r = L.chat([{"role": "system", "content": L.pc.EXPAND_SYSTEM}, {"role": "user", "content": ix["q_text"]}],
               max_tokens=160, json_mode=False, stage="fallback_expand", key=f"plus-{cid}")
    exp = L.pc.parse_expansion(r["raw"])
    qs = [ix["q_text"]] + exp
    qv = L.embed(qs, stage="fallback_expand_embed")
    rrf = L.pc.rrf_scores(ix, qs, qv, [1.0] + [0.75] * len(exp))
    sel = L.pc.e2_select(ix, np.argsort(-rrf)[:600].tolist(), L.pc.BUDGET)
    return sel, {"expansions": exp, "usd": r["usd_this_call"]}


def read(cid: int, selected_units: list[int]) -> dict:
    W = L.window_index(cid)
    ix = W["ix"]
    case = L.pc.corpus()["cases"][cid]
    fallback = not selected_units
    meta = {}
    if fallback:
        units, meta = e2_fallback_context(cid)
        units = sorted(units, key=lambda i: ix["units"][i]["chron"])
    else:
        units = selected_units
    sources = [L.source_record(W, i) for i in units]
    payload = json.dumps({"sources": sources, "branchStatus": "answered"}, ensure_ascii=False, separators=(',', ':'))
    msgs = [{"role": "system", "content": L.READER_SYSTEM},
            {"role": "user", "content": f"{L.prompt_json(ix, case)}\n\nRetrieved historical records: {payload}"}]
    r = L.chat(msgs, max_tokens=READER_MAX_TOKENS, json_mode=False, stage="reader_fallback" if fallback else "reader",
               key=f"plus-{cid}")
    ans = r["raw"].strip()
    return {"answer": ans, "fallback": fallback, "reader_units": len(units), "cue_in_reader_ctx": L.cue_in(W, units),
            "reply_words": len(ans.split()), "reply_sentences": max(1, len([s for s in __import__("re").split(r"[.!?]+(?:\s|$)", ans) if s.strip()])),
            "finish_reason": r["finish_reason"], "usd": r["usd_this_call"] + meta.get("usd", 0.0), "model": r["model"],
            "fp": r["fp"], "fallback_expansions": meta.get("expansions")}
