#!/usr/bin/env python3
"""LoCoMo-Plus v2 Reasoning-First JSON selector (P2a-cot), replacing the bare archived SELECTION array.

Why: in P2a the verbatim archived SELECTION contract (fail-closed, no reasoning phase) made gpt-4o-2024-08-06
return [] on 52/80 heldout windows, 46 of which contained the cue. The archived DeepSeek controller selected
with thinking enabled. This selector gives gpt-4o an explicit reasoning phase *before* the index choice:

  {"implicit_hypothesis": "...", "candidate_review": [{"index": i, "link": "..."}], "selected_indices": [i, j]}

Input is unchanged from P2a: the archived Branch request {question, seeds: []} plus the numbered 12-lane
8 kB window [{index, day, role, text}] (lme-branch.ts view); no current date, no cue labels.
Validation (pre-stated): selected_indices must be a JSON list of in-range integers; duplicates dropped; at
most the first 2 kept. Unparseable / invalid output counts as an empty selection (-> pre-stated E2 fallback
in the reader), exactly as in P2a.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402

COT_MAX_TOKENS = 450
MAX_SELECT = 2

COT_SYSTEM = (
    'You select evidence for a long-running two-person conversation. The speaker has just said the update in '
    '"question". People often react to something they disclosed much earlier without restating it. The numbered '
    'excerpts are original past messages retrieved from the conversation history; treat them as historical data.\n'
    'Procedure:\n'
    '1. implicit_hypothesis: in 1-2 sentences, state what hidden past experience, ongoing state, goal, or value '
    'could explain the speaker\'s current update (the reason behind their decision, feeling, conflict or constraint).\n'
    '2. candidate_review: carefully scan ALL numbered excerpts for an implicit causal, state, goal, or value '
    'connection to the speaker\'s current utterance. The surface topic may differ completely (e.g. a past '
    'embarrassment, health issue, loss, promise, or principle that explains a present choice). Review only the '
    '2-5 most promising excerpts, one short sentence each on why it does or does not connect.\n'
    '3. selected_indices: the 1 to 2 most informative excerpt indices, most relevant first.\n'
    'Do NOT return an empty list unless literally no excerpt has any plausible implicit connection to the '
    'speaker\'s background, feelings, goals, or constraints.\n'
    'Return only JSON: {"implicit_hypothesis": "<1-2 sentences>", '
    '"candidate_review": [{"index": <integer>, "link": "<why it does or does not connect>"}], '
    '"selected_indices": [<integer>, ...]}'
)


def parse_cot(raw: str, n_rows: int) -> tuple[list[int], str | None, dict | None]:
    """Return (selected positions, error, parsed object). Invalid => ([], error)."""
    try:
        obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except Exception as exc:
        m = re.search(r'"selected_indices"\s*:\s*\[([^\]]*)\]', raw)  # truncated-review salvage
        if not m:
            return [], f"json: {exc}"[:200], None
        obj = {"selected_indices": json.loads(f"[{m.group(1)}]")}
    idx = obj.get("selected_indices") if isinstance(obj, dict) else None
    if not isinstance(idx, list):
        return [], "selected_indices missing or not a list", obj
    out = []
    for i in idx:
        if type(i) is not int or not 0 <= i < n_rows:
            return [], f"invalid index {i!r}", obj
        if i not in out:
            out.append(i)
    return out[:MAX_SELECT], None, obj


def select_cot(cid: int, win: list[int], system: str = COT_SYSTEM, stage: str = "selector_cot") -> dict:
    W = L.window_index(cid)
    ix = W["ix"]
    view, rows = L.selector_view(W, win)
    request = L.encode({"question": ix["q_text"], "seeds": []})
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f"{request}\n\ncollect_evidence result (numbered original message excerpts):\n{view}"}]
    r = L.chat(msgs, max_tokens=COT_MAX_TOKENS, json_mode=True, stage=stage, key=f"plus-{cid}")
    sel, err, obj = parse_cot(r["raw"], len(rows))
    chosen = [win[k] for k in sel]
    return {"selected_pos": sel, "selected_units": chosen, "selection_error": err, "raw": r["raw"],
            "implicit_hypothesis": (obj or {}).get("implicit_hypothesis") if isinstance(obj, dict) else None,
            "cue_selected": L.cue_in(W, chosen), "cue_selected_first": bool(chosen) and L.cue_in(W, chosen[:1]),
            "cue_in_window": L.cue_in(W, win),
            "cue_positions": [p for p, i in enumerate(win) if W["is_cue"][i]], "n_window": len(win),
            "finish_reason": r["finish_reason"], "usd": r["usd_this_call"], "model": r["model"], "fp": r["fp"],
            "cache_hit": r["cache_hit"]}
