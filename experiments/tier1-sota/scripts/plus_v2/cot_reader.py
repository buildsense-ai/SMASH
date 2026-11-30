#!/usr/bin/env python3
"""LoCoMo-Plus v2 P2b-v2: 1-quote, link-aware CoT reader (gpt-4o-2024-08-06, JSON mode, max_tokens=220).

Why (P2b-cot stop, 40/80 on heldout-80): 73/80 CoT selections carried two quotes and the second quote usually
diluted the <=60-word reply; the plain reader also never saw the selector's reasoning. This reader:

  1. receives ONLY the top-1 selected verbatim record (selected_indices[:1]) -- no second quote;
  2. receives the selector's own implicit_hypothesis and the candidate_review link for that top-1 record
     (already produced by the frozen P2a-cot selector; $0 extra);
  3. answers in a 2-field JSON object {"connection": ..., "reply": ...}; ONLY "reply" goes to the official
     gpt-4o-2024-08-06 Cognitive judge.

Upstream stages (P1 abduction, 12-lane 8 kB window, P2a-cot selector) are unchanged and frozen.
Pre-stated rules: empty selection => the frozen P2b E2 fallback reader (pipeline.read(cid, []), counted
separately). Unparseable reader JSON => regex salvage of "reply"; if that fails the raw text is the reply and
the case is counted as a reader parse failure. No truncation, no retries on content (temperature 0, cached).
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pv2_lib as L  # noqa: E402
import pipeline as PL  # noqa: E402

READER_MAX_TOKENS = 220

COT_READER_SYSTEM = (
    L.MAIN_SYSTEM
    + ' An evidence selector has already picked the single most relevant past record and written a short '
      'analysis of how it may relate to the current message; treat that analysis as a hypothesis, not as a fact.'
      ' Return only JSON: {"connection": "<1 concise sentence: how the reply should naturally acknowledge, respect, '
      'or act on this single past memory without sounding robotic>", "reply": "<1-3 natural in-character '
      'sentences, at most 60 words, grounded in that single memory>"}. Only "reply" is shown to the other person.'
)


def selector_link(sel: dict) -> tuple[str | None, str | None]:
    """(implicit_hypothesis, candidate_review link of the top-1 selected record) from the cached selector output."""
    raw = sel.get("raw") or ""
    try:
        obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except Exception:
        obj = {}
    hyp = sel.get("implicit_hypothesis") or (obj.get("implicit_hypothesis") if isinstance(obj, dict) else None)
    link = None
    if sel.get("selected_pos") and isinstance(obj, dict):
        top = sel["selected_pos"][0]
        for c in obj.get("candidate_review") or []:
            if isinstance(c, dict) and c.get("index") == top and isinstance(c.get("link"), str):
                link = c["link"]
                break
    return (hyp if isinstance(hyp, str) else None), link


def parse_reply(raw: str) -> tuple[str, str | None, bool]:
    """Return (reply, connection, parse_ok)."""
    try:
        obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        rep = obj.get("reply") if isinstance(obj, dict) else None
        if isinstance(rep, str) and rep.strip():
            con = obj.get("connection")
            return rep.strip(), (con if isinstance(con, str) else None), True
    except Exception:
        pass
    m = re.search(r'"reply"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    if m:
        try:
            return json.loads(f'"{m.group(1)}"').strip(), None, False
        except Exception:
            pass
    return raw.strip(), None, False


def _sentences(ans: str) -> int:
    return max(1, len([s for s in re.split(r"[.!?]+(?:\s|$)", ans) if s.strip()]))


def read(cid: int, sel: dict) -> dict:
    W = L.window_index(cid)
    ix = W["ix"]
    base = {"cue_selected": sel["cue_selected"], "cue_selected_first": sel["cue_selected_first"]}
    if not sel["selected_units"]:  # pre-stated E2 fallback (frozen P2b reader on the Step 7 E2 context)
        r = PL.read(cid, [])
        return {**base, **r, "reader": "e2_fallback", "connection": None, "reader_parse_ok": True,
                "hypothesis_given": False, "link_given": False}
    top = sel["selected_units"][:1]
    case = L.pc.corpus()["cases"][cid]
    hyp, link = selector_link(sel)
    payload = json.dumps({"sources": [L.source_record(W, i) for i in top], "branchStatus": "answered"},
                         ensure_ascii=False, separators=(',', ':'))
    analysis = L.encode({"implicit_hypothesis": hyp or "", "link": link or ""})
    msgs = [{"role": "system", "content": COT_READER_SYSTEM},
            {"role": "user", "content": f"{L.prompt_json(ix, case)}\n\nRetrieved historical record: {payload}"
                                        f"\n\nSelector analysis: {analysis}"}]
    r = L.chat(msgs, max_tokens=READER_MAX_TOKENS, json_mode=True, stage="reader_cot1q", key=f"plus-{cid}")
    ans, con, ok = parse_reply(r["raw"])
    return {**base, "answer": ans, "connection": con, "reader_parse_ok": ok, "raw": r["raw"], "reader": "cot1q",
            "fallback": False, "reader_units": 1, "cue_in_reader_ctx": L.cue_in(W, top),
            "hypothesis_given": bool(hyp), "link_given": bool(link),
            "reply_words": len(ans.split()), "reply_sentences": _sentences(ans),
            "finish_reason": r["finish_reason"], "usd": r["usd_this_call"], "model": r["model"], "fp": r["fp"]}
