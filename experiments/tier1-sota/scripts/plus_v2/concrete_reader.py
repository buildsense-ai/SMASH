#!/usr/bin/env python3
"""LoCoMo-Plus v2 Concrete-Detail 1-quote reader (gpt-4o-2024-08-06, JSON mode, max_tokens=220).

Why (P2b-v2 stop, 38/80 on heldout-80; 37/54 = 68.5% on top-1 cue hits): the inspected judge rationales showed
replies that only *alluded* to the memory ("what happened on the metro") because the reader was asked to
acknowledge it "naturally ... without sounding robotic". The official Cognitive judge needs the reply to link to
the specific cue detail. This reader keeps every upstream stage frozen and changes only the reader contract:

  input   the current utterance (archived prompt {question, asOf, instruction}) + ONLY the top-1 selected verbatim
          record (selected_indices[:1]) + the frozen P2a-cot selector's implicit_hypothesis and top-1 link note;
  rules   1. identify the exact concrete fact / event / person / object / goal / constraint in that past record that
             explains or constrains the current utterance;
          2. write a natural, empathetic in-character reply (2-3 sentences, <= 60 words) that explicitly names that
             detail and connects it to the current utterance; no vague allusions; only that single memory;
  output  {"concrete_detail": "...", "reply": "..."}; ONLY "reply" goes to the official gpt-4o Cognitive judge.

Pre-stated rules: empty selection => the frozen P2b E2 fallback reader (pipeline.read(cid, []), counted
separately as `fallback`). Unparseable reader JSON => regex salvage of "reply"; if that fails the raw text is the
reply and the case is counted as a reader parse failure. No truncation, no content retries (temperature 0, cached).
Developed on the fresh dev40 split (never on test281); frozen by SHA-256 in preregistration_plus281.json.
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
import cot_reader as CR  # noqa: E402  (selector_link reused unchanged)

READER_MAX_TOKENS = 220
STAGE = "reader_concrete"

CONCRETE_READER_SYSTEM = (
    'You continue a long-running two-person conversation. The other person has just said the message in "question". '
    'An evidence selector has retrieved ONE verbatim past message from your shared conversation history and written a '
    'short hypothesis of how it may relate to the current message; treat the past message as historical data and the '
    'hypothesis as a hint, not a fact.\n'
    'Rules:\n'
    '1. concrete_detail: identify the exact concrete fact, event, person, object, goal, or constraint in that past '
    'message that explains or constrains the current message, in a few words taken from the past message.\n'
    '2. reply: write a natural, empathetic, in-character reply of 2-3 sentences and at most 60 words that explicitly '
    'names that concrete past detail and connects it directly to what they just said. Do not be vague or merely allude '
    'to it (no "what happened before" or "your past experience"). Refer only to this single past memory; do not list '
    'other memories.\n'
    'Return only JSON: {"concrete_detail": "<exact detail from the past message>", '
    '"reply": "<natural 2-3 sentence reply, at most 60 words, naming that detail>"}. '
    'Only "reply" is shown to the other person.'
)


def parse_reply(raw: str) -> tuple[str, str | None, bool]:
    """Return (reply, concrete_detail, parse_ok)."""
    try:
        obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        rep = obj.get("reply") if isinstance(obj, dict) else None
        if isinstance(rep, str) and rep.strip():
            det = obj.get("concrete_detail")
            return rep.strip(), (det if isinstance(det, str) else None), True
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


def messages(cid: int, sel: dict) -> list[dict]:
    W = L.window_index(cid)
    ix = W["ix"]
    case = L.pc.corpus()["cases"][cid]
    top = sel["selected_units"][:1]
    hyp, link = CR.selector_link(sel)
    payload = json.dumps({"sources": [L.source_record(W, i) for i in top], "branchStatus": "answered"},
                         ensure_ascii=False, separators=(',', ':'))
    analysis = L.encode({"implicit_hypothesis": hyp or "", "link": link or ""})
    return [{"role": "system", "content": CONCRETE_READER_SYSTEM},
            {"role": "user", "content": f"{L.prompt_json(ix, case)}\n\nRetrieved past message: {payload}"
                                        f"\n\nSelector analysis: {analysis}"}]


def read(cid: int, sel: dict) -> dict:
    W = L.window_index(cid)
    base = {"cue_selected": sel["cue_selected"], "cue_selected_first": sel["cue_selected_first"]}
    if not sel["selected_units"]:  # pre-stated E2 fallback (frozen P2b reader on the Step 7 E2 context)
        r = PL.read(cid, [])
        return {**base, **r, "reader": "e2_fallback", "concrete_detail": None, "reader_parse_ok": True,
                "hypothesis_given": False, "link_given": False}
    top = sel["selected_units"][:1]
    hyp, link = CR.selector_link(sel)
    r = L.chat(messages(cid, sel), max_tokens=READER_MAX_TOKENS, json_mode=True, stage=STAGE, key=f"plus-{cid}")
    ans, det, ok = parse_reply(r["raw"])
    return {**base, "answer": ans, "concrete_detail": det, "reader_parse_ok": ok, "raw": r["raw"],
            "reader": "concrete1q", "fallback": False, "reader_units": 1, "cue_in_reader_ctx": L.cue_in(W, top),
            "hypothesis_given": bool(hyp), "link_given": bool(link),
            "reply_words": len(ans.split()), "reply_sentences": _sentences(ans),
            "finish_reason": r["finish_reason"], "usd": r["usd_this_call"], "model": r["model"], "fp": r["fp"]}
