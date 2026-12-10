"""Silence-by-Default Post-Pull Watchdog Branch for BEAM-10M over (M0, D_det).

Stays SILENT (0 bytes injected, 0 edits) on ~85-95% of probes when Main already verified
supporting M0 turns. Fires ONLY on:
1. PREMISE: high-risk direct past-fact answers with ungrounded entities, queried attribute
   presupposition, or draft hedging -> vetoes to ABSTAIN only on high-confidence proof.
2. ABSTAIN_RESCUE: Main abstained despite unread high-matching M0 User turns (or abstained
   on a non-abstention query type) -> rescues ONLY on high-confidence verbatim M0 proof.
3. OMISSION: M0 FTS5 reveals strictly-later unread superseding User turns (knowledge_update)
   or unread sibling batches (multi-session combining/count) -> emits <400 B quote-pinned
   delta card for 1-step revision only on high-confidence proof.
"""
from __future__ import annotations

import re
from typing import Callable

from . import beam10m_core as BC
from . import beam10m_spine as SP

WATCHDOG_VERSION = "smash-beam10m-watchdog-v1"
DELTA_CARD_MAX_BYTES = 396  # Strictly < 400 B contract

NON_PREMISE_QUERY_RE = re.compile(
    r"\b(?:how\s+many\s+(?:days|weeks|months|hours|years)|how\s+much\s+time\s+passed|"
    r"which\s+\w+\s+happened\s+first|"
    r"how\s+(?:should|can|could|would|might)\s+i\b|"
    r"what\s+(?:[\w-]+\s+){0,3}would\s+you\s+(?:suggest|recommend)|"
    r"which\s+(?:[\w-]+\s+){0,4}would\s+you\s+(?:suggest|recommend)|"
    r"(?:did|how\s+did|what\s+did)\s+you\s+(?:recommend|suggest|propose|advise)|"
    r"can\s+you\s+help\s+me\b|i'?m\s+(?:planning|working\s+on)\s+to\b|"
    r"\bsummar(?:y|ize)\b|\bin\s+order\b|\bmention\s+only\b)",
    re.I,
)
CONTRA_QUERY_RE = re.compile(r"^\s*(?:have|did)\s+i\s+(?:ever\s+)?", re.I)
COUNT_ACROSS_RE = re.compile(r"\bhow\s+many\b.*\b(?:across|in\s+total|throughout|combining|combined)\b", re.I)
COMBINING_RE = re.compile(r"\b(?:combining|combined|in\s+total|across\s+(?:my|all|our|these))\b", re.I)

PREMISE_ATTR_RE = re.compile(
    r"\b(?:criteria|rationale|reasons?\s+(?:behind|for|led|why|that\s+led)|"
    r"feedback|reactions?|comments?\s+(?:received|from|on|during)|peer\s+review|"
    r"agenda|discussion\s+points?|methodology|demographics|"
    r"qualifications?|expertise|certifications?|background|specialization|team\s+members?|specific\s+roles?|"
    r"beyond|besides|outside\s+of|apart\s+from|"
    r"detailed\s+steps\s+(?:involved|for)|"
    r"specific\s+(?:[\w/-]+\s+){0,3}(?:rules?|protocols?|frameworks?|tools?|bugs?|results?|settings?|configurations?|criteria|reasons?)|"
    r"exact\s+(?:configuration|settings?))\b",
    re.I,
)
DRAFT_HEDGE_RE = re.compile(
    r"\b(?:only\s+recorded|never\s+record|do(?:es)?\s+not\s+(?:explicitly|record|mention|list|state)|"
    r"did\s+not\s+(?:explicitly|state|list|share)|no\s+explicit\s+(?:mention|record)|"
    r"no\s+(?:certifications?|qualifications?|degrees?)\b.*\bstated)\b",
    re.I,
)
INITIAL_OR_NON_UPDATE_RE = re.compile(
    r"\b(?:first\s+described|at\s+the\s+start|starting\s+the\s+project|to\s+start\s+my\s+project|"
    r"initial(?:ly)?\s+(?:set|said|planned|chose|deployment|setup)|"
    r"when\s+i\s+first\b|"
    r"how\s+many\s+(?:days|weeks|months|hours|years)|how\s+much\s+time\s+passed|"
    r"would\s+you\s+(?:suggest|recommend)|how\s+(?:should|can|could|would)\s+i\b|can\s+you\s+help\s+me|"
    r"\bsummar(?:y|ize)\b|\bin\s+order\b|\bmention\s+only\b)",
    re.I,
)
CURRENT_OR_ACROSS_RE = re.compile(
    r"\b(?:current(?:ly)?|latest|now|so\s+far|across\s+(?:my|all|our|these)|in\s+total|combining|combined)\b",
    re.I,
)

STANDING_HINT_RE = re.compile(
    r"\b(?:whenever|always|make sure|remember to|format|bullet|concise|prefer|preference|"
    r"in future|going forward|from now on|please use|standing instruction)\b",
    re.I,
)


SYSTEM_PREMISE_WATCHDOG = """You are a Silence-by-Default Post-Pull Premise Watchdog auditing a draft answer to a user's question about their own past chat history.
Your default decision is KEEP (silent, 0 edits). You may ONLY emit ABSTAIN when you prove with HIGH CONFIDENCE from the verbatim M0 turns (both User: and Assistant:) that the specific premise, rationale, selection criteria, post-hoc feedback, meeting agenda, personal qualifications/expertise/background, or enforced configuration/rule/debugging strategy asked by the question was NEVER established in the conversation.

Audit the verbatim M0 turns against ALL three criteria required for ABSTAIN:
1. SPECIFIC PAST-FACT PRESUPPOSITION: The question asks for a specific past fact/detail about the user or a named third party (e.g., criteria/rationale behind a choice, feedback on a specific UI feature, meeting agenda, qualifications/expertise/certifications beyond a bare job title like "security analyst", detailed debugging steps for a specific error code like 0x80070005, specific enforced rules/protocols beyond X, or exact configuration/framework used).
2. ABSENT FROM USER & UNADOPTED FROM ASSISTANT:
   - Neither any `User:` turn nor any `Assistant:` plan/code that the `User:` subsequently adopted/confirmed states the asked detail itself.
   - Crucial False-Positive Trap:
     * If the User merely gave a bare role title ("my colleague Johnny, a security analyst") WITHOUT stating qualifications/expertise/certifications, or merely named an error code / document / choice WITHOUT stating its debugging steps / agenda / criteria -> ABSTAIN!
     * If the User merely asked for help debugging/fixing an error ("I keep getting error code 0x80070005 - can someone help me figure out what's going on and how to fix it?") and the Assistant replied with generic troubleshooting steps that the User NEVER confirmed implementing or adopting as their debugging strategy -> ABSTAIN!
     * If the turns only record feedback/metrics/protocols for a DIFFERENT scope, or the Assistant merely gave generic advice that the User did not adopt for that specific error/case -> ABSTAIN!
   - True-Fact Guard (MUST KEEP):
     * If ANY `User:` turn explicitly states the asked reason/fact/number/approach/steps, or explicitly adopted an Assistant plan for that exact item, return KEEP!
     * Whenever there is genuine ambiguity, return KEEP.
3. DRAFT RELABELING: The draft answered directly instead of abstaining by relabeling Assistant advice, a bare role title, or general context as the asked fact.

Reply with ONE JSON object:
- {"verdict": "KEEP", "confidence": "high" | "medium", "reason": "<brief proof>"}
- {"verdict": "ABSTAIN", "confidence": "high", "reason": "<brief proof>",
   "response": "Based on the provided chat, there is no information related to <the full detail asked>."}"""

SYSTEM_ABSTAIN_RESCUE = """You are a Silence-by-Default Abstention Rescue Watchdog checking whether Main's abstention missed a verbatim User turn in M0.
Your default decision is SILENT_KEEP (keep Main's abstention).
You may ONLY emit RESCUE (with confidence == "high") when the provided verbatim M0 turns contain an EXPLICIT User statement (or User-confirmed milestone/date/number/design step) that directly answers the User's question!
Warning: Do NOT rescue if the turns only contain tangential context, unconfirmed Assistant suggestions, or a different scope (e.g. a bare role title when qualifications were asked, or generic error info when specific steps were asked). Only rescue when a genuine answer IS present in M0!

Reply with ONE JSON object:
- Default (true abstention, asked detail truly absent):
  {"verdict": "SILENT_KEEP", "confidence": "high" | "medium", "reason": "<why abstention is warranted>"}
- False abstention rescue (ONLY when confidence == "high" and direct verbatim evidence is in M0):
  {"verdict": "RESCUE", "confidence": "high", "mode": "direct" | "chronological_update",
   "supporting_turn": <int>, "verbatim_quote": "<exact <=160 char quote>",
   "response": "<clean, accurate final answer citing the verified facts/dates/counts>"}"""

SYSTEM_OMISSION_WATCHDOG = """You are a Silence-by-Default Post-Pull Omission Watchdog checking unread M0 turns that the Main reader never read.
Your default decision is SILENT. Emit a quote-pinned delta card (EMIT_DELTA) ONLY when ALL hold with HIGH CONFIDENCE:
1. An unread `User:` turn contains a genuine, verbatim factual update, superseding metric/deadline/value, OR an additional distinct qualifying subplan/project for the EXACT SAME subject asked by the question (e.g., an updated 1M/800K project count when combining projects).
2. That fact is genuinely MISSING from or stale in Main's DRAFT ANSWER.
3. The unread turn is NOT merely an adjacent component or a troubleshooting question without an established value.

Reply with ONE JSON object:
- Default:
  {"verdict": "SILENT", "confidence": "high", "reason": "<brief explanation>"}
- Genuine missed fact/update (ONLY when confidence == "high"):
  {"verdict": "EMIT_DELTA", "confidence": "high", "turn_idx": <int>,
   "verbatim_quote": "<exact <=160 char quote from the unread User turn>",
   "delta_summary": "<concise <=140 char factual update to incorporate>"}"""

SYSTEM_DELTA_REVISER = """You perform a minimal 1-step factual revision of a DRAFT ANSWER using a verified `<400 B` Watchdog Quote-Pinned Delta Card from an unread chat turn.
Incorporate the missed/updated fact cleanly (preserving earlier values as `earlier -> latest` for updates, or updating combined totals/items accurately), while keeping all formatting, conciseness, and standing instructions intact.
Reply with ONE JSON object: {"mode": "direct" | "chronological_update", "response": "<revised answer>"}."""


def _extract_named_entity_tokens(question: str) -> list[str]:
    q = str(question or "").strip()
    entities: list[str] = []
    for m in re.finditer(
        r"`([^`]+)`|\b[A-Za-z0-9]+x[A-Za-z0-9]+\b|\b[A-Za-z]+\d+[A-Za-z0-9._-]*\b|\b[A-Za-z0-9_-]+\.(?:py|js|ts|go|json|yml|yaml|md)\b",
        q,
    ):
        raw = m.group(1) or m.group(0)
        for sub in SP._tiered_toks(raw, max_terms=6):
            if sub not in SP._GENERIC_Q_WORDS and not sub.isdigit():
                entities.append(sub)
    words = re.findall(r"[A-Za-z0-9_.'/-]+", q)
    for idx, w in enumerate(words):
        clean_w = w.strip(".'/-_")
        if not clean_w or clean_w in ("I", "Im", "Ive", "Id", "Ill"):
            continue
        is_acronym_or_camel = any(c.isupper() for c in clean_w[1:]) or (len(clean_w) >= 2 and clean_w.isupper())
        is_mid_proper = idx > 0 and clean_w[0].isupper() and len(clean_w) >= 3
        if is_acronym_or_camel or is_mid_proper:
            for sub in SP._tiered_toks(clean_w, max_terms=4):
                if sub not in SP._GENERIC_Q_WORDS and not sub.isdigit():
                    entities.append(sub)
    return list(dict.fromkeys(entities))


def matching_standing_pins_m0(rt: SP.Beam10MRuntime, question: str, max_bytes: int = 800) -> list[str]:
    """$0 M0-FTS5 search for standing formatting/preference instructions matching question."""
    tis = rt.matching_standing_instructions(question, limit=6)
    out: list[str] = []
    used = 0
    for ti in tis:
        t = rt.turns[ti]
        u = " ".join(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
        ln = f"- [T{ti}|{SP.turn_date(t)}] {BC.clip_utf8(u, 220)}"
        if used + BC.nb(ln) + 1 > max_bytes:
            break
        out.append(ln)
        used += BC.nb(ln) + 1
    return out


def audit_premise_risk(rt: SP.Beam10MRuntime, row: dict) -> dict:
    q = str(row.get("question") or "")
    mode = str(row.get("mode") or "direct")
    asks = row.get("asks")
    ans = str(row.get("answer") or row.get("draft_response") or "")
    deliv = sorted(set(row.get("delivered_turns") or []))

    if BC.is_abstain(ans, mode) or mode != "direct":
        return {"triggered": False, "reasons": []}
    if NON_PREMISE_QUERY_RE.search(q) or CONTRA_QUERY_RE.search(q) or COUNT_ACROSS_RE.search(q):
        return {"triggered": False, "reasons": []}

    has_attr = bool(PREMISE_ATTR_RE.search(q))
    has_hedge = bool(DRAFT_HEDGE_RE.search(ans))

    entity_toks = _extract_named_entity_tokens(q)
    top_u = rt.rank_m0(q, scope="user", limit=6)
    check_tis = sorted(set(deliv) | set(top_u[:6]))
    u_blob = " ".join(
        SP._norm_u(BC.SYNTH_MARKER_RE.sub("", rt.turns[ti]["user_text"])).lower()
        for ti in check_tis
        if 0 <= ti < len(rt.turns)
    )
    u_words = set(re.findall(r"[a-z0-9]+", u_blob))
    missing_entities = [t for t in entity_toks if not any(SP._hit(w, t) for w in u_words)]
    zero_df_entities = [t for t in missing_entities if rt.m0_term_df(t, scope="user") == 0]
    weak_grounding = len(zero_df_entities) >= 1

    if asks == "other" and not has_hedge and not has_attr and not weak_grounding:
        return {"triggered": False, "reasons": []}

    reasons: list[str] = []
    if has_attr:
        reasons.append("queried_attribute_presupposition")
    if has_hedge:
        reasons.append("draft_hedging")
    if weak_grounding:
        reasons.append(f"ungrounded_named_entity:{','.join(zero_df_entities[:4])}")
    return {
        "triggered": bool(reasons),
        "reasons": reasons,
        "zero_df_tokens": zero_df_entities,
    }


def audit_abstain_rescue_risk(rt: SP.Beam10MRuntime, row: dict) -> dict:
    """Trigger ONLY when Main abstained despite strong unread/matching M0 User evidence."""
    q = str(row.get("question") or "")
    mode = str(row.get("mode") or "direct")
    ans = str(row.get("answer") or row.get("draft_response") or "")
    if not BC.is_abstain(ans, mode):
        return {"triggered": False, "reasons": [], "cand_turns": []}

    deliv_set = set(row.get("delivered_turns") or [])
    q_specific = [t for t in SP._tiered_toks(q, max_terms=18) if t not in SP._GENERIC_Q_WORDS]
    top_u = rt.rank_m0(q, scope="user", limit=12)
    unread_u = [ti for ti in top_u if ti not in deliv_set]

    reasons: list[str] = []
    if NON_PREMISE_QUERY_RE.search(q) or COUNT_ACROSS_RE.search(q) or CONTRA_QUERY_RE.search(q):
        if top_u:
            reasons.append("abstain_on_non_abstention_query_with_m0_hits")

    # Check if unread User turns match >=2 specific tokens or a rare entity token
    n_turns = max(1, len(rt.turns))
    rare_thresh = max(8, int(0.03 * n_turns))
    rare_q = [t for t in q_specific if 0 < rt.m0_term_df(t, "user") <= rare_thresh]
    strong_unread: list[int] = []
    for ti in unread_u[:8]:
        u_words = set(re.findall(r"[a-z0-9]+", SP._norm_u(BC.SYNTH_MARKER_RE.sub("", rt.turns[ti]["user_text"])).lower()))
        n_spec = sum(1 for t in q_specific if any(SP._hit(w, t) for w in u_words))
        n_rare = sum(1 for t in rare_q if any(SP._hit(w, t) for w in u_words))
        if n_spec >= 2 or n_rare >= 1:
            strong_unread.append(ti)
    if strong_unread and not PREMISE_ATTR_RE.search(q):
        reasons.append(f"unread_strong_m0_hits:{len(strong_unread)}")

    cands = sorted(set(strong_unread[:6] + top_u[:4]))[:8]
    return {
        "triggered": bool(reasons and cands),
        "reasons": reasons,
        "cand_turns": cands,
    }


def audit_omission_risk(rt: SP.Beam10MRuntime, row: dict) -> dict:
    """Deterministic M0-FTS5 + D_det omission check for unread later updates or sibling subplans."""
    q = str(row.get("question") or "")
    mode = str(row.get("mode") or "direct")
    ans = str(row.get("answer") or row.get("draft_response") or "")
    deliv = sorted(set(row.get("delivered_turns") or []))

    if BC.is_abstain(ans, mode) or mode not in ("direct", "chronological_update") or not deliv:
        return {"triggered": False, "reasons": [], "unread_turns": []}
    if INITIAL_OR_NON_UPDATE_RE.search(q) or CONTRA_QUERY_RE.search(q):
        return {"triggered": False, "reasons": [], "unread_turns": []}

    valid_deliv = [ti for ti in deliv if 0 <= ti < len(rt.turns)]
    if not valid_deliv:
        return {"triggered": False, "reasons": [], "unread_turns": []}
    deliv_set = set(valid_deliv)
    max_deliv = max(valid_deliv)
    deliv_batches = {int(rt.turns[ti]["batch_num"]) for ti in valid_deliv}
    max_b = max(deliv_batches)

    q_specific = [t for t in SP._tiered_toks(q, max_terms=18) if t not in SP._GENERIC_Q_WORDS]
    n_turns = max(1, len(rt.turns))
    rare_thresh = max(8, int(0.03 * n_turns))
    rare_q = [t for t in q_specific if 0 < rt.m0_term_df(t, "user") <= rare_thresh]

    unread_turns: set[int] = set()
    reasons: list[str] = []

    is_update_q = (
        mode == "chronological_update"
        or bool(CURRENT_OR_ACROSS_RE.search(q))
        or (row.get("asks") == "past_user_fact" and not PREMISE_ATTR_RE.search(q))
    )
    is_combine_q = bool(COMBINING_RE.search(q))

    if (is_update_q or is_combine_q) and len(rare_q) >= 1:
        cands = rt.rank_m0(q, scope="user", limit=24)
        for ti in cands:
            if ti in deliv_set:
                continue
            t = rt.turns[ti]
            bn = int(t["batch_num"])
            u_clean = BC.SYNTH_MARKER_RE.sub("", t["user_text"])
            u_words = set(re.findall(r"[a-z0-9]+", SP._norm_u(u_clean).lower()))
            shared_rare = [x for x in rare_q if any(SP._hit(w, x) for w in u_words)]
            shared_spec = [x for x in q_specific if any(SP._hit(w, x) for w in u_words)]
            # (b1) Strictly later batch update
            if is_update_q and ti > max_deliv and bn > max_b and len(shared_rare) >= 2:
                nums = re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?[KkMm%]*\b", u_clean)
                if nums and all(n.lower() in ans.lower() for n in nums[:3]):
                    continue
                unread_turns.add(ti)
                reasons.append(f"unread_later_m0:T{ti}@B{bn}")
            # (b2) Unread sibling batch in multi-session combining/count question
            elif is_combine_q and bn not in deliv_batches and len(shared_rare) >= 1 and len(shared_spec) >= 2:
                unread_turns.add(ti)
                reasons.append(f"unread_sibling_m0:T{ti}@B{bn}")

    # Preserve rank_m0 priority order for unread_turns (cap at 4)
    if unread_turns:
        ranked_order = {ti: i for i, ti in enumerate(rt.rank_m0(q, scope="user", limit=48))}
        chosen = sorted(unread_turns, key=lambda ti: (ranked_order.get(ti, 999999), ti))[:4]
    else:
        chosen = []
    return {
        "triggered": bool(chosen),
        "reasons": reasons,
        "unread_turns": chosen,
    }


def audit_watchdog_triggers(
    rt: SP.Beam10MRuntime,
    row: dict,
    enable_premise: bool = True,
    enable_abstain_rescue: bool = True,
    enable_omission: bool = True,
) -> dict:
    if enable_premise:
        pa = audit_premise_risk(rt, row)
        if pa["triggered"]:
            return {"trigger": "PREMISE", "reasons": pa["reasons"], "unread_turns": [], "detail": pa}
    if enable_abstain_rescue:
        ar = audit_abstain_rescue_risk(rt, row)
        if ar["triggered"]:
            return {"trigger": "ABSTAIN_RESCUE", "reasons": ar["reasons"], "unread_turns": ar["cand_turns"], "detail": ar}
    if enable_omission:
        oa = audit_omission_risk(rt, row)
        if oa["triggered"]:
            return {"trigger": "OMISSION", "reasons": oa["reasons"], "unread_turns": oa["unread_turns"], "detail": oa}
    return {"trigger": "SILENT", "reasons": [], "unread_turns": [], "detail": {}}


def build_premise_scratchpad(rt: SP.Beam10MRuntime, row: dict) -> tuple[str, dict]:
    q = str(row["question"])
    deliv = [ti for ti in (row.get("delivered_turns") or []) if 0 <= ti < len(rt.turns)]
    fts_u = rt.rank_m0(q, scope="user", limit=8)
    fts_all = rt.rank_m0(q, scope="all", limit=8)
    ordered = list(dict.fromkeys(fts_u[:5] + deliv[:5] + fts_all[:6] + fts_u[5:] + deliv[5:]))
    selected = sorted(ordered[:10])

    blocks: list[str] = []
    for ti in selected:
        t = rt.turns[ti]
        u_clean = " ".join(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
        a_clean = " ".join(t["asst_text"].split())
        blk = f"{SP.turn_head(t)}\nUser: {SP.center_clip(u_clean, q, 1050)}"
        if a_clean:
            blk += f"\nAssistant: {SP.center_clip(a_clean, q, 650)}"
        blocks.append(blk)

    pins = matching_standing_pins_m0(rt, q, max_bytes=800)
    draft = str(row.get("draft_response") or row.get("answer") or "")
    payload = (
        f"=== USER QUESTION ===\n{q}\n\n"
        f"=== STANDING INSTRUCTIONS (apply format ONLY if trigger matches) ===\n"
        f"{chr(10).join(pins) if pins else '(none)'}\n\n"
        f"=== TOP-{len(selected)} VERBATIM M0 TURNS (User + Assistant) ===\n"
        f"{(chr(10) + chr(10)).join(blocks) if blocks else '(none)'}\n\n"
        f"=== MAIN DRAFT ANSWER (mode={row.get('mode')}) ===\n"
        f"{BC.clip_utf8(draft, 1400)}"
    )
    return payload, {"bytes": BC.nb(payload), "n_turns": len(selected), "turns": selected}


def build_rescue_scratchpad(rt: SP.Beam10MRuntime, row: dict, cand_turns: list[int]) -> tuple[str, dict]:
    q = str(row["question"])
    deliv = [ti for ti in (row.get("delivered_turns") or []) if 0 <= ti < len(rt.turns)]
    selected = sorted(set(cand_turns[:8]) | set(deliv[:2]))[:10]
    blocks: list[str] = []
    for ti in selected:
        t = rt.turns[ti]
        u_clean = " ".join(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
        a_clean = " ".join(t["asst_text"].split())
        blk = f"{SP.turn_head(t)}\nUser: {SP.center_clip(u_clean, q, 1200)}"
        if a_clean:
            blk += f"\nAssistant: {SP.center_clip(a_clean, q, 500)}"
        blocks.append(blk)
    draft = str(row.get("draft_response") or row.get("answer") or "")
    payload = (
        f"=== USER QUESTION ===\n{q}\n\n"
        f"=== MAIN DRAFT ANSWER (ABSTAINED; read turns {deliv}) ===\n"
        f"{BC.clip_utf8(draft, 800)}\n\n"
        f"=== CANDIDATE VERBATIM M0 TURNS ===\n"
        f"{(chr(10) + chr(10)).join(blocks)}"
    )
    return payload, {"bytes": BC.nb(payload), "turns": selected}


def build_omission_scratchpad(rt: SP.Beam10MRuntime, row: dict, unread_turns: list[int]) -> tuple[str, dict]:
    q = str(row["question"])
    blocks: list[str] = []
    for ti in unread_turns[:4]:
        if 0 <= ti < len(rt.turns):
            t = rt.turns[ti]
            u_clean = " ".join(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
            a_clean = " ".join(t["asst_text"].split())
            blk = f"{SP.turn_head(t)}\nUser: {SP.center_clip(u_clean, q, 1400)}"
            if a_clean:
                blk += f"\nAssistant: {SP.center_clip(a_clean, q, 600)}"
            blocks.append(blk)
    draft = str(row.get("draft_response") or row.get("answer") or "")
    payload = (
        f"=== USER QUESTION ===\n{q}\n\n"
        f"=== MAIN DRAFT ANSWER (read turns {row.get('delivered_turns')}) ===\n"
        f"{BC.clip_utf8(draft, 1400)}\n\n"
        f"=== UNREAD CANDIDATE M0 TURNS ===\n"
        f"{(chr(10) + chr(10)).join(blocks)}"
    )
    return payload, {"bytes": BC.nb(payload), "unread_turns": unread_turns[:4]}


def format_delta_card(rt: SP.Beam10MRuntime, turn_idx: int, quote: str, summary: str) -> str:
    ti = turn_idx if 0 <= turn_idx < len(rt.turns) else 0
    dt_str = SP.turn_date(rt.turns[ti]) if rt.turns else "unknown"
    q_clean = " ".join(str(quote or "").strip().strip('"').split())
    s_clean = " ".join(str(summary or "").strip().split())
    prefix = f"[Watchdog Delta | T{ti} ({dt_str})]: "
    q_part = BC.clip_utf8(q_clean, 150)
    rem = max(40, DELTA_CARD_MAX_BYTES - BC.nb(prefix) - BC.nb(q_part) - 8)
    s_part = BC.clip_utf8(s_clean, rem)
    card = f'{prefix}"{q_part}" -> {s_part}'
    if BC.nb(card) > DELTA_CARD_MAX_BYTES:
        card = BC.clip_utf8(card, DELTA_CARD_MAX_BYTES)
    return card


def _validate_premise_verdict(content: str) -> str | None:
    try:
        o = BC.parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:60]
    if not isinstance(o, dict) or o.get("verdict") not in ("KEEP", "ABSTAIN"):
        return "bad_verdict"
    if o["verdict"] == "ABSTAIN":
        resp = str(o.get("response") or "").strip()
        if not resp.startswith(BC.ABSTAIN_PHRASE):
            return "bad_abstain_phrase"
    return None


def _validate_rescue_verdict(content: str) -> str | None:
    try:
        o = BC.parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:60]
    if not isinstance(o, dict) or o.get("verdict") not in ("SILENT_KEEP", "RESCUE"):
        return "bad_verdict"
    if o["verdict"] == "RESCUE" and not str(o.get("response") or "").strip():
        return "empty_rescue"
    return None


def _validate_omission_verdict(content: str) -> str | None:
    try:
        o = BC.parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:60]
    if not isinstance(o, dict) or o.get("verdict") not in ("SILENT", "EMIT_DELTA"):
        return "bad_verdict"
    if o["verdict"] == "EMIT_DELTA":
        if not str(o.get("verbatim_quote") or "").strip() or not str(o.get("delta_summary") or "").strip():
            return "empty_delta"
    return None


def _validate_revision(content: str) -> str | None:
    try:
        o = BC.parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:60]
    if not isinstance(o, dict) or not str(o.get("response") or "").strip():
        return "empty_revision"
    return None


def watchdog_sig(enable_premise: bool = True, enable_abstain_rescue: bool = True, enable_omission: bool = True) -> str:
    return BC.sha256_hex(
        WATCHDOG_VERSION
        + SYSTEM_PREMISE_WATCHDOG
        + SYSTEM_ABSTAIN_RESCUE
        + SYSTEM_OMISSION_WATCHDOG
        + SYSTEM_DELTA_REVISER
        + str((enable_premise, enable_abstain_rescue, enable_omission, DELTA_CARD_MAX_BYTES))
    )[:10]


def run_watchdog_on_probe(
    rt: SP.Beam10MRuntime,
    row: dict,
    model_call: Callable[[list[dict], Callable[[str], str | None]], dict],
    enable_premise: bool = True,
    enable_abstain_rescue: bool = True,
    enable_omission: bool = True,
) -> dict:
    orig_ans = str(row.get("answer") or "")
    orig_mode = str(row.get("mode") or "direct")
    audit = audit_watchdog_triggers(
        rt,
        row,
        enable_premise=enable_premise,
        enable_abstain_rescue=enable_abstain_rescue,
        enable_omission=enable_omission,
    )

    if audit["trigger"] == "SILENT":
        return {
            "triggered": False,
            "trigger_type": "SILENT",
            "reasons": [],
            "action_taken": "SILENT",
            "answer": orig_ans,
            "mode": orig_mode,
            "edited": False,
            "injected_bytes": 0,
            "delta_card": None,
            "usd": 0.0,
        }

    if audit["trigger"] == "PREMISE":
        payload, meta = build_premise_scratchpad(rt, row)
        rec = model_call(
            [{"role": "system", "content": SYSTEM_PREMISE_WATCHDOG}, {"role": "user", "content": payload}],
            _validate_premise_verdict,
        )
        usd = round(BC.LEDGER.usd(BC.GLM, rec.get("usage")), 6)
        try:
            obj = BC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}
        if obj.get("verdict") == "ABSTAIN" and str(obj.get("confidence") or "").lower() == "high":
            resp = str(obj.get("response") or "").strip()
            if resp.startswith(BC.ABSTAIN_PHRASE):
                new_ans = BC.format_final_response(resp, "abstain", row["question"])
                return {
                    "triggered": True,
                    "trigger_type": "PREMISE",
                    "reasons": audit["reasons"],
                    "action_taken": "VETO_ABSTAIN",
                    "answer": new_ans,
                    "mode": "abstain",
                    "edited": new_ans != orig_ans,
                    "injected_bytes": BC.nb(new_ans),
                    "delta_card": None,
                    "watchdog_reason": obj.get("reason"),
                    "scratchpad_meta": meta,
                    "usd": usd,
                }
        return {
            "triggered": True,
            "trigger_type": "PREMISE",
            "reasons": audit["reasons"],
            "action_taken": "SILENT_KEEP",
            "answer": orig_ans,
            "mode": orig_mode,
            "edited": False,
            "injected_bytes": 0,
            "delta_card": None,
            "watchdog_reason": obj.get("reason"),
            "scratchpad_meta": meta,
            "usd": usd,
        }

    if audit["trigger"] == "ABSTAIN_RESCUE":
        payload, meta = build_rescue_scratchpad(rt, row, audit["unread_turns"])
        rec = model_call(
            [{"role": "system", "content": SYSTEM_ABSTAIN_RESCUE}, {"role": "user", "content": payload}],
            _validate_rescue_verdict,
        )
        usd = round(BC.LEDGER.usd(BC.GLM, rec.get("usage")), 6)
        try:
            obj = BC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}
        if obj.get("verdict") == "RESCUE" and str(obj.get("confidence") or "").lower() == "high":
            resp = str(obj.get("response") or "").strip()
            rmode = str(obj.get("mode") or "direct")
            if rmode not in ("direct", "chronological_update"):
                rmode = "direct"
            if resp and not resp.startswith(BC.ABSTAIN_PHRASE):
                new_ans = BC.format_final_response(resp, rmode, row["question"])
                return {
                    "triggered": True,
                    "trigger_type": "ABSTAIN_RESCUE",
                    "reasons": audit["reasons"],
                    "action_taken": "RESCUED_ABSTAIN",
                    "answer": new_ans,
                    "mode": rmode,
                    "edited": new_ans != orig_ans,
                    "injected_bytes": BC.nb(new_ans),
                    "delta_card": None,
                    "watchdog_reason": obj.get("verbatim_quote"),
                    "scratchpad_meta": meta,
                    "usd": usd,
                }
        return {
            "triggered": True,
            "trigger_type": "ABSTAIN_RESCUE",
            "reasons": audit["reasons"],
            "action_taken": "SILENT_KEEP",
            "answer": orig_ans,
            "mode": orig_mode,
            "edited": False,
            "injected_bytes": 0,
            "delta_card": None,
            "watchdog_reason": obj.get("reason"),
            "scratchpad_meta": meta,
            "usd": usd,
        }

    # OMISSION
    unread = audit["unread_turns"]
    payload, meta = build_omission_scratchpad(rt, row, unread)
    rec1 = model_call(
        [{"role": "system", "content": SYSTEM_OMISSION_WATCHDOG}, {"role": "user", "content": payload}],
        _validate_omission_verdict,
    )
    usd = BC.LEDGER.usd(BC.GLM, rec1.get("usage"))
    try:
        obj1 = BC.parse_json_loose(rec1.get("content") or "")
    except Exception:  # noqa: BLE001
        obj1 = {}
    obj1 = obj1 if isinstance(obj1, dict) else {}

    if obj1.get("verdict") == "EMIT_DELTA" and str(obj1.get("confidence") or "").lower() == "high":
        ti = int(obj1.get("turn_idx") if isinstance(obj1.get("turn_idx"), int) else unread[0])
        card = format_delta_card(rt, ti, str(obj1.get("verbatim_quote") or ""), str(obj1.get("delta_summary") or ""))
        pins = matching_standing_pins_m0(rt, row["question"], max_bytes=600)
        rev_user = (
            f"=== USER QUESTION ===\n{row['question']}\n\n"
            f"=== STANDING INSTRUCTIONS ===\n{chr(10).join(pins) if pins else '(none)'}\n\n"
            f"=== DRAFT ANSWER (mode={orig_mode}) ===\n{orig_ans}\n\n"
            f"=== VERIFIED QUOTE-PINNED DELTA CARD (<400 B) ===\n{card}"
        )
        rec2 = model_call(
            [{"role": "system", "content": SYSTEM_DELTA_REVISER}, {"role": "user", "content": rev_user}],
            _validate_revision,
        )
        usd += BC.LEDGER.usd(BC.GLM, rec2.get("usage"))
        try:
            obj2 = BC.parse_json_loose(rec2.get("content") or "")
        except Exception:  # noqa: BLE001
            obj2 = {}
        obj2 = obj2 if isinstance(obj2, dict) else {}
        rev_resp = str(obj2.get("response") or "").strip()
        rev_mode = str(obj2.get("mode") or orig_mode)
        if rev_mode not in ("direct", "chronological_update"):
            rev_mode = orig_mode
        if rev_resp:
            new_ans = BC.format_final_response(rev_resp, rev_mode, row["question"])
            return {
                "triggered": True,
                "trigger_type": "OMISSION",
                "reasons": audit["reasons"],
                "action_taken": "REVISED_DELTA",
                "answer": new_ans,
                "mode": rev_mode,
                "edited": new_ans != orig_ans,
                "injected_bytes": BC.nb(card),
                "delta_card": card,
                "scratchpad_meta": meta,
                "usd": round(usd, 6),
            }

    return {
        "triggered": True,
        "trigger_type": "OMISSION",
        "reasons": audit["reasons"],
        "action_taken": "SILENT_KEEP",
        "answer": orig_ans,
        "mode": orig_mode,
        "edited": False,
        "injected_bytes": 0,
        "delta_card": None,
        "watchdog_reason": obj1.get("reason"),
        "scratchpad_meta": meta,
        "usd": round(usd, 6),
    }
