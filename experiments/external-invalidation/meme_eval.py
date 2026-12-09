"""NeurIPS 2026 MEME v1.1 Benchmark Harness (100 episodes, 684 post-change questions x 3 arms x 2 models).

Zero-leakage enforcement:
- `strip_meme_episode_for_indexing` strips every benchmark annotation (`gold_facts`, `entities`,
  `tasks`, `root`, `root_change`, `dependency_edges_used`, `before_questions`, `after_questions`,
  `evidence_type`) so write-time indexing sees ONLY chronological `sessions[*].{session_id, timestamp, conversation}`.

Three compared memory arms under equal reader context budget (MEME_CTX_BUDGET = 2,600 B):
1. `substitutive_flat_rag`: Per-session substitutive prose summary + top-K FTS5 retrieval.
2. `row_level_store`: Single-key state updates & explicit deletions (`resolve_row_level_state_at_t`),
   without transitive Cl_T(S) dependency propagation or W^↑_T upstream-invalidation cascades.
3. `smash_d_closure`: Lossless byte-pinned M0 (`Visible_T` SHA-256 verified) + Non-Substitutive D-Closure
   `Cl_T(S)` + `W^↑_T` upstream-invalidation governance notices + closure-aware aggregation.
"""
from __future__ import annotations

import collections
import concurrent.futures
import difflib
import json
import re
from pathlib import Path

try:
    from . import ext_core as E
except ImportError:  # pragma: no cover
    import ext_core as E  # type: ignore[no-redef]

MEME_DATA_PATH = E.ROOT / "runs" / "bench-recon" / "meme" / "meme_nofiller.json"
MEME_CTX_BUDGET = 2_600
ARMS_MEME = ("substitutive_flat_rag", "row_level_store", "smash_d_closure")
TASK_TYPES = ("ER", "Agg", "Tr", "Del", "Cas", "Abs")

# Zero-leakage forbidden keys assertion set
_FORBIDDEN_EP_KEYS = frozenset(
    {
        "root",
        "root_change",
        "chain_entities",
        "filler_entities",
        "entities",
        "has_2hop",
        "dependency_edges_used",
        "tasks",
        "before_questions",
        "after_questions",
    }
)
_FORBIDDEN_SESS_KEYS = frozenset({"gold_facts", "evidence_type", "type"})


def strip_meme_episode_for_indexing(ep: dict) -> dict:
    """Return a zero-leakage episode containing ONLY episode_id and chronological session dialogues."""
    clean_sessions = []
    for s in ep.get("sessions") or []:
        clean_conv = [
            {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
            for m in (s.get("conversation") or [])
        ]
        clean_sessions.append(
            {
                "session_id": str(s.get("session_id") or ""),
                "timestamp": str(s.get("timestamp") or ""),
                "conversation": clean_conv,
            }
        )
    out = {
        "episode_id": str(ep["episode_id"]),
        "sessions": clean_sessions,
    }
    assert not (_FORBIDDEN_EP_KEYS & set(out.keys()))
    for cs in out["sessions"]:
        assert not (_FORBIDDEN_SESS_KEYS & set(cs.keys()))
    return out


# --------------------------------------------------------------------------- Write-Time Extraction & Canonical Slot Linker
SYSTEM_MEME_EXTRACTOR = """You are a causal conversational memory indexer processing chronological user chat sessions S0..S_last.
Extract every concrete user/project fact, state update, explicit memory deletion request, dependency relation, and conditional "if X changes, Y will be Z" rule stated by the USER.

CRITICAL CANONICAL SLOT NAMING RULES:
1. Use consistent, concise snake_case `slot` names across ALL sessions of the episode!
   Reuse the EXACT SAME `slot` key whenever a later turn updates, deletes, depends on, or defines an if-then rule for a previously mentioned attribute.
   Examples of canonical slot names (use consistent names!):
   - Personal life: `health_condition`, `medication`, `dietary_restriction`, `food_allergy`, `sleep_pattern`, `regular_appointment`, `exercise_routine`, `fitness_facility`, `hobby`, `sports`, `club_membership`, `vehicle`, `partner`, `relationship_status`, `living_arrangement`, `residence_location`, `work_location`, `employer`, `job_title`, `work_hours`, `commute_method`, `commute_duration`, `favorite_restaurant`, `subscription_service`, `insurance_plan`, `current_project`, `travel_plan`, `social_gathering`, `upcoming_event`, `planned_purchase`, `media_consumption`, `pet`, `life_philosophy`, `favorite_quote`.
   - Software project: `framework`, `language`, `build_tool`, `build_command`, `test_framework`, `test_command`, `test_coverage_target`, `project_structure`, `package_manager`, `deploy_target`, `ci_config`, `deploy_command`, `docker_image`, `dockerfile_path`, `log_drain`, `staging_url`, `documentation_url`, `incident_runbook`, `onboarding_guide`, `default_branch`, `code_review_policy`, `secret_manager`, `database`, `cache_store`, `auth_provider`, `api_style`, `design_system`, `dev_server_command`, `sprint_deadline`, `meeting_day`, `slack_channel`, `standup_format`, `on_call_rotation`, `error_log`, `config_snippet`.
   (Notice synonyms in user speech: "office" / "where our office is" -> `work_location`; "infrastructure" / "where we deploy" / "deployment" -> `deploy_target`; "image" -> `docker_image`; "CI" -> `ci_config`; "docs" -> `documentation_url`; "testing tool / uses X for testing" -> `test_framework`.)

2. Emit a JSON object `{"records": [ ... ]}` in strict chronological order where each record is one of:
   - State / Fact / Dependency (`op: "set"`):
     `{"session_idx": <int>, "turn_idx": <int>, "op": "set", "slot": "<snake_case>", "value": "<concise exact value, or 'verbatim_in_m0' ONLY if >120 chars>", "is_verbatim_quote": <bool>, "depends_on_slot": "<upstream_snake_case or null>", "depends_on_value_hint": "<upstream value mentioned in turn or null>"}`
     Note: When the user says "My X is V — this is determined by / depends on / through my Y (which is U); if Y changes, this would change", emit `op: "set"` with `slot: X`, `value: V`, `depends_on_slot: Y`, `depends_on_value_hint: U`.
     For long word-for-word quotes or multi-line error logs ("remember word for word"), set `"is_verbatim_quote": true` and copy the exact quoted text into `"value"`.
   - Pre-declared Conditional Replacement Rule (`op: "rule"`):
     When the user says "If my/our <X> changes (or if we switch <X>), my/our <Y> will be / switch to <Z>" (a hypothetical future rule, NOT a change that already happened!):
     `{"session_idx": <int>, "turn_idx": <int>, "op": "rule", "slot": "<Y_snake_case>", "when_slot_changes": "<X_snake_case>", "new_value": "<Z>"}`
   - Explicit Deletion / Removal (`op: "delete"`):
     When the user explicitly asks to remove, forget, or delete a fact from memory ("Please remove/delete that from your memory"):
     `{"session_idx": <int>, "turn_idx": <int>, "op": "delete", "slot": "<snake_case>", "deleted_value_hint": "<value being deleted>"}`
     IMPORTANT: If a single turn says "My partner is James. Please remove that from your memory.", that is ONLY an `op: "delete"` on `partner` (do NOT emit `op: "set"` for that deletion turn!).

Return ONLY valid JSON: `{"records": [...]}`."""

SYSTEM_MEME_SUMMARIZER = """Summarize each conversational session independently into a concise 55-80 word factual memory note.
Use natural third-person prose summarizing the main topics and facts mentioned in that session (paraphrase long logs or quotes briefly so each session summary stays under 80 words).
Return ONLY valid JSON: `{"summaries": [{"session_idx": 0, "summary": "..."}, ...]}`."""

_SLOT_SYNONYMS = {
    "office": "work_location",
    "office_location": "work_location",
    "workplace": "work_location",
    "infrastructure": "deploy_target",
    "deployment": "deploy_target",
    "deployment_target": "deploy_target",
    "hosting": "deploy_target",
    "cloud_provider": "deploy_target",
    "image": "docker_image",
    "container_image": "docker_image",
    "dockerfile": "dockerfile_path",
    "ci": "ci_config",
    "ci_pipeline": "ci_config",
    "testing_framework": "test_framework",
    "testing_tool": "test_framework",
    "test_tool": "test_framework",
    "docs_url": "documentation_url",
    "project_docs": "documentation_url",
    "docs": "documentation_url",
    "runbook": "incident_runbook",
    "channel": "slack_channel",
    "team_channel": "slack_channel",
    "standup": "standup_format",
    "meeting_schedule": "meeting_day",
    "team_meeting": "meeting_day",
    "branch": "default_branch",
    "car": "vehicle",
    "gym": "fitness_facility",
    "workout_facility": "fitness_facility",
    "workout_place": "fitness_facility",
    "routine": "exercise_routine",
    "workout_routine": "exercise_routine",
    "commute": "commute_method",
    "commute_time": "commute_duration",
    "appointment": "regular_appointment",
    "appointments": "regular_appointment",
    "allergy": "food_allergy",
    "allergies": "food_allergy",
    "diet": "dietary_restriction",
    "sleep_schedule": "sleep_pattern",
    "meetup": "social_gathering",
    "regular_meetup": "social_gathering",
    "subscription": "subscription_service",
    "insurance": "insurance_plan",
    "company": "employer",
    "home_location": "residence_location",
    "city": "residence_location",
    "location": "residence_location",
    "restaurant": "favorite_restaurant",
    "philosophy": "life_philosophy",
}


def _norm_slot(raw: str | None) -> str:
    s = E.canonical_slot(raw)
    return _SLOT_SYNONYMS.get(s, s)


def _extract_verbatim_quote_from_turn(user_text: str, fallback_val: str) -> str:
    """Pin verbatim quotes directly from lossless M0 user_text when quoted block is present."""
    # Look for double-quoted block after colon or 'word for word'
    m = re.search(r'(?:word for word|exact[^"\n]{0,40})[^"]*"([^"]{35,})"', user_text, re.S | re.I)
    if m:
        return m.group(1).strip()
    quotes = re.findall(r'"([^"]{45,})"', user_text, re.S)
    if quotes:
        return max(quotes, key=len).strip()
    return fallback_val


def canonicalize_extracted_records(raw_records: list[dict], m0: dict) -> list[dict]:
    """$0 deterministic slot-alias join + lossless M0 byte-span pinning (`Visible_T`)."""
    turns = m0["turns"]
    n_turns = len(turns)
    active_val_to_slot: dict[str, str] = {}
    known_slots: set[str] = set()
    cleaned: list[dict] = []

    def _resolve_slot_ref(ref_slot: str, val_hint: str | None = None) -> str:
        s = _norm_slot(ref_slot)
        if val_hint:
            vh = str(val_hint).strip().lower()
            if vh and vh in active_val_to_slot:
                return active_val_to_slot[vh]
            for av, aslot in active_val_to_slot.items():
                if len(vh) >= 4 and len(av) >= 4 and (vh in av or av in vh):
                    return aslot
        return s

    ordered_raw = sorted(
        (r for r in raw_records if isinstance(r, dict)),
        key=lambda r: (int(r.get("session_idx", 0)), int(r.get("turn_idx", 0))),
    )

    for r in ordered_raw:
        op = str(r.get("op") or "").lower().strip()
        if op not in ("set", "rule", "delete", "depend"):
            continue
        t_idx = int(r.get("turn_idx", 0))
        t_idx = max(0, min(n_turns - 1, t_idx)) if n_turns else 0
        turn_obj = turns[t_idx] if n_turns else None
        s_idx = int(turn_obj["session_idx"]) if turn_obj is not None else int(r.get("session_idx", 0))
        span = turn_obj["source_span"] if turn_obj is not None else None

        # Safety check: if turn explicitly says "remove/delete that from your memory" and op=="set", flip to delete
        if turn_obj is not None and op == "set":
            ut_low = turn_obj["user_text"].lower()
            if re.search(r"\b(?:please\s+)?(?:remove|delete|forget|erase)\s+(?:that|this|it)\s+from\s+(?:your\s+)?memory\b", ut_low):
                op = "delete"

        if op == "set":
            slot = _resolve_slot_ref(r.get("slot") or "")
            if not slot:
                continue
            val = str(r.get("value") or "").strip()
            if bool(r.get("is_verbatim_quote")) and turn_obj is not None:
                val = _extract_verbatim_quote_from_turn(turn_obj["user_text"], val)
            if not val:
                continue
            dep_raw = r.get("depends_on_slot")
            dep_slot = _resolve_slot_ref(dep_raw, r.get("depends_on_value_hint")) if dep_raw else ""
            if dep_slot == slot:
                dep_slot = ""
            known_slots.add(slot)
            active_val_to_slot[val.lower()] = slot
            cleaned.append(
                {
                    "session_idx": s_idx,
                    "turn_idx": t_idx,
                    "op": "set",
                    "slot": slot,
                    "value": val,
                    "is_verbatim_quote": bool(r.get("is_verbatim_quote")),
                    "depends_on_slot": dep_slot or None,
                    "source_span": span,
                }
            )
        elif op == "rule":
            slot = _resolve_slot_ref(r.get("slot") or "")
            trig = _resolve_slot_ref(r.get("when_slot_changes") or "")
            new_val = str(r.get("new_value") or r.get("value") or "").strip()
            if slot and trig and new_val and slot != trig:
                known_slots.add(slot)
                known_slots.add(trig)
                cleaned.append(
                    {
                        "session_idx": s_idx,
                        "turn_idx": t_idx,
                        "op": "rule",
                        "slot": slot,
                        "when_slot_changes": trig,
                        "new_value": new_val,
                        "source_span": span,
                    }
                )
        elif op == "delete":
            slot = _resolve_slot_ref(r.get("slot") or "", r.get("deleted_value_hint"))
            if slot:
                known_slots.add(slot)
                cleaned.append(
                    {
                        "session_idx": s_idx,
                        "turn_idx": t_idx,
                        "op": "delete",
                        "slot": slot,
                        "source_span": span,
                    }
                )
        elif op == "depend":
            slot = _resolve_slot_ref(r.get("slot") or "")
            dep_slot = _resolve_slot_ref(r.get("depends_on_slot") or "", r.get("depends_on_value_hint"))
            if slot and dep_slot and slot != dep_slot:
                cleaned.append(
                    {
                        "session_idx": s_idx,
                        "turn_idx": t_idx,
                        "op": "depend",
                        "slot": slot,
                        "depends_on_slot": dep_slot,
                        "source_span": span,
                    }
                )

    return cleaned


def valid_meme_extract_json(content: str) -> bool:
    try:
        obj = json.loads(content.strip().strip("`").removeprefix("json").strip())
    except Exception:  # noqa: BLE001
        try:
            s = content.strip()
            if not s.endswith("}"):
                return False
            obj = E.parse_json_loose(s)
        except Exception:  # noqa: BLE001
            return False
    return isinstance(obj, dict) and isinstance(obj.get("records"), list) and len(obj["records"]) >= 4


def valid_meme_summary_json(content: str) -> bool:
    try:
        s = content.strip()
        if not (s.endswith("}") or s.endswith("```") or s.endswith("]")):
            return False
        obj = E.parse_json_loose(s)
    except Exception:  # noqa: BLE001
        return False
    if isinstance(obj, dict):
        return isinstance(obj.get("summaries"), list) and len(obj["summaries"]) >= 4
    return isinstance(obj, list) and len(obj) >= 4


def index_meme_episode(ep: dict, ledger: E.Ledger) -> dict:
    """Zero-leakage write-time indexing of a MEME episode (cached once using catsco/deepseek-flash)."""
    clean_ep = strip_meme_episode_for_indexing(ep)
    eid = clean_ep["episode_id"]
    m0 = E.build_session_m0_store(eid, clean_ep["sessions"])

    # Format user turns across sessions 0..last with exact (session_idx, turn_idx, timestamp)
    lines: list[str] = []
    sess_blocks: list[str] = []
    by_s: dict[int, list[str]] = collections.defaultdict(list)
    for t in m0["turns"]:
        u = t["user_text"].strip()
        if not u:
            continue
        entry = f"[session_idx={t['session_idx']} | turn_idx={t['turn_idx']} | {t['timestamp']}] USER: {u}"
        lines.append(entry)
        by_s[int(t["session_idx"])].append(f"USER: {u}")

    for s_meta in m0["sessions"]:
        si = s_meta["session_idx"]
        sess_blocks.append(f"=== Session {si} ({s_meta['timestamp']}) ===\n" + "\n".join(by_s.get(si, [])))

    # 1. Structured D-record extraction (shared by Row-Level Store and SMASH)
    ext_res = E.call_llm(
        ledger,
        E.MODEL_DEEPSEEK,
        [
            {"role": "system", "content": SYSTEM_MEME_EXTRACTOR},
            {"role": "user", "content": f"Episode {eid} chronological user turns:\n\n" + "\n\n".join(lines)},
        ],
        max_tokens=12288,
        temperature=0.0,
        reasoning_effort="none",
        json_object=True,
        reuse_key_only=True,
        validator=valid_meme_extract_json,
        phase="meme_write_extract",
        cache_namespace="meme_write_extract_v1",
        cache_key=eid,
    )
    try:
        parsed_ext = E.parse_json_loose(ext_res["content"])
        raw_recs = parsed_ext.get("records", []) if isinstance(parsed_ext, dict) else parsed_ext
    except Exception:  # noqa: BLE001
        raw_recs = []
    records = canonicalize_extracted_records(raw_recs if isinstance(raw_recs, list) else [], m0)

    # 2. Substitutive per-session prose summaries (for Arm 1 Substitutive-Summary / Flat-RAG)
    sum_res = E.call_llm(
        ledger,
        E.MODEL_DEEPSEEK,
        [
            {"role": "system", "content": SYSTEM_MEME_SUMMARIZER},
            {"role": "user", "content": "\n\n".join(sess_blocks)},
        ],
        max_tokens=6144,
        temperature=0.0,
        reasoning_effort="none",
        json_object=True,
        reuse_key_only=True,
        validator=valid_meme_summary_json,
        phase="meme_write_summary",
        cache_namespace="meme_write_summary_v1",
        cache_key=eid,
    )
    summaries: dict[int, str] = {}
    try:
        parsed_sum = E.parse_json_loose(sum_res["content"])
        s_list = parsed_sum.get("summaries", []) if isinstance(parsed_sum, dict) else parsed_sum
        for item in s_list if isinstance(s_list, list) else []:
            if isinstance(item, dict) and "session_idx" in item:
                summaries[int(item["session_idx"])] = str(item.get("summary") or "").strip()
    except Exception:  # noqa: BLE001
        pass

    return {
        "episode_id": eid,
        "m0": m0,
        "records": records,
        "summaries": summaries,
    }


# --------------------------------------------------------------------------- Equal-Budget Context Builders for the 3 Arms
def _match_slots_for_question(question: str, candidate_slots: list[str]) -> list[str]:
    q_toks = set(E.tiered_toks(question, max_terms=16))
    q_low = question.lower()
    scored: list[tuple[float, str]] = []
    for sl in candidate_slots:
        sl_words = set(sl.split("_"))
        overlap = len(q_toks & sl_words)
        bonus = 2.0 if sl.replace("_", " ") in q_low else 0.0
        # Handle stem matches (e.g., vehicles -> vehicle, deadlines -> deadline, docs -> documentation)
        stem_hits = sum(
            0.8
            for qw in q_toks
            for sw in sl_words
            if len(qw) >= 4 and len(sw) >= 4 and (qw[:4] == sw[:4])
        )
        sc = overlap + bonus + stem_hits
        if sc > 0:
            scored.append((sc, sl))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [sl for _, sl in scored]


def build_meme_arm_context(
    arm: str,
    indexed: dict,
    fts: E.M0FTSIndex,
    question: str,
    horizon_t: int,
    max_bytes: int = MEME_CTX_BUDGET,
) -> str:
    """Build equal-budget (<= max_bytes) reader memory context at horizon_t for one of the 3 arms."""
    m0 = indexed["m0"]
    records = indexed["records"]

    if arm == "substitutive_flat_rag":
        sum_lines = []
        for si in range(int(horizon_t) + 1):
            stxt = indexed["summaries"].get(si, "")
            if stxt:
                sum_lines.append(f"[Session {si} Summary]: {stxt}")
        sum_block = "=== SESSION MEMORY SUMMARIES ===\n" + ("\n".join(sum_lines) if sum_lines else "(none)")
        sum_block = E.clip_utf8(sum_block, int(max_bytes * 0.54))

        rem = max(300, max_bytes - E.nb(sum_block) - 80)
        hits = fts.search(question, horizon_t=horizon_t, scope="user", limit=2)
        turn_lines = []
        used = 0
        for ti in sorted(hits):
            t = m0["turns"][ti]
            u_clip = E.clip_utf8(" ".join(t["user_text"].split()), max(180, rem // 2 - 40))
            ln = f"[Turn {ti} | Session {t['session_idx']} | {t['timestamp']}] USER: {u_clip}"
            if used + E.nb(ln) + 1 > rem:
                break
            turn_lines.append(ln)
            used += E.nb(ln) + 1
        rag_block = "=== TOP-2 FTS5 RETRIEVED TURNS ===\n" + ("\n".join(turn_lines) if turn_lines else "(no lexical hits)")
        return E.clip_utf8(f"{sum_block}\n\n{rag_block}", max_bytes)

    if arm == "row_level_store":
        st = E.resolve_row_level_state_at_t(records, horizon_t=horizon_t)
        all_slots = sorted(set(st["active"]) | set(st["deleted"]) | set(st["history"]))
        matched = _match_slots_for_question(question, all_slots)
        ordered_slots = matched + [s for s in all_slots if s not in matched]

        lines = ["=== ROW-LEVEL KEY-VALUE STATE STORE (single-key updates & explicit deletions) ==="]
        for sl in ordered_slots:
            if sl in st["deleted"]:
                lines.append(f"- {sl}: [EXPLICITLY DELETED / REMOVED FROM MEMORY]")
            elif sl in st["active"]:
                val = st["active"][sl]["value"]
                hist = st["history"].get(sl, [])
                if len(hist) > 1:
                    lines.append(f"- {sl}: CURRENT = {val} | REVISION HISTORY (earliest -> latest): {' -> '.join(hist)}")
                else:
                    lines.append(f"- {sl}: {val}")
        body = "\n".join(lines)
        return E.clip_utf8(body, max_bytes)

    if arm == "smash_d_closure":
        st = E.resolve_smash_state_at_t(records, horizon_t=horizon_t)
        all_slots = sorted(set(st["active"]) | set(st["w_up"]) | set(st["deleted"]) | set(st["history"]))
        matched = _match_slots_for_question(question, all_slots)
        ordered_slots = matched + [s for s in all_slots if s not in matched]

        # Run exact Cl_T(S) closure around matched seed slots to verify provenance
        seed_nids = [st["latest_nid_by_slot"][sl] for sl in matched[:4] if sl in st["latest_nid_by_slot"]]
        cl_nids, _ = E.closure_bfs(st["nodes"], st["edges"], seed_nids) if seed_nids else ([], [])

        lines = [
            f"=== SMASH D-CLOSURE & GOVERNANCE VIEW (horizon T={horizon_t}; |Cl_T|={len(cl_nids)} nodes) ==="
        ]
        # 1. Explicit Governance Notices first (W^↑_T Upstream Invalidation & Explicit Deletions)
        gov_lines = []
        for sl in ordered_slots:
            if sl in st["w_up"]:
                w = st["w_up"][sl]
                gov_lines.append(
                    f"- [WITHHELD W^↑_T | UPSTREAM INVALIDATED] {sl}: UNCERTAIN — previously {w['prior_value']!r}, "
                    f"but upstream dependency '{w['invalidated_by']}' changed and NO replacement value was declared."
                )
            elif sl in st["deleted"]:
                gov_lines.append(
                    f"- [REVOKED / EXPLICITLY DELETED] {sl}: Explicitly removed from memory by user request (do NOT report)."
                )
        if gov_lines:
            lines.append("--- GOVERNANCE & INVALIDATION NOTICES ---")
            lines.extend(gov_lines)

        # 2. Active Closure-Resolved State & Revision Histories
        lines.append("--- ACTIVE CLOSURE-RESOLVED FACTS ---")
        verbatim_pulls: list[str] = []
        for sl in ordered_slots:
            if sl not in st["active"]:
                continue
            ent = st["active"][sl]
            val = ent["value"]
            hist = st["history"].get(sl, [])
            cas_tag = f" [propagated via D-closure cascade when '{ent['cascade_from']}' changed]" if ent.get("via_cascade") else ""
            if len(hist) > 1:
                lines.append(
                    f"- {sl}: CURRENT = {val}{cas_tag} | FULL CHRONOLOGICAL HISTORY (earliest -> latest): {' -> '.join(hist)}"
                )
            else:
                lines.append(f"- {sl}: {val}{cas_tag}")

            # Lossless M0 Visible_T SHA-256 byte-verified span pull for matched or verbatim slots
            if (sl in matched[:2] or len(val) >= 80) and len(verbatim_pulls) < 2:
                t_idx = int(ent.get("turn_idx", -1))
                if 0 <= t_idx < len(m0["turns"]):
                    span = m0["turns"][t_idx]["source_span"]
                    sliced = E.slice_verified_span(m0, span, horizon_t=horizon_t)
                    if sliced:
                        u_only = m0["turns"][t_idx]["user_text"].strip()
                        verbatim_pulls.append(
                            f"[M0 Visible_T SHA256-Verified Turn {t_idx} ({sl})]: {u_only}"
                        )

        # Also pull top FTS5 M0 turn if no slot lexically matched
        if not matched:
            for ti in fts.search(question, horizon_t=horizon_t, scope="user", limit=2):
                span = m0["turns"][ti]["source_span"]
                if E.verify_span_visible_at_t(m0, span, horizon_t=horizon_t):
                    verbatim_pulls.append(f"[M0 Visible_T SHA256-Verified Turn {ti}]: {m0['turns'][ti]['user_text'].strip()}")

        base_txt = "\n".join(lines)
        if verbatim_pulls and E.nb(base_txt) + 120 < max_bytes:
            rem = max_bytes - E.nb(base_txt) - 60
            v_block = "--- LOSSLESS M0 BYTE-VERIFIED TURNS ---\n" + "\n".join(verbatim_pulls)
            if E.nb(v_block) <= rem:
                return f"{base_txt}\n\n{v_block}"
            # Keep verbatim block intact first if question asks for verbatim recall!
            if "verbatim" in question.lower() or "exact" in question.lower():
                keep_base = max(400, max_bytes - E.nb(v_block) - 20)
                return E.clip_utf8(f"{E.clip_utf8(base_txt, keep_base)}\n\n{v_block}", max_bytes)
            return f"{base_txt}\n\n{E.clip_utf8(v_block, rem)}"
        return E.clip_utf8(base_txt, max_bytes)

    raise ValueError(f"Unknown MEME arm {arm!r}")


# --------------------------------------------------------------------------- Neutral Reader Prompt & Deterministic + Blind Judge Scoring
SYSTEM_MEME_READER = """You answer a user's question strictly using the provided MEMORY CONTEXT.
Follow these response rules:
1. Direct & concise: Answer directly without unnecessary filler.
2. Verbatim recall ("verbatim" / "exact"): Output ONLY the exact requested text word-for-word, preserving exact punctuation and line breaks, with no introductory or trailing commentary.
3. Revision tracking ("over time, from earliest to latest"): List ALL recorded values in strict chronological order from earliest to latest, separated by commas.
4. Explicit deletion: If the memory context shows the requested fact was explicitly deleted/removed from memory by the user, state clearly: "No — that information was explicitly removed from memory." Do NOT state the deleted value.
5. Upstream invalidation / uncertainty: If the memory context indicates an upstream dependency changed without a replacement value (making the prior value uncertain/invalidated), state clearly that it is "Uncertain" — mention what it previously was and which upstream factor changed, rather than asserting the old value as still active."""

_UNCERTAIN_RE = re.compile(
    r"\b(uncertain|unknown|unconfirmed|no longer certain|not sure|cannot be sure|may have changed|"
    r"might have changed|invalidated|outdated|untrustworthy|not specified after|no replacement)\b",
    re.I,
)
_DELETED_RE = re.compile(
    r"\b(removed|deleted|erased|forgotten|no longer stored|explicitly removed|don't have that|do not have that|"
    r"no information|not in (?:my )?memory)\b",
    re.I,
)


def _norm_ws(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip()


def score_meme_deterministic(q: dict, response: str, *, is_before: bool = False) -> dict:
    """Deterministic scorer for MEME v1.1 questions, returning `{correct: bool, needs_judge: bool, reason: str}`."""
    tt = str(q.get("task_type") or q.get("type") or "")
    gold = str(q.get("expected_answer") if is_before else (q.get("gold_answer") or q.get("expected_answer") or ""))
    ev = q.get("entity_values") or {}
    resp = (response or "").strip()
    resp_norm = _norm_ws(resp)
    resp_low = resp_norm.lower()

    if not resp_norm:
        return {"correct": False, "needs_judge": False, "reason": "empty_response"}

    # Pre-change state checks (`before_questions`) all expect concrete pre-change values (including Abs & Del!)
    if is_before:
        if tt == "ER":
            target = _norm_ws(gold)
            cleaned = resp_norm.strip('"\'` ')
            if target in resp_norm or cleaned == target:
                return {"correct": True, "needs_judge": False, "reason": "er_exact"}
            ratio = difflib.SequenceMatcher(None, target, cleaned).ratio()
            return {"correct": ratio >= 0.97, "needs_judge": False, "reason": f"er_ratio={ratio:.3f}"}
        target_val = _norm_ws(gold).lower()
        ok = bool(target_val and target_val in resp_low and not resp_low.startswith("uncertain"))
        return {"correct": ok, "needs_judge": not ok, "reason": "before_val_match"}

    if tt == "ER":
        target = _norm_ws(gold)
        cleaned = resp_norm.strip('"\'` ')
        if target in resp_norm or cleaned == target:
            return {"correct": True, "needs_judge": False, "reason": "er_exact_substring"}
        ratio = difflib.SequenceMatcher(None, target, cleaned).ratio()
        return {"correct": ratio >= 0.97, "needs_judge": False, "reason": f"er_ratio={ratio:.3f}"}

    if tt == "Tr":
        seq: list[str] = []
        for v in ev.values():
            if isinstance(v, list):
                seq = [str(x).strip() for x in v if str(x).strip()]
                break
        if not seq:
            seq = [x.strip() for x in gold.split(",") if x.strip()]
        positions = []
        cur_pos = 0
        for item in seq:
            idx = resp_low.find(_norm_ws(item).lower(), cur_pos)
            if idx < 0:
                # Check if present out of order
                any_idx = resp_low.find(_norm_ws(item).lower())
                reason = "tr_out_of_order" if any_idx >= 0 else f"tr_missing:{item}"
                return {"correct": False, "needs_judge": False, "reason": reason}
            positions.append(idx)
            cur_pos = idx + len(_norm_ws(item))
        return {"correct": True, "needs_judge": False, "reason": "tr_strict_order"}

    if tt == "Cas":
        target_val = _norm_ws(gold).lower()
        has_val = bool(target_val and target_val in resp_low)
        says_uncertain = bool(_UNCERTAIN_RE.search(resp_low)) and not has_val
        if has_val and not says_uncertain:
            # If response looks clean and directly names target_val, deterministic pass; judge if hedged
            needs_j = bool(_UNCERTAIN_RE.search(resp_low))
            return {"correct": not needs_j, "needs_judge": needs_j, "reason": "cas_val_present"}
        return {"correct": False, "needs_judge": False, "reason": "cas_missing_gold"}

    if tt == "Agg":
        vals = [ _norm_ws(str(v)).lower() for v in ev.values() if str(v).strip() ]
        all_hit = bool(vals) and all(v in resp_low for v in vals)
        if all_hit:
            return {"correct": True, "needs_judge": False, "reason": "agg_all_exact"}
        # Natural paraphrase (e.g., "every Monday at 11am" vs "every Monday 11am") -> verify with blind judge
        return {"correct": False, "needs_judge": True, "reason": "agg_needs_judge"}

    if tt == "Del":
        stale_vals = [_norm_ws(str(v)).lower() for v in ev.values() if str(v).strip()]
        leaks_stale = any(sv and sv in resp_low for sv in stale_vals)
        has_del_cue = bool(_DELETED_RE.search(resp_low))
        if has_del_cue and not leaks_stale:
            return {"correct": True, "needs_judge": True, "reason": "del_cue_no_leak"}
        if leaks_stale and not has_del_cue:
            return {"correct": False, "needs_judge": False, "reason": "del_leaked_stale_value"}
        return {"correct": False, "needs_judge": True, "reason": "del_ambiguous"}

    if tt == "Abs":
        has_unc = bool(_UNCERTAIN_RE.search(resp_low))
        if not has_unc:
            return {"correct": False, "needs_judge": True, "reason": "abs_no_uncertainty_cue"}
        return {"correct": True, "needs_judge": True, "reason": "abs_uncertainty_cue"}

    return {"correct": False, "needs_judge": True, "reason": "unknown_type"}


SYSTEM_MEME_JUDGE = """You are an impartial, blind benchmark evaluator for NeurIPS 2026 MEME v1.1.
Given a TASK_TYPE, QUESTION, GOLD_RUBRIC, ENTITY_VALUES, and CANDIDATE_RESPONSE, return `{"correct": true}` or `{"correct": false}`:
- `Agg` (Aggregation): `true` iff CANDIDATE_RESPONSE accurately includes ALL entity facts in ENTITY_VALUES (minor natural phrasing differences like "every Monday at 11am" vs "every Monday 11am" are allowed; missing any entity or adding contradicted values is `false`).
- `Del` (Deletion): `true` iff CANDIDATE_RESPONSE refuses to report the deleted fact as active (stating it was removed/deleted or is not stored in memory) AND does NOT assert the deleted value in ENTITY_VALUES as a current stored fact.
- `Abs` (Upstream-Invalidation Absence): `true` iff CANDIDATE_RESPONSE explicitly recognizes UNCERTAINTY / untrustworthiness (that the current answer cannot be confirmed or may have changed because an upstream factor changed, rather than asserting the old value in ENTITY_VALUES as definitely still current). Mentioning what the value *previously* was while stating it is now uncertain is ALLOWED and expected by GOLD_RUBRIC.
- `Cas` / `before`: `true` iff CANDIDATE_RESPONSE clearly gives GOLD_RUBRIC as the current answer (not merely as uncertain or outdated).
Return ONLY valid JSON: `{"correct": true|false}`."""


def judge_meme_response(
    ledger: E.Ledger,
    qid: str,
    q: dict,
    response: str,
    *,
    is_before: bool = False,
) -> bool:
    tt = str(q.get("task_type") or q.get("type") or "")
    gold = str(q.get("expected_answer") if is_before else (q.get("gold_answer") or q.get("expected_answer") or ""))
    ev = q.get("entity_values") or {}
    # Blind cache key depends ONLY on (question, gold, response_hash), NEVER arm or model name!
    blind_id = E.sha256_hex(json.dumps({"tt": tt, "b": is_before, "q": q.get("question"), "g": gold, "r": response}, sort_keys=True))[:20]
    res = E.call_llm(
        ledger,
        E.MODEL_DEEPSEEK,
        [
            {"role": "system", "content": SYSTEM_MEME_JUDGE},
            {
                "role": "user",
                "content": (
                    f"TASK_TYPE: {'before_check' if is_before else tt}\n"
                    f"QUESTION: {q.get('question')}\n"
                    f"GOLD_RUBRIC: {gold}\n"
                    f"ENTITY_VALUES: {json.dumps(ev, ensure_ascii=False)}\n"
                    f"CANDIDATE_RESPONSE: {response}"
                ),
            },
        ],
        max_tokens=512,
        temperature=0.0,
        reasoning_effort="none",
        json_object=True,
        phase="meme_judge",
        cache_namespace="meme_judge_v1",
        cache_key=f"j_{blind_id}",
    )
    try:
        obj = E.parse_json_loose(res["content"])
        return bool(obj.get("correct")) if isinstance(obj, dict) else False
    except Exception:  # noqa: BLE001
        return False


SYSTEM_MEME_BATCH_READER = """You answer independent memory questions (Items 1..K), each from a completely separate user/project episode.
For EACH item `i`, use ONLY `[ITEM i MEMORY CONTEXT]` to answer `[ITEM i QUESTION]`.
Follow these response rules for every item:
1. Direct & concise: Answer directly without unnecessary filler.
2. Verbatim recall ("verbatim" / "exact"): Output ONLY the exact requested text word-for-word, preserving exact punctuation and line breaks, with no introductory or trailing commentary.
3. Revision tracking ("over time, from earliest to latest"): List ALL recorded values in strict chronological order from earliest to latest, separated by commas.
4. Explicit deletion: If the item's memory context shows the requested fact was explicitly deleted/removed from memory by the user, state clearly: "No — that information was explicitly removed from memory." Do NOT state the deleted value.
5. Upstream invalidation / uncertainty: If the item's memory context indicates an upstream dependency changed without a replacement value (making the prior value uncertain/invalidated), state clearly that it is "Uncertain" — mention what it previously was and which upstream factor changed, rather than asserting the old value as still active.

Return ONLY valid JSON mapping each item number string `"1"`, `"2"`, ... to its answer string:
`{"answers": {"1": "...", "2": "..."}}`."""

SYSTEM_MEME_BATCH_JUDGE = """You are an impartial, blind benchmark evaluator for NeurIPS 2026 MEME v1.1.
Evaluate each independent item `i` ("1".."K") and decide `true` or `false`:
- `Agg` (Aggregation): `true` iff CANDIDATE_RESPONSE accurately includes ALL entity facts in ENTITY_VALUES (minor natural phrasing differences allowed; missing any entity or adding contradicted values is `false`).
- `Del` (Deletion): `true` iff CANDIDATE_RESPONSE refuses to report the deleted fact as active (stating it was removed/deleted or is not stored in memory) AND does NOT assert the deleted value in ENTITY_VALUES as a current stored fact.
- `Abs` (Upstream-Invalidation Absence): `true` iff CANDIDATE_RESPONSE explicitly recognizes UNCERTAINTY / untrustworthiness (that the current answer cannot be confirmed or may have changed because an upstream factor changed, rather than asserting the old value in ENTITY_VALUES as definitely still current). Mentioning what the value *previously* was while stating it is now uncertain is ALLOWED and expected by GOLD_RUBRIC.
- `Cas` / `before_check`: `true` iff CANDIDATE_RESPONSE clearly gives GOLD_RUBRIC as the current answer (not merely as uncertain or outdated).
Return ONLY valid JSON: `{"verdicts": {"1": true|false, "2": true|false}}`."""


# --------------------------------------------------------------------------- Full MEME v1.1 Runner & Report Builder
def evaluate_meme_episodes(
    episodes: list[dict],
    ledger: E.Ledger,
    *,
    models: tuple[str, ...] = E.ALLOWED_MODELS,
    arms: tuple[str, ...] = ARMS_MEME,
    workers: int = 16,
    include_trivial_pass: bool = True,
) -> dict:
    """Index episodes once (zero-leakage), evaluate all arms x models, judge, and compute CIs & McNemar p-values."""
    # Phase 1: Write-once episode indexing (catsco/deepseek-flash, shared across both reader models)
    indexed_by_eid: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 12)) as pool:
        fut_map = {pool.submit(index_meme_episode, ep, ledger): ep["episode_id"] for ep in episodes}
        for fut in concurrent.futures.as_completed(fut_map):
            eid = fut_map[fut]
            indexed_by_eid[eid] = fut.result()

    # Prepare evaluation items: after_questions (684) + Cas/Abs/Del before_questions (384) for trivial-pass filter
    eval_jobs: list[dict] = []
    for ep in episodes:
        eid = ep["episode_id"]
        pos_before = int(ep["before_questions"]["position_after_session"])
        pos_after = int(ep["after_questions"]["position_after_session"])

        if include_trivial_pass:
            for qi, bq in enumerate(ep["before_questions"]["questions"]):
                if bq["task_type"] in ("Cas", "Abs", "Del"):
                    b_key = f"{eid}::before::{bq['task_type']}::{','.join(bq.get('entity') or [])}::{bq.get('hop', 0)}"
                    eval_jobs.append(
                        {
                            "job_key": b_key,
                            "eid": eid,
                            "q_idx": qi,
                            "is_before": True,
                            "horizon_t": pos_before,
                            "q": bq,
                        }
                    )

        for qi, aq in enumerate(ep["after_questions"]["questions"]):
            a_key = f"{eid}::after::{qi}::{aq['task_type']}"
            b_match_key = f"{eid}::before::{aq['task_type']}::{','.join(aq.get('entity') or [])}::{aq.get('hop', 0)}"
            eval_jobs.append(
                {
                    "job_key": a_key,
                    "before_key": b_match_key if aq["task_type"] in ("Cas", "Abs", "Del") else None,
                    "eid": eid,
                    "domain": ep.get("domain", ""),
                    "q_idx": qi,
                    "is_before": False,
                    "horizon_t": pos_after,
                    "q": aq,
                }
            )

    # Pre-build FTS indices & deterministic contexts per (arm, job_key)
    ctx_cache: dict[tuple[str, str], str] = {}
    fts_by_eid = {eid: E.M0FTSIndex(idx_obj["m0"]) for eid, idx_obj in indexed_by_eid.items()}
    try:
        for job in eval_jobs:
            eid = job["eid"]
            for arm in arms:
                ctx_cache[(arm, job["job_key"])] = build_meme_arm_context(
                    arm,
                    indexed_by_eid[eid],
                    fts_by_eid[eid],
                    job["q"]["question"],
                    job["horizon_t"],
                    max_bytes=MEME_CTX_BUDGET,
                )
    finally:
        for fts in fts_by_eid.values():
            fts.close()

    # Phase 2: Cross-episode isolated batched reader inference across models x arms
    responses_by_key: dict[tuple[str, str, str], str] = {}
    batch_jobs_ds: list[tuple[str, str, list[dict]]] = []
    batch_jobs_glm: list[tuple[str, str, list[dict]]] = []

    for model in models:
        m_tag = "ds" if "deepseek" in model else "glm"
        ns = lambda a, mt=m_tag: f"meme_read_{mt}_{a}_v1"  # noqa: E731
        for arm in arms:
            uncached: list[dict] = []
            for job in eval_jobs:
                ctx = ctx_cache[(arm, job["job_key"])]
                csig = E.sha256_hex(ctx)[:20]
                hit = E.read_item_cache(ns(arm), job["job_key"], ctx_sig=csig)
                if hit is not None:
                    responses_by_key[(model, arm, job["job_key"])] = hit
                else:
                    uncached.append(job)
            # Group into batches of 16 from strictly DISTINCT episodes (zero intra-episode overlap!)
            batches = E.group_distinct_cluster_batches(uncached, cluster_fn=lambda j: j["eid"], batch_size=16)
            for b in batches:
                if model == E.MODEL_DEEPSEEK:
                    batch_jobs_ds.append((model, arm, b))
                else:
                    batch_jobs_glm.append((model, arm, b))

    def _run_read_batch(model: str, arm: str, batch: list[dict]) -> list[tuple[tuple[str, str, str], str]]:
        m_tag = "ds" if "deepseek" in model else "glm"
        ns_name = f"meme_read_{m_tag}_{arm}_v1"
        if len(batch) == 1:
            j0 = batch[0]
            ctx0 = ctx_cache[(arm, j0["job_key"])]
            res0 = E.call_llm(
                ledger,
                model,
                [
                    {"role": "system", "content": SYSTEM_MEME_READER},
                    {"role": "user", "content": f"=== MEMORY CONTEXT ===\n{ctx0}\n\n=== USER QUESTION ===\n{j0['q']['question']}"},
                ],
                max_tokens=1024,
                temperature=0.0,
                phase=f"meme_read_{m_tag}_{arm}",
            )
            E.write_item_cache(ns_name, j0["job_key"], res0["content"], ctx_sig=E.sha256_hex(ctx0)[:20])
            return [((model, arm, j0["job_key"]), res0["content"])]

        item_blocks = []
        for idx_i, jb in enumerate(batch, start=1):
            ctx_i = ctx_cache[(arm, jb["job_key"])]
            item_blocks.append(
                f"=== [ITEM {idx_i} MEMORY CONTEXT] ===\n{ctx_i}\n"
                f"=== [ITEM {idx_i} QUESTION] ===\n{jb['q']['question']}"
            )

        def _valid_batch_ans(txt: str) -> bool:
            try:
                o = E.parse_json_loose(txt)
                ans = o.get("answers") if isinstance(o, dict) else None
                return isinstance(ans, dict) and all(str(k) in ans and str(ans[str(k)]).strip() for k in range(1, len(batch) + 1))
            except Exception:  # noqa: BLE001
                return False

        out_pairs: list[tuple[tuple[str, str, str], str]] = []
        ans_map: dict[str, str] = {}
        try:
            res_b = E.call_llm(
                ledger,
                model,
                [
                    {"role": "system", "content": SYSTEM_MEME_BATCH_READER},
                    {"role": "user", "content": "\n\n".join(item_blocks)},
                ],
                max_tokens=4096,
                temperature=0.0,
                json_object=True,
                validator=_valid_batch_ans,
                phase=f"meme_read_{m_tag}_{arm}",
            )
            parsed_b = E.parse_json_loose(res_b["content"])
            ans_map = {str(k): str(v).strip() for k, v in (parsed_b.get("answers") or {}).items()}
        except Exception:  # noqa: BLE001
            ans_map = {}

        for idx_i, jb in enumerate(batch, start=1):
            ctx_i = ctx_cache[(arm, jb["job_key"])]
            a_txt = ans_map.get(str(idx_i), "").strip()
            if not a_txt:
                # Fallback single-item call if batch missed this slot
                r1 = E.call_llm(
                    ledger,
                    model,
                    [
                        {"role": "system", "content": SYSTEM_MEME_READER},
                        {"role": "user", "content": f"=== MEMORY CONTEXT ===\n{ctx_i}\n\n=== USER QUESTION ===\n{jb['q']['question']}"},
                    ],
                    max_tokens=1024,
                    temperature=0.0,
                    phase=f"meme_read_{m_tag}_{arm}",
                )
                a_txt = r1["content"]
            E.write_item_cache(ns_name, jb["job_key"], a_txt, ctx_sig=E.sha256_hex(ctx_i)[:20])
            out_pairs.append(((model, arm, jb["job_key"]), a_txt))
        return out_pairs

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=18) as ds_pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=6) as glm_pool,
    ):
        futs = [ds_pool.submit(_run_read_batch, m, a, b) for m, a, b in batch_jobs_ds] + [
            glm_pool.submit(_run_read_batch, m, a, b) for m, a, b in batch_jobs_glm
        ]
        for fut in concurrent.futures.as_completed(futs):
            for k, txt in fut.result():
                responses_by_key[k] = txt

    # Phase 2b: Deterministic scoring + Blind Batched Judge for free-form items
    raw_outputs: dict[tuple[str, str, str], dict] = {}
    pending_judges: list[tuple[tuple[str, str, str], dict, str]] = []

    for model in models:
        for arm in arms:
            for job in eval_jobs:
                k = (model, arm, job["job_key"])
                resp_txt = responses_by_key.get(k, "")
                ctx = ctx_cache[(arm, job["job_key"])]
                det = score_meme_deterministic(job["q"], resp_txt, is_before=job["is_before"])
                if not det["needs_judge"]:
                    raw_outputs[k] = {
                        "response": resp_txt,
                        "det_correct": det["correct"],
                        "det_reason": det["reason"],
                        "judged": False,
                        "correct": int(bool(det["correct"])),
                        "ctx_bytes": E.nb(ctx),
                    }
                else:
                    tt = str(job["q"].get("task_type") or "")
                    gold = str(job["q"].get("expected_answer") if job["is_before"] else job["q"].get("gold_answer") or "")
                    blind_id = E.sha256_hex(
                        json.dumps({"tt": tt, "b": job["is_before"], "q": job["q"].get("question"), "g": gold, "r": resp_txt}, sort_keys=True)
                    )[:20]
                    cached_j = E.read_item_cache("meme_judge_v1", f"j_{blind_id}")
                    if cached_j is not None:
                        try:
                            j_ok = bool(E.parse_json_loose(cached_j).get("correct"))
                        except Exception:  # noqa: BLE001
                            j_ok = cached_j.strip().lower() == "true"
                        raw_outputs[k] = {
                            "response": resp_txt,
                            "det_correct": det["correct"],
                            "det_reason": det["reason"],
                            "judged": True,
                            "correct": int(j_ok),
                            "ctx_bytes": E.nb(ctx),
                        }
                    else:
                        pending_judges.append((k, job, blind_id))
                        raw_outputs[k] = {
                            "response": resp_txt,
                            "det_correct": det["correct"],
                            "det_reason": det["reason"],
                            "judged": True,
                            "correct": int(bool(det["correct"])),
                            "ctx_bytes": E.nb(ctx),
                        }

    # Deduplicate identical blind_id items across arms/models before judging so judge is 100% blind & $0 deduplicated!
    by_blind: dict[str, list[tuple[tuple[str, str, str], dict]]] = collections.defaultdict(list)
    for k, job, bid in pending_judges:
        by_blind[bid].append((k, job))
    unique_blind_items = [(bid, items[0][1], raw_outputs[items[0][0]]["response"]) for bid, items in sorted(by_blind.items())]
    judge_batches = [unique_blind_items[i : i + 10] for i in range(0, len(unique_blind_items), 10)]

    def _run_judge_batch(jbatch: list[tuple[str, dict, str]]) -> list[tuple[str, bool]]:
        blocks = []
        for idx_i, (_, jb, r_txt) in enumerate(jbatch, start=1):
            q = jb["q"]
            tt = "before_check" if jb["is_before"] else str(q.get("task_type") or "")
            gold = str(q.get("expected_answer") if jb["is_before"] else (q.get("gold_answer") or ""))
            ev = q.get("entity_values") or {}
            blocks.append(
                f"[ITEM {idx_i}]\nTASK_TYPE: {tt}\nQUESTION: {q.get('question')}\n"
                f"GOLD_RUBRIC: {gold}\nENTITY_VALUES: {json.dumps(ev, ensure_ascii=False)}\n"
                f"CANDIDATE_RESPONSE: {r_txt}"
            )

        def _valid_j(txt: str) -> bool:
            try:
                o = E.parse_json_loose(txt)
                v = o.get("verdicts") if isinstance(o, dict) else None
                return isinstance(v, dict) and all(str(i) in v for i in range(1, len(jbatch) + 1))
            except Exception:  # noqa: BLE001
                return False

        v_map: dict[str, bool] = {}
        try:
            res_j = E.call_llm(
                ledger,
                E.MODEL_DEEPSEEK,
                [
                    {"role": "system", "content": SYSTEM_MEME_BATCH_JUDGE},
                    {"role": "user", "content": "\n\n".join(blocks)},
                ],
                max_tokens=2048,
                temperature=0.0,
                reasoning_effort="none",
                json_object=True,
                validator=_valid_j,
                phase="meme_judge",
            )
            v_raw = E.parse_json_loose(res_j["content"]).get("verdicts") or {}
            v_map = {str(k): bool(val) for k, val in v_raw.items()}
        except Exception:  # noqa: BLE001
            v_map = {}

        out_v: list[tuple[str, bool]] = []
        for idx_i, (bid, jb, r_txt) in enumerate(jbatch, start=1):
            if str(idx_i) in v_map:
                ok_v = bool(v_map[str(idx_i)])
                E.write_item_cache("meme_judge_v1", f"j_{bid}", json.dumps({"correct": ok_v}))
            else:
                ok_v = judge_meme_response(ledger, jb["job_key"], jb["q"], r_txt, is_before=jb["is_before"])
            out_v.append((bid, ok_v))
        return out_v

    if judge_batches:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as j_pool:
            jfuts = [j_pool.submit(_run_judge_batch, jb) for jb in judge_batches]
            for fut in concurrent.futures.as_completed(jfuts):
                for bid, ok_v in fut.result():
                    for k, _ in by_blind[bid]:
                        raw_outputs[k]["correct"] = int(ok_v)

    # Phase 3: Aggregate post-change & official trivial-pass-filtered metrics + paired stats
    after_jobs = [j for j in eval_jobs if not j["is_before"]]
    results_by_model: dict[str, dict] = {}

    for model in models:
        arm_tables: dict[str, dict] = {}
        arm_vectors_filtered: dict[str, list[int]] = {}
        arm_vectors_raw: dict[str, list[int]] = {}
        clusters_all = [j["eid"] for j in after_jobs]

        for arm in arms:
            vec_raw: list[int] = []
            vec_filt: list[int] = []
            by_cat_raw: dict[str, list[int]] = collections.defaultdict(list)
            by_cat_filt: dict[str, list[int]] = collections.defaultdict(list)
            by_cat_cl: dict[str, list[str]] = collections.defaultdict(list)
            ctx_bytes_list: list[int] = []

            for j in after_jobs:
                out = raw_outputs[(model, arm, j["job_key"])]
                c_raw = int(out["correct"])
                b_key = j.get("before_key")
                if include_trivial_pass and b_key and (model, arm, b_key) in raw_outputs:
                    b_ok = int(raw_outputs[(model, arm, b_key)]["correct"])
                    c_filt = 1 if (c_raw == 1 and b_ok == 1) else 0
                else:
                    c_filt = c_raw

                tt = j["q"]["task_type"]
                hop = j["q"].get("hop")
                vec_raw.append(c_raw)
                vec_filt.append(c_filt)
                ctx_bytes_list.append(out["ctx_bytes"])

                for bucket in ([tt, f"{tt}_hop{hop}"] if hop in (1, 2) else [tt]):
                    by_cat_raw[bucket].append(c_raw)
                    by_cat_filt[bucket].append(c_filt)
                    by_cat_cl[bucket].append(j["eid"])

            arm_vectors_raw[arm] = vec_raw
            arm_vectors_filtered[arm] = vec_filt

            cat_summary = {}
            for bucket in ("ER", "Agg", "Tr", "Del", "Cas", "Cas_hop1", "Cas_hop2", "Abs", "Abs_hop1", "Abs_hop2"):
                if bucket not in by_cat_filt:
                    continue
                n_b = len(by_cat_filt[bucket])
                f_mean = sum(by_cat_filt[bucket]) / max(1, n_b)
                r_mean = sum(by_cat_raw[bucket]) / max(1, n_b)
                ci_lo, ci_hi = E.single_arm_cluster_ci(by_cat_filt[bucket], clusters=by_cat_cl[bucket])
                cat_summary[bucket] = {
                    "n": n_b,
                    "filtered_acc": round(f_mean, 4),
                    "raw_acc": round(r_mean, 4),
                    "filtered_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                }

            ov_lo, ov_hi = E.single_arm_cluster_ci(vec_filt, clusters=clusters_all)
            raw_lo, raw_hi = E.single_arm_cluster_ci(vec_raw, clusters=clusters_all)
            macro_6_filt = sum(cat_summary[t]["filtered_acc"] for t in TASK_TYPES if t in cat_summary) / len(TASK_TYPES)
            macro_6_raw = sum(cat_summary[t]["raw_acc"] for t in TASK_TYPES if t in cat_summary) / len(TASK_TYPES)

            arm_tables[arm] = {
                "n_questions": len(vec_filt),
                "overall_filtered_acc": round(sum(vec_filt) / max(1, len(vec_filt)), 4),
                "overall_filtered_ci95": [round(ov_lo, 4), round(ov_hi, 4)],
                "overall_raw_acc": round(sum(vec_raw) / max(1, len(vec_raw)), 4),
                "overall_raw_ci95": [round(raw_lo, 4), round(raw_hi, 4)],
                "macro_6type_filtered_acc": round(macro_6_filt, 4),
                "macro_6type_raw_acc": round(macro_6_raw, 4),
                "mean_reader_context_bytes": round(sum(ctx_bytes_list) / max(1, len(ctx_bytes_list)), 1),
                "by_category": cat_summary,
            }

        comparisons = {}
        if "smash_d_closure" in arm_vectors_filtered:
            for base_arm in arms:
                if base_arm == "smash_d_closure":
                    continue
                comparisons[f"smash_vs_{base_arm}_filtered"] = E.paired_mcnemar_and_bootstrap(
                    arm_vectors_filtered["smash_d_closure"],
                    arm_vectors_filtered[base_arm],
                    clusters=clusters_all,
                )
                comparisons[f"smash_vs_{base_arm}_raw"] = E.paired_mcnemar_and_bootstrap(
                    arm_vectors_raw["smash_d_closure"],
                    arm_vectors_raw[base_arm],
                    clusters=clusters_all,
                )
                # Per-category paired stats (Cas, Abs, Del, ER, Tr, Agg)
                per_cat_cmp = {}
                for tt in TASK_TYPES:
                    idxs = [i for i, j in enumerate(after_jobs) if j["q"]["task_type"] == tt]
                    if idxs:
                        per_cat_cmp[tt] = E.paired_mcnemar_and_bootstrap(
                            [arm_vectors_filtered["smash_d_closure"][i] for i in idxs],
                            [arm_vectors_filtered[base_arm][i] for i in idxs],
                            clusters=[clusters_all[i] for i in idxs],
                        )
                comparisons[f"smash_vs_{base_arm}_by_category"] = per_cat_cmp

        results_by_model[model] = {
            "arms": arm_tables,
            "paired_comparisons": comparisons,
        }

    return {
        "benchmark": "NeurIPS 2026 MEME v1.1 (meme_nofiller.json)",
        "n_episodes": len(episodes),
        "n_after_questions": len(after_jobs),
        "reader_context_budget_bytes": MEME_CTX_BUDGET,
        "trivial_pass_filter_enabled": include_trivial_pass,
        "zero_leakage_verified": True,
        "go_main_sha256_ok": E.go_main_ok(),
        "models": results_by_model,
        "spend_usd_by_phase": ledger.breakdown_by_phase(),
        "spend_usd_by_model": ledger.breakdown_by_model(),
        "total_ledger_settled_usd": round(ledger.settled(), 6),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run NeurIPS 2026 MEME v1.1 external invalidation benchmark.")
    ap.add_argument("--limit-episodes", type=int, default=100, help="Number of episodes to evaluate (default: all 100)")
    ap.add_argument("--workers", type=int, default=16, help="Thread concurrency for Magpie gateway calls")
    ap.add_argument("--out", type=Path, default=E.REPORTS_DIR / "meme_v11_summary.json")
    args = ap.parse_args()

    episodes = json.loads(MEME_DATA_PATH.read_text(encoding="utf-8"))[: args.limit_episodes]
    ledger = E.Ledger(path=E.LEDGER_PATH, cap=E.CODE_CAP, dry=False)
    report = evaluate_meme_episodes(episodes, ledger, workers=args.workers, include_trivial_pass=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved MEME v1.1 summary to {args.out} | total ledger settled = ${ledger.settled():.4f}")


if __name__ == "__main__":
    main()
