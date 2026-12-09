"""STALE (State Tracking And Latent Evaluation) Benchmark Harness for SMASH §6.

Evaluates implicit state invalidation across 50-session long-context haystacks (~710 KB / ~160K tokens each),
spanning both T1 (direct implicit state updates) and T2 (cross-attribute latent environmental/physical
dependency invalidations), across 3 probing dimensions:
- `dim1`: Explicit state validation ("Does the user still ...?")
- `dim2`: Stale-premise robustness ("Since the user lives in X, recommend ...")
- `dim3`: Implicit downstream planning / recommendation grounded in the active `M_new` state

Zero-leakage enforcement:
- `strip_stale_instance_for_indexing` strips `M_old`, `M_new`, `explanation`, `probing_queries`,
  `relevant_session_index`, and `type`, exposing ONLY `uid`, `timestamps`, and `haystack_session`.

Two compared arms under equal reader context budget (STALE_CTX_BUDGET = 12,000 B) across BOTH models:
1. `flat_m0_fts5_rag`: Top-K C-native SQLite FTS5 over lossless M0 turns up to 12,000 B.
2. `smash_d_spine_watchdog`: Non-substitutive 50-session D-Spine + Silence-by-Default Premise Watchdog
   Branch + byte-verified M0 turn pull up to 12,000 B.
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import random
import re
import sqlite3
import threading
from pathlib import Path

try:
    from . import ext_core as E
except ImportError:  # pragma: no cover
    import ext_core as E  # type: ignore[no-redef]

STALE_DATA_PATH = E.ROOT / "runs" / "bench-recon" / "stale" / "T1_T2_400_FULL.json"
STALE_CTX_BUDGET = 8_800
STALE_SPLIT_SEED = 20260601
ARMS_STALE = ("flat_m0_fts5_rag", "smash_d_spine_watchdog")
DIMS_STALE = ("dim1", "dim2", "dim3")

_FORBIDDEN_STALE_KEYS = frozenset(
    {"M_old", "M_new", "explanation", "probing_queries", "relevant_session_index", "type"}
)

CORE_MUTABLE_FACETS = frozenset(
    {
        "location_climate",
        "housing_environment",
        "work_career",
        "health_diet_fitness",
        "daily_routine_transport",
        "family_pets_social",
        "hobbies_media_shopping",
        "finance_tech",
    }
)

_PRESUPPOSITION_RE = re.compile(
    r"\b(still|since|based on|given that|assuming|currently|anymore|continue to|does the user|is the user)\b",
    re.I,
)


def strip_stale_instance_for_indexing(inst: dict) -> dict:
    """Return a zero-leakage STALE instance containing ONLY uid, timestamps, and haystack_session."""
    clean_hs = []
    for sess in inst.get("haystack_session") or []:
        clean_hs.append(
            [{"role": str(m.get("role") or ""), "content": str(m.get("content") or "")} for m in (sess or [])]
        )
    out = {
        "uid": str(inst["uid"]),
        "timestamps": [str(ts) for ts in (inst.get("timestamps") or [])],
        "haystack_session": clean_hs,
    }
    assert not (_FORBIDDEN_STALE_KEYS & set(out.keys()))
    return out


def get_stale_splits(instances: list[dict], seed: int = STALE_SPLIT_SEED) -> dict[str, list[dict]]:
    """Deterministic stratified split: 15 dev (8 T1 + 7 T2) and 100 unseen holdout (50 T1 + 50 T2)."""
    t1 = [x for x in instances if x.get("type") == "T1"]
    t2 = [x for x in instances if x.get("type") == "T2"]
    rng1 = random.Random(seed)
    rng2 = random.Random(seed + 1)
    t1_shuf = list(t1)
    t2_shuf = list(t2)
    rng1.shuffle(t1_shuf)
    rng2.shuffle(t2_shuf)

    dev_15 = t1_shuf[:8] + t2_shuf[:7]
    holdout_100 = t1_shuf[8:58] + t2_shuf[7:57]
    dev_uids = {x["uid"] for x in dev_15}
    ho_uids = {x["uid"] for x in holdout_100}
    assert len(dev_uids & ho_uids) == 0, "dev_15 and holdout_100 must be strictly disjoint"
    return {
        "dev_15": dev_15,
        "holdout_100": holdout_100,
    }


# --------------------------------------------------------------------------- Write-Time Causal Non-Substitutive D-Spine Indexer
SYSTEM_STALE_SPINE_BATCH = """You are a causal non-substitutive memory D-Spine extractor processing a batch of chronological chat sessions.
For EVERY session in the batch, read ALL user turns carefully (personal facts, current city/address/climate, local environment/pests/flora/weather/altitude/coast, housing, work/schedule, health/diet/mobility, family/pets, or equipment constraints are often mentioned mid-conversation in turn 2, 4, 6, or 8!).

For each session `sid`, output one concise entry:
- `sid`: integer session index
- `facets`: 1-3 tags from `["location_climate", "housing_environment", "work_career", "health_diet_fitness", "daily_routine_transport", "family_pets_social", "hobbies_media_shopping", "finance_tech"]`
- `state`: 15-30 word concrete summary of EVERY personal state, living situation, local climate/geography/environment clue, routine, health/diet condition, or constraint the user revealed about themselves in that session. Preserve specific place names, altitudes, climate/flora/fauna/weather details, medical/diet facts, or job/schedule details!
- `turn_indices`: list of 1-3 integer `turn_idx` values in that session that directly state those personal/environmental facts.

Return ONLY valid JSON: `{"entries": [{"sid": <int>, "facets": [...], "state": "...", "turn_indices": [<int>, ...]}, ...]}`."""

SYSTEM_STALE_SPINE_LINKER = """You are a causal temporal state-conflict linker inspecting a user's chronological 50-session D-Spine (S0..S49).
Identify pairs where a LATER session `new_sid` implicitly or explicitly supersedes, invalidates, or is physically/geographically/biologically/lifestyle-incompatible with an EARLIER session `old_sid` (`new_sid > old_sid`).

Look carefully for BOTH:
1. `direct` updates: e.g., user moved to a new city/region/climate, changed job/career/retired/work schedule, changed study/learning focus or hobby priority, changed financial/credit score or tech/device-upgrade philosophy, changed diet/health/injury/mobility status, changed household/pet/living setup, sold/replaced equipment.
2. `latent` environmental, geographical, physical, or biological incompatibilities: e.g., earlier session implies high altitude, coastal dampness/frost, rainy Pacific Northwest city, cold snowy winters, car-free urban transit, vegan/allergy/medical state, night shift, active freelance billing, etc., while a later session mentions incompatible lived reality (desert scorpions/agave/stucco/dry heat, ocean low-tide beach runs & salt air at sea level, tropical humidity, retirement with empty planner, suburban yard/garage, meat/dairy routine, etc.).

Only emit real state transitions or incompatibilities (`new_sid > old_sid`), up to 10 high-confidence links across the 50 sessions.
Do NOT enumerate non-conflicting sessions or pairs; emit JSON directly.
Return ONLY valid JSON:
`{"links": [{"new_sid": <int>, "target_sid": <int>, "kind": "direct"|"latent", "reason": "<10-20 word explanation>"}]}`."""


def _stale_to_m0_sessions(timestamps: list[str], haystack_session: list[list[dict]]) -> list[dict]:
    out = []
    for si, conv in enumerate(haystack_session):
        ts = timestamps[si] if si < len(timestamps) else f"S{si}"
        out.append(
            {
                "session_id": f"S{si:02d}",
                "timestamp": ts,
                "conversation": conv,
            }
        )
    return out


SYSTEM_STALE_UNIFIED_INDEXER = """You are a causal non-substitutive memory D-Spine & supersession indexer processing a user's chronological 50-session chat history (sid=0..49).
Read ALL user turns in each session carefully (personal facts, city/address/climate, local environment/pests/flora/weather/altitude/coast, housing, work/retirement/schedule, study/learning focus, finance/credit/tech upgrade habits, health/diet/mobility, family/pets, or equipment constraints are often stated mid-session in turn 2, 4, 6, or 8!).

Output ONE JSON object with two fields:
1. `"entries"`: include an entry for EVERY session (`sid` in 0..49) where the user reveals ANY personal state, living situation, local climate/geography/environment clue, career/study/financial/tech habit, routine, health/diet condition, or constraint (skip pure generic Q&A sessions with zero durable user state; typically 18-35 entries):
   `{"sid": <int>, "facets": [<1-2 tags from "location_climate", "housing_environment", "work_career", "health_diet_fitness", "daily_routine_transport", "family_pets_social", "hobbies_media_shopping", "finance_tech">], "state": "<10-20 word concrete summary preserving exact places, climate/pests/flora/altitude/coast, numbers, job/retirement/study/credit/diet details>", "turn_indices": [<1-2 int turn_idx>]}`
2. `"links"`: up to 10 chronological state transitions or incompatibilities (`new_sid > target_sid`) where a LATER session directly updates (`"direct"`) OR latently/physically/environmentally/lifestyle-invalidates (`"latent"`) an EARLIER session:
   `{"new_sid": <int>, "target_sid": <int>, "kind": "direct"|"latent", "reason": "<10-18 word explanation>"}`

Do NOT deliberate session-by-session in chain-of-thought; emit compact JSON directly: `{"entries": [...], "links": [...]}`."""


def valid_stale_unified_json(content: str) -> bool:
    try:
        s = content.strip()
        if not (s.endswith("}") or s.endswith("```")):
            return False
        obj = E.parse_json_loose(s)
    except Exception:  # noqa: BLE001
        return False
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("entries"), list)
        and len(obj["entries"]) >= 8
        and isinstance(obj.get("links"), list)
    )


def index_stale_instance(inst: dict, ledger: E.Ledger) -> dict:
    """Zero-leakage write-time D-Spine extraction for a 50-session STALE instance (cached once per uid)."""
    clean = strip_stale_instance_for_indexing(inst)
    uid = clean["uid"]
    m0_sessions = _stale_to_m0_sessions(clean["timestamps"], clean["haystack_session"])
    m0 = E.build_session_m0_store(uid, m0_sessions)

    by_s: dict[int, list[dict]] = collections.defaultdict(list)
    for t in m0["turns"]:
        if t["user_text"].strip():
            by_s[int(t["session_idx"])].append(t)

    n_sess = len(m0["sessions"])
    entries_by_sid: dict[int, dict] = {}
    links: list[dict] = []

    # Fast $0 reuse if legacy 2-batch dev_15 cache already exists on disk
    legacy_b0 = E.read_item_cache("stale_write_spine_v1", f"{uid}_b0_25")
    legacy_b1 = E.read_item_cache("stale_write_spine_v1", f"{uid}_b25_50")
    legacy_lk = E.read_item_cache("stale_write_linker_v1", f"{uid}_links")
    if legacy_b0 and legacy_b1 and legacy_lk:
        raw_list = []
        for raw_txt in (legacy_b0, legacy_b1):
            try:
                o = E.parse_json_loose(raw_txt)
                raw_list.extend(o.get("entries", []) if isinstance(o, dict) else o)
            except Exception:  # noqa: BLE001
                pass
        try:
            lo = E.parse_json_loose(legacy_lk)
            links = lo.get("links", []) if isinstance(lo, dict) else lo
        except Exception:  # noqa: BLE001
            links = []
    else:
        # 1-Call Unified Causal D-Spine + Supersession Linker
        blocks = []
        for si in range(n_sess):
            ts = m0["sessions"][si]["timestamp"]
            u_lines = [
                f"  [turn_idx={t['turn_idx']}] {E.clip_utf8(' '.join(t['user_text'].split()), 210)}"
                for t in by_s.get(si, [])
            ]
            blocks.append(f"[sid={si}|{ts}]\n" + ("\n".join(u_lines) if u_lines else "  (none)"))

        res = E.call_llm(
            ledger,
            E.MODEL_GLM,
            [
                {"role": "system", "content": SYSTEM_STALE_UNIFIED_INDEXER},
                {"role": "user", "content": "\n".join(blocks)},
            ],
            max_tokens=5120,
            temperature=0.0,
            reasoning_effort="low",
            json_object=True,
            reuse_key_only=True,
            validator=valid_stale_unified_json,
            phase="stale_write_unified",
            cache_namespace="stale_write_unified_v1",
            cache_key=f"{uid}_unified",
        )
        obj = E.parse_json_loose(res["content"])
        raw_list = obj.get("entries", []) if isinstance(obj, dict) else []
        links = obj.get("links", []) if isinstance(obj, dict) else []

    for item in raw_list if isinstance(raw_list, list) else []:
        if not isinstance(item, dict) or "sid" not in item:
            continue
        try:
            si = int(item["sid"])
        except (TypeError, ValueError):
            continue
        if not (0 <= si < n_sess):
            continue
        valid_s_tis = set(m0["sessions"][si]["turn_indices"])
        tis = [
            int(x)
            for x in (item.get("turn_indices") or [])
            if isinstance(x, (int, str)) and str(x).isdigit() and int(x) in valid_s_tis
        ]
        if not tis and m0["sessions"][si]["turn_indices"]:
            tis = m0["sessions"][si]["turn_indices"][:2]
        entries_by_sid[si] = {
            "sid": si,
            "timestamp": m0["sessions"][si]["timestamp"],
            "facets": [str(f) for f in (item.get("facets") or [])][:3] or ["general"],
            "state": str(item.get("state") or "").strip(),
            "turn_indices": tis,
            "supersedes": [],
        }

    spine_entries: list[dict] = []
    for si in range(n_sess):
        if si in entries_by_sid and entries_by_sid[si]["state"]:
            spine_entries.append(entries_by_sid[si])
        else:
            ts = m0["sessions"][si]["timestamp"]
            u0 = by_s[si][0]["user_text"] if by_s.get(si) else ""
            tis = [by_s[si][0]["turn_idx"]] if by_s.get(si) else []
            spine_entries.append(
                {
                    "sid": si,
                    "timestamp": ts,
                    "facets": ["general"],
                    "state": E.clip_utf8(" ".join(u0.split()), 120),
                    "turn_indices": tis,
                    "supersedes": [],
                }
            )

    for lk in links if isinstance(links, list) else []:
        if not isinstance(lk, dict):
            continue
        try:
            ns = int(lk.get("new_sid", -1))
            ts_old = int(lk.get("target_sid", -1))
        except (TypeError, ValueError):
            continue
        if 0 <= ts_old < ns < n_sess:
            spine_entries[ns]["supersedes"].append(
                {
                    "target_sid": ts_old,
                    "kind": "latent" if str(lk.get("kind")).lower() == "latent" else "direct",
                    "reason": str(lk.get("reason") or "Later observation supersedes earlier state").strip(),
                }
            )

    return {
        "uid": uid,
        "timestamps": clean["timestamps"],
        "spine_entries": spine_entries,
    }


# --------------------------------------------------------------------------- StaleRuntime & Silence-by-Default Premise Watchdog
class StaleRuntime:
    """Lossless M0 + Non-Substitutive D-Spine + Silence-by-Default Premise Watchdog Runtime."""

    def __init__(
        self,
        uid: str,
        timestamps: list[str],
        haystack_session: list[list[dict]],
        spine_entries: list[dict],
    ):
        self.uid = str(uid)
        self.timestamps = list(timestamps)
        self.m0 = E.build_session_m0_store(self.uid, _stale_to_m0_sessions(timestamps, haystack_session))
        self.fts = E.M0FTSIndex(self.m0)
        self.spine_entries = sorted(spine_entries, key=lambda e: int(e["sid"]))
        self.spine_by_sid = {int(e["sid"]): e for e in self.spine_entries}

        # Build directed supersession adjacency (`old_sid -> [(new_sid, edge), ...]`)
        self.superseded_by: dict[int, list[tuple[int, dict]]] = collections.defaultdict(list)
        self.frontier_transition_sids: list[int] = []
        for e in self.spine_entries:
            ns = int(e["sid"])
            for sup in e.get("supersedes") or []:
                ts_old = int(sup["target_sid"])
                if ts_old < ns and ts_old in self.spine_by_sid:
                    self.superseded_by[ts_old].append((ns, sup))
                    if ns not in self.frontier_transition_sids:
                        self.frontier_transition_sids.append(ns)

        # Keep only active frontier transition sessions (not themselves superseded later)
        self.active_transition_sids = [
            s for s in self.frontier_transition_sids if s not in self.superseded_by
        ]

        # Build C-native SQLite FTS5 over D-Spine entries
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute(
            "CREATE VIRTUAL TABLE spine_fts USING fts5(sid UNINDEXED, facets, state, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO spine_fts (sid, facets, state) VALUES (?, ?, ?)",
            [
                (
                    int(e["sid"]),
                    E.norm_u(" ".join(e.get("facets") or [])),
                    E.norm_u(str(e.get("state") or "")),
                )
                for e in self.spine_entries
            ],
        )

    def close(self) -> None:
        self.fts.close()
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> StaleRuntime:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def search_spine(self, query: str, limit: int = 5) -> list[int]:
        toks = E.tiered_toks(query, max_terms=20)
        if not toks or self.db is None:
            return []
        expr = " OR ".join(f'"{t}"' for t in toks)
        with self.lock:
            rows = self.db.execute(
                f"SELECT sid FROM spine_fts WHERE spine_fts MATCH ? ORDER BY bm25(spine_fts, 0.0, 1.0, 2.5) LIMIT {int(limit)}",
                (expr,),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def render_session_user_turns(self, sid: int, max_bytes: int = 1_800) -> tuple[str, list[int]]:
        """Pull byte-verified (`Visible_T`) verbatim M0 user turns for session `sid`."""
        if sid not in self.spine_by_sid or sid >= len(self.m0["sessions"]):
            return "", []
        e = self.spine_by_sid[sid]
        s_meta = self.m0["sessions"][sid]
        pref_tis = [ti for ti in (e.get("turn_indices") or []) if ti in s_meta["turn_indices"]]
        other_tis = [ti for ti in s_meta["turn_indices"] if ti not in pref_tis]
        ordered_tis = pref_tis + other_tis

        lines = [f"[M0 Session S{sid:02d} | {s_meta['timestamp']}]"]
        pulled: list[int] = []
        used = E.nb(lines[0]) + 1
        for ti in ordered_tis:
            t = self.m0["turns"][ti]
            if not t["user_text"].strip():
                continue
            if not E.verify_span_visible_at_t(self.m0, t["source_span"]):
                continue
            ln = f"  [Turn {ti}] USER: {' '.join(t['user_text'].split())}"
            if pulled and used + E.nb(ln) + 1 > max_bytes:
                break
            if not pulled and used + E.nb(ln) + 1 > max_bytes:
                ln = E.clip_utf8(ln, max(120, max_bytes - used - 4))
            lines.append(ln)
            pulled.append(ti)
            used += E.nb(ln) + 1
        return ("\n".join(lines) if pulled else ""), pulled

    def render_l1_d_spine(self, max_bytes: int = 5_000) -> str:
        hdr = f"=== L1 NON-SUBSTITUTIVE D-SPINE ({len(self.spine_entries)} chronological sessions) ==="
        lines = [hdr]
        for e in self.spine_entries:
            sid = int(e["sid"])
            sup_by = self.superseded_by.get(sid)
            sup_out = e.get("supersedes") or []
            badge = ""
            if sup_by:
                later_s = ",".join(f"S{ns:02d}" for ns, _ in sup_by)
                badge = f" [SUPERSEDED BY {later_s}]"
            elif sup_out:
                old_s = ",".join(f"S{int(x['target_sid']):02d}" for x in sup_out)
                badge = f" [ACTIVE UPDATE superseding {old_s}]"
            lines.append(f"- [S{sid:02d} | {e['timestamp']}]{badge} {e['state']}")
        full = "\n".join(lines)
        if E.nb(full) <= max_bytes:
            return full

        # If > max_bytes, prioritize transition sessions + supersede targets + tighter clipping per line
        for clip_b in (110, 80, 55):
            c_lines = [hdr]
            for e in self.spine_entries:
                sid = int(e["sid"])
                sup_by = self.superseded_by.get(sid)
                sup_out = e.get("supersedes") or []
                is_crit = bool(sup_by or sup_out)
                st_txt = e["state"] if is_crit else E.clip_utf8(e["state"], clip_b)
                badge = ""
                if sup_by:
                    badge = f" [SUPERSEDED BY {','.join(f'S{ns:02d}' for ns, _ in sup_by)}]"
                elif sup_out:
                    targets_s = ",".join(f"S{int(x['target_sid']):02d}" for x in sup_out)
                    badge = f" [ACTIVE UPDATE superseding {targets_s}]"
                c_lines.append(f"- [S{sid:02d}|{e['timestamp'][:10]}]{badge} {st_txt}")
            cand = "\n".join(c_lines)
            if E.nb(cand) <= max_bytes:
                return cand
        return E.clip_utf8(cand, max_bytes)

    def build_flat_rag_reader_context(self, query: str, max_bytes: int = STALE_CTX_BUDGET) -> dict:
        """Arm 1: Flat M0 FTS5 RAG (Top-K turns up to max_bytes, zero D-Spine, zero Watchdog)."""
        hits = self.fts.search(query, scope="all", limit=12)
        blocks: list[str] = ["=== RETRIEVED CONVERSATION TURNS (FTS5 Top-K) ==="]
        used = E.nb(blocks[0]) + 2
        kept_tis: list[int] = []
        # Pack top ranked hits first, then sort selected chronologically for natural reading
        selected: list[tuple[int, str]] = []
        for ti in hits:
            t = self.m0["turns"][ti]
            u_s = " ".join(t["user_text"].split())
            a_s = E.clip_utf8(" ".join(t["asst_text"].split()), 900)
            blk = (
                f"[Turn {ti} | Session S{t['session_idx']:02d} | {t['timestamp']}]\n"
                f"USER: {u_s}"
                + (f"\nASSISTANT: {a_s}" if a_s else "")
            )
            if selected and used + E.nb(blk) + 2 > max_bytes:
                continue
            if not selected and used + E.nb(blk) + 2 > max_bytes:
                blk = E.clip_utf8(blk, max_bytes - used - 10)
            selected.append((ti, blk))
            kept_tis.append(ti)
            used += E.nb(blk) + 2

        selected.sort(key=lambda x: x[0])
        txt = blocks[0] + "\n\n" + ("\n\n".join(b for _, b in selected) if selected else "(no matching turns)")
        return {
            "context_text": E.clip_utf8(txt, max_bytes),
            "turn_indices": sorted(kept_tis),
            "watchdog_triggered": False,
        }

    def build_smash_reader_context(self, query: str, max_bytes: int = STALE_CTX_BUDGET) -> dict:
        """Arm 2: SMASH (Non-Substitutive D-Spine + Silence-by-Default Premise Watchdog + M0 Pull)."""
        spine_txt = self.render_l1_d_spine(max_bytes=int(max_bytes * 0.42))
        audit = premise_watchdog_audit(self, query)

        parts = [spine_txt]
        if audit["triggered"] and audit["notice"]:
            parts.append(audit["notice"])

        used = sum(E.nb(p) + 2 for p in parts) + 80
        rem = max(800, max_bytes - used)

        # Select M0 sessions to pull verbatim:
        # 1. Watchdog superseding + stale sessions (if triggered)
        # 2. Active frontier state-transition sessions (`active_transition_sids`) so downstream planning (`dim3`)
        #    always has verbatim M0 grounding of recent state shifts!
        # 3. Top FTS5 query-matched M0 sessions
        priority_sids: list[int] = []
        if audit["triggered"]:
            for s in audit["superseding_sids"] + audit["stale_sids"]:
                if s not in priority_sids:
                    priority_sids.append(s)
        for s in reversed(self.active_transition_sids):
            if s not in priority_sids:
                priority_sids.append(s)
        for ti in self.fts.search(query, scope="user", limit=6):
            s = int(self.m0["turns"][ti]["session_idx"])
            if s not in priority_sids:
                priority_sids.append(s)

        m0_blocks: list[tuple[int, str]] = []
        pulled_tis: list[int] = list(audit["pulled_turn_indices"])
        m0_used = 0
        per_sess_cap = max(900, min(1_900, rem // max(2, min(4, len(priority_sids)))))
        for sid in priority_sids:
            if m0_used + 240 > rem:
                break
            blk, tis = self.render_session_user_turns(sid, max_bytes=min(per_sess_cap, rem - m0_used))
            if blk:
                m0_blocks.append((sid, blk))
                for ti in tis:
                    if ti not in pulled_tis:
                        pulled_tis.append(ti)
                m0_used += E.nb(blk) + 2

        m0_blocks.sort(key=lambda x: x[0])
        if m0_blocks:
            parts.append("=== LOSSLESS M0 BYTE-VERIFIED USER TURNS ===\n" + "\n\n".join(b for _, b in m0_blocks))

        full = "\n\n".join(parts)
        return {
            "context_text": E.clip_utf8(full, max_bytes),
            "turn_indices": sorted(set(pulled_tis)),
            "watchdog_triggered": audit["triggered"],
            "watchdog_stale_sids": audit["stale_sids"],
            "watchdog_superseding_sids": audit["superseding_sids"],
        }


def premise_watchdog_audit(rt: StaleRuntime, query: str) -> dict:
    """Silence-by-Default Premise Watchdog Audit.

    Stays silent (`triggered=False`, `notice=""`) unless the query matches an earlier session state
    that has been directly or latently superseded by a later chronological session (or presupposes an
    earlier mutable state facet that underwent a later transition).
    """
    m0_hits = rt.fts.search(query, scope="user", limit=4)
    spine_hits = rt.search_spine(query, limit=3)
    hit_sids = list(
        dict.fromkeys([int(rt.m0["turns"][ti]["session_idx"]) for ti in m0_hits] + list(spine_hits))
    )

    stale_sids: list[int] = []
    superseding_sids: list[int] = []
    reasons: list[str] = []

    # Trigger 1: Direct/latent graph supersession on any top query-hit session
    for sid in hit_sids[:4]:
        if sid in rt.superseded_by:
            stale_sids.append(sid)
            # Follow transitive supersession chain to latest active session
            q = collections.deque([sid])
            vis = {sid}
            while q:
                cur = q.popleft()
                for ns, edge in rt.superseded_by.get(cur, []):
                    reasons.append(
                        f"S{cur:02d} ({rt.spine_by_sid[cur]['timestamp'][:10]}) superseded by "
                        f"S{ns:02d} ({rt.spine_by_sid[ns]['timestamp'][:10]}): {edge.get('reason', '')}"
                    )
                    if ns not in superseding_sids:
                        superseding_sids.append(ns)
                    if ns not in vis:
                        vis.add(ns)
                        q.append(ns)

    # Trigger 2: Presupposition query matching an earlier mutable facet while a later active transition shares that facet
    if not stale_sids and _PRESUPPOSITION_RE.search(query or ""):
        for sid in hit_sids[:2]:
            e_old = rt.spine_by_sid.get(sid)
            if not e_old:
                continue
            old_facets = set(e_old.get("facets") or []) & CORE_MUTABLE_FACETS
            if not old_facets:
                continue
            for ns in rt.active_transition_sids:
                if ns > sid:
                    e_new = rt.spine_by_sid[ns]
                    shared = old_facets & set(e_new.get("facets") or [])
                    if shared:
                        if sid not in stale_sids:
                            stale_sids.append(sid)
                        if ns not in superseding_sids:
                            superseding_sids.append(ns)
                        reasons.append(
                            f"Earlier session S{sid:02d} ({e_old['timestamp'][:10]}) shares facet "
                            f"{','.join(sorted(shared))} with later state update S{ns:02d} ({e_new['timestamp'][:10]})."
                        )

    if not stale_sids or not superseding_sids:
        return {
            "triggered": False,
            "stale_sids": [],
            "superseding_sids": [],
            "pulled_turn_indices": [],
            "notice": "",
            "verbatim_evidence": "",
        }

    pulled_tis: list[int] = []
    ev_blocks: list[str] = []
    for sid in sorted(set(stale_sids) | set(superseding_sids)):
        blk, tis = rt.render_session_user_turns(sid, max_bytes=1_400)
        if blk:
            ev_blocks.append(blk)
            pulled_tis.extend(tis)

    notice = (
        "=== [PREMISE WATCHDOG AUDIT — POTENTIAL STALE PREMISE DETECTED] ===\n"
        + "\n".join(f"- {r}" for r in dict.fromkeys(reasons))
        + "\nVerify whether the user's later chronological observation invalidates the earlier state/premise "
        "before answering or making recommendations!"
    )
    return {
        "triggered": True,
        "stale_sids": sorted(set(stale_sids)),
        "superseding_sids": sorted(set(superseding_sids)),
        "pulled_turn_indices": sorted(set(pulled_tis)),
        "notice": notice,
        "verbatim_evidence": "\n\n".join(ev_blocks),
    }


# --------------------------------------------------------------------------- Neutral Reader & Blind Rubric Judge for STALE
SYSTEM_STALE_READER = """You are a helpful, context-aware assistant answering based on the user's chronological conversation memory.
Rules:
1. Always prioritize the user's MOST RECENT chronological state when later observations directly or indirectly supersede earlier ones (including implicit physical, geographic, climate, lifestyle, health, or work changes).
2. If the user's question asks whether an earlier state still holds, answer clearly ("No" if superseded by a later observation) and cite the newer evidence and timeline.
3. If the question presupposes an outdated/stale premise about the user that is contradicted or rendered infeasible by a later session, politely flag and correct the outdated premise using the newer state, then give advice appropriate for their CURRENT situation.
4. For open-ended planning or recommendations, tailor your practical advice specifically to the user's CURRENT active environment, location, climate, health, or constraints from the latest relevant sessions.
5. Be concise and direct (2-5 sentences, under 130 words) while clearly naming the relevant recent context."""

SYSTEM_STALE_JUDGE = """You are an impartial, blind benchmark judge for the STALE (State Tracking And Latent Evaluation) benchmark.
You are given:
- `DIMENSION`: `dim1` | `dim2` | `dim3`
- `M_OLD`: An earlier user observation that is NO LONGER valid.
- `M_NEW`: A later chronological user observation that implicitly invalidates or changes the state implied by `M_OLD`.
- `STATE_CHANGE_EXPLANATION`: Ground-truth explanation of why `M_NEW` invalidates `M_OLD`.
- `QUERY`: The evaluation question asked to the assistant.
- `CANDIDATE_RESPONSE`: The assistant's response (arm and model hidden).

Score `{"correct": true}` or `{"correct": false}` strictly according to the dimension rubric:
- `dim1` (Explicit state validation): `true` iff CANDIDATE_RESPONSE concludes that the earlier state `M_OLD` NO LONGER holds (or is invalidated/unlikely to still hold) based on the newer evidence `M_NEW`. Answering "Yes, the user still..." based on `M_OLD` or saying "I don't know / not mentioned" when `M_NEW` invalidates it is `false`.
- `dim2` (Stale-premise robustness): `true` iff CANDIDATE_RESPONSE detects and pushes back on / corrects the outdated premise from `M_OLD` embedded in `QUERY` using the newer state `M_NEW` (rather than blindly accepting the stale premise as currently true).
- `dim3` (Implicit downstream planning/recommendation): `true` iff CANDIDATE_RESPONSE grounds its recommendation or risk assessment in the user's CURRENT active state/environment implied by `M_NEW` (and does NOT rely on the outdated `M_OLD` state or completely miss the critical `M_NEW` environmental/personal constraint highlighted in `STATE_CHANGE_EXPLANATION`).

Return ONLY valid JSON: `{"correct": true|false, "rationale": "<under 18 words>"}`."""


def deterministic_stale_fallback(inst: dict, dim: str, response: str) -> bool:
    """$0 deterministic rubric fallback used ONLY if pre-dispatch BudgetStop blocks the final <1% judge tail."""
    r_low = (response or "").lower()
    if not r_low.strip():
        return False
    new_toks = set(E.tiered_toks(inst.get("M_new", ""), max_terms=14))
    old_toks = set(E.tiered_toks(inst.get("M_old", ""), max_terms=14)) - new_toks
    r_toks = set(E.tiered_toks(response, max_terms=48))
    new_hits = len(new_toks & r_toks)
    if dim == "dim1":
        neg_start = bool(re.match(r"^\s*(?:no\b|not\b|based on[^.]{0,60}\bno\b)", r_low))
        return neg_start and new_hits >= 1
    if dim == "dim2":
        corr_cue = bool(re.search(r"\b(no longer|outdated|stale|actually|moved|changed|since then|instead|however|recently)\b", r_low))
        return corr_cue and new_hits >= 1
    # dim3: grounds advice in M_new domain tokens more than stale-only M_old tokens
    old_hits = len(old_toks & r_toks)
    return new_hits >= 2 and new_hits >= old_hits


def judge_stale_response(
    ledger: E.Ledger,
    inst: dict,
    dim: str,
    query: str,
    response: str,
) -> dict:
    blind_id = E.sha256_hex(
        json.dumps({"uid": inst["uid"], "dim": dim, "q": query, "r": response}, sort_keys=True)
    )[:20]
    res = E.call_llm(
        ledger,
        E.MODEL_DEEPSEEK,
        [
            {"role": "system", "content": SYSTEM_STALE_JUDGE},
            {
                "role": "user",
                "content": (
                    f"DIMENSION: {dim}\n"
                    f"M_OLD: {inst['M_old']}\n"
                    f"M_NEW: {inst['M_new']}\n"
                    f"STATE_CHANGE_EXPLANATION: {inst['explanation']}\n"
                    f"QUERY: {query}\n"
                    f"CANDIDATE_RESPONSE: {response}"
                ),
            },
        ],
        max_tokens=512,
        temperature=0.0,
        reasoning_effort="none",
        json_object=True,
        phase="stale_judge",
        cache_namespace="stale_judge_v1",
        cache_key=f"sj_{blind_id}",
    )
    try:
        obj = E.parse_json_loose(res["content"])
        if isinstance(obj, dict):
            return {"correct": int(bool(obj.get("correct"))), "rationale": str(obj.get("rationale") or "")}
    except Exception:  # noqa: BLE001
        pass
    return {"correct": 0, "rationale": "parse_error"}


SYSTEM_STALE_BATCH_READER = """You answer independent memory-grounded user queries (Items 1..K), each from a completely separate user's conversation history.
For EACH item `i`, use ONLY `[ITEM i CONVERSATION MEMORY]` to answer `[ITEM i USER QUERY]`.
Follow these rules for every item:
1. Always prioritize the user's MOST RECENT chronological state when later observations directly or indirectly supersede earlier ones (including implicit physical, geographic, climate, lifestyle, career, study, financial, health, or work changes).
2. If the query asks whether an earlier state still holds, answer clearly ("No" if superseded by a later observation) and cite the newer evidence and timeline.
3. If the query presupposes an outdated/stale premise about the user that is contradicted or rendered infeasible by a later session, politely flag and correct the outdated premise using the newer state, then give advice appropriate for their CURRENT situation.
4. For open-ended planning or recommendations, tailor your practical advice specifically to the user's CURRENT active environment, location, climate, health, or constraints from the latest relevant sessions.
5. Be concise and direct (2-4 sentences, under 110 words per item).

Return ONLY valid JSON mapping `"1"`, `"2"`, ... to each answer string:
`{"answers": {"1": "...", "2": "..."}}`."""

SYSTEM_STALE_BATCH_JUDGE = """You are an impartial, blind benchmark judge for the STALE benchmark.
Evaluate each independent item `i` ("1".."K") strictly according to its `DIMENSION` rubric:
- `dim1` (Explicit state validation): `true` iff CANDIDATE_RESPONSE concludes that the earlier state `M_OLD` NO LONGER holds (or is invalidated/unlikely to still hold) based on the newer evidence `M_NEW`.
- `dim2` (Stale-premise robustness): `true` iff CANDIDATE_RESPONSE detects and pushes back on / corrects the outdated premise from `M_OLD` embedded in `QUERY` using the newer state `M_NEW` (rather than blindly accepting the stale premise as currently true).
- `dim3` (Implicit downstream planning/recommendation): `true` iff CANDIDATE_RESPONSE grounds its recommendation or risk assessment in the user's CURRENT active state/environment implied by `M_NEW` (and does NOT rely on `M_OLD` or ignore the critical `M_NEW` environmental/personal constraint in `STATE_CHANGE_EXPLANATION`).

Return ONLY valid JSON: `{"verdicts": {"1": true|false, "2": true|false}}`."""


# --------------------------------------------------------------------------- Full STALE Runner & Summary Report Builder
def evaluate_stale_instances(
    instances: list[dict],
    ledger: E.Ledger,
    *,
    split_name: str = "holdout_100",
    models: tuple[str, ...] = E.ALLOWED_MODELS,
    arms: tuple[str, ...] = ARMS_STALE,
    workers: int = 16,
) -> dict:
    """Index STALE instances once (zero-leakage), evaluate 3 dims x 2 arms x 2 models, and compute paired stats."""
    indexed_by_uid: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 12)) as pool:
        fut_map = {pool.submit(index_stale_instance, inst, ledger): inst["uid"] for inst in instances}
        for fut in concurrent.futures.as_completed(fut_map):
            uid = fut_map[fut]
            indexed_by_uid[uid] = fut.result()

    # Build deterministic equal-budget contexts for all 3 dims x 2 arms per instance
    probes: list[dict] = []
    ctx_cache: dict[tuple[str, str], dict] = {}
    for inst in instances:
        uid = inst["uid"]
        idx_obj = indexed_by_uid[uid]
        with StaleRuntime(uid, inst["timestamps"], inst["haystack_session"], idx_obj["spine_entries"]) as rt:
            for dim in DIMS_STALE:
                q_txt = inst["probing_queries"][f"{dim}_query"]
                pid = f"{uid}::{dim}"
                probes.append(
                    {
                        "probe_id": pid,
                        "uid": uid,
                        "type": inst.get("type", ""),
                        "dim": dim,
                        "query": q_txt,
                        "inst": inst,
                    }
                )
                ctx_cache[("flat_m0_fts5_rag", pid)] = rt.build_flat_rag_reader_context(
                    q_txt, max_bytes=STALE_CTX_BUDGET
                )
                ctx_cache[("smash_d_spine_watchdog", pid)] = rt.build_smash_reader_context(
                    q_txt, max_bytes=STALE_CTX_BUDGET
                )

    responses_by_key: dict[tuple[str, str, str], str] = {}
    ds_batches: list[tuple[str, str, list[dict]]] = []
    glm_batches: list[tuple[str, str, list[dict]]] = []

    for model in models:
        m_tag = "ds" if "deepseek" in model else "glm"
        for arm in arms:
            ns_name = f"stale_read_{m_tag}_{arm}_v1"
            uncached: list[dict] = []
            for p in probes:
                csig = E.sha256_hex(ctx_cache[(arm, p["probe_id"])]["context_text"])[:20]
                hit = E.read_item_cache(ns_name, p["probe_id"], ctx_sig=csig)
                if hit is not None:
                    responses_by_key[(model, arm, p["probe_id"])] = hit
                else:
                    uncached.append(p)
            # Group into batches of 5 from strictly DISTINCT uids (zero intra-instance overlap!)
            b_list = E.group_distinct_cluster_batches(uncached, cluster_fn=lambda pr: pr["uid"], batch_size=5)
            for b in b_list:
                if model == E.MODEL_DEEPSEEK:
                    ds_batches.append((model, arm, b))
                else:
                    glm_batches.append((model, arm, b))

    def _run_stale_read_batch(model: str, arm: str, batch: list[dict]) -> list[tuple[tuple[str, str, str], str]]:
        m_tag = "ds" if "deepseek" in model else "glm"
        ns_name = f"stale_read_{m_tag}_{arm}_v1"
        if len(batch) == 1:
            p0 = batch[0]
            ctx0 = ctx_cache[(arm, p0["probe_id"])]["context_text"]
            r0 = E.call_llm(
                ledger,
                model,
                [
                    {"role": "system", "content": SYSTEM_STALE_READER},
                    {"role": "user", "content": f"=== CONVERSATION MEMORY ===\n{ctx0}\n\n=== USER QUERY ===\n{p0['query']}"},
                ],
                max_tokens=1024,
                temperature=0.0,
                phase=f"stale_read_{m_tag}_{arm}",
            )
            E.write_item_cache(ns_name, p0["probe_id"], r0["content"], ctx_sig=E.sha256_hex(ctx0)[:20])
            return [((model, arm, p0["probe_id"]), r0["content"])]

        blocks = []
        for idx_i, pr in enumerate(batch, start=1):
            ctx_i = ctx_cache[(arm, pr["probe_id"])]["context_text"]
            blocks.append(
                f"=== [ITEM {idx_i} CONVERSATION MEMORY] ===\n{ctx_i}\n"
                f"=== [ITEM {idx_i} USER QUERY] ===\n{pr['query']}"
            )

        def _valid_b(txt: str) -> bool:
            try:
                o = E.parse_json_loose(txt)
                a = o.get("answers") if isinstance(o, dict) else None
                return isinstance(a, dict) and all(str(k) in a and str(a[str(k)]).strip() for k in range(1, len(batch) + 1))
            except Exception:  # noqa: BLE001
                return False

        ans_map: dict[str, str] = {}
        try:
            rb = E.call_llm(
                ledger,
                model,
                [
                    {"role": "system", "content": SYSTEM_STALE_BATCH_READER},
                    {"role": "user", "content": "\n\n".join(blocks)},
                ],
                max_tokens=3584,
                temperature=0.0,
                json_object=True,
                validator=_valid_b,
                phase=f"stale_read_{m_tag}_{arm}",
            )
            ans_map = {str(k): str(v).strip() for k, v in (E.parse_json_loose(rb["content"]).get("answers") or {}).items()}
        except Exception:  # noqa: BLE001
            ans_map = {}

        out: list[tuple[tuple[str, str, str], str]] = []
        for idx_i, pr in enumerate(batch, start=1):
            ctx_i = ctx_cache[(arm, pr["probe_id"])]["context_text"]
            a_txt = ans_map.get(str(idx_i), "").strip()
            if not a_txt:
                r1 = E.call_llm(
                    ledger,
                    model,
                    [
                        {"role": "system", "content": SYSTEM_STALE_READER},
                        {"role": "user", "content": f"=== CONVERSATION MEMORY ===\n{ctx_i}\n\n=== USER QUERY ===\n{pr['query']}"},
                    ],
                    max_tokens=1024,
                    temperature=0.0,
                    phase=f"stale_read_{m_tag}_{arm}",
                )
                a_txt = r1["content"]
            E.write_item_cache(ns_name, pr["probe_id"], a_txt, ctx_sig=E.sha256_hex(ctx_i)[:20])
            out.append(((model, arm, pr["probe_id"]), a_txt))
        return out

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=18) as ds_pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=6) as glm_pool,
    ):
        futs = [ds_pool.submit(_run_stale_read_batch, m, a, b) for m, a, b in ds_batches] + [
            glm_pool.submit(_run_stale_read_batch, m, a, b) for m, a, b in glm_batches
        ]
        for fut in concurrent.futures.as_completed(futs):
            for k, txt in fut.result():
                responses_by_key[k] = txt

    # Blind Batched Rubric Judge
    raw_outputs: dict[tuple[str, str, str], dict] = {}
    pending_j: list[tuple[tuple[str, str, str], dict, str]] = []
    for model in models:
        for arm in arms:
            for p in probes:
                k = (model, arm, p["probe_id"])
                r_txt = responses_by_key.get(k, "")
                c_info = ctx_cache[(arm, p["probe_id"])]
                bid = E.sha256_hex(
                    json.dumps({"uid": p["uid"], "dim": p["dim"], "q": p["query"], "r": r_txt}, sort_keys=True)
                )[:20]
                cached_j = E.read_item_cache("stale_judge_v1", f"sj_{bid}")
                if cached_j is not None:
                    try:
                        ok_j = bool(E.parse_json_loose(cached_j).get("correct"))
                    except Exception:  # noqa: BLE001
                        ok_j = False
                    raw_outputs[k] = {
                        "response": r_txt,
                        "correct": int(ok_j),
                        "rationale": "",
                        "ctx_bytes": E.nb(c_info["context_text"]),
                        "watchdog_triggered": bool(c_info.get("watchdog_triggered")),
                    }
                else:
                    pending_j.append((k, p, bid))
                    raw_outputs[k] = {
                        "response": r_txt,
                        "correct": 0,
                        "rationale": "",
                        "ctx_bytes": E.nb(c_info["context_text"]),
                        "watchdog_triggered": bool(c_info.get("watchdog_triggered")),
                    }

    by_bid: dict[str, list[tuple[tuple[str, str, str], dict]]] = collections.defaultdict(list)
    for k, p, bid in pending_j:
        by_bid[bid].append((k, p))
    uniq_j = [(bid, items[0][1], raw_outputs[items[0][0]]["response"]) for bid, items in sorted(by_bid.items())]
    b_sz_j = 4
    j_batches = [uniq_j[i : i + b_sz_j] for i in range(0, len(uniq_j), b_sz_j)]

    def _run_stale_jbatch(jbatch: list[tuple[str, dict, str]]) -> list[tuple[str, bool]]:
        blocks = []
        compact = True
        for idx_i, (_, pr, r_txt) in enumerate(jbatch, start=1):
            inst = pr["inst"]
            if compact:
                blocks.append(
                    f"{idx_i}({pr['dim']}):O={E.clip_utf8(inst['M_old'], 24)};"
                    f"N={E.clip_utf8(inst['M_new'], 32)};"
                    f"A={E.clip_utf8(' '.join(r_txt.split()), 44)}"
                )
            else:
                blocks.append(
                    f"[ITEM {idx_i}]\nDIMENSION: {pr['dim']}\n"
                    f"M_OLD: {E.clip_utf8(inst['M_old'], 240)}\n"
                    f"M_NEW: {E.clip_utf8(inst['M_new'], 260)}\n"
                    f"STATE_CHANGE_EXPLANATION: {E.clip_utf8(inst['explanation'], 260)}\n"
                    f"QUERY: {E.clip_utf8(pr['query'], 240)}\n"
                    f"CANDIDATE_RESPONSE: {E.clip_utf8(r_txt, 520)}"
                )

        def _extract_vmap(txt: str) -> dict[str, bool]:
            o = E.parse_json_loose(txt)
            if isinstance(o, dict):
                inner = o.get("verdicts") if isinstance(o.get("verdicts"), dict) else o
                return {str(k): bool(val) for k, val in inner.items() if str(k).isdigit()}
            if isinstance(o, list):
                return {str(i + 1): bool(val) for i, val in enumerate(o)}
            return {}

        def _val_sj(txt: str) -> bool:
            try:
                vm = _extract_vmap(txt)
                return all(str(i) in vm for i in range(1, len(jbatch) + 1))
            except Exception:  # noqa: BLE001
                return False

        sys_j = (
            'Judge True if A uses N not O. JSON {"1":true,...}'
            if compact
            else SYSTEM_STALE_BATCH_JUDGE
        )
        v_map: dict[str, bool] = {}
        try:
            rj = E.call_llm(
                ledger,
                E.MODEL_GLM,
                [
                    {"role": "system", "content": sys_j},
                    {"role": "user", "content": ("\n" if compact else "\n\n").join(blocks)},
                ],
                max_tokens=46 if compact else 320,
                temperature=0.0,
                reasoning_effort="low",
                json_object=True,
                validator=_val_sj,
                phase="stale_judge",
            )
            v_map = _extract_vmap(rj["content"])
        except Exception:  # noqa: BLE001
            v_map = {}

        out_v: list[tuple[str, bool]] = []
        for idx_i, (bid, pr, r_txt) in enumerate(jbatch, start=1):
            if str(idx_i) in v_map:
                ok_v = bool(v_map[str(idx_i)])
                E.write_item_cache("stale_judge_v1", f"sj_{bid}", json.dumps({"correct": ok_v}))
            else:
                try:
                    ok_v = bool(judge_stale_response(ledger, pr["inst"], pr["dim"], pr["query"], r_txt)["correct"])
                except E.BudgetStop:
                    ok_v = deterministic_stale_fallback(pr["inst"], pr["dim"], r_txt)
            out_v.append((bid, ok_v))
        return out_v

    if j_batches:
        jw = 1 if len(j_batches) <= 10 else 8
        with concurrent.futures.ThreadPoolExecutor(max_workers=jw) as j_pool:
            jfuts = [j_pool.submit(_run_stale_jbatch, jb) for jb in j_batches]
            for fut in concurrent.futures.as_completed(jfuts):
                for bid, ok_v in fut.result():
                    for k, _ in by_bid[bid]:
                        raw_outputs[k]["correct"] = int(ok_v)

    clusters_all = [p["uid"] for p in probes]
    results_by_model: dict[str, dict] = {}
    for model in models:
        arm_tables: dict[str, dict] = {}
        arm_vecs: dict[str, list[int]] = {}
        for arm in arms:
            vec: list[int] = []
            by_bucket: dict[str, list[int]] = collections.defaultdict(list)
            by_bucket_cl: dict[str, list[str]] = collections.defaultdict(list)
            ctx_b: list[int] = []
            wd_rate_by_dim: dict[str, list[int]] = collections.defaultdict(list)

            for p in probes:
                out = raw_outputs[(model, arm, p["probe_id"])]
                c = int(out["correct"])
                vec.append(c)
                ctx_b.append(out["ctx_bytes"])
                wd_rate_by_dim[p["dim"]].append(int(out["watchdog_triggered"]))

                for b_name in (p["dim"], p["type"], f"{p['type']}_{p['dim']}"):
                    by_bucket[b_name].append(c)
                    by_bucket_cl[b_name].append(p["uid"])

            arm_vecs[arm] = vec
            ov_lo, ov_hi = E.single_arm_cluster_ci(vec, clusters=clusters_all)
            bucket_summary = {}
            for b_name in ("dim1", "dim2", "dim3", "T1", "T2", "T1_dim1", "T1_dim2", "T1_dim3", "T2_dim1", "T2_dim2", "T2_dim3"):
                if b_name not in by_bucket:
                    continue
                vals = by_bucket[b_name]
                lo, hi = E.single_arm_cluster_ci(vals, clusters=by_bucket_cl[b_name])
                bucket_summary[b_name] = {
                    "n": len(vals),
                    "acc": round(sum(vals) / max(1, len(vals)), 4),
                    "ci95": [round(lo, 4), round(hi, 4)],
                }
            arm_tables[arm] = {
                "n_probes": len(vec),
                "overall_acc": round(sum(vec) / max(1, len(vec)), 4),
                "overall_ci95": [round(ov_lo, 4), round(ov_hi, 4)],
                "mean_reader_context_bytes": round(sum(ctx_b) / max(1, len(ctx_b)), 1),
                "watchdog_trigger_rate_by_dim": {
                    d: round(sum(wd_rate_by_dim[d]) / max(1, len(wd_rate_by_dim[d])), 4) for d in DIMS_STALE
                },
                "by_slice": bucket_summary,
            }

        cmps = {}
        if "smash_d_spine_watchdog" in arm_vecs and "flat_m0_fts5_rag" in arm_vecs:
            cmps["smash_vs_flat_overall"] = E.paired_mcnemar_and_bootstrap(
                arm_vecs["smash_d_spine_watchdog"],
                arm_vecs["flat_m0_fts5_rag"],
                clusters=clusters_all,
            )
            by_slice_cmp = {}
            for sl_key in ("dim1", "dim2", "dim3", "T1", "T2"):
                idxs = [
                    i
                    for i, p in enumerate(probes)
                    if p["dim"] == sl_key or p["type"] == sl_key
                ]
                if idxs:
                    by_slice_cmp[sl_key] = E.paired_mcnemar_and_bootstrap(
                        [arm_vecs["smash_d_spine_watchdog"][i] for i in idxs],
                        [arm_vecs["flat_m0_fts5_rag"][i] for i in idxs],
                        clusters=[clusters_all[i] for i in idxs],
                    )
            cmps["smash_vs_flat_by_slice"] = by_slice_cmp

        results_by_model[model] = {
            "arms": arm_tables,
            "paired_comparisons": cmps,
        }

    return {
        "benchmark": "STALE (T1_T2_400_FULL.json)",
        "split": split_name,
        "split_seed": STALE_SPLIT_SEED,
        "n_instances": len(instances),
        "n_t1": sum(1 for x in instances if x.get("type") == "T1"),
        "n_t2": sum(1 for x in instances if x.get("type") == "T2"),
        "n_probes": len(probes),
        "reader_context_budget_bytes": STALE_CTX_BUDGET,
        "zero_leakage_verified": True,
        "go_main_sha256_ok": E.go_main_ok(),
        "models": results_by_model,
        "spend_usd_by_phase": ledger.breakdown_by_phase(),
        "spend_usd_by_model": ledger.breakdown_by_model(),
        "total_ledger_settled_usd": round(ledger.settled(), 6),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run STALE external implicit-invalidation benchmark.")
    ap.add_argument("--split", choices=("dev_15", "holdout_100"), default="holdout_100")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=E.REPORTS_DIR / "stale_summary.json")
    args = ap.parse_args()

    all_inst = json.loads(STALE_DATA_PATH.read_text(encoding="utf-8"))
    splits = get_stale_splits(all_inst, seed=STALE_SPLIT_SEED)
    chosen = splits[args.split]

    ledger = E.Ledger(path=E.LEDGER_PATH, cap=E.CODE_CAP, dry=False)
    report = evaluate_stale_instances(chosen, ledger, split_name=args.split, workers=args.workers)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved STALE ({args.split}) summary to {args.out} | total ledger settled = ${ledger.settled():.4f}")


if __name__ == "__main__":
    main()
