"""SMASH-CL: Unified, domain-agnostic Session-Hypergraph Continual Learning engine.

Implements H = (M0, E, D) across any sequential stateful environment with ZERO
domain-specific prompts, ZERO environment-name conditionals, and ZERO task heuristics:

  1. M0 + E (EpisodeStore, $0 write-time LLM):
     Lossless append-only SQLite + FTS5 store of every (query, action, feedback)
     turn with SHA-256 integrity digests, plus mechanical execution hyperedges E
     classifying each step as terminal_outcome, clean_observation, error_or_failure,
     or redundant_retry.

  2. D (SessionHypergraph + Fail-Closed Closure Cl_T):
     Non-substitutive cross-episode hypergraph with nodes pinned to M0 episodes/turns
     and typed hyperedges:
       - corrects(sources -> target): falsifies/supersedes an earlier hypothesis or rule
       - requires(source -> prereq): mandatory operational prerequisite
       - supplements(source -> base): additive empirical observation/refinement
     Fail-closed closure Cl_T demotes any node targeted by a live `corrects` edge
     into explicit [FALSIFIED — DO NOT REPEAT] contrastive warnings, and recursively
     pulls active `requires` / `supplements` closures without ever resurrecting a
     falsified node.

  3. Non-Substitutive Dual Assembly:
     Block 1 (Hypergraph Frontier D & Contrastive Watchdogs) +
     Block 2 (Lossless Verbatim M0 + E Execution Evidence via FTS5 + recency).
     D never replaces M0; both are delivered in clean separated sections.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover - stdlib-only environments
    BaseModel = None  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]

SCHEMA_VERSION = 2

LINK_KINDS = ("corrects", "requires", "supplements")
NODE_KINDS = ("invariant", "strategy", "pitfall", "observation")
NODE_STATUSES = ("VERIFIED", "FALSIFIED")

# Generic runtime/execution error indicators (strictly environment-agnostic).
_GENERIC_ERROR_RE = re.compile(
    r"(?:returncode:\s*[1-9]\d*|exit\s+code\s+[1-9]\d*|\btraceback\b|"
    r"\b(?:syntax|type|value|key|attribute|runtime|name|index|import|operational)error\b|"
    r"\b(?:error:|failed\b|invalid\b|timed out\b|exception:))",
    re.I,
)

SYSTEM_PROMPT = (
    "You are an autonomous agent solving sequential task instances in an environment. "
    "When prior episodes exist in this session, the first message of a new instance "
    "includes two structured memory blocks from your own past execution history:\n"
    "1. [HYPERGRAPH FRONTIER D]: verified invariants and prerequisites (requires/supplements "
    "closure) alongside explicitly falsified hypotheses ([FALSIFIED — DO NOT REPEAT] "
    "from corrects edges), each anchored to past episodes.\n"
    "2. [VERBATIM M0 EVIDENCE]: lossless raw execution records retrieved by relevance "
    "(FTS5) and recency from your past episodes.\n"
    "Use verified invariants and exact verbatim facts from M0, strictly avoid repeating "
    "falsified assumptions marked DO NOT REPEAT, and verify whether the current instance "
    "introduces a new regime or condition before transferring old rules."
)

REFLECTOR_PROMPT = (
    "You are a concise, environment-agnostic Session Hypergraph Consolidator. "
    "Keep internal reasoning brief (1-2 sentences) and emit valid JSON matching the schema.\n"
    "Given the current Hypergraph Frontier D and the transcript + outcome of a just-closed "
    "episode, extract concise, high-precision updates ('nodes': <= 6, 'edges': <= 8).\n\n"
    "Rules:\n"
    "1. Preserve exact identifiers, parameter values, numeric findings, commands, rules, and "
    "observed constraints verbatim in 'proposition'.\n"
    "2. Node fields:\n"
    "   - slot_key: short canonical lowercase_underscore key for the rule/fact/entity slot.\n"
    "   - kind: 'invariant', 'strategy', 'pitfall', or 'observation'.\n"
    "   - status: 'VERIFIED' if supported by observed output/feedback, or 'FALSIFIED' if "
    "contradicted/errored/rejected by the environment outcome.\n"
    "   - proposition: concise factual statement (<= 300 chars).\n"
    "   - regime: scope/condition when this holds (entity/stage/context identifier, or 'global').\n"
    "   - do_not_copy: if FALSIFIED or pitfall, explicit short warning of what NOT to repeat.\n"
    "   - quote: exact short substring copied verbatim from the episode transcript.\n"
    "   - turn_indices: integer turn indices from the transcript supporting this node.\n"
    "3. Edge fields:\n"
    "   - kind: 'corrects' (new node falsifies/updates an existing node D<id> or @index), "
    "'requires' (source depends on target prerequisite), or "
    "'supplements' (source adds empirical detail to target).\n"
    "   - sources: list of 1+ node refs ('@1', '@2', ... for new nodes, or 'D<id>' for existing).\n"
    "   - target: node ref ('@1' or 'D<id>').\n"
    "   - rationale: brief reason grounded in the episode outcome."
)


if BaseModel is not None:

    class HGNodeIn(BaseModel):
        slot_key: str
        kind: Literal["invariant", "strategy", "pitfall", "observation"]
        status: Literal["VERIFIED", "FALSIFIED"]
        proposition: str
        regime: str = "global"
        do_not_copy: str = ""
        quote: str = ""
        turn_indices: list[int] = Field(default_factory=list)

    class HGEdgeIn(BaseModel):
        kind: Literal["corrects", "requires", "supplements"]
        sources: list[str]
        target: str
        rationale: str = ""

    class HGUpdate(BaseModel):
        nodes: list[HGNodeIn] = Field(default_factory=list)
        edges: list[HGEdgeIn] = Field(default_factory=list)


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Generic entity-key canonicalizer & text helpers (zero domain terms)
# ---------------------------------------------------------------------------

_RUN_RE = re.compile(r"[A-Za-z0-9_.\-/]+")
_SHAPED_RE = re.compile(r"\d|[A-Za-z0-9][-_.][A-Za-z0-9]")
_PAIR_SEG_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def _canon_ident(s: str) -> str:
    return re.sub(r"[-_./]", "", s.lower())


def entity_keys(text: str) -> frozenset[str]:
    """Extract canonical shaped identifiers (tokens with digits or internal -_./)."""
    out: set[str] = set()
    for run in _RUN_RE.findall(text or ""):
        run = run.strip("-_./")
        if not run:
            continue
        segs = [s.strip("-_.") for s in run.split("/") if s.strip("-_.")]
        pair = len(segs) == 2 and all(_PAIR_SEG_RE.fullmatch(s) for s in segs)
        for seg in segs:
            c = _canon_ident(seg)
            if len(c) < 3 or not re.search(r"[a-z]", c):
                continue
            if pair or _SHAPED_RE.search(seg):
                out.add(c)
    return frozenset(out)


def background_keys(key_sets: Iterable[frozenset[str]]) -> frozenset[str]:
    """Entity keys common to ALL closed episodes carry no regime distinction."""
    sets = [frozenset(s) for s in key_sets if s]
    if len(sets) < 2:
        return frozenset()
    acc = set(sets[0])
    for s in sets[1:]:
        acc &= s
    return frozenset(acc)


def _tokset(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", text or "")}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def _lexical_relevance(doc_text: str, query_text: str) -> float:
    qt = _tokset(query_text)
    if not qt:
        return 0.0
    dt = _tokset(doc_text)
    if not dt:
        return 0.0
    overlap = len(qt & dt)
    return overlap / math.sqrt(len(qt) * len(dt))


def _is_generic_error(text: str) -> bool:
    return bool(_GENERIC_ERROR_RE.search(text or ""))


def _clip_head_tail(content: str, cap: int, sha: str) -> tuple[str, bool]:
    if len(content) <= cap:
        return content, False
    head = (cap * 3) // 5
    tail = cap - head
    omitted = len(content) - head - tail
    marker = f"\n…[clipped {omitted} of {len(content)} chars; M0 sha256:{sha[:16]}]…\n"
    return content[:head] + marker + content[-tail:], True


def extract_json_object(raw: str) -> dict | None:
    """Robustly parse a JSON object from LLM output."""
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


# ---------------------------------------------------------------------------
# Layer M0 + E: Lossless Episode Store & Execution Hyperedges (SQLite + FTS5)
# ---------------------------------------------------------------------------


class EpisodeStore:
    """Lossless, append-only SQLite + FTS5 store of episodes, turns, and execution edges."""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                instance_id    TEXT,
                instance_index INTEGER,
                started_ts     REAL,
                closed_ts      REAL,
                outcome_json   TEXT,
                status         TEXT DEFAULT 'open'
            );
            CREATE TABLE IF NOT EXISTS turns (
                turn_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id  INTEGER NOT NULL REFERENCES episodes(episode_id),
                turn_index  INTEGER NOT NULL,
                role        TEXT NOT NULL,
                ts          REAL NOT NULL,
                content     TEXT NOT NULL,
                sha256      TEXT NOT NULL,
                meta_json   TEXT,
                UNIQUE(episode_id, turn_index, role)
            );
            CREATE INDEX IF NOT EXISTS idx_turns_episode ON turns(episode_id, turn_index);
            CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                content, content='turns', content_rowid='turn_id', tokenize='porter unicode61'
            );
            CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
                INSERT INTO turns_fts(rowid, content) VALUES (new.turn_id, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS turns_au AFTER UPDATE ON turns BEGIN
                INSERT INTO turns_fts(turns_fts, rowid, content) VALUES ('delete', old.turn_id, old.content);
                INSERT INTO turns_fts(rowid, content) VALUES (new.turn_id, new.content);
            END;
            CREATE TABLE IF NOT EXISTS exec_edges (
                edge_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id       INTEGER NOT NULL REFERENCES episodes(episode_id),
                turn_index       INTEGER NOT NULL,
                query_turn_id    INTEGER,
                action_turn_id   INTEGER,
                feedback_turn_id INTEGER,
                action_sha256    TEXT,
                signal_class     TEXT NOT NULL,
                instance_complete INTEGER NOT NULL DEFAULT 0,
                content_len      INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_exec_edges_ep ON exec_edges(episode_id, turn_index);
            """
        )
        cur.execute(
            "INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version',?)",
            (str(SCHEMA_VERSION),),
        )
        self._conn.commit()

    def open_episode(self, instance_id: str | None, instance_index: int | None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO episodes(instance_id, instance_index, started_ts, status) VALUES(?,?,?, 'open')",
                (instance_id, instance_index, time.time()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def append_turn(
        self,
        episode_id: int,
        turn_index: int,
        role: str,
        content: str,
        meta: Optional[dict] = None,
    ) -> int:
        digest = sha256_text(content)
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR REPLACE INTO turns(episode_id, turn_index, role, ts, content, sha256, meta_json) "
                "VALUES(?,?,?,?,?,?,?)",
                (
                    episode_id,
                    turn_index,
                    role,
                    time.time(),
                    content,
                    digest,
                    json.dumps(meta or {}, separators=(",", ":")),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def record_exec_edge(
        self,
        episode_id: int,
        turn_index: int,
        feedback_content: str,
        instance_complete: bool,
    ) -> str:
        """Mechanically record directed step hyperedge (query, action) -> feedback ($0 LLM)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT turn_id, role, sha256 FROM turns WHERE episode_id=? AND turn_index=?",
                (episode_id, turn_index),
            ).fetchall()
            by_role = {r[1]: (r[0], r[2]) for r in rows}
            q_id = by_role.get("query", (None, ""))[0]
            a_id, a_sha = by_role.get("action", (None, ""))
            f_id = by_role.get("feedback", (None, ""))[0]

            if instance_complete:
                signal_class = "terminal_outcome"
            elif _is_generic_error(feedback_content):
                prev = self._conn.execute(
                    "SELECT COUNT(*) FROM exec_edges WHERE episode_id=? AND action_sha256=? AND signal_class IN ('error_or_failure','redundant_retry')",
                    (episode_id, a_sha),
                ).fetchone()[0]
                signal_class = "redundant_retry" if prev > 0 else "error_or_failure"
            else:
                signal_class = "clean_observation"

            self._conn.execute(
                "INSERT INTO exec_edges(episode_id, turn_index, query_turn_id, action_turn_id, "
                "feedback_turn_id, action_sha256, signal_class, instance_complete, content_len) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    episode_id,
                    turn_index,
                    q_id,
                    a_id,
                    f_id,
                    a_sha,
                    signal_class,
                    1 if instance_complete else 0,
                    len(feedback_content or ""),
                ),
            )
            self._conn.commit()
            return signal_class

    def close_episode(self, episode_id: int, outcome: Optional[dict] = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE episodes SET status='closed', closed_ts=?, outcome_json=? WHERE episode_id=?",
                (time.time(), json.dumps(outcome or {}, separators=(",", ":")), episode_id),
            )
            self._conn.commit()

    def read_episode_trace(self, episode_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT t.turn_id, t.turn_index, t.role, t.ts, t.content, t.sha256, t.meta_json, "
                "COALESCE((SELECT e.signal_class FROM exec_edges e WHERE e.episode_id=t.episode_id AND e.turn_index=t.turn_index LIMIT 1), '') "
                "FROM turns t WHERE t.episode_id=? ORDER BY t.turn_index, t.turn_id",
                (episode_id,),
            ).fetchall()
        return [
            {
                "turn_id": r[0],
                "turn_index": r[1],
                "role": r[2],
                "ts": r[3],
                "content": r[4],
                "sha256": r[5],
                "meta": json.loads(r[6] or "{}"),
                "signal_class": r[7],
            }
            for r in rows
        ]

    def episode_transcript_text(self, episode_id: int, max_chars: int | None = None) -> str:
        rows = self.read_episode_trace(episode_id)
        lines = [f"[turn {r['turn_index']} {r['role']}] {r['content']}" for r in rows]
        txt = "\n".join(lines)
        if max_chars and len(txt) > max_chars:
            half = max_chars // 2
            txt = txt[:half] + "\n…[middle turns truncated]…\n" + txt[-half:]
        return txt

    def episode_compact_transcript(self, episode_id: int, max_chars: int = 14000) -> str:
        """Render episode transcript for the consolidator, preserving clean signals & terminal outcomes."""
        rows = self.read_episode_trace(episode_id)
        if not rows:
            return ""
        lines: list[str] = []
        for r in rows:
            sc = r["signal_class"]
            role = r["role"]
            tix = r["turn_index"]
            body = r["content"]
            if sc == "redundant_retry" and role in ("query", "action"):
                continue
            cap = 2400 if (sc == "terminal_outcome" or role == "feedback") else 1400
            if len(body) > cap:
                body, _ = _clip_head_tail(body, cap, r["sha256"])
            tag = f"[turn {tix} {role}" + (f" | {sc}" if sc and role == "feedback" else "") + "]"
            lines.append(f"{tag} {body}")
        txt = "\n".join(lines)
        if len(txt) > max_chars:
            half = max_chars // 2
            txt = txt[:half] + "\n…[middle turns trimmed]…\n" + txt[-half:]
        return txt

    def search_episodes_fts(
        self, query: str, limit: int = 5, exclude_episode: int | None = None
    ) -> list[dict]:
        """Full-text search over lossless M0 turns; returns grouped episodes ranked by BM25."""
        if not (query or "").strip():
            return []
        terms = [t for t in re.findall(r"[A-Za-z0-9_]{3,}", query) if len(t) <= 40]
        if not terms:
            return []
        # Deduplicate while preserving order, cap to top 16 terms for fast FTS5 OR matching
        seen_t: set[str] = set()
        uniq_terms: list[str] = []
        for t in terms:
            tl = t.lower()
            if tl not in seen_t:
                seen_t.add(tl)
                uniq_terms.append(t)
            if len(uniq_terms) >= 16:
                break
        match = " OR ".join(f'"{t}"' for t in uniq_terms)
        sql = (
            "SELECT t.episode_id, t.turn_index, t.role, "
            "snippet(turns_fts, 0, '<<', '>>', '…', 24), bm25(turns_fts) AS score "
            "FROM turns_fts f JOIN turns t ON t.turn_id = f.rowid "
            "JOIN episodes e ON e.episode_id = t.episode_id "
            "WHERE turns_fts MATCH ? AND e.status = 'closed' "
        )
        args: list[Any] = [match]
        if exclude_episode is not None:
            sql += "AND t.episode_id != ? "
            args.append(exclude_episode)
        sql += "ORDER BY score LIMIT ?"
        args.append(limit * 6)
        try:
            with self._lock:
                fts_rows = self._conn.execute(sql, args).fetchall()
        except sqlite3.OperationalError:
            return []
        grouped: dict[int, dict] = {}
        for ep, tix, role, snip, score in fts_rows:
            g = grouped.setdefault(ep, {"episode_id": ep, "best_score": score, "hits": []})
            if len(g["hits"]) < 3:
                g["hits"].append({"turn_index": tix, "role": role, "snippet": snip})
        return list(grouped.values())[:limit]

    def scan_recent_timeline(self, limit: int = 10, exclude_episode: int | None = None) -> list[dict]:
        sql = (
            "SELECT e.episode_id, e.instance_id, e.instance_index, e.started_ts, e.outcome_json, "
            "(SELECT COUNT(*) FROM turns t WHERE t.episode_id=e.episode_id) AS n_turns "
            "FROM episodes e WHERE e.status='closed'"
        )
        args: list[Any] = []
        if exclude_episode is not None:
            sql += " AND e.episode_id != ?"
            args.append(exclude_episode)
        sql += " ORDER BY e.episode_id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [
            {
                "episode_id": r[0],
                "instance_id": r[1],
                "instance_index": r[2],
                "started_ts": r[3],
                "outcome": json.loads(r[4] or "{}"),
                "n_turns": r[5],
            }
            for r in rows
        ]

    def query_episode_stats(self) -> dict:
        with self._lock:
            n_closed, avg_turns = self._conn.execute(
                "SELECT COUNT(*), AVG(n_turns) FROM (SELECT e.episode_id, "
                "(SELECT COUNT(*) FROM turns t WHERE t.episode_id=e.episode_id) AS n_turns "
                "FROM episodes e WHERE e.status='closed')"
            ).fetchone()
            n_turns = self._conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
            edge_counts = dict(
                self._conn.execute(
                    "SELECT signal_class, COUNT(*) FROM exec_edges GROUP BY signal_class"
                ).fetchall()
            )
        return {
            "episodes_closed": n_closed or 0,
            "avg_turns_per_episode": round(avg_turns or 0.0, 3),
            "turns_total": n_turns or 0,
            "exec_edge_counts": edge_counts,
        }

    def render_episode_evidence(self, ep_meta: dict, turn_cap: int = 2200) -> str:
        """Render one closed episode preserving E clean observations & terminal outcomes verbatim."""
        ep_id = ep_meta["episode_id"]
        trace = self.read_episode_trace(ep_id)
        if not trace:
            return ""
        outcome = ep_meta.get("outcome") or {}
        out_str = "; ".join(
            f"{k}={v}"
            for k, v in outcome.items()
            if k in ("summary", "success", "reward", "eval_status")
        )
        header = (
            f"[EPISODE {ep_id} | idx={ep_meta.get('instance_index')} | "
            f"id={ep_meta.get('instance_id')} | outcome={out_str[:160] or 'closed'}]"
        )
        lines = [header]
        skipped_retries = 0
        # Group by turn_index to apply E filtering cleanly
        by_turn: dict[int, list[dict]] = {}
        for r in trace:
            by_turn.setdefault(r["turn_index"], []).append(r)

        turn_indices = sorted(by_turn.keys())
        for tix in turn_indices:
            items = by_turn[tix]
            sc = next((x["signal_class"] for x in items if x["signal_class"]), "")
            if sc == "redundant_retry":
                skipped_retries += 1
                continue
            if skipped_retries > 0:
                lines.append(f"  …[{skipped_retries} redundant failed retry step(s) compressed via E]…")
                skipped_retries = 0
            for r in items:
                role = r["role"]
                body = r["content"]
                if tix > 0 and role == "query" and len(body) > 400 and sc != "terminal_outcome":
                    # Follow-up prompts inside an episode often repeat static instructions; keep tail/head compact
                    body, _ = _clip_head_tail(body, 500, r["sha256"])
                elif sc == "error_or_failure" and role == "feedback" and len(body) > 450:
                    body, _ = _clip_head_tail(body, 450, r["sha256"])
                else:
                    cap = turn_cap if (sc in ("terminal_outcome", "clean_observation") or role == "action") else min(1200, turn_cap)
                    body, _ = _clip_head_tail(body, cap, r["sha256"])
                lines.append(f"  [t{tix}:{role}] {body}")
        if skipped_retries > 0:
            lines.append(f"  …[{skipped_retries} redundant failed retry step(s) compressed via E]…")
        return "\n".join(lines)

    def select_m0_evidence(
        self,
        query_prompt: str,
        exclude_episode: int | None = None,
        max_chars: int = 180000,
        k_fts: int = 8,
        k_recent: int = 100,
    ) -> tuple[str, dict]:
        """Select non-substitutive verbatim M0 evidence (FTS5 relevant + recent episodes)."""
        recent_list = self.scan_recent_timeline(limit=max(k_recent, 120), exclude_episode=exclude_episode)
        if not recent_list:
            return "", {"selected_episodes": [], "fts_episodes": [], "recent_episodes": [], "chars": 0}

        by_ep = {e["episode_id"]: e for e in recent_list}
        # Also pull any FTS5-matched episodes even if older than recent_list
        fts_hits = self.search_episodes_fts(query_prompt[:800], limit=k_fts + 6, exclude_episode=exclude_episode)
        fts_ep_ids = [h["episode_id"] for h in fts_hits]
        if any(eid not in by_ep for eid in fts_ep_ids):
            all_eps = self.scan_recent_timeline(limit=1000, exclude_episode=exclude_episode)
            by_ep = {e["episode_id"]: e for e in all_eps}

        recent_ids = [e["episode_id"] for e in recent_list[:k_recent]]
        # Order: FTS5 matches (not in recent_ids) first as pinned relevant recalls, then recent chronological
        fts_only = [eid for eid in fts_ep_ids if eid not in recent_ids and eid in by_ep][:k_fts]
        ordered_ids = fts_only + list(reversed(recent_ids))

        rendered_blocks: list[tuple[int, str, str]] = []
        for eid in ordered_ids:
            ep_meta = by_ep.get(eid)
            if not ep_meta:
                continue
            tag = "FTS5_MATCH" if eid in fts_ep_ids else "RECENT"
            rendered = self.render_episode_evidence(ep_meta)
            if rendered:
                rendered_blocks.append((eid, tag, rendered))

        # Pack within max_chars, keeping newest recent + top fts_only if budget is tight
        selected: list[tuple[int, str, str]] = []
        used = 0
        header = "=== [VERBATIM M0 EVIDENCE (Signal-Preserved via E)] ==="
        footer = "=== [END M0 EVIDENCE] ==="
        budget = max(0, max_chars - len(header) - len(footer) - 8)

        priority_list = [x for x in rendered_blocks if x[0] in fts_only] + list(
            reversed([x for x in rendered_blocks if x[0] not in fts_only])
        )
        kept_ids: set[int] = set()
        for eid, tag, txt in priority_list:
            need = len(txt) + 2
            if used + need <= budget:
                kept_ids.add(eid)
                used += need
            elif not kept_ids and budget > 400:
                clipped, _ = _clip_head_tail(txt, budget - 4, sha256_text(txt))
                selected.append((eid, tag, clipped))
                kept_ids.add(eid)
                used = len(clipped)
                break

        if not selected:
            selected = [(eid, tag, txt) for (eid, tag, txt) in rendered_blocks if eid in kept_ids]

        if not selected:
            return "", {"selected_episodes": [], "fts_episodes": [], "recent_episodes": [], "chars": 0}

        body = "\n\n".join(f"({tag})\n{txt}" for (_, tag, txt) in selected)
        block = f"{header}\n{body}\n{footer}"
        meta = {
            "selected_episodes": [eid for (eid, _, _) in selected],
            "fts_episodes": [eid for eid in fts_ep_ids if eid in kept_ids],
            "recent_episodes": [eid for eid in recent_ids if eid in kept_ids],
            "chars": len(block),
        }
        return block, meta

    def verify_integrity(self) -> bool:
        with self._lock:
            rows = self._conn.execute("SELECT content, sha256 FROM turns").fetchall()
        return all(sha256_text(c) == d for c, d in rows)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Layer D: Non-Substitutive Cross-Episode Hypergraph + Fail-Closed Closure Cl_T
# ---------------------------------------------------------------------------


@dataclass
class HyperNode:
    node_id: str
    slot_key: str
    kind: str
    status: str  # VERIFIED | FALSIFIED
    proposition: str
    regime: str = "global"
    do_not_copy: str = ""
    quote: str = ""
    quote_verified: bool = False
    source_ep: int = 0
    source_turn_ids: list[int] = field(default_factory=list)
    anchors: list[int] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    anchor_ctx_keys: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "slot_key": self.slot_key,
            "kind": self.kind,
            "status": self.status,
            "proposition": self.proposition,
            "regime": self.regime,
            "do_not_copy": self.do_not_copy,
            "quote": self.quote,
            "quote_verified": self.quote_verified,
            "source_ep": self.source_ep,
            "source_turn_ids": list(self.source_turn_ids),
            "anchors": list(self.anchors),
            "keys": list(self.keys),
            "anchor_ctx_keys": list(self.anchor_ctx_keys),
        }


@dataclass
class HyperEdge:
    edge_id: str
    kind: str  # corrects | requires | supplements
    source_ids: list[str]
    target_id: str
    rationale: str = ""
    episode_id: int = 0

    def to_dict(self) -> dict:
        return {
            "edge_id": self.edge_id,
            "kind": self.kind,
            "source_ids": list(self.source_ids),
            "target_id": self.target_id,
            "rationale": self.rationale,
            "episode_id": self.episode_id,
        }


class SessionHypergraph:
    """Cross-episode Hypergraph D with typed hyperedges and fail-closed closure Cl_T."""

    def __init__(self) -> None:
        self.nodes: dict[str, HyperNode] = {}
        self.edges: list[HyperEdge] = []
        self._dedup_to_nid: dict[str, str] = {}
        self._node_seq = 0
        self._edge_seq = 0

    def _dedup_key(self, slot_key: str, status: str, proposition: str, regime: str) -> str:
        return sha256_text(f"{slot_key}␟{status}␟{proposition.strip()}␟{regime.strip()}")

    def add_node(
        self,
        *,
        slot_key: str,
        kind: str,
        status: str,
        proposition: str,
        regime: str = "global",
        do_not_copy: str = "",
        quote: str = "",
        source_ep: int = 0,
        source_turn_ids: Optional[list[int]] = None,
        transcript_text: str = "",
        ctx_keys: Iterable[str] = (),
    ) -> str | None:
        proposition = (proposition or "").strip()[:320]
        if not proposition:
            return None
        slot_key = re.sub(r"[^a-z0-9_]+", "_", (slot_key or "general").lower()).strip("_") or "general"
        kind = kind if kind in NODE_KINDS else "observation"
        status = status.upper() if status and status.upper() in NODE_STATUSES else "VERIFIED"
        regime = (regime or "global").strip()[:160] or "global"
        do_not_copy = (do_not_copy or "").strip()[:240]
        quote = (quote or "").strip()[:240]
        quote_verified = bool(quote and transcript_text and quote in transcript_text)

        # Anchor entity keys against transcript when provided, else against proposition/regime
        prop_keys = entity_keys(f"{proposition} {regime}")
        if transcript_text:
            keys = sorted(prop_keys & entity_keys(transcript_text))
        else:
            keys = sorted(prop_keys)

        dkey = self._dedup_key(slot_key, status, proposition, regime)
        if dkey in self._dedup_to_nid:
            nid = self._dedup_to_nid[dkey]
            node = self.nodes[nid]
            if source_ep and source_ep not in node.anchors:
                node.anchors.append(source_ep)
            if quote_verified:
                node.quote_verified = True
            return nid

        self._node_seq += 1
        nid = f"D{self._node_seq}"
        node = HyperNode(
            node_id=nid,
            slot_key=slot_key,
            kind=kind,
            status=status,
            proposition=proposition,
            regime=regime,
            do_not_copy=do_not_copy,
            quote=quote,
            quote_verified=quote_verified,
            source_ep=int(source_ep),
            source_turn_ids=list(source_turn_ids or []),
            anchors=[int(source_ep)] if source_ep else [],
            keys=keys,
            anchor_ctx_keys=sorted(set(ctx_keys)),
        )
        self.nodes[nid] = node
        self._dedup_to_nid[dkey] = nid
        return nid

    def add_edge(
        self,
        kind: str,
        source_ids: list[str],
        target_id: str,
        rationale: str = "",
        episode_id: int = 0,
    ) -> str | None:
        if kind not in LINK_KINDS:
            return None
        srcs = [s for s in source_ids if s in self.nodes and s != target_id]
        if not srcs or target_id not in self.nodes:
            return None
        srcs = sorted(set(srcs), key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
        for e in self.edges:
            if e.kind == kind and e.source_ids == srcs and e.target_id == target_id:
                return None
        self._edge_seq += 1
        eid = f"E{self._edge_seq}"
        self.edges.append(
            HyperEdge(
                edge_id=eid,
                kind=kind,
                source_ids=srcs,
                target_id=target_id,
                rationale=(rationale or "").strip()[:240],
                episode_id=int(episode_id),
            )
        )
        return eid

    def _incoming_corrects(self, nid: str) -> list[HyperEdge]:
        return [e for e in self.edges if e.kind == "corrects" and e.target_id == nid]

    def _reaches_corrects(self, src_id: str, target_id: str) -> int | None:
        """Return newest edge episode/seq if target_id transitively corrects src_id."""
        best: int | None = None
        stack = [(src_id, None)]
        seen: set[str] = set()
        while stack:
            cur, first_seq = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            for e in self._incoming_corrects(cur):
                eseq = int(e.edge_id[1:]) if e.edge_id[1:].isdigit() else 0
                fs = eseq if first_seq is None else first_seq
                if target_id in e.source_ids:
                    best = fs if best is None else max(best, fs)
                else:
                    for s in e.source_ids:
                        stack.append((s, fs))
        return best

    def _is_base_active(self, nid: str, _visiting: set[str] | None = None) -> bool:
        node = self.nodes.get(nid)
        if node is None or node.status == "FALSIFIED":
            return False
        visiting = set(_visiting or ()) | {nid}
        for e in self._incoming_corrects(nid):
            eseq = int(e.edge_id[1:]) if e.edge_id[1:].isdigit() else 0
            for s in e.source_ids:
                if s in visiting:
                    continue
                back = self._reaches_corrects(s, nid)
                if back is not None and back > eseq:
                    continue  # newest-wins cycle tiebreak
                if self._is_base_active(s, visiting):
                    return False
        return True

    def live_correctors(self, nid: str) -> list[str]:
        out: list[str] = []
        for e in self._incoming_corrects(nid):
            for s in e.source_ids:
                if s not in out and self._is_base_active(s, {nid}):
                    out.append(s)
        return out

    def _regime_returned(
        self, nid: str, ctx_keys: frozenset[str], bg_keys: frozenset[str]
    ) -> bool:
        """Strictly fail-closed regime return: only if displaced by a different non-bg regime."""
        node = self.nodes[nid]
        if node.status == "FALSIFIED":
            return False
        c = ctx_keys - bg_keys
        kn = frozenset(node.keys) - bg_keys
        if not (kn & c):
            return False
        correctors = self.live_correctors(nid)
        if not correctors:
            return False
        for cid in correctors:
            kc = frozenset(self.nodes[cid].keys) - bg_keys
            if not ((kn - kc) & c) or ((kc - kn) & c):
                return False
        return True

    def compute_closure(
        self,
        ctx_keys: frozenset[str] = frozenset(),
        bg_keys: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """Compute Fail-Closed Closure Cl_T over Hypergraph D."""
        c = ctx_keys - bg_keys
        active_ids: set[str] = set()
        falsified_ids: set[str] = set()
        regime_returned_ids: set[str] = set()

        for nid in self.nodes:
            if self._is_base_active(nid):
                active_ids.add(nid)
            elif self._regime_returned(nid, ctx_keys, bg_keys):
                active_ids.add(nid)
                regime_returned_ids.add(nid)
            else:
                falsified_ids.add(nid)

        # Build adjacency for requires(src -> prereq) and supplements(src -> base)
        requires_map: dict[str, list[str]] = {}
        supplements_map: dict[str, list[str]] = {}
        for e in self.edges:
            if e.kind == "requires":
                for s in e.source_ids:
                    requires_map.setdefault(s, []).append(e.target_id)
            elif e.kind == "supplements":
                for s in e.source_ids:
                    supplements_map.setdefault(e.target_id, []).append(s)

        # Fail-closed closure expansion:
        # - For each active node, compute its transitive active `requires` prerequisites
        #   and `supplements` refinements.
        # - NEVER resurrect a falsified node; if a required prerequisite is falsified,
        #   record it in broken_prereqs so the consumer fails closed!
        req_closure: dict[str, list[str]] = {}
        supp_closure: dict[str, list[str]] = {}
        broken_prereqs: dict[str, list[str]] = {}

        for nid in sorted(active_ids):
            reqs: list[str] = []
            broken: list[str] = []
            stack = list(requires_map.get(nid, []))
            seen_r: set[str] = {nid}
            while stack:
                pid = stack.pop(0)
                if pid in seen_r:
                    continue
                seen_r.add(pid)
                if pid in falsified_ids:
                    broken.append(pid)
                elif pid in active_ids:
                    reqs.append(pid)
                    stack.extend(requires_map.get(pid, []))
            if reqs:
                req_closure[nid] = reqs
            if broken:
                broken_prereqs[nid] = broken

            supps = [
                sid for sid in supplements_map.get(nid, []) if sid in active_ids
            ]
            if supps:
                supp_closure[nid] = supps

        # Score nodes by scope match + corroboration + recency
        node_records: list[dict[str, Any]] = []
        for nid in active_ids:
            node = self.nodes[nid]
            kn = frozenset(node.keys) - bg_keys
            scope_match = len(kn & c)
            scope_mismatch = bool(kn and c and scope_match == 0)
            node_records.append(
                {
                    "node": node,
                    "scope_match": scope_match,
                    "scope_mismatch": scope_mismatch,
                    "regime_returned": nid in regime_returned_ids,
                    "requires": req_closure.get(nid, []),
                    "supplements": supp_closure.get(nid, []),
                    "broken_prereqs": broken_prereqs.get(nid, []),
                }
            )

        falsified_records: list[dict[str, Any]] = []
        for nid in sorted(falsified_ids, key=lambda x: -self.nodes[x].source_ep):
            node = self.nodes[nid]
            corrs = self.live_correctors(nid)
            falsified_records.append(
                {
                    "node": node,
                    "corrected_by": corrs,
                    "replacement_texts": [
                        self.nodes[cid].proposition for cid in corrs if cid in self.nodes
                    ],
                }
            )

        digest_payload = {
            "active": sorted(active_ids),
            "falsified": sorted(falsified_ids),
            "requires": {k: sorted(v) for k, v in sorted(req_closure.items())},
            "supplements": {k: sorted(v) for k, v in sorted(supp_closure.items())},
            "broken_prereqs": {k: sorted(v) for k, v in sorted(broken_prereqs.items())},
        }
        visible_digest = sha256_text(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":"))
        )

        return {
            "active_records": node_records,
            "falsified_records": falsified_records,
            "active_ids": sorted(active_ids),
            "falsified_ids": sorted(falsified_ids),
            "req_closure": req_closure,
            "supp_closure": supp_closure,
            "broken_prereqs": broken_prereqs,
            "visible_t_digest": visible_digest,
            "counts": {
                "nodes": len(self.nodes),
                "verified": len(active_ids),
                "falsified": len(falsified_ids),
                "edges": len(self.edges),
                "corrects": sum(1 for e in self.edges if e.kind == "corrects"),
                "requires": sum(1 for e in self.edges if e.kind == "requires"),
                "supplements": sum(1 for e in self.edges if e.kind == "supplements"),
            },
        }

    def to_dict(self) -> dict:
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }


# ---------------------------------------------------------------------------
# Consolidation & Rendering
# ---------------------------------------------------------------------------


def apply_consolidation(
    graph: SessionHypergraph,
    payload: dict,
    episode_id: int,
    store: EpisodeStore,
    ctx_keys: Iterable[str] = (),
) -> dict[str, int]:
    """Admit consolidator JSON output into D, verifying M0 anchors & auto-wiring slot updates."""
    stats = {"nodes_added": 0, "edges_added": 0, "quotes_verified": 0, "auto_corrects": 0}
    if not isinstance(payload, dict):
        return stats

    transcript = store.episode_transcript_text(episode_id)
    trace = store.read_episode_trace(episode_id)
    valid_turns = {r["turn_index"] for r in trace}

    # Snapshot existing active nodes by slot_key before admitting new ones
    prev_active_by_slot: dict[str, list[str]] = {}
    for nid, n in graph.nodes.items():
        if graph._is_base_active(nid):
            prev_active_by_slot.setdefault(n.slot_key, []).append(nid)

    ref_map: dict[str, str] = {}
    for idx, raw in enumerate((payload.get("nodes") or [])[:6], start=1):
        if not isinstance(raw, dict):
            continue
        tids = [
            int(t)
            for t in (raw.get("turn_indices") or [])
            if isinstance(t, int) and t in valid_turns
        ]
        if not tids and trace:
            tids = [trace[-1]["turn_index"]]

        before = len(graph.nodes)
        nid = graph.add_node(
            slot_key=str(raw.get("slot_key", "general")),
            kind=str(raw.get("kind", "observation")),
            status=str(raw.get("status", "VERIFIED")),
            proposition=str(raw.get("proposition", "")),
            regime=str(raw.get("regime", "global")),
            do_not_copy=str(raw.get("do_not_copy", "")),
            quote=str(raw.get("quote", "")),
            source_ep=episode_id,
            source_turn_ids=tids,
            transcript_text=transcript,
            ctx_keys=ctx_keys,
        )
        if nid is None:
            continue
        ref_map[f"@{idx}"] = nid
        if len(graph.nodes) > before:
            stats["nodes_added"] += 1
        if graph.nodes[nid].quote_verified:
            stats["quotes_verified"] += 1

    def resolve_ref(ref: Any) -> str | None:
        s = str(ref or "").strip()
        if s in ref_map:
            return ref_map[s]
        if s in graph.nodes:
            return s
        return None

    for raw_edge in (payload.get("edges") or [])[:8]:
        if not isinstance(raw_edge, dict):
            continue
        kind = str(raw_edge.get("kind", "")).strip().lower()
        raw_srcs = raw_edge.get("sources")
        if raw_srcs is None and raw_edge.get("source") is not None:
            raw_srcs = [raw_edge.get("source")]
        if not isinstance(raw_srcs, list):
            raw_srcs = [raw_srcs]
        src_ids = [rid for rid in (resolve_ref(x) for x in raw_srcs) if rid is not None]
        tgt_id = resolve_ref(raw_edge.get("target"))
        if src_ids and tgt_id:
            if graph.add_edge(
                kind=kind,
                source_ids=src_ids,
                target_id=tgt_id,
                rationale=str(raw_edge.get("rationale", "")),
                episode_id=episode_id,
            ):
                stats["edges_added"] += 1

    # Slot-key continuity: if a new VERIFIED node updates the exact same slot_key & regime
    # with a materially different proposition, link corrects(new -> old) if not already linked.
    for ref, nid in ref_map.items():
        node = graph.nodes[nid]
        if node.status != "VERIFIED":
            continue
        for prev_id in prev_active_by_slot.get(node.slot_key, []):
            if prev_id == nid:
                continue
            prev = graph.nodes[prev_id]
            if prev.regime != node.regime:
                continue
            has_edge = any(
                e.target_id == prev_id and nid in e.source_ids for e in graph.edges
            )
            if not has_edge and _jaccard(_tokset(prev.proposition), _tokset(node.proposition)) < 0.65:
                if graph.add_edge(
                    kind="corrects",
                    source_ids=[nid],
                    target_id=prev_id,
                    rationale="updated slot value in later episode",
                    episode_id=episode_id,
                ):
                    stats["auto_corrects"] += 1

    return stats


def render_hypergraph_block(
    graph: SessionHypergraph,
    closure: dict[str, Any],
    query_prompt: str,
    now_episode: int,
    max_chars: int = 4500,
) -> tuple[str, list[str]]:
    """Render Block 1 (Active Hypergraph Frontier Cl_T + Contrastive Falsified Warnings)."""
    if not graph.nodes:
        return "", []

    def score_active(rec: dict[str, Any]) -> float:
        n: HyperNode = rec["node"]
        rel = _lexical_relevance(f"{n.slot_key} {n.proposition} {n.regime}", query_prompt)
        scope_bonus = 2.0 if rec["scope_match"] > 0 else (-1.0 if rec["scope_mismatch"] else 0.0)
        corrob = 0.25 * min(4, len(n.anchors) - 1)
        recency = 0.35 / (1.0 + max(0, now_episode - n.source_ep) * 0.15)
        kind_bonus = 0.2 if n.kind in ("invariant", "strategy") else 0.0
        return scope_bonus + rel * 1.5 + corrob + recency + kind_bonus

    active_sorted = sorted(closure["active_records"], key=score_active, reverse=True)
    falsified_sorted = sorted(
        closure["falsified_records"],
        key=lambda r: (
            _lexical_relevance(f"{r['node'].slot_key} {r['node'].proposition}", query_prompt)
            + 0.4 / (1.0 + max(0, now_episode - r["node"].source_ep) * 0.2)
        ),
        reverse=True,
    )

    lines: list[str] = ["=== [HYPERGRAPH FRONTIER D (Closure Cl_T)] ==="]
    delivered_ids: list[str] = []

    # Fail-closed closure: ensure required prerequisites of selected active rules are also surfaced!
    selected_active: list[dict[str, Any]] = []
    seen_active: set[str] = set()
    active_by_id = {r["node"].node_id: r for r in active_sorted}

    for rec in active_sorted:
        nid = rec["node"].node_id
        if nid not in seen_active:
            selected_active.append(rec)
            seen_active.add(nid)
        for req_id in rec["requires"]:
            if req_id not in seen_active and req_id in active_by_id:
                selected_active.append(active_by_id[req_id])
                seen_active.add(req_id)

    ver_budget = int(max_chars * 0.62)
    fal_budget = max_chars - ver_budget - 200
    used_ver = 0

    ver_lines: list[str] = []
    for rec in selected_active:
        n: HyperNode = rec["node"]
        turn_tag = f":t{n.source_turn_ids[0]}" if n.source_turn_ids else ""
        flags = []
        if rec["regime_returned"]:
            flags.append("REGIME_RETURNED")
        if len(n.anchors) >= 2:
            flags.append(f"x{len(n.anchors)}")
        if rec["requires"]:
            flags.append("requires:" + ",".join(rec["requires"]))
        if rec["supplements"]:
            flags.append("supplements:" + ",".join(rec["supplements"]))
        if rec["broken_prereqs"]:
            flags.append("PREREQ_FALSIFIED:" + ",".join(rec["broken_prereqs"]))
        flag_str = f" | {' '.join(flags)}" if flags else ""
        line = f"- [{n.node_id} ep{n.source_ep}{turn_tag} | {n.kind} | scope={n.regime}{flag_str}] {n.proposition}"
        if used_ver + len(line) + 1 > ver_budget and ver_lines:
            break
        ver_lines.append(line)
        delivered_ids.append(n.node_id)
        used_ver += len(line) + 1

    if ver_lines:
        lines.append("VERIFIED INVARIANTS & PREREQUISITES:")
        lines.extend(ver_lines)

    fal_lines: list[str] = []
    used_fal = 0
    for rec in falsified_sorted:
        n = rec["node"]
        corrs = rec["corrected_by"]
        avoid = n.do_not_copy or n.proposition
        if corrs:
            repl = " | ".join(rec["replacement_texts"][:1])
            line = (
                f"- [FALSIFIED {n.node_id} ep{n.source_ep} -> CORRECTED BY {','.join(corrs)}] "
                f"DO NOT REPEAT: {avoid} | INSTEAD: {repl}"
            )
        else:
            line = f"- [FALSIFIED {n.node_id} ep{n.source_ep}] DO NOT REPEAT: {avoid}"
        if used_fal + len(line) + 1 > fal_budget and fal_lines:
            break
        fal_lines.append(line)
        delivered_ids.append(n.node_id)
        used_fal += len(line) + 1

    if fal_lines:
        lines.append("FALSIFIED HYPOTHESES — DO NOT REPEAT (corrects):")
        lines.extend(fal_lines)

    c = closure["counts"]
    lines.append(
        f"Visible_T sha256:{closure['visible_t_digest'][:16]} "
        f"(nodes={c['nodes']} verified={c['verified']} falsified={c['falsified']} "
        f"edges: corrects={c['corrects']} requires={c['requires']} supplements={c['supplements']})"
    )
    lines.append("=== [END HYPERGRAPH FRONTIER D] ===")
    block = "\n".join(lines)
    if len(block) > max_chars:
        block = block[: max_chars - 36].rsplit("\n", 1)[0] + "\n=== [END HYPERGRAPH FRONTIER D] ==="
    return block, delivered_ids


def assemble_memory_context(
    *,
    store: EpisodeStore,
    graph: SessionHypergraph,
    query_prompt: str,
    exclude_episode: int | None,
    now_episode: int,
    d_max_chars: int = 8000,
    m0_max_chars: int = 180000,
) -> tuple[str, dict[str, Any]]:
    """Non-substitutive assembly of Block 1 (Hypergraph D) + Block 2 (Verbatim M0 + E)."""
    ctx_keys = entity_keys(query_prompt)
    closed_eps = store.scan_recent_timeline(limit=50, exclude_episode=exclude_episode)
    bg_sets = [entity_keys(store.episode_transcript_text(e["episode_id"], max_chars=2500)) for e in closed_eps[:8]]
    bg_keys = background_keys(bg_sets)

    closure = graph.compute_closure(ctx_keys=ctx_keys, bg_keys=bg_keys)
    d_block, d_ids = render_hypergraph_block(
        graph=graph,
        closure=closure,
        query_prompt=query_prompt,
        now_episode=now_episode,
        max_chars=d_max_chars,
    )
    m0_block, m0_meta = store.select_m0_evidence(
        query_prompt=query_prompt,
        exclude_episode=exclude_episode,
        max_chars=m0_max_chars,
    )

    parts = [p for p in (d_block, m0_block) if p]
    combined = "\n\n".join(parts)
    meta = {
        "d_len": len(d_block),
        "m0_len": len(m0_block),
        "total_len": len(combined),
        "d_node_ids": d_ids,
        "visible_t_digest": closure["visible_t_digest"],
        "hypergraph_counts": closure["counts"],
        "m0_selected_episodes": m0_meta.get("selected_episodes", []),
        "m0_fts_episodes": m0_meta.get("fts_episodes", []),
    }
    return combined, meta


def lookup_watchdog_hint(
    *,
    store: EpisodeStore,
    graph: SessionHypergraph,
    feedback_content: str,
    last_action: str,
    exclude_episode: int | None,
    max_chars: int = 600,
) -> str:
    """$0 local mid-episode watchdog hint when an observation signals an error/failure."""
    if not _is_generic_error(feedback_content):
        return ""
    probe = f"{feedback_content[:300]} {last_action[:200]}"
    hints: list[str] = []

    # 1. Check D for matching falsified warnings or verified pitfalls/invariants
    closure = graph.compute_closure(ctx_keys=entity_keys(probe))
    scored_nodes: list[tuple[float, str]] = []
    for rec in closure["falsified_records"]:
        n = rec["node"]
        rel = _lexical_relevance(f"{n.slot_key} {n.proposition} {n.do_not_copy}", probe)
        if rel >= 0.15:
            repl = rec["replacement_texts"][0] if rec["replacement_texts"] else ""
            msg = f"[{n.node_id} FALSIFIED] Avoid: {n.do_not_copy or n.proposition}" + (f" -> {repl}" if repl else "")
            scored_nodes.append((rel + 0.2, msg))
    for rec in closure["active_records"]:
        n = rec["node"]
        rel = _lexical_relevance(f"{n.slot_key} {n.proposition}", probe)
        if rel >= 0.2:
            scored_nodes.append((rel, f"[{n.node_id} VERIFIED] {n.proposition}"))
    scored_nodes.sort(key=lambda x: -x[0])
    for _, msg in scored_nodes[:2]:
        hints.append(msg)

    # 2. Check M0 FTS5 for past matching snippets
    if len("\n".join(hints)) < max_chars - 120:
        hits = store.search_episodes_fts(probe, limit=2, exclude_episode=exclude_episode)
        for h in hits[:1]:
            if h["hits"]:
                snip = h["hits"][0]["snippet"].replace("\n", " ")[:180]
                hints.append(f"[M0 ep{h['episode_id']} t{h['hits'][0]['turn_index']}] {snip}")

    if not hints:
        return ""
    out = "[M0/D WATCHDOG]\n" + "\n".join(hints)
    return out[:max_chars]


def reflection_barrier(threads: list[threading.Thread], timeout_s: float = 25.0) -> dict[str, Any]:
    """Bounded wait on pending consolidation threads before episode k+1 builds its frontier."""
    t0 = time.time()
    joined = 0
    timed_out = 0
    for th in list(threads):
        if not th.is_alive():
            continue
        rem = max(0.05, timeout_s - (time.time() - t0))
        th.join(timeout=rem)
        if th.is_alive():
            timed_out += 1
        else:
            joined += 1
    return {
        "waited_s": round(time.time() - t0, 3),
        "joined": joined,
        "timed_out": timed_out,
    }
