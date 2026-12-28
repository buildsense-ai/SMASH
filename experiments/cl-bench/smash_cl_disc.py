"""SMASH-CL Discriminative Engine (`smash_cl_disc.py`).

Aligns SMASH-CL's online write & read path with `core/knowledge/discriminative.go`
(Issue #43) under strict ZERO domain prompts and ZERO environment-name conditionals:

  1. Layer E Mechanical Loop & Outcome Classification (`EpisodeStoreDisc`):
     - Classifies repeated identical `(action_sha256, feedback_sha256)` steps within an
       episode as `redundant_retry` even when feedback lacks an explicit error keyword,
       and emits a $0 mid-episode loop-breaker watchdog hint.
     - Mechanically classifies closed episodes into `succeeded`, `failed`, or `neutral`
       from observable episode feedback/metadata and E retry ratios.

  2. Layer D Contrastive & Qualifier-Bearing `DRAFT` Extraction:
     - Positive machine-distilled rules NEVER self-certify as `VERIFIED`; they enter as
       `DRAFT` with mandatory `conditions` and `omissions` (`SourceProjectionQualifiers`).
     - When a `failed` episode follows a `succeeded` episode (or vice versa),
       `build_contrastive_pair_digest` computes the E-layer action difference and anchors
       resulting `learning` rules to BOTH episodes.

  3. Anchor-Union Bounded `supplements` Compaction (`compact_supplement_clusters`):
     - Folds `supplements` trees exceeding `max_chain_nodes` (default 2) into a single
       `DRAFT` successor carrying the exact union of constituent `anchors` (bounded at
       32 anchors per shard), marking folded fragments `SUPERSEDED` (`merged_into`) with
       1-hop collapse and fail-closed `requires`/`corrects` preservation.

  4. `FeedbackEvent` Online Utility Funnel & Bounded High-SNR Step-0 Budget:
     - Tracks `Delivered -> Retained -> Outcome` across sequential episodes and demotes
       `DRAFT` nodes with `delivered >= 3 and retained == 0` or `failed >= 2 > succeeded`
       out of Step-0 inline context (`<= 5,000` chars D + `<= 32,000` chars signal-ranked M0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterable, Literal, Optional

import smash_cl as base

try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover
    BaseModel = None  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]


DISC_NODE_KINDS = ("invariant", "strategy", "pitfall", "observation", "learning")
DISC_NODE_STATUSES = ("DRAFT", "FALSIFIED", "SUPERSEDED")
MAX_ANCHORS_PER_NODE = 32

_TERMINAL_FAILURE_RE = re.compile(
    r"(?:\bincorrect\b|\bbudget\s+exhausted\b|\btimed\s+out\b|\bfailed\b|\binvalid\s+submission\b|\byou\s+lost\b)",
    re.I,
)
_TERMINAL_SUCCESS_RE = re.compile(
    r"(?:\bcorrect\b|\bsuccess(?:ful)?\b|\bpassed\b|\byou\s+won\b)",
    re.I,
)
_TERMINAL_SCORE_RE = re.compile(
    r"\b(?:composite\s+score|reward|final\s+score)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)",
    re.I,
)
_TERMINAL_EVALUATIVE_RE = re.compile(
    r"(?:\b(?:correct|incorrect|passed|failed|you\s+won|you\s+lost)\b"
    r"|\b(?:composite\s+score|net\s+chip\s+change|exploratory\s+queries\s+used|eval\s+status)\s*[:=]?\s*[-+]?[A-Za-z0-9])",
    re.I,
)
_CHANGEPOINT_NOTICE_RE = re.compile(
    r"(?:\bnotice\s*:.*?\b(?:may\s+have\s+changed|has\s+changed|have\s+changed)\b"
    r"|\b(?:schema\s+or\s+contents|live\s+database\s+schema|environment\s+dynamics)\s+may\s+have\s+changed\b"
    r"|\binspect\s+current\s+metadata\s+and\s+data\s+before\s+relying\s+on\s+prior\s+assumptions\b)",
    re.I | re.S,
)
_ALLOWED_CL_CLOSURE_VIEWS = frozenset({"v_visible_m0", "v_visible_e", "v_d_observations"})
_FORBIDDEN_CL_SQL_KEYWORDS = frozenset({
    "insert", "update", "delete", "drop", "alter", "create", "replace",
    "attach", "detach", "pragma", "vacuum", "reindex", "begin", "commit",
    "rollback", "savepoint", "release", "transaction", "load_extension",
})

PASSTHROUGH_OBSERVATIONAL_SYSTEM_PROMPT = (
    "You are an autonomous agent solving sequential task instances in an environment. "
    "Prior instance transcripts in this session remain in your unbroken context window as lossless "
    "observational evidence. Synthesize quantitative patterns and structural relationships across all "
    "observed instances while using your available action budget thoroughly on each new instance."
)


def detect_changepoint_notice(text: str | None) -> bool:
    """Detect explicit environment drift / schema invalidation notices ($0 mechanical fence)."""
    return bool(_CHANGEPOINT_NOTICE_RE.search(text or ""))


def select_context_route(
    *,
    cumulative_tokens: int,
    window_token_limit: int,
    reserve_tokens: int = 2000,
    reserve_ratio: float = 0.06,
    supervised_episodes: int = 0,
    has_changepoint: bool = False,
    has_compaction_checkpoint: bool = False,
) -> dict[str, Any]:
    """SMASH §6 dual-regime context router matching `core/knowledge.SelectContextRoute`."""
    usable = max(0, int(window_token_limit) - max(0, int(reserve_tokens)))
    eff_limit = int(usable * (1.0 - max(0.0, min(0.5, float(reserve_ratio)))))
    if has_compaction_checkpoint:
        return {"route": "bounded_discriminative", "effective_token_limit": eff_limit, "reason": "compaction_checkpoint"}
    if has_changepoint:
        return {"route": "bounded_discriminative", "effective_token_limit": eff_limit, "reason": "cross_regime_conflict"}
    if int(supervised_episodes) > 0:
        return {"route": "bounded_discriminative", "effective_token_limit": eff_limit, "reason": "evaluative_supervision_active"}
    if eff_limit <= 0 or int(cumulative_tokens) > eff_limit:
        return {"route": "bounded_discriminative", "effective_token_limit": eff_limit, "reason": "token_window_exceeded"}
    return {"route": "raw_m0_passthrough", "effective_token_limit": eff_limit, "reason": "unsupervised_within_window"}


def validate_readonly_closure_sql(
    sql_query: str,
    allowed_views: Iterable[str] = _ALLOWED_CL_CLOSURE_VIEWS,
) -> str | None:
    """Validate that `sql_query` is a single comment-free read-only SELECT/WITH over closure-filtered views."""
    trimmed = str(sql_query or "").strip()
    if not trimmed:
        return "closure SQL query must not be empty"
    allowed = {str(v).strip().lower() for v in allowed_views if str(v).strip()} or set(_ALLOWED_CL_CLOSURE_VIEWS)
    scrubbed: list[str] = []
    in_s = False
    in_d = False
    i = 0
    n = len(trimmed)
    while i < n:
        ch = trimmed[i]
        if in_s:
            if ch == "'":
                if i + 1 < n and trimmed[i + 1] == "'":
                    i += 2
                    continue
                in_s = False
            i += 1
            continue
        if in_d:
            if ch == '"':
                in_d = False
                scrubbed.append(" ")
            else:
                scrubbed.append(ch)
            i += 1
            continue
        if ch == "'":
            in_s = True
            scrubbed.append(" '' ")
            i += 1
            continue
        if ch == '"':
            in_d = True
            scrubbed.append(" ")
            i += 1
            continue
        if ch == "-" and i + 1 < n and trimmed[i + 1] == "-":
            return "SQL comments (--) are disallowed"
        if ch == "/" and i + 1 < n and trimmed[i + 1] == "*":
            return "SQL block comments (/*) are disallowed"
        if ch == ";":
            if trimmed[i + 1 :].strip():
                return "multiple SQL statements are disallowed"
            i += 1
            continue
        scrubbed.append(ch)
        i += 1
    if in_s or in_d:
        return "unterminated quote in closure SQL"
    toks = [t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[(),]", "".join(scrubbed))]
    if not toks or toks[0] not in ("select", "with"):
        return "closure SQL must start with SELECT or WITH"
    for tok in toks:
        if tok in _FORBIDDEN_CL_SQL_KEYWORDS:
            return f"forbidden keyword {tok!r} in closure SQL"
    cte_names: set[str] = set()
    if toks[0] == "with":
        for idx in range(1, len(toks) - 1):
            if toks[idx + 1] == "as" and re.fullmatch(r"[a-z_][a-z0-9_]*", toks[idx]) and toks[idx] != "recursive":
                cte_names.add(toks[idx])
    ref_ok = False
    for idx in range(len(toks) - 1):
        if toks[idx] in ("from", "join"):
            nxt = toks[idx + 1]
            if nxt == "(":
                continue
            if nxt in cte_names:
                continue
            if nxt not in allowed:
                return f"table {nxt!r} is not an authorized closure-filtered view"
            ref_ok = True
    if not ref_ok:
        return "closure SQL must query at least one authorized closure-filtered view"
    return None

DISCRIMINATIVE_SYSTEM_PROMPT = (
    "You are an autonomous agent solving sequential task instances in an environment. "
    "When prior episodes exist in this session, the first message of a new instance "
    "includes two bounded, provenance-anchored memory blocks from your past execution history:\n"
    "1. [DISCRIMINATIVE FRONTIER D]: qualifier-bearing DRAFT and DRAFT+CORROBORATED rules/learnings "
    "(each with explicit COND and OMIT/VERIFY boundaries) plus FALSIFIED guardrails ([DO NOT REPEAT]), "
    "anchored to past episodes.\n"
    "2. [VERBATIM M0 EVIDENCE]: bounded lossless execution records from relevant (FTS5) "
    "and clean recent episodes.\n"
    "Directly reuse corroborated schemas, column definitions, and structural invariants across "
    "instances to minimize redundant exploratory calls (do not re-discover schemas already "
    "established in D/M0), strictly obey DO NOT REPEAT warnings, and execute only the targeted "
    "actions needed to compute the current instance's answer—never copy a prior episode's final "
    "numeric submission onto a new instance without computing it for the current instance."
)

DISCRIMINATIVE_REFLECTOR_PROMPT = (
    "You are a concise, environment-agnostic Discriminative Session Hypergraph Consolidator. "
    "Keep internal reasoning brief (1-2 sentences) and emit valid JSON matching the schema.\n"
    "Given the current Discriminative Frontier D, optional Contrastive Episode Diff (succeeded vs. "
    "failed actions), and the transcript + outcome of the just-closed episode(s), extract at most "
    "4 high-signal transferable rules or pitfalls ('nodes': <= 4, 'edges': <= 6).\n\n"
    "Rules:\n"
    "1. Focus on DISCRIMINATIVE boundaries (schema invariants, tool Pitfalls, filtering preconditions, "
    "and contrastive differences between clean progress and stalled/failed episodes). Do NOT emit "
    "one-off narrative trivia (e.g. step counts or single-instance final numbers) unless paired with "
    "the exact structural condition under which it holds.\n"
    "2. Node fields:\n"
    "   - slot_key: canonical lowercase_underscore identifier for the rule/pitfall slot.\n"
    "   - kind: 'invariant', 'strategy', 'pitfall', or 'learning' (use 'learning' for contrastive "
    "differences between succeeded and failed trajectories).\n"
    "   - status: 'DRAFT' for transferable positive rules/learnings (never self-certify permanent "
    "truth from one episode), or 'FALSIFIED' if contradicted/errored/rejected by the outcome.\n"
    "   - proposition: concise actionable rule or boundary statement (<= 260 chars).\n"
    "   - regime: scope identifier where this applies, or 'global'.\n"
    "   - conditions: 1-2 short conditions stating WHEN this rule applies.\n"
    "   - omissions: 1-2 short caveats stating WHAT must still be re-queried per instance or when NOT to apply.\n"
    "   - do_not_copy: if FALSIFIED or pitfall, explicit short warning of what NOT to repeat.\n"
    "   - quote: exact short substring copied verbatim from the episode transcript.\n"
    "   - turn_indices: integer turn indices from the transcript supporting this node.\n"
    "3. Edge fields:\n"
    "   - kind: 'corrects' (supersedes/falsifies an existing node D<id> or @index), "
    "'requires' (depends on prerequisite), or 'supplements' (refines target).\n"
    "   - sources: list of 1+ node refs ('@1', '@2', ... or 'D<id>').\n"
    "   - target: node ref ('@1' or 'D<id>').\n"
    "   - rationale: brief reason grounded in observed outcome."
)


if BaseModel is not None:

    class DiscHGNodeIn(BaseModel):
        slot_key: str
        kind: Literal["invariant", "strategy", "pitfall", "observation", "learning"] = "learning"
        status: Literal["DRAFT", "VERIFIED", "FALSIFIED"] = "DRAFT"
        proposition: str
        regime: str = "global"
        conditions: list[str] = Field(default_factory=list)
        omissions: list[str] = Field(default_factory=list)
        do_not_copy: str = ""
        quote: str = ""
        turn_indices: list[int] = Field(default_factory=list)

    class DiscHGEdgeIn(BaseModel):
        kind: Literal["corrects", "requires", "supplements"]
        sources: list[str]
        target: str
        rationale: str = ""

    class DiscHGUpdate(BaseModel):
        nodes: list[DiscHGNodeIn] = Field(default_factory=list)
        edges: list[DiscHGEdgeIn] = Field(default_factory=list)


class EpisodeStoreDisc(base.EpisodeStore):
    """EpisodeStore with mechanical duplicate-action loop detection, anchored observations, and closure SQL."""

    def __init__(self, db_path: Path):
        super().__init__(db_path)
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS d_observations (
                    obs_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id INTEGER NOT NULL,
                    turn_index INTEGER NOT NULL,
                    slot_key TEXT NOT NULL,
                    regime TEXT NOT NULL DEFAULT 'global',
                    dims_json TEXT NOT NULL DEFAULT '{}',
                    metric_key TEXT NOT NULL,
                    metric_val REAL NOT NULL,
                    anchor_sha256 TEXT NOT NULL,
                    valid INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_d_obs_slot ON d_observations(slot_key, regime);
                CREATE VIEW IF NOT EXISTS v_d_observations AS
                    SELECT obs_id, episode_id, turn_index, slot_key, regime, dims_json, metric_key, metric_val, anchor_sha256
                    FROM d_observations WHERE valid = 1;
                CREATE VIEW IF NOT EXISTS v_visible_m0 AS
                    SELECT turn_id, episode_id, turn_index, role, content, sha256
                    FROM turns;
                CREATE VIEW IF NOT EXISTS v_visible_e AS
                    SELECT edge_id, episode_id, turn_index, signal_class, instance_complete, content_len
                    FROM exec_edges;
                """
            )
            self._conn.commit()

    def record_exec_edge(
        self,
        episode_id: int,
        turn_index: int,
        feedback_content: str,
        instance_complete: bool,
    ) -> str:
        """Mechanically record step hyperedge, detecting both error retries and non-error action loops."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT turn_id, role, sha256 FROM turns WHERE episode_id=? AND turn_index=?",
                (episode_id, turn_index),
            ).fetchall()
            by_role = {r[1]: (r[0], r[2]) for r in rows}
            q_id = by_role.get("query", (None, ""))[0]
            a_id, a_sha = by_role.get("action", (None, ""))
            f_id, f_sha = by_role.get("feedback", (None, ""))

            if instance_complete:
                signal_class = "terminal_outcome"
            else:
                # Check if identical (action_sha256, feedback_sha256) already occurred in this episode
                dup_exact = 0
                if a_sha and f_sha:
                    dup_exact = self._conn.execute(
                        "SELECT COUNT(*) FROM exec_edges e "
                        "JOIN turns tf ON tf.turn_id = e.feedback_turn_id "
                        "WHERE e.episode_id=? AND e.action_sha256=? AND tf.sha256=?",
                        (episode_id, a_sha, f_sha),
                    ).fetchone()[0]
                if dup_exact > 0:
                    signal_class = "redundant_retry"
                elif base._is_generic_error(feedback_content):
                    prev_err = self._conn.execute(
                        "SELECT COUNT(*) FROM exec_edges WHERE episode_id=? AND action_sha256=? "
                        "AND signal_class IN ('error_or_failure','redundant_retry')",
                        (episode_id, a_sha),
                    ).fetchone()[0]
                    signal_class = "redundant_retry" if prev_err > 0 else "error_or_failure"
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

    def classify_episode_outcome(self, episode_id: int) -> str:
        """Mechanically classify a closed episode as 'succeeded', 'failed', or 'neutral' ($0 LLM)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT outcome_json FROM episodes WHERE episode_id=?",
                (episode_id,),
            ).fetchone()
            edges = self._conn.execute(
                "SELECT signal_class FROM exec_edges WHERE episode_id=?",
                (episode_id,),
            ).fetchall()
            fb_rows = self._conn.execute(
                "SELECT content FROM turns WHERE episode_id=? AND role='feedback' ORDER BY turn_index DESC LIMIT 2",
                (episode_id,),
            ).fetchall()

        outcome = json.loads((row[0] if row else None) or "{}")
        if outcome.get("success") is False:
            return "failed"
        rew = outcome.get("reward")
        if isinstance(rew, (int, float)) and not isinstance(rew, bool):
            if rew < 0:
                return "failed"
            if rew > 0 and outcome.get("success") is not False:
                return "succeeded"
        if outcome.get("success") is True:
            return "succeeded"

        tail_fb = " ".join(r[0] for r in fb_rows if r and r[0])
        summary_txt = f"{outcome.get('summary', '')} {tail_fb}"
        m_sc = _TERMINAL_SCORE_RE.search(summary_txt)
        if m_sc:
            try:
                sc_val = float(m_sc.group(1))
                if sc_val < 0.35:
                    return "failed"
                if sc_val >= 0.70:
                    return "succeeded"
            except ValueError:
                pass
        n_edges = len(edges)
        n_redundant = sum(1 for (sc,) in edges if sc == "redundant_retry")
        if _TERMINAL_FAILURE_RE.search(summary_txt):
            return "failed"
        if n_edges >= 4 and (n_redundant / max(1, n_edges)) >= 0.45:
            return "failed"
        if _TERMINAL_SUCCESS_RE.search(summary_txt):
            return "succeeded"
        return "neutral"

    def has_evaluative_outcome(self, episode_id: int) -> bool:
        """Return True iff closed episode carried explicit evaluative supervision (score/pass/fail/correct/profit)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT outcome_json FROM episodes WHERE episode_id=?",
                (episode_id,),
            ).fetchone()
            fb_rows = self._conn.execute(
                "SELECT content FROM turns WHERE episode_id=? AND role='feedback' ORDER BY turn_index DESC LIMIT 2",
                (episode_id,),
            ).fetchall()
        outcome = json.loads((row[0] if row else None) or "{}")
        if isinstance(outcome.get("success"), bool):
            return True
        if isinstance(outcome.get("reward"), (int, float)) and not isinstance(outcome.get("reward"), bool):
            return True
        tail_fb = " ".join(r[0] for r in fb_rows if r and r[0])
        summary_txt = f"{outcome.get('summary', '')} {tail_fb}"
        return bool(_TERMINAL_EVALUATIVE_RE.search(summary_txt))

    def record_anchored_observation(
        self,
        *,
        episode_id: int,
        turn_index: int,
        slot_key: str,
        regime: str = "global",
        dims: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
    ) -> int:
        """Insert SHA-256 anchored structured numerical observations into `d_observations`."""
        clean_slot = re.sub(r"[^a-z0-9_]+", "_", (slot_key or "obs").lower()).strip("_") or "obs"
        clean_reg = (regime or "global").strip()[:120] or "global"
        if not metrics:
            return 0
        dims_str = json.dumps(dims or {}, sort_keys=True, ensure_ascii=False)
        with self._lock:
            t_row = self._conn.execute(
                "SELECT sha256 FROM turns WHERE episode_id=? AND turn_index=? ORDER BY turn_id DESC LIMIT 1",
                (episode_id, turn_index),
            ).fetchone()
            anc_sha = str(t_row[0]) if (t_row and t_row[0]) else base.sha256_text(f"{episode_id}:{turn_index}:{dims_str}")
            rows_to_insert: list[tuple[int, int, str, str, str, str, float, str]] = []
            for k, v in metrics.items():
                mk = str(k).strip()
                if not mk:
                    continue
                fv = float(v)
                if math.isnan(fv) or math.isinf(fv):
                    continue
                rows_to_insert.append((int(episode_id), int(turn_index), clean_slot, clean_reg, dims_str, mk[:80], fv, anc_sha))
            if rows_to_insert:
                self._conn.executemany(
                    "INSERT INTO d_observations(episode_id, turn_index, slot_key, regime, dims_json, metric_key, metric_val, anchor_sha256) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    rows_to_insert,
                )
                self._conn.commit()
            return len(rows_to_insert)

    def query_hypergraph_sql(self, sql_query: str, max_rows: int = 50, max_chars: int = 16000) -> str:
        """Execute a validated read-only SELECT/WITH query over closure-filtered views."""
        err = validate_readonly_closure_sql(sql_query)
        if err:
            raise ValueError(f"Unsafe or non-closure SQL rejected: {err}")

        def _auth(action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None) -> int:
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                tbl = (arg1 or "").lower()
                if tbl in (_ALLOWED_CL_CLOSURE_VIEWS | {"d_observations", "turns", "exec_edges"}):
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_DENY

        t0 = time.monotonic()

        def _prog() -> int:
            return 1 if (time.monotonic() - t0) > 1.5 else 0

        with self._lock:
            self._conn.set_authorizer(_auth)
            self._conn.set_progress_handler(_prog, 20_000)
            try:
                cur = self._conn.execute(sql_query)
                cols = [d[0] for d in (cur.description or [])]
                rows = cur.fetchmany(max_rows + 1)
            finally:
                self._conn.set_authorizer(None)
                self._conn.set_progress_handler(None, 0)

        truncated = len(rows) > max_rows
        shown = rows[:max_rows]
        lines = [f"query_hypergraph_sql ({len(shown)} rows; columns={cols}):"]
        used = len(lines[0]) + 1
        delivered = 0
        for r in shown:
            row_obj = {
                c: (v[:300] + "..." if isinstance(v, str) and len(v) > 300 else v)
                for c, v in zip(cols, r)
            }
            ln = json.dumps(row_obj, ensure_ascii=False)
            if used + len(ln) + 1 > max_chars - 160:
                truncated = True
                break
            lines.append(ln)
            used += len(ln) + 1
            delivered += 1
        lines.append(
            f"[SQLQueryReceipt rows_returned={delivered} truncated={'true' if truncated else 'false'} closure_filtered=true]"
        )
        return "\n".join(lines)

    def select_m0_evidence(
        self,
        query_prompt: str,
        exclude_episode: int | None = None,
        max_chars: int = 32000,
        k_fts: int = 5,
        k_recent: int = 6,
        changepoint_ep: int = 0,
    ) -> tuple[str, dict]:
        """Select bounded verbatim M0 evidence prioritizing post-changepoint non-failed recent & FTS5 episodes."""
        recent_list = self.scan_recent_timeline(limit=max(k_recent * 3, 40), exclude_episode=exclude_episode)
        if not recent_list:
            return "", {"selected_episodes": [], "fts_episodes": [], "recent_episodes": [], "chars": 0, "total_matching_fts": 0}

        by_ep = {e["episode_id"]: e for e in recent_list}
        fts_hits = self.search_episodes_fts(query_prompt[:800], limit=max(k_fts + 8, 25), exclude_episode=exclude_episode)
        fts_ep_ids = [h["episode_id"] for h in fts_hits]
        if any(eid not in by_ep for eid in fts_ep_ids):
            all_eps = self.scan_recent_timeline(limit=500, exclude_episode=exclude_episode)
            by_ep = {e["episode_id"]: e for e in all_eps}

        outcomes = {eid: self.classify_episode_outcome(eid) for eid in by_ep}
        post_recent = [e["episode_id"] for e in recent_list if e["episode_id"] >= changepoint_ep and outcomes.get(e["episode_id"]) != "failed"]
        pre_recent = [e["episode_id"] for e in recent_list if e["episode_id"] < changepoint_ep and outcomes.get(e["episode_id"]) != "failed"]
        fallback_recent = [e["episode_id"] for e in recent_list if outcomes.get(e["episode_id"]) == "failed"]
        recent_ids = (post_recent + pre_recent + fallback_recent)[:k_recent]

        post_fts = [eid for eid in fts_ep_ids if eid >= changepoint_ep and eid not in recent_ids and eid in by_ep]
        pre_fts = [eid for eid in fts_ep_ids if eid < changepoint_ep and eid not in recent_ids and eid in by_ep]
        fts_only = (post_fts + pre_fts)[:k_fts]
        ordered_ids = fts_only + list(reversed(recent_ids))

        rendered_blocks: list[tuple[int, str, str]] = []
        for eid in ordered_ids:
            ep_meta = by_ep.get(eid)
            if not ep_meta:
                continue
            out_tag = outcomes.get(eid, "neutral").upper()
            cp_prefix = "PRE_CHANGEPOINT|" if (changepoint_ep > 0 and eid < changepoint_ep) else ""
            tag = f"{cp_prefix}FTS5_MATCH|{out_tag}" if eid in fts_ep_ids else f"{cp_prefix}RECENT|{out_tag}"
            rendered = self.render_episode_evidence(ep_meta, turn_cap=1600)
            if rendered:
                rendered_blocks.append((eid, tag, rendered))

        header = "=== [VERBATIM M0 EVIDENCE (Bounded & Loop-Compressed via E)] ==="
        footer = "=== [END M0 EVIDENCE] ==="
        budget = max(0, max_chars - len(header) - len(footer) - 8)

        priority_list = [x for x in rendered_blocks if x[0] in fts_only] + list(
            reversed([x for x in rendered_blocks if x[0] not in fts_only])
        )
        kept_ids: set[int] = set()
        selected: list[tuple[int, str, str]] = []
        used = 0
        for eid, tag, txt in priority_list:
            need = len(txt) + 2
            if used + need <= budget:
                kept_ids.add(eid)
                used += need
            elif not kept_ids and budget > 400:
                clipped, _ = base._clip_head_tail(txt, budget - 4, base.sha256_text(txt))
                selected.append((eid, tag, clipped))
                kept_ids.add(eid)
                used = len(clipped)
                break

        if not selected:
            selected = [(eid, tag, txt) for (eid, tag, txt) in rendered_blocks if eid in kept_ids]
        if not selected:
            return "", {"selected_episodes": [], "fts_episodes": [], "recent_episodes": [], "chars": 0, "total_matching_fts": len(fts_ep_ids)}

        body = "\n\n".join(f"({tag})\n{txt}" for (_, tag, txt) in selected)
        block = f"{header}\n{body}\n{footer}"
        return block, {
            "selected_episodes": [eid for (eid, _, _) in selected],
            "fts_episodes": [eid for eid in fts_ep_ids if eid in kept_ids],
            "recent_episodes": [eid for eid in recent_ids if eid in kept_ids],
            "total_matching_fts": len(fts_ep_ids),
            "chars": len(block),
        }


def _extract_episode_clean_actions(store: EpisodeStoreDisc, episode_id: int) -> list[str]:
    trace = store.read_episode_trace(episode_id)
    by_turn: dict[int, dict[str, str]] = {}
    sig_by_turn: dict[int, str] = {}
    for r in trace:
        tix = int(r["turn_index"])
        by_turn.setdefault(tix, {})[r["role"]] = r["content"]
        if r["signal_class"]:
            sig_by_turn[tix] = r["signal_class"]
    actions: list[str] = []
    seen: set[str] = set()
    for tix in sorted(by_turn):
        act = (by_turn[tix].get("action") or "").strip()
        if not act:
            continue
        sc = sig_by_turn.get(tix, "")
        short = re.sub(r"\s+", " ", act)[:180]
        key = f"{sc}:{short}"
        if key not in seen:
            seen.add(key)
            actions.append(f"[{sc or 'step'}] {short}")
    return actions


def build_contrastive_pair_digest(
    store: EpisodeStoreDisc,
    episode_id: int,
) -> dict[str, Any] | None:
    """Compute E-layer contrastive trajectory difference between a succeeded and failed episode."""
    cur_outcome = store.classify_episode_outcome(episode_id)
    if cur_outcome not in ("failed", "succeeded"):
        return None
    target_opposite = "succeeded" if cur_outcome == "failed" else "failed"
    prior = store.scan_recent_timeline(limit=30, exclude_episode=episode_id)
    partner_id: int | None = None
    for ep in prior:
        eid = int(ep["episode_id"])
        if store.classify_episode_outcome(eid) == target_opposite:
            partner_id = eid
            break
    if partner_id is None:
        return None

    pos_ep = partner_id if cur_outcome == "failed" else episode_id
    neg_ep = episode_id if cur_outcome == "failed" else partner_id
    pos_acts = _extract_episode_clean_actions(store, pos_ep)
    neg_acts = _extract_episode_clean_actions(store, neg_ep)
    pos_set = set(pos_acts)
    neg_set = set(neg_acts)
    return {
        "positive_episode": pos_ep,
        "negative_episode": neg_ep,
        "only_in_positive_actions": [a for a in pos_acts if a not in neg_set][:6],
        "only_in_negative_actions": [a for a in neg_acts if a not in pos_set][:6],
        "shared_actions": [a for a in pos_acts if a in neg_set][:4],
    }


@dataclass
class FeedbackUtilityStats:
    delivered: int = 0
    retained: int = 0
    succeeded: int = 0
    failed: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "delivered": self.delivered,
            "retained": self.retained,
            "succeeded": self.succeeded,
            "failed": self.failed,
        }


@dataclass
class DiscHyperNode:
    node_id: str
    slot_key: str
    kind: str
    role: str  # knowledge | learning
    status: str  # DRAFT | FALSIFIED | SUPERSEDED
    proposition: str
    regime: str = "global"
    conditions: list[str] = field(default_factory=list)
    omissions: list[str] = field(default_factory=list)
    do_not_copy: str = ""
    quote: str = ""
    quote_verified: bool = False
    source_ep: int = 0
    source_turn_ids: list[int] = field(default_factory=list)
    anchors: list[int] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    anchor_ctx_keys: list[str] = field(default_factory=list)
    merged_into: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "slot_key": self.slot_key,
            "kind": self.kind,
            "role": self.role,
            "status": self.status,
            "proposition": self.proposition,
            "regime": self.regime,
            "conditions": list(self.conditions),
            "omissions": list(self.omissions),
            "do_not_copy": self.do_not_copy,
            "quote": self.quote,
            "quote_verified": self.quote_verified,
            "source_ep": self.source_ep,
            "source_turn_ids": list(self.source_turn_ids),
            "anchors": list(self.anchors),
            "keys": list(self.keys),
            "anchor_ctx_keys": list(self.anchor_ctx_keys),
            "merged_into": self.merged_into,
        }


class DiscriminativeHypergraph:
    """Qualifier-bearing `DRAFT` hypergraph with anchor-union compaction & FeedbackEvent demotion."""

    def __init__(self) -> None:
        self.nodes: dict[str, DiscHyperNode] = {}
        self.edges: list[base.HyperEdge] = []
        self.feedback: dict[str, FeedbackUtilityStats] = {}
        self._dedup_to_nid: dict[str, str] = {}
        self._node_seq = 0
        self._edge_seq = 0
        self.current_epoch = 0
        self.last_changepoint_ep = 0
        self.changepoints: list[dict[str, Any]] = []

    def note_changepoint(self, at_episode: int, reason: str = "changepoint_notice") -> None:
        """Advance regime epoch when an explicit environment drift/invalidation notice fires."""
        ep_i = max(1, int(at_episode))
        if ep_i <= self.last_changepoint_ep:
            return
        self.current_epoch += 1
        self.last_changepoint_ep = ep_i
        self.changepoints.append({"epoch": self.current_epoch, "at_episode": ep_i, "reason": str(reason)[:120]})

    def _dedup_key(self, slot_key: str, status: str, proposition: str, regime: str) -> str:
        return base.sha256_text(f"{slot_key}␟{status}␟{proposition.strip()}␟{regime.strip()}")

    def add_node(
        self,
        *,
        slot_key: str,
        kind: str,
        status: str,
        proposition: str,
        regime: str = "global",
        role: str = "",
        conditions: Optional[list[str]] = None,
        omissions: Optional[list[str]] = None,
        do_not_copy: str = "",
        quote: str = "",
        source_ep: int = 0,
        extra_anchors: Iterable[int] = (),
        source_turn_ids: Optional[list[int]] = None,
        transcript_text: str = "",
        ctx_keys: Iterable[str] = (),
    ) -> str | None:
        proposition = (proposition or "").strip()[:300]
        if not proposition:
            return None
        slot_key = re.sub(r"[^a-z0-9_]+", "_", (slot_key or "general").lower()).strip("_") or "general"
        kind = kind if kind in DISC_NODE_KINDS else "learning"
        raw_status = (status or "DRAFT").upper()
        # Enforce core/knowledge invariant: machine-extracted positive rules never self-certify VERIFIED
        norm_status = "FALSIFIED" if raw_status == "FALSIFIED" else (
            "SUPERSEDED" if raw_status == "SUPERSEDED" else "DRAFT"
        )
        norm_role = role if role in ("knowledge", "learning") else (
            "learning" if kind == "learning" else "knowledge"
        )
        regime = (regime or "global").strip()[:140] or "global"
        conds = [c.strip()[:140] for c in (conditions or []) if str(c).strip()][:3]
        omits = [o.strip()[:140] for o in (omissions or []) if str(o).strip()][:3]
        if norm_status == "DRAFT":
            if not conds:
                conds = [f"scope={regime}"]
            if not omits:
                omits = ["compute target answer for current instance"]

        do_not_copy = (do_not_copy or "").strip()[:220]
        quote = (quote or "").strip()[:220]
        quote_verified = bool(quote and transcript_text and quote in transcript_text)

        prop_keys = base.entity_keys(f"{proposition} {regime} {' '.join(conds)}")
        if transcript_text:
            keys = sorted(prop_keys & base.entity_keys(transcript_text)) or sorted(prop_keys)
        else:
            keys = sorted(prop_keys)

        anchors: list[int] = []
        for a in ([int(source_ep)] if source_ep else []) + [int(x) for x in extra_anchors if x]:
            if a and a not in anchors and len(anchors) < MAX_ANCHORS_PER_NODE:
                anchors.append(a)

        dkey = self._dedup_key(slot_key, norm_status, proposition, regime)
        if dkey in self._dedup_to_nid:
            nid = self._dedup_to_nid[dkey]
            existing = self.nodes[nid]
            if existing.status != "SUPERSEDED":
                for a in anchors:
                    if a not in existing.anchors and len(existing.anchors) < MAX_ANCHORS_PER_NODE:
                        existing.anchors.append(a)
                if quote_verified:
                    existing.quote_verified = True
                return nid

        self._node_seq += 1
        nid = f"D{self._node_seq}"
        self.nodes[nid] = DiscHyperNode(
            node_id=nid,
            slot_key=slot_key,
            kind=kind,
            role=norm_role,
            status=norm_status,
            proposition=proposition,
            regime=regime,
            conditions=conds,
            omissions=omits,
            do_not_copy=do_not_copy,
            quote=quote,
            quote_verified=quote_verified,
            source_ep=int(source_ep),
            source_turn_ids=list(source_turn_ids or []),
            anchors=anchors,
            keys=keys,
            anchor_ctx_keys=sorted(set(ctx_keys)),
        )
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
        if kind not in base.LINK_KINDS:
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
            base.HyperEdge(
                edge_id=eid,
                kind=kind,
                source_ids=srcs,
                target_id=target_id,
                rationale=(rationale or "").strip()[:240],
                episode_id=int(episode_id),
            )
        )
        return eid

    def _incoming_corrects(self, nid: str) -> list[base.HyperEdge]:
        return [e for e in self.edges if e.kind == "corrects" and e.target_id == nid]

    def _reaches_corrects(self, src_id: str, target_id: str) -> int | None:
        best: int | None = None
        stack: list[tuple[str, int | None]] = [(src_id, None)]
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
        if node is None or node.status in ("FALSIFIED", "SUPERSEDED"):
            return False
        visiting = set(_visiting or ()) | {nid}
        for e in self._incoming_corrects(nid):
            eseq = int(e.edge_id[1:]) if e.edge_id[1:].isdigit() else 0
            for s in e.source_ids:
                if s in visiting:
                    continue
                back = self._reaches_corrects(s, nid)
                if back is not None and back > eseq:
                    continue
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

    def compact_supplement_clusters(
        self,
        max_chain_nodes: int = 2,
        now_episode: int = 0,
    ) -> dict[str, Any]:
        """Fold active `supplements` clusters exceeding `max_chain_nodes` into an anchor-union DRAFT."""
        compacted = 0
        superseded_count = 0
        merged_ids: list[str] = []

        # Group active incoming supplements by active base target
        supp_by_target: dict[str, list[str]] = {}
        for e in self.edges:
            if e.kind != "supplements":
                continue
            if not self._is_base_active(e.target_id):
                continue
            for s in e.source_ids:
                if self._is_base_active(s) and s != e.target_id:
                    lst = supp_by_target.setdefault(e.target_id, [])
                    if s not in lst:
                        lst.append(s)

        for base_id, supp_ids in sorted(supp_by_target.items()):
            if not self._is_base_active(base_id):
                continue
            live_supps = [s for s in supp_ids if self._is_base_active(s)]
            if len(live_supps) <= max_chain_nodes:
                continue

            # Greedily pack base + supplements up to MAX_ANCHORS_PER_NODE (32) anchors
            folded_ids: list[str] = [base_id]
            union_anchors: list[int] = list(self.nodes[base_id].anchors)
            for sid in live_supps:
                cand_anchors = list(union_anchors)
                for a in self.nodes[sid].anchors:
                    if a not in cand_anchors:
                        cand_anchors.append(a)
                if len(cand_anchors) <= MAX_ANCHORS_PER_NODE:
                    folded_ids.append(sid)
                    union_anchors = cand_anchors
            if len(folded_ids) <= 1:
                continue

            base_node = self.nodes[base_id]
            # Synthesize compact non-redundant proposition & qualifiers from folded cluster
            props: list[str] = [base_node.proposition]
            conds: list[str] = list(base_node.conditions)
            omits: list[str] = list(base_node.omissions)
            turn_ids: list[int] = list(base_node.source_turn_ids)
            ctx_keys: set[str] = set(base_node.anchor_ctx_keys)
            latest_ep = max([now_episode, base_node.source_ep] + [self.nodes[x].source_ep for x in folded_ids])

            for sid in folded_ids[1:]:
                sn = self.nodes[sid]
                if base._jaccard(base._tokset(" ".join(props)), base._tokset(sn.proposition)) < 0.72:
                    props.append(sn.proposition)
                for c in sn.conditions:
                    if c not in conds and len(conds) < 3:
                        conds.append(c)
                for o in sn.omissions:
                    if o not in omits and len(omits) < 3:
                        omits.append(o)
                for t in sn.source_turn_ids:
                    if t not in turn_ids and len(turn_ids) < 8:
                        turn_ids.append(t)
                ctx_keys.update(sn.anchor_ctx_keys)

            merged_prop = " ; ".join(props)[:300]
            merged_id = self.add_node(
                slot_key=base_node.slot_key,
                kind=base_node.kind,
                role=base_node.role,
                status="DRAFT",
                proposition=merged_prop,
                regime=base_node.regime,
                conditions=conds,
                omissions=omits,
                quote=base_node.quote,
                source_ep=latest_ep,
                extra_anchors=union_anchors,
                source_turn_ids=turn_ids,
                ctx_keys=ctx_keys,
            )
            if merged_id is None or merged_id in folded_ids:
                continue

            folded_set = set(folded_ids)
            for fid in folded_ids:
                self.nodes[fid].status = "SUPERSEDED"
                self.nodes[fid].merged_into = merged_id
            # Collapse any prior multi-hop merged_into pointers to 1 hop
            for n in self.nodes.values():
                if n.merged_into in folded_set:
                    n.merged_into = merged_id

            # Carry forward external requires/supplements edges onto merged_id
            existing_edges = list(self.edges)
            for e in existing_edges:
                if e.kind == "requires":
                    if any(s in folded_set for s in e.source_ids) and e.target_id not in folded_set:
                        self.add_edge("requires", [merged_id], e.target_id, e.rationale, latest_ep)
                    elif e.target_id in folded_set:
                        ext_srcs = [s for s in e.source_ids if s not in folded_set]
                        if ext_srcs:
                            self.add_edge("requires", ext_srcs, merged_id, e.rationale, latest_ep)
                elif e.kind == "supplements" and e.target_id in folded_set:
                    rem_srcs = [s for s in e.source_ids if s not in folded_set and self._is_base_active(s)]
                    if rem_srcs:
                        self.add_edge("supplements", rem_srcs, merged_id, e.rationale, latest_ep)

            compacted += 1
            superseded_count += len(folded_ids)
            merged_ids.append(merged_id)

        return {
            "clusters_compacted": compacted,
            "nodes_superseded": superseded_count,
            "merged_ids": merged_ids,
        }

    def record_episode_feedback(
        self,
        *,
        delivered_ids: Iterable[str],
        action_text: str,
        outcome: str,
        retained_only: Optional[set[str]] = None,
    ) -> None:
        """Record FeedbackEvent (Delivered -> Retained -> Outcome) for online utility demotion."""
        act_toks = base._tokset(action_text)
        for nid in set(delivered_ids):
            node = self.nodes.get(nid)
            if node is None or node.status != "DRAFT":
                continue
            st = self.feedback.setdefault(nid, FeedbackUtilityStats())
            st.delivered += 1
            if retained_only is not None:
                is_retained = nid in retained_only
            else:
                node_toks = base._tokset(f"{node.slot_key} {node.proposition}")
                is_retained = bool(node_toks and len(node_toks & act_toks) >= 2)
            if is_retained:
                st.retained += 1
            if outcome == "succeeded":
                st.succeeded += 1
            elif outcome == "failed":
                st.failed += 1

    def is_low_yield_draft(self, nid: str) -> bool:
        """Demote DRAFTs with repeated zero-retention deliveries or unretained net failed outcomes."""
        node = self.nodes.get(nid)
        if node is None or node.status != "DRAFT":
            return False
        st = self.feedback.get(nid)
        if st is None:
            return False
        if st.delivered >= 3 and st.retained == 0:
            return True
        if st.failed >= 2 and st.failed > st.succeeded and st.retained == 0:
            return True
        return False

    def compute_closure(
        self,
        ctx_keys: frozenset[str] = frozenset(),
        bg_keys: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """Compute fail-closed closure Cl_T over active DRAFT and FALSIFIED nodes (excluding SUPERSEDED)."""
        c = ctx_keys - bg_keys
        active_ids: set[str] = set()
        falsified_ids: set[str] = set()
        superseded_ids: set[str] = set()

        for nid, node in self.nodes.items():
            if node.status == "SUPERSEDED":
                superseded_ids.add(nid)
            elif self._is_base_active(nid):
                active_ids.add(nid)
            else:
                falsified_ids.add(nid)

        requires_map: dict[str, list[str]] = {}
        supplements_map: dict[str, list[str]] = {}
        for e in self.edges:
            if e.kind == "requires":
                for s in e.source_ids:
                    requires_map.setdefault(s, []).append(e.target_id)
            elif e.kind == "supplements":
                for s in e.source_ids:
                    supplements_map.setdefault(e.target_id, []).append(s)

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
                if pid in superseded_ids and self.nodes[pid].merged_into:
                    pid = self.nodes[pid].merged_into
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

            supps = [sid for sid in supplements_map.get(nid, []) if sid in active_ids]
            if supps:
                supp_closure[nid] = supps

        # Fail-closed withholding: any active node with a broken prerequisite is withheld from active
        withheld_by_prereq = {nid for nid, brk in broken_prereqs.items() if brk}
        active_ids -= withheld_by_prereq
        falsified_ids |= withheld_by_prereq

        node_records: list[dict[str, Any]] = []
        demoted_count = 0
        for nid in sorted(active_ids):
            node = self.nodes[nid]
            kn = frozenset(node.keys) - bg_keys
            scope_match = len(kn & c)
            scope_mismatch = bool(kn and c and scope_match == 0)
            demoted = self.is_low_yield_draft(nid)
            if demoted:
                demoted_count += 1
            node_records.append(
                {
                    "node": node,
                    "scope_match": scope_match,
                    "scope_mismatch": scope_mismatch,
                    "demoted": demoted,
                    "requires": [r for r in req_closure.get(nid, []) if r in active_ids],
                    "supplements": [s for s in supp_closure.get(nid, []) if s in active_ids],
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
            "superseded": sorted(superseded_ids),
            "requires": {k: sorted(v) for k, v in sorted(req_closure.items()) if k in active_ids},
        }
        visible_digest = base.sha256_text(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":"))
        )

        return {
            "active_records": node_records,
            "falsified_records": falsified_records,
            "active_ids": sorted(active_ids),
            "falsified_ids": sorted(falsified_ids),
            "superseded_ids": sorted(superseded_ids),
            "visible_t_digest": visible_digest,
            "counts": {
                "nodes": len(self.nodes),
                "verified": len(active_ids),  # backward-compatible key for aggregate_report
                "draft_active": len(active_ids),
                "demoted_low_yield": demoted_count,
                "superseded": len(superseded_ids),
                "falsified": len(falsified_ids),
                "edges": len(self.edges),
                "corrects": sum(1 for e in self.edges if e.kind == "corrects"),
                "requires": sum(1 for e in self.edges if e.kind == "requires"),
                "supplements": sum(1 for e in self.edges if e.kind == "supplements"),
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
            "feedback": {k: v.to_dict() for k, v in self.feedback.items()},
            "current_epoch": self.current_epoch,
            "last_changepoint_ep": self.last_changepoint_ep,
            "changepoints": list(self.changepoints),
        }


def apply_discriminative_consolidation(
    graph: DiscriminativeHypergraph,
    payload: dict[str, Any],
    episode_id: int,
    store: EpisodeStoreDisc,
    ctx_keys: Iterable[str] = (),
    contrast_pair: Optional[dict[str, Any]] = None,
    max_supplement_chain: int = 2,
) -> dict[str, Any]:
    """Admit discriminative DRAFT/FALSIFIED updates, dual-anchor contrastive rules, and compact supplements."""
    stats: dict[str, Any] = {
        "nodes_added": 0,
        "edges_added": 0,
        "quotes_verified": 0,
        "auto_corrects": 0,
        "clusters_compacted": 0,
        "nodes_superseded": 0,
    }
    if not isinstance(payload, dict):
        return stats

    transcript = store.episode_transcript_text(episode_id)
    trace = store.read_episode_trace(episode_id)
    valid_turns = {r["turn_index"] for r in trace}

    prev_active_by_slot: dict[str, list[str]] = {}
    for nid, n in graph.nodes.items():
        if graph._is_base_active(nid):
            prev_active_by_slot.setdefault(n.slot_key, []).append(nid)

    contrast_anchors: list[int] = []
    if contrast_pair:
        contrast_anchors = [
            int(contrast_pair["positive_episode"]),
            int(contrast_pair["negative_episode"]),
        ]

    ref_map: dict[str, str] = {}
    for idx, raw in enumerate((payload.get("nodes") or [])[:4], start=1):
        if not isinstance(raw, dict):
            continue
        tids = [
            int(t)
            for t in (raw.get("turn_indices") or [])
            if isinstance(t, int) and t in valid_turns
        ]
        if not tids and trace:
            tids = [trace[-1]["turn_index"]]

        kind = str(raw.get("kind", "learning"))
        extra_anc = contrast_anchors if (contrast_anchors and kind in ("learning", "strategy", "pitfall")) else []
        role = "learning" if (kind == "learning" or bool(extra_anc)) else "knowledge"

        before = len(graph.nodes)
        nid = graph.add_node(
            slot_key=str(raw.get("slot_key", "general")),
            kind=kind,
            role=role,
            status=str(raw.get("status", "DRAFT")),
            proposition=str(raw.get("proposition", "")),
            regime=str(raw.get("regime", "global")),
            conditions=list(raw.get("conditions") or []),
            omissions=list(raw.get("omissions") or []),
            do_not_copy=str(raw.get("do_not_copy", "")),
            quote=str(raw.get("quote", "")),
            source_ep=episode_id,
            extra_anchors=extra_anc,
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
            if graph.nodes[s].status == "SUPERSEDED" and graph.nodes[s].merged_into:
                return graph.nodes[s].merged_into
            return s
        return None

    for raw_edge in (payload.get("edges") or [])[:6]:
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

    # Slot-key continuity: new DRAFT updating same slot_key & regime supersedes older conflicting DRAFT
    for _, nid in ref_map.items():
        node = graph.nodes[nid]
        if node.status != "DRAFT":
            continue
        for prev_id in prev_active_by_slot.get(node.slot_key, []):
            if prev_id == nid or not graph._is_base_active(prev_id):
                continue
            prev = graph.nodes[prev_id]
            if prev.regime != node.regime:
                continue
            has_edge = any(
                e.target_id == prev_id and nid in e.source_ids for e in graph.edges
            )
            if not has_edge and base._jaccard(base._tokset(prev.proposition), base._tokset(node.proposition)) < 0.65:
                if graph.add_edge(
                    kind="corrects",
                    source_ids=[nid],
                    target_id=prev_id,
                    rationale="updated slot hypothesis in later episode",
                    episode_id=episode_id,
                ):
                    stats["auto_corrects"] += 1

    comp = graph.compact_supplement_clusters(
        max_chain_nodes=max_supplement_chain,
        now_episode=episode_id,
    )
    stats["clusters_compacted"] = comp["clusters_compacted"]
    stats["nodes_superseded"] = comp["nodes_superseded"]
    return stats


def render_discriminative_hypergraph_block(
    graph: DiscriminativeHypergraph,
    closure: dict[str, Any],
    query_prompt: str,
    now_episode: int,
    max_chars: int = 5000,
) -> tuple[str, list[str]]:
    """Render bounded high-SNR Step-0 Discriminative Frontier (excluding demoted & superseded nodes)."""
    if not graph.nodes:
        return "", []

    eligible_active = [r for r in closure["active_records"] if not r.get("demoted", False)]

    cp_ep = int(getattr(graph, "last_changepoint_ep", 0) or 0)

    def _is_pre_changepoint_unverified(n: DiscHyperNode) -> bool:
        if cp_ep <= 0:
            return False
        max_anc = max(n.anchors) if n.anchors else n.source_ep
        return max_anc < cp_ep

    def score_active(rec: dict[str, Any]) -> float:
        n: DiscHyperNode = rec["node"]
        rel = base._lexical_relevance(
            f"{n.slot_key} {n.proposition} {n.regime} {' '.join(n.conditions)}",
            query_prompt,
        )
        scope_bonus = 2.0 if rec["scope_match"] > 0 else (-1.0 if rec["scope_mismatch"] else 0.0)
        pre_cp = _is_pre_changepoint_unverified(n)
        post_anchors = [a for a in n.anchors if a >= cp_ep] if cp_ep > 0 else list(n.anchors)
        corrob = 0.0 if pre_cp else (0.35 * min(4, max(0, len(post_anchors) - 1)))
        cp_penalty = -0.45 if pre_cp else 0.0
        recency = 0.35 / (1.0 + max(0, now_episode - n.source_ep) * 0.15)
        role_bonus = 0.3 if n.role == "learning" or n.kind in ("invariant", "strategy", "learning") else 0.0
        st = graph.feedback.get(n.node_id)
        util_bonus = 0.25 if (st and st.succeeded > st.failed) else 0.0
        return scope_bonus + rel * 1.5 + corrob + cp_penalty + recency + role_bonus + util_bonus

    active_sorted = sorted(eligible_active, key=score_active, reverse=True)
    falsified_sorted = sorted(
        closure["falsified_records"],
        key=lambda r: (
            base._lexical_relevance(f"{r['node'].slot_key} {r['node'].proposition}", query_prompt)
            + 0.45 / (1.0 + max(0, now_episode - r["node"].source_ep) * 0.2)
        ),
        reverse=True,
    )

    # Atomic prerequisite inclusion: only admit an active rule if all its active prerequisites fit & aren't demoted
    active_by_id = {r["node"].node_id: r for r in active_sorted}
    selected_active: list[dict[str, Any]] = []
    seen_active: set[str] = set()
    for rec in active_sorted:
        nid = rec["node"].node_id
        reqs = rec["requires"]
        if any(rid not in active_by_id for rid in reqs):
            continue
        for rid in reqs:
            if rid not in seen_active:
                selected_active.append(active_by_id[rid])
                seen_active.add(rid)
        if nid not in seen_active:
            selected_active.append(rec)
            seen_active.add(nid)

    lines: list[str] = ["=== [DISCRIMINATIVE FRONTIER D (Bounded Closure Cl_T)] ==="]
    delivered_ids: list[str] = []

    draft_budget = int(max_chars * 0.64)
    fal_budget = max_chars - draft_budget - 220
    used_draft = 0
    draft_lines: list[str] = []

    pre_cp_count = 0
    for rec in selected_active:
        n: DiscHyperNode = rec["node"]
        anc_str = ",".join(f"ep{a}" for a in n.anchors[:4])
        if len(n.anchors) > 4:
            anc_str += f"+{len(n.anchors) - 4}"
        pre_cp = _is_pre_changepoint_unverified(n)
        if pre_cp:
            pre_cp_count += 1
            status_tag = "DRAFT_PRE_CHANGEPOINT(RE-VERIFY)"
        else:
            post_anc = [a for a in n.anchors if a >= cp_ep] if cp_ep > 0 else list(n.anchors)
            status_tag = (
                f"DRAFT+CORROBORATED(x{len(post_anc)})"
                if len(post_anc) >= 2
                else n.status
            )
        cond_str = "; ".join(n.conditions[:2])
        omit_str = "; ".join(n.omissions[:2])
        line = (
            f"- [{n.node_id} {status_tag}/{n.role} {anc_str} | scope={n.regime}] {n.proposition} "
            f"[COND: {cond_str} | OMIT/VERIFY: {omit_str}]"
        )
        if used_draft + len(line) + 1 > draft_budget and draft_lines:
            break
        draft_lines.append(line)
        delivered_ids.append(n.node_id)
        used_draft += len(line) + 1

    if draft_lines:
        lines.append("QUALIFIER-BEARING DRAFT RULES & CONTRASTIVE LEARNINGS:")
        lines.extend(draft_lines)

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
    deferred_d = max(0, len(eligible_active) - len(draft_lines))
    lines.append(
        f"Visible_T sha256:{closure['visible_t_digest'][:16]} "
        f"(nodes={c['nodes']} draft_active={c['draft_active']} superseded={c['superseded']} "
        f"demoted={c['demoted_low_yield']} falsified={c['falsified']} deferred={deferred_d} pre_changepoint={pre_cp_count})"
    )
    lines.append("=== [END DISCRIMINATIVE FRONTIER D] ===")
    block = "\n".join(lines)
    if len(block) > max_chars:
        block = block[: max_chars - 42].rsplit("\n", 1)[0] + "\n=== [END DISCRIMINATIVE FRONTIER D] ==="
    return block, delivered_ids


def assemble_discriminative_context(
    *,
    store: EpisodeStoreDisc,
    graph: DiscriminativeHypergraph,
    query_prompt: str,
    exclude_episode: int | None,
    now_episode: int,
    d_max_chars: int = 5000,
    m0_max_chars: int = 32000,
) -> tuple[str, dict[str, Any]]:
    """Assemble bounded Step-0 Discriminative Frontier D (<= 5 kB) + Signal-Ranked M0 (<= 32 kB)."""
    ctx_keys = base.entity_keys(query_prompt)
    closed_eps = store.scan_recent_timeline(limit=40, exclude_episode=exclude_episode)
    bg_sets = [base.entity_keys(store.episode_transcript_text(e["episode_id"], max_chars=2500)) for e in closed_eps[:8]]
    bg_keys = base.background_keys(bg_sets)

    closure = graph.compute_closure(ctx_keys=ctx_keys, bg_keys=bg_keys)
    d_block, d_ids = render_discriminative_hypergraph_block(
        graph=graph,
        closure=closure,
        query_prompt=query_prompt,
        now_episode=now_episode,
        max_chars=d_max_chars,
    )
    cp_ep = int(getattr(graph, "last_changepoint_ep", 0) or 0)
    m0_block, m0_meta = store.select_m0_evidence(
        query_prompt=query_prompt,
        exclude_episode=exclude_episode,
        max_chars=m0_max_chars,
        changepoint_ep=cp_ep,
    )
    total_eps = len(closed_eps)
    fts_total = int(m0_meta.get("total_matching_fts") or 0)
    fts_shown = len(m0_meta.get("fts_episodes") or [])
    uninspected = max(0, fts_total - fts_shown)
    act_total = int(closure["counts"].get("draft_active") or 0)
    act_shown = sum(1 for nid in d_ids if nid in graph.nodes and graph.nodes[nid].status == "DRAFT")
    deferred_d = max(0, act_total - act_shown)
    pre_cp_d = sum(
        1
        for nid in d_ids
        if cp_ep > 0 and nid in graph.nodes and (max(graph.nodes[nid].anchors or [graph.nodes[nid].source_ep]) < cp_ep)
    )
    cov_line = (
        f"[CoverageReceipt matched_episodes={fts_total}/{total_eps} "
        f"step0_episodes={len(m0_meta.get('selected_episodes') or [])} "
        f"uninspected_fts_episodes={uninspected} active_d_slots={act_shown}/{act_total} "
        f"deferred_d_slots={deferred_d}"
        + (f" pre_changepoint_slots={pre_cp_d}" if pre_cp_d > 0 else "")
        + f" requires_verification={'true' if (uninspected > 0 or pre_cp_d > 0) else 'false'}]"
    )
    parts = [p for p in (d_block, m0_block, cov_line) if p]
    combined = "\n\n".join(parts)
    return combined, {
        "d_len": len(d_block),
        "m0_len": len(m0_block),
        "total_len": len(combined),
        "d_node_ids": d_ids,
        "visible_t_digest": closure["visible_t_digest"],
        "hypergraph_counts": closure["counts"],
        "m0_selected_episodes": m0_meta.get("selected_episodes", []),
        "m0_fts_episodes": m0_meta.get("fts_episodes", []),
    }


def lookup_watchdog_hint_disc(
    *,
    store: EpisodeStoreDisc,
    graph: DiscriminativeHypergraph,
    feedback_content: str,
    last_action: str,
    exclude_episode: int | None,
    signal_class: str = "",
    max_chars: int = 600,
) -> str:
    """$0 mid-episode watchdog firing on both generic errors and duplicate-action E loops."""
    hints: list[str] = []
    if signal_class == "redundant_retry":
        hints.append(
            "[E LOOP-BREAKER] Identical action and feedback already observed in this episode; "
            "choose a distinct tool/query or advance to the next step rather than repeating."
        )

    is_err = base._is_generic_error(feedback_content)
    if not is_err and not hints:
        return ""

    if is_err:
        probe = f"{feedback_content[:300]} {last_action[:200]}"
        closure = graph.compute_closure(ctx_keys=base.entity_keys(probe))
        scored: list[tuple[float, str]] = []
        for rec in closure["falsified_records"]:
            n = rec["node"]
            rel = base._lexical_relevance(f"{n.slot_key} {n.proposition} {n.do_not_copy}", probe)
            if rel >= 0.15:
                repl = rec["replacement_texts"][0] if rec["replacement_texts"] else ""
                msg = f"[{n.node_id} FALSIFIED] Avoid: {n.do_not_copy or n.proposition}" + (f" -> {repl}" if repl else "")
                scored.append((rel + 0.2, msg))
        for rec in closure["active_records"]:
            n = rec["node"]
            rel = base._lexical_relevance(f"{n.slot_key} {n.proposition}", probe)
            if rel >= 0.2:
                scored.append((rel, f"[{n.node_id} DRAFT] {n.proposition}"))
        scored.sort(key=lambda x: -x[0])
        for _, msg in scored[:2]:
            hints.append(msg)

        if len("\n".join(hints)) < max_chars - 120:
            hits = store.search_episodes_fts(probe, limit=2, exclude_episode=exclude_episode)
            for h in hits[:1]:
                if h["hits"]:
                    snip = h["hits"][0]["snippet"].replace("\n", " ")[:180]
                    hints.append(f"[M0 ep{h['episode_id']} t{h['hits'][0]['turn_index']}] {snip}")

    if not hints:
        return ""
    return ("[E/D WATCHDOG]\n" + "\n".join(hints))[:max_chars]
