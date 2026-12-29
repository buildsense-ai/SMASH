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


def _is_query_user_message(msg: dict[str, Any]) -> bool:
    role = str(msg.get("role") or "")
    content = str(msg.get("content") or "")
    return role == "user" and not content.lstrip().startswith("FEEDBACK:")


def group_interaction_messages(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group messages into completed/active interaction groups starting at each query user message."""
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for msg in messages:
        if _is_query_user_message(msg):
            if current:
                groups.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        groups.append(current)
    return groups


class ContextBudgetOverflowError(RuntimeError):
    """Raised when a single required active query interaction group exceeds the token budget."""


def _utf8_len(text: str) -> int:
    return len((text or "").encode("utf-8"))


def _utf8_truncate(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    return (text or "").encode("utf-8")[: int(max_bytes)].decode("utf-8", errors="ignore")


def _single_line(text: str) -> str:
    return re.sub(r"\s+", " ", " ".join(str(text or "").splitlines())).strip()


def _contains_verbatim_span(haystack: str, needle: str) -> bool:
    nh = re.sub(r"\s+", " ", str(haystack or "")).strip()
    nn = re.sub(r"\s+", " ", str(needle or "")).strip()
    return bool(nn and nh and nn in nh)


_OBS_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?|[-+]?\.\d+(?:[eE][-+]?\d+)?%?)"
    r"(?![A-Za-z0-9_])"
)


def _text_contains_metric_value(text: str, target_val: float) -> bool:
    if not text or math.isnan(target_val) or math.isinf(target_val):
        return False
    tol = max(1e-9, 1e-9 * max(1.0, abs(target_val)))
    for m in _OBS_NUM_TOKEN_RE.finditer(text):
        tok = m.group(0)
        is_pct = tok.endswith("%")
        raw_num = tok[:-1] if is_pct else tok
        try:
            parsed = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        if abs(parsed - target_val) <= tol:
            return True
        if is_pct and abs((parsed / 100.0) - target_val) <= tol:
            return True
    return False


def truncate_messages_atomically(
    messages: list[dict[str, Any]],
    max_budget_tokens: int,
    count_fn: Any,
) -> list[dict[str, Any]]:
    """Evict oldest complete interaction groups until under `max_budget_tokens`, or raise on single-query overflow."""
    if not messages:
        return []

    budget = int(max_budget_tokens)
    if budget <= 0:
        raise ContextBudgetOverflowError(
            f"Available token budget ({budget}) cannot fit active interaction group."
        )

    groups = group_interaction_messages(list(messages))
    # Drop any malformed leading non-query orphan group if an actual query group follows.
    while len(groups) > 1 and not _is_query_user_message(groups[0][0]):
        groups.pop(0)

    flat = [m for g in groups for m in g]
    if int(count_fn(flat)) <= budget:
        return flat

    while len(groups) > 1:
        groups.pop(0)
        flat = [m for g in groups for m in g]
        if int(count_fn(flat)) <= budget:
            return flat

    final_msgs = [m for g in groups for m in g]
    final_tokens = int(count_fn(final_msgs))
    if final_tokens > budget:
        raise ContextBudgetOverflowError(
            f"Single active interaction group requires {final_tokens} tokens, exceeding budget {budget}."
        )
    return final_msgs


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
    "Directly reuse current-epoch corroborated schemas, column definitions, and structural invariants across "
    "instances to minimize redundant exploratory calls (do not re-discover schemas already corroborated in "
    "the current epoch, whereas when entries are marked PRE_CHANGEPOINT(RE-VERIFY) or no current-epoch "
    "corroborated rules exist yet, inspect live environment metadata and validate candidate definitions "
    "before submitting), strictly obey DO NOT REPEAT warnings, and never copy a prior episode's final "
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
    "   - quote: exact short substring copied verbatim from a `[turn <k> feedback ...]` row (never from an action or query row).\n"
    "   - turn_indices: integer `<k>` turn indices of the `[turn <k> feedback ...]` row(s) supporting this node.\n"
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

else:

    @dataclass
    class DiscHGNodeIn:  # type: ignore[no-redef]
        slot_key: str
        kind: str = "learning"
        status: str = "DRAFT"
        proposition: str = ""
        regime: str = "global"
        conditions: list[str] = field(default_factory=list)
        omissions: list[str] = field(default_factory=list)
        do_not_copy: str = ""
        quote: str = ""
        turn_indices: list[int] = field(default_factory=list)

        def model_dump(self) -> dict[str, Any]:
            return {
                "slot_key": self.slot_key,
                "kind": self.kind,
                "status": self.status,
                "proposition": self.proposition,
                "regime": self.regime,
                "conditions": list(self.conditions),
                "omissions": list(self.omissions),
                "do_not_copy": self.do_not_copy,
                "quote": self.quote,
                "turn_indices": list(self.turn_indices),
            }

    @dataclass
    class DiscHGEdgeIn:  # type: ignore[no-redef]
        kind: str
        sources: list[str]
        target: str
        rationale: str = ""

        def model_dump(self) -> dict[str, Any]:
            return {
                "kind": self.kind,
                "sources": list(self.sources),
                "target": self.target,
                "rationale": self.rationale,
            }

    @dataclass
    class DiscHGUpdate:  # type: ignore[no-redef]
        nodes: list[DiscHGNodeIn] = field(default_factory=list)
        edges: list[DiscHGEdgeIn] = field(default_factory=list)

        def model_dump(self) -> dict[str, Any]:
            return {
                "nodes": [n.model_dump() if hasattr(n, "model_dump") else dict(n) for n in self.nodes],
                "edges": [e.model_dump() if hasattr(e, "model_dump") else dict(e) for e in self.edges],
            }

        @classmethod
        def model_json_schema(cls) -> dict[str, Any]:
            return {"title": "DiscHGUpdate", "type": "object", "properties": {"nodes": {"type": "array"}, "edges": {"type": "array"}}}

        @classmethod
        def model_validate(cls, data: Any) -> "DiscHGUpdate":
            if isinstance(data, cls):
                return data
            raw = dict(data or {})
            return cls(
                nodes=[n if isinstance(n, DiscHGNodeIn) else DiscHGNodeIn(**dict(n)) for n in (raw.get("nodes") or [])],
                edges=[e if isinstance(e, DiscHGEdgeIn) else DiscHGEdgeIn(**dict(e)) for e in (raw.get("edges") or [])],
            )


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
        if _TERMINAL_FAILURE_RE.search(summary_txt):
            return "failed"
        if _TERMINAL_SUCCESS_RE.search(summary_txt):
            return "succeeded"
        m_sc = _TERMINAL_SCORE_RE.search(summary_txt)
        if m_sc:
            try:
                sc_val = float(m_sc.group(1))
                return "succeeded" if sc_val > 0.0 else "failed"
            except ValueError:
                pass
        n_edges = len(edges)
        n_redundant = sum(1 for (sc,) in edges if sc == "redundant_retry")
        if n_edges >= 4 and (n_redundant / max(1, n_edges)) >= 0.45:
            return "failed"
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
        source_role: str = "environment",
        source_spans: dict[str, str] | None = None,
    ) -> int:
        """Insert SHA-256 anchored structured numerical observations verified against environment feedback text."""
        norm_role = (source_role or "").strip().lower()
        if norm_role not in ("environment", "feedback"):
            return 0
        if int(episode_id) <= 0 or int(turn_index) < 0:
            return 0
        clean_slot = re.sub(r"[^a-z0-9_]+", "_", (slot_key or "obs").lower()).strip("_") or "obs"
        clean_reg = (regime or "global").strip()[:120] or "global"
        if not metrics:
            return 0
        dims_str = json.dumps(dims or {}, sort_keys=True, ensure_ascii=False)
        with self._lock:
            t_row = self._conn.execute(
                "SELECT sha256, content FROM turns WHERE episode_id=? AND turn_index=? AND role='feedback' ORDER BY turn_id DESC LIMIT 1",
                (episode_id, turn_index),
            ).fetchone()
            if not t_row or not t_row[0]:
                return 0
            anc_sha = str(t_row[0])
            fb_content = str(t_row[1] or "")
            if not fb_content:
                return 0
            rows_to_insert: list[tuple[int, int, str, str, str, str, float, str]] = []
            for k, v in metrics.items():
                mk = str(k).strip()
                if not mk or isinstance(v, bool):
                    return 0
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    return 0
                if math.isnan(fv) or math.isinf(fv):
                    return 0
                if source_spans is not None and k in source_spans:
                    span_txt = str(source_spans[k] or "")
                    if not span_txt or span_txt not in fb_content or not _text_contains_metric_value(span_txt, fv):
                        return 0
                elif not _text_contains_metric_value(fb_content, fv):
                    return 0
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
        used = _utf8_len(lines[0]) + 1
        delivered = 0
        for r in shown:
            row_obj = {
                c: (v[:300] + "..." if isinstance(v, str) and len(v) > 300 else v)
                for c, v in zip(cols, r)
            }
            ln = json.dumps(row_obj, ensure_ascii=False)
            ln_bytes = _utf8_len(ln) + 1
            if used + ln_bytes > max_chars - 160:
                truncated = True
                break
            lines.append(ln)
            used += ln_bytes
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
        post_recent_clean = [
            e["episode_id"]
            for e in recent_list
            if e["episode_id"] >= changepoint_ep and outcomes.get(e["episode_id"]) != "failed"
        ][:k_recent]
        post_recent_failed = [
            e["episode_id"]
            for e in recent_list
            if e["episode_id"] >= changepoint_ep and outcomes.get(e["episode_id"]) == "failed"
        ]
        pre_recent_failed = [
            e["episode_id"]
            for e in recent_list
            if e["episode_id"] < changepoint_ep and outcomes.get(e["episode_id"]) == "failed"
        ]
        need_cold_post_bootstrap = bool(changepoint_ep > 0 and not post_recent_clean and post_recent_failed)
        pre_clean_cap = max(0, k_recent - len(post_recent_clean) - (1 if need_cold_post_bootstrap else 0))
        pre_recent_clean = [
            e["episode_id"]
            for e in recent_list
            if e["episode_id"] < changepoint_ep and outcomes.get(e["episode_id"]) != "failed"
        ][:pre_clean_cap]
        clean_recent_ids = post_recent_clean + pre_recent_clean
        fallback_recent = (post_recent_failed + pre_recent_failed)[: max(0, k_recent - len(clean_recent_ids))]
        recent_ids = (clean_recent_ids + fallback_recent)[:k_recent]

        post_fts_clean = [
            eid
            for eid in fts_ep_ids
            if eid >= changepoint_ep
            and outcomes.get(eid) != "failed"
            and eid not in post_recent_clean
            and eid in by_ep
        ][:k_fts]
        pre_fts_clean = [
            eid
            for eid in fts_ep_ids
            if eid < changepoint_ep
            and outcomes.get(eid) != "failed"
            and eid not in clean_recent_ids
            and eid not in post_fts_clean
            and eid in by_ep
        ][: max(0, k_fts - len(post_fts_clean))]
        post_fts_failed = [
            eid
            for eid in fts_ep_ids
            if eid >= changepoint_ep
            and outcomes.get(eid) == "failed"
            and eid not in recent_ids
            and eid in by_ep
        ]
        pre_fts_failed = [
            eid
            for eid in fts_ep_ids
            if eid < changepoint_ep
            and outcomes.get(eid) == "failed"
            and eid not in recent_ids
            and eid in by_ep
        ]
        fts_failed = (post_fts_failed + pre_fts_failed)[: max(0, k_fts - len(post_fts_clean) - len(pre_fts_clean))]
        fts_only = post_fts_clean + pre_fts_clean + fts_failed
        ordered_ids = fts_only + list(reversed(recent_ids))

        rendered_by_id: dict[int, tuple[int, str, str]] = {}
        rendered_blocks: list[tuple[int, str, str]] = []
        for eid in ordered_ids:
            if eid in rendered_by_id:
                continue
            ep_meta = by_ep.get(eid)
            if not ep_meta:
                continue
            out_tag = outcomes.get(eid, "neutral").upper()
            cp_prefix = "PRE_CHANGEPOINT|" if (changepoint_ep > 0 and eid < changepoint_ep) else ""
            tag = f"{cp_prefix}FTS5_MATCH|{out_tag}" if eid in fts_ep_ids else f"{cp_prefix}RECENT|{out_tag}"
            rendered = self.render_episode_evidence(ep_meta, turn_cap=1600)
            if rendered:
                entry = (eid, tag, rendered)
                rendered_by_id[eid] = entry
                rendered_blocks.append(entry)

        header = "=== [VERBATIM M0 EVIDENCE (Bounded & Loop-Compressed via E)] ==="
        footer = "=== [END M0 EVIDENCE] ==="
        budget = max(0, int(max_chars) - _utf8_len(header) - _utf8_len(footer) - 8)

        if changepoint_ep > 0 and post_recent_clean:
            tier1_ids = [post_recent_clean[0], *post_fts_clean, *post_recent_clean[1:]]
        elif need_cold_post_bootstrap:
            tier1_ids = [post_recent_failed[0]]
        else:
            tier1_ids = [*post_fts_clean, *post_recent_clean]
        tier2_ids = [*pre_fts_clean, *pre_recent_clean]
        tier3_ids = [
            *[eid for eid in fts_failed if eid >= changepoint_ep],
            *[eid for eid in fallback_recent if eid >= changepoint_ep],
            *[eid for eid in fts_failed if eid < changepoint_ep],
            *[eid for eid in fallback_recent if eid < changepoint_ep],
        ]
        priority_list: list[tuple[int, str, str]] = []
        seen_prio: set[int] = set()
        for eid in [*tier1_ids, *tier2_ids, *tier3_ids]:
            if eid not in seen_prio and eid in rendered_by_id:
                seen_prio.add(eid)
                priority_list.append(rendered_by_id[eid])
        kept_ids: set[int] = set()
        selected: list[tuple[int, str, str]] = []
        used = 0
        for eid, tag, txt in priority_list:
            entry_txt = f"({tag})\n{txt}"
            need = _utf8_len(entry_txt) + 2
            if used + need <= budget:
                kept_ids.add(eid)
                used += need
            elif not kept_ids and budget > 400:
                tag_overhead = _utf8_len(f"({tag})\n") + 8
                avail_bytes = max(120, budget - tag_overhead)
                ratio = len(txt) / max(1, _utf8_len(txt))
                char_cap = max(80, int(avail_bytes * ratio))
                clipped, _ = base._clip_head_tail(txt, char_cap, base.sha256_text(txt))
                while _utf8_len(clipped) > avail_bytes and char_cap > 40:
                    char_cap = max(40, int(char_cap * 0.8))
                    clipped, _ = base._clip_head_tail(txt, char_cap, base.sha256_text(txt))
                if _utf8_len(clipped) <= avail_bytes:
                    selected.append((eid, tag, clipped))
                    kept_ids.add(eid)
                    used = _utf8_len(f"({tag})\n{clipped}")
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
            "chars": _utf8_len(block),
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
        if eid < int(episode_id) and store.classify_episode_outcome(eid) == target_opposite:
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
    compiled_at_ep: int = 0
    contrast_positive_ep: Optional[int] = None
    contrast_failed_ep: Optional[int] = None
    verified_support_eps: list[int] = field(default_factory=list)
    unverified: bool = False
    is_composite: bool = False
    constituent_support_groups: list[list[int]] = field(default_factory=list)
    min_constituent_support_ep: int = 0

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
            "verified_support_eps": list(self.verified_support_eps),
            "unverified": self.unverified,
            "keys": list(self.keys),
            "anchor_ctx_keys": list(self.anchor_ctx_keys),
            "merged_into": self.merged_into,
            "compiled_at_ep": self.compiled_at_ep,
            "contrast_positive_ep": self.contrast_positive_ep,
            "contrast_failed_ep": self.contrast_failed_ep,
            "is_composite": self.is_composite,
            "min_constituent_support_ep": self.min_constituent_support_ep,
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
        self.failed_episodes: set[int] = set()

    def note_changepoint(self, at_episode: int, reason: str = "changepoint_notice") -> None:
        """Advance regime epoch when an explicit environment drift/invalidation notice fires."""
        ep_i = max(1, int(at_episode))
        if ep_i <= self.last_changepoint_ep:
            return
        self.current_epoch += 1
        self.last_changepoint_ep = ep_i
        self.changepoints.append({"epoch": self.current_epoch, "at_episode": ep_i, "reason": str(reason)[:120]})

    def valid_supporting_anchors(
        self,
        node: DiscHyperNode,
        *,
        now_episode: int = 0,
        min_ep: int = 1,
    ) -> list[int]:
        """Return deduplicated verified supporting anchors within `[min_ep, now_episode]`, excluding failed episodes."""
        if node.unverified:
            return []
        upper = int(now_episode)
        candidate_eps = (
            node.verified_support_eps
            if (node.status == "DRAFT" and node.verified_support_eps)
            else node.anchors
        )
        out: list[int] = []
        for raw_a in candidate_eps:
            a = int(raw_a)
            if a < min_ep:
                continue
            if upper > 0 and a > upper:
                continue
            if a in self.failed_episodes or (node.contrast_failed_ep is not None and a == node.contrast_failed_ep):
                continue
            if a not in out:
                out.append(a)
        return out

    def corroborated_support_count(
        self,
        node: DiscHyperNode,
        *,
        now_episode: int = 0,
        min_ep: int = 1,
    ) -> int:
        """Return independent verified corroboration count across all clauses (never inflating composite union size)."""
        if node.unverified:
            return 0
        valid_anc = self.valid_supporting_anchors(node, now_episode=now_episode, min_ep=min_ep)
        if not valid_anc:
            return 0
        if not node.is_composite:
            return len(valid_anc)
        if not node.constituent_support_groups:
            return 1
        upper = int(now_episode)
        floor_ep = max(1, int(min_ep))
        clause_counts: list[int] = []
        for grp in node.constituent_support_groups:
            seen_g: set[int] = set()
            for raw_a in grp:
                a = int(raw_a)
                if a < floor_ep:
                    continue
                if upper > 0 and a > upper:
                    continue
                if a in self.failed_episodes:
                    continue
                seen_g.add(a)
            clause_counts.append(len(seen_g))
        return min(clause_counts) if clause_counts else 0

    def is_stale_pre_changepoint_negative(self, node: DiscHyperNode, now_episode: int) -> bool:
        """Return True iff a changepoint occurred and FALSIFIED `node` has zero evidence in `[cp_ep, now_episode]`."""
        cp_ep = int(self.last_changepoint_ep or 0)
        if cp_ep <= 0:
            return False
        if node.unverified:
            return True
        upper = int(now_episode)
        ev_eps = list(node.anchors) if node.anchors else ([int(node.source_ep)] if int(node.source_ep or 0) > 0 else [])
        for raw_a in ev_eps:
            a = int(raw_a)
            if a >= cp_ep and (upper <= 0 or a <= upper):
                return False
        return True

    def is_pre_changepoint_unverified(self, node: DiscHyperNode, now_episode: int) -> bool:
        """Return True iff unverified or a changepoint occurred and `node` (or any constituent) lacks support in `[cp_ep, now_episode]`."""
        cp_ep = int(self.last_changepoint_ep or 0)
        if cp_ep <= 0:
            return False
        if node.unverified:
            return True
        post_anchors = self.valid_supporting_anchors(node, now_episode=now_episode, min_ep=cp_ep)
        if len(post_anchors) == 0:
            return True
        if node.is_composite:
            upper = int(now_episode)
            if node.constituent_support_groups:
                for grp in node.constituent_support_groups:
                    grp_ok = [
                        int(a)
                        for a in grp
                        if int(a) >= cp_ep
                        and (upper <= 0 or int(a) <= upper)
                        and int(a) not in self.failed_episodes
                    ]
                    if not grp_ok:
                        return True
            elif int(node.min_constituent_support_ep or 0) < cp_ep:
                return True
        return False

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
        exact_anchors: Optional[Iterable[int]] = None,
        max_anchor_ep: Optional[int] = None,
        compiled_at_ep: int = 0,
        contrast_positive_ep: Optional[int] = None,
        contrast_failed_ep: Optional[int] = None,
        source_turn_ids: Optional[list[int]] = None,
        transcript_text: str = "",
        ctx_keys: Iterable[str] = (),
        verified_support_eps: Optional[Iterable[int]] = None,
        unverified: Optional[bool] = None,
        quote_verified_override: Optional[bool] = None,
        is_composite: bool = False,
        constituent_support_groups: Optional[list[list[int]]] = None,
        min_constituent_support_ep: int = 0,
        allow_dedup: bool = True,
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
        if quote_verified_override is not None:
            quote_verified = bool(quote_verified_override)
        else:
            quote_verified = bool(quote and transcript_text and _contains_verbatim_span(transcript_text, quote))

        prop_keys = base.entity_keys(f"{proposition} {regime} {' '.join(conds)}")
        if transcript_text:
            keys = sorted(prop_keys & base.entity_keys(transcript_text)) or sorted(prop_keys)
        else:
            keys = sorted(prop_keys)

        anchors: list[int] = []
        raw_anchor_seq = (
            [int(x) for x in exact_anchors if x]
            if exact_anchors is not None
            else ([int(source_ep)] if source_ep else []) + [int(x) for x in extra_anchors if x]
        )
        for a in raw_anchor_seq:
            if a <= 0:
                continue
            if max_anchor_ep is not None and a > int(max_anchor_ep):
                continue
            if a not in anchors and len(anchors) < MAX_ANCHORS_PER_NODE:
                anchors.append(a)

        v_eps: list[int] = []
        if verified_support_eps is not None:
            for raw_v in verified_support_eps:
                vi = int(raw_v)
                if vi <= 0:
                    continue
                if max_anchor_ep is not None and vi > int(max_anchor_ep):
                    continue
                if vi not in self.failed_episodes and vi not in v_eps and len(v_eps) < MAX_ANCHORS_PER_NODE:
                    v_eps.append(vi)
        elif norm_status == "DRAFT":
            for a in anchors:
                if a not in self.failed_episodes and (contrast_failed_ep is None or a != int(contrast_failed_ep)):
                    if a not in v_eps:
                        v_eps.append(a)

        if unverified is None:
            is_unverified = (len(v_eps) == 0) if norm_status == "DRAFT" else False
        else:
            is_unverified = bool(unverified)
            if is_unverified:
                v_eps = []

        dkey = self._dedup_key(slot_key, norm_status, proposition, regime)
        if allow_dedup and dkey in self._dedup_to_nid:
            nid = self._dedup_to_nid[dkey]
            existing = self.nodes[nid]
            if existing.status != "SUPERSEDED":
                for a in anchors:
                    if a not in existing.anchors and len(existing.anchors) < MAX_ANCHORS_PER_NODE:
                        existing.anchors.append(a)
                for vi in v_eps:
                    if vi not in existing.verified_support_eps and len(existing.verified_support_eps) < MAX_ANCHORS_PER_NODE:
                        existing.verified_support_eps.append(vi)
                if existing.status == "DRAFT" and existing.verified_support_eps:
                    existing.unverified = False
                elif existing.status != "DRAFT" and not is_unverified:
                    existing.unverified = False
                # Keep (source_ep, source_turn_ids, quote, quote_verified) bound as one atomic witness tuple!
                if quote_verified and (
                    not existing.quote_verified
                    or (existing.status == "FALSIFIED" and int(source_ep) > int(existing.source_ep or 0))
                ):
                    existing.source_ep = int(source_ep)
                    existing.source_turn_ids = list(source_turn_ids or [])[:8]
                    existing.quote = quote
                    existing.quote_verified = True
                if compiled_at_ep > 0:
                    existing.compiled_at_ep = max(existing.compiled_at_ep, int(compiled_at_ep))
                if contrast_positive_ep is not None and existing.contrast_positive_ep is None:
                    existing.contrast_positive_ep = int(contrast_positive_ep)
                if contrast_failed_ep is not None and existing.contrast_failed_ep is None:
                    existing.contrast_failed_ep = int(contrast_failed_ep)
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
            verified_support_eps=v_eps,
            unverified=is_unverified,
            keys=keys,
            anchor_ctx_keys=sorted(set(ctx_keys)),
            compiled_at_ep=int(compiled_at_ep),
            contrast_positive_ep=int(contrast_positive_ep) if contrast_positive_ep is not None else None,
            contrast_failed_ep=int(contrast_failed_ep) if contrast_failed_ep is not None else None,
            is_composite=bool(is_composite),
            constituent_support_groups=[list(g) for g in (constituent_support_groups or [])],
            min_constituent_support_ep=int(min_constituent_support_ep),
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
        target_str = str(target_id or "").strip()
        if not target_str:
            return None
        if kind == "requires":
            # Never drop self-dependencies or unknown/missing prerequisite targets at ingestion!
            srcs = [s for s in source_ids if s in self.nodes]
            if not srcs:
                return None
        else:
            srcs = [s for s in source_ids if s in self.nodes and s != target_str]
            if not srcs or target_str not in self.nodes:
                return None
        srcs = sorted(set(srcs), key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
        for e in self.edges:
            if e.kind == kind and e.source_ids == srcs and e.target_id == target_str:
                if int(episode_id) > e.episode_id:
                    e.episode_id = int(episode_id)
                return e.edge_id
        self._edge_seq += 1
        eid = f"E{self._edge_seq}"
        self.edges.append(
            base.HyperEdge(
                edge_id=eid,
                kind=kind,
                source_ids=srcs,
                target_id=target_str,
                rationale=(rationale or "").strip()[:240],
                episode_id=int(episode_id),
            )
        )
        return eid

    def _incoming_corrects(self, nid: str) -> list[base.HyperEdge]:
        return [
            e
            for e in self.edges
            if e.kind == "corrects" and (e.target_id == nid or self._resolve_active_target(e.target_id) == nid)
        ]

    def _resolve_active_target(self, pid: str) -> str | None:
        if pid not in self.nodes:
            return None
        seen: set[str] = set()
        cur = pid
        while cur in self.nodes and self.nodes[cur].status == "SUPERSEDED":
            nxt = self.nodes[cur].merged_into
            if not nxt or cur in seen:
                return None
            seen.add(cur)
            cur = nxt
        return cur if cur in self.nodes else None

    def _node_evidence_ep(self, nid: str) -> int:
        node = self.nodes.get(nid)
        if node is None:
            return 0
        valid_eps = self.valid_supporting_anchors(node)
        if valid_eps:
            return max(valid_eps)
        return max(0, int(node.source_ep or 0))

    def _corrects_chronology_stamp(self, edge: base.HyperEdge, resolved_srcs: list[str]) -> tuple[int, int, int]:
        src_ep = min((self._node_evidence_ep(s) for s in resolved_srcs), default=0)
        edge_ep = max(0, int(edge.episode_id or 0))
        return (max(src_ep, edge_ep), edge_ep, src_ep)

    def _solve_validity(
        self,
    ) -> tuple[set[str], set[str], set[str], set[str], dict[str, list[str]], dict[str, list[str]]]:
        """Solve Stratified / Well-Founded fixed point over `requires` grounding and chronological `corrects`."""
        superseded_ids = {nid for nid, n in self.nodes.items() if n.status == "SUPERSEDED"}
        explicit_falsified = {
            nid for nid, n in self.nodes.items() if n.status == "FALSIFIED" and not n.unverified
        }
        unverified_ids = {
            nid for nid, n in self.nodes.items() if n.status != "SUPERSEDED" and n.unverified
        }
        raw_candidates = {
            nid for nid, n in self.nodes.items() if n.status == "DRAFT" and not n.unverified
        }
        verified_corrector_pool = set(raw_candidates)

        raw_requires: dict[str, list[tuple[str, str | None]]] = {}
        norm_corrects: list[tuple[base.HyperEdge, list[str], str, tuple[int, int, int]]] = []
        outgoing_corrects: dict[str, set[str]] = {}

        for e in self.edges:
            if e.kind == "requires":
                resolved_t = self._resolve_active_target(e.target_id)
                for raw_s in e.source_ids:
                    res_s = self._resolve_active_target(raw_s) or raw_s
                    raw_requires.setdefault(res_s, []).append((e.target_id, resolved_t))
            elif e.kind == "corrects":
                resolved_t = self._resolve_active_target(e.target_id) or e.target_id
                res_srcs: list[str] = []
                for raw_s in e.source_ids:
                    rs = self._resolve_active_target(raw_s) or raw_s
                    if rs != resolved_t and rs not in res_srcs:
                        res_srcs.append(rs)
                if not res_srcs:
                    continue
                stamp = self._corrects_chronology_stamp(e, res_srcs)
                norm_corrects.append((e, res_srcs, resolved_t, stamp))
                for rs in res_srcs:
                    outgoing_corrects.setdefault(rs, set()).add(resolved_t)

        def _grounded_under(pool_candidates: set[str], excluded: set[str]) -> set[str]:
            avail = pool_candidates - excluded
            grounded: set[str] = set()
            while True:
                added = False
                for nid in sorted(avail - grounded):
                    reqs = raw_requires.get(nid, [])
                    if all(res_t is not None and res_t in grounded for (_, res_t) in reqs):
                        grounded.add(nid)
                        added = True
                if not added:
                    break
            return grounded

        def _transitive_reqs(nid: str, allowed_set: set[str]) -> tuple[list[str], list[str]]:
            reqs: list[str] = []
            broken: list[str] = []
            queue = list(raw_requires.get(nid, []))
            visited: set[str] = set()
            while queue:
                orig_t, res_t = queue.pop(0)
                key_t = res_t if res_t is not None else orig_t
                if key_t in visited:
                    continue
                visited.add(key_t)
                if key_t == nid or res_t is None or res_t not in allowed_set:
                    broken.append(key_t)
                else:
                    reqs.append(res_t)
                    queue.extend(raw_requires.get(res_t, []))
            return reqs, broken

        # Exclude internally inconsistent self-undermining correctors (nodes correcting their own prerequisite).
        base_grounded0 = _grounded_under(raw_candidates, set())
        self_undermined_map: dict[str, list[str]] = {}
        for nid in sorted(base_grounded0):
            t_reqs, _ = _transitive_reqs(nid, base_grounded0)
            und = [r for r in t_reqs if r in outgoing_corrects.get(nid, set())]
            if und:
                self_undermined_map[nid] = und

        base_candidates = raw_candidates - set(self_undermined_map.keys())

        def _undominated_corrects(current_u: set[str]) -> list[tuple[list[str], str, tuple[int, int, int]]]:
            eligible_in_u = [
                (srcs, tgt, st)
                for (_e, srcs, tgt, st) in norm_corrects
                if all(s in current_u and s in verified_corrector_pool for s in srcs)
            ]
            active_edges: list[tuple[list[str], str, tuple[int, int, int]]] = []
            for (_e, srcs, tgt, st) in norm_corrects:
                if not all(s in verified_corrector_pool for s in srcs):
                    continue
                dominated = any(
                    tgt in rev_srcs
                    and any(s in rev_tgt_set for s in srcs)
                    and rev_st > st
                    for (rev_srcs, rev_tgt, rev_st) in eligible_in_u
                    for rev_tgt_set in ({rev_tgt},)
                )
                if not dominated:
                    active_edges.append((srcs, tgt, st))
            return active_edges

        def _superseded_by(correctors: set[str], current_u: set[str]) -> set[str]:
            out: set[str] = set()
            for srcs, tgt, _st in _undominated_corrects(current_u):
                if tgt in base_candidates and all(s in correctors and s in verified_corrector_pool for s in srcs):
                    out.add(tgt)
            return out

        # Well-Founded alternating fixed point (L, U)
        upper_u = _grounded_under(base_candidates, set())
        lower_l: set[str] = set()
        seen_states: set[tuple[frozenset[str], frozenset[str]]] = set()
        max_iters = len(base_candidates) * 2 + 6
        for _ in range(max_iters):
            state_key = (frozenset(lower_l), frozenset(upper_u))
            if state_key in seen_states:
                break
            seen_states.add(state_key)
            next_l = _grounded_under(base_candidates, _superseded_by(upper_u, upper_u))
            next_u = _grounded_under(base_candidates, _superseded_by(next_l, upper_u))
            if next_l == lower_l and next_u == upper_u:
                break
            lower_l, upper_u = next_l, next_u

        active_ids = set(lower_l)
        corrected_drafts = _superseded_by(active_ids, upper_u) & base_candidates
        falsified_ids = explicit_falsified | corrected_drafts
        withheld_ids = (
            (set(self.nodes.keys()) - superseded_ids - active_ids - falsified_ids)
            | unverified_ids
        )

        req_closure: dict[str, list[str]] = {}
        for nid in sorted(active_ids):
            reqs, _ = _transitive_reqs(nid, active_ids)
            if reqs:
                req_closure[nid] = reqs

        broken_prereqs: dict[str, list[str]] = {}
        for nid in sorted(withheld_ids):
            if nid in unverified_ids:
                broken_prereqs[nid] = ["unverified_support"]
            elif nid in self_undermined_map:
                broken_prereqs[nid] = list(self_undermined_map[nid])
            elif nid in (upper_u - lower_l):
                broken_prereqs[nid] = ["unresolved_conflict"]
            else:
                _, brk = _transitive_reqs(nid, active_ids)
                broken_prereqs[nid] = brk if brk else ["ungrounded_cycle"]

        return active_ids, falsified_ids, withheld_ids, superseded_ids, req_closure, broken_prereqs

    def _is_base_active(self, nid: str, _visiting: set[str] | None = None) -> bool:
        active_ids, _, _, _, _, _ = self._solve_validity()
        return nid in active_ids

    def live_correctors(self, nid: str) -> list[str]:
        active_ids, _, _, _, _, _ = self._solve_validity()
        out: list[str] = []
        allowed_u = active_ids | {nid}
        # Compute undominated incoming corrects from active_ids
        cand_edges: list[tuple[str, tuple[int, int, int]]] = []
        for e in self._incoming_corrects(nid):
            res_srcs = [self._resolve_active_target(s) or s for s in e.source_ids]
            res_srcs = [s for s in res_srcs if s != nid]
            if not res_srcs or not all(s in active_ids for s in res_srcs):
                continue
            st = self._corrects_chronology_stamp(e, res_srcs)
            # Verify no reverse edge from nid (if nid were in allowed_u) strictly dominates st
            rev_dominated = False
            if nid in self.nodes and self.nodes[nid].status == "DRAFT" and not self.nodes[nid].unverified:
                for e_rev in self.edges:
                    if e_rev.kind != "corrects":
                        continue
                    rev_tgt = self._resolve_active_target(e_rev.target_id) or e_rev.target_id
                    if rev_tgt not in res_srcs:
                        continue
                    rev_srcs = [self._resolve_active_target(x) or x for x in e_rev.source_ids]
                    if nid in rev_srcs and all(x in allowed_u for x in rev_srcs):
                        if self._corrects_chronology_stamp(e_rev, rev_srcs) > st:
                            rev_dominated = True
                            break
            if not rev_dominated:
                for s in res_srcs:
                    cand_edges.append((s, st))
        cand_edges.sort(key=lambda item: item[1], reverse=True)
        for s, _ in cand_edges:
            if s not in out:
                out.append(s)
        return out

    def _shares_corrects_edge(self, a_id: str, b_id: str) -> bool:
        for e in self.edges:
            if e.kind != "corrects":
                continue
            if (e.target_id == a_id and b_id in e.source_ids) or (e.target_id == b_id and a_id in e.source_ids):
                return True
        return False

    def compact_supplement_clusters(
        self,
        max_chain_nodes: int = 2,
        now_episode: int = 0,
    ) -> dict[str, Any]:
        """Fold active `supplements` clusters exceeding `max_chain_nodes` with preflight dedup & changepoint safety."""
        compacted = 0
        superseded_count = 0
        merged_ids: list[str] = []
        eff_now = int(now_episode) if int(now_episode) > 0 else max(
            (int(n.source_ep or 0) for n in self.nodes.values()),
            default=0,
        )

        active_ids, _, _, _, _, _ = self._solve_validity()

        # Group active incoming supplements by active base target
        supp_by_target: dict[str, list[str]] = {}
        for e in self.edges:
            if e.kind != "supplements":
                continue
            if e.target_id not in active_ids:
                continue
            for s in e.source_ids:
                if s in active_ids and s != e.target_id:
                    lst = supp_by_target.setdefault(e.target_id, [])
                    if s not in lst:
                        lst.append(s)

        def _constituent_groups_for(node: DiscHyperNode) -> list[list[int]]:
            if node.is_composite and node.constituent_support_groups:
                return [list(g) for g in node.constituent_support_groups]
            sup = self.valid_supporting_anchors(node, now_episode=eff_now)
            return [sup]

        for base_id, supp_ids in sorted(supp_by_target.items()):
            active_ids, _, _, _, _, _ = self._solve_validity()
            if base_id not in active_ids:
                continue
            base_node = self.nodes[base_id]
            if base_node.unverified:
                continue
            base_pre_cp = self.is_pre_changepoint_unverified(base_node, eff_now)

            # Only fold supplements in the exact same changepoint verification class as base_node!
            same_class_supps = [
                s
                for s in supp_ids
                if s in active_ids
                and not self.nodes[s].unverified
                and self.is_pre_changepoint_unverified(self.nodes[s], eff_now) == base_pre_cp
            ]
            if len(same_class_supps) <= max_chain_nodes:
                continue

            # Greedily pack base + non-conflicting supplements up to MAX_ANCHORS_PER_NODE (32) anchors
            folded_ids: list[str] = [base_id]
            union_anchors: list[int] = []
            for a in self.valid_supporting_anchors(base_node, now_episode=eff_now):
                if a and a not in union_anchors:
                    union_anchors.append(a)
            for a in base_node.anchors:
                if a and a not in self.failed_episodes and a not in union_anchors and len(union_anchors) < MAX_ANCHORS_PER_NODE:
                    union_anchors.append(a)

            for sid in same_class_supps:
                if any(self._shares_corrects_edge(sid, fid) for fid in folded_ids):
                    continue
                cand_anchors = list(union_anchors)
                for a in self.nodes[sid].anchors:
                    if a and a not in self.failed_episodes and a not in cand_anchors:
                        cand_anchors.append(a)
                if len(cand_anchors) <= MAX_ANCHORS_PER_NODE:
                    folded_ids.append(sid)
                    union_anchors = cand_anchors
            if len(folded_ids) - 1 <= max_chain_nodes:
                continue

            # Synthesize compact non-redundant proposition & qualifiers from folded cluster
            props: list[str] = [base_node.proposition]
            conds: list[str] = list(base_node.conditions)
            omits: list[str] = list(base_node.omissions)
            turn_ids: list[int] = list(base_node.source_turn_ids)
            ctx_keys: set[str] = set(base_node.anchor_ctx_keys)
            const_groups: list[list[int]] = _constituent_groups_for(base_node)

            evidence_candidates = [
                self.nodes[x].source_ep
                for x in folded_ids
                if self.nodes[x].source_ep in union_anchors
            ]
            if evidence_candidates:
                evidence_source_ep = max(evidence_candidates)
            elif union_anchors:
                evidence_source_ep = max(union_anchors)
            else:
                evidence_source_ep = base_node.source_ep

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
                const_groups.extend(_constituent_groups_for(sn))

            min_const_ep = min((max(g, default=0) for g in const_groups), default=0)
            merged_prop = " ; ".join(props)[:300]
            same_single_ep = len({int(self.nodes[x].source_ep or 0) for x in folded_ids}) == 1
            comp_quote = base_node.quote if (same_single_ep and int(base_node.source_ep or 0) == int(evidence_source_ep)) else ""
            comp_qv = bool(base_node.quote_verified) if comp_quote else False
            comp_turns = list(base_node.source_turn_ids) if comp_quote else []
            norm_reg = (base_node.regime or "global").strip()[:140] or "global"
            norm_slot = re.sub(r"[^a-z0-9_]+", "_", (base_node.slot_key or "general").lower()).strip("_") or "general"
            dkey = self._dedup_key(norm_slot, "DRAFT", merged_prop, norm_reg)
            folded_set = set(folded_ids)

            # Preflight dedup collision & capacity check BEFORE mutating any node!
            existing_id = self._dedup_to_nid.get(dkey)
            if existing_id is not None and self.nodes[existing_id].status != "SUPERSEDED":
                if existing_id in folded_set:
                    # Allocate a fresh successor node so no folded member is mutated in-place before supersession
                    merged_id = self.add_node(
                        slot_key=base_node.slot_key,
                        kind=base_node.kind,
                        role=base_node.role,
                        status="DRAFT",
                        proposition=merged_prop,
                        regime=base_node.regime,
                        conditions=conds,
                        omissions=omits,
                        quote=comp_quote,
                        quote_verified_override=comp_qv,
                        source_ep=evidence_source_ep,
                        exact_anchors=union_anchors,
                        verified_support_eps=union_anchors,
                        unverified=False,
                        compiled_at_ep=int(now_episode),
                        source_turn_ids=comp_turns,
                        ctx_keys=ctx_keys,
                        is_composite=True,
                        constituent_support_groups=const_groups,
                        min_constituent_support_ep=min_const_ep,
                        allow_dedup=False,
                    )
                else:
                    existing = self.nodes[existing_id]
                    if (
                        existing.status != "DRAFT"
                        or existing.unverified
                        or existing_id not in active_ids
                        or self.is_pre_changepoint_unverified(existing, eff_now) != base_pre_cp
                        or any(self._shares_corrects_edge(existing_id, fid) for fid in folded_ids)
                    ):
                        continue
                    combined_anchors = list(existing.anchors)
                    for a in union_anchors:
                        if a not in combined_anchors:
                            combined_anchors.append(a)
                    if len(combined_anchors) > MAX_ANCHORS_PER_NODE:
                        continue
                    combined_verified = list(existing.verified_support_eps)
                    for a in union_anchors:
                        if a not in combined_verified and a not in self.failed_episodes:
                            combined_verified.append(a)
                    if len(combined_verified) > MAX_ANCHORS_PER_NODE:
                        continue
                    if not existing.is_composite:
                        existing_sup = self.valid_supporting_anchors(existing, now_episode=eff_now)
                        existing.is_composite = True
                        existing.constituent_support_groups = [existing_sup, *const_groups]
                    else:
                        existing.constituent_support_groups.extend(const_groups)
                    existing.min_constituent_support_ep = min(
                        (max(g, default=0) for g in existing.constituent_support_groups),
                        default=0,
                    )
                    existing.anchors = combined_anchors
                    existing.verified_support_eps = combined_verified
                    if int(evidence_source_ep or 0) > int(existing.source_ep or 0):
                        existing.source_ep = int(evidence_source_ep)
                        existing.quote = ""
                        existing.quote_verified = False
                        existing.source_turn_ids = []
                    existing.compiled_at_ep = max(int(existing.compiled_at_ep or 0), int(now_episode))
                    for c in conds:
                        if c not in existing.conditions and len(existing.conditions) < 3:
                            existing.conditions.append(c)
                    for o in omits:
                        if o not in existing.omissions and len(existing.omissions) < 3:
                            existing.omissions.append(o)
                    merged_id = existing_id
            else:
                merged_id = self.add_node(
                    slot_key=base_node.slot_key,
                    kind=base_node.kind,
                    role=base_node.role,
                    status="DRAFT",
                    proposition=merged_prop,
                    regime=base_node.regime,
                    conditions=conds,
                    omissions=omits,
                    quote=comp_quote,
                    quote_verified_override=comp_qv,
                    source_ep=evidence_source_ep,
                    exact_anchors=union_anchors,
                    verified_support_eps=union_anchors,
                    unverified=False,
                    compiled_at_ep=int(now_episode),
                    source_turn_ids=comp_turns,
                    ctx_keys=ctx_keys,
                    is_composite=True,
                    constituent_support_groups=const_groups,
                    min_constituent_support_ep=min_const_ep,
                    allow_dedup=False,
                )

            if merged_id is None or merged_id in folded_set:
                continue

            for fid in folded_ids:
                self.nodes[fid].status = "SUPERSEDED"
                self.nodes[fid].merged_into = merged_id
            # Collapse any prior multi-hop merged_into pointers to 1 hop
            for n in self.nodes.values():
                if n.merged_into in folded_set:
                    n.merged_into = merged_id

            # Carry forward external requires/supplements/corrects edges onto merged_id preserving edge chronology
            existing_edges = list(self.edges)
            for e in existing_edges:
                edge_ep = int(e.episode_id) if int(e.episode_id) > 0 else int(evidence_source_ep)
                if e.kind == "requires":
                    if any(s in folded_set for s in e.source_ids) and e.target_id not in folded_set:
                        self.add_edge("requires", [merged_id], e.target_id, e.rationale, edge_ep)
                    elif e.target_id in folded_set:
                        ext_srcs = [s for s in e.source_ids if s not in folded_set]
                        if ext_srcs:
                            self.add_edge("requires", ext_srcs, merged_id, e.rationale, edge_ep)
                elif e.kind == "supplements" and e.target_id in folded_set:
                    rem_srcs = [
                        s
                        for s in e.source_ids
                        if s not in folded_set and s in self.nodes and self.nodes[s].status == "DRAFT"
                    ]
                    if rem_srcs:
                        self.add_edge("supplements", rem_srcs, merged_id, e.rationale, edge_ep)
                elif e.kind == "corrects":
                    if any(s in folded_set for s in e.source_ids) and e.target_id not in folded_set:
                        new_srcs = [merged_id if s in folded_set else s for s in e.source_ids]
                        self.add_edge("corrects", new_srcs, e.target_id, e.rationale, edge_ep)
                    elif e.target_id in folded_set:
                        ext_srcs = [s for s in e.source_ids if s not in folded_set]
                        if ext_srcs:
                            self.add_edge("corrects", ext_srcs, merged_id, e.rationale, edge_ep)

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
        """Compute fail-closed closure Cl_T over active DRAFT, withheld, and FALSIFIED nodes."""
        c = ctx_keys - bg_keys
        (
            active_ids,
            falsified_ids,
            withheld_ids,
            superseded_ids,
            req_closure,
            broken_prereqs,
        ) = self._solve_validity()

        supplements_map: dict[str, list[str]] = {}
        for e in self.edges:
            if e.kind == "supplements":
                for s in e.source_ids:
                    supplements_map.setdefault(e.target_id, []).append(s)

        supp_closure: dict[str, list[str]] = {}
        for nid in sorted(active_ids):
            supps = [sid for sid in supplements_map.get(nid, []) if sid in active_ids]
            if supps:
                supp_closure[nid] = supps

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

        # Hard invariant: `corrected_by` and `replacement_texts` may ONLY reference final valid `active_ids`!
        falsified_records: list[dict[str, Any]] = []
        for nid in sorted(falsified_ids, key=lambda x: -self.nodes[x].source_ep):
            node = self.nodes[nid]
            corrs = [cid for cid in self.live_correctors(nid) if cid in active_ids]
            falsified_records.append(
                {
                    "node": node,
                    "corrected_by": corrs,
                    "replacement_texts": [
                        self.nodes[cid].proposition for cid in corrs if cid in active_ids
                    ],
                }
            )

        digest_payload = {
            "active": sorted(active_ids),
            "falsified": sorted(falsified_ids),
            "withheld": sorted(withheld_ids),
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
            "withheld_ids": sorted(withheld_ids),
            "superseded_ids": sorted(superseded_ids),
            "broken_prereqs": broken_prereqs,
            "visible_t_digest": visible_digest,
            "counts": {
                "nodes": len(self.nodes),
                "verified": len(active_ids),  # backward-compatible key for aggregate_report
                "draft_active": len(active_ids),
                "demoted_low_yield": demoted_count,
                "withheld_prereq": len(withheld_ids),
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
    """Admit discriminative updates verified strictly against environment `role == 'feedback'` rows."""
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

    trace = store.read_episode_trace(episode_id)
    ep_outcome = store.classify_episode_outcome(episode_id)
    if ep_outcome == "failed":
        graph.failed_episodes.add(int(episode_id))

    pos_contrast_ep: int | None = None
    neg_contrast_ep: int | None = None
    if contrast_pair:
        raw_pos = contrast_pair.get("positive_episode") or contrast_pair.get("succeeded_ep")
        raw_neg = contrast_pair.get("negative_episode") or contrast_pair.get("failed_episode")
        if raw_pos is not None:
            pos_contrast_ep = int(raw_pos)
        if raw_neg is not None:
            neg_contrast_ep = int(raw_neg)
            graph.failed_episodes.add(neg_contrast_ep)

    def _verify_episode_feedback(
        target_ep_id: int,
        requested_turns: list[int],
        raw_quote: str,
    ) -> tuple[list[int], bool, str, dict[int, str]]:
        ep_trace = trace if int(target_ep_id) == int(episode_id) else store.read_episode_trace(int(target_ep_id))
        fb_by_turn: dict[int, str] = {}
        for r in ep_trace:
            if str(r.get("role") or "") == "feedback":
                t_i = int(r["turn_index"])
                txt = str(r.get("content") or "")
                fb_by_turn[t_i] = f"{fb_by_turn[t_i]}\n{txt}" if t_i in fb_by_turn else txt
        fb_all = "\n".join(fb_by_turn[t] for t in sorted(fb_by_turn))
        clean_q = str(raw_quote or "").strip()[:220]
        if not clean_q:
            return [], False, fb_all, fb_by_turn

        resolved: list[int] = []
        if requested_turns:
            for t in requested_turns:
                if t in fb_by_turn and t not in resolved:
                    resolved.append(t)
        else:
            for t, fb_txt in sorted(fb_by_turn.items()):
                if _contains_verbatim_span(fb_txt, clean_q) and t not in resolved:
                    resolved.append(t)

        joined_res = "\n".join(fb_by_turn[t] for t in resolved) if resolved else ""
        q_ok = bool(resolved and _contains_verbatim_span(joined_res, clean_q))
        return (resolved if q_ok else []), q_ok, fb_all, fb_by_turn

    ref_map: dict[str, str] = {}
    explicit_node_corrects: list[tuple[str, Any]] = []
    for idx, raw in enumerate((payload.get("nodes") or [])[:4], start=1):
        if not isinstance(raw, dict):
            continue
        requested_turns = [
            int(t)
            for t in (raw.get("turn_indices") or [])
            if isinstance(t, int) and not isinstance(t, bool)
        ]
        raw_quote = str(raw.get("quote", ""))
        clean_quote = raw_quote.strip()[:220]

        kind = str(raw.get("kind", "learning"))
        raw_status = str(raw.get("status", "DRAFT")).upper()
        is_falsified = raw_status == "FALSIFIED"
        has_contrast = contrast_pair is not None and kind in ("learning", "strategy", "pitfall")
        role = "learning" if (kind == "learning" or has_contrast) else "knowledge"

        node_contrast_pos_ep: int | None = pos_contrast_ep
        node_contrast_failed_ep: int | None = None
        verified_eps: list[int] = []
        support_anchors: list[int] = []
        resolved_turns: list[int] = []
        node_quote_verified = False
        node_unverified = True
        node_source_ep = int(episode_id)
        fb_text_for_keys = ""
        prop_override = str(raw.get("proposition", ""))
        dnc_override = str(raw.get("do_not_copy", ""))

        if is_falsified:
            fal_ep = (
                neg_contrast_ep
                if (neg_contrast_ep is not None and 0 < neg_contrast_ep <= int(episode_id))
                else int(episode_id)
            )
            res_t, q_ok, fb_txt, _ = _verify_episode_feedback(fal_ep, requested_turns, clean_quote)
            fb_text_for_keys = fb_txt
            node_source_ep = fal_ep
            if res_t and q_ok:
                resolved_turns = res_t
                node_quote_verified = True
                support_anchors = [fal_ep] if 0 < fal_ep <= int(episode_id) else []
                node_unverified = False
            elif (
                fal_ep != int(episode_id)
                and int(episode_id) > 0
                and clean_quote
                and len(requested_turns) == 1
            ):
                # Recovered current-episode tool error fallback: ONLY when a single explicitly cited
                # non-terminal feedback turn uniquely matches clean_quote AND is a trusted error event;
                # expose ONLY the observed error event with zero guessed remedies.
                cur_res_t, cur_q_ok, cur_fb_txt, cur_fb_map = _verify_episode_feedback(
                    int(episode_id),
                    requested_turns,
                    clean_quote,
                )
                cited_t = requested_turns[0]
                max_fb_t = max(cur_fb_map.keys()) if cur_fb_map else -1
                matching_turns = [
                    t_k for t_k, t_fb in sorted(cur_fb_map.items()) if _contains_verbatim_span(t_fb, clean_quote)
                ]
                cited_fb = cur_fb_map.get(cited_t, "")
                if (
                    cur_q_ok
                    and cur_res_t == [cited_t]
                    and matching_turns == [cited_t]
                    and cited_t < max_fb_t
                    and base._is_generic_error(cited_fb)
                ):
                    resolved_turns = [cited_t]
                    node_quote_verified = True
                    node_source_ep = int(episode_id)
                    support_anchors = [int(episode_id)]
                    node_unverified = False
                    fb_text_for_keys = cur_fb_txt
                    event_summary = f"Observed tool error at ep{int(episode_id)} turn {cited_t}: {_single_line(cited_fb)[:180]}"
                    prop_override = event_summary
                    dnc_override = event_summary
                else:
                    support_anchors = []
                    node_unverified = True
            else:
                support_anchors = []
                node_unverified = True
        else:
            if ep_outcome == "failed":
                node_contrast_failed_ep = int(episode_id)
            elif neg_contrast_ep is not None:
                node_contrast_failed_ep = neg_contrast_ep

            # Check current episode feedback strictly on succeeded episodes with non-empty verified quote.
            if ep_outcome == "succeeded" and int(episode_id) > 0:
                res_t, q_ok, fb_txt, _ = _verify_episode_feedback(int(episode_id), requested_turns, clean_quote)
                fb_text_for_keys = fb_txt
                if res_t and q_ok:
                    resolved_turns = res_t
                    node_quote_verified = True
                    verified_eps = [int(episode_id)]
                    support_anchors = [int(episode_id)]
                    node_source_ep = int(episode_id)
                    node_unverified = False

            # If current episode did not provide verified support and a contrastive positive episode exists,
            # credit pos_contrast_ep ONLY if a non-empty quote is verified in pos_contrast_ep's own feedback rows!
            if (
                node_unverified
                and pos_contrast_ep is not None
                and 0 < pos_contrast_ep <= int(episode_id)
                and pos_contrast_ep != int(episode_id)
                and clean_quote
                and store.classify_episode_outcome(pos_contrast_ep) == "succeeded"
            ):
                pos_res_t, pos_q_ok, pos_fb_txt, _ = _verify_episode_feedback(
                    pos_contrast_ep,
                    requested_turns,
                    clean_quote,
                )
                if pos_q_ok and pos_res_t:
                    resolved_turns = pos_res_t
                    node_quote_verified = True
                    verified_eps = [pos_contrast_ep]
                    support_anchors = [pos_contrast_ep]
                    node_source_ep = pos_contrast_ep
                    node_unverified = False
                    fb_text_for_keys = pos_fb_txt

        before = len(graph.nodes)
        nid = graph.add_node(
            slot_key=str(raw.get("slot_key", "general")),
            kind=kind,
            role=role,
            status=raw_status,
            proposition=prop_override,
            regime=str(raw.get("regime", "global")),
            conditions=list(raw.get("conditions") or []),
            omissions=list(raw.get("omissions") or []),
            do_not_copy=dnc_override,
            quote=clean_quote,
            source_ep=node_source_ep,
            exact_anchors=support_anchors,
            max_anchor_ep=int(episode_id),
            contrast_positive_ep=node_contrast_pos_ep,
            contrast_failed_ep=node_contrast_failed_ep,
            source_turn_ids=resolved_turns,
            transcript_text=fb_text_for_keys,
            ctx_keys=ctx_keys,
            verified_support_eps=verified_eps,
            unverified=node_unverified,
            quote_verified_override=node_quote_verified,
        )
        if nid is None:
            continue
        ref_map[f"@{idx}"] = nid
        if len(graph.nodes) > before:
            stats["nodes_added"] += 1
        if node_quote_verified:
            stats["quotes_verified"] += 1
        for decl_key in ("corrects", "supersedes"):
            if raw.get(decl_key) is not None:
                explicit_node_corrects.append((nid, raw.get(decl_key)))
        if is_falsified and not node_unverified and ep_outcome == "failed":
            cur_node = graph.nodes[nid]
            for prev_id, prev_node in list(graph.nodes.items()):
                if (
                    prev_id != nid
                    and prev_node.status == "DRAFT"
                    and prev_node.slot_key == cur_node.slot_key
                    and prev_node.regime == cur_node.regime
                    and prev_node.proposition.strip() == cur_node.proposition.strip()
                ):
                    prev_node.status = "FALSIFIED"

    def resolve_ref(ref: Any, *, allow_unknown_for_requires: bool = False) -> str | None:
        s = str(ref or "").strip()
        if not s:
            return None
        if s in ref_map:
            return ref_map[s]
        if s in graph.nodes:
            if graph.nodes[s].status == "SUPERSEDED" and graph.nodes[s].merged_into:
                return graph.nodes[s].merged_into
            return s
        if allow_unknown_for_requires:
            return s
        return None

    edge_specs = list((payload.get("edges") or [])[:6])
    for decl_key in ("corrects", "supersedes"):
        for extra_c in payload.get(decl_key) or []:
            if isinstance(extra_c, dict):
                spec = dict(extra_c)
                spec.setdefault("kind", "corrects")
                edge_specs.append(spec)
    for src_nid, raw_targets in explicit_node_corrects:
        t_list = raw_targets if isinstance(raw_targets, list) else [raw_targets]
        for t_ref in t_list:
            edge_specs.append({"kind": "corrects", "sources": [src_nid], "target": t_ref})

    for raw_edge in edge_specs:
        if not isinstance(raw_edge, dict):
            continue
        kind = str(raw_edge.get("kind", "")).strip().lower()
        if kind == "supersedes":
            kind = "corrects"
        raw_srcs = raw_edge.get("sources")
        if raw_srcs is None and raw_edge.get("source") is not None:
            raw_srcs = [raw_edge.get("source")]
        if not isinstance(raw_srcs, list):
            raw_srcs = [raw_srcs]
        src_ids = [rid for rid in (resolve_ref(x) for x in raw_srcs) if rid is not None]
        tgt_id = resolve_ref(raw_edge.get("target"), allow_unknown_for_requires=(kind == "requires"))
        if src_ids and tgt_id:
            # Never mutate target.status = "FALSIFIED" here; compute_closure solves grounded supersession dynamically!
            if graph.add_edge(
                kind=kind,
                source_ids=src_ids,
                target_id=tgt_id,
                rationale=str(raw_edge.get("rationale", "")),
                episode_id=episode_id,
            ):
                stats["edges_added"] += 1

    comp = graph.compact_supplement_clusters(
        max_chain_nodes=max_supplement_chain,
        now_episode=episode_id,
    )
    stats["clusters_compacted"] = comp["clusters_compacted"]
    stats["nodes_superseded"] = comp["nodes_superseded"]
    return stats


def _format_qualified_draft_line(
    graph: DiscriminativeHypergraph,
    rec: dict[str, Any],
    now_episode: int,
) -> tuple[str, bool]:
    """Shared single-line formatter for inline & watchdog qualified DRAFT delivery."""
    n: DiscHyperNode = rec["node"]
    cp_ep = int(getattr(graph, "last_changepoint_ep", 0) or 0)
    pre_cp = graph.is_pre_changepoint_unverified(n, now_episode)
    anc_str = ",".join(f"ep{a}" for a in n.anchors[:4])
    if len(n.anchors) > 4:
        anc_str += f"+{len(n.anchors) - 4}"
    if pre_cp:
        status_tag = "DRAFT_PRE_CHANGEPOINT(RE-VERIFY)"
    else:
        min_ep = cp_ep if cp_ep > 0 else 1
        corrob_cnt = graph.corroborated_support_count(n, now_episode=now_episode, min_ep=min_ep)
        status_tag = f"DRAFT+CORROBORATED(x{corrob_cnt})" if corrob_cnt >= 2 else n.status
    cond_str = "; ".join(_single_line(c) for c in n.conditions[:2] if _single_line(c))
    omit_str = "; ".join(_single_line(o) for o in n.omissions[:2] if _single_line(o))
    prop_str = _single_line(n.proposition)
    reg_str = _single_line(n.regime) or "global"
    rendered = (
        f"- [{n.node_id} {status_tag}/{n.role} {anc_str} | scope={reg_str}] {prop_str} "
        f"[COND: {cond_str} | OMIT/VERIFY: {omit_str}]"
    )
    return rendered, pre_cp


def _sanitize_prohibitive_prefix(raw_text: str) -> str:
    cleaned = re.sub(r"^(?:do\s+not|don't|never)\s+", "", _single_line(raw_text), flags=re.I).strip()
    return cleaned or _single_line(raw_text)


def _format_falsified_evidence_line(
    graph: DiscriminativeHypergraph,
    node: DiscHyperNode,
    qualified_corrs: list[str],
    now_episode: int,
    *,
    include_ep_tag: bool = True,
) -> tuple[str, bool]:
    """Shared negative-evidence renderer across inline Step-0 and mid-episode watchdog."""
    raw_orig = _single_line(node.do_not_copy or node.proposition)
    is_stale = graph.is_stale_pre_changepoint_negative(node, now_episode)
    ep_tag = f" ep{node.source_ep}" if include_ep_tag else ""
    if is_stale:
        if qualified_corrs:
            repl = _single_line(graph.nodes[qualified_corrs[0]].proposition)
            line = (
                f"- [HISTORICAL_PRE_CHANGEPOINT_FAILURE {node.node_id}{ep_tag} -> SUPERSEDED BY {','.join(qualified_corrs)}] "
                f"Prior-epoch event: {raw_orig}"
                + (f" | CURRENT: {repl}" if repl else "")
            )
        else:
            line = (
                f"- [HISTORICAL_PRE_CHANGEPOINT_FAILURE {node.node_id}{ep_tag}] "
                f"Prior-epoch event (unverified in current epoch): {raw_orig}"
            )
        return line, True

    avoid_clean = _sanitize_prohibitive_prefix(raw_orig)
    if qualified_corrs:
        repl = _single_line(graph.nodes[qualified_corrs[0]].proposition)
        line = (
            f"- [FALSIFIED {node.node_id}{ep_tag} -> CORRECTED BY {','.join(qualified_corrs)}] "
            f"DO NOT REPEAT: {avoid_clean}"
            + (f" | INSTEAD: {repl}" if repl else "")
        )
    else:
        line = f"- [FALSIFIED {node.node_id}{ep_tag}] DO NOT REPEAT: {avoid_clean}"
    return line, False


def _is_replacement_bundle_admitted_and_verified(
    graph: DiscriminativeHypergraph,
    cid: str,
    reqs_by_id: dict[str, list[str]],
    admitted_ids: set[str],
    now_episode: int,
) -> bool:
    if cid not in admitted_ids or cid not in graph.nodes:
        return False
    cnode = graph.nodes[cid]
    if cnode.status != "DRAFT" or cnode.unverified:
        return False
    if graph.is_pre_changepoint_unverified(cnode, now_episode):
        return False
    for rid in reqs_by_id.get(cid, []):
        if rid not in admitted_ids or rid not in graph.nodes:
            return False
        rnode = graph.nodes[rid]
        if rnode.status != "DRAFT" or rnode.unverified:
            return False
        if graph.is_pre_changepoint_unverified(rnode, now_episode):
            return False
    return True


def render_discriminative_hypergraph_block(
    graph: DiscriminativeHypergraph,
    closure: dict[str, Any],
    query_prompt: str,
    now_episode: int,
    max_chars: int = 5000,
) -> tuple[str, list[str]]:
    """Render UTF-8 byte-bounded Step-0 Discriminative Frontier with span-exact delivery accounting."""
    if not graph.nodes or int(max_chars) <= 0:
        return "", []

    byte_limit = int(max_chars)
    eligible_active = [r for r in closure["active_records"] if not r.get("demoted", False)]
    cp_ep = int(getattr(graph, "last_changepoint_ep", 0) or 0)

    def _is_pre_changepoint_unverified(n: DiscHyperNode) -> bool:
        return graph.is_pre_changepoint_unverified(n, now_episode)

    def _corrob_count(n: DiscHyperNode) -> int:
        min_ep = cp_ep if cp_ep > 0 else 1
        return graph.corroborated_support_count(n, now_episode=now_episode, min_ep=min_ep)

    def score_active(rec: dict[str, Any]) -> float:
        n: DiscHyperNode = rec["node"]
        rel = base._lexical_relevance(
            f"{n.slot_key} {n.proposition} {n.regime} {' '.join(n.conditions)}",
            query_prompt,
        )
        scope_bonus = 2.0 if rec["scope_match"] > 0 else (-1.0 if rec["scope_mismatch"] else 0.0)
        pre_cp = _is_pre_changepoint_unverified(n)
        corrob = 0.0 if pre_cp else (0.35 * min(4, max(0, _corrob_count(n) - 1)))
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
            (-0.8 if graph.is_stale_pre_changepoint_negative(r["node"], now_episode) else 0.6)
            + base._lexical_relevance(f"{r['node'].slot_key} {r['node'].proposition}", query_prompt)
            + 0.45 / (1.0 + max(0, now_episode - r["node"].source_ep) * 0.2)
        ),
        reverse=True,
    )

    active_by_id = {r["node"].node_id: r for r in active_sorted}
    reqs_by_id = {r["node"].node_id: list(r.get("requires") or []) for r in closure["active_records"]}

    header = "=== [DISCRIMINATIVE FRONTIER D (Bounded Closure Cl_T)] ==="
    draft_hdr = "QUALIFIER-BEARING DRAFT RULES & CONTRASTIVE LEARNINGS:"
    fal_hdr = "FALSIFIED HYPOTHESES — DO NOT REPEAT (corrects):"
    footer = "=== [END DISCRIMINATIVE FRONTIER D] ==="
    c = closure["counts"]

    def _assemble_exact_block(
        d_items: list[tuple[str, str]],
        f_items: list[tuple[str, str]],
        n_pre_cp: int,
    ) -> str:
        deferred_d = max(0, len(eligible_active) - len(d_items))
        summary_ln = (
            f"Visible_T sha256:{closure['visible_t_digest'][:16]} "
            f"(nodes={c['nodes']} draft_active={c['draft_active']} superseded={c['superseded']} "
            f"demoted={c['demoted_low_yield']} falsified={c['falsified']} "
            f"deferred={deferred_d} pre_changepoint={n_pre_cp})"
        )
        out_lines = [header]
        if d_items:
            out_lines.append(draft_hdr)
            out_lines.extend(ln for (_, ln) in d_items)
        has_active_falsified = any(not f_stale for (_, _, f_stale) in f_items)
        fal_section_hdr = (
            fal_hdr
            if has_active_falsified
            else "HISTORICAL PRE-CHANGEPOINT OBSERVATIONS (Unverified After Drift):"
        )
        if f_items:
            out_lines.append(fal_section_hdr)
            out_lines.extend(ln for (_, ln, _) in f_items)
        out_lines.append(summary_ln)
        out_lines.append(footer)
        return "\n".join(out_lines)

    # Bound falsified guardrails to at most 28% of byte_limit so DO NOT REPEAT lines never crowd out active rules.
    draft_byte_cap = int(byte_limit * 0.72) if falsified_sorted else byte_limit
    fal_byte_cap = max(360, int(byte_limit * 0.28)) if (falsified_sorted and eligible_active) else byte_limit
    used_draft_bytes = 0
    draft_items: list[tuple[str, str]] = []
    admitted_active: set[str] = set()
    pre_cp_count = 0

    for rec in active_sorted:
        nid = rec["node"].node_id
        if nid in admitted_active:
            continue
        reqs = rec["requires"]
        if any(rid not in active_by_id for rid in reqs):
            continue
        bundle_ids = [rid for rid in reqs if rid not in admitted_active] + [nid]
        bundle_rendered = [(bid, *_format_qualified_draft_line(graph, active_by_id[bid], now_episode)) for bid in bundle_ids]
        bundle_bytes = sum(_utf8_len(ln) + 1 for (_, ln, _) in bundle_rendered)
        if falsified_sorted and (used_draft_bytes + bundle_bytes > draft_byte_cap):
            continue
        cand_drafts = draft_items + [(bid, ln) for (bid, ln, _) in bundle_rendered]
        cand_pre_cp = pre_cp_count + sum(1 for (_, _, is_pre) in bundle_rendered if is_pre)
        if _utf8_len(_assemble_exact_block(cand_drafts, [], cand_pre_cp)) > byte_limit:
            continue
        draft_items = cand_drafts
        pre_cp_count = cand_pre_cp
        used_draft_bytes += bundle_bytes
        for bid, _, _ in bundle_rendered:
            admitted_active.add(bid)

    fal_items: list[tuple[str, str, bool]] = []
    used_fal_bytes = 0
    for rec in falsified_sorted:
        n: DiscHyperNode = rec["node"]
        # C6: Only emit CORRECTED BY / INSTEAD when replacement bundle is actually admitted & post-changepoint verified!
        qualified_corrs = [
            cid
            for cid in rec["corrected_by"]
            if _is_replacement_bundle_admitted_and_verified(
                graph,
                cid,
                reqs_by_id,
                admitted_active,
                now_episode,
            )
        ]
        line, is_stale_neg = _format_falsified_evidence_line(
            graph,
            n,
            qualified_corrs,
            now_episode,
            include_ep_tag=True,
        )
        line_bytes = _utf8_len(line) + 1
        if draft_items and (used_fal_bytes + line_bytes > fal_byte_cap):
            continue
        cand_fals = fal_items + [(n.node_id, line, is_stale_neg)]
        if _utf8_len(_assemble_exact_block(draft_items, cand_fals, pre_cp_count)) > byte_limit:
            continue
        fal_items = cand_fals
        used_fal_bytes += line_bytes

    block = _assemble_exact_block(draft_items, fal_items, pre_cp_count)
    if _utf8_len(block) > byte_limit:
        # Only reachable when zero items were admitted and byte_limit is smaller than the empty envelope.
        minimal = f"{header}\n{footer}"
        if _utf8_len(minimal) <= byte_limit:
            return minimal, []
        return _utf8_truncate(header, byte_limit), []

    # Verify exact serialized span presence for every admitted item
    delivered_ids: list[str] = []
    for nid, exact_line in [*draft_items, *((fnid, fln) for (fnid, fln, _) in fal_items)]:
        idx = block.find(exact_line)
        if idx >= 0:
            delivered_ids.append(nid)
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
    for ep_meta in closed_eps:
        eid = int(ep_meta["episode_id"])
        if store.classify_episode_outcome(eid) == "failed":
            graph.failed_episodes.add(eid)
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
        if cp_ep > 0 and nid in graph.nodes and graph.is_pre_changepoint_unverified(graph.nodes[nid], now_episode)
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
    now_episode: int = 0,
    max_chars: int = 600,
) -> str:
    """$0 mid-episode watchdog enforcing identical atomic-bundle & changepoint gating as inline Step-0."""
    byte_limit = int(max_chars)
    if byte_limit <= 0:
        return ""

    prefix_hdr = "[E/D WATCHDOG]\n"
    used_bytes = _utf8_len(prefix_hdr)
    hints: list[str] = []

    if signal_class == "redundant_retry":
        loop_msg = (
            "[E LOOP-BREAKER] Identical action and feedback already observed in this episode; "
            "choose a distinct tool/query or advance to the next step rather than repeating."
        )
        if used_bytes + _utf8_len(loop_msg) <= byte_limit:
            hints.append(loop_msg)
            used_bytes += _utf8_len(loop_msg) + 1

    is_err = base._is_generic_error(feedback_content)
    if not is_err and not hints:
        return ""

    if is_err:
        eff_now = int(now_episode)
        if eff_now <= 0:
            eff_now = max(
                int(getattr(graph, "last_changepoint_ep", 0) or 0),
                max((int(n.source_ep or 0) for n in graph.nodes.values()), default=0),
            )
        probe = f"{feedback_content[:300]} {last_action[:200]}"
        closure = graph.compute_closure(ctx_keys=base.entity_keys(probe))
        active_by_id = {
            r["node"].node_id: r
            for r in closure["active_records"]
            if not r.get("demoted", False)
        }
        reqs_by_id = {r["node"].node_id: list(r.get("requires") or []) for r in closure["active_records"]}

        scored_bundles: list[tuple[float, list[str], set[str]]] = []
        for rec in closure["active_records"]:
            if rec.get("demoted", False):
                continue
            n = rec["node"]
            reqs = rec.get("requires") or []
            if any(rid not in active_by_id for rid in reqs):
                continue
            rel = base._lexical_relevance(f"{n.slot_key} {n.proposition}", probe)
            if rel >= 0.2:
                bundle_ids = [*reqs, n.node_id]
                bundle_lines = [
                    _format_qualified_draft_line(graph, active_by_id[bid], eff_now)[0]
                    for bid in bundle_ids
                ]
                scored_bundles.append((rel, bundle_lines, set(bundle_ids)))

        for rec in closure["falsified_records"]:
            n = rec["node"]
            if graph.is_stale_pre_changepoint_negative(n, eff_now):
                continue
            rel = base._lexical_relevance(f"{n.slot_key} {n.proposition} {n.do_not_copy}", probe)
            if rel >= 0.15:
                # Check if a single active corrector's complete bundle is non-demoted & post-changepoint verified
                best_corr_bundle: list[str] = []
                best_corr_id = ""
                for cid in rec["corrected_by"]:
                    if cid not in active_by_id:
                        continue
                    c_reqs = reqs_by_id.get(cid, [])
                    if any(rid not in active_by_id for rid in c_reqs):
                        continue
                    full_set = set(c_reqs) | {cid}
                    if _is_replacement_bundle_admitted_and_verified(
                        graph,
                        cid,
                        reqs_by_id,
                        full_set,
                        eff_now,
                    ):
                        best_corr_id = cid
                        best_corr_bundle = [
                            _format_qualified_draft_line(graph, active_by_id[bid], eff_now)[0]
                            for bid in [*c_reqs, cid]
                        ]
                        break
                fal_msg, _ = _format_falsified_evidence_line(
                    graph,
                    n,
                    [best_corr_id] if best_corr_id else [],
                    eff_now,
                    include_ep_tag=False,
                )
                if best_corr_id:
                    scored_bundles.append((rel + 0.2, [*best_corr_bundle, fal_msg], {n.node_id, best_corr_id}))
                else:
                    scored_bundles.append((rel + 0.2, [fal_msg], {n.node_id}))

        scored_bundles.sort(key=lambda x: -x[0])
        added_count = 0
        seen_lines: set[str] = set()
        for _, bundle_lines, _ in scored_bundles:
            if added_count >= 2:
                break
            new_lines = [ln for ln in bundle_lines if ln not in seen_lines]
            cost = sum(_utf8_len(ln) + 1 for ln in new_lines)
            if used_bytes + cost > byte_limit:
                continue
            hints.extend(new_lines)
            seen_lines.update(new_lines)
            used_bytes += cost
            added_count += 1

        if used_bytes < byte_limit - 120:
            hits = store.search_episodes_fts(probe, limit=2, exclude_episode=exclude_episode)
            for h in hits[:1]:
                if h["hits"]:
                    snip = _single_line(h["hits"][0]["snippet"])[:160]
                    m0_ln = f"[M0 ep{h['episode_id']} t{h['hits'][0]['turn_index']}] {snip}"
                    if used_bytes + _utf8_len(m0_ln) + 1 <= byte_limit:
                        hints.append(m0_ln)
                        used_bytes += _utf8_len(m0_ln) + 1

    if not hints:
        return ""
    rendered_hint = prefix_hdr + "\n".join(hints)
    if _utf8_len(rendered_hint) > byte_limit:
        return _utf8_truncate(rendered_hint, byte_limit)
    return rendered_hint
