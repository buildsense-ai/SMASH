"""SMASH-CL: universal, domain-agnostic continual-learning memory & falsification engine.

Architecture (single universal system across all CL-Bench environments, with
ZERO task/domain-specific prompt hints or heuristics):

  Layer M0+E  — lossless episode hypergraph in SQLite:
      every turn of every episode stored byte-exact (sha256 digests), FTS5 full
      text search, monotonic sequence indexing, SQL aggregations.
  Layer D     — non-substitutive OKF hypothesis graph with falsification:
      a domain-agnostic Active Feynman Reflector (an LLM call with a universal
      prompt) extracts/updates falsifiable hypotheses after each episode,
      emitting corrects/supersedes edges while PRESERVING superseded nodes under
      their regime conditions, plus open question_index entries.
      Closure semantics are a Python re-implementation inspired by SMASH,
      NOT an isomorphic port of core/knowledge (see PROTOCOL.md): here
      corrects/supersedes hide their target, whereas Go/SQL follow them as
      disclosure edges; no differential test against Go/SQL/Lean exists.
      visible(node) = node and no live `corrects` edge points at it;
      ReadClosureFrontier = visible live nodes with requires-closure expansion,
      canonically encoded and verified by a SHA-256 Visible_T digest.
  Retrieve&Inject — at each turn, the active closure frontier, falsified
      pitfalls, open questions, and top FTS5/recent episodes are rendered into
      a universal memory block injected ahead of the task prompt.

R8c: render_memory_block is FTS5-relevance + recency ranked with per-section
budgets and whole-line packing (F1); reflection_barrier bounds reflector lag
(F3). The first-class Belief Layer B, pull tools and F2 live in
smash_cl_belief.py; smash_cl_patch.py wires them into the upstream system.

This module is pure-python + sqlite3 and has no upstream imports, so it is
unit-testable offline for $0 (test_smash_cl.py).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA_VERSION = 1


def sha256_text(x: str) -> str:
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# Layer M0+E: lossless episode store (SQLite + FTS5)
# ---------------------------------------------------------------------------

class EpisodeStore:
    """Lossless, append-only store of benchmark interaction turns grouped
    into episodes (instances). Thread-safe within a process; each rollout
    process uses its own DB file."""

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
                episode_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                instance_id   TEXT,
                instance_index INTEGER,
                started_ts    REAL,
                closed_ts     REAL,
                outcome_json  TEXT,
                status        TEXT DEFAULT 'open'
            );
            CREATE TABLE IF NOT EXISTS turns (
                turn_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id    INTEGER NOT NULL REFERENCES episodes(episode_id),
                turn_index    INTEGER NOT NULL,
                ts            REAL NOT NULL,
                role          TEXT NOT NULL,          -- query|action|feedback
                content       TEXT NOT NULL,
                sha256        TEXT NOT NULL,
                meta_json     TEXT,
                UNIQUE(episode_id, turn_index, role)
            );
            CREATE INDEX IF NOT EXISTS idx_turns_episode ON turns(episode_id, turn_index);
            CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                content, content='turns', content_rowid='turn_id', tokenize='porter unicode61'
            );
            CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
                INSERT INTO turns_fts(rowid, content) VALUES (new.turn_id, new.content);
            END;
            -- R10b: agent-written notes (append-only; labelled BELIEF, never EVIDENCE).
            -- `pin` is attached by code (sha256 of the episode transcript at write time).
            CREATE TABLE IF NOT EXISTS notes (
                note_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id    INTEGER NOT NULL,
                turn_index    INTEGER NOT NULL,
                ts            REAL NOT NULL,
                text          TEXT NOT NULL,
                sha256        TEXT NOT NULL,
                pin           TEXT NOT NULL,
                retires       INTEGER REFERENCES notes(note_id)
            );
            CREATE TRIGGER IF NOT EXISTS notes_no_update BEFORE UPDATE ON notes BEGIN
                SELECT RAISE(ABORT, 'notes are append-only');
            END;
            CREATE TRIGGER IF NOT EXISTS notes_no_delete BEFORE DELETE ON notes BEGIN
                SELECT RAISE(ABORT, 'notes are append-only');
            END;
            """
        )
        cur.execute(
            "INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version',?)",
            (str(SCHEMA_VERSION),),
        )
        self._conn.commit()

    # -- episodes -----------------------------------------------------------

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
        """Append one lossless turn with byte-exact sha256 digest."""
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

    def append_note(self, episode_id: int, turn_index: int, text: str, pin: str,
                    retires: int | None = None) -> int:
        """Append one agent note (R10b). Append-only: UPDATE/DELETE abort at the SQL layer."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO notes(episode_id, turn_index, ts, text, sha256, pin, retires) VALUES(?,?,?,?,?,?,?)",
                (episode_id, turn_index, time.time(), text, sha256_text(text), pin, retires),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def read_notes(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT note_id, episode_id, turn_index, text, sha256, pin, retires FROM notes ORDER BY note_id"
            ).fetchall()
        keys = ("note_id", "episode_id", "turn_index", "text", "sha256", "pin", "retires")
        return [dict(zip(keys, r)) for r in rows]

    def close_episode(self, episode_id: int, outcome: Optional[dict] = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE episodes SET status='closed', closed_ts=?, outcome_json=? WHERE episode_id=?",
                (time.time(), json.dumps(outcome or {}, separators=(",", ":")), episode_id),
            )
            self._conn.commit()

    # -- queries ------------------------------------------------------------

    def read_episode_trace(self, episode_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT turn_id, turn_index, role, ts, content, sha256, meta_json "
                "FROM turns WHERE episode_id=? ORDER BY turn_index, turn_id",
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
            }
            for r in rows
        ]

    def episode_transcript_text(self, episode_id: int) -> str:
        rows = self.read_episode_trace(episode_id)
        lines = []
        for r in rows:
            lines.append(f"[turn {r['turn_index']} {r['role']}] {r['content']}")
        return "\n".join(lines)

    def search_episodes_fts(self, query: str, limit: int = 5) -> list[dict]:
        """Full-text search over all lossless turns; returns grouped episodes."""
        if not query.strip():
            return []
        match = query.strip()
        if not any(op in match for op in ('"', ' OR ', ' AND ', '(', ')', '*', 'NEAR')):
            # plain term list: forgiving OR semantics, exact-phrase fallback upstream
            terms = [t for t in re.split(r"\s+", match) if t]
            if len(terms) > 1:
                match = " OR ".join(t for t in terms if re.match(r"^[\w.-]+$", t)) or match
        try:
            with self._lock:
                fts_rows = self._conn.execute(
                    "SELECT t.episode_id, t.turn_index, t.role, snippet(turns_fts, 0, '<<', '>>', '…', 32) "
                    "FROM turns_fts f JOIN turns t ON t.turn_id = f.rowid "
                    "WHERE turns_fts MATCH ? ORDER BY rank LIMIT ?",
                    (match, limit * 3),
                ).fetchall()
        except sqlite3.OperationalError:
            return []
        grouped: dict[int, dict] = {}
        for ep, tix, role, snip in fts_rows:
            g = grouped.setdefault(ep, {"episode_id": ep, "hits": []})
            if len(g["hits"]) < 3:
                g["hits"].append({"turn_index": tix, "role": role, "snippet": snip})
        return list(grouped.values())[:limit]

    def scan_recent_timeline(self, limit: int = 5, exclude_episode: int | None = None) -> list[dict]:
        sql = (
            "SELECT e.episode_id, e.instance_id, e.instance_index, e.started_ts, e.outcome_json, "
            "(SELECT COUNT(*) FROM turns t WHERE t.episode_id=e.episode_id) AS n_turns "
            "FROM episodes e WHERE e.status='closed'"
        )
        args: list = []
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
        """SQL aggregation over structured episode records."""
        with self._lock:
            n_closed, avg_turns = self._conn.execute(
                "SELECT COUNT(*), AVG(n_turns) FROM (SELECT e.episode_id, "
                "(SELECT COUNT(*) FROM turns t WHERE t.episode_id=e.episode_id) AS n_turns "
                "FROM episodes e WHERE e.status='closed')"
            ).fetchone()
            n_turns = self._conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        return {
            "episodes_closed": n_closed or 0,
            "avg_turns_per_episode": round(avg_turns or 0.0, 3),
            "turns_total": n_turns or 0,
        }

    def current_open_episode(self) -> int | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT episode_id FROM episodes WHERE status='open' ORDER BY episode_id DESC LIMIT 1"
            ).fetchone()
        return int(row[0]) if row else None

    def verify_integrity(self) -> bool:
        """Re-hash every stored turn and compare to recorded digests."""
        with self._lock:
            rows = self._conn.execute("SELECT content, sha256 FROM turns").fetchall()
        for content, digest in rows:
            if sha256_text(content) != digest:
                return False
        return True

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Layer D: OKF hypothesis/regime/pitfall graph with falsification closure
# ---------------------------------------------------------------------------

LINK_KINDS = ("corrects", "supersedes", "requires", "supports")
# corrects/supersedes are polarized supersession edges: when a live edge of
# either kind points at node X, X leaves the visible frontier — but the node
# is PRESERVED with its regime condition so a returning regime can reactivate it.
_SUPERSEDING_KINDS = ("corrects", "supersedes")


@dataclass
class HypothesisNode:
    node_id: str
    text: str
    kind: str = "hypothesis"  # hypothesis | pitfall | question
    status: str = "draft"     # draft | corroborated | falsified | answered
    regime: str = ""          # scope/regime condition text
    anchors: list = field(default_factory=list)  # source episode ids
    created_episode: int = 0
    updated_episode: int = 0

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "text": self.text,
            "kind": self.kind,
            "status": self.status,
            "regime": self.regime,
            "anchors": list(self.anchors),
            "created_episode": self.created_episode,
            "updated_episode": self.updated_episode,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HypothesisNode":
        return cls(
            node_id=d["node_id"],
            text=d["text"],
            kind=d.get("kind", "hypothesis"),
            status=d.get("status", "draft"),
            regime=d.get("regime", ""),
            anchors=list(d.get("anchors", [])),
            created_episode=int(d.get("created_episode", 0)),
            updated_episode=int(d.get("updated_episode", 0)),
        )


class HypothesisGraph:
    """Non-substitutive hypothesis graph with SMASH-inspired (not isomorphic) closure semantics.

    Node identity is content-addressed: nid = H1..Hn assigned in insertion
    order, keyed by sha256(kind+text+regime) so exact duplicates merge.
    """

    def __init__(self):
        self.nodes: dict[str, HypothesisNode] = {}
        self.links: list[dict] = []  # {kind, source, target, evidence, episode}
        self._key_to_nid: dict[str, str] = {}
        self._counter = 0

    # -- mutation -----------------------------------------------------------

    def _node_key(self, kind: str, text: str, regime: str) -> str:
        return sha256_text(f"{kind}␟{text.strip()}␟{regime.strip()}")

    def upsert_node(
        self,
        text: str,
        kind: str = "hypothesis",
        regime: str = "",
        episode: int = 0,
        status: str = "draft",
    ) -> str:
        key = self._node_key(kind, text, regime)
        if key in self._key_to_nid:
            nid = self._key_to_nid[key]
            node = self.nodes[nid]
            if episode and episode not in node.anchors:
                node.anchors.append(episode)
            node.updated_episode = max(node.updated_episode, episode)
            # corroboration: re-observed hypothesis strengthens status
            if node.status == "draft" and len(node.anchors) >= 2:
                node.status = "corroborated"
            return nid
        self._counter += 1
        prefix = {"hypothesis": "H", "pitfall": "P", "question": "Q"}.get(kind, "N")
        nid = f"{prefix}{self._counter}"
        node = HypothesisNode(
            node_id=nid,
            text=text.strip(),
            kind=kind,
            status=status,
            regime=regime.strip(),
            anchors=[episode] if episode else [],
            created_episode=episode,
            updated_episode=episode,
        )
        self.nodes[nid] = node
        self._key_to_nid[key] = nid
        return nid

    def add_link(self, kind: str, source: str, target: str, evidence: str = "", episode: int = 0) -> bool:
        if kind not in LINK_KINDS:
            return False
        if source not in self.nodes or target not in self.nodes or source == target:
            return False
        for link in self.links:
            if link["kind"] == kind and link["source"] == source and link["target"] == target:
                return False
        self.links.append(
            {"kind": kind, "source": source, "target": target, "evidence": evidence[:800], "episode": episode}
        )
        if kind in _SUPERSEDING_KINDS:
            tgt = self.nodes[target]
            if tgt.status not in ("falsified",):
                tgt.status = "falsified"
                tgt.updated_episode = episode
        return True

    # -- closure (Python re-implementation; differs from Go/SQL, see PROTOCOL.md)

    def _live_corrects_into(self) -> dict[str, list[str]]:
        """target -> [sources] for supersession edges whose SOURCE is visible-or-draft."""
        out: dict[str, list[str]] = {}
        for link in self.links:
            if link["kind"] in _SUPERSEDING_KINDS:
                out.setdefault(link["target"], []).append(link["source"])
        return out

    def superseded_by(self) -> dict[str, str]:
        """Map of node_id -> superseding source id, fixed-point over the graph.

        A node is superseded if a corrects/supersedes edge points at it from a
        source that is not itself superseded. Cycles break in favour of the
        newest edge (highest episode), matching SMASH's newest-wins revision
        semantics while never deleting the older node.
        """
        incoming = self._live_corrects_into()
        memo: dict[str, str | None] = {}

        def resolve(nid: str, visiting: set[str]) -> str | None:
            if nid in memo:
                return memo[nid]
            if nid in visiting:
                return None  # cycle: treat as visible to avoid mutual annihilation
            srcs = incoming.get(nid)
            if not srcs:
                memo[nid] = None
                return None
            visiting.add(nid)
            winner = None
            best_ep = -1
            for src in srcs:
                if resolve(src, visiting) is not None:
                    continue  # source itself superseded: no authority
                ep = self.nodes[src].updated_episode
                if ep >= best_ep:
                    best_ep = ep
                    winner = src
            visiting.discard(nid)
            memo[nid] = winner
            return winner

        result = {}
        for nid in self.nodes:
            sup = resolve(nid, set())
            if sup is not None:
                result[nid] = sup
        return result

    def visible_nodes(self) -> list[HypothesisNode]:
        superseded = self.superseded_by()
        return [n for nid, n in self.nodes.items() if nid not in superseded]

    def falsified_nodes(self) -> list[tuple[HypothesisNode, str]]:
        """(node, superseding_source_text) pairs for visible-report pitfalls."""
        superseded = self.superseded_by()
        out = []
        for nid, src in superseded.items():
            out.append((self.nodes[nid], src))
        return out

    def read_closure_frontier(self) -> dict:
        """Polarized closure: visible nodes + requires-closure expansion.

        Requires edges pull their targets into the frontier even when the
        target would otherwise be dormant, as long as the target is not
        superseded. Returns canonical structure hashed into Visible_T.
        """
        visible = {n.node_id for n in self.visible_nodes()}
        requires = [(l["source"], l["target"]) for l in self.links if l["kind"] == "requires"]
        frontier = set(visible)
        # closure expansion: for each visible node, include requires-targets transitively
        changed = True
        while changed:
            changed = False
            for src, tgt in requires:
                if src in frontier and tgt not in frontier and tgt in self.nodes:
                    # requires target is included even if superseded? No:
                    # superseded knowledge is never silently re-injected.
                    frontier.add(tgt)
                    changed = True
        superseded = self.superseded_by()
        frontier -= set(superseded)

        def nid_sort_key(nid: str) -> tuple:
            return (nid[0], int(nid[1:]))

        nodes_sorted = sorted(frontier, key=nid_sort_key)
        hypotheses = [self.nodes[n].to_dict() for n in nodes_sorted if self.nodes[n].kind == "hypothesis"]
        pitfalls = [self.nodes[n].to_dict() for n in nodes_sorted if self.nodes[n].kind == "pitfall"]
        questions = [
            self.nodes[n].to_dict()
            for n in nodes_sorted
            if self.nodes[n].kind == "question" and self.nodes[n].status != "answered"
        ]
        falsified_report = []
        for nid, src in sorted(superseded.items(), key=lambda kv: nid_sort_key(kv[0])):
            falsified_report.append(
                {
                    "node_id": nid,
                    "text": self.nodes[nid].text,
                    "regime": self.nodes[nid].regime,
                    "superseded_by": src,
                    "replacement_text": self.nodes[src].text,
                }
            )
        closure = {
            "hypotheses": hypotheses,
            "pitfalls": pitfalls,
            "questions": questions,
            "falsified": falsified_report,
            "counts": {
                "nodes_total": len(self.nodes),
                "frontier": len(frontier),
                "falsified": len(superseded),
                "links": len(self.links),
            },
        }
        closure["visible_t"] = self.visible_t_digest(closure)
        return closure

    @staticmethod
    def _canonical(obj: Any) -> bytes:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

    def visible_t_digest(self, closure: Optional[dict] = None) -> str:
        """SHA-256 Visible_T verification digest over the canonical closure."""
        if closure is None:
            closure = {
                "hypotheses": [n.to_dict() for n in self.visible_nodes()],
                "links": sorted(self.links, key=lambda l: (l["kind"], l["source"], l["target"])),
            }
        payload = {k: v for k, v in closure.items() if k != "visible_t"}
        return "sha256:" + sha256_bytes(self._canonical(payload))

    # -- serialization --------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "links": list(self.links),
            "counter": self._counter,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HypothesisGraph":
        g = cls()
        g._counter = int(d.get("counter", 0))
        for nd in d.get("nodes", []):
            node = HypothesisNode.from_dict(nd)
            g.nodes[node.node_id] = node
            g._key_to_nid[g._node_key(node.kind, node.text, node.regime)] = node.node_id
        g.links = [dict(l) for l in d.get("links", [])]
        return g


# ---------------------------------------------------------------------------
# Universal prompts (domain-agnostic, zero benchmark/task hints)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a careful agent solving sequential task instances in an unknown environment. "
    "You are assisted by an external long-term memory system. Memory blocks labeled "
    "'LONG-TERM MEMORY' contain hypotheses, pitfalls, open questions and episode records "
    "extracted from your own past interactions. Treat them as evidence, not ground truth: "
    "verify them against current observations when they conflict. Use them to avoid "
    "re-exploring what you have already learned, to avoid repeating falsified assumptions, "
    "and to re-apply strategies that previously worked when their stated conditions match."
)

REFLECTOR_PROMPT = """\
You are the memory-consolidation component of a continual-learning agent. You receive:
1. The agent's current knowledge graph (hypotheses, pitfalls, open questions; some may be falsified).
2. The transcript of the episode that just finished (queries the agent received, actions it took, feedback it got).

Your job: update the knowledge graph so the agent performs better on future episodes.

Rules:
- Extract only falsifiable, evidence-backed statements. Every hypothesis must state WHEN it applies in its "regime" field (the observable conditions under which it held), never unconditional universals unless truly unconditional.
- If a past hypothesis was contradicted or is now incomplete given the new evidence, DO NOT delete it: propose a corrected or more precise hypothesis and link it with "corrects" (contradiction) or "supersedes" (refinement/newer regime) pointing at the older node id. The old knowledge stays available for situations matching its original regime.
- If the environment appears to have switched between distinguishable states, capture each state's signature separately with its own regime conditions, so the agent can recognize a returning state.
- Pitfalls: concrete actions/assumptions that empirically hurt outcomes. Questions: the single most informative uncertainty to probe next. Mark questions "answered" by proposing a hypothesis with a corrects edge to the question node when the episode resolved them.
- Reference evidence with the episode number(s) in "anchors", and copy one short verbatim span (<= 160 chars) from the transcript that supports the node into "quote"; code checks the quote byte-for-byte. Be concise: each text <= 300 chars. At most 6 new nodes and 8 links per episode. Do not restate task instructions; capture only learned, transferable structure.

Output strict JSON:
{"new_nodes":[{"kind":"hypothesis"|"pitfall"|"question","text":"...","regime":"when ...","anchors":[<episode>],"quote":"..."}],
 "links":[{"kind":"corrects"|"supersedes"|"requires"|"supports","source":"<new index like @1 or existing id>","target":"<id>","evidence":"short"}],
 "answered_questions":["Q1"]}
Nodes are indexed @1..@n in the order you list them. Links may reference existing node ids or @-indices.
If nothing was learned, return {"new_nodes":[],"links":[],"answered_questions":[]}.
"""


# ---------------------------------------------------------------------------
# F1 (R8c): FTS5-relevance + recency ranked render with per-section budgets
# ---------------------------------------------------------------------------

_FTS_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def fts_relevance(docs: dict[str, str], query: str, max_terms: int = 64) -> dict[str, float]:
    """BM25 relevance of each doc to `query` via an in-memory SQLite FTS5 index, scaled to [0, 1].

    Domain-agnostic: query terms are the query's own word tokens (OR semantics). Docs
    without any match score 0."""
    out = {k: 0.0 for k in docs}
    terms: list[str] = []
    for t in _FTS_TOKEN.findall(query or ""):
        t = t.lower()
        if t not in terms:
            terms.append(t)
        if len(terms) >= max_terms:
            break
    if not docs or not terms:
        return out
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE d USING fts5(k UNINDEXED, body, tokenize='porter unicode61')")
        conn.executemany("INSERT INTO d(k, body) VALUES(?, ?)", list(docs.items()))
        match = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
        rows = conn.execute("SELECT k, bm25(d) FROM d WHERE d MATCH ?", (match,)).fetchall()
    except sqlite3.OperationalError:
        return out
    finally:
        conn.close()
    if not rows:
        return out
    best = max(-s for _, s in rows) or 1.0
    for k, s in rows:
        out[k] = max(0.0, -s) / best if best > 0 else 0.0
    return out


def rank_nodes(nodes: list[dict], query: str = "", now_episode: int | None = None,
               w_recency: float = 0.5, w_corr: float = 0.25) -> list[dict]:
    """Order frontier nodes by FTS5 relevance(text+regime, query) + recency + corroboration
    + an optional precomputed `scope_score` (Belief Layer B entity-key match). Stable on ties
    (insertion order). Closure semantics are untouched: only the visible order changes."""
    if not nodes:
        return []
    now = now_episode if now_episode is not None else max(int(n.get("created_episode", 0) or 0) for n in nodes)
    rel = fts_relevance({str(i): f"{n.get('text', '')} {n.get('regime', '')}" for i, n in enumerate(nodes)}, query)

    def score(i: int, n: dict) -> float:
        rec = 1.0 / (1 + max(0, now - int(n.get("created_episode", 0) or 0)))
        corr = min(1.0, max(0, len(n.get("anchors") or []) - 1) / 3.0)
        return rel[str(i)] + w_recency * rec + w_corr * corr + float(n.get("scope_score", 0.0))

    order = sorted(range(len(nodes)), key=lambda i: (-score(i, nodes[i]), i))
    return [nodes[i] for i in order]


# share of max_chars per section; unused budget is redistributed in section order
DEFAULT_SECTION_BUDGETS = {
    "hypotheses": 0.34, "pitfalls": 0.16, "falsified": 0.10, "questions": 0.05,
    "episodes": 0.25, "stats": 0.03,
}
_HEADER = "=== LONG-TERM MEMORY (from your past episodes) ==="
_FOOTER = "=== END LONG-TERM MEMORY ==="
_MAX_LINE = 700


def _node_line(h: dict, bullet: str) -> str:
    reg = f" [when: {h['regime']}]" if h.get("regime") else ""
    st = f" ({h['status']})" if h.get("status") not in (None, "", "draft") else ""
    return f"{bullet} {h['node_id']}{st}{reg}: {h['text']}"


def render_memory_block(
    frontier: dict,
    episodes: list[dict],
    stats: dict,
    max_chars: int = 6000,
    query: str = "",
    now_episode: int | None = None,
    budgets: dict | None = None,
    rank: bool = True,
) -> str:
    """Render the universal memory injection block (pure; R8c F1).

    - frontier nodes are ranked by FTS5 relevance to `query` + recency (+ B scope score);
    - every section gets its own char budget so tail sections (episodes, stats) survive;
    - whole lines only: no line is ever cut, and the block never exceeds max_chars.
    """
    budgets = dict(DEFAULT_SECTION_BUDGETS, **(budgets or {}))
    order_nodes = (lambda xs: rank_nodes(xs, query, now_episode)) if rank else (lambda xs: list(xs))
    sections: list[tuple[str, str, list[str]]] = []  # (key, header, ranked candidate lines)
    hyps = order_nodes(frontier.get("hypotheses", []))
    sections.append(("hypotheses", "-- Active beliefs/hypotheses (verify against observations) --",
                     [_node_line(h, "*") for h in hyps]))
    pits = order_nodes(frontier.get("pitfalls", []))
    sections.append(("pitfalls", "-- Known pitfalls (empirically harmful) --", [_node_line(p, "!") for p in pits]))
    fals = order_nodes(frontier.get("falsified", []))
    fl = []
    for f in fals:
        reg = f" [original regime: {f['regime']}]" if f.get("regime") else ""
        fl.append(f"x {f['node_id']}{reg}: {f['text']}  => corrected by {f['superseded_by']}")
    sections.append(("falsified", "-- Falsified/superseded earlier beliefs (do NOT reuse unless their original regime clearly returns) --", fl))
    qs = order_nodes(frontier.get("questions", []))
    sections.append(("questions", "-- Open questions to probe when cheap --", [f"? {q['node_id']}: {q['text']}" for q in qs]))
    el = []
    for ep in episodes[:8]:
        oc = ep.get("outcome") or {}
        sig = str(oc.get("summary") or json.dumps(oc)[:160]).replace("\n", " ")
        el.append(f"# ep{ep['episode_id']} idx={ep.get('instance_index')} turns={ep.get('n_turns')}: {sig}")
    sections.append(("episodes", "-- Similar and recent episode outcomes --", el))
    sl = []
    if stats.get("episodes_closed"):
        sl.append(f"-- Experience base: {stats['episodes_closed']} episodes, "
                  f"avg {stats.get('avg_turns_per_episode', 0):.1f} turns/episode --")
    sections.append(("stats", "", sl))

    fixed = len(_HEADER) + 1 + len(_FOOTER)
    avail = max(0, max_chars - fixed)
    chosen: dict[str, list[str]] = {k: [] for k, _, _ in sections}
    used: dict[str, int] = {k: 0 for k, _, _ in sections}
    nxt: dict[str, int] = {k: 0 for k, _, _ in sections}

    def cost(key: str, header: str, line: str) -> int:
        return len(line) + 1 + ((len(header) + 1) if (header and not chosen[key]) else 0)

    def fill(key: str, header: str, lines: list[str], limit: int) -> None:
        while nxt[key] < len(lines):
            line = lines[nxt[key]][:_MAX_LINE] if len(lines[nxt[key]]) <= _MAX_LINE else None
            if line is None:  # over-long line: skip whole, never cut
                nxt[key] += 1
                continue
            c = cost(key, header, line)
            if used[key] + c > limit:
                return
            chosen[key].append(line)
            used[key] += c
            nxt[key] += 1

    for key, header, lines in sections:  # pass 1: per-section budgets
        fill(key, header, lines, int(avail * budgets.get(key, 0.0)))
    for key, header, lines in sections:  # pass 2: redistribute leftover in section order
        spare = avail - sum(used.values())
        if spare <= 0:
            break
        fill(key, header, lines, used[key] + spare)

    parts = [_HEADER]
    for key, header, _ in sections:
        if chosen[key]:
            if header:
                parts.append(header)
            parts.extend(chosen[key])
    parts.append(_FOOTER)
    block = "\n".join(parts)
    assert len(block) <= max(max_chars, fixed), (len(block), max_chars)
    return block


def rendered_node_ids(block: str) -> list[str]:
    """Node/belief ids present in a rendered block (for per-instance delivery logging)."""
    return re.findall(r"^[*!x?] ([A-Z]+\d+)", block, re.M)


# ---------------------------------------------------------------------------
# F3 (R8c): bounded reflection barrier
# ---------------------------------------------------------------------------

def reflection_barrier(threads: list, timeout_s: float = 120.0) -> dict:
    """Join pending reflector threads (bounded total wait) before a memory block is built.

    Returns {'waited_s', 'pending_after', 'timed_out'}; on timeout the caller logs and
    proceeds (latency-only cost; never blocks the rollout forever)."""
    t0 = time.monotonic()
    deadline = t0 + max(0.0, timeout_s)
    for t in list(threads):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            if hasattr(t, "join"):
                t.join(timeout=remaining)
            else:
                t.result(timeout=remaining)
        except Exception:
            pass
    pending = sum(1 for t in threads if (t.is_alive() if hasattr(t, "is_alive") else not t.done()))
    return {"waited_s": round(time.monotonic() - t0, 3), "pending_after": pending, "timed_out": pending > 0}


# ---------------------------------------------------------------------------
# Reflector output parsing (pure functions, unit-testable)
# ---------------------------------------------------------------------------

def extract_json_object(text: str) -> dict | None:
    """Extract the first balanced JSON object from freeform text."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def apply_reflector_output(
    graph: HypothesisGraph,
    payload: dict,
    episode: int,
) -> dict:
    """Apply parsed reflector JSON to the graph. Returns application stats."""
    stats = {"new_nodes": 0, "links": 0, "answered": 0, "rejected_links": 0}
    if not isinstance(payload, dict):
        return stats
    new_nodes = payload.get("new_nodes") or []
    at_index: dict[str, str] = {}

    for i, nd in enumerate(new_nodes[:6]):
        if not isinstance(nd, dict):
            continue
        text = str(nd.get("text", "")).strip()[:300]
        if not text:
            continue
        kind = nd.get("kind", "hypothesis")
        if kind not in ("hypothesis", "pitfall", "question"):
            kind = "hypothesis"
        regime = str(nd.get("regime", ""))[:200]
        nid = graph.upsert_node(text, kind=kind, regime=regime, episode=episode)
        at_index[f"@{i + 1}"] = nid
        stats["new_nodes"] += 1

    def resolve(ref: str) -> str | None:
        ref = str(ref).strip()
        if ref in at_index:
            return at_index[ref]
        if ref in graph.nodes:
            return ref
        return None

    for link in (payload.get("links") or [])[:8]:
        if not isinstance(link, dict):
            continue
        kind = link.get("kind", "")
        src = resolve(link.get("source", ""))
        tgt = resolve(link.get("target", ""))
        if src is None or tgt is None or kind not in LINK_KINDS:
            stats["rejected_links"] += 1
            continue
        if graph.add_link(kind, src, tgt, evidence=str(link.get("evidence", ""))[:200], episode=episode):
            stats["links"] += 1

    for qref in payload.get("answered_questions") or []:
        qid = resolve(qref)
        if qid and qid in graph.nodes and graph.nodes[qid].kind == "question":
            graph.nodes[qid].status = "answered"
            graph.nodes[qid].updated_episode = episode
            stats["answered"] += 1

    return stats
