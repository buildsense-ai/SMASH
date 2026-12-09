"""Belief Layer B + read-only pull memory tools for SMASH-CL (R8c, Move 3 / M2+M3).

Axiom A8 ("belief is not evidence"), as implemented here:

* Evidence is M0 (`smash_cl.EpisodeStore`): verbatim, sha256-pinned turns. Nothing in
  this module writes to, edits, hides or re-labels evidence. Pull tools return evidence
  with its pins and beliefs with a typed `[BELIEF ...]` label, never mixed.
* A belief is an agent/reflector-authored, regime-conditioned object. It is admitted only
  with >= 1 verified anchor (an existing closed M0 episode, pinned by the sha256 of its
  transcript); an optional quote is checked byte-for-byte against that transcript.
* Beliefs are ENTITY-KEYED: `keys` are canonical identifiers (S6-style canonicaliser,
  mirroring core/guard/entity.go) that occur both in the belief text/regime AND in its
  anchor episode, so a key is always quoted from evidence.
* Status is DERIVED, never stored: a pure function over an append-only event log.
    active          admitted, not falsified, not superseded
    falsified       last OUTCOME-pinned event is `contra` (code-adjudicated from the
                    environment's own outcome signal of an episode the belief was
                    delivered in and key-matched to)
    superseded      a live reflector-asserted `corrects`/`supersedes` edge points at it
                    (labelled cause=agent_assertion) and no later outcome support exists
    regime_returned (contextual) falsified/superseded, but the current context's keys
                    match the belief's own regime and NOT the regime that displaced it
  Outcome events outrank agent assertions. LLM-authored edges act on B only; they can
  never remove anything from M0, and a displaced belief stays retrievable via pull.
* Background keys (identifiers constant across ALL closed episodes) carry no regime
  information and are ignored for scoping; this is computed from the agent's own
  experience, not from any task hint.

Pure python + sqlite3; no LLM calls; unit-tested offline in test_smash_cl.py.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

import smash_cl
from smash_cl import fts_relevance, rank_nodes, sha256_text

BELIEF_KINDS = ("hypothesis", "pitfall", "strategy", "question")
STATUSES = ("active", "falsified", "superseded", "regime_returned")
EVENTS = ("admit", "restate", "support", "contra", "supersede", "answered", "regime_return", "outcome_logged")
# R10b: `outcome_log` events record "delivered in episode k; episode k PASSED/FAILED" and derive NO status
# (base_status only reads cause == "outcome", which no production path writes any more).
CAUSES = ("admission", "lexical_restatement", "outcome", "agent_assertion", "context_key_match", "outcome_log")
LINK_KINDS = smash_cl.LINK_KINDS
# scope tiers for push ranking: rank_nodes' other terms sum to <= 1.75, so +-2 makes the tiers strict
# (in-scope > unscoped > out-of-scope); out-of-scope beliefs only ever fill spare budget.
SCOPE_MATCH = 2.0
SCOPE_OUT = -2.0
_DISPLACING = ("corrects", "supersedes")

# ---------------------------------------------------------------------------
# Entity keys (S6 canonicaliser, Python mirror of core/guard/entity.go canonIdent)
# ---------------------------------------------------------------------------

_RUN = re.compile(r"[A-Za-z0-9_.\-/]+")
_SHAPED = re.compile(r"\d|[A-Za-z0-9][-_.][A-Za-z0-9]")
_OWNER_REPO_SEG = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def _canon(s: str) -> str:
    return re.sub(r"[-_./]", "", s.lower())


def entity_keys(text: str) -> frozenset:
    """Canonical entity identifiers named in text.

    A run segment is a key when it is entity-shaped (contains a digit or an internal
    '-', '_' or '.', as in canonIdent) and its canonical form has >= 3 chars and a letter
    (pure numbers such as line numbers are dropped). Both segments of an `owner/name`
    pair (exactly two identifier segments, no extension) are keys as well.
    """
    out = set()
    for run in _RUN.findall(text or ""):
        run = run.strip("-_./")
        if not run:
            continue
        segs = [s.strip("-_.") for s in run.split("/")]
        segs = [s for s in segs if s]
        owner_name = len(segs) == 2 and all(_OWNER_REPO_SEG.fullmatch(s) for s in segs)
        for s in segs:
            c = _canon(s)
            if len(c) < 3 or not re.search(r"[a-z]", c):
                continue
            if owner_name or _SHAPED.search(s):
                out.add(c)
    return frozenset(out)


def background_keys(context_key_sets: Iterable[frozenset]) -> frozenset:
    """Keys present in EVERY closed episode (needs >= 2 episodes): no regime information."""
    sets = [frozenset(s) for s in context_key_sets]
    if len(sets) < 2:
        return frozenset()
    acc = set(sets[0])
    for s in sets[1:]:
        acc &= s
    return frozenset(acc)


# ---------------------------------------------------------------------------
# Outcome predicate (deterministic, domain-agnostic)
# ---------------------------------------------------------------------------

_POS = re.compile(r"\b(passed|succeeded|success|successful|correct|solved)\b", re.I)
_NEG = re.compile(r"\b(failed|failure|incorrect|wrong|unsolved)\b", re.I)


def outcome_polarity(metadata: Optional[dict], content: str = "") -> tuple[int, str]:
    """(+1 | -1 | 0, basis). Structured signals first (success/passed/correct/solved bool,
    then reward sign); otherwise a generic English verdict lexicon on the final feedback,
    used only when exactly one polarity class occurs. 0 = no adjudication."""
    md = metadata or {}
    for k in ("success", "passed", "correct", "solved"):
        if isinstance(md.get(k), bool):
            return (1 if md[k] else -1), f"metadata:{k}"
    r = md.get("reward")
    if isinstance(r, (int, float)) and not isinstance(r, bool) and r != 0:
        return (1 if r > 0 else -1), "metadata:reward"
    pos, neg = bool(_POS.search(content or "")), bool(_NEG.search(content or ""))
    if pos != neg:
        return (1 if pos else -1), "feedback_text"
    return 0, "none"


# ---------------------------------------------------------------------------
# Belief Layer B
# ---------------------------------------------------------------------------

def _tokset(s: str) -> set:
    return {t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", s or "")}


def _jacc(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


@dataclass
class Belief:
    belief_id: str
    kind: str
    text: str
    regime: str
    keys: list
    author: str
    created_episode: int
    anchors: list = field(default_factory=list)   # [{episode, pin, quote_verified}]
    anchor_ctx_keys: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class BeliefLayer:
    """Entity-keyed, outcome-pinned beliefs; derived status over an append-only event log."""

    # F2 restatement thresholds: text/regime from R6c, applied only within an overlapping non-empty key scope
    RESTATE_TEXT_J = 0.30
    RESTATE_REGIME_J = 0.25
    RESTATE_KEY_J = 0.50  # key-set Jaccard required (frozen R8c; sweep in r8-artifacts/m3_belief/f2_threshold_sweep.json)

    def __init__(self):
        self.beliefs: dict[str, Belief] = {}
        self.events: list[dict] = []
        self.links: list[dict] = []
        self._key_to_bid: dict[str, str] = {}
        self._counter = 0

    # -- writes (all append-only) -------------------------------------------

    def _event(self, bid: str, event: str, cause: str, episode: int, pin: str = "", **detail) -> dict:
        assert event in EVENTS and cause in CAUSES, (event, cause)
        ev = {"seq": len(self.events) + 1, "belief_id": bid, "event": event, "cause": cause,
              "episode": int(episode or 0), "pin": pin, **detail}
        self.events.append(ev)
        return ev

    def admit(
        self,
        text: str,
        kind: str = "hypothesis",
        regime: str = "",
        episode: int = 0,
        evidence_text: str = "",
        author: str = "reflector",
        quote: str = "",
        ctx_keys: Iterable[str] = (),
        anchor_episodes: Optional[list] = None,
        restate: bool = True,
    ) -> Optional[str]:
        """Admit a belief anchored in M0. Returns its id, or None when refused (no evidence)."""
        text = (text or "").strip()[:300]
        regime = (regime or "").strip()[:200]
        if not text or not evidence_text or not episode:
            return None  # A2: no verified anchor, no belief
        kind = kind if kind in BELIEF_KINDS else "hypothesis"
        pin = "sha256:" + sha256_text(evidence_text)
        quote = (quote or "").strip()
        anchor_eps = sorted({int(e) for e in (anchor_episodes or [episode])})
        anchors = [{"episode": e, "pin": pin if e == episode else "",
                    "quote_verified": e == episode and bool(quote) and quote in evidence_text} for e in anchor_eps]
        keys = sorted(entity_keys(f"{text} {regime}") & entity_keys(evidence_text))
        key = sha256_text(f"{kind}␟{text}␟{regime}")
        if key in self._key_to_bid:  # exact restatement: same belief, new anchor
            bid = self._key_to_bid[key]
            self._add_anchor(bid, anchors)
            self._event(bid, "restate", "lexical_restatement", episode, pin, by=bid)
            return bid
        self._counter += 1
        bid = f"B{self._counter}"
        self.beliefs[bid] = Belief(bid, kind, text, regime, keys, author, int(episode), anchors,
                                   sorted(set(ctx_keys)))
        self._key_to_bid[key] = bid
        self._event(bid, "admit", "admission", episode, pin, author=author)
        if restate:
            self._restatement(bid, episode, pin)
        return bid

    def _add_anchor(self, bid: str, anchors: list) -> None:
        have = {a["episode"] for a in self.beliefs[bid].anchors}
        for a in anchors:
            if a["episode"] not in have:
                self.beliefs[bid].anchors.append(a)

    def _restatement(self, bid: str, episode: int, pin: str) -> Optional[str]:
        """F2: a near-duplicate of an existing same-kind, same-key-scope, non-displaced belief
        keeps BOTH beliefs (A1), adds a `supports` link new->old, and anchors the old one to
        this episode (restatement corroboration, labelled as such, not an outcome)."""
        b = self.beliefs[bid]
        if not b.keys:
            return None
        tb, rb = _tokset(b.text), _tokset(b.regime)
        best, best_j = None, 0.0
        for oid, o in self.beliefs.items():
            if oid == bid or o.kind != b.kind or not o.keys:
                continue
            if _jacc(set(o.keys), set(b.keys)) < self.RESTATE_KEY_J:
                continue
            if self.base_status(oid) != "active":
                continue
            jt, jr = _jacc(tb, _tokset(o.text)), _jacc(rb, _tokset(o.regime))
            if jt >= self.RESTATE_TEXT_J and jr >= self.RESTATE_REGIME_J and jt > best_j:
                best, best_j = oid, jt
        if best is None:
            return None
        self.add_link("supports", bid, best, episode=episode, author="code:restatement")
        self._add_anchor(best, [{"episode": int(episode), "pin": pin, "quote_verified": False}])
        self._event(best, "restate", "lexical_restatement", episode, pin, by=bid, text_j=round(best_j, 3))
        return best

    def add_link(self, kind: str, src: str, dst: str, episode: int = 0, author: str = "reflector",
                 evidence: str = "") -> bool:
        if kind not in LINK_KINDS or src not in self.beliefs or dst not in self.beliefs or src == dst:
            return False
        if any(l["kind"] == kind and l["src"] == src and l["dst"] == dst for l in self.links):
            return False
        self.links.append({"kind": kind, "src": src, "dst": dst, "episode": int(episode or 0),
                           "author": author, "evidence": (evidence or "")[:200]})
        if kind in _DISPLACING:
            self._event(dst, "supersede", "agent_assertion", episode, by=src, link=kind)
        return True

    def mark_answered(self, bid: str, episode: int) -> bool:
        if bid in self.beliefs and self.beliefs[bid].kind == "question":
            self._event(bid, "answered", "agent_assertion", episode)
            return True
        return False

    def record_outcome(self, bid: str, polarity: int, episode: int, pin: str, ctx_keys: Iterable[str],
                       basis: str = "") -> Optional[dict]:
        """Code-adjudicated status event pinned to an observed episode outcome."""
        if bid not in self.beliefs or polarity == 0:
            return None
        return self._event(bid, "support" if polarity > 0 else "contra", "outcome", episode, pin,
                           ctx_keys=sorted(set(ctx_keys)), basis=basis)

    # -- derived status ------------------------------------------------------

    def _events_of(self, bid: str) -> list[dict]:
        return [e for e in self.events if e["belief_id"] == bid]

    def base_status(self, bid: str, _visiting: Optional[set] = None) -> str:
        """Context-free status: falsified (outcome) > superseded (assertion) > active."""
        evs = self._events_of(bid)
        outcome = [e for e in evs if e["cause"] == "outcome"]
        last_out = outcome[-1] if outcome else None
        if last_out is not None and last_out["event"] == "contra":
            return "falsified"
        if any(e["event"] == "answered" for e in evs):
            return "superseded"
        sup = self.live_superseders(bid, _visiting)
        if sup:
            last_sup_seq = max(e["seq"] for e in evs if e["event"] == "supersede" and e.get("by") in sup)
            if not (last_out is not None and last_out["event"] == "support" and last_out["seq"] > last_sup_seq):
                return "superseded"
        return "active"

    def _supersede_events_on(self, bid: str) -> list[dict]:
        return [e for e in self.events if e["belief_id"] == bid and e["event"] == "supersede"]

    def _reaches(self, src: str, target: str) -> Optional[int]:
        """If `target` (transitively) supersedes `src`, the seq of the newest such edge on src."""
        best, stack, seen = None, [(src, None)], set()
        while stack:
            node, first_seq = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            for e in self._supersede_events_on(node):
                fs = e["seq"] if first_seq is None else first_seq
                if e.get("by") == target:
                    best = fs if best is None else max(best, fs)
                else:
                    stack.append((e.get("by"), fs))
        return best

    def live_superseders(self, bid: str, _visiting: Optional[set] = None) -> list[str]:
        """Active beliefs whose displacing edge into `bid` is authoritative. Cycles break
        deterministically in favour of the NEWEST edge (never mutual annihilation)."""
        visiting = set(_visiting or ()) | {bid}
        out = []
        for e in self._supersede_events_on(bid):
            src = e.get("by")
            if src in visiting or src in out:
                continue
            back = self._reaches(src, bid)
            if back is not None and back > e["seq"]:
                continue  # bid displaced src more recently: this older edge loses the cycle
            if self.base_status(src, visiting) == "active":
                out.append(src)
        return out

    def scoped(self, keys: Iterable[str], background: frozenset) -> frozenset:
        return frozenset(keys) - background

    def regime_returns(self, bid: str, ctx: frozenset, background: frozenset = frozenset()) -> bool:
        """Code path for regime return (R7 Fable 3.3 #4)."""
        b = self.beliefs[bid]
        C = ctx - background
        Kb = self.scoped(b.keys, background)
        base = self.base_status(bid)
        if base == "superseded":
            if not (Kb & C):
                return False
            sups = self.live_superseders(bid)
            if not sups:
                return False
            for s in sups:
                Ks = self.scoped(self.beliefs[s].keys, background)
                dist_b, dist_s = Kb - Ks, Ks - Kb
                if not (dist_b & C) or (dist_s & C):
                    return False
            return True
        if base == "falsified":
            evs = self._events_of(bid)
            last_sup = max([e["seq"] for e in evs if e["event"] == "support" and e["cause"] == "outcome"] or [0])
            contra_ctx = set()
            for e in evs:
                if e["event"] == "contra" and e["seq"] > last_sup:
                    contra_ctx |= set(e.get("ctx_keys") or [])
            S_anchor = (frozenset(b.anchor_ctx_keys) | frozenset(b.keys)) - background
            S_contra = frozenset(contra_ctx) - background
            return bool((S_anchor - S_contra) & C) and not ((S_contra - S_anchor) & C)
        return False

    def status(self, bid: str, ctx: Optional[frozenset] = None, background: frozenset = frozenset()) -> str:
        base = self.base_status(bid)
        if base in ("falsified", "superseded") and ctx is not None and self.regime_returns(bid, ctx, background):
            return "regime_returned"
        return base

    def counts(self, bid: str) -> dict:
        evs = self._events_of(bid)
        return {
            "outcome_support_eps": len({e["episode"] for e in evs if e["event"] == "support"}),
            "outcome_contra_eps": len({e["episode"] for e in evs if e["event"] == "contra"}),
            "restated_eps": len({a["episode"] for a in self.beliefs[bid].anchors}),
        }

    # -- frontier for the push index ----------------------------------------

    def frontier(self, ctx: frozenset, background: frozenset = frozenset(), record_episode: Optional[int] = None,
                 ctx_pin: str = "", exclude_out_of_scope: bool = False) -> dict:
        """Render-ready view (same shape as HypothesisGraph.read_closure_frontier()).

        Active and regime_returned beliefs are delivered with a status label and a
        `scope_score` tier (SCOPE_MATCH on a discriminative key match, SCOPE_OUT when keyed but
        out of scope). Displaced beliefs are disclosed WITH their correction (never silently
        hidden). exclude_out_of_scope drops SCOPE_OUT beliefs from the PUSH view only (they
        stay pullable); default off."""
        C = ctx - background
        out = {"hypotheses": [], "pitfalls": [], "questions": [], "falsified": [], "returned": [], "out_of_scope": []}
        for bid, b in self.beliefs.items():
            st = self.status(bid, ctx, background)
            Kb = self.scoped(b.keys, background)
            match = len(Kb & C)
            scope = (SCOPE_MATCH if match else (SCOPE_OUT if (Kb and C) else 0.0))
            c = self.counts(bid)
            label = st
            if c["outcome_support_eps"] >= 2 and st == "active":
                label = f"active, outcome-corroborated x{c['outcome_support_eps']}"
            elif c["restated_eps"] >= 2 and st == "active":
                label = f"active, restated x{c['restated_eps']}"
            node = {"node_id": bid, "text": b.text, "regime": b.regime, "status": label,
                    "created_episode": b.created_episode, "anchors": [a["episode"] for a in b.anchors],
                    "scope_score": scope, "key_match": match}
            if st == "regime_returned":
                sups = self.live_superseders(bid)
                node["status"] = "regime_returned" + (f"; displaced by {','.join(sups)} in another regime" if sups else "")
                out["returned"].append(bid)
                if record_episode is not None and not any(
                    e["belief_id"] == bid and e["event"] == "regime_return" and e["episode"] == record_episode
                    for e in self.events
                ):
                    self._event(bid, "regime_return", "context_key_match", record_episode, ctx_pin,
                                matched=sorted(Kb & C))
            if scope == SCOPE_OUT and st != "regime_returned":
                out["out_of_scope"].append(bid)
                if exclude_out_of_scope:
                    continue
            if st in ("active", "regime_returned"):
                sect = {"hypothesis": "hypotheses", "strategy": "hypotheses", "pitfall": "pitfalls",
                        "question": "questions"}[b.kind]
                out[sect].append(node)
            else:
                sups = self.live_superseders(bid)
                by = ",".join(sups) if sups else ("outcome" if st == "falsified" else "answered")
                out["falsified"].append({**node, "superseded_by": by,
                                         "replacement_text": " | ".join(self.beliefs[s].text for s in sups)})
        return out

    def reflector_view(self, ctx: frozenset, background: frozenset, query: str, now_episode: int,
                       budget_chars: int = 6000) -> str:
        """F2: the reflector sees the RANKED view, packed whole-node into its budget (no mid-object cut)."""
        fr = self.frontier(ctx, background)
        items = rank_nodes(fr["hypotheses"] + fr["pitfalls"] + fr["questions"], query, now_episode)
        items += rank_nodes(fr["falsified"], query, now_episode)
        lines, used = [], 0
        for n in items:
            rec = {"id": n["node_id"], "status": n["status"], "text": n["text"], "regime": n["regime"]}
            if n.get("superseded_by"):
                rec["superseded_by"] = n["superseded_by"]
            s = json.dumps(rec, separators=(",", ":"), ensure_ascii=False)
            if used + len(s) + 1 > budget_chars:
                continue
            lines.append(s)
            used += len(s) + 1
        return "\n".join(lines)

    # -- serialization ---------------------------------------------------------

    def to_dict(self) -> dict:
        return {"beliefs": [b.to_dict() for b in self.beliefs.values()], "events": list(self.events),
                "links": list(self.links), "counter": self._counter}

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefLayer":
        L = cls()
        L._counter = int(d.get("counter", 0))
        for bd in d.get("beliefs", []):
            b = Belief(**bd)
            L.beliefs[b.belief_id] = b
            L._key_to_bid[sha256_text(f"{b.kind}␟{b.text}␟{b.regime}")] = b.belief_id
        L.events = [dict(e) for e in d.get("events", [])]
        L.links = [dict(l) for l in d.get("links", [])]
        return L


# ---------------------------------------------------------------------------
# Reflector output -> B (model proposes, code admits)
# ---------------------------------------------------------------------------

def apply_reflector_output_b(layer: BeliefLayer, payload: dict, episode: int, store, ctx_keys=()) -> dict:
    """Admit reflector proposals into B. Anchors must name closed M0 episodes; the anchor
    transcript is the evidence (pinned by sha256); quotes are verified byte-for-byte."""
    stats = {"admitted": 0, "refused": 0, "links": 0, "rejected_links": 0, "answered": 0, "quotes_verified": 0}
    if not isinstance(payload, dict):
        return stats
    closed = {e["episode_id"] for e in store.scan_recent_timeline(limit=1_000_000)}
    at: dict[str, str] = {}
    for i, nd in enumerate((payload.get("new_nodes") or [])[:6]):
        if not isinstance(nd, dict):
            continue
        anchors = [a for a in (nd.get("anchors") or [episode]) if isinstance(a, int) and a in closed]
        if episode in closed and episode not in anchors:
            anchors = [episode] + anchors
        if not anchors:
            stats["refused"] += 1
            continue
        evidence = store.episode_transcript_text(episode if episode in anchors else anchors[0])
        bid = layer.admit(str(nd.get("text", "")), kind=str(nd.get("kind", "hypothesis")),
                          regime=str(nd.get("regime", "")), episode=episode if episode in anchors else anchors[0],
                          evidence_text=evidence, quote=str(nd.get("quote", "") or ""),
                          ctx_keys=ctx_keys, anchor_episodes=anchors)
        if bid is None:
            stats["refused"] += 1
            continue
        at[f"@{i + 1}"] = bid
        stats["admitted"] += 1
        stats["quotes_verified"] += any(a["quote_verified"] for a in layer.beliefs[bid].anchors)

    def res(ref):
        ref = str(ref).strip()
        return at.get(ref) or (ref if ref in layer.beliefs else None)

    for link in (payload.get("links") or [])[:8]:
        if not isinstance(link, dict):
            continue
        s, t = res(link.get("source", "")), res(link.get("target", ""))
        if s and t and layer.add_link(str(link.get("kind", "")), s, t, episode=episode, author="reflector",
                                      evidence=str(link.get("evidence", ""))):
            stats["links"] += 1
        else:
            stats["rejected_links"] += 1
    for q in payload.get("answered_questions") or []:
        qid = res(q)
        if qid and layer.mark_answered(qid, episode):
            stats["answered"] += 1
    return stats


def bind_outcome(layer: BeliefLayer, delivered: Iterable[str], cited: Iterable[str], polarity: int, basis: str,
                 episode: int, pin: str, ctx_keys: frozenset, background: frozenset = frozenset()) -> list[dict]:
    """Outcome LOGGER (R10b; was the R8c outcome binder).

    For every belief that was delivered (pushed or pulled) or cited in the episode, append one
    pinned `outcome_logged` event: "delivered/cited in episode k; episode k's observed outcome was
    PASSED/FAILED/unknown". Code derives NO status from it (A6 taken literally): one failed
    episode can no longer falsify every co-delivered belief in bulk, and nothing flip-flops.
    The agent reads these events (MEMORY sql over belief_events) and judges for itself.
    Non-delivery is never logged as anything. `ctx_keys`/`background` are recorded only."""
    cited = set(cited)
    out = []
    verdict = {1: "passed", -1: "failed"}.get(polarity, "unknown")
    for bid in sorted(set(delivered) | cited, key=lambda x: int(x[1:]) if x[1:].isdigit() else 0):
        if bid not in layer.beliefs:
            continue
        out.append(layer._event(bid, "outcome_logged", "outcome_log", episode, pin, polarity=int(polarity),
                                verdict=verdict, basis=basis, cited=bid in cited,
                                ctx_keys=sorted(set(ctx_keys) - set(background))))
    return out


# ---------------------------------------------------------------------------
# Agent-side READ-ONLY pull memory tools
# ---------------------------------------------------------------------------

TOOL_PREFIX = "MEMORY"
SQL_SCHEMA = (
    "episodes(episode_id, instance_id, instance_index, status, outcome_json); "
    "turns(turn_id, episode_id, turn_index, role, content); "
    "turns_fts(content) [FTS5; join turns_fts.rowid = turns.turn_id; WHERE turns_fts MATCH 'word']; "
    "notes(note_id, episode_id, turn_index, text, pin, retires); "
    "beliefs(belief_id, kind, text, regime, status, author, created_episode, anchors); "
    "belief_events(seq, belief_id, event, cause, episode, detail); "
    "belief_links(kind, src, dst, episode, author)"
)
TOOLS_HELP = (
    "MEMORY TOOLS (optional). To use your long-term memory INSTEAD of acting this turn, set your "
    "action/command field to one call starting with `MEMORY`:\n"
    "  MEMORY sql <SELECT ...>         read-only SQLite query over your own history. Tables: " + SQL_SCHEMA + "\n"
    "  MEMORY note <text>              append a note to your long-term memory for future tasks (what worked, "
    "what failed, where things are). Append-only; code pins it to this episode.\n"
    "  MEMORY retire <note_id> <why>   mark one of your notes as wrong or outdated (append-only; both stay visible)\n"
    "  MEMORY search <words> | MEMORY episode <n> [offset]   shortcuts: full-text search; verbatim past transcript\n"
    "Notes and beliefs are your own past conclusions (BELIEF), not evidence; turns are verbatim EVIDENCE. "
    "The result comes back as the next message; the environment is not touched. "
    "At most {max_calls} memory calls per turn."
)

_SQL_ALLOWED_ACTIONS = None  # filled lazily (sqlite3 constants)


def _sql_authorizer(action, arg1, arg2, dbname, source):
    import sqlite3
    global _SQL_ALLOWED_ACTIONS
    if _SQL_ALLOWED_ACTIONS is None:
        _SQL_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                                getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
    if action == sqlite3.SQLITE_PRAGMA:  # read-only pragmas only (FTS5 reads data_version internally)
        return sqlite3.SQLITE_OK if (arg1 or "").lower() in _SQL_READ_PRAGMAS else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in _SQL_ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


_SQL_READ_PRAGMAS = {"data_version", "table_info", "table_xinfo", "index_list", "index_info"}


_SQL_LEAD = re.compile(r"^\s*(?:(?:--[^\n]*\n)|(?:/\*.*?\*/)|\s)*(select|with)\b", re.I | re.S)


class MemoryTools:
    """Read-only query surface over M0 (evidence) and B (beliefs). Results carry pins/labels."""

    MAX_OUT = 4000
    SQL_MAX_ROWS = 50
    SQL_MAX_CELL = 400
    SQL_MAX_STEPS = 5_000_000  # sqlite VM progress-handler budget per query
    NOTE_MAX = 600

    def __init__(self, store, layer: BeliefLayer, ctx_fn=None, pin_fn=None, lock=None):
        import contextlib
        self.lock = lock or contextlib.nullcontext()  # guards B snapshots against the reflector thread
        self.store = store
        self.layer = layer
        self.ctx_fn = ctx_fn or (lambda: (frozenset(), frozenset()))
        # pin_fn() -> (episode_id, turn_index) of the CURRENT episode; notes are pinned by code, never by the model
        self.pin_fn = pin_fn
        self.delivered: set[str] = set()  # belief ids returned by pulls (for the outcome logger)
        self.verbs: dict[str, int] = {}   # live usage counts per verb

    # -- R10b: expressive read-only pull ---------------------------------------

    def _sql_conn(self):
        """Fresh connection per query: in-memory main (B snapshot) + M0 attached READ-ONLY."""
        import sqlite3
        conn = sqlite3.connect("file::memory:", uri=True)
        conn.executescript(
            "CREATE TABLE beliefs(belief_id TEXT, kind TEXT, text TEXT, regime TEXT, status TEXT, author TEXT,"
            " created_episode INTEGER, anchors TEXT);"
            "CREATE TABLE belief_events(seq INTEGER, belief_id TEXT, event TEXT, cause TEXT, episode INTEGER,"
            " pin TEXT, detail TEXT);"
            "CREATE TABLE belief_links(kind TEXT, src TEXT, dst TEXT, episode INTEGER, author TEXT);")
        ctx, bg = self.ctx_fn()
        with self.lock:
            brows = [(b.belief_id, b.kind, b.text, b.regime, self.layer.status(bid, ctx, bg), b.author,
                      b.created_episode, json.dumps([a["episode"] for a in b.anchors]))
                     for bid, b in self.layer.beliefs.items()]
            erows = [(e["seq"], e["belief_id"], e["event"], e["cause"], e["episode"], e.get("pin", ""),
                      json.dumps({k: v for k, v in e.items()
                                  if k not in ("seq", "belief_id", "event", "cause", "episode", "pin")}, sort_keys=True))
                     for e in self.layer.events]
            lrows = [(l["kind"], l["src"], l["dst"], l["episode"], l["author"]) for l in self.layer.links]
        conn.executemany("INSERT INTO beliefs VALUES(?,?,?,?,?,?,?,?)", brows)
        conn.executemany("INSERT INTO belief_events VALUES(?,?,?,?,?,?,?)", erows)
        conn.executemany("INSERT INTO belief_links VALUES(?,?,?,?,?)", lrows)
        conn.commit()
        path = self.store.db_path.replace("?", "%3f").replace("#", "%23")
        conn.execute(f"ATTACH DATABASE 'file:{path}?mode=ro' AS m0")
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_sql_authorizer)
        steps = [0]

        def progress():
            steps[0] += 1
            return 1 if steps[0] * 1000 > self.SQL_MAX_STEPS else 0

        conn.set_progress_handler(progress, 1000)
        return conn

    def sql(self, query: str) -> str:
        """Read-only SELECT/WITH over episodes, turns, turns_fts, notes, beliefs, belief_events, belief_links."""
        import sqlite3
        q = (query or "").strip().rstrip(";").strip()
        if not _SQL_LEAD.match(q):
            return "(sql refused: only a single read-only SELECT/WITH statement is allowed)"
        try:
            conn = self._sql_conn()
        except sqlite3.Error as exc:
            return f"(sql unavailable: {exc})"
        try:
            cur = conn.execute(q)
            cols = [d[0] for d in (cur.description or [])]
            rows = cur.fetchmany(self.SQL_MAX_ROWS + 1)
        except (sqlite3.Error, sqlite3.Warning, ValueError) as exc:
            return f"(sql error: {exc})"
        finally:
            conn.close()
        more = len(rows) > self.SQL_MAX_ROWS
        rows = rows[: self.SQL_MAX_ROWS]

        def cell(v):
            s = "NULL" if v is None else str(v).replace("\n", "\\n")
            return s if len(s) <= self.SQL_MAX_CELL else s[: self.SQL_MAX_CELL] + f"…(+{len(s) - self.SQL_MAX_CELL} chars)"

        lines = [" | ".join(cols)] + [" | ".join(cell(v) for v in r) for r in rows]
        out, used = [], 0
        for i, ln in enumerate(lines):
            if used + len(ln) + 1 > self.MAX_OUT - 80:
                out.append(f"(output truncated at row {i - 1} of {len(rows)}; narrow the query or use substr())")
                break
            out.append(ln)
            used += len(ln) + 1
        else:
            out.append(f"({len(rows)} row(s){'; more rows exist, add LIMIT/OFFSET' if more else ''})")
        text = "\n".join(out)
        self.delivered |= set(re.findall(r"\bB\d+\b", text)) & set(self.layer.beliefs)
        return text

    # -- R10b: agent write path (append-only, code-pinned) ----------------------

    def _pin(self):
        if self.pin_fn is None:
            return None
        ep, turn = self.pin_fn()
        if ep is None:
            return None
        return int(ep), int(turn or 0), "sha256:" + sha256_text(self.store.episode_transcript_text(int(ep)))

    def note(self, text: str, retires: Optional[int] = None) -> str:
        text = (text or "").strip()
        if not text:
            return "(note refused: empty)"
        pin = self._pin()
        if pin is None:
            return "(note refused: no open episode to pin it to)"
        ep, turn, digest = pin
        nid = self.store.append_note(ep, turn, text[: self.NOTE_MAX], digest, retires)
        what = f"retirement of N{retires}" if retires else "note"
        return f"(saved {what} as N{nid}, pinned to episode {ep} turn {turn} {digest[:23]}…)"

    def retire(self, arg: str) -> str:
        parts = (arg or "").strip().split(None, 1)
        if not parts:
            return "(retire refused: give a note id)"
        m = re.fullmatch(r"[Nn]?(\d+)", parts[0])
        known = {n["note_id"] for n in self.store.read_notes()}
        if not m or int(m.group(1)) not in known:
            return f"(retire refused: unknown note {parts[0]})"
        return self.note(parts[1] if len(parts) > 1 else "(no reason given)", retires=int(m.group(1)))

    def _belief_line(self, bid: str) -> str:
        ctx, bg = self.ctx_fn()
        b = self.layer.beliefs[bid]
        self.delivered.add(bid)
        reg = f" [when: {b.regime}]" if b.regime else ""
        return f"[BELIEF {bid} status={self.layer.status(bid, ctx, bg)} anchors={[a['episode'] for a in b.anchors]}]{reg} {b.text}"

    def search(self, query: str, k: int = 5) -> str:
        lines = []
        rel = fts_relevance({bid: f"{b.text} {b.regime}" for bid, b in self.layer.beliefs.items()}, query)
        top = [bid for bid, s in sorted(rel.items(), key=lambda kv: -kv[1]) if s > 0][:k]
        lines += [self._belief_line(bid) for bid in top]
        for h in self.store.search_episodes_fts(query, limit=k):
            for hit in h["hits"]:
                lines.append(f"[EVIDENCE ep{h['episode_id']} turn{hit['turn_index']} {hit['role']}] "
                             + hit["snippet"].replace("\n", " ")[:300])
        return "\n".join(lines) or "(no matches)"

    def beliefs(self, ident: str, k: int = 12) -> str:
        ctx, bg = self.ctx_fn()
        q = entity_keys(ident) | {_canon(ident.strip())}
        hits = [bid for bid, b in self.layer.beliefs.items() if set(b.keys) & q]
        hits.sort(key=lambda bid: -self.layer.beliefs[bid].created_episode)
        return "\n".join(self._belief_line(bid) for bid in hits[:k]) or f"(no beliefs keyed to {sorted(q)})"

    def belief(self, bid: str) -> str:
        bid = bid.strip()
        if bid not in self.layer.beliefs:
            return f"(unknown belief {bid})"
        lines = [self._belief_line(bid), f"keys={self.layer.beliefs[bid].keys}"]
        for e in self.layer._events_of(bid):
            lines.append(f"  event#{e['seq']} {e['event']} cause={e['cause']} ep={e['episode']}"
                         + (f" by={e['by']}" if e.get("by") else "") + (f" pin={e['pin'][:19]}" if e.get("pin") else ""))
        for s in self.layer.live_superseders(bid):
            lines.append("  corrected by " + self._belief_line(s))
        return "\n".join(lines)

    def episode(self, episode_id: int, offset: int = 0) -> str:
        rows = self.store.read_episode_trace(int(episode_id))
        if not rows:
            return f"(no episode {episode_id})"
        body = []
        for r in rows:
            body.append(f"[EVIDENCE ep{episode_id} turn{r['turn_index']} {r['role']} sha256:{r['sha256'][:16]}] {r['content']}")
        text = "\n".join(body)
        return text[int(offset): int(offset) + self.MAX_OUT]

    def recent(self, n: int = 5) -> str:
        return "\n".join(
            f"[EVIDENCE ep{e['episode_id']} idx={e['instance_index']} turns={e['n_turns']}] outcome={json.dumps(e['outcome'])[:200]}"
            for e in self.store.scan_recent_timeline(limit=n)
        ) or "(no closed episodes)"

    def dispatch(self, line: str) -> str:
        parts = line.strip().split(None, 2)
        if len(parts) < 2 or parts[0].upper() != TOOL_PREFIX:
            return "(not a memory call)"
        tool, arg = parts[1].lower(), (parts[2] if len(parts) > 2 else "")
        self.verbs[tool] = self.verbs.get(tool, 0) + 1
        try:
            if tool == "sql":
                out = self.sql(arg)
            elif tool == "note":
                out = self.note(arg)
            elif tool == "retire":
                out = self.retire(arg)
            elif tool == "search":
                out = self.search(arg)
            elif tool == "beliefs":
                out = self.beliefs(arg)
            elif tool == "belief":
                out = self.belief(arg)
            elif tool == "episode":
                a = arg.split()
                out = self.episode(int(a[0]), int(a[1]) if len(a) > 1 else 0)
            elif tool == "recent":
                out = self.recent()
            else:
                out = f"(unknown memory tool {tool!r})"
        except (ValueError, IndexError) as exc:
            out = f"(bad memory call: {exc})"
        return out[: self.MAX_OUT]


def find_memory_call(action) -> Optional[str]:
    """Return the `MEMORY ...` call in any string field of a structured action. R10b: the whole
    field (multi-line SQL and notes are allowed), capped at 2,000 chars."""
    fields = action.model_dump() if hasattr(action, "model_dump") else (action if isinstance(action, dict) else {})
    for v in fields.values():
        if isinstance(v, str):
            s = v.strip()
            if re.match(TOOL_PREFIX + r"(\s|$)", s, re.I):
                return s[:2000]
    return None


def run_with_memory_tools(call_llm, messages: list, tools: MemoryTools, max_calls: int = 3, log=None):
    """Pull loop: while the model answers with a MEMORY call (bounded), execute it read-only,
    append the exchange, and ask again. Returns (final_result, n_memory_calls, intermediate_results,
    added_messages)."""
    msgs = list(messages)
    extra = []
    n = 0
    while True:
        result = call_llm(msgs)
        action = result[0] if isinstance(result, tuple) else result
        call = find_memory_call(action)
        if call is None or n >= max_calls:
            return result, n, extra, msgs[len(messages):]
        n += 1
        extra.append(result)
        out = tools.dispatch(call)
        if log:
            log(call, out)
        rec = action.model_dump_json() if hasattr(action, "model_dump_json") else json.dumps(action)
        msgs.append({"role": "assistant", "content": rec})
        tail = "" if n < max_calls else "\n(Memory call budget for this turn is exhausted: respond with an environment action now.)"
        msgs.append({"role": "user", "content": f"MEMORY RESULT for `{call}`:\n{out}{tail}"})


# ---------------------------------------------------------------------------
# R10b: slim push (<= 2,000 chars): an index and orientation, not a pre-digested dump
# ---------------------------------------------------------------------------

PUSH_MAX_CHARS = 2000
_IDX_HEADER = "=== LONG-TERM MEMORY (index; pull details with MEMORY sql) ==="
_IDX_FOOTER = "=== END LONG-TERM MEMORY ==="


def render_index_block(store, layer: BeliefLayer, query: str = "", max_chars: int = PUSH_MAX_CHARS,
                       exclude_episode: Optional[int] = None, now_episode: Optional[int] = None,
                       top_beliefs: int = 3, recent_episodes: int = 3) -> tuple[str, list[str]]:
    """Counts, your notes (newest first; a retired note is shown WITH its retirement on the same
    line), recent episode outcomes, a few FTS-matched beliefs, and the table line. Whole lines only;
    never exceeds max_chars. Returns (block, delivered ids: B-numbers and N-numbers)."""
    max_chars = min(int(max_chars), PUSH_MAX_CHARS)
    notes = store.read_notes()
    retired_by = {n["retires"]: n for n in notes if n.get("retires")}
    live_notes = [n for n in reversed(notes) if not n.get("retires")]
    eps = store.scan_recent_timeline(limit=1_000_000, exclude_episode=exclude_episode)
    pol = [outcome_polarity(None, json.dumps(e["outcome"]))[0] for e in eps]
    counts = (f"Experience: {len(eps)} closed episodes ({pol.count(1)} passed, {pol.count(-1)} failed by final "
              f"feedback); {len(layer.beliefs)} beliefs (reflector-written); {len(live_notes)} notes by you "
              f"({len(retired_by)} retired).")
    tables = "MEMORY sql tables: episodes, turns, turns_fts, notes, beliefs, belief_events, belief_links."

    def clip(s: str, n: int) -> str:
        s = " ".join(str(s).split())
        return s if len(s) <= n else s[: n - 1] + "\u2026"

    note_lines = []
    for n in live_notes:
        r = retired_by.get(n["note_id"])
        tail = f"  [RETIRED by N{r['note_id']}: {clip(r['text'], 120)}]" if r else ""
        note_lines.append((f"N{n['note_id']}", f"n N{n['note_id']} [ep{n['episode_id']}]: {clip(n['text'], 300)}{tail}"))
    ep_lines = []
    for e in eps[:recent_episodes]:
        oc = e.get("outcome") or {}
        sig = oc.get("summary") or json.dumps(oc)
        ep_lines.append((None, f"# ep{e['episode_id']} idx={e.get('instance_index')} turns={e.get('n_turns')}: {clip(sig, 140)}"))
    nodes = [{"node_id": bid, "text": b.text, "regime": b.regime, "created_episode": b.created_episode,
              "anchors": [a["episode"] for a in b.anchors], "status": layer.base_status(bid)}
             for bid, b in layer.beliefs.items()]
    ranked = rank_nodes(nodes, query, now_episode)[:top_beliefs] if nodes else []
    bel_lines = [(n["node_id"], f"* {n['node_id']} ({n['status']})"
                  + (f" [when: {clip(n['regime'], 80)}]" if n["regime"] else "") + f": {clip(n['text'], 220)}")
                 for n in ranked]
    sections = [("-- Your notes (BELIEF, not evidence; newest first) --", note_lines),
                ("-- Recent episodes (EVIDENCE: final feedback excerpt) --", ep_lines),
                ("-- Beliefs matching this task (BELIEF; reflector-written; full list via MEMORY sql) --", bel_lines)]
    fixed = [_IDX_HEADER, counts, tables, _IDX_FOOTER]
    used = sum(len(x) + 1 for x in fixed) - 1
    if used > max_chars:  # degenerate tiny budget: header+footer only
        block = _IDX_HEADER + "\n" + _IDX_FOOTER
        return (block if len(block) <= max_chars else ""), []
    chosen: list[list[tuple]] = [[] for _ in sections]
    for si, (header, lines) in enumerate(sections):
        for item in lines:
            c = len(item[1]) + 1 + (0 if chosen[si] else len(header) + 1)
            if used + c > max_chars:
                break
            chosen[si].append(item)
            used += c
    parts, ids = [_IDX_HEADER, counts], []
    for (header, _), items in zip(sections, chosen):
        if items:
            parts.append(header)
            parts.extend(t for _, t in items)
            ids.extend(i for i, _ in items if i)
    parts += [tables, _IDX_FOOTER]
    block = "\n".join(parts)
    assert len(block) <= max_chars, (len(block), max_chars)
    return block, ids
