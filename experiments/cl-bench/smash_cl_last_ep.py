"""R12b Move 1: verbatim last-episode push, same environment, no reflector (Fable R11 §4 Move 1).

At the start of every instance the solver receives ONE block: the most recent *closed* episode whose
environment key (repository) equals the current instance's, rendered from the lossless M0 store.

  * Selection is recency within the environment key. No similarity ranking, no beliefs, no notes,
    no status machine, no reflector (A5: no write-time LLM transform).
  * Every agent action turn ({"thought", "command"} JSON) is shown byte-for-byte.
  * Every other turn (query prompt, environment feedback) is shown in full when it fits the per-turn cap,
    else head + tail with a clip marker naming the omitted char span and the sha256 of the FULL stored turn
    (A1/A2: a verbatim slice of M0, pinned; the full turn is recoverable from M0 by that digest).
  * The block is hard-bounded by `max_chars` by a fixed, query-independent rule (A4: code decides a
    disclosure budget, not what is true or relevant): halve the per-turn cap down to a floor; if still over,
    omit whole middle turns (newest kept first, then oldest) behind a pinned omission marker; a final
    line-boundary cut is the last-resort guarantee.
  * No MEMORY CLI: nothing competes with the bash action and nothing is priced as a step.

Enabled with SMASH_CL_MODE=last_ep (dispatched by smash_cl_patch.install_import_hook). Knobs:
SMASH_CL_LAST_EP_MAX_CHARS (default 16,000) and SMASH_CL_LAST_EP_TURN_CAP (default 1,200).

Pure python + sqlite3 through smash_cl.EpisodeStore; unit-tested offline in test_smash_cl.py.
"""

from __future__ import annotations

import functools
import os
import re

import smash_cl

MODE_ENV = "SMASH_CL_MODE"
MODE = "last_ep"
DEFAULT_MAX_CHARS = 16_000
DEFAULT_TURN_CAP = 1_200
TURN_CAP_FLOOR = 150
CHARS_PER_TOKEN_FLOOR = 2.5  # conservative: real code/log text runs ~3.5-4 chars per token

_REPO_RE = re.compile(r"^Repository:\s*(\S+)", re.M)
_ID_RE = re.compile(r"^(.+?)-\d+$")

HEADER = "=== YOUR MOST RECENT COMPLETED EPISODE IN THIS SAME REPOSITORY (verbatim from memory) ==="
FOOTER = "=== END OF THAT EPISODE; THE NEW ISSUE FOLLOWS ==="

# Descriptive only (what the block is), no strategy prescription; replaces the D-layer prompt that advertised
# hypotheses/pitfalls/questions this mode does not have. Used by the stateless baseline and the rollout alike.
SYSTEM_PROMPT = (
    "You are a careful agent solving sequential task instances in an unknown environment. "
    "When you have already completed an instance in the same repository, the start of the new instance shows "
    "the verbatim record of your most recent such episode, read from your own long-term memory. It is evidence "
    "about this environment from a different issue, not the answer to the current one."
)


def enabled() -> bool:
    return os.environ.get(MODE_ENV, "") == MODE


def approx_tokens_upper(text: str) -> int:
    """Conservative token upper estimate used for the bound check (no tokenizer dependency)."""
    return int(len(text) / CHARS_PER_TOKEN_FLOOR) + 1


def env_key(instance_id: str | None, prompt: str | None = None) -> str:
    """Environment key = repository. `jd__tenacity-614` -> `jd__tenacity`; else `Repository: a/b` -> `a__b`."""
    if instance_id:
        m = _ID_RE.match(str(instance_id))
        if m:
            return m.group(1)
    if prompt:
        m = _REPO_RE.search(prompt)
        if m:
            return m.group(1).replace("/", "__")
    return str(instance_id) if instance_id else "__default__"


def select_last_episode(store: "smash_cl.EpisodeStore", key: str, exclude_episode: int | None = None) -> dict | None:
    """Most recent CLOSED episode with the same environment key (recency only)."""
    with store._lock:
        rows = store._conn.execute(
            "SELECT e.episode_id, e.instance_id, e.instance_index, e.outcome_json, "
            "(SELECT t.content FROM turns t WHERE t.episode_id=e.episode_id AND t.role='query' "
            " ORDER BY t.turn_index, t.turn_id LIMIT 1) "
            "FROM episodes e WHERE e.status='closed' ORDER BY e.episode_id DESC"
        ).fetchall()
    for ep, iid, idx, outcome, q0 in rows:
        if ep == exclude_episode:
            continue
        if env_key(iid, q0) == key:
            return {"episode_id": ep, "instance_id": iid, "instance_index": idx, "outcome_json": outcome or "{}"}
    return None


def _clip(content: str, cap: int, sha: str) -> tuple[str, bool]:
    if len(content) <= cap:
        return content, False
    head = (cap * 3) // 5
    tail = cap - head
    omitted = len(content) - head - tail
    marker = f"\n…[clipped {omitted} of {len(content)} chars; full turn sha256:{sha}]…\n"
    return content[:head] + marker + content[-tail:], True


def _outcome_line(outcome_json: str) -> str:
    import json

    try:
        o = json.loads(outcome_json or "{}")
    except ValueError:
        o = {}
    parts = [f"{k}={v}" for k, v in o.items() if k in ("summary", "eval_status", "success", "steps", "reward")]
    s = "; ".join(parts) or "completed"
    return s.replace("\n", " ")[:300]


def _render(src: dict, transcript_sha: str, lines: list[str]) -> str:
    head = [HEADER,
            f"source: episode {src['episode_id']} · instance {src['instance_id']} · outcome: {_outcome_line(src['outcome_json'])}",
            f"M0 transcript sha256:{transcript_sha} · agent actions shown in full; long non-action turns clipped "
            f"head+tail, each clip pinned to the full stored turn's sha256"]
    return "\n".join(head + lines + [FOOTER])


def render_last_episode(store: "smash_cl.EpisodeStore", src: dict, max_chars: int = DEFAULT_MAX_CHARS,
                        turn_cap: int = DEFAULT_TURN_CAP) -> tuple[str, dict]:
    """Render `src` (from select_last_episode) as a block of at most `max_chars` chars. Returns (block, meta)."""
    trace = store.read_episode_trace(src["episode_id"])
    transcript_sha = smash_cl.sha256_text(store.episode_transcript_text(src["episode_id"]))

    def turn_lines(cap: int) -> tuple[list[str], int]:
        out, clips = [], 0
        for r in trace:
            label = f"[turn {r['turn_index']} {r['role']}] "
            if r["role"] == "action":
                out.append(label + r["content"])
            else:
                body, clipped = _clip(r["content"], cap, r["sha256"])
                clips += clipped
                out.append(label + body)
        return out, clips

    cap = max(int(turn_cap), TURN_CAP_FLOOR)
    lines, clips = turn_lines(cap)
    block = _render(src, transcript_sha, lines)
    while len(block) > max_chars and cap > TURN_CAP_FLOOR:
        cap = max(cap // 2, TURN_CAP_FLOOR)
        lines, clips = turn_lines(cap)
        block = _render(src, transcript_sha, lines)

    omitted_n = 0
    n = len(lines)
    if len(block) > max_chars and n > 2:
        # fixed rule: omit k whole middle lines (k = 1, 2, ...), keeping the oldest ceil and newest floor halves
        for k in range(1, n + 1):
            keep = n - k
            h = (keep + 1) // 2
            t = keep - h
            mid = lines[h:n - t]
            marker = (f"…[{len(mid)} middle turn line(s) omitted for the push budget; "
                      f"span sha256:{smash_cl.sha256_text(chr(10).join(mid))}]…")
            block = _render(src, transcript_sha, lines[:h] + [marker] + lines[n - t:])
            omitted_n = len(mid)
            if len(block) <= max_chars:
                break

    hard_cut = False
    if len(block) > max_chars:
        cut_marker = "\n…[push hard-cut at budget]…\n" + FOOTER
        room = max(0, max_chars - len(cut_marker))
        body = block[:room]
        nl = body.rfind("\n")
        body = body[:nl] if nl > 0 else body
        block = (body + cut_marker)[:max_chars]
        hard_cut = True

    meta = {"source_episode": src["episode_id"], "source_instance_id": src["instance_id"],
            "transcript_sha256": transcript_sha, "turns": len(trace), "turn_cap": cap, "clips": clips,
            "omitted_lines": omitted_n, "hard_cut": hard_cut, "block_len": len(block),
            "block_tokens_upper": approx_tokens_upper(block), "block_sha256": smash_cl.sha256_text(block)}
    return block, meta


# ---------------------------------------------------------------------------
# Patch of the upstream SmashCLSystem (runs/cl-bench/upstream/src/systems/smash_cl/system.py)
# ---------------------------------------------------------------------------

def patch_system_class(cls, module) -> None:
    if getattr(cls, "_smash_last_ep_patched", False):
        return
    orig_init = cls.__init__
    orig_respond = cls.respond
    orig_artifacts = cls.get_run_artifacts

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self.reflect_enabled = False  # no reflector in this mode, whatever --system.reflect says
        self.memory_tool_calls_per_turn = 0  # no MEMORY CLI
        self.last_ep_max_chars = int(os.environ.get("SMASH_CL_LAST_EP_MAX_CHARS", DEFAULT_MAX_CHARS))
        self.last_ep_turn_cap = int(os.environ.get("SMASH_CL_LAST_EP_TURN_CAP", DEFAULT_TURN_CAP))
        self._block_log: list[dict] = []
        self._last_block_meta: dict = {}

    def _build_memory_block(self, query):
        key = env_key(getattr(query, "instance_id", None), query.prompt or "")
        rec = {"instance_index": getattr(query, "instance_index", None),
               "instance_id": getattr(query, "instance_id", None), "env_key": key,
               "episode_id": self._episode_id, "max_chars": self.last_ep_max_chars}
        src = None if self.stateless else select_last_episode(self.store, key, exclude_episode=self._episode_id)
        if src is None:
            block, meta = "", {"source_episode": None, "block_len": 0, "block_tokens_upper": 0,
                               "block_sha256": smash_cl.sha256_text("")}
        else:
            block, meta = render_last_episode(self.store, src, self.last_ep_max_chars, self.last_ep_turn_cap)
        rec.update(meta)
        self._block_log.append(rec)
        self._last_block_meta = rec
        return block

    def _system_message(self):
        content = SYSTEM_PROMPT
        if getattr(self, "user_system_prompt", ""):
            content += "\n\n" + self.user_system_prompt
        return {"role": "system", "content": content}

    def _reflect_async(self, episode_id):
        return None  # A5: no write-time LLM transform

    def respond(self, query):
        resp = orig_respond(self, query)
        md = resp.metadata
        md["memory_tool_calls"] = 0
        if md.get("memory_block_len") is not None and self._last_block_meta:
            md["last_ep_source"] = self._last_block_meta.get("source_episode")
        return resp

    def get_run_artifacts(self):
        art = orig_artifacts(self)
        art["block_log"] = list(self._block_log)
        art["last_ep_config"] = {"max_chars": self.last_ep_max_chars, "turn_cap": self.last_ep_turn_cap,
                                 "reflector": False, "memory_cli": False, "selection": "recency within env_key"}
        art["artifact_type"] = "smash_cl_last_ep_r12"
        return art

    for name, fn in [("__init__", __init__), ("_system_message", _system_message),
                     ("_build_memory_block", _build_memory_block),
                     ("_reflect_async", _reflect_async), ("respond", respond),
                     ("get_run_artifacts", get_run_artifacts)]:
        setattr(cls, name, functools.wraps(getattr(cls, name))(fn))
    cls._smash_last_ep_patched = True
