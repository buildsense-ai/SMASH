"""Full 200-Probe Same-Backbone `$0`-Write `M0-FTS5` Pull Baseline (`m0_fts5_pull`) for `BEAM-10M`.

Establishes a uniform, apples-to-apples pure lexical `M0-FTS5` Pull baseline across all 200 `BEAM-10M`
probes (`dev_40` on `conv_1..2` + `heldout_160` on `conv_3..10`), matching `m0_fts5_pull_glm`:
- Reader: `zai/glm-5.3-flash` (`effort="max"`, `max_tokens=16384`, JSON actions, `MAX_TOOL_ROUNDS=7`).
- Judge: Official BEAM rubric + `EO` Kendall-tau-b judge (`catsco/deepseek-flash`, `T=0`, `seed=0`).
- Step 0 (~3 kB): ONLY conversation total turn/batch range metadata, top-6 `M0` FTS5 preview hits
  (`QUESTION FRAME`), and the user question. NO `Segmented-L2` `SPINE FRAME`, NO `instr_fts` pins,
  and NO `browse_spine` / `list_matching_sessions` spine tools.
- In-loop tools: `search_m0`, `read_turns` (24 kB turn-atomic `ReadReceipt`), `scan_timeline` (32 kB),
  and `date_diff`, backed by read-only `m0` FTS5 tables in `runs/beam-10m-det/dbs/conv_{1..10}.sqlite`.
- Isolated ledger & cache (`$2.40` hard spend cap):
  - `runs/beam-10m-det/ledger_m0_fts5.jsonl`
  - `runs/beam-10m-det/cache_m0_fts5/`
- Output summary:
  - `experiments/beam-10m/reports/beam_10m_m0_fts5_summary.json`

CLI usage:
  python3 -I experiments/beam-10m/run_m0_fts5_baseline.py verify
  python3 -I experiments/beam-10m/run_m0_fts5_baseline.py run-all --live --workers 14
  python3 -I experiments/beam-10m/run_m0_fts5_baseline.py report
"""
from __future__ import annotations

import collections
import concurrent.futures
import fcntl
import json
import math
import random
import sqlite3
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Callable

try:
    from . import beam10m_core as BC
    from . import beam10m_spine as SP
except ImportError:  # pragma: no cover - direct CLI invocation
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    import importlib

    BC = importlib.import_module("experiments.beam-10m.beam10m_core")  # type: ignore[assignment]
    SP = importlib.import_module("experiments.beam-10m.beam10m_spine")  # type: ignore[assignment]

M0_FTS5_10M_VERSION = "smash-beam10m-m0-fts5-v1"
CAP_USD = 2.40
DEFAULT_WORKERS = 14

LEDGER_PATH = BC.RUN_DIR / "ledger_m0_fts5.jsonl"
CACHE_DIR = BC.RUN_DIR / "cache_m0_fts5"
CALLS_CACHE_DIR = CACHE_DIR / "calls"
RESULTS_CACHE_DIR = CACHE_DIR / "results"
JUDGE_C_CACHE_DIR = CACHE_DIR / "judge_c"
JUDGE_S_CACHE_DIR = CACHE_DIR / "judge_s"
SUMMARY_OUT_FILE = BC.REPORT_DIR / "beam_10m_m0_fts5_summary.json"

PAGE_TURNS = SP.PAGE_TURNS          # 24,000 B
CHUNK_OVER = SP.CHUNK_OVER          # 48,000 B
CHUNK_SIZE = SP.CHUNK_SIZE          # 24,000 B
SCAN_BUDGET = SP.SCAN_BUDGET        # 32,000 B
SEARCH_M0_TOP = SP.SEARCH_M0_TOP    # 16
FRAME_K = SP.FRAME_K                # 6
FRAME_SNIP = SP.FRAME_SNIP          # 300 B
PREVIEW_BYTES = SP.PREVIEW_BYTES    # 250 B
MAX_TOOL_ROUNDS = SP.MAX_TOOL_ROUNDS  # 7 (exact parity with run_beam10m.py / freeze.json)

M0_TOOLS = frozenset({"search_m0", "read_turns", "scan_timeline", "scan_m0_timeline", "date_diff"})
M0_ACTIONS = M0_TOOLS | {"final"}

SYSTEM_10M_M0_FTS5 = """You answer a user's question about their own long history of chats with an assistant.
You are given the CONVERSATION METADATA (total session batch range, overall date span, and total turn/ChatID range) and the
QUESTION FRAME (top 6 turns matching the question's words: User text, or User+Assistant for "you" questions). The verbatim
chat log (M0) is the evidence. Answer from the QUESTION FRAME turns first and put values from other sessions in one
parenthetical, unless the question explicitly asks for the full timeline/history.
Reply with ONE JSON object per step. You MUST call at least one verification tool before emitting "final" (action="final" is
disallowed at step 0). Tools (at most 7 tool steps, then you must answer):
- {"action": "search_m0", "query": "<keywords>", "scope": "user" (default) | "all" (adds Assistant advice/code),
  "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} -> top 16 turns with previews centered on the match, each tagged
  matched_in: user | asst_only.
- {"action": "read_turns", "turn_indices": [<int>, ...], "cursor": null | "<cursor>"} -> whole verbatim turns (User +
  Assistant), 24,000 bytes per page; pass the returned cursor for the next page. Ask for at most 6 turns per call.
- {"action": "scan_timeline", "query": null | "<keywords>", "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} ->
  batch-stratified user turns across B1..B_last (or batch_range) best matching the query (<= 32 KB).
- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates.
Answer: {"action": "final", "mode": "direct" | "chronological_update" | "contradiction" | "abstain" | "ordered_list",
         "asks": "past_user_fact" | "other", "supporting_chat_ids": [<int>, ...], "response": "<answer to the user>"}
"asks" is "past_user_fact" when the question asks for a fact, detail, date, number, event, person or reason from the user's
own past (what they or a named third party said, did, had or decided), and "other" for advice, how-to, instructions,
summaries and orderings. Rules, applied to what the question asks:
A. Past facts about the user: verify them in M0 (search_m0, then read_turns). What the User says or confirms is a fact; an
   Assistant suggestion is not, unless the user adopted it. If the question presupposes a detail (a named event, meeting or
   document; how or why one thing led to another; what something only named contains; the user's life outside the chats), a
   User turn must state it itself; chat days, general context, preset names, and Assistant explanations are not it, so never
   relabel, infer, or assemble them. If no turn states the asked detail, use mode "abstain" and emit that single sentence
   without adding related background facts: "Based on the provided chat, there is no information related to <the full detail
   asked>." (plus any triggered standing format rule). Each turn header gives its session_date and the event_dates in the
   user's text; date an event by its event date. For an interval, date each event by the date first set for it; if it was
   later rescheduled or two dates are recorded, run date_diff on both, give the interval from the original date first, and
   state the alternate-anchor interval in one parenthetical sentence.
B. Advice, how-to, summaries and counts: use the full User + Assistant turns. If the user gave a standing instruction or
   formatting preference in the chat (check via search_m0 if relevant) and its trigger matches, visibly apply it in all modes,
   even when abstaining on a missing fact; apply only matching ones. Never abstain on a forward-looking request. For summaries,
   counts, comparisons and "across sessions" questions, call scan_timeline(query=...) and/or search_m0 across relevant
   batch_range slices, then read_turns on key milestone turns; name the concrete tools, libraries, versions, functions,
   numbers, dates and outcomes for each part and cover the whole timeline including every distinct qualifying item.
C. Only when asked for the current value of one named thing whose exact same subject changed: give the latest value and note
   old -> current (mode "chronological_update"); a differently named or broader figure is a separate fact, and no interval date
   changes. Only on direct "Have I / Did I ...?" questions where a User turn claims "never" doing/using X against turns showing
   X (never on intervals/counts/comparisons), use mode "contradiction": say there is contradictory information, describe both
   conflicting statements with dates/turns, explicitly state which statement is backed by the multi-turn implementation
   evidence/code, and end by asking "Could you clarify which statement is correct?"; answer other questions from the turns
   recording the events.
Ordering questions ("in order", "Mention ONLY N items"): call scan_timeline(query="<topic keywords>") first across B1..B_last
(or batch_range if date-bounded; read_turns on unverified milestones if needed); mode "ordered_list"; exactly N plain lines in
time order starting from the first session, grouping consecutive turns of the same phase into one stage-level line; each line
8-16 words naming both the stage and its concrete example or mechanism; no numbering or preamble. Distribute the N lines
proportionally across the active batches from first to last rather than front-loading B1-B2.
Multi-fact questions (lists, counts, comparisons, orderings, progressions): in the final object put a "checklist" field BEFORE
"response", listing each in-scope item as {"turn": <int>, "event_date": "<date or null>", "fact": "<short>"} from the turns
you read; then make sure the response includes every in-scope item of the checklist."""

FORCE_FINAL = SP.FORCE_FINAL


# --------------------------------------------------------------------------- Isolated $2.40 Pre-Dispatch Ledger & Judge Backends
class IsolatedLedger(BC.Ledger):
    """Flock-safe pre-dispatch ledger writing strictly to `ledger_m0_fts5.jsonl` with lock in `cache_m0_fts5/`."""

    class _Flock:
        def __init__(self, p: Path | None):
            self.p = p
            self.fh = None

        def __enter__(self):
            if self.p is not None:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                self.fh = open(str(CACHE_DIR / "ledger_m0_fts5.lock"), "a", encoding="utf-8")
                fcntl.flock(self.fh, fcntl.LOCK_EX)

        def __exit__(self, *args):
            if self.fh is not None:
                fcntl.flock(self.fh, fcntl.LOCK_UN)
                self.fh.close()


M0_LEDGER = IsolatedLedger(path=LEDGER_PATH, cap=CAP_USD, dry=True)
M0_STATS: collections.Counter = collections.Counter()
_M0_BACKENDS: dict[str, object] = {}
_M0_BACKEND_LOCK = threading.Lock()


def _patch_isolated_fe(fe) -> None:
    orig_post = fe.post
    fe.RUN = CACHE_DIR
    fe.SPEND_CAP = CAP_USD
    fe.GATEWAY = BC.MAGPIE_URL
    fe.AUTH = BC.MAGPIE_AUTH
    fe.PRICE.update(BC.PRICE)

    def _post_logged(body):
        return M0_LEDGER.post(orig_post, body)

    def call(path, body, valid_fn):
        path = Path(path)
        if path.exists():
            M0_STATS["cache_hit"] += 1
            return json.loads(path.read_text(encoding="utf-8"))
        M0_STATS["paid_call"] += 1
        attempts = []
        while len(attempts) < 3:
            if fe.HALT.is_set():
                return None
            status, env, ms = _post_logged(body)
            if status != 200:
                attempts.append({"status": status, "error": env if isinstance(env, str) else None, "latency_ms": ms})
                time.sleep(3 * len(attempts))
                continue
            ch = env["choices"][0]
            content, finish = ch["message"].get("content") or "", ch.get("finish_reason")
            err = "length" if finish == "length" else valid_fn(content)
            attempts.append(
                {
                    "status": 200,
                    "content": content,
                    "finish_reason": finish,
                    "usage": env.get("usage"),
                    "upstream_model": env.get("model"),
                    "latency_ms": ms,
                    "error": err,
                }
            )
            if err is None:
                break
        last = attempts[-1]
        rec = {
            "model": body["model"],
            "valid": last.get("status") == 200 and last.get("error") is None,
            "content": last.get("content", ""),
            "finish_reason": last.get("finish_reason"),
            "usage": last.get("usage"),
            "upstream_model": last.get("upstream_model"),
            "n_attempts": len(attempts),
            "attempts": attempts,
        }
        fe.atomic_write(path, json.dumps(rec, indent=1))
        return rec

    fe.spent = lambda: M0_LEDGER.committed()
    fe.post = _post_logged
    fe.call = call


def _ensure_m0_backends(workers: int = DEFAULT_WORKERS) -> tuple[object, object]:
    with _M0_BACKEND_LOCK:
        if "bc" in _M0_BACKENDS and "bsc" in _M0_BACKENDS:
            return _M0_BACKENDS["bc"], _M0_BACKENDS["bsc"]
        for d in (CACHE_DIR, CALLS_CACHE_DIR, RESULTS_CACHE_DIR, JUDGE_C_CACHE_DIR, JUDGE_S_CACHE_DIR):
            d.mkdir(parents=True, exist_ok=True)
        bio = BC._load_mod("beam10m_m0_judge_io", BC.ROOT / "experiments" / "beam-watchdog" / "beam_judge_io.py")
        bc, bsc = bio.build_backends(JUDGE_C_CACHE_DIR, JUDGE_S_CACHE_DIR, workers)
        for fe in list({id(f): f for f in (bc.fe, bsc.fe, bsc.bc.fe)}.values()):
            _patch_isolated_fe(fe)
        _M0_BACKENDS["bc"] = bc
        _M0_BACKENDS["bsc"] = bsc
        return bc, bsc


def m0_glm_call(
    path: Path,
    messages: list[dict],
    effort: str = "max",
    json_object: bool = True,
    validator=None,
    max_tokens: int = 16384,
    tries: int = 4,
) -> dict:
    bc, _ = _ensure_m0_backends()
    fe = bc.fe
    body = BC.glm_body(messages, effort=effort, json_object=json_object, max_tokens=max_tokens)

    def chk(c):
        if not (c or "").strip():
            return "empty"
        return validator(c) if validator else None

    for k in range(tries):
        rec0 = fe.call(path, body, chk)
        if rec0 is None and not path.exists():
            raise BC.BudgetStop("fe backstop halted")
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("valid"):
            return rec
        last = (rec.get("attempts") or [{}])[-1]
        if last.get("status") == 200:
            return rec
        path.unlink(missing_ok=True)
        time.sleep(4 * (k + 1) + random.random() * 2)
    raise RuntimeError(f"transport failure x{tries}: {path.name}")


def score_probes_m0(probes: list[dict], answers: dict[str, str], workers: int = DEFAULT_WORKERS) -> dict[str, dict]:
    """Score probes via official BEAM judge (`catsco/deepseek-flash`, T=0) caching exclusively under `cache_m0_fts5/`."""
    _, bsc = _ensure_m0_backends(workers=workers)
    bsc.WORKERS = workers
    res = bsc.score_probes_official_and_amb(probes, answers, "10m", judge_model=BC.DS)
    return {
        r["probe_id"]: {
            "cat": r["category"],
            "cid": r["conv_id"],
            "off": float(r["official_score"]),
            "item": float(r["amb_score"]),
            **({"eo_tau_f1": float(r["eo_tau_f1"])} if "eo_tau_f1" in r else {}),
        }
        for r in res["per_probe"]
    }


def m0_spend_summary() -> dict:
    M0_LEDGER.refresh()
    by_phase_model: dict[str, list] = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0])
    by_phase: dict[str, float] = collections.defaultdict(float)
    for r in M0_LEDGER.rows.values():
        if r["state"] == "settled":
            k = f"{r['phase']}|{r['model']}|{r.get('effort')}"
            by_phase_model[k][0] += 1
            by_phase_model[k][1] += r["usd"]
            by_phase_model[k][2] += int(r.get("input_tokens") or 0)
            by_phase_model[k][3] += int(r.get("cached_tokens") or 0)
            by_phase_model[k][4] += int(r.get("output_tokens") or 0)
            by_phase[r["phase"]] += r["usd"]
    return {
        "write_time_llm_usd": 0.0,
        "external_embeddings": 0,
        "ledger_path": str(LEDGER_PATH.relative_to(BC.ROOT)),
        "cache_dir": str(CACHE_DIR.relative_to(BC.ROOT)),
        "settled_usd": round(M0_LEDGER.settled(), 4),
        "committed_usd": round(M0_LEDGER.committed(), 4),
        "code_cap_usd": CAP_USD,
        "states": M0_LEDGER.states(),
        "by_phase_settled_usd": {k: round(v, 4) for k, v in sorted(by_phase.items())},
        "by_phase_model_effort": {
            k: {
                "calls": n,
                "usd": round(v, 4),
                "input_tokens": inp,
                "cached_tokens": ctok,
                "output_tokens": outp,
            }
            for k, (n, v, inp, ctok, outp) in sorted(by_phase_model.items())
        },
    }


# --------------------------------------------------------------------------- Pure M0-FTS5 Runtime (Zero Spine, Zero Pins)
class Beam10MM0FTS5Runtime:
    """Lossless M0-only C-native SQLite FTS5 Runtime (zero D_det Spine, zero instr_fts pins)."""

    def __init__(self, conv: dict, ro_db_path: Path | None = None):
        self.cid = str(conv["conversation_id"])
        self.m0 = BC.build_m0_store(conv)
        self.turns = self.m0["turns"]
        self.batches = self.m0["batches"]
        self.batch_nums = [b["batch_num"] for b in self.batches]
        self.lock = threading.Lock()
        self._chunks: dict[int, list[str]] = {}
        self._m0_df: dict[tuple[str, str], int] = {}

        if ro_db_path is not None and ro_db_path.exists():
            self.db = sqlite3.connect(f"file:{ro_db_path.resolve()}?mode=ro", uri=True, check_same_thread=False)
            cnt = int(self.db.execute("SELECT count(*) FROM m0").fetchone()[0])
            assert cnt == len(self.turns), f"conv_{self.cid}: sqlite m0={cnt} != turns={len(self.turns)}"
        else:
            self.db = sqlite3.connect(":memory:", check_same_thread=False)
            self.db.execute(
                "CREATE VIRTUAL TABLE m0 USING fts5(ti UNINDEXED, b_num UNINDEXED, user, asst, tokenize='porter unicode61')"
            )
            self.db.executemany(
                "INSERT INTO m0 (ti, b_num, user, asst) VALUES (?, ?, ?, ?)",
                [
                    (
                        t["turn_idx"],
                        t["batch_num"],
                        SP._norm_u(BC.SYNTH_MARKER_RE.sub("", t["user_text"])),
                        SP._norm_u(t["asst_text"]),
                    )
                    for t in self.turns
                ],
            )

        b0, b_last = self.batches[0], self.batches[-1]
        mid_lo = self.turns[0]["msg_ids"][0] if self.turns else 0
        mid_hi = self.turns[-1]["msg_ids"][-1] if self.turns else 0
        self.conv_metadata = (
            "=== CONVERSATION METADATA ===\n"
            f"Sessions: {len(self.batches)} chronological chat batches "
            f"(Batch {b0['batch_num']}..Batch {b_last['batch_num']}, {b0['real_date']} to {b_last['real_date']})\n"
            f"Total turns: {len(self.turns)} verbatim User+Assistant turns "
            f"(Turn 0..Turn {len(self.turns) - 1}, ChatIDs {mid_lo}..{mid_hi})"
        )

    def close(self) -> None:
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> Beam10MM0FTS5Runtime:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def rank_m0(
        self,
        query: str,
        scope: str = "user",
        batch: int | None = None,
        batch_range: tuple[int, int] | None = None,
        limit: int = 48,
    ) -> list[int]:
        toks = SP._tiered_toks(query, max_terms=24)
        if not toks:
            return []
        scope_eff = "all" if str(scope).lower() == "all" else "user"
        or_expr = " OR ".join(f'"{t}"' for t in toks)
        bm25_expr = f"user : ({or_expr})" if scope_eff == "user" else or_expr

        filter_sql = ""
        filter_params: list = []
        if batch is not None:
            filter_sql = " AND CAST(b_num AS INT) = ?"
            filter_params = [batch]
        elif batch_range is not None:
            filter_sql = " AND CAST(b_num AS INT) BETWEEN ? AND ?"
            filter_params = [batch_range[0], batch_range[1]]

        pool = max(48, int(limit))
        bm25_sql = (
            f"SELECT ti FROM m0 WHERE m0 MATCH ?{filter_sql} "
            f"ORDER BY bm25(m0, 0.0, 0.0, 2.0, 1.0) LIMIT {pool}"
        )

        N = max(1, len(self.turns))
        idf_score: dict[int, float] = collections.defaultdict(float)
        with self.lock:
            bm25_hits = [
                int(r[0]) for r in self.db.execute(bm25_sql, tuple([bm25_expr] + filter_params)).fetchall()
            ]
            term_sql = f"SELECT ti FROM m0 WHERE m0 MATCH ?{filter_sql}"
            for t in toks:
                t_expr = f'user : "{t}"' if scope_eff == "user" else f'"{t}"'
                rows = [int(r[0]) for r in self.db.execute(term_sql, tuple([t_expr] + filter_params)).fetchall()]
                df_key = (scope_eff, t)
                if df_key not in self._m0_df:
                    if not filter_params:
                        self._m0_df[df_key] = len(rows)
                    else:
                        self._m0_df[df_key] = int(
                            self.db.execute("SELECT count(*) FROM m0 WHERE m0 MATCH ?", (t_expr,)).fetchone()[0]
                        )
                df = self._m0_df[df_key]
                if not rows:
                    continue
                w = math.log((N + 1.0) / (df + 0.5))
                if scope_eff == "all":
                    u_rows = {
                        int(r[0])
                        for r in self.db.execute(term_sql, tuple([f'user : "{t}"'] + filter_params)).fetchall()
                    }
                    for ti in rows:
                        idf_score[ti] += w * (1.5 if ti in u_rows else 1.0)
                else:
                    for ti in rows:
                        idf_score[ti] += w

        rrf: dict[int, float] = collections.defaultdict(float)
        for r, ti in enumerate(bm25_hits):
            rrf[ti] += 1.0 / (50.0 + r + 1.0)
        idf_ranked = sorted(idf_score, key=lambda ti: (-idf_score[ti], ti))[:pool]
        for r, ti in enumerate(idf_ranked):
            rrf[ti] += 1.0 / (50.0 + r + 1.0)
        return sorted(rrf, key=lambda ti: (-rrf[ti], -idf_score.get(ti, 0.0), ti))[: int(limit)]

    def question_frame(self, question: str) -> tuple[str, list[int]]:
        """Pure M0-FTS5 top-K QUESTION FRAME (~2.6 kB; NO SPINE FRAME, NO instr_fts standing-instruction pins)."""
        asst_q = bool(SP.YOU_ASST_RE.search(str(question)))
        scope = "all" if asst_q else "user"
        hits = self.rank_m0(str(question), scope=scope, limit=FRAME_K)
        blocks = [
            f"{SP.turn_head(self.turns[ti])}\nUser: "
            f"{SP.center_clip(' '.join(BC.SYNTH_MARKER_RE.sub('', self.turns[ti]['user_text']).split()), question, 150 if asst_q else FRAME_SNIP)}"
            + (
                f"\nAssistant: {SP.center_clip(' '.join(self.turns[ti]['asst_text'].split()), question, 200)}"
                if asst_q and self.turns[ti]["asst_text"]
                else ""
            )
            for ti in hits
        ]
        hdr = (
            "User+Assistant turns matching this 'you' question"
            if asst_q
            else "user turns matching the question's own words"
        )
        return (
            f"=== QUESTION FRAME (top {FRAME_K} {hdr}; previews clipped) ===\n"
            + ("\n\n".join(blocks) if blocks else "(no turn matches the question's words)")
        ), hits

    def search_m0(self, query: str, scope: str = "user", batch=None, batch_range=None) -> tuple[str, list[int]]:
        query = str(query or "").strip()
        if not query:
            return "search_m0 error: give a non-empty query.", []
        scope_eff = "all" if str(scope).lower() == "all" else "user"
        b_one = SP._parse_batch_num(batch)
        b_rng = SP._parse_batch_range(batch_range)
        hits = self.rank_m0(query, scope=scope_eff, batch=b_one, batch_range=b_rng, limit=SEARCH_M0_TOP)
        if not hits:
            return "search_m0: no matching turns.", []
        out = []
        for ti in hits:
            t = self.turns[ti]
            u = SP.center_clip(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).strip(), query, PREVIEW_BYTES)
            a = SP.center_clip(t["asst_text"], query, PREVIEW_BYTES)
            out.append(
                f"{SP.turn_head(t)} matched_in: {SP.matched_in(t, query)}\nUser: {u}"
                + (f"\nAssistant: {a}" if a else "")
            )
        return (
            f"search_m0 top {len(hits)} (previews are clipped around the match; read_turns gives whole turns):\n\n"
            + "\n\n".join(out)
        ), hits

    def scan_timeline(self, query=None, batch=None, batch_range=None) -> str:
        """Pure M0 batch-stratified user timeline scan (<= 32,000 B), identical to Beam10MRuntime.scan_timeline."""
        b_one = SP._parse_batch_num(batch)
        b_rng = SP._parse_batch_range(batch_range)
        by_b: collections.OrderedDict[int, list[dict]] = collections.OrderedDict()
        for t in self.turns:
            bn = int(t["batch_num"])
            if b_one is not None and bn != b_one:
                continue
            if b_one is None and b_rng is not None and not (b_rng[0] <= bn <= b_rng[1]):
                continue
            by_b.setdefault(bn, []).append(t)
        if not by_b:
            return f"scan_timeline: no turns in batch={batch!r} batch_range={batch_range!r}."
        nbat = len(by_b)
        q = str(query or "").strip()

        rank_pos: dict[int, int] = {}
        if q:
            for pos, ti in enumerate(
                self.rank_m0(q, scope="user", batch=b_one, batch_range=b_rng, limit=max(600, len(self.turns) // 4))
            ):
                rank_pos[ti] = pos

        target_batches = list(by_b.keys())
        if q and nbat > 20 and rank_pos:
            matching_bs = [b for b, ts in by_b.items() if any(t["turn_idx"] in rank_pos for t in ts)]
            if len(matching_bs) >= 6:
                target_batches = matching_bs

        eff_nbat = len(target_batches)
        quota = max(1, 120 // eff_nbat)
        picks: collections.OrderedDict[int, list[dict]] = collections.OrderedDict()
        min_fill = 1 if eff_nbat > 30 else min(quota, 3)

        for b in target_batches:
            ts = by_b[b]
            if q:
                ranked = sorted([t for t in ts if t["turn_idx"] in rank_pos], key=lambda t: rank_pos[t["turn_idx"]])[:quota]
                if len(ranked) < min(min_fill, len(ts)):
                    seen = {t["turn_idx"] for t in ranked}
                    rem = [t for t in ts if t["turn_idx"] not in seen]
                    need = min(len(rem), min(min_fill, len(ts)) - len(ranked))
                    if need > 0:
                        ranked += [
                            rem[k] for k in sorted({round(k * (len(rem) - 1) / max(1, need - 1)) for k in range(need)})
                        ]
                picks[b] = sorted(ranked, key=lambda t: t["turn_idx"])
            else:
                if len(ts) <= quota:
                    picks[b] = list(ts)
                elif quota == 1:
                    picks[b] = [ts[0]]
                else:
                    sel = sorted({round(k * (len(ts) - 1) / (quota - 1)) for k in range(quota)})
                    picks[b] = [ts[k] for k in sel]

        n_pick = sum(len(v) for v in picks.values())
        hdr = (
            f"scan_timeline: {n_pick} user turns over {eff_nbat} batches "
            f"(up to {quota}/batch, query={q!r}); read_turns gives verbatim turns."
        )
        lines: list[str] = [hdr]
        for snip in (180, 140, 100, 70, 45, 30):
            lines = [hdr]
            for b, ts in picks.items():
                d0 = SP.turn_date(by_b[b][0])
                lines.append(f"=== Batch {b} ({d0}) ===")
                for t in ts:
                    u = " ".join(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
                    s = SP.center_clip(u, q, snip) if q else BC.clip_utf8(u, snip)
                    lines.append(f"[T{t['turn_idx']}|{SP.turn_date(t)}] {s}")
            txt = "\n".join(lines)
            if BC.nb(txt) <= SCAN_BUDGET:
                return txt
        out: list[str] = []
        used = 0
        for ln in lines:
            if used + BC.nb(ln) + 1 > SCAN_BUDGET - 40:
                out.append("[scan_timeline capped at 32,000 B]")
                break
            out.append(ln)
            used += BC.nb(ln) + 1
        return "\n".join(out)

    def units(self, ti: int) -> list:
        full = SP.render_turn(self.turns[ti])
        if BC.nb(full) <= CHUNK_OVER:
            return [ti]
        ch = self._chunks.setdefault(ti, BC.chunk_utf8(full, CHUNK_SIZE))
        return [f"{ti}#{k + 1}/{len(ch)}" for k in range(len(ch))]

    def render_unit(self, u) -> str:
        if isinstance(u, int):
            return SP.render_turn(self.turns[u])
        ti, kk = u.split("#")
        k, n = map(int, kk.split("/"))
        return (
            f"[Turn {ti} chunk {k}/{n} (turn is {BC.nb(SP.render_turn(self.turns[int(ti)])):,} B; byte-exact)]\n"
            f"{self._chunks[int(ti)][k - 1]}"
        )

    @staticmethod
    def whole_turns(shown: list) -> list[int]:
        return SP.Beam10MRuntime.whole_turns(shown)

    def page(self, kind: str, items: list, render, st: dict, page_bytes: int = PAGE_TURNS) -> tuple[str, list]:
        blocks, shown, used = [], [], 0
        for it in items:
            b = render(it)
            if blocks and used + BC.nb(b) + 2 > page_bytes:
                break
            blocks.append(b)
            shown.append(it)
            used += BC.nb(b) + 2
        rest = items[len(shown) :]
        cur = None
        if rest:
            st["n_cursor"] = st.get("n_cursor", 0) + 1
            cur = f"{kind}{st['n_cursor']}"
            st.setdefault("cursors", {})[cur] = (kind, rest)
        receipt = (
            f"[ReadReceipt delivered={json.dumps(shown)} whole={len(shown)}/{len(shown)} bytes={used} "
            f"pending={len(rest)} cursor={json.dumps(cur)}]"
        )
        return "\n\n".join(blocks + [receipt]), shown

    def read_turns(self, idxs, cursor, st: dict) -> tuple[str, list[int]]:
        if cursor and cursor in st.get("cursors", {}) and st["cursors"][cursor][0] == "t":
            want_u = st["cursors"].pop(cursor)[1]
            bad = []
        else:
            want, bad = [], []
            for x in idxs if isinstance(idxs, list) else []:
                try:
                    ti = int(x)
                except (TypeError, ValueError):
                    bad.append(x)
                    continue
                if 0 <= ti < len(self.turns):
                    if ti not in want:
                        want.append(ti)
                else:
                    bad.append(x)
            want_u = [u for ti in sorted(want)[:40] for u in self.units(ti)]
        if not want_u:
            return f"read_turns error: give turn_indices in 0..{len(self.turns) - 1} (or a valid cursor).", []
        txt, shown = self.page("t", want_u, self.render_unit, st, page_bytes=PAGE_TURNS)
        return (txt + (f"\n[invalid turn_indices ignored: {bad}]" if bad else "")), self.whole_turns(shown)

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        act = obj.get("action")
        if act == "read_turns":
            return self.read_turns(obj.get("turn_indices"), obj.get("cursor"), st)
        if act == "search_m0":
            sc = "all" if st.get("default_scope") == "all" else (obj.get("scope") or "user")
            txt, _ = self.search_m0(obj.get("query"), sc, obj.get("batch"), obj.get("batch_range"))
            return txt, []
        if act in ("scan_timeline", "scan_m0_timeline"):
            return self.scan_timeline(obj.get("query"), obj.get("batch"), obj.get("batch_range")), []
        if act == "date_diff":
            return SP.date_diff(obj.get("d1"), obj.get("d2")), []
        return f"Unknown action {act!r}; use one of {sorted(M0_ACTIONS)}.", []


def m0_fts5_10m_sig() -> str:
    return BC.sha256_hex(
        SYSTEM_10M_M0_FTS5
        + M0_FTS5_10M_VERSION
        + str(
            (
                PAGE_TURNS,
                CHUNK_OVER,
                CHUNK_SIZE,
                SCAN_BUDGET,
                SEARCH_M0_TOP,
                FRAME_K,
                FRAME_SNIP,
                PREVIEW_BYTES,
                MAX_TOOL_ROUNDS,
            )
        )
    )[:10]


def step0_messages_m0_fts5(rt: Beam10MM0FTS5Runtime, probe: dict) -> list[dict]:
    qframe = rt.question_frame(probe["question"])[0]
    return [
        {"role": "system", "content": SYSTEM_10M_M0_FTS5},
        {"role": "user", "content": f"{rt.conv_metadata}\n\n{qframe}\n\n=== USER QUESTION ===\n{probe['question']}"},
    ]


def make_m0_validator(step: int) -> Callable[[str], str | None]:
    allowed = M0_TOOLS if step == 0 else M0_ACTIONS

    def _valid(content: str) -> str | None:
        try:
            o = BC.parse_json_loose(content)
        except Exception as e:  # noqa: BLE001
            return f"json:{e}"[:80]
        if not isinstance(o, dict):
            return "not_dict"
        act = o.get("action")
        if step == 0 and act == "final":
            return "no_step0_final"
        if act not in allowed:
            return "bad_action"
        if act == "final" and not str(o.get("response") or "").strip():
            return "empty_final"
        return None

    return _valid


def answer_probe_m0_fts5(
    rt: Beam10MM0FTS5Runtime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    st = {
        "default_scope": "all" if SP.YOU_ASST_RE.search(probe["question"]) else "user",
        "question": probe["question"],
    }
    msgs = step0_messages_m0_fts5(rt, probe)
    step0_bytes = BC.nb(msgs[1]["content"])
    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(MAX_TOOL_ROUNDS + 1):
        validator = make_m0_validator(step)
        rec = model_call(step, msgs, validator)
        recs.append(rec)
        try:
            obj = BC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": (
                        "Step-0 final is disallowed: verify evidence with at least one tool "
                        '(search_m0, read_turns, scan_timeline, or date_diff) before emitting "final".'
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == MAX_TOOL_ROUNDS:
            rec_f = model_call(
                step + 1,
                msgs + [{"role": "user", "content": FORCE_FINAL}],
                make_m0_validator(step + 1),
            )
            recs.append(rec_f)
            forced = True
            try:
                final = BC.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        obs, shown = rt.tool(obj, st)
        delivered += shown
        trace.append(
            {
                "step": step,
                "action": obj.get("action"),
                "args": {k: v for k, v in obj.items() if k != "action"},
                "obs_bytes": BC.nb(obs),
                "turns": shown,
            }
        )
        left = MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
                    + (
                        'Continue: emit ONE JSON object (a tool call or "final").'
                        if left
                        else 'No tool steps left: emit the "final" JSON object now.'
                    )
                ),
            }
        ]

    final = final if isinstance(final, dict) else {}
    mode = str(final.get("mode") or "direct")
    mode = mode if mode in BC.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = BC.format_final_response(resp, mode, probe["question"])
    usage = [r.get("usage") or {} for r in recs]
    tele = {
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "delivered_turns": sorted(set(delivered)),
        "forced_final": forced,
        "mode": mode,
        "has_checklist": isinstance(final.get("checklist"), list),
        "asks": str(final.get("asks")) if final.get("asks") in ("past_user_fact", "other") else None,
        "draft_response": resp,
        "frame_turns": rt.question_frame(probe["question"])[1],
        "spine_bytes": 0,
        "step0_bytes": step0_bytes,
        "prefix_bytes": BC.nb(SYSTEM_10M_M0_FTS5) + BC.nb(rt.conv_metadata),
        "usd": round(sum(M0_LEDGER.usd(BC.GLM, u) for u in usage), 6),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "cached_tokens": sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for u in usage),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
        "reasoning_tokens": sum((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for u in usage),
    }
    return ans, tele


# --------------------------------------------------------------------------- Split Runner, Offline Verification & Paired Report
def _build_m0_runtimes(cids: tuple[str, ...]) -> tuple[list[dict], list[dict], dict[str, Beam10MM0FTS5Runtime]]:
    convs = BC.load_beam_10m_convs(cids)
    probes = BC.extract_probes(convs)
    rts: dict[str, Beam10MM0FTS5Runtime] = {}
    for c in convs:
        cid = str(c["conversation_id"])
        dbp = BC.DB_DIR / f"conv_{cid}.sqlite"
        rts[cid] = Beam10MM0FTS5Runtime(c, ro_db_path=dbp if dbp.exists() else None)
    return convs, probes, rts


def verify_m0_fts5_offline() -> dict:
    """$0 offline check of M0-FTS5 runtime, read-only SQLite binding, Step-0 byte budget (~3 kB), and tools."""
    t0 = time.monotonic()
    convs, probes, rts = _build_m0_runtimes(BC.ALL_CIDS)
    try:
        step0_sizes: list[int] = []
        conv_stats = []
        for cid in BC.ALL_CIDS:
            rt = rts[cid]
            c_probes = [p for p in probes if p["conv_id"] == cid]
            assert len(c_probes) == 20
            c_s0 = []
            for pr in c_probes:
                msgs = step0_messages_m0_fts5(rt, pr)
                assert "SPINE FRAME" not in msgs[1]["content"]
                assert "STANDING INSTRUCTIONS" not in msgs[1]["content"]
                assert "browse_spine" not in msgs[0]["content"]
                assert "list_matching_sessions" not in msgs[0]["content"]
                sz = BC.nb(msgs[1]["content"])
                c_s0.append(sz)
                step0_sizes.append(sz)
            # Smoke-test all 4 M0 tools
            s_out, _ = rt.tool({"action": "search_m0", "query": c_probes[0]["question"]}, {})
            assert "search_m0" in s_out
            r_out, shown = rt.tool({"action": "read_turns", "turn_indices": [0, 1]}, {})
            assert "[ReadReceipt" in r_out and shown == [0, 1]
            sc_out, _ = rt.tool({"action": "scan_timeline", "query": "project", "batch_range": [1, 10]}, {})
            assert "scan_timeline:" in sc_out and BC.nb(sc_out) <= SCAN_BUDGET
            dd_out, _ = rt.tool({"action": "date_diff", "d1": "2024-01-01", "d2": "2024-02-01"}, {})
            assert "31 days" in dd_out
            conv_stats.append(
                {
                    "conv_id": cid,
                    "batches": len(rt.batches),
                    "turns": len(rt.turns),
                    "metadata_bytes": BC.nb(rt.conv_metadata),
                    "mean_step0_bytes": round(statistics.mean(c_s0), 1),
                }
            )
        return {
            "status": "ok",
            "sig": m0_fts5_10m_sig(),
            "system_sha256": BC.sha256_hex(SYSTEM_10M_M0_FTS5),
            "n_convs": len(convs),
            "n_probes": len(probes),
            "mean_step0_bytes": round(statistics.mean(step0_sizes), 1),
            "min_step0_bytes": min(step0_sizes),
            "max_step0_bytes": max(step0_sizes),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "convs": conv_stats,
        }
    finally:
        for rt in rts.values():
            rt.close()


def run_m0_fts5_split(
    split_name: str,
    cids: tuple[str, ...],
    live: bool = False,
    workers: int = DEFAULT_WORKERS,
) -> dict:
    prev_dry = M0_LEDGER.dry
    M0_LEDGER.dry = not live
    phase = f"{split_name}_m0_fts5"
    M0_LEDGER.phase = phase
    sig = m0_fts5_10m_sig()
    call_dir = CALLS_CACHE_DIR / f"m0_fts5_{sig}" / split_name
    out_file = RESULTS_CACHE_DIR / f"{split_name}_m0_fts5.json"

    t0 = time.monotonic()
    convs, probes, rts = _build_m0_runtimes(cids)
    answers: dict[str, str] = {}
    teles: dict[str, dict] = {}
    errors: dict[str, str] = {}
    stop = threading.Event()
    lock = threading.Lock()

    def one(pr: dict) -> None:
        if stop.is_set():
            with lock:
                errors[pr["probe_id"]] = "skipped_after_stop"
            return
        pid = pr["probe_id"]
        rt = rts[pr["conv_id"]]

        def model_call(step: int, msgs: list[dict], validator) -> dict:
            suffix = "forced" if step > MAX_TOOL_ROUNDS else f"s{step}"
            cpath = call_dir / f"{pid}_{suffix}.json"
            return m0_glm_call(cpath, msgs, effort="max", json_object=True, validator=validator, max_tokens=16384)

        try:
            ans, tele = answer_probe_m0_fts5(rt, pr, model_call)
            with lock:
                answers[pid] = ans
                teles[pid] = tele
        except (BC.BudgetStop, BC.DryRunCall) as e:
            with lock:
                errors[pid] = f"{type(e).__name__}: {e}"
            stop.set()
        except Exception as e:  # noqa: BLE001
            with lock:
                errors[pid] = repr(e)[:300]

    try:
        # Warm KV-cache prefix on 1 probe per conversation first, then fan out across workers
        first_by_cid: dict[str, dict] = {}
        for pr in probes:
            first_by_cid.setdefault(pr["conv_id"], pr)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, max(1, len(first_by_cid)))) as ex:
            list(ex.map(one, first_by_cid.values()))

        warm_ids = {p["probe_id"] for p in first_by_cid.values()}
        rest = [p for p in probes if p["probe_id"] not in warm_ids]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, rest))

        for err in errors.values():
            if err.startswith("DryRunCall:"):
                raise BC.DryRunCall(err)
            if err.startswith("BudgetStop:"):
                raise BC.BudgetStop(err)
        if errors:
            raise RuntimeError(f"M0-FTS5 errors on {split_name}: {dict(list(errors.items())[:5])}")

        M0_LEDGER.phase = f"{phase}_judge"
        scored = score_probes_m0(probes, answers, workers=workers)
        gold = BC.gold_turns_for_convs(convs, {cid: rt.m0 for cid, rt in rts.items()})
        q_by_pid = {p["probe_id"]: p["question"] for p in probes}
        rows = {}
        for pid, sr in scored.items():
            rows[pid] = {
                **sr,
                **teles[pid],
                "answer": answers[pid],
                "gold": gold.get(pid, []),
                "question": q_by_pid[pid],
                "split": split_name,
            }
        out = {
            "status": "complete",
            "variant": "m0_fts5_pull",
            "split": split_name,
            "cids": list(cids),
            "sig": sig,
            "system_sha256": BC.sha256_hex(SYSTEM_10M_M0_FTS5),
            "n_probes": len(probes),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "spend_phase_usd": round(M0_LEDGER.settled(prefix=phase), 4),
            "spend_total_usd": round(M0_LEDGER.settled(), 4),
            "rows": rows,
        }
        RESULTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out
    finally:
        for rt in rts.values():
            rt.close()
        M0_LEDGER.dry = prev_dry


def _reader_telemetry(rows: dict[str, dict]) -> dict:
    pt = sum(int(r.get("prompt_tokens") or 0) for r in rows.values())
    ct = sum(int(r.get("cached_tokens") or 0) for r in rows.values())
    comp = sum(int(r.get("completion_tokens") or 0) for r in rows.values())
    reas = sum(int(r.get("reasoning_tokens") or 0) for r in rows.values())
    tools = collections.Counter(t for r in rows.values() for t in (r.get("tools") or []))
    modes = collections.Counter(r.get("mode") for r in rows.values())
    return {
        "n_probes": len(rows),
        "kv_cache_hit_pct": round(100.0 * ct / max(1, pt), 2),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "completion_tokens": comp,
        "reasoning_tokens": reas,
        "reader_usd": round(sum(float(r.get("usd") or 0.0) for r in rows.values()), 4),
        "steps_mean": round(statistics.mean(int(r.get("steps") or 1) for r in rows.values()), 2),
        "tool_calls_mean": round(statistics.mean(int(r.get("tool_calls") or 0) for r in rows.values()), 2),
        "forced_finals": sum(1 for r in rows.values() if r.get("forced_final")),
        "mean_spine_bytes": round(statistics.mean(int(r.get("spine_bytes") or 0) for r in rows.values()), 1),
        "mean_step0_bytes": round(statistics.mean(int(r.get("step0_bytes") or 0) for r in rows.values()), 1),
        "tools": dict(tools),
        "modes": dict(modes),
    }


def _compare_pair(arm_rows: dict[str, dict], base_rows: dict[str, dict]) -> dict:
    arm_s = BC.summarize_rows(arm_rows)
    base_s = BC.summarize_rows(base_rows)
    return {
        "delta_per_item_mean": round(arm_s["per_item_mean"] - base_s["per_item_mean"], 2),
        "delta_official_per_item_mean": round(arm_s["official_per_item_mean"] - base_s["official_per_item_mean"], 2),
        "paired_item": BC.paired_bootstrap(arm_rows, base_rows, "item", B=10_000, seed=0),
        "paired_off": BC.paired_bootstrap(arm_rows, base_rows, "off", B=10_000, seed=0),
        "cats_per_item_delta_pp": {
            k: round(arm_s["cats_per_item"][k] - base_s["cats_per_item"][k], 2)
            for k in arm_s["cats_per_item"]
        },
        "cats_official_delta_pp": {
            k: round(arm_s["cats_official"][k] - base_s["cats_official"][k], 2)
            for k in arm_s["cats_official"]
        },
    }


def _split_comparison_bundle(
    m0_rows: dict[str, dict],
    pull_rows: dict[str, dict],
    wd_rows: dict[str, dict],
) -> dict:
    m0_tele = _reader_telemetry(m0_rows)
    pull_tele = _reader_telemetry(pull_rows)
    return {
        "arms": {
            "m0_fts5_pull": BC.summarize_rows(m0_rows),
            "smash_det_pull": BC.summarize_rows(pull_rows),
            "smash_det_pull_plus_watchdog": BC.summarize_rows(wd_rows),
        },
        "paired_comparisons": {
            "smash_det_pull_vs_m0_fts5_pull": _compare_pair(pull_rows, m0_rows),
            "smash_det_pull_plus_watchdog_vs_m0_fts5_pull": _compare_pair(wd_rows, m0_rows),
        },
        "telemetry": {
            "m0_fts5_pull": m0_tele,
            "smash_det_pull": pull_tele,
            "steps_delta_vs_m0_fts5": round(pull_tele["steps_mean"] - m0_tele["steps_mean"], 2),
            "kv_cache_gain_pp_vs_m0_fts5": round(pull_tele["kv_cache_hit_pct"] - m0_tele["kv_cache_hit_pct"], 2),
        },
    }


def build_m0_fts5_summary() -> dict:
    dev_m0 = json.loads((RESULTS_CACHE_DIR / "dev_40_m0_fts5.json").read_text(encoding="utf-8"))
    ho_m0 = json.loads((RESULTS_CACHE_DIR / "heldout_160_m0_fts5.json").read_text(encoding="utf-8"))
    dev_pull = json.loads((BC.RES_DIR / "dev_40_pull.json").read_text(encoding="utf-8"))
    dev_wd = json.loads((BC.RES_DIR / "dev_40_wd.json").read_text(encoding="utf-8"))
    ho_pull = json.loads((BC.RES_DIR / "heldout_160_pull.json").read_text(encoding="utf-8"))
    ho_wd = json.loads((BC.RES_DIR / "heldout_160_wd.json").read_text(encoding="utf-8"))

    full_m0_rows = {**dev_m0["rows"], **ho_m0["rows"]}
    full_pull_rows = {**dev_pull["rows"], **ho_pull["rows"]}
    full_wd_rows = {**dev_wd["rows"], **ho_wd["rows"]}

    # Persist combined 200-probe M0-FTS5 rows inside isolated cache dir for full auditability
    (RESULTS_CACHE_DIR / "full_200_m0_fts5.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "variant": "m0_fts5_pull",
                "split": "full_200",
                "cids": list(BC.ALL_CIDS),
                "sig": m0_fts5_10m_sig(),
                "system_sha256": BC.sha256_hex(SYSTEM_10M_M0_FTS5),
                "n_probes": len(full_m0_rows),
                "rows": full_m0_rows,
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    r51_s1c_path = BC.ROOT / "runs" / "beam-r51-10m" / "results" / "s1c_m0_fts5.json"
    r51_pilot_ref = None
    if r51_s1c_path.exists():
        r51_doc = json.loads(r51_s1c_path.read_text(encoding="utf-8"))
        r51_pilot_ref = {
            "note": "Earlier R51 dev_40 pilot with 100-line per-batch manifest (~12 kB Step 0, 6 max tool rounds)",
            "summary": BC.summarize_rows(r51_doc["rows"]),
            "telemetry": _reader_telemetry(r51_doc["rows"]),
        }

    summary = {
        "schema_version": "smash.beam_10m_m0_fts5_summary.v1",
        "experiment": "beam-10m-m0-fts5-baseline",
        "description": (
            "Same-backbone $0-write, zero-embedding pure lexical M0-FTS5 Pull baseline (`m0_fts5_pull`) "
            "across all 200 BEAM-10M probes (`dev_40` conv_1..2 + `heldout_160` conv_3..10). "
            "Step 0 provides only conversation total turn/batch metadata + top-6 M0 FTS5 preview hits (~3 kB; "
            "zero Segmented-L2 SPINE FRAME, zero instr_fts pins, zero spine tools)."
        ),
        "write_time_llm_cost_usd": 0.0,
        "external_embeddings": 0,
        "models": {
            "reader": BC.GLM,
            "reader_effort": "max",
            "official_beam_judge": BC.DS,
            "gateway": "magpie-local",
        },
        "signatures": {
            "m0_fts5_version": M0_FTS5_10M_VERSION,
            "m0_fts5_sig": m0_fts5_10m_sig(),
            "system_m0_fts5_sha256": BC.sha256_hex(SYSTEM_10M_M0_FTS5),
            "max_tool_rounds": MAX_TOOL_ROUNDS,
            "tools": sorted(M0_TOOLS - {"scan_m0_timeline"}),
        },
        "dev_40": {
            **_split_comparison_bundle(dev_m0["rows"], dev_pull["rows"], dev_wd["rows"]),
            **({"r51_manifest_pilot_dev40_ref": r51_pilot_ref} if r51_pilot_ref else {}),
        },
        "heldout_160": _split_comparison_bundle(ho_m0["rows"], ho_pull["rows"], ho_wd["rows"]),
        "full_200": _split_comparison_bundle(full_m0_rows, full_pull_rows, full_wd_rows),
        "spend_and_ledger_reconciliation": m0_spend_summary(),
    }
    BC.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit(
            "Usage: run_m0_fts5_baseline.py <verify|dev-40|heldout-160|run-all|report> [--live] [--workers N]"
        )
    live = "--live" in args
    workers = DEFAULT_WORKERS
    clean_pos: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--live":
            i += 1
        elif args[i] == "--workers" and i + 1 < len(args):
            workers = int(args[i + 1])
            i += 2
        else:
            clean_pos.append(args[i])
            i += 1
    cmd = clean_pos[0]

    if cmd == "verify":
        print(json.dumps(verify_m0_fts5_offline(), indent=2))
        return
    if cmd == "dev-40":
        res = run_m0_fts5_split("dev_40", BC.DEV_CIDS, live=live, workers=workers)
        print(
            json.dumps(
                {
                    "dev_40_m0_fts5": BC.summarize_rows(res["rows"]),
                    "telemetry": _reader_telemetry(res["rows"]),
                    "spend": m0_spend_summary(),
                },
                indent=2,
            )
        )
        return
    if cmd == "heldout-160":
        res = run_m0_fts5_split("heldout_160", BC.HELDOUT_CIDS, live=live, workers=workers)
        print(
            json.dumps(
                {
                    "heldout_160_m0_fts5": BC.summarize_rows(res["rows"]),
                    "telemetry": _reader_telemetry(res["rows"]),
                    "spend": m0_spend_summary(),
                },
                indent=2,
            )
        )
        return
    if cmd == "run-all":
        run_m0_fts5_split("dev_40", BC.DEV_CIDS, live=live, workers=workers)
        run_m0_fts5_split("heldout_160", BC.HELDOUT_CIDS, live=live, workers=workers)
        summary = build_m0_fts5_summary()
        print(
            json.dumps(
                {
                    "summary_file": str(SUMMARY_OUT_FILE),
                    "dev_40": summary["dev_40"]["arms"]["m0_fts5_pull"],
                    "heldout_160": summary["heldout_160"]["arms"]["m0_fts5_pull"],
                    "full_200": summary["full_200"]["arms"]["m0_fts5_pull"],
                    "heldout_160_paired": summary["heldout_160"]["paired_comparisons"],
                    "full_200_paired": summary["full_200"]["paired_comparisons"],
                    "full_200_telemetry": summary["full_200"]["telemetry"],
                    "spend": summary["spend_and_ledger_reconciliation"],
                },
                indent=2,
            )
        )
        return
    if cmd == "report":
        summary = build_m0_fts5_summary()
        print(json.dumps({"summary_file": str(SUMMARY_OUT_FILE), "spend": summary["spend_and_ledger_reconciliation"]}, indent=2))
        return
    raise SystemExit(f"Unknown command: {cmd!r}")


if __name__ == "__main__":
    main()
