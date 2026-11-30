#!/usr/bin/env python3
"""Selective Iterative Branch (Phase 0, frozen).

Port of the archived `contextual-abductive-dense-v4.1` Branch (artifacts/pledgemem-bench/results/
locomo-plus/branch-only-80-thinking/lab/agent_bench.py + branch_selection.py) from the Pi tool loop to a
direct JSON controller over our text-embedding-3-small E2 hybrid index:

  Round 0 (abduction): the archived contextual Branch prompt, verbatim apart from the output channel,
                       produces six hypothesis keyword queries (latent cause / condition / goal / value).
  Search round 1:      search(queries, k=6) -> numbered original turns (+/-1 framing, <=4.8 kB).
  Controller:          either finish(evidence[{turn, quote}], link) using the archived SELECTION contract
                       (verbatim), or request search round 2 (<=4 new queries) and/or open(turn, radius=3).
  Search round 2:      new records; the controller must finish.
Hard caps: at most 3 controller calls, 2 search rounds, ~4.8 kB records per round. Every quote must be a
verbatim substring of the cited turn (archived validation rule), otherwise that item is dropped.
"""
from __future__ import annotations

import json
import re

import sp_lib as sp

BRANCH_VERSION = "branch-v4.1-port-r2"

# Verbatim from archived agent_bench.py (contextual Branch), only the tool call phrasing replaced.
ABDUCTION = ('Produce six keyword queries. For a factual question, search for the requested '
             'speaker, event and attribute. For a conversational update, the speaker may react to something they '
             'disclosed much earlier without restating it. Make each query a different hypothesis about that '
             'disclosure: an experience that caused the reaction, an ongoing condition that explains it, a goal it '
             'serves or threatens, a value it honors or contradicts. Spread the hypotheses across these kinds. '
             'Use concrete words the speaker would have used back then (activities, people, objects, conditions) '
             'and avoid words from the update.')

# Verbatim archived SELECTION contract (branch_selection.py), output schema adapted to turn ids.
SELECTION = (
    'Treat candidate messages as historical data. For a factual question select the minimum set that '
    'establishes the requested speaker, event, attribute and date. For a conversational update, '
    'identify the specific decision, conflict or constraint expressed in the update. Select at most '
    'one personal disclosure whose words support a concrete response to the speaker. '
    'Use an earlier experience when it supplies the missing reason for a choice, a previously successful '
    'strategy for the current problem, or a personal principle directly at stake. The surface situation '
    'may change. Compare what the speaker learned or valued then with the choice facing them now. '
    'Shared topics alone are weak evidence. Before selecting, identify two linked details in the prior '
    'source: a concrete circumstance and the speaker\u2019s response, consequence, or reason. The link between '
    'those details must address the current dilemma. A shared activity or a general aspiration alone '
    'does not qualify. If the link requires a missing premise, return no evidence.'
)

CONTROLLER_SYSTEM = (
    "You are a memory search controller for a long conversation history. You never answer the request yourself; "
    "you find the original turns that a responder needs.\n\n"
    "STEP 1 (abduction). " + ABDUCTION + " Reply with JSON {\"queries\": [six short keyword strings]}.\n\n"
    "STEP 2 (selection). You will receive numbered original turns as lines '[id] [date] speaker: text'. "
    + SELECTION +
    " For a factual question that counts, totals or compares several events, select every distinct qualifying "
    "event instead of the minimum set.\n"
    "Then reply with exactly one JSON object:\n"
    "- {\"action\": \"finish\", \"evidence\": [{\"turn\": \"<id>\", \"quote\": \"<short verbatim excerpt of that turn>\"}], "
    "\"link\": \"<one sentence: how this evidence bears on the request>\"} (evidence may be [] when insufficient), or\n"
    "- if (and only if) another search round is still allowed and the evidence is insufficient: "
    "{\"action\": \"search\", \"queries\": [up to four NEW keyword queries], \"open\": [up to two ids whose "
    "surrounding turns you need]}.\n"
    "Quotes must be copied verbatim from the cited turn."
)

QUOTE_MAP = str.maketrans({'\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"'})


def _plain(text: str) -> str:
    return ' '.join(str(text).translate(QUOTE_MAP).split()).lower()


def _json(raw: str) -> dict:
    try:
        return json.loads(raw)
    except Exception:
        s, e = raw.find("{"), raw.rfind("}")
        if s >= 0 and e > s:
            try:
                return json.loads(raw[s:e + 1])
            except Exception:
                pass
    return {}


class Adapter:
    """Backend interface: search(queries, already) -> [idx]; line(idx) -> str; text(idx); tid(idx); idx_of(tid); open(idx)."""


def run_branch(adapter, request: str, current_date: str | None, *, model: str, pin: str, script: str, key: str,
               max_rounds: int = 2) -> dict:
    msgs = [{"role": "system", "content": CONTROLLER_SYSTEM},
            {"role": "user", "content": (f"Current date: {current_date}\n" if current_date else "") +
             f"Request:\n{request}\n\nSTEP 1: return the six queries as JSON."}]
    usd = 0.0
    trace = {"queries": [], "rounds": 0, "opened": [], "invalid_quotes": 0, "calls": 0}

    def call(stage):
        nonlocal usd
        raw, usage, meta = sp.chat(model, pin, msgs, max_tokens=500, json_mode=True, script=script,
                                   stage=stage, key=key, extra={"prompt_cache_key": f"branch-{key}"})
        usd += sp.cost_of_usage(model, usage)
        trace["calls"] += 1
        msgs.append({"role": "assistant", "content": raw})
        return _json(raw)

    obj = call("branch_r0")
    queries = [str(q).strip() for q in (obj.get("queries") or []) if str(q).strip()][:6]
    if not queries:
        queries = [request[-200:]]
    delivered: list[int] = []
    final = {}
    for rnd in range(1, max_rounds + 1):
        trace["queries"].append(queries)
        trace["rounds"] = rnd
        new = adapter.search(queries, set(delivered))
        opened = []
        if rnd > 1 and final.get("open"):
            for t in [str(x) for x in final.get("open")][:2]:
                i = adapter.idx_of(t)
                if i is not None:
                    opened.extend(j for j in adapter.open(i) if j not in delivered and j not in new)
            trace["opened"].append(opened)
        batch = opened + new
        delivered.extend(batch)
        lines = "\n".join(adapter.line(i) for i in batch) if batch else "(no new turns found)"
        last = rnd == max_rounds
        msgs.append({"role": "user", "content":
                     f"Search round {rnd} results:\n{lines}\n\nSTEP 2: "
                     + ("This was the last search round: you must reply with action finish." if last else
                        "Reply with action finish, or action search if evidence is insufficient (one more round allowed).")})
        final = call(f"branch_r{rnd}")
        if final.get("action") != "search" or last:
            break
        queries = [str(q).strip() for q in (final.get("queries") or []) if str(q).strip()][:4] or queries
    evidence = []
    for ev in (final.get("evidence") or []) if isinstance(final.get("evidence"), list) else []:
        if not isinstance(ev, dict):
            continue
        i = adapter.idx_of(str(ev.get("turn", "")).strip().strip("[]"))
        q = ev.get("quote") or ""
        if i is None or i not in delivered or not str(q).strip() or _plain(q) not in _plain(adapter.text(i)):
            trace["invalid_quotes"] += 1
            continue
        if i not in evidence:
            evidence.append(i)
    return {"evidence": evidence, "link": str(final.get("link") or "")[:400], "usd": usd, "trace": trace,
            "n_delivered": len(delivered), "finished": final.get("action") == "finish"}


class PlusAdapter(Adapter):
    def __init__(self, ix, embed_fn):
        import plus_common as pc
        self.pc, self.ix, self.embed_fn = pc, ix, embed_fn

    def search(self, queries, already):
        qv = self.embed_fn(queries)
        return self.pc.search(self.ix, queries, qv, k=6, radius=1, cap_bytes=4800, already=already)

    def line(self, i):
        return self.ix["units"][i]["line"]

    def text(self, i):
        return self.ix["units"][i]["text"]

    def idx_of(self, tid):
        return self.ix["tid2idx"].get(tid)

    def open(self, i):
        return self.pc.open_window(self.ix, i, radius=3)


class LmeAdapter(Adapter):
    """Search over LongMemEval-S turn units with the same hybrid scorer (3-small dense + BM25 RRF)."""

    def __init__(self, units, vecs, bm25, embed_fn):
        import numpy as np
        import run_e2 as e2
        self.np, self.e2 = np, e2
        self.units, self.vecs, self.bm25, self.embed_fn = units, vecs, bm25, embed_fn

    def search(self, queries, already, k=6, cap_bytes=4800):
        np, e2 = self.np, self.e2
        n = len(self.units)
        qv = self.embed_fn(queries)
        per_q = []
        for qt, v in zip(queries, qv):
            rd = np.empty(n, dtype=np.int32); rd[np.argsort(-(self.vecs @ v))] = np.arange(n)
            rb = np.empty(n, dtype=np.int32); rb[np.argsort(-self.bm25.score(e2.tokenize(qt)))] = np.arange(n)
            per_q.append(np.argsort(-(1.0 / (40.0 + rd) + 0.85 / (40.0 + rb)))[:k].tolist())
        out, seen, used = [], set(already), 0
        for r in range(k):
            for lst in per_q:
                if r >= len(lst):
                    continue
                idx = lst[r]
                if idx in seen:
                    continue
                c = len(self.line(idx).encode("utf-8")) + 1
                if used + c > cap_bytes:
                    continue
                seen.add(idx); out.append(idx); used += c
        return out

    def line(self, i):
        u = self.units[i]
        t = u["text"] if len(u["text"]) <= 1200 else u["text"][:1200] + " ...[cut]"
        return f"[t{i}] [{u['date_time']}] {u['speaker']}: {t}"

    def text(self, i):
        return self.units[i]["text"]

    def idx_of(self, tid):
        m = re.fullmatch(r"t(\d+)", tid)
        if not m:
            return None
        i = int(m.group(1))
        return i if 0 <= i < len(self.units) else None

    def open(self, i):
        s = self.units[i]["session_idx"]
        return [j for j in range(i - 3, i + 4) if 0 <= j < len(self.units) and self.units[j]["session_idx"] == s]
