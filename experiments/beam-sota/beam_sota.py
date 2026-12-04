"""SMASH M0 Single-Agent Active Recall + Evidence-First Reader on BEAM-100K.

Architecture (strictly $0 write-time LLM cost, single-agent recall control, zero GPT models):
  1. Lossless M0 session index: exact chronological user+assistant turns, batch manifest, BM25 (all + user) and dense
     (openai/text-embedding-3-small) RRF ranking.
  2. Initial 16 kB rdpack context (K=2 full top-ranked turns; S_user=600 B, S_asst=350 B query-matched windows).
  3. Bounded single-agent active recall loop (up to 3 tool calls before final response) with 3 deterministic M0 tools:
       - search_memory(query, scope="all"|"user", batch=null|1..B, top_k=10)
       - scan_timeline(batch=null|1..B)
       - read_turns(turn_indices=[...])
  4. Evidence-first final response contract distinguishing chronological state updates (latest value wins) from true
     logical contradictions (surface both & ask which is correct) and enforcing strict abstention on thin evidence.

Usage:
  python3 -I experiments/beam-sota/beam_sota.py smoke            # 10-probe dev sanity on conv 1 ($0.03)
  python3 -I experiments/beam-sota/beam_sota.py freeze           # pin code + prompt SHA-256s in freeze.json
  python3 -I experiments/beam-sota/beam_sota.py dev              # run conv 1-10 (200 probes) + check dev gate
  python3 -I experiments/beam-sota/beam_sota.py confirm          # gated one-pass held-out conv 11-20 (200 probes)
"""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CA_DIR = HERE.parent / "cleaning-ablation"
if str(CA_DIR) not in sys.path:
    sys.path.insert(0, str(CA_DIR))

import rdpack_core as R  # noqa: E402

_ca_spec = importlib.util.spec_from_file_location("ca", CA_DIR / "cleaning_ablation.py")
ca = importlib.util.module_from_spec(_ca_spec)
_saved_argv, sys.argv = sys.argv, sys.argv[:1]
_ca_spec.loader.exec_module(ca)
sys.argv = _saved_argv
fe = ca.fe

RUN = ROOT / "runs" / "beam-sota"
RUN.mkdir(parents=True, exist_ok=True)
CA_RUN = ROOT / "runs" / "cleaning-ablation"
REPORTS = HERE / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
FREEZE_PATH = HERE / "freeze.json"
LEDGER = RUN / "ledger.jsonl"

# Point fe at our isolated run directory and ledger so runs/cleaning-ablation/ stays untouched
fe.RUN = RUN
WORKERS = int(os.environ.get("BEAM_SOTA_WORKERS", "12"))
fe.WORKERS = WORKERS

DEV_IDS = [str(i) for i in range(1, 11)]
HO_IDS = [str(i) for i in range(11, 21)]
CATS = (
    "abstention",
    "contradiction_resolution",
    "event_ordering",
    "information_extraction",
    "instruction_following",
    "knowledge_update",
    "multi_session_reasoning",
    "preference_following",
    "summarization",
    "temporal_reasoning",
)

PACK_BYTES = 16384
K_FULL = 2
S_USER = 600
S_ASST = 350
MAX_FULL_MSG_BYTES = 4500
MAX_ROUNDS = 3
READER_MAX_TOKENS = 4096
JUDGE_MAX_TOKENS = 2048

DEV_CAP_USD = 3.00
TOTAL_CAP_USD = 6.00

VALID_MODES = frozenset({"direct", "chronological_update", "contradiction", "abstain"})
VALID_ACTIONS = frozenset({"search_memory", "scan_timeline", "read_turns", "final"})

AGENT_SYSTEM = """You are an evidence-grounded conversational memory assistant answering a user's question strictly from their multi-session conversation history (M0 lossless log).

You start with:
1. A Session Batch Manifest showing all conversation batches, their dates, turn ranges, and ChatID ranges.
2. An initial 16 KB retrieved excerpt pack (ranked by hybrid lexical + dense search, ordered chronologically). Messages marked `[excerpt]` were windowed around query keywords and may omit surrounding details.

### Tools (Single-Agent Active Recall — up to 3 tool calls before your final answer)
At each step, return ONLY a single JSON object matching ONE of these actions:
- Search memory turns:
  `{"action": "search_memory", "query": "<focused keywords>", "scope": "all" | "user", "batch": null | 1..B, "top_k": 10}`
  Use `scope: "user"` to search user statements/decisions/updates/preferences/instructions without assistant boilerplate; use `scope: "all"` when facts may appear in assistant replies.
- Scan chronological timeline:
  `{"action": "scan_timeline", "batch": null | 1..B}`
  `batch: null` lists chronological openings of EVERY turn across the entire conversation; `batch: k` shows detailed turn summaries in Batch `k`.
- Read full verbatim turns (resolves `[excerpt]` truncation):
  `{"action": "read_turns", "turn_indices": [t1, t2, ...]}` (up to 5 turn indices per call).
- Submit final answer:
  `{"action": "final", "mode": "direct" | "chronological_update" | "contradiction" | "abstain", "supporting_chat_ids": [int, ...], "response": "<clean Markdown answer to the user>"}`

### Mandatory Recall & Evidence Protocol
1. **Ordering & Summarization Questions**:
   - Whenever the user asks for the chronological order in which topics/aspects were brought up across conversations, OR asks for a comprehensive summary of project/conversation progress, ALWAYS call `scan_timeline` (`batch: null`) first.
   - For **ordering** questions ("list the order in which I brought up different aspects of <TOPIC> ... Mention ONLY and ONLY N items"):
     * Filter the timeline strictly to the **User** turns that specifically discuss `<TOPIC>` (including immediate short follow-up turns like `"hmm, what about..."` that continue the exact same `<TOPIC>` thread, whether consecutive in one batch or spread across batches!).
     * Do NOT include turns about unrelated sub-topics just to span batches, and if a multi-sentence User turn raises two distinct aspects (e.g., SEO/contact form AND performance optimization), list both aspects in the exact order written so your numbered list has **EXACTLY N items** in strict chronological order.
   - For **summarization** questions: after `scan_timeline(batch: null)`, call `read_turns` on key milestone turns across early, middle, and final batches (including Assistant responses where technical details/schedules were elaborated) so every phase, feature, security measure, and documentation step is covered.
2. **Implementation / Advice / Recommendation Questions**: Whenever the user asks you to write code, show how to implement a feature, or suggest libraries/tools/approaches, ALWAYS call `search_memory` with `scope: "user"` and `query: "always never format include prefer simple minimal lightweight version security style when I ask"` first to check standing user instructions and preferences in the conversation, then strictly obey every applicable user instruction and preference in `response`!
3. **Chronological Updates vs. True Logical Contradictions (CRITICAL)**:
   - **`mode: "chronological_update"` (Latest Value Wins)**: When a number, metric, deadline, quota, test coverage, commit count, schema, database, or plan changes over time across turns/batches (e.g., `800ms -> 300ms -> 250ms`, `150 -> 165 commits`, `April 1 -> April 5`, `6 -> 8 -> 10 items`), that is **normal project evolution, NOT a contradiction**. State the **LATEST updated value** (highest Turn/ChatID / latest Batch date) directly and definitively as the current answer. NEVER ask for clarification on chronological updates!
   - **`mode: "contradiction"` (Surface Both & Ask)**: ONLY when the user makes two genuinely incompatible statements that cannot be temporal evolution — specifically, claiming they *never* did/used/had something (e.g., "I have never written any Flask routes / never obtained an API key / never fixed bugs") when other turns show they *did* — explicitly state that there is **contradictory information**, describe **both statements**, and **ask which statement is correct**.
4. **Strict Abstention & User-vs-Assistant Provenance (`mode: "abstain"` — CRITICAL)**:
   - **Assistant suggestions ≠ User facts**: Generic suggestions, sample rules/configs, frameworks (e.g., MoSCoW), criteria, or rationales written by the **Assistant** when the User merely asked *"how do I configure/prioritize/choose X?"* are **NOT** facts about what the User actually enforced, used, prioritized, or why the User chose X — UNLESS a later **User** message explicitly confirms adopting them! If only the Assistant suggested them, **ABSTAIN**.
   - **Missing specific detail or unmentioned past**: Even if a general entity/event is mentioned in the chat (e.g., "set up ESLint with Airbnb guide", "integrated Formspree", "improved UI/UX based on feedback", "met Shawn who talked about storytelling", "current project intro"), if the chat **never states the exact detail asked** (*which specific* ESLint rules were enforced, *why* Formspree was chosen, *how* feedback influenced UI/UX, *specific* techniques recommended, *other* bugs besides X, or *previous* development projects/prior background beyond the current project), **DO NOT synthesize, infer, or summarize tangential facts**. State ONLY and cleanly: `"Based on the provided chat, there is no information related to <exact detail asked>."`
5. **Multi-Session Counts & Temporal Calculations**:
   - **Speaker attribution on counts**: When asked what **the user ("I")** wanted, added, or decided across sessions, count ONLY items explicitly requested/stated by the **User** (never hypothetical example fields invented by the Assistant).
   - **Temporal intervals**: When asked "how many weeks/days/months between X and Y", call `read_turns` on the exact schedule/milestone turns (including Turn 0..2 if relevant) so both dates come from the **same coherent schedule**, state both exact dates, and compute exact calendar weeks/days carefully."""

FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)


def prose_summary_text(s: str) -> str:
    return " ".join(FENCED_CODE_RE.sub(" [code] ", s).split())


FINAL_ONLY_REMINDER = (
    "Tool budget reached. Return ONLY a JSON object with `\"action\": \"final\"`, `\"mode\"`, "
    "`\"supporting_chat_ids\"`, and a complete, non-empty Markdown `\"response\"` following all protocol rules."
)


def clip_utf8(s: str, max_bytes: int) -> str:
    b = s.encode("utf-8")
    if len(b) <= max_bytes:
        return s
    _, e = R._cut(b, 0, max_bytes)
    return b[:e].decode("utf-8", errors="ignore") + "..."


def build_session_index(conv: dict) -> dict:
    """Construct lossless M0 turn list, batch manifest, and BM25/IDF structures."""
    cid = str(conv["conversation_id"])
    ca_turns = ca.extract_turns(conv)
    turns = []
    manifest_lines = []
    t_idx = 0
    for b_idx, batch in enumerate(conv["chat"]):
        b_num = b_idx + 1
        ta = next((m.get("time_anchor") for m in batch if m.get("time_anchor")), f"Batch-{b_num}")
        b_start_t = t_idx
        b_mids: list[int] = []
        i = 0
        while i < len(batch):
            m = batch[i]
            if m["role"] == "user" and i + 1 < len(batch) and batch[i + 1]["role"] == "assistant":
                a = batch[i + 1]
                mids = [int(m["id"]), int(a["id"])]
                u_txt, a_txt = m["content"], a["content"]
                msgs = [("User", int(m["id"]), u_txt), ("Assistant", int(a["id"]), a_txt)]
                head = f"[Turn {t_idx} | Batch {b_num} | Date: {ta} | ChatIDs: {mids[0]},{mids[1]}]"
                i += 2
            else:
                mids = [int(m["id"])]
                role_title = m["role"].title()
                u_txt = m["content"] if m["role"] == "user" else ""
                a_txt = m["content"] if m["role"] != "user" else ""
                msgs = [(role_title, int(m["id"]), m["content"])]
                head = f"[Turn {t_idx} | Batch {b_num} | Date: {ta} | ChatID: {mids[0]}]"
                i += 1
            b_mids.extend(mids)
            full_text = head + "\n" + "\n".join(f"{r}: {c}" for r, _, c in msgs)
            turns.append(
                {
                    "turn_idx": t_idx,
                    "batch_num": b_num,
                    "time_anchor": ta,
                    "msg_ids": mids,
                    "head": head,
                    "msgs": msgs,
                    "user_text": u_txt,
                    "asst_text": a_txt,
                    "full_text": full_text,
                    "ca_text": ca_turns[t_idx]["text"],
                }
            )
            t_idx += 1
        if b_mids:
            manifest_lines.append(
                f"- Batch {b_num} (Date: {ta}): Turns {b_start_t}..{t_idx - 1} | ChatIDs {min(b_mids)}..{max(b_mids)} ({t_idx - b_start_t} turns)"
            )

    all_docs = [t["ca_text"] for t in turns]
    user_docs = [f"{t['head']}\n{t['user_text']}" for t in turns]
    return {
        "conv_id": cid,
        "turns": turns,
        "manifest": "\n".join(manifest_lines),
        "bm25_all": ca.BM25(all_docs),
        "bm25_user": ca.BM25(user_docs),
        "idf": R.idf_table(all_docs),
        "ca_texts": all_docs,
    }


def render_turn_rdpack(
    turn: dict,
    idf: dict[str, float],
    query: str,
    full: bool,
    s_user: int = S_USER,
    s_asst: int = S_ASST,
) -> tuple[str, set[int], set[int]]:
    if full:
        lines = [turn["head"]]
        s_ids: set[int] = set()
        for role, mid, content in turn["msgs"]:
            b = content.encode("utf-8")
            if len(b) <= MAX_FULL_MSG_BYTES:
                lines.append(f"{role}: {content}")
                s_ids.add(mid)
            else:
                w, _ = R.qwin(content, query, idf, s_bytes=MAX_FULL_MSG_BYTES)
                lines.append(f"{role} [excerpt]: {w}")
        return "\n".join(lines), s_ids, set(turn["msg_ids"])

    lines = [turn["head"]]
    s_ids = set()
    for role, mid, content in turn["msgs"]:
        cap = s_user if role.lower() == "user" else s_asst
        body, is_full = R.qwin(content, query, idf, s_bytes=cap)
        lines.append(f"{role}: {body}" if is_full else f"{role} [excerpt]: {body}")
        if is_full:
            s_ids.add(mid)
    return "\n".join(lines), s_ids, set(turn["msg_ids"])


def pack_initial_rdpack(
    index: dict,
    order: list[int],
    query: str,
    budget: int = PACK_BYTES,
    k_full: int = K_FULL,
    s_user: int = S_USER,
    s_asst: int = S_ASST,
) -> dict:
    turns = index["turns"]
    idf = index["idf"]

    def render(idx: int, full: bool):
        return render_turn_rdpack(turns[idx], idf, query, full, s_user=s_user, s_asst=s_asst)

    sel, chosen, s_ids, l_ids, _ = R.pack(order, render, budget=budget, k_full=k_full)
    ctx = "\n\n".join(chosen[i] for i in sel)
    return {
        "ctx": ctx,
        "n_turns": len(sel),
        "bytes": len(ctx.encode("utf-8")),
        "strict_ids": s_ids,
        "lenient_ids": l_ids,
        "turn_indices": sel,
    }


def exec_tool(index: dict, action_obj: dict) -> str:
    turns = index["turns"]
    idf = index["idf"]
    act = action_obj.get("action")

    if act == "search_memory":
        q = str(action_obj.get("query") or "").strip()
        if not q:
            return "Error: empty query."
        scope = str(action_obj.get("scope") or "all").lower()
        batch = action_obj.get("batch")
        batch_num = int(batch) if isinstance(batch, int) or (isinstance(batch, str) and batch.isdigit()) else None
        top_k = max(1, min(15 if scope == "user" else 10, int(action_obj.get("top_k") or 10)))

        bm = index["bm25_user"] if scope == "user" else index["bm25_all"]
        scores = bm.scores(q)
        ranked = sorted(range(len(turns)), key=lambda i: (-scores[i], i))
        if batch_num is not None:
            ranked = [i for i in ranked if turns[i]["batch_num"] == batch_num]
        picked = sorted(ranked[:top_k])
        out_blocks = []
        used = 0
        cap_total = 9216
        for i in picked:
            t = turns[i]
            if scope == "user":
                u_body = clip_utf8(t["user_text"], 900)
                blk = f"{t['head']}\nUser: {u_body}"
            else:
                blk, _, _ = render_turn_rdpack(t, idf, q, full=False, s_user=650, s_asst=450)
            nb = len(blk.encode("utf-8")) + 2
            if used + nb > cap_total and out_blocks:
                break
            out_blocks.append(blk)
            used += nb
        return "\n\n".join(out_blocks) if out_blocks else "No matching turns found."

    if act == "scan_timeline":
        batch = action_obj.get("batch")
        batch_num = int(batch) if isinstance(batch, int) or (isinstance(batch, str) and batch.isdigit()) else None
        lines = []
        used = 0
        cap_total = 65536 if batch_num is None else 16384
        per_turn_snip = max(240, min(380, (58000 // max(1, len(turns))) - 45))
        for t in turns:
            if batch_num is not None and t["batch_num"] != batch_num:
                continue
            u_one = prose_summary_text(t["user_text"])
            if batch_num is None:
                snippet = clip_utf8(u_one, per_turn_snip)
                line = f"[Turn {t['turn_idx']} | B{t['batch_num']} {t['time_anchor']} | ChatIDs {','.join(map(str, t['msg_ids']))}] User: {snippet}"
            else:
                u_snip = clip_utf8(u_one, 380)
                a_one = clip_utf8(prose_summary_text(t["asst_text"]), 180)
                line = f"{t['head']}\n  User: {u_snip}\n  Asst: {a_one}"
            nb = len(line.encode("utf-8")) + 1
            if used + nb > cap_total:
                lines.append("... [timeline truncated at byte budget; scan specific batch or read_turns for more]")
                break
            lines.append(line)
            used += nb
        return "\n".join(lines) if lines else "No turns in requested batch."

    if act == "read_turns":
        raw_idxs = action_obj.get("turn_indices") or []
        if not isinstance(raw_idxs, list):
            return "Error: turn_indices must be a list of integers."
        idxs = []
        for x in raw_idxs[:5]:
            try:
                ti = int(x)
                if 0 <= ti < len(turns) and ti not in idxs:
                    idxs.append(ti)
            except Exception:
                continue
        if not idxs:
            return f"Error: no valid turn_indices in 0..{len(turns) - 1}."
        blocks = []
        used = 0
        for ti in sorted(idxs):
            t = turns[ti]
            parts = [t["head"]]
            for role, _, content in t["msgs"]:
                parts.append(f"{role}: {clip_utf8(content, 4500)}")
            blk = "\n".join(parts)
            if used + len(blk.encode("utf-8")) > 15360 and blocks:
                break
            blocks.append(blk)
            used += len(blk.encode("utf-8"))
        return "\n\n".join(blocks)

    return f"Error: unknown action {act!r}."


def parse_agent_step(raw_content: str) -> tuple[dict | None, str | None]:
    txt = (raw_content or "").strip()
    if not txt:
        return None, "empty_content"
    if txt.startswith("```"):
        parts = txt.split("\n", 1)
        txt = parts[1].rsplit("```", 1)[0].strip() if len(parts) > 1 else txt.strip("`").strip()
    try:
        obj = json.loads(txt)
    except Exception:
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_dict"
    act = obj.get("action")
    if act not in VALID_ACTIONS:
        return None, f"bad_action:{act}"
    if act == "final":
        resp = obj.get("response")
        if not isinstance(resp, str) or not resp.strip():
            return None, "empty_final_response"
        mode = obj.get("mode", "direct")
        if mode not in VALID_MODES:
            obj["mode"] = "direct"
    return obj, None


def run_agent_probe(
    index: dict,
    probe: dict,
    initial_ctx: str,
    call_fn,
    max_rounds: int = MAX_ROUNDS,
) -> tuple[str, dict]:
    user_init = (
        f"### Session Batch Manifest\n{index['manifest']}\n\n"
        f"### Initial Retrieved Excerpts (16 KB pack, chronological)\n{initial_ctx}\n\n"
        f"### User Question\n{probe['question']}"
    )
    messages = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": user_init},
    ]
    tool_trace = []
    for step_idx in range(max_rounds):
        raw = call_fn(messages, False)
        step, err = parse_agent_step(raw)
        if err is not None:
            messages.append({"role": "assistant", "content": raw or "{}"})
            messages.append(
                {
                    "role": "user",
                    "content": f"Malformed JSON action ({err}). Return ONLY a valid JSON action object (`search_memory`, `scan_timeline`, `read_turns`, or `final`).",
                }
            )
            continue
        if step["action"] == "final":
            return step["response"].strip(), {
                "n_tool_calls": len(tool_trace),
                "tools": tool_trace,
                "mode": step.get("mode", "direct"),
                "supporting_chat_ids": step.get("supporting_chat_ids", []),
            }
        obs = exec_tool(index, step)
        tool_trace.append({k: v for k, v in step.items() if k != "response"})
        messages.append({"role": "assistant", "content": json.dumps(step, ensure_ascii=False)})
        messages.append(
            {
                "role": "user",
                "content": f"Tool observation ({step['action']}):\n{obs}\n\nContinue recall if needed or submit `{{\"action\": \"final\", ...}}`.",
            }
        )

    # Forced final step after max_rounds
    messages.append({"role": "user", "content": FINAL_ONLY_REMINDER})
    raw_final = call_fn(messages, True)
    step, err = parse_agent_step(raw_final)
    if err is None and step["action"] == "final":
        return step["response"].strip(), {
            "n_tool_calls": len(tool_trace),
            "tools": tool_trace,
            "mode": step.get("mode", "direct"),
            "supporting_chat_ids": step.get("supporting_chat_ids", []),
            "forced_final": True,
        }
    return (raw_final or "").strip(), {
        "n_tool_calls": len(tool_trace),
        "tools": tool_trace,
        "mode": "fallback_raw",
        "error": err,
    }


# ------------------------------------------------------------------ gateway + caching + scoring
def ledger_spent() -> float:
    if not LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("model") in fe.PRICE:
            tot += fe.usd(r["model"], r.get("usage"))
        else:
            tot += float(r.get("usd", 0.0))
    return tot


def set_stage_cap(cap_usd: float) -> None:
    fe.SPEND_CAP = cap_usd
    print(f"[budget] spent=${ledger_spent():.4f} / cap=${cap_usd:.2f}", flush=True)


def load_or_embed_conv(index: dict, probes: list[dict], allow_embed_api: bool) -> tuple[list[list[float]], list[list[float]]]:
    cid = index["conv_id"]
    texts = index["ca_texts"]
    qtexts = [p["question"] for p in probes]
    ca_turn_cache = CA_RUN / "embeddings" / f"turns_c{cid}.json"
    ca_query_cache = CA_RUN / "embeddings" / f"queries_c{cid}.json"
    if ca_turn_cache.exists() and ca_query_cache.exists():
        t_obj = json.loads(ca_turn_cache.read_text(encoding="utf-8"))
        q_obj = json.loads(ca_query_cache.read_text(encoding="utf-8"))
        if t_obj.get("key") == ca.sha(json.dumps(texts, ensure_ascii=False)) and q_obj.get("key") == ca.sha(
            json.dumps(qtexts, ensure_ascii=False)
        ):
            return t_obj["vecs"], q_obj["vecs"]
    if not allow_embed_api:
        raise RuntimeError(f"Missing cached embeddings for conv {cid} and allow_embed_api=False")
    orig_run = ca.RUN
    ca.RUN = RUN
    try:
        tv = ca.embed_texts(texts, f"turns_c{cid}")
        qv = ca.embed_texts(qtexts, f"queries_c{cid}")
    finally:
        ca.RUN = orig_run
    return tv, qv


def build_split_rows(conv_ids: list[str], allow_embed_api: bool) -> tuple[dict[str, dict], list[dict]]:
    indices: dict[str, dict] = {}
    rows: list[dict] = []
    for conv in ca.load_beam(conv_ids):
        cid = str(conv["conversation_id"])
        idx = build_session_index(conv)
        indices[cid] = idx
        probes = ca.parse_probes(conv)
        tv, qv = load_or_embed_conv(idx, probes, allow_embed_api=allow_embed_api)
        ca_turns = ca.extract_turns(conv)
        for qi, p in enumerate(probes):
            order = ca.argsort_desc(ca.rrf_ranks([idx["bm25_all"].scores(p["question"]), ca.dot_scores(tv, qv[qi])]))
            a0_text, a0_mids, a0_sel = ca.pack_a0(ca_turns, order)
            sm_pack = pack_initial_rdpack(idx, order, p["question"])
            rows.append(
                {
                    **{k: p[k] for k in ("probe_id", "conv_id", "category", "question", "reference", "rubric")},
                    "A0": {
                        "ctx": a0_text,
                        "n_turns": len(a0_sel),
                        "bytes": len(a0_text.encode("utf-8")),
                        "recall_lenient": ca.gold_recall_hit(p, a0_mids),
                    },
                    "SMASH": {
                        "ctx": sm_pack["ctx"],
                        "n_turns": sm_pack["n_turns"],
                        "bytes": sm_pack["bytes"],
                        "recall_lenient": ca.gold_recall_hit(p, sm_pack["lenient_ids"]),
                        "recall_strict": ca.gold_recall_hit(p, sm_pack["strict_ids"]),
                    },
                }
            )
    return indices, rows


def call_chat_cached(cache_path: Path, messages: list[dict], model: str, max_tokens: int, validator) -> dict:
    body = {
        "model": model,
        "temperature": 0,
        "seed": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    fe.call(cache_path, body, validator)
    return json.loads(cache_path.read_text(encoding="utf-8"))


def valid_step_json(content: str, final_only: bool = False):
    step, err = parse_agent_step(content)
    if err is not None:
        return err
    if final_only and step["action"] != "final":
        return "expected_final"
    return None


def valid_judge_json(content: str):
    txt = (content or "").strip()
    if txt.startswith("```"):
        parts = txt.split("\n", 1)
        txt = parts[1].rsplit("```", 1)[0].strip() if len(parts) > 1 else txt.strip("`").strip()
    try:
        o = json.loads(txt)
        if isinstance(o, dict) and "pass" in o and "score" in o:
            float(o["score"])
            return None
        return "missing_fields"
    except Exception:
        return "bad_json"


def run_smash_arm(indices: dict[str, dict], rows: list[dict], arm_tag: str = "SMASH") -> None:
    out_dir = RUN / "calls" / "reader" / arm_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    step_dir = RUN / "calls" / "agent_steps" / arm_tag
    step_dir.mkdir(parents=True, exist_ok=True)
    cur_sig = ca.sha(AGENT_SYSTEM + f"|{PACK_BYTES}|{K_FULL}|{S_USER}|{S_ASST}")

    def run_one(r: dict) -> None:
        if fe.HALT.is_set():
            return
        final_file = out_dir / f"{r['probe_id']}.json"
        if final_file.exists():
            cached = json.loads(final_file.read_text(encoding="utf-8"))
            if cached.get("valid") and (cached.get("content") or "").strip() and cached.get("sig") == cur_sig:
                return
        idx = indices[r["conv_id"]]
        step_counter = [0]

        def call_fn(messages: list[dict], final_only: bool) -> str:
            s_no = step_counter[0]
            step_counter[0] += 1
            msg_hash = ca.sha(json.dumps(messages, ensure_ascii=False, sort_keys=True))[:16]
            s_path = step_dir / f"{r['probe_id']}_s{s_no}_{msg_hash}.json"
            rec = call_chat_cached(
                s_path,
                messages,
                ca.MODEL_DS,
                READER_MAX_TOKENS,
                lambda c, fo=final_only: valid_step_json(c, final_only=fo),
            )
            return rec.get("content") or ""

        ans, trace = run_agent_probe(idx, r, r["SMASH"]["ctx"], call_fn, max_rounds=MAX_ROUNDS)
        fe.atomic_write(
            final_file,
            json.dumps({"valid": bool(ans.strip()), "sig": cur_sig, "content": ans, "trace": trace}, ensure_ascii=False, indent=1),
        )

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(run_one, rows))


def run_a0_arm(rows: list[dict], arm_tag: str = "A0_heldout") -> None:
    jobs = []
    for r in rows:
        p = RUN / "calls" / "reader" / arm_tag / f"{r['probe_id']}.json"
        body = ca.chat_body(
            ca.MODEL_DS,
            ca.READER_SYSTEM,
            f"Conversation excerpts:\n{r['A0']['ctx']}\n\nQuestion: {r['question']}",
            max_tokens=READER_MAX_TOKENS,
            json_mode=False,
        )
        jobs.append((p, body))
    fe.run_jobs(jobs, lambda c: None if (c or "").strip() else "empty_text")


def judge_arm(rows: list[dict], arm_tag: str, reader_root: Path, judge_root: Path, glm_convs: set[str]) -> None:
    jj, gj = [], []
    expected_u_sha: dict[Path, str] = {}
    for r in rows:
        rp = reader_root / "calls" / "reader" / arm_tag / f"{r['probe_id']}.json"
        if not rp.exists():
            continue
        ans = json.loads(rp.read_text(encoding="utf-8")).get("content") or ""
        u = (
            f"Category: {r['category']}\nQuestion: {r['question']}\nReference answer: {r['reference']}\n"
            f"Rubric: {json.dumps(r['rubric'], ensure_ascii=False)}\nAssistant response: {ans}"
        )
        u_sha = ca.sha(u)
        ds_p = judge_root / "calls" / "judge_ds" / arm_tag / f"{r['probe_id']}.json"
        if ds_p.exists() and json.loads(ds_p.read_text(encoding="utf-8")).get("u_sha") != u_sha:
            ds_p.unlink()
        expected_u_sha[ds_p] = u_sha
        jj.append((ds_p, ca.chat_body(ca.MODEL_DS, ca.JUDGE_SYSTEM, u, max_tokens=JUDGE_MAX_TOKENS, json_mode=True)))
        if r["conv_id"] in glm_convs:
            gl_p = judge_root / "calls" / "judge_glm" / arm_tag / f"{r['probe_id']}.json"
            if gl_p.exists() and json.loads(gl_p.read_text(encoding="utf-8")).get("u_sha") != u_sha:
                gl_p.unlink()
            expected_u_sha[gl_p] = u_sha
            gj.append((gl_p, ca.chat_body(ca.MODEL_GLM, ca.JUDGE_SYSTEM, u, max_tokens=JUDGE_MAX_TOKENS, json_mode=True)))
    fe.run_jobs(jj, valid_judge_json)
    fe.run_jobs(gj, valid_judge_json)
    for p, u_sha in expected_u_sha.items():
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
            if obj.get("u_sha") != u_sha:
                obj["u_sha"] = u_sha
                fe.atomic_write(p, json.dumps(obj, indent=1))


def load_judgment(path: Path) -> tuple[float, bool] | None:
    if not path.exists():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    txt = (rec.get("content") or "").strip()
    if not rec.get("valid") or not txt:
        return None
    if txt.startswith("```"):
        parts = txt.split("\n", 1)
        txt = parts[1].rsplit("```", 1)[0].strip() if len(parts) > 1 else txt.strip("`").strip()
    try:
        o = json.loads(txt)
        return float(o["score"]), bool(o["pass"])
    except Exception:
        return None


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2**n))


def evaluate_pair(
    rows: list[dict],
    a0_judge_root: Path,
    a0_tag: str,
    sm_judge_root: Path,
    sm_tag: str,
    glm_convs: set[str],
) -> dict:
    ds_map: dict[str, dict] = {}
    glm_map: dict[str, dict] = {}
    invalid = collections.Counter()
    cat_of = {r["probe_id"]: r["category"] for r in rows}

    for r in rows:
        pid = r["probe_id"]
        v0 = load_judgment(a0_judge_root / "calls" / "judge_ds" / a0_tag / f"{pid}.json")
        vs = load_judgment(sm_judge_root / "calls" / "judge_ds" / sm_tag / f"{pid}.json")
        if v0 is None:
            invalid["ds|A0"] += 1
        if vs is None:
            invalid["ds|SMASH"] += 1
        ds_map[pid] = {"A0": v0, "SMASH": vs}
        if r["conv_id"] in glm_convs:
            g0 = load_judgment(a0_judge_root / "calls" / "judge_glm" / a0_tag / f"{pid}.json")
            gs = load_judgment(sm_judge_root / "calls" / "judge_glm" / sm_tag / f"{pid}.json")
            if g0 is None:
                invalid["glm|A0"] += 1
            if gs is None:
                invalid["glm|SMASH"] += 1
            glm_map[pid] = {"A0": g0, "SMASH": gs}

    def standalone(table: dict, arm: str, filt=lambda pid: True) -> dict:
        vals = [v[arm] for pid, v in table.items() if filt(pid) and v.get(arm) is not None]
        if not vals:
            return {"n_valid": 0, "rubric_score_pct": 0.0, "pass_rate_pct": 0.0, "n_pass": 0}
        return {
            "n_valid": len(vals),
            "rubric_score_pct": round(sum(x[0] for x in vals) / len(vals) * 100, 2),
            "pass_rate_pct": round(sum(1 for x in vals if x[1]) / len(vals) * 100, 2),
            "n_pass": sum(1 for x in vals if x[1]),
        }

    def paired_stats(table: dict, filt=lambda pid: True) -> dict:
        both = [(pid, v["A0"], v["SMASH"]) for pid, v in table.items() if filt(pid) and v.get("A0") and v.get("SMASH")]
        n = len(both)
        if n == 0:
            return {"n_paired": 0}
        b = sum(1 for _, a0, sm in both if sm[1] and not a0[1])
        c = sum(1 for _, a0, sm in both if a0[1] and not sm[1])
        a0_sc = sum(a0[0] for _, a0, _ in both) / n * 100
        sm_sc = sum(sm[0] for _, _, sm in both) / n * 100
        a0_ps = sum(1 for _, a0, _ in both if a0[1])
        sm_ps = sum(1 for _, _, sm in both if sm[1])
        return {
            "n_paired": n,
            "A0_rubric_pct": round(a0_sc, 2),
            "SMASH_rubric_pct": round(sm_sc, 2),
            "rubric_delta_pp": round(sm_sc - a0_sc, 2),
            "A0_pass": a0_ps,
            "SMASH_pass": sm_ps,
            "A0_pass_pct": round(a0_ps / n * 100, 2),
            "SMASH_pass_pct": round(sm_ps / n * 100, 2),
            "SMASH_only": b,
            "A0_only": c,
            "net_SMASH_minus_A0": b - c,
            "mcnemar_exact_p": round(mcnemar_exact(b, c), 6),
        }

    per_cat = {
        cat: {
            "paired": paired_stats(ds_map, lambda pid, cat=cat: cat_of[pid] == cat),
            "SMASH_standalone": standalone(ds_map, "SMASH", lambda pid, cat=cat: cat_of[pid] == cat),
        }
        for cat in CATS
    }
    agree = [
        (ds_map[pid][a][1], glm_map[pid][a][1])
        for pid in glm_map
        for a in ("A0", "SMASH")
        if glm_map[pid].get(a) is not None and ds_map[pid].get(a) is not None
    ]
    return {
        "standalone_ds": {"A0": standalone(ds_map, "A0"), "SMASH": standalone(ds_map, "SMASH")},
        "overall_paired_ds": paired_stats(ds_map),
        "per_category_ds": per_cat,
        "glm_20pct_paired": paired_stats(glm_map),
        "glm_20pct_standalone": {"A0": standalone(glm_map, "A0"), "SMASH": standalone(glm_map, "SMASH")},
        "glm_vs_ds_pass_agreement": f"{sum(x == y for x, y in agree)}/{len(agree)}",
        "invalid_judgments": dict(invalid),
    }


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def cmd_smoke() -> None:
    """10-probe (1 per category on conv 1) end-to-end check on real gateway."""
    set_stage_cap(DEV_CAP_USD)
    indices, rows = build_split_rows(["1"], allow_embed_api=False)
    # 1 probe per category (first probe of each category in conv 1 -> 10 probes)
    seen = set()
    sub = []
    for r in rows:
        if r["category"] not in seen:
            seen.add(r["category"])
            sub.append(r)
    run_smash_arm(indices, sub, arm_tag="SMASH_smoke")
    judge_arm(sub, "SMASH_smoke", RUN, RUN, {"1"})
    ev = evaluate_pair(sub, CA_RUN, "A0", RUN, "SMASH_smoke", {"1"})
    print(json.dumps({"smoke_conv1_10probes": ev, "spent_usd": round(ledger_spent(), 4)}, indent=2))


def cmd_freeze() -> None:
    fz = {
        "experiment": "SMASH M0 Single-Agent Active Recall + Evidence-First Reader vs A0 on BEAM-100K",
        "git_head_at_freeze": git_head(),
        "code_sha256": {"beam_sota.py": ca.sha((HERE / "beam_sota.py").read_text(encoding="utf-8"))},
        "agent_system_sha256": ca.sha(AGENT_SYSTEM),
        "judge_system_sha256": ca.sha(ca.JUDGE_SYSTEM),
        "params": {
            "pack_bytes": PACK_BYTES,
            "k_full": K_FULL,
            "s_user_bytes": S_USER,
            "s_asst_bytes": S_ASST,
            "max_tool_rounds": MAX_ROUNDS,
            "reader_max_tokens": READER_MAX_TOKENS,
            "judge_max_tokens": JUDGE_MAX_TOKENS,
            "temperature": 0,
            "seed": 0,
            "reasoning_effort": "low",
        },
        "models": {
            "reader_agent": ca.MODEL_DS,
            "primary_judge": ca.MODEL_DS,
            "rejudge_20pct": ca.MODEL_GLM,
            "embedding": ca.EMBED_MODEL,
            "gpt_llm_calls": "none",
        },
        "splits": {
            "dev": {"conv_ids": DEV_IDS, "n_probes": 200, "glm_rejudge_convs": ["1", "2"]},
            "heldout": {"conv_ids": HO_IDS, "n_probes": 200, "glm_rejudge_convs": ["11", "12"], "passes": 1},
        },
        "gate_dev_to_confirm": {
            "1_net_pass_ge_35_and_p_lt_1e-5": "SMASH - A0 paired net >= +35 probes on conv 1-10, McNemar p < 1e-5",
            "2_glm_net_gt_0": "zai/glm-5.4 20% re-judge (conv 1-2): SMASH - A0 paired net > 0",
            "3_abstention_guardrail": "abstention category: SMASH - A0 >= -2 probes (fixes rdpack's -3 guardrail failure)",
            "4_no_cat_below_minus_2": "every one of the 10 categories: SMASH - A0 >= -2 probes",
        },
        "spend_caps_usd": {"dev_cap": DEV_CAP_USD, "total_cap": TOTAL_CAP_USD},
    }
    fe.atomic_write(FREEZE_PATH, json.dumps(fz, indent=2) + "\n")
    print(json.dumps(fz, indent=2))


def verify_freeze() -> dict:
    fz = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    assert fz["code_sha256"]["beam_sota.py"] == ca.sha((HERE / "beam_sota.py").read_text(encoding="utf-8")), "beam_sota.py modified after freeze"
    assert fz["agent_system_sha256"] == ca.sha(AGENT_SYSTEM), "AGENT_SYSTEM modified after freeze"
    assert fz["judge_system_sha256"] == ca.sha(ca.JUDGE_SYSTEM), "JUDGE_SYSTEM modified after freeze"
    return fz


def cmd_dev() -> None:
    verify_freeze()
    set_stage_cap(DEV_CAP_USD)
    indices, rows = build_split_rows(DEV_IDS, allow_embed_api=False)
    run_smash_arm(indices, rows, arm_tag="SMASH")
    judge_arm(rows, "SMASH", RUN, RUN, {"1", "2"})
    ev = evaluate_pair(rows, CA_RUN, "A0", RUN, "SMASH", {"1", "2"})
    ov = ev["overall_paired_ds"]
    gl = ev["glm_20pct_paired"]
    worst_cat = min(v["paired"]["net_SMASH_minus_A0"] for v in ev["per_category_ds"].values())
    abs_delta = ev["per_category_ds"]["abstention"]["paired"]["net_SMASH_minus_A0"]
    gate = {
        "1_net_ge_35_and_p_lt_1e-5": ov["net_SMASH_minus_A0"] >= 35 and ov["mcnemar_exact_p"] < 1e-5,
        "2_glm_net_gt_0": gl["net_SMASH_minus_A0"] > 0,
        "3_abstention_ge_minus_2": abs_delta >= -2,
        "4_no_category_below_minus_2": worst_cat >= -2,
        "abstention_delta": abs_delta,
        "worst_category_delta": worst_cat,
    }
    gate["PASS"] = (
        gate["1_net_ge_35_and_p_lt_1e-5"]
        and gate["2_glm_net_gt_0"]
        and gate["3_abstention_ge_minus_2"]
        and gate["4_no_category_below_minus_2"]
    )
    rep = {
        "split": "BEAM-100K conv 1-10 (dev, n=200)",
        "freeze": "experiments/beam-sota/freeze.json",
        **ev,
        "gate": gate,
        "spent_usd_total": round(ledger_spent(), 4),
        "halted_on_cap": fe.HALT.is_set(),
    }
    fe.atomic_write(REPORTS / "dev.json", json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


def cmd_confirm() -> None:
    verify_freeze()
    dev = json.loads((REPORTS / "dev.json").read_text(encoding="utf-8"))
    if not dev["gate"]["PASS"] or dev.get("halted_on_cap"):
        raise RuntimeError(f"Refusing held-out confirm: dev gate did not pass: {dev['gate']}")
    set_stage_cap(TOTAL_CAP_USD)
    indices, ho_rows = build_split_rows(HO_IDS, allow_embed_api=True)
    run_a0_arm(ho_rows, arm_tag="A0_heldout")
    run_smash_arm(indices, ho_rows, arm_tag="SMASH_heldout")
    judge_arm(ho_rows, "A0_heldout", RUN, RUN, {"11", "12"})
    judge_arm(ho_rows, "SMASH_heldout", RUN, RUN, {"11", "12"})
    ev_ho = evaluate_pair(ho_rows, RUN, "A0_heldout", RUN, "SMASH_heldout", {"11", "12"})

    # Also compute full 400-probe BEAM-100K aggregate (dev conv 1-10 + heldout conv 11-20)
    _, dev_rows = build_split_rows(DEV_IDS, allow_embed_api=False)
    all_rows = dev_rows + ho_rows
    # Build unified lookup across dev + heldout
    full_ds_a0, full_ds_sm = [], []
    per_cat_full = collections.defaultdict(lambda: {"A0": [], "SMASH": []})
    b_tot = c_tot = n_pair_tot = 0
    for r in dev_rows:
        pid = r["probe_id"]
        v0 = load_judgment(CA_RUN / "calls" / "judge_ds" / "A0" / f"{pid}.json")
        vs = load_judgment(RUN / "calls" / "judge_ds" / "SMASH" / f"{pid}.json")
        if v0:
            full_ds_a0.append(v0)
            per_cat_full[r["category"]]["A0"].append(v0)
        if vs:
            full_ds_sm.append(vs)
            per_cat_full[r["category"]]["SMASH"].append(vs)
        if v0 and vs:
            n_pair_tot += 1
            b_tot += int(vs[1] and not v0[1])
            c_tot += int(v0[1] and not vs[1])
    for r in ho_rows:
        pid = r["probe_id"]
        v0 = load_judgment(RUN / "calls" / "judge_ds" / "A0_heldout" / f"{pid}.json")
        vs = load_judgment(RUN / "calls" / "judge_ds" / "SMASH_heldout" / f"{pid}.json")
        if v0:
            full_ds_a0.append(v0)
            per_cat_full[r["category"]]["A0"].append(v0)
        if vs:
            full_ds_sm.append(vs)
            per_cat_full[r["category"]]["SMASH"].append(vs)
        if v0 and vs:
            n_pair_tot += 1
            b_tot += int(vs[1] and not v0[1])
            c_tot += int(v0[1] and not vs[1])

    full_400 = {
        "n_probes_total": len(all_rows),
        "A0": {
            "n_valid": len(full_ds_a0),
            "rubric_score_pct": round(sum(x[0] for x in full_ds_a0) / len(full_ds_a0) * 100, 2),
            "pass_rate_pct": round(sum(1 for x in full_ds_a0 if x[1]) / len(full_ds_a0) * 100, 2),
        },
        "SMASH": {
            "n_valid": len(full_ds_sm),
            "rubric_score_pct": round(sum(x[0] for x in full_ds_sm) / len(full_ds_sm) * 100, 2),
            "pass_rate_pct": round(sum(1 for x in full_ds_sm if x[1]) / len(full_ds_sm) * 100, 2),
        },
        "paired": {
            "n_paired": n_pair_tot,
            "SMASH_only": b_tot,
            "A0_only": c_tot,
            "net_SMASH_minus_A0": b_tot - c_tot,
            "mcnemar_exact_p": round(mcnemar_exact(b_tot, c_tot), 8),
        },
        "per_category_SMASH": {
            cat: {
                "n_valid": len(per_cat_full[cat]["SMASH"]),
                "rubric_score_pct": round(
                    sum(x[0] for x in per_cat_full[cat]["SMASH"]) / len(per_cat_full[cat]["SMASH"]) * 100, 2
                ),
                "pass_rate_pct": round(
                    sum(1 for x in per_cat_full[cat]["SMASH"] if x[1]) / len(per_cat_full[cat]["SMASH"]) * 100, 2
                ),
            }
            for cat in CATS
        },
    }

    rep = {
        "split": "BEAM-100K conv 11-20 (held-out confirm, one frozen pass, n=200)",
        "freeze": "experiments/beam-sota/freeze.json",
        "heldout_200": ev_ho,
        "full_beam_100k_400": full_400,
        "spent_usd_total": round(ledger_spent(), 4),
        "halted_on_cap": fe.HALT.is_set(),
    }
    fe.atomic_write(REPORTS / "confirm.json", json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "smoke":
        cmd_smoke()
    elif cmd == "freeze":
        cmd_freeze()
    elif cmd == "dev":
        cmd_dev()
    elif cmd == "confirm":
        cmd_confirm()
    else:
        print(__doc__)
