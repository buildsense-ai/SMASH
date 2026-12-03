"""Cleaning-layer ablation pilot: SourceMemoryProjection (E -> M) on BEAM-100K.

Uses ONLY catsco/deepseek-flash + zai/glm-5.4 (NO GPT LLMs) and openai/text-embedding-3-small for dense retrieval.
Shells out to pinned catslog (d08346d7) Go helper (runs/cleaning-ablation/projhelper) for exact prompt rendering,
strict parsing, server_turn_omission_v1 completions, and delta_relations validation.

Usage:
  python3 -I experiments/cleaning-ablation/cleaning_ablation.py freeze
  python3 -I experiments/cleaning-ablation/cleaning_ablation.py probe
  python3 -I experiments/cleaning-ablation/cleaning_ablation.py stage1
  python3 -I experiments/cleaning-ablation/cleaning_ablation.py stage2
  python3 -I experiments/cleaning-ablation/cleaning_ablation.py report
"""
from __future__ import annotations

import ast
import collections
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORTS = HERE / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# Reuse frozen gateway, sha-cache, ledger, and spend cap from feynman_edges.py
_spec = importlib.util.spec_from_file_location("fe", HERE.parent / "feynman-edges" / "feynman_edges.py")
fe = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, sys.argv[:1]
_spec.loader.exec_module(fe)
sys.argv = _argv

RUN = ROOT / "runs" / "cleaning-ablation"
RUN.mkdir(parents=True, exist_ok=True)
fe.RUN = RUN
fe.SPEND_CAP = 3.00
fe.WORKERS = int(os.environ.get("CLEANING_WORKERS", "8"))

HELPER = RUN / "projhelper"
BEAM_PATH = RUN / "beam_100k.json"
FREEZE_PATH = HERE / "freeze.json"

CATSLOG_COMMIT = "d08346d7"
MODEL_DS = fe.MODELS["ds"]     # catsco/deepseek-flash
MODEL_GLM = fe.MODELS["glm"]   # zai/glm-5.4
EMBED_MODEL = "openai/text-embedding-3-small"
EMBED_URL = "http://127.0.0.1:3425/v1/embeddings"
EMBED_PRICE_PER_M = 0.02

PILOT_CONV_IDS = [str(i) for i in range(1, 11)]
HELDOUT_CONV_IDS = [str(i) for i in range(11, 21)]
TARGET_CATS = ("contradiction_resolution", "knowledge_update", "abstention")
HARM_CATS = ("information_extraction", "temporal_reasoning", "event_ordering", "multi_session_reasoning")
SEC_CATS = ("instruction_following", "preference_following", "summarization")

PACK_BYTES = 16384
CUT_TURNS = 8
MAX_TURN_CHARS = 8000  # keep individual evidence well under MaxSourceReadBytes

FROZEN_GOAL = (
    "Retain durable facts the user states about themselves, their project, plans, "
    "dates, preferences, constraints, decisions and later changes to any of them."
)

READER_SYSTEM = (
    "You are a helpful assistant answering a question based ONLY on the provided conversation history excerpts. "
    "Each excerpt includes its batch date and chat message IDs. "
    "If the excerpts contain contradictory statements from the user, explicitly point out both statements and ask for clarification. "
    "If the excerpts do not contain enough information to answer the question, state clearly that the conversation does not provide that information. "
    "Be concise, accurate, and grounded in the excerpts."
)

JUDGE_SYSTEM = (
    "You are an impartial evaluator grading an assistant's response against a reference answer and rubric. "
    'Return ONLY a JSON object: {"score": 0.0 or 0.5 or 1.0, "pass": true or false, "reason": "one short sentence"}. '
    "Use pass=true when score >= 0.5 (the response satisfies the core rubric criteria). "
    "For abstention questions, pass=true only if the response clearly states the information is not provided / unknown without hallucinating. "
    "For contradiction_resolution questions, pass=true only if the response surfaces BOTH contradictory statements (or clearly flags the contradiction). "
    "For knowledge_update questions, pass=true only if the response reflects the LATEST updated value rather than the superseded one."
)


# ------------------------------------------------------------------ helpers
def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def call_helper(payload: dict) -> dict:
    p = subprocess.run([str(HELPER)], input=json.dumps(payload), text=True, capture_output=True)
    if not p.stdout.strip():
        raise RuntimeError(f"projhelper empty stdout rc={p.returncode} stderr={p.stderr}")
    return json.loads(p.stdout)


def load_beam(conv_ids: list[str] | None = None) -> list[dict]:
    rows = json.loads(BEAM_PATH.read_text(encoding="utf-8"))
    if conv_ids is not None:
        want = set(conv_ids)
        rows = [r for r in rows if str(r["conversation_id"]) in want]
    rows.sort(key=lambda r: int(r["conversation_id"]))
    return rows


def extract_turns(conv: dict) -> list[dict]:
    """Pair user+assistant messages per batch into chronological turns with global msg ids and time anchor."""
    turns = []
    cid = str(conv["conversation_id"])
    t_idx = 0
    for b_idx, batch in enumerate(conv["chat"]):
        ta = next((m.get("time_anchor") for m in batch if m.get("time_anchor")), f"Batch-{b_idx+1}")
        i = 0
        while i < len(batch):
            m = batch[i]
            if m["role"] == "user" and i + 1 < len(batch) and batch[i + 1]["role"] == "assistant":
                a = batch[i + 1]
                msg_ids = [int(m["id"]), int(a["id"])]
                text = f"[Batch {b_idx+1} | Date: {ta} | ChatIDs: {msg_ids[0]},{msg_ids[1]}]\nUser: {m['content']}\nAssistant: {a['content']}"
                i += 2
            else:
                msg_ids = [int(m["id"])]
                text = f"[Batch {b_idx+1} | Date: {ta} | ChatID: {msg_ids[0]}]\n{m['role'].title()}: {m['content']}"
                i += 1
            turns.append({
                "conv_id": cid,
                "turn_idx": t_idx,
                "batch_idx": b_idx,
                "time_anchor": ta,
                "msg_ids": msg_ids,
                "text": text,
            })
            t_idx += 1
    return turns


def make_cuts(conv_id: str, turns: list[dict]) -> list[dict]:
    """Group turns into cuts of CUT_TURNS (8) without crossing BEAM batch boundaries."""
    cuts = []
    by_batch = collections.defaultdict(list)
    for t in turns:
        by_batch[t["batch_idx"]].append(t)
    c_idx = 0
    for b_idx in sorted(by_batch):
        b_turns = by_batch[b_idx]
        for start in range(0, len(b_turns), CUT_TURNS):
            chunk = b_turns[start:start + CUT_TURNS]
            evidence = []
            turn_groups = []
            for k, t in enumerate(chunk):
                txt = t["text"][:MAX_TURN_CHARS]
                ref = f"s{k+1}"
                anchor = {"conv_id": conv_id, "batch_idx": b_idx, "turn_idx": t["turn_idx"], "msg_ids": t["msg_ids"]}
                evidence.append({
                    "ref": ref,
                    "anchor": anchor,
                    "ordinal": k + 1,
                    "text": txt,
                    "coverage": "complete",
                    "source_digest": sha(txt),
                    "role": "turn_context",
                })
                turn_groups.append({"offset": t["turn_idx"], "source_refs": [ref]})
            basis = sha(f"{conv_id}:{b_idx}:{start}:" + "|".join(e["source_digest"] for e in evidence))
            req = {
                "policy": "memory_projection_v1",
                "lane": "author",
                "goal": FROZEN_GOAL,
                "source_basis": basis,
                "cut_digest": basis,
                "evidence": evidence,
            }
            if len(turn_groups) >= 2:
                req["turn_groups"] = turn_groups
                req["turn_coverage_policy"] = "server_turn_omission_v1"
            cuts.append({
                "cut_id": f"c{conv_id}_b{b_idx}_k{c_idx}",
                "conv_id": conv_id,
                "batch_idx": b_idx,
                "turn_indices": [t["turn_idx"] for t in chunk],
                "msg_ids": [mid for t in chunk for mid in t["msg_ids"]],
                "author_req": req,
            })
            c_idx += 1
    return cuts


def parse_probes(conv: dict) -> list[dict]:
    pq = ast.literal_eval(conv["probing_questions"])
    cid = str(conv["conversation_id"])
    out = []
    for cat, items in pq.items():
        for idx, it in enumerate(items):
            ref_ans = (
                it.get("ideal_answer")
                or it.get("ideal_response")
                or it.get("answer")
                or it.get("expected_compliance")
                or it.get("ideal_summary")
                or ""
            )
            out.append({
                "probe_id": f"c{cid}_{cat}_{idx}",
                "conv_id": cid,
                "category": cat,
                "question": it["question"],
                "reference": ref_ans,
                "rubric": it.get("rubric", ""),
                "source_chat_ids": it.get("source_chat_ids"),
                "raw": it,
            })
    return out


def flatten_ints(x) -> list[int]:
    if isinstance(x, int):
        return [x]
    if isinstance(x, list):
        out = []
        for item in x:
            out.extend(flatten_ints(item))
        return out
    return []


def gold_recall_hit(probe: dict, delivered_msg_ids: set[int]) -> bool | None:
    sc = probe.get("source_chat_ids")
    if sc is None:
        return None
    if isinstance(sc, dict):
        # contradiction_resolution: require BOTH sides
        s1 = set(flatten_ints(sc.get("first_statement", [])))
        s2 = set(flatten_ints(sc.get("second_statement", [])))
        if not s1 or not s2:
            return None
        return bool(s1 & delivered_msg_ids) and bool(s2 & delivered_msg_ids)
    ids = set(flatten_ints(sc))
    if not ids:
        return None
    return bool(ids & delivered_msg_ids)


# ------------------------------------------------------------------ LLM & embeddings
def spend_embed(tokens: int) -> None:
    usd = tokens * EMBED_PRICE_PER_M / 1e6
    with (RUN / "ledger.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"model": EMBED_MODEL, "usage": {"prompt_tokens": tokens}, "usd": round(usd, 6)}) + "\n")


def embed_texts(texts: list[str], cache_name: str) -> list[list[float]]:
    cpath = RUN / "embeddings" / f"{cache_name}.json"
    cpath.parent.mkdir(parents=True, exist_ok=True)
    key = sha(json.dumps(texts, ensure_ascii=False))
    if cpath.exists():
        obj = json.loads(cpath.read_text(encoding="utf-8"))
        if obj.get("key") == key:
            return obj["vecs"]
    vecs = []
    batch_size = 64
    total_tok = 0
    for i in range(0, len(texts), batch_size):
        batch = [t[:8000] if t.strip() else " " for t in texts[i:i + batch_size]]
        req = urllib.request.Request(
            EMBED_URL,
            data=json.dumps({"model": EMBED_MODEL, "input": batch}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": fe.AUTH},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read().decode("utf-8"))
        total_tok += (resp.get("usage") or {}).get("prompt_tokens", 0)
        for item in sorted(resp["data"], key=lambda x: x["index"]):
            v = item["embedding"]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            vecs.append([x / norm for x in v])
    spend_embed(total_tok)
    fe.atomic_write(cpath, json.dumps({"key": key, "vecs": vecs}))
    return vecs


def dot_scores(mat: list[list[float]], q: list[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, q)) for row in mat]


def chat_body(model: str, system: str, user: str, max_tokens: int = 8192, json_mode: bool = True) -> dict:
    b = {
        "model": model,
        "temperature": 0,
        "seed": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": fe.json_mode_system(system, user) if json_mode else system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        b["response_format"] = {"type": "json_object"}
    return b


def run_projection_cuts(cuts: list[dict], tag: str) -> dict[str, dict]:
    """Run Author -> Go parse+complete -> Verifier -> Go parse on each cut."""
    # Step 1: Author calls
    author_jobs = []
    rendered = {}
    for c in cuts:
        r = call_helper({"op": "render", "request": c["author_req"]})
        assert r["ok"], r
        rendered[c["cut_id"]] = r
        body = chat_body(MODEL_DS, r["system"], r["payload"], max_tokens=8192, json_mode=True)
        path = RUN / "calls" / "proj_author" / f"{sha(json.dumps(body, sort_keys=True))}.json"
        author_jobs.append((path, body))
        c["_author_path"] = path

    def valid_json_str(content: str):
        try:
            obj = json.loads(content)
            return None if isinstance(obj, dict) else "not_dict"
        except Exception:
            return "bad_json"

    fe.run_jobs(author_jobs, valid_json_str)

    # Step 2: Parse Author + Complete + Build Verifier jobs
    verifier_jobs = []
    results = {}
    for c in cuts:
        cid = c["cut_id"]
        rec = json.loads(c["_author_path"].read_text()) if c["_author_path"].exists() else None
        if not rec or not rec.get("valid"):
            results[cid] = {"status": "author_transport_fail", "nodes": [], "mappings": []}
            continue
        parsed = call_helper({"op": "parse", "request": c["author_req"], "raw_response": rec["content"]})
        if not parsed.get("ok"):
            results[cid] = {"status": "author_parse_fail", "error": parsed.get("error"), "nodes": [], "mappings": []}
            continue
        aresp = parsed["response"]
        if aresp["decision"] != "propose":
            results[cid] = {"status": f"author_{aresp['decision']}", "reason_code": aresp.get("reason_code", ""), "nodes": [], "mappings": []}
            continue
        comp = call_helper({"op": "complete", "request": c["author_req"], "proposal": aresp["proposal"]})
        if not comp.get("ok"):
            results[cid] = {"status": "complete_fail", "error": comp.get("error"), "nodes": [], "mappings": []}
            continue
        vreq = dict(c["author_req"])
        vreq["lane"] = "verifier"
        vreq["proposal"] = comp["proposal"]
        if comp.get("server_turn_completions"):
            vreq["server_turn_completions"] = comp["server_turn_completions"]
        vr = call_helper({"op": "render", "request": vreq})
        assert vr["ok"], vr
        vbody = chat_body(MODEL_DS, vr["system"], vr["payload"], max_tokens=4096, json_mode=True)
        vpath = RUN / "calls" / "proj_verifier" / f"{sha(json.dumps(vbody, sort_keys=True))}.json"
        c["_vreq"] = vreq
        c["_vpath"] = vpath
        c["_completed_proposal"] = comp["proposal"]
        verifier_jobs.append((vpath, vbody))

    if verifier_jobs:
        fe.run_jobs(verifier_jobs, valid_json_str)

    for c in cuts:
        cid = c["cut_id"]
        if cid in results:
            continue
        vrec = json.loads(c["_vpath"].read_text()) if c["_vpath"].exists() else None
        if not vrec or not vrec.get("valid"):
            results[cid] = {"status": "verifier_transport_fail", "nodes": [], "mappings": []}
            continue
        vparsed = call_helper({"op": "parse", "request": c["_vreq"], "raw_response": vrec["content"]})
        if not vparsed.get("ok"):
            results[cid] = {"status": "verifier_parse_fail", "error": vparsed.get("error"), "nodes": [], "mappings": []}
            continue
        vresp = vparsed["response"]
        if vresp["decision"] != "accept":
            results[cid] = {
                "status": f"verifier_{vresp['decision']}",
                "reason_code": vresp.get("reason_code", ""),
                "nodes": [],
                "mappings": [],
            }
            continue
        prop = c["_completed_proposal"]
        results[cid] = {
            "status": "accepted",
            "summary": prop.get("summary", ""),
            "nodes": prop.get("nodes", []),
            "edges": prop.get("edges", []),
            "mappings": prop.get("mappings", []),
            "conditions": prop.get("conditions", []),
            "omissions": prop.get("omissions", []),
            "evidence_map": {e["ref"]: e["anchor"] for e in c["author_req"]["evidence"]},
        }
    fe.atomic_write(RUN / f"projections_{tag}.json", json.dumps(results, indent=1, sort_keys=True))
    return results


# ------------------------------------------------------------------ BM25 + RRF retrieval & packing
TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(s: str) -> list[str]:
    return TOKEN_RE.findall(s.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.n = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(1, self.n)
        self.df = collections.Counter()
        self.tfs = []
        for d in self.docs:
            c = collections.Counter(d)
            self.tfs.append(c)
            for w in c:
                self.df[w] += 1

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = [0.0] * self.n
        for w in q:
            df = self.df.get(w, 0)
            if not df:
                continue
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for i, tf_map in enumerate(self.tfs):
                tf = tf_map.get(w, 0)
                if tf:
                    dl = len(self.docs[i])
                    out[i] += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return out


def argsort_desc(xs: list[float]) -> list[int]:
    return sorted(range(len(xs)), key=lambda i: (-xs[i], i))


def rrf_ranks(score_lists: list[list[float]], k: int = 40) -> list[float]:
    n = len(score_lists[0])
    out = [0.0] * n
    for sc in score_lists:
        order = argsort_desc(sc)
        for rank, idx in enumerate(order):
            out[idx] += 1.0 / (k + rank + 1)
    return out


def pack_a0(turns: list[dict], order: list[int]) -> tuple[str, set[int], list[int]]:
    """Chronological 16 KB pack of top ranked turns + +-1 neighbours."""
    selected = []
    seen = set()
    used = 0
    for idx in order:
        for cand in (idx, idx - 1, idx + 1):
            if 0 <= cand < len(turns) and cand not in seen:
                b = len(turns[cand]["text"].encode("utf-8")) + 2
                if used + b <= PACK_BYTES:
                    seen.add(cand)
                    selected.append(cand)
                    used += b
        if used >= PACK_BYTES - 200:
            break
    selected.sort()
    text = "\n\n".join(turns[i]["text"] for i in selected)
    mids = {mid for i in selected for mid in turns[i]["msg_ids"]}
    return text, mids, selected


def pack_a1_and_a3(
    turns: list[dict],
    a0_order: list[int],
    nodes: list[dict],
    node_order: list[int],
) -> tuple[tuple[str, set[int], list[int]], tuple[str, set[int], list[int]]]:
    """A1: selected accepted nodes (1-line label + verbatim mapped turns) + A0 backfill in 16 KB.
       A3: exact same turns as A1, raw turns only (no labels), freed bytes filled by A0 ranking."""
    a1_chunks = {}   # turn_idx -> (label_str, turn_text)
    used = 0
    for nidx in node_order[:12]:
        nd = nodes[nidx]
        lbl = f"[Note ({nd['kind']}): {nd['text']}]"
        if nd.get("conditions"):
            lbl += f" [Conditions: {'; '.join(nd['conditions'][:2])}]"
        for tidx in nd["turn_indices"]:
            if tidx in a1_chunks:
                continue
            chunk_str = f"{lbl}\n{turns[tidx]['text']}"
            b = len(chunk_str.encode("utf-8")) + 2
            if used + b <= PACK_BYTES:
                a1_chunks[tidx] = chunk_str
                used += b
    # Backfill A1 with A0 turns
    for idx in a0_order:
        if idx in a1_chunks:
            continue
        b = len(turns[idx]["text"].encode("utf-8")) + 2
        if used + b <= PACK_BYTES:
            a1_chunks[idx] = turns[idx]["text"]
            used += b
        if used >= PACK_BYTES - 200:
            break
    a1_sel = sorted(a1_chunks)
    a1_text = "\n\n".join(a1_chunks[i] for i in a1_sel)
    a1_mids = {mid for i in a1_sel for mid in turns[i]["msg_ids"]}

    # A3: start with exact turns from A1 (without labels), backfill freed bytes with A0
    a3_sel = list(a1_sel)
    a3_seen = set(a3_sel)
    a3_used = sum(len(turns[i]["text"].encode("utf-8")) + 2 for i in a3_sel)
    for idx in a0_order:
        if idx in a3_seen:
            continue
        b = len(turns[idx]["text"].encode("utf-8")) + 2
        if a3_used + b <= PACK_BYTES:
            a3_seen.add(idx)
            a3_sel.append(idx)
            a3_used += b
        if a3_used >= PACK_BYTES - 200:
            break
    a3_sel.sort()
    a3_text = "\n\n".join(turns[i]["text"] for i in a3_sel)
    a3_mids = {mid for i in a3_sel for mid in turns[i]["msg_ids"]}
    return (a1_text, a1_mids, a1_sel), (a3_text, a3_mids, a3_sel)


# ------------------------------------------------------------------ commands
def cmd_freeze():
    rows = load_beam(PILOT_CONV_IDS[:1])
    turns = extract_turns(rows[0])
    cuts = make_cuts(str(rows[0]["conversation_id"]), turns)
    r_auth = call_helper({"op": "render", "request": cuts[0]["author_req"]})
    assert r_auth["ok"], r_auth
    # Zero-leakage check: no probe question appears in FROZEN_GOAL
    probes = parse_probes(rows[0])
    for p in probes:
        assert p["question"].lower() not in FROZEN_GOAL.lower()
    freeze = {
        "catslog_commit": CATSLOG_COMMIT,
        "models": {"primary": MODEL_DS, "rejudge": MODEL_GLM, "embedding": EMBED_MODEL},
        "pilot_conv_ids": PILOT_CONV_IDS,
        "heldout_conv_ids": HELDOUT_CONV_IDS,
        "cut_turns": CUT_TURNS,
        "pack_bytes": PACK_BYTES,
        "frozen_goal": FROZEN_GOAL,
        "author_system_sha256": sha(r_auth["system"]),
        "reader_system_sha256": sha(READER_SYSTEM),
        "judge_system_sha256": sha(JUDGE_SYSTEM),
        "spend_cap_usd": fe.SPEND_CAP,
        "stage1_cap_usd": 2.10,
    }
    fe.atomic_write(FREEZE_PATH, json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    print(json.dumps(freeze, indent=2, sort_keys=True))


def write_health_report(convs: list[dict], proj_map: dict[str, dict]) -> dict:
    total_cuts = len(proj_map)
    statuses = collections.Counter(v["status"] for v in proj_map.values())
    reasons = collections.Counter(v.get("reason_code", "") for v in proj_map.values() if v.get("reason_code"))
    accepted = statuses["accepted"]
    # Check gold-chat node coverage on T U H
    th_total, th_covered = 0, 0
    for conv in convs:
        cid = str(conv["conversation_id"])
        covered_mids = set()
        for k, v in proj_map.items():
            if not k.startswith(f"c{cid}_") or v["status"] != "accepted":
                continue
            emap = v.get("evidence_map", {})
            for m in v.get("mappings", []):
                # ignore server-generated omission nodes
                anc = emap.get(m["source_ref"])
                if anc:
                    node_kind = next((n["kind"] for n in v["nodes"] if n["id"] == m["node_id"]), "")
                    if node_kind != "omission":
                        covered_mids.update(anc.get("msg_ids", []))
        for p in parse_probes(conv):
            if p["category"] in TARGET_CATS + HARM_CATS:
                hit = gold_recall_hit(p, covered_mids)
                if hit is not None:
                    th_total += 1
                    th_covered += int(hit)
    return {
        "total_cuts": total_cuts,
        "accepted_cuts": accepted,
        "accept_rate": round(accepted / max(1, total_cuts), 4),
        "statuses": dict(statuses),
        "reason_codes": dict(reasons),
        "gold_chat_node_coverage_TH": [th_covered, th_total],
        "gold_chat_node_coverage_rate": round(th_covered / max(1, th_total), 4),
        "spent_usd": round(fe.spent(), 4),
    }


def cmd_probe():
    fe.SPEND_CAP = 0.30
    convs = load_beam(["1"])
    turns = extract_turns(convs[0])
    cuts = make_cuts("1", turns)
    res = run_projection_cuts(cuts, "probe")
    rep = write_health_report(convs, res)
    fe.atomic_write(REPORTS / "probe.json", json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print(json.dumps(rep, indent=2, sort_keys=True))


def cmd_stage1():
    fe.SPEND_CAP = 2.10
    convs = load_beam(PILOT_CONV_IDS)
    all_cuts = []
    conv_turns = {}
    for conv in convs:
        cid = str(conv["conversation_id"])
        turns = extract_turns(conv)
        conv_turns[cid] = turns
        all_cuts.extend(make_cuts(cid, turns))

    proj_map = run_projection_cuts(all_cuts, "stage1")
    wh = write_health_report(convs, proj_map)
    fe.atomic_write(REPORTS / "write_health_s1.json", json.dumps(wh, indent=2, sort_keys=True) + "\n")
    print("WRITE HEALTH:", json.dumps(wh, indent=2, sort_keys=True))
    if wh["accept_rate"] < 0.70 or wh["gold_chat_node_coverage_rate"] < 0.60:
        print("WRITE-HEALTH GATE FAILED (W-a < 0.70 or W-b < 0.60) -> KILL before reader calls.")
        return

    # Build contexts for A0, A1, A3 across all 200 probes
    reader_jobs = []
    probe_meta = []
    for conv in convs:
        cid = str(conv["conversation_id"])
        turns = conv_turns[cid]
        probes = parse_probes(conv)
        turn_texts = [t["text"] for t in turns]
        bm25_t = BM25(turn_texts)
        t_vecs = embed_texts(turn_texts, f"turns_c{cid}")
        q_texts = [p["question"] for p in probes]
        q_vecs = embed_texts(q_texts, f"queries_c{cid}")

        # Collect accepted substantive nodes for this conversation
        nodes = []
        for k, v in sorted(proj_map.items()):
            if not k.startswith(f"c{cid}_") or v["status"] != "accepted":
                continue
            emap = v.get("evidence_map", {})
            by_nid = collections.defaultdict(set)
            for m in v.get("mappings", []):
                anc = emap.get(m["source_ref"])
                if anc:
                    by_nid[m["node_id"]].add(int(anc["turn_idx"]))
            for n in v["nodes"]:
                if n["kind"] == "omission":
                    continue
                tidxs = sorted(by_nid.get(n["id"], set()))
                if not tidxs:
                    continue
                nodes.append({
                    "node_id": n["id"],
                    "kind": n["kind"],
                    "text": n["text"],
                    "conditions": v.get("conditions", []),
                    "turn_indices": tidxs,
                    "search_text": n["text"] + (" " + " ".join(v.get("conditions", [])) if v.get("conditions") else ""),
                })
        bm25_n = BM25([n["search_text"] for n in nodes]) if nodes else None
        n_vecs = embed_texts([n["search_text"] for n in nodes], f"nodes_c{cid}") if nodes else None

        for qi, p in enumerate(probes):
            a0_sc = rrf_ranks([bm25_t.scores(p["question"]), dot_scores(t_vecs, q_vecs[qi])])
            a0_order = argsort_desc(a0_sc)
            a0_text, a0_mids, _ = pack_a0(turns, a0_order)

            if nodes:
                n_sc = rrf_ranks([bm25_n.scores(p["question"]), dot_scores(n_vecs, q_vecs[qi])])
                n_order = argsort_desc(n_sc)
            else:
                n_order = []
            (a1_text, a1_mids, _), (a3_text, a3_mids, _) = pack_a1_and_a3(turns, a0_order, nodes, n_order)

            for arm, ctx, mids in (("A0", a0_text, a0_mids), ("A1", a1_text, a1_mids), ("A3", a3_text, a3_mids)):
                user_msg = f"Conversation excerpts:\n{ctx}\n\nQuestion: {p['question']}"
                body = chat_body(MODEL_DS, READER_SYSTEM, user_msg, max_tokens=1024, json_mode=False)
                rpath = RUN / "calls" / "reader" / arm / f"{p['probe_id']}.json"
                reader_jobs.append((rpath, body))
                probe_meta.append({
                    "arm": arm,
                    "probe_id": p["probe_id"],
                    "conv_id": cid,
                    "category": p["category"],
                    "question": p["question"],
                    "reference": p["reference"],
                    "rubric": p["rubric"],
                    "window_recall": gold_recall_hit(p, mids),
                    "reader_path": str(rpath),
                })

    def valid_text_str(content: str):
        return None if (content or "").strip() else "empty_text"

    fe.run_jobs(reader_jobs, valid_text_str)

    # Judge all 600 responses with primary judge (catsco/deepseek-flash) + 20% re-judge with zai/glm-5.4
    judge_jobs = []
    rejudge_jobs = []
    for idx, pm in enumerate(probe_meta):
        rrec = json.loads(Path(pm["reader_path"]).read_text())
        ans = rrec["content"]
        j_user = (
            f"Category: {pm['category']}\n"
            f"Question: {pm['question']}\n"
            f"Reference answer: {pm['reference']}\n"
            f"Rubric: {json.dumps(pm['rubric'], ensure_ascii=False)}\n"
            f"Assistant response: {ans}"
        )
        jbody = chat_body(MODEL_DS, JUDGE_SYSTEM, j_user, max_tokens=512, json_mode=True)
        jpath = RUN / "calls" / "judge_ds" / pm["arm"] / f"{pm['probe_id']}.json"
        pm["judge_ds_path"] = str(jpath)
        judge_jobs.append((jpath, jbody))

        # 20% deterministic stratified re-judge (conv 1 and 2 = 40 probes × 3 arms = 120 calls)
        if pm["conv_id"] in ("1", "2"):
            gbody = chat_body(MODEL_GLM, JUDGE_SYSTEM, j_user, max_tokens=512, json_mode=True)
            gpath = RUN / "calls" / "judge_glm" / pm["arm"] / f"{pm['probe_id']}.json"
            pm["judge_glm_path"] = str(gpath)
            rejudge_jobs.append((gpath, gbody))

    def valid_judge_str(content: str):
        try:
            o = json.loads(content)
            return None if (isinstance(o, dict) and "pass" in o) else "missing_pass"
        except Exception:
            return "bad_json"

    fe.run_jobs(judge_jobs, valid_judge_str)
    fe.run_jobs(rejudge_jobs, valid_judge_str)

    # Summarize Stage 1
    def load_pass(path_str: str) -> bool | None:
        rec = json.loads(Path(path_str).read_text())
        if not rec.get("valid") or not (rec.get("content") or "").strip():
            return None
        try:
            o = json.loads(rec["content"])
            return bool(o.get("pass"))
        except Exception:
            return None

    by_arm_cat = collections.defaultdict(lambda: collections.Counter())
    win_rec = collections.defaultdict(lambda: collections.Counter())
    per_probe = collections.defaultdict(dict)
    glm_per_probe = collections.defaultdict(dict)
    invalid_judges = collections.Counter()
    for pm in probe_meta:
        ok = load_pass(pm["judge_ds_path"])
        cat = pm["category"]
        grp = "T" if cat in TARGET_CATS else ("H" if cat in HARM_CATS else "S")
        if ok is None:
            invalid_judges[f"ds|{pm['arm']}"] += 1
        else:
            by_arm_cat[(pm["arm"], grp)]["pass" if ok else "fail"] += 1
            by_arm_cat[(pm["arm"], cat)]["pass" if ok else "fail"] += 1
            per_probe[pm["probe_id"]][pm["arm"]] = (ok, grp, cat)
        if pm["window_recall"] is not None:
            win_rec[(pm["arm"], grp)]["hit" if pm["window_recall"] else "miss"] += 1
        if "judge_glm_path" in pm:
            gok = load_pass(pm["judge_glm_path"])
            if gok is None:
                invalid_judges[f"glm|{pm['arm']}"] += 1
            else:
                glm_per_probe[pm["probe_id"]][pm["arm"]] = (gok, grp, cat)

    def paired_diff(table, arm_a, arm_b, grp):
        a_only = sum(1 for v in table.values() if arm_a in v and arm_b in v and v[arm_a][1] == grp and v[arm_a][0] and not v[arm_b][0])
        b_only = sum(1 for v in table.values() if arm_a in v and arm_b in v and v[arm_a][1] == grp and not v[arm_a][0] and v[arm_b][0])
        return {"a_only": a_only, "b_only": b_only, "net": a_only - b_only}

    summary = {
        "write_health": wh,
        "invalid_judges": dict(invalid_judges),
        "group_scores": {f"{a}|{g}": dict(by_arm_cat[(a, g)]) for a in ("A0", "A1", "A3") for g in ("T", "H", "S")},
        "window_recall": {f"{a}|{g}": dict(win_rec[(a, g)]) for a in ("A0", "A1", "A3") for g in ("T", "H", "S")},
        "paired_ds": {
            "A1_vs_A0_T": paired_diff(per_probe, "A1", "A0", "T"),
            "A1_vs_A0_H": paired_diff(per_probe, "A1", "A0", "H"),
            "A1_vs_A3_T": paired_diff(per_probe, "A1", "A3", "T"),
            "A3_vs_A0_T": paired_diff(per_probe, "A3", "A0", "T"),
        },
        "paired_glm_20pct": {
            "A1_vs_A0_T": paired_diff(glm_per_probe, "A1", "A0", "T"),
            "A1_vs_A0_H": paired_diff(glm_per_probe, "A1", "A0", "H"),
        },
        "per_category": {
            cat: {a: by_arm_cat[(a, cat)]["pass"] for a in ("A0", "A1", "A3")}
            for cat in TARGET_CATS + HARM_CATS + SEC_CATS
        },
        "spent_usd_total": round(fe.spent(), 4),
    }
    fe.atomic_write(REPORTS / "stage1.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


# ------------------------------------------------------------------ Stage 2: A2 = A1 + Result-Synthesis Delta relations
DELTA_HELPER = RUN / "deltahelper"   # built from the same archived d08346d7 tree (cmd/deltahelper); projhelper unchanged
DELTA_SCOPE = "cross-session consistency of the user's stated facts"
DELTA_K = 4
# Production goal suffix appended by service.buildDeltaAuthorRequest (no gaps in this harness)
DELTA_GOAL = (
    FROZEN_GOAL
    + " 仅就已归集成员提出新增语义层；collection manifest 只证明成员身份与覆盖，不得当作结论。sN 引用 base cut 成员；gap 不证明缺失文本无事实。保留 base cut 成员的条件/省略边界，scope 限定为 "
    + DELTA_SCOPE
    + "。"
)
COLLECTION_PREFIX = "COLLECTION MANIFEST metadata; membership index only, never a conclusion and never a citable fact. "
STAGE2_PRIOR_SPENT = 2.068
STAGE2_PREREG_CAP = 3.00            # prereg hard cap (total)
STAGE2_TASK_CAP = STAGE2_PRIOR_SPENT + 1.20   # task cap: <= $1.20 incremental
STAGE2_EVAL_RESERVE = 0.25          # reserved for A2 reader + judge + GLM re-judge


def call_delta_helper(payload: dict) -> dict:
    p = subprocess.run([str(DELTA_HELPER)], input=json.dumps(payload), text=True, capture_output=True)
    if not p.stdout.strip():
        raise RuntimeError(f"deltahelper empty stdout rc={p.returncode} stderr={p.stderr}")
    return json.loads(p.stdout)


def member_anchor(a: dict) -> dict:
    """Harness mapping of a BEAM turn to a catslog session_query anchor (no source tape exists for BEAM)."""
    return {"kind": "session_query", "id": f"beam-c{a['conv_id']}-t{a['turn_idx']}", "stream_id": f"beam-c{a['conv_id']}",
            "session_id": f"beam-c{a['conv_id']}-b{a['batch_idx']}", "byte_offset": a["turn_idx"]}


def build_members(proj_map: dict, cid: str) -> list[dict]:
    """Accepted Stage-1 cuts of one conversation as member projection documents, chronological."""
    keys = [k for k, v in proj_map.items() if k.startswith(f"c{cid}_") and v["status"] == "accepted"]
    keys.sort(key=lambda k: int(k.rsplit("_k", 1)[1]))
    out = []
    for k in keys:
        v = proj_map[k]
        doc = {
            "schema_version": 1, "goal": FROZEN_GOAL, "summary": v["summary"], "nodes": v["nodes"], "edges": v.get("edges", []),
            "mappings": [{"node_id": m["node_id"], "source_ref": m["source_ref"], "source_anchor": member_anchor(m["source_anchor"]),
                          "source_digest": m["source_digest"]} for m in v["mappings"]],
            "omissions": v.get("omissions", []), "conditions": v.get("conditions", []),
            "provenance": "derived", "model_steps": "unknown", "causality": "unknown",
            "overall_coverage": "complete", "gap_acknowledgement": "",
        }
        rev = sha(json.dumps(doc, sort_keys=True, ensure_ascii=False))
        d = call_delta_helper({"op": "disclose", "revision": rev, "document": doc})
        assert d["ok"], (k, d)
        node_text = " ".join(n["text"] for n in v["nodes"] if n["kind"] != "omission")
        out.append({"cut_id": k, "doc": doc, "revision": rev, "leaf_ref": sha(f"beam-member:{cid}:{rev}"),
                    "disclosure": d["text"], "node_text": node_text})
    return out


def build_delta_requests(cid: str, members: list[dict]) -> list[dict]:
    """For each member P_new with >=1 earlier member: base cut = {P_new} U top-K earlier members (BM25 over node text)."""
    out = []
    for i in range(1, len(members)):
        earlier = members[:i]
        bm = BM25([m["node_text"] for m in earlier])
        sc = bm.scores(members[i]["node_text"])
        top = sorted(argsort_desc(sc)[:DELTA_K])
        base = [earlier[j] for j in top] + [members[i]]
        leaves = [{"leaf_kind": "result_page", "leaf_ref": m["leaf_ref"], "leaf_revision": m["revision"], "leaf_goal_key": sha(FROZEN_GOAL)}
                  for m in base]
        basis = sha(f"beam-delta:{cid}:" + "|".join(m["revision"] for m in base))
        agg = {"contract": "result_synthesis_delta/v1", "disclosure": "synthesis-child/v3", "source_basis": basis, "version": 1,
               "leaves": leaves, "gaps": [], "collection_ref": sha(f"beam-collection:{cid}"),
               "collection_revision": sha(f"beam-collection:{cid}:{i}"), "delta_scope": DELTA_SCOPE}
        dg = call_delta_helper({"op": "digest", "aggregate": agg})
        assert dg["ok"], dg
        evidence = []
        for s, m in enumerate(base, 1):
            evidence.append({"ref": f"s{s}", "anchor": {"kind": "derived_memory_projection", "ref": m["leaf_ref"], "revision": m["revision"]},
                             "ordinal": 0, "text": m["disclosure"], "coverage": "complete", "source_digest": sha(m["disclosure"]),
                             "role": "derived_memory_projection"})
        evidence.append({"ref": "collection", "anchor": {"kind": "collection_manifest", "ref": agg["collection_ref"], "revision": agg["collection_revision"]},
                         "ordinal": 0, "text": COLLECTION_PREFIX + dg["manifest"], "coverage": "metadata", "source_digest": sha(dg["manifest"]),
                         "role": "collection_manifest"})
        req = {"policy": "memory_projection_v1", "lane": "author", "goal": DELTA_GOAL, "source_basis": basis,
               "cut_digest": dg["digest"], "evidence": evidence}
        out.append({"delta_id": f"d_{members[i]['cut_id']}", "conv_id": cid, "base": base, "agg": agg, "author_req": req})
    return out


def run_deltas(deltas: list[dict]) -> dict[str, dict]:
    """Author -> strict parse (delta wire) -> server steps -> delta-validate -> Verifier -> parse. Accepted deltas only count."""
    def vjson(c):
        try:
            return None if isinstance(json.loads(c), dict) else "not_dict"
        except Exception:
            return "bad_json"

    jobs = []
    for d in deltas:
        r = call_helper({"op": "render", "request": d["author_req"], "delta_contract": True})
        assert r["ok"], r
        body = chat_body(MODEL_DS, r["system"], r["payload"], max_tokens=8192, json_mode=True)
        d["_apath"] = RUN / "calls" / "delta_author" / f"{sha(json.dumps(body, sort_keys=True))}.json"
        d["_author_system_sha"] = sha(r["system"])
        jobs.append((d["_apath"], body))
    fe.run_jobs(jobs, vjson)

    res, vjobs = {}, []
    for d in deltas:
        did = d["delta_id"]
        rec = json.loads(d["_apath"].read_text()) if d["_apath"].exists() else None
        if not rec or not rec.get("valid"):
            res[did] = {"status": "author_transport_fail"}
            continue
        parsed = call_helper({"op": "parse", "request": d["author_req"], "raw_response": rec["content"], "delta_contract": True})
        if not parsed.get("ok"):
            res[did] = {"status": "author_parse_fail", "error": parsed.get("error")}
            continue
        a = parsed["response"]
        if a["decision"] != "propose":
            res[did] = {"status": f"author_{a['decision']}", "reason_code": a.get("reason_code", "")}
            continue
        prop = a["proposal"]
        # server: inherit cited member qualifiers (store.SourceResultSynthesisInheritedQualifiers order)
        conds, oms = list(prop.get("conditions") or []), list(prop.get("omissions") or [])
        if len(conds) > 16 or len(oms) > 32:
            res[did] = {"status": "author_qualifier_count"}
            continue
        ic, io_ = [], []
        for m in d["base"]:
            for n in m["doc"]["nodes"]:
                if n["kind"] == "condition" and n["text"] not in ic:
                    ic.append(n["text"])
                if n["kind"] == "omission" and n["text"] not in io_:
                    io_.append(n["text"])
            for c in m["doc"]["conditions"]:
                if c not in ic:
                    ic.append(c)
            for o in m["doc"]["omissions"]:
                if o not in io_:
                    io_.append(o)
        conds += [c for c in ic if c not in conds]
        oms += [o for o in io_ if o not in oms]
        prop["conditions"], prop["omissions"] = conds, oms
        # server: bind sN -> leaf ref, recompute relation ids (service.bindDeltaRelationMembers)
        rels = []
        bad = False
        for rel in prop.get("delta_relations") or []:
            rel = json.loads(json.dumps(rel))
            for ep in (rel["from"], rel["to"]):
                if ep["kind"] == "existing":
                    idx = int(ep["member_ref"][1:]) if ep["member_ref"][1:].isdigit() else 0
                    if not (1 <= idx <= len(d["base"])):
                        bad = True
                        break
                    ep["member_ref"] = d["base"][idx - 1]["leaf_ref"]
            rel["relation_id"] = ""
            rid = call_delta_helper({"op": "relid", "relation": rel})
            rel["relation_id"] = rid["relation_id"]
            rels.append(rel)
        if bad:
            res[did] = {"status": "delta_relation_endpoint"}
            continue
        prop["delta_relations"] = rels
        agg = dict(d["agg"], delta_relations=rels)
        dg = call_delta_helper({"op": "digest", "aggregate": agg})
        agg_full = json.loads(dg["manifest"])
        member_docs = {m["leaf_ref"]: m["doc"] for m in d["base"]}
        dv = call_helper({"op": "delta-validate", "aggregate": agg_full, "member_docs": member_docs, "new_nodes": prop["nodes"]})
        if not dv.get("ok"):
            res[did] = {"status": "delta_relation_unproved", "error": dv.get("error"), "n_relations": len(rels)}
            continue
        if not prop.get("mappings") or len(prop["mappings"]) > 128:
            res[did] = {"status": "mapping_expansion_invalid"}
            continue
        vreq = dict(d["author_req"], lane="verifier", proposal=prop, cut_digest=dg["digest"])
        vr = call_helper({"op": "render", "request": vreq, "delta_contract": True})
        assert vr["ok"], vr
        if len(vr["payload"].encode("utf-8")) > 128 << 10:
            res[did] = {"status": "verifier_input_budget"}
            continue
        vbody = chat_body(MODEL_DS, vr["system"], vr["payload"], max_tokens=4096, json_mode=True)
        d["_vpath"] = RUN / "calls" / "delta_verifier" / f"{sha(json.dumps(vbody, sort_keys=True))}.json"
        d["_vreq"], d["_prop"] = vreq, prop
        d["_verifier_system_sha"] = sha(vr["system"])
        vjobs.append((d["_vpath"], vbody))
    if vjobs:
        fe.run_jobs(vjobs, vjson)
    for d in deltas:
        did = d["delta_id"]
        if did in res:
            continue
        vrec = json.loads(d["_vpath"].read_text()) if d["_vpath"].exists() else None
        if not vrec or not vrec.get("valid"):
            res[did] = {"status": "verifier_transport_fail"}
            continue
        vp = call_helper({"op": "parse", "request": d["_vreq"], "raw_response": vrec["content"], "delta_contract": True})
        if not vp.get("ok"):
            res[did] = {"status": "verifier_parse_fail", "error": vp.get("error")}
            continue
        v = vp["response"]
        if v["decision"] != "accept":
            res[did] = {"status": f"verifier_{v['decision']}", "reason_code": v.get("reason_code", ""),
                        "n_relations": len(d["_prop"]["delta_relations"])}
            continue
        p = d["_prop"]
        res[did] = {"status": "accepted", "nodes": p["nodes"], "delta_relations": p["delta_relations"], "summary": p.get("summary", ""),
                    "leaf_to_cut": {m["leaf_ref"]: m["cut_id"] for m in d["base"]}}
    for d in deltas:
        res.setdefault(d["delta_id"], {"status": "not_run"})
        res[d["delta_id"]]["conv_id"] = d["conv_id"]
        res[d["delta_id"]]["base_cut"] = [m["cut_id"] for m in d["base"]]
    return res


def conflict_partners(delta_res: dict) -> dict[tuple, list]:
    """(cut_id, node_id) -> [(partner_cut_id, partner_node_id, kind)] from verified contradicts/qualifies relations.
    Existing-existing relations pair directly; existing endpoints sharing one new delta claim are partners of each other."""
    partners = collections.defaultdict(list)
    for v in delta_res.values():
        if v["status"] != "accepted":
            continue
        l2c = v["leaf_to_cut"]
        via_new = collections.defaultdict(list)
        for r in v["delta_relations"]:
            if r["kind"] not in ("contradicts", "qualifies"):
                continue
            f, t = r["from"], r["to"]
            if f["kind"] == "existing" and t["kind"] == "existing":
                a, b = (l2c[f["member_ref"]], f["node_id"]), (l2c[t["member_ref"]], t["node_id"])
                partners[a].append((*b, r["kind"]))
                partners[b].append((*a, r["kind"]))
            else:
                ex, nw = (f, t) if f["kind"] == "existing" else (t, f)
                via_new[nw["node_id"]].append(((l2c[ex["member_ref"]], ex["node_id"]), r["kind"]))
        for eps in via_new.values():
            for i, (a, ka) in enumerate(eps):
                for j, (b, kb) in enumerate(eps):
                    if i != j and a != b:
                        kind = "contradicts" if "contradicts" in (ka, kb) else "qualifies"
                        partners[a].append((*b, kind))
    return {k: sorted(set(v)) for k, v in partners.items()}


def pack_a2(turns, a0_order, nodes, node_order, partners, node_index):
    """A1 construction, then partner label + verbatim source turn for selected nodes with verified contradicts/qualifies
    relations (annotated only, no winner), then A0 backfill. All bytes inside PACK_BYTES."""
    chunks, used = {}, 0
    selected = []
    for nidx in node_order[:12]:
        nd = nodes[nidx]
        lbl = f"[Note ({nd['kind']}): {nd['text']}]"
        if nd.get("conditions"):
            lbl += f" [Conditions: {'; '.join(nd['conditions'][:2])}]"
        for tidx in nd["turn_indices"]:
            if tidx in chunks:
                continue
            s = f"{lbl}\n{turns[tidx]['text']}"
            b = len(s.encode("utf-8")) + 2
            if used + b <= PACK_BYTES:
                chunks[tidx] = s
                used += b
        selected.append(nd)
    n_partner = 0
    for nd in selected:
        for pc, pn, kind in partners.get((nd["cut_id"], nd["node_id"]), []):
            pidx = node_index.get((pc, pn))
            if pidx is None:
                continue
            pnode = nodes[pidx]
            for ptidx in pnode["turn_indices"]:
                t = turns[ptidx]
                rel = "conflicts with" if kind == "contradicts" else "qualifies / is qualified by"
                src = turns[nd["turn_indices"][0]]
                ann = (f"[Related note ({pnode['kind']}): {pnode['text']}] [{rel} chat {','.join(map(str, src['msg_ids']))} "
                       f"dated {src['time_anchor']}]")
                if ptidx in chunks:
                    s = f"{ann}\n{chunks[ptidx]}"
                    b = len(s.encode("utf-8")) - len(chunks[ptidx].encode("utf-8"))
                else:
                    s = f"{ann}\n{t['text']}"
                    b = len(s.encode("utf-8")) + 2
                if ann in chunks.get(ptidx, ""):
                    continue
                if used + b <= PACK_BYTES:
                    chunks[ptidx] = s
                    used += b
                    n_partner += 1
    for idx in a0_order:
        if idx in chunks:
            continue
        b = len(turns[idx]["text"].encode("utf-8")) + 2
        if used + b <= PACK_BYTES:
            chunks[idx] = turns[idx]["text"]
            used += b
        if used >= PACK_BYTES - 200:
            break
    sel = sorted(chunks)
    text = "\n\n".join(chunks[i] for i in sel)
    return text, {mid for i in sel for mid in turns[i]["msg_ids"]}, n_partner


def conv_nodes(proj_map: dict, cid: str) -> list[dict]:
    """Identical node list/order to cmd_stage1 (A1), plus cut_id."""
    nodes = []
    for k, v in sorted(proj_map.items()):
        if not k.startswith(f"c{cid}_") or v["status"] != "accepted":
            continue
        emap = v.get("evidence_map", {})
        by_nid = collections.defaultdict(set)
        for m in v.get("mappings", []):
            anc = emap.get(m["source_ref"])
            if anc:
                by_nid[m["node_id"]].add(int(anc["turn_idx"]))
        for n in v["nodes"]:
            if n["kind"] == "omission":
                continue
            tidxs = sorted(by_nid.get(n["id"], set()))
            if not tidxs:
                continue
            nodes.append({"node_id": n["id"], "cut_id": k, "kind": n["kind"], "text": n["text"], "conditions": v.get("conditions", []),
                          "turn_indices": tidxs,
                          "search_text": n["text"] + (" " + " ".join(v.get("conditions", [])) if v.get("conditions") else "")})
    return nodes


def cmd_stage2():
    if (REPORTS / "stage2.json").exists() and os.environ.get("STAGE2_FORCE") != "1":
        # a re-run would see $0 cached conv-1 cost and widen the run to all convs (new paid calls)
        raise SystemExit("reports/stage2.json exists; refusing to re-run stage2 (set STAGE2_FORCE=1 to override)")
    proj_map = json.loads((RUN / "projections_stage1.json").read_text(encoding="utf-8"))
    convs = load_beam(PILOT_CONV_IDS)
    deviations = []
    members = {str(c["conversation_id"]): build_members(proj_map, str(c["conversation_id"])) for c in convs}
    deltas = {cid: build_delta_requests(cid, ms) for cid, ms in members.items()}
    n_total = sum(len(v) for v in deltas.values())
    print(f"deltas: {n_total} ({ {k: len(v) for k, v in deltas.items()} })", flush=True)

    # Price probe: conv 1 deltas first, under the prereg cap
    fe.SPEND_CAP = STAGE2_PREREG_CAP - STAGE2_EVAL_RESERVE
    s0 = fe.spent()
    delta_res = run_deltas(deltas["1"])
    c1 = fe.spent() - s0
    projected_write = (c1 / max(1, len(deltas["1"]))) * n_total
    projected_total = projected_write + STAGE2_EVAL_RESERVE
    run_convs = list(PILOT_CONV_IDS)
    probe = {"conv1_deltas": len(deltas["1"]), "conv1_usd": round(c1, 4), "projected_write_usd": round(projected_write, 4),
             "projected_total_usd": round(projected_total, 4)}
    if projected_total <= STAGE2_PREREG_CAP - STAGE2_PRIOR_SPENT:
        write_cap = STAGE2_PREREG_CAP - STAGE2_EVAL_RESERVE
        eval_cap = STAGE2_PREREG_CAP
    else:
        write_cap = STAGE2_TASK_CAP - STAGE2_EVAL_RESERVE
        eval_cap = STAGE2_TASK_CAP
        deviations.append(f"projected stage-2 total ${projected_total:.3f} > prereg remainder ${STAGE2_PREREG_CAP - STAGE2_PRIOR_SPENT:.3f}; "
                          f"ran under task cap (absolute ${STAGE2_TASK_CAP:.3f})")
        if projected_total > 1.20:
            budget = 1.20 - STAGE2_EVAL_RESERVE - c1
            per = c1 / max(1, len(deltas["1"]))
            run_convs, acc = ["1"], 0.0
            for cid in PILOT_CONV_IDS[1:]:
                if acc + per * len(deltas[cid]) <= budget:
                    run_convs.append(cid)
                    acc += per * len(deltas[cid])
            deviations.append(f"projected > $1.20: A2 restricted to convs {run_convs}")
    fe.SPEND_CAP = write_cap
    rest = [d for cid in run_convs if cid != "1" for d in deltas[cid]]
    delta_res.update(run_deltas(rest))
    write_usd = fe.spent() - s0
    fe.atomic_write(RUN / "deltas_stage2.json", json.dumps(delta_res, indent=1, sort_keys=True))
    if fe.HALT.is_set():
        deviations.append("spend cap reached during delta writes; some deltas not run")
        fe.HALT.clear()

    partners = conflict_partners(delta_res)
    dstat = collections.Counter(v["status"] for v in delta_res.values() if v["conv_id"] in run_convs)
    rel_counts = collections.Counter(r["kind"] for v in delta_res.values() if v["status"] == "accepted" for r in v["delta_relations"])
    reasons = collections.Counter(v.get("reason_code", "") for v in delta_res.values() if v.get("reason_code"))

    # Build A0/A1/A2 packs (A0/A1 identical to Stage 1; their reader/judge calls are cached)
    fe.SPEND_CAP = eval_cap
    reader_jobs, meta = [], []
    n_diff = 0
    for conv in convs:
        cid = str(conv["conversation_id"])
        if cid not in run_convs:
            continue
        turns = extract_turns(conv)
        probes = parse_probes(conv)
        tt = [t["text"] for t in turns]
        bm_t = BM25(tt)
        t_vecs = embed_texts(tt, f"turns_c{cid}")
        q_vecs = embed_texts([p["question"] for p in probes], f"queries_c{cid}")
        nodes = conv_nodes(proj_map, cid)
        node_index = {(n["cut_id"], n["node_id"]): i for i, n in enumerate(nodes)}
        bm_n = BM25([n["search_text"] for n in nodes]) if nodes else None
        n_vecs = embed_texts([n["search_text"] for n in nodes], f"nodes_c{cid}") if nodes else None
        for qi, p in enumerate(probes):
            a0_order = argsort_desc(rrf_ranks([bm_t.scores(p["question"]), dot_scores(t_vecs, q_vecs[qi])]))
            a0_text, a0_mids, _ = pack_a0(turns, a0_order)
            n_order = argsort_desc(rrf_ranks([bm_n.scores(p["question"]), dot_scores(n_vecs, q_vecs[qi])])) if nodes else []
            (a1_text, a1_mids, _), _ = pack_a1_and_a3(turns, a0_order, nodes, n_order)
            a2_text, a2_mids, n_partner = pack_a2(turns, a0_order, nodes, n_order, partners, node_index)
            assert len(a2_text.encode("utf-8")) <= PACK_BYTES
            same = a2_text == a1_text
            n_diff += int(not same)
            for arm, ctx, mids in (("A0", a0_text, a0_mids), ("A1", a1_text, a1_mids), ("A2", a2_text, a2_mids)):
                rpath = RUN / "calls" / "reader" / arm / f"{p['probe_id']}.json"
                if arm == "A2":
                    if same:
                        rpath = RUN / "calls" / "reader" / "A1" / f"{p['probe_id']}.json"   # identical pack -> identical request
                    else:
                        user_msg = f"Conversation excerpts:\n{ctx}\n\nQuestion: {p['question']}"
                        reader_jobs.append((rpath, chat_body(MODEL_DS, READER_SYSTEM, user_msg, max_tokens=1024, json_mode=False)))
                meta.append({"arm": arm, "probe_id": p["probe_id"], "conv_id": cid, "category": p["category"], "question": p["question"],
                             "reference": p["reference"], "rubric": p["rubric"], "window_recall": gold_recall_hit(p, mids),
                             "reader_path": str(rpath), "a2_same_as_a1": same, "n_partner": n_partner if arm == "A2" else None})
    fe.run_jobs(reader_jobs, lambda c: None if (c or "").strip() else "empty_text")

    def vj(c):
        try:
            o = json.loads(c)
            return None if (isinstance(o, dict) and "pass" in o) else "missing_pass"
        except Exception:
            return "bad_json"

    jobs, gjobs = [], []
    for pm in meta:
        jarm = "A1" if (pm["arm"] == "A2" and pm["a2_same_as_a1"]) else pm["arm"]
        pm["judge_ds_path"] = str(RUN / "calls" / "judge_ds" / jarm / f"{pm['probe_id']}.json")
        if pm["conv_id"] in ("1", "2"):
            pm["judge_glm_path"] = str(RUN / "calls" / "judge_glm" / jarm / f"{pm['probe_id']}.json")
        if pm["arm"] != "A2" or pm["a2_same_as_a1"]:
            continue
        rrec = json.loads(Path(pm["reader_path"]).read_text()) if Path(pm["reader_path"]).exists() else {}
        j_user = (f"Category: {pm['category']}\nQuestion: {pm['question']}\nReference answer: {pm['reference']}\n"
                  f"Rubric: {json.dumps(pm['rubric'], ensure_ascii=False)}\nAssistant response: {rrec.get('content', '')}")
        jobs.append((Path(pm["judge_ds_path"]), chat_body(MODEL_DS, JUDGE_SYSTEM, j_user, max_tokens=512, json_mode=True)))
        if "judge_glm_path" in pm:
            gjobs.append((Path(pm["judge_glm_path"]), chat_body(MODEL_GLM, JUDGE_SYSTEM, j_user, max_tokens=512, json_mode=True)))
    fe.run_jobs(jobs, vj)
    fe.run_jobs(gjobs, vj)

    def load_pass(path_str):
        p = Path(path_str)
        if not p.exists():
            return None
        rec = json.loads(p.read_text())
        if not rec.get("valid") or not (rec.get("content") or "").strip():
            return None
        try:
            return bool(json.loads(rec["content"]).get("pass"))
        except Exception:
            return None

    grp_of = lambda c: "T" if c in TARGET_CATS else ("H" if c in HARM_CATS else "S")
    per, glm = collections.defaultdict(dict), collections.defaultdict(dict)
    scores = collections.defaultdict(collections.Counter)
    win = collections.defaultdict(collections.Counter)
    invalid = collections.Counter()
    for pm in meta:
        g = grp_of(pm["category"])
        ok = load_pass(pm["judge_ds_path"])
        if ok is None:
            invalid[f"ds|{pm['arm']}"] += 1
        else:
            per[pm["probe_id"]][pm["arm"]] = (ok, g, pm["category"])
            scores[(pm["arm"], g)]["pass" if ok else "fail"] += 1
        if pm["window_recall"] is not None:
            win[(pm["arm"], g)]["hit" if pm["window_recall"] else "miss"] += 1
        if "judge_glm_path" in pm:
            gk = load_pass(pm["judge_glm_path"])
            if gk is None:
                invalid[f"glm|{pm['arm']}"] += 1
            else:
                glm[pm["probe_id"]][pm["arm"]] = (gk, g, pm["category"])

    def paired(table, a, b, grp):
        rows = [v for v in table.values() if a in v and b in v and v[a][1] == grp]
        ao = sum(1 for v in rows if v[a][0] and not v[b][0])
        bo = sum(1 for v in rows if v[b][0] and not v[a][0])
        return {"n": len(rows), "a_only": ao, "b_only": bo, "net": ao - bo}

    pairs = {f"{a}_vs_{b}_{g}": paired(per, a, b, g) for a, b in (("A2", "A1"), ("A2", "A0"), ("A1", "A0")) for g in ("T", "H", "S")}
    gpairs = {f"{a}_vs_{b}_{g}": paired(glm, a, b, g) for a, b in (("A2", "A1"), ("A2", "A0"), ("A1", "A0")) for g in ("T", "H")}
    wr = {f"{a}|{g}": dict(win[(a, g)]) for a in ("A0", "A1", "A2") for g in ("T", "H", "S")}
    a2_diff_cr = sum(1 for pm in meta if pm["arm"] == "A2" and not pm["a2_same_as_a1"] and pm["category"] == "contradiction_resolution")

    # Final GO/KILL (prereg)
    def arm_ok(arm):
        t = pairs[f"{arm}_vs_A0_T"]
        h = pairs[f"{arm}_vs_A0_H"]
        ratio_ok = t["a_only"] >= 2 * max(1, t["b_only"])
        hit = lambda a: win[(a, "T")]["hit"]
        g = gpairs[f"{arm}_vs_A0_T"]["net"]
        return {"T_net": t["net"], "H_net": h["net"], "T_ratio_ok": ratio_ok, "window_recall_T_delta": hit(arm) - hit("A0"),
                "glm_T_net": g,
                "go": t["net"] >= 5 and ratio_ok and h["net"] >= -2 and hit(arm) - hit("A0") > 0 and g > 0}
    g1, g2 = arm_ok("A1"), arm_ok("A2")
    if g1["go"] or g2["go"]:
        verdict = "GO"
    elif (g1["T_net"] <= 2 and g2["T_net"] <= 2) or g1["H_net"] <= -5 or g2["H_net"] <= -5:
        verdict = "KILL"
    else:
        verdict = "INCONCLUSIVE"
    summary = {
        "stage": "stage2 (A2 = A1 + verified Result-Synthesis Delta contradicts/qualifies partner expansion, annotated only)",
        "run_convs": run_convs,
        "delta_design": {"K": DELTA_K, "delta_scope": DELTA_SCOPE, "base_cut": "{P_new} U top-K earlier accepted members by BM25 over member node text",
                         "disclosure": "synthesis-child/v3 via deltahelper (catslog d08346d7 store functions)",
                         "not_replicated": ["original-page source_bindings/proofs (no source tape)", "privacy redaction of proposal text"]},
        "price_probe": probe,
        "delta_write_health": {"total": sum(dstat.values()), "statuses": dict(dstat), "reason_codes": dict(reasons),
                               "accepted": dstat["accepted"], "relation_kinds_accepted": dict(rel_counts),
                               "nodes_with_partners": len(partners), "write_usd": round(write_usd, 4)},
        "a2_packs_differing_from_a1": n_diff,
        "a2_differing_contradiction_resolution_probes": a2_diff_cr,
        "group_scores": {f"{a}|{g}": dict(scores[(a, g)]) for a in ("A0", "A1", "A2") for g in ("T", "H", "S")},
        "per_category": {c: {a: sum(1 for v in per.values() if a in v and v[a][2] == c and v[a][0]) for a in ("A0", "A1", "A2")}
                         for c in TARGET_CATS + HARM_CATS + SEC_CATS},
        "paired_ds": pairs,
        "paired_glm_20pct": gpairs,
        "window_recall": wr,
        "invalid_judges": dict(invalid),
        "gate": {"A1": g1, "A2": g2, "verdict": verdict,
                 "rule": "GO: best of A1/A2 vs A0 T net>=+5 (>=2:1), H net>=-2, window-recall agrees on T, GLM sign agrees; "
                         "KILL: both T net<=+2 or H net<=-5"},
        "deviations": deviations,
        "stage2_spent_usd": round(fe.spent() - STAGE2_PRIOR_SPENT, 4),
        "spent_usd_total": round(fe.spent(), 4),
    }
    fe.atomic_write(REPORTS / "stage2.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


def cmd_stage2_diag():
    """$0: Author-proposed relation kinds (before Verifier) and finish reasons, merged into reports/stage2.json."""
    kinds, dec, fin = collections.Counter(), collections.Counter(), collections.Counter()
    for f in sorted((RUN / "calls" / "delta_author").glob("*.json")):
        r = json.loads(f.read_text())
        if not r["valid"]:
            fin[f"author_{r['finish_reason']}"] += 1
            continue
        o = json.loads(r["content"])
        dec[o.get("decision")] += 1
        for rel in (o.get("proposal") or {}).get("delta_relations") or []:
            kinds[rel.get("kind")] += 1
    for f in sorted((RUN / "calls" / "delta_verifier").glob("*.json")):
        r = json.loads(f.read_text())
        fin[f"verifier_{r['finish_reason']}"] += 1
    out = REPORTS / "stage2.json"
    rep = json.loads(out.read_text())
    rep["diagnostics"] = {
        "author_decisions": dict(dec), "author_proposed_relation_kinds": dict(kinds), "finish_reasons": dict(fin),
        "note": "Verifier max_tokens=4096 (same as Stage 1); 'length' finishes are transport failures with no paid retry beyond fe.call's 3 "
                "attempts. Zero contradicts relations were proposed by the Author before verification.",
    }
    fe.atomic_write(out, json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print(json.dumps(rep["diagnostics"], indent=1))


def cmd_stage2_dry():
    proj_map = json.loads((RUN / "projections_stage1.json").read_text(encoding="utf-8"))
    ms = build_members(proj_map, "1")
    ds = build_delta_requests("1", ms)
    r = call_helper({"op": "render", "request": ds[0]["author_req"], "delta_contract": True})
    assert r["ok"], r
    sizes = []
    for d in ds:
        rr = call_helper({"op": "render", "request": d["author_req"], "delta_contract": True})
        sizes.append(len(rr["system"]) + len(rr["payload"]))
    print(json.dumps({"members": len(ms), "deltas": len(ds), "system_chars": len(r["system"]), "request_chars_mean": sum(sizes) // len(sizes),
                      "request_chars_max": max(sizes), "delta_contract_in_system": "DELTA NEW-LAYER CONTRACT" in r["system"],
                      "author_system_sha256": sha(r["system"])}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"freeze": cmd_freeze, "probe": cmd_probe, "stage1": cmd_stage1, "stage2": cmd_stage2, "stage2_dry": cmd_stage2_dry, "stage2_diag": cmd_stage2_diag}[cmd]()
