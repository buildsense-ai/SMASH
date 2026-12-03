"""Build retrieval artifacts for the baseline arms (all spend logged to ledger.jsonl).

  python -I prep.py chunks     # BM25+dense corpus over train diary + trajectory chunks (+ embeddings)
  python -I prep.py queries    # dev instruction embeddings (shared by bm25 + wikitrace)
  python -I prep.py distill    # WikiTrace-style insights from train trajectories (catsco/deepseek-flash) + embeddings
"""
from __future__ import annotations

import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import index as ix  # noqa: E402
import llm  # noqa: E402
import memory  # noqa: E402

INDEX = ix.INDEX


def unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def save_emb(name, texts, extra=None):
    vecs = [unit(v) for v in llm.embed(texts, {"phase": f"embed_{name}"})]
    (INDEX / f"emb_{name}.json").write_text(json.dumps({"n": len(vecs), "vecs": vecs, **(extra or {})}))


def cmd_chunks():
    ch = memory.bm25_chunks()
    (INDEX / "chunks_bm25.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in ch))
    save_emb("bm25", [c["text"] for c in ch])
    print("chunks", len(ch))


def cmd_queries():
    ids = [l.strip() for l in (ix.DATA / "datasets" / "dev.txt").read_text().splitlines() if l.strip()]
    texts = [json.loads((ix.DATA / "tasks" / t / "specs.json").read_text())["instruction"] for t in ids]
    vecs = [unit(v) for v in llm.embed(texts, {"phase": "embed_queries_dev"})]
    (INDEX / "emb_queries_dev.json").write_text(json.dumps({"by_task": dict(zip(ids, vecs))}))
    print("queries", len(ids))


DISTILL = """You are building a reusable knowledge wiki for an AI agent that solves tasks by writing Python against app APIs (AppWorld: spotify, venmo, gmail, amazon, phone, file_system, simple_note, splitwise, todoist, supervisor).
Below is ONE past trajectory with its official outcome. Extract at most 5 concise, reusable insights (API usage conventions, required arguments, pagination, auth, pitfalls, verification habits) that would help on DIFFERENT future tasks. For a failed trajectory, state what went wrong and how to avoid it. Each insight must cite the step numbers it is grounded in.
Return ONLY JSON: {"insights":[{"insight":"...","apps":["spotify"],"steps":[3,4]}]}

Task: {instruction}
Official outcome: {status}
Trajectory:
{steps}"""


def distill_one(d):
    ep = ix.load_episode("s1_nomem_train", d["task_id"])
    body, used = [], 0
    for s in ep["traj"]["steps"]:
        t = f"[step {s['step']}]\n{memory.trunc(s['code'], 600)}\n-> {memory.trunc(s['output'], 300)}"
        if used + len(t) > 14000:
            body.append("[...remaining steps omitted]")
            break
        body.append(t)
        used += len(t)
    prompt = DISTILL.replace("{instruction}", d["instruction"]).replace("{status}", d["status"]).replace("{steps}", "\n".join(body))
    r = llm.chat([{"role": "user", "content": prompt}], {"phase": "distill_wikitrace", "task_id": d["task_id"]},
                 {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 2500})
    m = re.search(r"\{.*\}", r["content"], flags=re.DOTALL)
    try:
        ins = json.loads(m.group(0))["insights"] if m else []
    except Exception:  # noqa: BLE001
        ins = []
    return [{"traj_id": d["task_id"], "insight": str(x.get("insight", ""))[:600], "apps": x.get("apps", []),
             "steps": x.get("steps", []), "source_status": d["status"]} for x in ins[:5] if x.get("insight")]


def cmd_distill():
    D = memory.load_jsonl(INDEX / "D_train.jsonl")
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(distill_one, D))
    ins = [x for o in outs for x in o]
    (INDEX / "insights_wikitrace.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ins))
    save_emb("wikitrace", [f"{x['insight']} apps: {' '.join(x.get('apps', []))}" for x in ins])
    print("insights", len(ins), "from", sum(1 for o in outs if o), "trajectories")


if __name__ == "__main__":
    {"chunks": cmd_chunks, "queries": cmd_queries, "distill": cmd_distill}[sys.argv[1]]()
