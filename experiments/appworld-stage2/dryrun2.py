"""$0 pre-flight for Stage 2 arms (no gateway call: llm.chat / llm.embed are stubbed, nothing is written to the ledger).

Replays recorded Stage 1 DEV episodes (s1_nomem_dev) through the Stage 2 online machinery, with the split / outputs
temporarily remapped to dev, into a throwaway index dir. Exercises: schedule, accumulate (pledgemem / bm25 / wikitrace),
load_arm for every arm and round, begin(), after_step() on the recorded steps, show_past_trajectory().
Uses no dev labels and tunes nothing (only checks that the code runs).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s2env  # noqa: E402

s2env.setup()
import index as ix  # noqa: E402
import llm  # noqa: E402


def fake_embed(texts, tag):
    out = []
    for t in texts:
        rnd = random.Random(hashlib.sha256(t.encode()).hexdigest())
        out.append([rnd.uniform(-1, 1) for _ in range(16)])
    return out


def fake_chat(messages, tag, extra=None, max_retries=6):
    return {"content": json.dumps({"insights": [{"insight": "Always paginate list endpoints with page_index.", "apps": ["spotify"], "steps": [1]}]}),
            "reasoning_content": "", "usage": {}, "finish_reason": "stop", "cost_usd": 0.0, "upstream_model": "stub", "latency_s": 0}


def main():
    llm.embed, llm.chat = fake_embed, fake_chat
    llm._log = lambda rec: (_ for _ in ()).throw(AssertionError("dryrun must not log"))
    import arms2
    tmp = Path(tempfile.mkdtemp(prefix="s2dry_"))
    arms2.INDEX2 = tmp
    dev = [l.strip() for l in (ix.DATA / "datasets" / "dev.txt").read_text().splitlines() if l.strip()][:18]
    s2env.task_ids = lambda split: dev
    SRC = "s1_nomem_dev"
    arms2.load_episode_orig = arms2.load_episode
    arms2.load_episode = lambda exp, tid: arms2.load_episode_orig(SRC, tid)
    # dev query vectors in the fake 16-d space
    (tmp / "emb_queries_test_challenge.json").write_text(json.dumps({"vecs": fake_embed(
        [json.loads((ix.DATA / "tasks" / t / "specs.json").read_text())["instruction"] for t in dev], {})}))
    # train-90 vectors are 1536-d; replace them for the dry run by fake 16-d vectors of the same count
    real_loads = json.loads
    n_bm = len(arms2.load_jsonl(arms2.INDEX1 / "chunks_bm25.jsonl"))
    n_wt = len(arms2.load_jsonl(arms2.INDEX1 / "insights_wikitrace.jsonl"))
    orig_read = Path.read_text

    def read_text(self, *a, **k):
        if self.name == "emb_bm25.json":
            return json.dumps({"vecs": fake_embed([str(i) for i in range(n_bm)], {})})
        if self.name == "emb_wikitrace.json":
            return json.dumps({"vecs": fake_embed([f"w{i}" for i in range(n_wt)], {})})
        return orig_read(self, *a, **k)
    Path.read_text = read_text
    sched = arms2.schedule("test_challenge")
    report = {"rounds": [len(r) for r in sched], "arms": {}}
    for arm, mode in (("nomem", "none"), ("bm25", "online"), ("wikitrace", "online"), ("pledgemem", "online"), ("pledgemem", "train-only")):
        exp = f"s2_dry_{arm}_{mode}"
        rows = []
        for r in range(len(sched)):
            acc = arms2.accumulate(arm, exp, "test_challenge", r) if (mode == "online" and r > 0) else {}
            m = arms2.load_arm(arm, mode, "test_challenge", exp, r)
            for tid in sched[r][:2]:
                ep = arms2.load_episode_orig(SRC, tid)
                m.reset_task()
                ctx = {"task_id": tid, "instruction": ep["specs"]["instruction"], "allowed_apps": [], "supervisor_email": ""}
                note = m.begin(ctx)
                ns = m.namespace()
                if "show_past_trajectory" in ns:
                    k = next(iter(m.traj))
                    assert ns["show_past_trajectory"](k).startswith("Trajectory"), "drill-down broken"

                class Rec:
                    calls = []
                rec = Rec()
                inj = len(note)
                for st in ep["traj"]["steps"]:
                    s, e = st["api_call_idx"]
                    new = [c for c in ep["calls"] if s <= c["idx"] < e]
                    rec.calls = [c for c in ep["calls"] if c["idx"] < e]
                    inj += len(m.after_step(st["step"], st["code"], st["output"], new, rec) or "")
                log = m.task_log() if hasattr(m, "task_log") else None
                rows.append({"round": r, "task": tid, "acc": acc, "begin_chars": len(note), "injected": inj,
                             "log": {k: v for k, v in (log or {}).items() if k not in ("edge_ids", "drill_downs")}})
        report["arms"][f"{arm}/{mode}"] = rows
    Path.read_text = orig_read
    out = s2env.RUN2 / "dryrun2_report.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    for k, rows in report["arms"].items():
        print(k, [(r["round"], r["begin_chars"], r["injected"], r["acc"].get("total_online_chunks", r["acc"].get("total_online_insights", r["acc"].get("episodes")))) for r in rows])
    print("dryrun OK ->", out, "tmp", tmp)


if __name__ == "__main__":
    main()
