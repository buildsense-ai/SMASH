"""rdpack (Rule R) vs A0 on BEAM-100K: frozen dev run (conv 1-10) + gated one-pass held-out confirm (conv 11-20).

Models: catsco/deepseek-flash (reader + primary judge), zai/glm-5.4 (20% re-judge), openai/text-embedding-3-small (dense).
NO GPT LLM is ever called. Reader/judge prompts, chat_body, A0 retrieval and A0 packing are imported unchanged from
cleaning_ablation.py, so the cached Stage-1 A0 reader + judge calls on conv 1-10 are reused verbatim at $0.

  python3 -I experiments/cleaning-ablation/rdpack_beam.py freeze
  python3 -I experiments/cleaning-ablation/rdpack_beam.py dev --dry     # $0: packs + window recall only
  python3 -I experiments/cleaning-ablation/rdpack_beam.py dev
  python3 -I experiments/cleaning-ablation/rdpack_beam.py confirm       # refuses unless the frozen dev gate passed
"""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rdpack_core as R  # noqa: E402

_spec = importlib.util.spec_from_file_location("ca", HERE / "cleaning_ablation.py")
ca = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, sys.argv[:1]
_spec.loader.exec_module(ca)
sys.argv = _argv
fe = ca.fe

RUN = ca.RUN                               # runs/cleaning-ablation
LEDGER = RUN / "ledger.jsonl"
FREEZE = HERE / "freeze_rdpack.json"
REPORTS = HERE / "reports"
DEV_IDS = [str(i) for i in range(1, 11)]
HO_IDS = [str(i) for i in range(11, 21)]
CAP_TOTAL = 1.00                           # hard incremental cap for this whole experiment (USD)
DEV_CAP = 0.45                             # incremental cap at the end of the dev stage
CATS = ("abstention", "contradiction_resolution", "event_ordering", "information_extraction", "instruction_following",
        "knowledge_update", "multi_session_reasoning", "preference_following", "summarization", "temporal_reasoning")
ARM_RD = "RDPACK"
GATE = {"min_net": 15, "max_p": 0.01, "glm_net_gt": 0, "min_cat_delta": -2}


# ------------------------------------------------------------------ spend accounting
def line_usd(r: dict) -> float:
    if r.get("model") in fe.PRICE:
        return fe.usd(r["model"], r.get("usage"))
    return float(r.get("usd", 0.0))


def incr_spent(base_lines: int) -> float:
    lines = LEDGER.read_text().splitlines() if LEDGER.exists() else []
    return sum(line_usd(json.loads(x)) for x in lines[base_lines:])


def set_cap(base_lines: int, stage_cap: float) -> None:
    """fe.call halts when fe.spent() (chat models, whole ledger) >= fe.SPEND_CAP."""
    remaining = min(CAP_TOTAL, stage_cap) - incr_spent(base_lines)
    fe.SPEND_CAP = fe.spent() + max(0.0, remaining)
    print(f"incremental spent ${incr_spent(base_lines):.4f}; remaining for this stage ${max(0.0, remaining):.4f}", flush=True)


# ------------------------------------------------------------------ BEAM structure
def msg_turns(conv: dict) -> list[dict]:
    """Same pairing as ca.extract_turns, keeping the per-message contents (asserted identical text)."""
    out = []
    for b_idx, batch in enumerate(conv["chat"]):
        ta = next((m.get("time_anchor") for m in batch if m.get("time_anchor")), f"Batch-{b_idx+1}")
        i = 0
        while i < len(batch):
            m = batch[i]
            if m["role"] == "user" and i + 1 < len(batch) and batch[i + 1]["role"] == "assistant":
                a = batch[i + 1]
                out.append({"head": f"[Batch {b_idx+1} | Date: {ta} | ChatIDs: {m['id']},{a['id']}]",
                            "msgs": [("User", int(m["id"]), m["content"]), ("Assistant", int(a["id"]), a["content"])]})
                i += 2
            else:
                out.append({"head": f"[Batch {b_idx+1} | Date: {ta} | ChatID: {m['id']}]",
                            "msgs": [(m["role"].title(), int(m["id"]), m["content"])]})
                i += 1
    return out


def ans_cov(probe: dict, pack_tokens: set[str]):
    raw = probe["raw"]
    a = next((str(raw[k]) for k in ("answer", "ideal_answer", "ideal_summary", "ideal_response") if raw.get(k)), None)
    if not a:
        return None
    need = {t for t in set(R.tok(a)) - set(R.tok(probe["question"])) - R.STOP if len(t) > 2}
    if len(need) < 2:
        return None
    return sum(t in pack_tokens for t in need) / len(need) >= 0.6


def strict_hit(probe: dict, strict_ids: set[int]):
    return ca.gold_recall_hit(probe, strict_ids)


def cached_vecs(texts: list[str], name: str) -> list[list[float]]:
    obj = json.loads((RUN / "embeddings" / f"{name}.json").read_text())
    assert obj["key"] == ca.sha(json.dumps(texts, ensure_ascii=False)), f"embedding cache mismatch {name}"
    return obj["vecs"]


def build(conv_ids: list[str], embed_ok: bool) -> list[dict]:
    """Return per-probe dicts with A0 and rdpack contexts + $0 recall metrics."""
    out = []
    for conv in ca.load_beam(conv_ids):
        cid = str(conv["conversation_id"])
        turns = ca.extract_turns(conv)
        mt = msg_turns(conv)
        assert len(mt) == len(turns)
        for t, m in zip(turns, mt):
            assert t["text"] == m["head"] + "\n" + "\n".join(f"{r}: {c}" for r, _, c in m["msgs"]), cid
        probes = ca.parse_probes(conv)
        texts = [t["text"] for t in turns]
        qtexts = [p["question"] for p in probes]
        if embed_ok:
            tv = ca.embed_texts(texts, f"turns_c{cid}")
            qv = ca.embed_texts(qtexts, f"queries_c{cid}")
        else:
            tv = cached_vecs(texts, f"turns_c{cid}")
            qv = cached_vecs(qtexts, f"queries_c{cid}")
        bm = ca.BM25(texts)
        idf = R.idf_table(texts)
        for qi, p in enumerate(probes):
            order = ca.argsort_desc(ca.rrf_ranks([bm.scores(p["question"]), ca.dot_scores(tv, qv[qi])]))
            a0_text, a0_mids, a0_sel = ca.pack_a0(turns, order)

            def render(idx, full, q=p["question"]):
                if full:
                    return turns[idx]["text"], set(turns[idx]["msg_ids"]), set(turns[idx]["msg_ids"])
                lines, s_ids = [mt[idx]["head"]], set()
                for role, mid, content in mt[idx]["msgs"]:
                    body, is_full = R.qwin(content, q, idf)
                    lines.append(f"{role}: {body}" if is_full else f"{role} [excerpt]: {body}")
                    if is_full:
                        s_ids.add(mid)
                return "\n".join(lines), s_ids, set(turns[idx]["msg_ids"])

            sel, chosen, s_ids, l_ids, used = R.pack(order, render)
            rd_text = "\n\n".join(chosen[i] for i in sel)
            out.append({
                **{k: p[k] for k in ("probe_id", "conv_id", "category", "question", "reference", "rubric")},
                "A0": {"ctx": a0_text, "n_turns": len(a0_sel), "bytes": len(a0_text.encode()),
                       "recall_lenient": ca.gold_recall_hit(p, a0_mids), "recall_strict": ca.gold_recall_hit(p, a0_mids),
                       "ans_cov": ans_cov(p, set(R.tok(a0_text)))},
                ARM_RD: {"ctx": rd_text, "n_turns": len(sel), "bytes": len(rd_text.encode()),
                         "recall_lenient": ca.gold_recall_hit(p, l_ids), "recall_strict": strict_hit(p, s_ids),
                         "ans_cov": ans_cov(p, set(R.tok(rd_text)))},
            })
    return out


def recall_table(rows: list[dict]) -> dict:
    res = {}
    for arm in ("A0", ARM_RD):
        t = {}
        for key in ("recall_lenient", "recall_strict", "ans_cov"):
            for grp in ("ALL",) + CATS:
                vals = [r[arm][key] for r in rows if (grp == "ALL" or r["category"] == grp) and r[arm][key] is not None]
                t.setdefault(key, {})[grp] = f"{sum(vals)}/{len(vals)}"
        t["mean_turns"] = round(sum(r[arm]["n_turns"] for r in rows) / len(rows), 1)
        t["mean_bytes"] = round(sum(r[arm]["bytes"] for r in rows) / len(rows))
        res[arm] = t
    return res


# ------------------------------------------------------------------ model calls
def reader_path(arm: str, pid: str) -> Path:
    return RUN / "calls" / "reader" / arm / f"{pid}.json"


def judge_path(kind: str, arm: str, pid: str) -> Path:
    return RUN / "calls" / kind / arm / f"{pid}.json"


def j_user(r: dict, ans: str) -> str:   # identical to cleaning_ablation.cmd_stage1
    return (f"Category: {r['category']}\nQuestion: {r['question']}\nReference answer: {r['reference']}\n"
            f"Rubric: {json.dumps(r['rubric'], ensure_ascii=False)}\nAssistant response: {ans}")


def valid_text(c):
    return None if (c or "").strip() else "empty_text"


def valid_judge(c):
    try:
        o = json.loads(c)
        return None if isinstance(o, dict) and "pass" in o else "missing_pass"
    except Exception:
        return "bad_json"


def load_pass(path: Path):
    if not path.exists():
        return None
    rec = json.loads(path.read_text())
    if not rec.get("valid") or not (rec.get("content") or "").strip():
        return None
    try:
        return bool(json.loads(rec["content"]).get("pass"))
    except Exception:
        return None


def run_arm(rows: list[dict], arm_ctx: str, arm_dir: str, glm_convs: set[str]) -> None:
    jobs = []
    for r in rows:
        body = ca.chat_body(ca.MODEL_DS, ca.READER_SYSTEM, f"Conversation excerpts:\n{r[arm_ctx]['ctx']}\n\nQuestion: {r['question']}",
                            max_tokens=1024, json_mode=False)
        jobs.append((reader_path(arm_dir, r["probe_id"]), body))
    fe.run_jobs(jobs, valid_text)
    jj, gj = [], []
    for r in rows:
        rp = reader_path(arm_dir, r["probe_id"])
        if not rp.exists():
            continue
        u = j_user(r, json.loads(rp.read_text())["content"])
        jj.append((judge_path("judge_ds", arm_dir, r["probe_id"]), ca.chat_body(ca.MODEL_DS, ca.JUDGE_SYSTEM, u, max_tokens=512, json_mode=True)))
        if r["conv_id"] in glm_convs:
            gj.append((judge_path("judge_glm", arm_dir, r["probe_id"]), ca.chat_body(ca.MODEL_GLM, ca.JUDGE_SYSTEM, u, max_tokens=512, json_mode=True)))
    fe.run_jobs(jj, valid_judge)
    fe.run_jobs(gj, valid_judge)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def score(rows: list[dict], a0_dir: str, glm_convs: set[str]) -> dict:
    ds = {}
    glm = {}
    invalid = collections.Counter()
    for r in rows:
        for arm, d in (("A0", a0_dir), (ARM_RD, ARM_RD)):
            v = load_pass(judge_path("judge_ds", d, r["probe_id"]))
            if v is None:
                invalid[f"ds|{arm}"] += 1
            ds.setdefault(r["probe_id"], {})[arm] = v
            if r["conv_id"] in glm_convs:
                g = load_pass(judge_path("judge_glm", d, r["probe_id"]))
                if g is None:
                    invalid[f"glm|{arm}"] += 1
                glm.setdefault(r["probe_id"], {})[arm] = g
    cat_of = {r["probe_id"]: r["category"] for r in rows}

    def paired(table, filt=lambda pid: True):
        both = [(pid, v) for pid, v in table.items() if filt(pid) and v.get("A0") is not None and v.get(ARM_RD) is not None]
        b = sum(1 for _, v in both if v[ARM_RD] and not v["A0"])
        c = sum(1 for _, v in both if v["A0"] and not v[ARM_RD])
        return {"n_paired": len(both), "A0_pass": sum(v["A0"] for _, v in both), "rdpack_pass": sum(v[ARM_RD] for _, v in both),
                "rdpack_only": b, "A0_only": c, "net_rdpack_minus_A0": b - c, "mcnemar_exact_p": round(mcnemar_exact(b, c), 5)}

    per_cat = {cat: paired(ds, lambda pid, cat=cat: cat_of[pid] == cat) for cat in CATS}
    agree = [(ds[pid][a], glm[pid][a]) for pid in glm for a in ("A0", ARM_RD)
             if glm[pid].get(a) is not None and ds[pid].get(a) is not None]
    return {"overall_ds": paired(ds), "per_category_ds": per_cat, "glm_20pct": paired(glm),
            "glm_vs_ds_judgment_agreement": f"{sum(x == y for x, y in agree)}/{len(agree)}",
            "invalid_judgments": dict(invalid),
            "per_probe": {pid: {**v, "category": cat_of[pid]} for pid, v in ds.items()}}


# ------------------------------------------------------------------ commands
def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ca.ROOT, capture_output=True, text=True).stdout.strip()


def cmd_freeze():
    old = json.loads((HERE / "freeze.json").read_text())
    assert old["reader_system_sha256"] == ca.sha(ca.READER_SYSTEM) and old["judge_system_sha256"] == ca.sha(ca.JUDGE_SYSTEM)
    assert ca.PACK_BYTES == R.PACK_BYTES == 16384
    lines = LEDGER.read_text().splitlines()
    sanity = json.loads((REPORTS / "rdpack_sanity_zero_cost.json").read_text())
    fz = {
        "experiment": "rdpack (Rule R) vs A0 on BEAM-100K; dev conv 1-10 -> gated one-pass held-out conv 11-20",
        "git_head_at_freeze": git_head(),
        "code_sha256": {"rdpack_core.py": ca.sha((HERE / "rdpack_core.py").read_text()),
                        "rdpack_beam.py": ca.sha((HERE / "rdpack_beam.py").read_text())},
        "rdpack_params": {
            "K_full_top_ranked_turns": R.K_FULL, "S_window_bytes_utf8": R.S_BYTES, "pack_bytes": R.PACK_BYTES,
            "stop_margin_bytes": R.STOP_MARGIN, "role_agnostic": True, "neighbours": "none",
            "unit": "BEAM user+assistant pair turn (ca.extract_turns); windowing is per message inside a non-top-K turn",
            "short_message_rule": "message <= 300 B delivered in full; message > 300 B -> best query-matched 300 B window, prefixed '[excerpt]'",
            "window_scoring": "stride 150 B (+tail window), UTF-8 safe cuts, score = sum idf of distinct query terms ([a-z0-9_]+ minus STOP) "
                              "present; idf over the conversation's turn texts; ties -> earliest; '...' on cut sides",
            "ranking": "unchanged A0 ranking: RRF(k=40) of BM25(turn text) and text-embedding-3-small dot product",
            "order": "greedy in rank order, delivered chronologically (turn index), separator 2 B",
        },
        "reader_system_sha256": ca.sha(ca.READER_SYSTEM),
        "judge_system_sha256": ca.sha(ca.JUDGE_SYSTEM),
        "reader_user_template": "Conversation excerpts:\\n{ctx}\\n\\nQuestion: {question}",
        "chat_params": {"temperature": 0, "seed": 0, "reasoning_effort": "low", "reader_max_tokens": 1024, "judge_max_tokens": 512},
        "models": {"reader": ca.MODEL_DS, "primary_judge": ca.MODEL_DS, "rejudge_20pct": ca.MODEL_GLM, "embedding": ca.EMBED_MODEL,
                   "gpt_llm_calls": "none"},
        "a0_dev_reuse": "calls/reader/A0, calls/judge_ds/A0, calls/judge_glm/A0 from cleaning-ablation Stage 1 (same prompts, same A0 pack)",
        "dev": {"conv_ids": DEV_IDS, "n_probes": 200, "glm_rejudge_convs": ["1", "2"]},
        "heldout": {"conv_ids": HO_IDS, "n_probes": 200, "glm_rejudge_convs": ["11", "12"], "arms": ["A0", "rdpack"],
                    "a0_cache_dir": "calls/*/A0_heldout", "passes": 1},
        "gate_dev_to_confirm": {
            "1": "rdpack - A0 paired net >= +15 probes on conv 1-10 (n=200), McNemar exact two-sided p < 0.01 (deepseek-flash judge)",
            "2": "zai/glm-5.4 20% re-judge (conv 1-2): rdpack - A0 paired net > 0",
            "3": "every one of the 10 categories: rdpack - A0 >= -2 probes",
            "rule": "proceed to conv 11-20 only if 1 AND 2 AND 3; otherwise stop without touching conv 11-20",
        },
        "spend": {"hard_cap_incremental_usd": CAP_TOTAL, "dev_stage_cap_usd": DEV_CAP,
                  "ledger": "runs/cleaning-ablation/ledger.jsonl", "ledger_baseline_lines": len(lines),
                  "ledger_baseline_chat_usd": round(fe.spent(), 6)},
        "zero_cost_sanity_at_freeze": {
            "lme_seen254_rdpack_ssa_all_full": sanity["lme_seen254"]["results"]["rdpack"]["ssa_all_full"],
            "lme_seen254_rdpack_q_all_gold_full": sanity["lme_seen254"]["results"]["rdpack"]["q_all_gold_full"],
            "lme_sanity_pass": False,
            "locomo_8k_all_gold_full_A0_vs_rdpack": [sanity["locomo"]["by_budget"]["8192"]["A0"]["all_gold_full"],
                                                     sanity["locomo"]["by_budget"]["8192"]["rdpack"]["all_gold_full"]],
            "note": "Step 1 checks are recorded, not gating. LME SSA 8/16 < 15/16: a 'one rule (K=1) unifies LME and BEAM' claim "
                    "is already falsified; the BEAM run tests BEAM only.",
        },
    }
    fe.atomic_write(FREEZE, json.dumps(fz, indent=2) + "\n")
    print(json.dumps(fz, indent=2))


def load_freeze() -> dict:
    fz = json.loads(FREEZE.read_text())
    assert fz["code_sha256"]["rdpack_core.py"] == ca.sha((HERE / "rdpack_core.py").read_text()), "rdpack_core.py changed after freeze"
    assert fz["reader_system_sha256"] == ca.sha(ca.READER_SYSTEM) and fz["judge_system_sha256"] == ca.sha(ca.JUDGE_SYSTEM)
    return fz


def strip_ctx(rows):
    return [{k: v for k, v in r.items() if k not in ("A0", ARM_RD)} for r in rows]


def cmd_dev(dry: bool):
    fz = load_freeze()
    base = fz["spend"]["ledger_baseline_lines"]
    rows = build(DEV_IDS, embed_ok=False)
    rec = recall_table(rows)
    # A0 reuse check: same window recall as Stage 1 and every cached A0 call present
    s1 = json.loads((REPORTS / "stage1.json").read_text())["window_recall"]
    grp = lambda c: "T" if c in ca.TARGET_CATS else ("H" if c in ca.HARM_CATS else "S")
    mine = collections.Counter()
    for r in rows:
        if r["A0"]["recall_lenient"] is not None:
            mine[(grp(r["category"]), "hit" if r["A0"]["recall_lenient"] else "miss")] += 1
    for g in ("T", "H", "S"):
        assert s1[f"A0|{g}"] == {k: mine[(g, k)] for k in ("hit", "miss") if mine[(g, k)]}, ("A0 recall mismatch", g, s1[f"A0|{g}"], mine)
    missing = [r["probe_id"] for r in rows if not reader_path("A0", r["probe_id"]).exists()
               or not judge_path("judge_ds", "A0", r["probe_id"]).exists()
               or (r["conv_id"] in ("1", "2") and not judge_path("judge_glm", "A0", r["probe_id"]).exists())]
    assert not missing, ("missing cached A0 calls", missing[:5])
    print("A0 reuse verified: window recall identical to stage1.json; all cached A0 reader/judge calls present", flush=True)
    print(json.dumps(rec, indent=1))
    if dry:
        return
    set_cap(base, DEV_CAP)
    run_arm(rows, ARM_RD, ARM_RD, {"1", "2"})
    sc = score(rows, "A0", {"1", "2"})
    o, g = sc["overall_ds"], sc["glm_20pct"]
    worst = min(v["net_rdpack_minus_A0"] for v in sc["per_category_ds"].values())
    gate = {"1_net_ge_15_and_p_lt_0.01": o["net_rdpack_minus_A0"] >= GATE["min_net"] and o["mcnemar_exact_p"] < GATE["max_p"],
            "2_glm_net_gt_0": g["net_rdpack_minus_A0"] > GATE["glm_net_gt"],
            "3_no_category_below_minus_2": worst >= GATE["min_cat_delta"], "worst_category_delta": worst}
    gate["PASS"] = gate["1_net_ge_15_and_p_lt_0.01"] and gate["2_glm_net_gt_0"] and gate["3_no_category_below_minus_2"]
    rep = {"split": "BEAM-100K conv 1-10 (dev, n=200)", "freeze": "experiments/cleaning-ablation/freeze_rdpack.json",
           "pass_rate": {"A0": f"{o['A0_pass']}/{o['n_paired']}", "rdpack": f"{o['rdpack_pass']}/{o['n_paired']}"},
           **{k: v for k, v in sc.items() if k != "per_probe"}, "gate": gate, "window_recall_zero_cost": rec,
           "incremental_usd_after_dev": round(incr_spent(base), 4), "halted_on_cap": fe.HALT.is_set(),
           "per_probe": sc["per_probe"]}
    fe.atomic_write(REPORTS / "beam_rdpack_dev.json", json.dumps(rep, indent=2) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "per_probe"}, indent=1))


def cmd_confirm():
    fz = load_freeze()
    base = fz["spend"]["ledger_baseline_lines"]
    dev = json.loads((REPORTS / "beam_rdpack_dev.json").read_text())
    if not dev["gate"]["PASS"] or dev.get("halted_on_cap"):
        print("DEV GATE FAILED (or dev halted): conv 11-20 not touched.", json.dumps(dev["gate"]))
        return
    set_cap(base, CAP_TOTAL)
    rows = build(HO_IDS, embed_ok=True)
    rec = recall_table(rows)
    set_cap(base, CAP_TOTAL)
    run_arm(rows, "A0", "A0_heldout", {"11", "12"})
    run_arm(rows, ARM_RD, ARM_RD, {"11", "12"})
    sc = score(rows, "A0_heldout", {"11", "12"})
    o = sc["overall_ds"]
    rep = {"split": "BEAM-100K conv 11-20 (held-out, one frozen pass, n=200)", "freeze": "experiments/cleaning-ablation/freeze_rdpack.json",
           "pass_rate": {"A0": f"{o['A0_pass']}/{o['n_paired']}", "rdpack": f"{o['rdpack_pass']}/{o['n_paired']}"},
           **{k: v for k, v in sc.items() if k != "per_probe"}, "window_recall_zero_cost": rec,
           "incremental_usd_total": round(incr_spent(base), 4), "halted_on_cap": fe.HALT.is_set(), "per_probe": sc["per_probe"]}
    fe.atomic_write(REPORTS / "beam_rdpack_confirm.json", json.dumps(rep, indent=2) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "per_probe"}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        cmd_freeze()
    elif cmd == "dev":
        cmd_dev("--dry" in sys.argv)
    elif cmd == "confirm":
        cmd_confirm()
    else:
        print(__doc__)
