"""#2 LoCoMo small-slice no-regression check: A0 (raw-turn hybrid) vs A1 (SourceMemoryProjection index + verbatim expansion).

Slice (fixed before any call): LoCoMo-10 conv-26 + conv-41, categories 1-4 (n=304).
Models: catsco/deepseek-flash (Author, Verifier, Reader, Judge) + zai/glm-5.4 (20% re-judge); openai/text-embedding-3-small dense.
Own run dir + ledger: runs/cleaning-ablation/locomo/ (hard cap $1.50). Reuses cleaning_ablation.py retrieval/packing/projection code.

Usage:
  python3 -I experiments/cleaning-ablation/locomo_noregression.py write  conv-26     # price probe
  python3 -I experiments/cleaning-ablation/locomo_noregression.py run                # full slice
"""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ca", HERE / "cleaning_ablation.py")
ca = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, sys.argv[:1]
_spec.loader.exec_module(ca)
sys.argv = _argv
fe = ca.fe

LRUN = ca.ROOT / "runs" / "cleaning-ablation" / "locomo"
LRUN.mkdir(parents=True, exist_ok=True)
ca.RUN = LRUN
fe.RUN = LRUN
fe.SPEND_CAP = 1.50
ca.PACK_BYTES = 8192

LOCOMO_PATH = ca.ROOT / "runs" / "locomo-data" / "original" / "data" / "locomo10.json"
CONV_IDS = ["conv-26", "conv-41"]
CATS = (1, 2, 3, 4)
PAIRS_PER_CUT = 8
PROBE_WRITE_CAP = 0.35  # if conv-26 write > this, drop conv-41 (declared before reading outputs)

LOCOMO_GOAL = (
    "Retain durable facts either speaker states about themselves, their family, plans, "
    "dates, preferences, constraints, decisions and later changes to any of them."
)

# Frozen E2 LoCoMo reader + judge prompts (experiments/e0-e2-m-layer/scripts/run_e2_locomo.py)
ANSWER_SYSTEM = (
    "You are answering factual questions about a multi-session conversation between two people. "
    "Use ONLY the provided timestamped conversation excerpts. "
    "Pay careful attention to who said what and to the exact session dates to resolve relative time expressions "
    "(e.g., 'yesterday', 'last Friday', 'next month', 'two weeks ago') into specific dates/months/years. "
    "Give the shortest accurate answer supported by the excerpts. "
    "If the excerpts do not contain the answer, reply: No information available."
)
JUDGE_PROMPT = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
(1) a question (posed by one user to another user),
(2) a 'gold' (ground truth) answer,
(3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label"."""


def load_convs(ids):
    data = json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))
    by = {c["sample_id"]: c for c in data}
    return [by[i] for i in ids]


def extract_turns(item):
    conv = item["conversation"]
    sess = sorted(int(k.split("_")[1]) for k in conv if k.startswith("session_") and not k.endswith("_date_time") and isinstance(conv[k], list))
    turns = []
    for s in sess:
        dt = conv.get(f"session_{s}_date_time", "")
        for pos, t in enumerate(conv[f"session_{s}"]):
            txt = (t.get("text") or "").strip()
            cap = (t.get("blip_caption") or "").strip()
            body = f"{txt} [Image: {cap}]" if cap else txt
            turns.append({
                "turn_idx": len(turns), "session": s, "pos": pos, "date": dt, "dia_id": t["dia_id"],
                "text": f"[Session {s} | {dt} | {t['dia_id']}] {t['speaker']}: {body}",
                "msg_ids": [len(turns)],  # pack_* functions use msg_ids; here = turn index
            })
    return turns


def make_cuts(conv_id, turns):
    """8 evidence items per cut, each item = one consecutive utterance pair within a session; never crosses sessions."""
    by_sess = collections.defaultdict(list)
    for t in turns:
        by_sess[t["session"]].append(t)
    cuts, c_idx = [], 0
    for s in sorted(by_sess):
        st = by_sess[s]
        pairs = [st[i:i + 2] for i in range(0, len(st), 2)]
        for start in range(0, len(pairs), PAIRS_PER_CUT):
            chunk = pairs[start:start + PAIRS_PER_CUT]
            evidence, groups = [], []
            for k, pr in enumerate(chunk):
                txt = "\n".join(t["text"] for t in pr)[: ca.MAX_TURN_CHARS]
                ref = f"s{k+1}"
                anchor = {"conv_id": conv_id, "session": s, "turn_idx": [t["turn_idx"] for t in pr], "dia_ids": [t["dia_id"] for t in pr]}
                evidence.append({"ref": ref, "anchor": anchor, "ordinal": k + 1, "text": txt, "coverage": "complete",
                                 "source_digest": ca.sha(txt), "role": "turn_context"})
                groups.append({"offset": pr[0]["turn_idx"], "source_refs": [ref]})
            basis = ca.sha(f"{conv_id}:{s}:{start}:" + "|".join(e["source_digest"] for e in evidence))
            req = {"policy": "memory_projection_v1", "lane": "author", "goal": LOCOMO_GOAL, "source_basis": basis,
                   "cut_digest": basis, "evidence": evidence}
            if len(groups) >= 2:
                req["turn_groups"] = groups
                req["turn_coverage_policy"] = "server_turn_omission_v1"
            cuts.append({"cut_id": f"{conv_id}_s{s}_k{c_idx}", "conv_id": conv_id, "author_req": req})
            c_idx += 1
    return cuts


def probes_for(item):
    out = []
    for qi, q in enumerate(item["qa"]):
        if q.get("category") not in CATS:
            continue
        out.append({"probe_id": f"{item['sample_id']}_q{qi}", "qi": qi, "conv_id": item["sample_id"], "category": q["category"],
                    "question": q["question"], "answer": str(q.get("answer", "")), "evidence": q.get("evidence") or []})
    return out


def node_list(proj, conv_id):
    nodes = []
    for k, v in sorted(proj.items()):
        if not k.startswith(f"{conv_id}_") or v["status"] != "accepted":
            continue
        emap = v.get("evidence_map", {})
        by_nid = collections.defaultdict(set)
        for m in v.get("mappings", []):
            anc = emap.get(m["source_ref"])
            if anc:
                by_nid[m["node_id"]].update(int(x) for x in anc["turn_idx"])
        for n in v["nodes"]:
            if n["kind"] == "omission":
                continue
            tidxs = sorted(by_nid.get(n["id"], set()))
            if not tidxs:
                continue
            conds = v.get("conditions", [])
            nodes.append({"node_id": n["id"], "kind": n["kind"], "text": n["text"], "conditions": conds, "turn_indices": tidxs,
                          "search_text": n["text"] + (" " + " ".join(conds) if conds else "")})
    return nodes


def write_health(convs, proj, turns_by):
    statuses = collections.Counter(v["status"] for v in proj.values())
    reasons = collections.Counter(v.get("reason_code", "") for v in proj.values() if v.get("reason_code"))
    covered_total, n_q = 0, 0
    for item in convs:
        cid = item["sample_id"]
        dia2idx = {t["dia_id"]: t["turn_idx"] for t in turns_by[cid]}
        covered = {ti for n in node_list(proj, cid) for ti in n["turn_indices"]}
        for p in probes_for(item):
            gold = [dia2idx[d] for d in p["evidence"] if d in dia2idx]
            if not gold:
                continue
            n_q += 1
            covered_total += int(any(g in covered for g in gold))
    acc = statuses["accepted"]
    return {"total_cuts": len(proj), "accepted_cuts": acc, "accept_rate": round(acc / max(1, len(proj)), 4),
            "statuses": dict(statuses), "reason_codes": dict(reasons),
            "gold_evidence_node_coverage": [covered_total, n_q], "gold_evidence_node_coverage_rate": round(covered_total / max(1, n_q), 4)}


def cmd_write(conv_ids):
    convs = load_convs(conv_ids)
    cuts = [c for item in convs for c in make_cuts(item["sample_id"], extract_turns(item))]
    proj = ca.run_projection_cuts(cuts, "locomo_" + "_".join(conv_ids))
    turns_by = {i["sample_id"]: extract_turns(i) for i in convs}
    wh = write_health(convs, proj, turns_by)
    usd = 0.0
    for c in cuts:  # exact write cost of these cuts from their cached call records (all attempts)
        for key in ("_author_path", "_vpath"):
            p = c.get(key)
            if p and p.exists():
                rec = json.loads(p.read_text())
                usd += sum(fe.usd(rec["model"], a.get("usage")) for a in rec.get("attempts", []))
    wh["write_usd"] = round(usd, 4)
    print(json.dumps(wh, indent=1))
    return proj, wh


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def parse_label(path):
    rec = json.loads(Path(path).read_text())
    if not rec.get("valid"):
        return None
    try:
        lab = str(json.loads(rec["content"]).get("label", "")).upper()
    except Exception:
        return None
    return {"CORRECT": True, "WRONG": False}.get(lab)


def cmd_run():
    # Price probe: conv-26 write first
    proj26, wh26 = cmd_write(["conv-26"])
    conv_ids = list(CONV_IDS)
    deviations = []
    cost26 = wh26["write_usd"]
    if cost26 > PROBE_WRITE_CAP:
        conv_ids = ["conv-26"]
        deviations.append(f"conv-26 write ${cost26:.3f} > ${PROBE_WRITE_CAP}: conv-41 dropped (pre-declared rule)")
    convs = load_convs(conv_ids)
    proj, wh = cmd_write(conv_ids)
    turns_by = {i["sample_id"]: extract_turns(i) for i in convs}
    if wh["accept_rate"] < 0.70 or wh["gold_evidence_node_coverage_rate"] < 0.60:
        print("WRITE-HEALTH below threshold; continuing to measure A1 vs A0 (no-regression check is still informative).")

    reader_jobs, meta = [], []
    for item in convs:
        cid = item["sample_id"]
        turns = turns_by[cid]
        dia2idx = {t["dia_id"]: t["turn_idx"] for t in turns}
        probes = probes_for(item)
        tt = [t["text"] for t in turns]
        bm_t = ca.BM25(tt)
        t_vecs = ca.embed_texts(tt, f"turns_{cid}")
        q_vecs = ca.embed_texts([p["question"] for p in probes], f"queries_{cid}")
        nodes = node_list(proj, cid)
        bm_n = ca.BM25([n["search_text"] for n in nodes]) if nodes else None
        n_vecs = ca.embed_texts([n["search_text"] for n in nodes], f"nodes_{cid}") if nodes else None
        for qi, p in enumerate(probes):
            a0_order = ca.argsort_desc(ca.rrf_ranks([bm_t.scores(p["question"]), ca.dot_scores(t_vecs, q_vecs[qi])]))
            a0_text, a0_ids, _ = ca.pack_a0(turns, a0_order)
            n_order = ca.argsort_desc(ca.rrf_ranks([bm_n.scores(p["question"]), ca.dot_scores(n_vecs, q_vecs[qi])])) if nodes else []
            (a1_text, a1_ids, _), _ = ca.pack_a1_and_a3(turns, a0_order, nodes, n_order)
            gold = {dia2idx[d] for d in p["evidence"] if d in dia2idx}
            for arm, ctx, ids in (("A0", a0_text, a0_ids), ("A1", a1_text, a1_ids)):
                user = f"Conversation excerpts:\n{ctx}\n\nQuestion: {p['question']}\nAnswer:"
                body = ca.chat_body(ca.MODEL_DS, ANSWER_SYSTEM, user, max_tokens=1024, json_mode=False)
                rpath = LRUN / "calls" / "reader" / arm / f"{p['probe_id']}.json"
                reader_jobs.append((rpath, body))
                meta.append({**{k: p[k] for k in ("probe_id", "qi", "conv_id", "category", "question", "answer")}, "arm": arm,
                             "pack_bytes": len(ctx.encode("utf-8")),
                             "window_recall": (gold <= ids) if gold else None, "reader_path": rpath})

    fe.run_jobs(reader_jobs, lambda c: None if (c or "").strip() else "empty_text")

    judge_jobs, glm_jobs = [], []
    for m in meta:
        rec = json.loads(m["reader_path"].read_text()) if m["reader_path"].exists() else None
        ans = (rec or {}).get("content", "") if rec and rec.get("valid") else ""
        m["answer_pred"] = ans
        prompt = JUDGE_PROMPT.format(question=m["question"], gold_answer=m["answer"], generated_answer=ans)
        jb = {"model": ca.MODEL_DS, "temperature": 0, "seed": 0, "max_tokens": 512, "reasoning_effort": "low",
              "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": prompt}]}
        m["judge_path"] = LRUN / "calls" / "judge_ds" / m["arm"] / f"{m['probe_id']}.json"
        judge_jobs.append((m["judge_path"], jb))
        if m["qi"] % 5 == 0:  # deterministic 20% re-judge (both arms)
            gb = dict(jb, model=ca.MODEL_GLM)
            m["glm_path"] = LRUN / "calls" / "judge_glm" / m["arm"] / f"{m['probe_id']}.json"
            glm_jobs.append((m["glm_path"], gb))

    def vj(c):
        try:
            return None if str(json.loads(c).get("label", "")).upper() in ("CORRECT", "WRONG") else "bad_label"
        except Exception:
            return "bad_json"

    fe.run_jobs(judge_jobs, vj)
    fe.run_jobs(glm_jobs, vj)

    per = collections.defaultdict(dict)
    glm = collections.defaultdict(dict)
    wr = collections.defaultdict(collections.Counter)
    invalid = collections.Counter()
    for m in meta:
        ok = parse_label(m["judge_path"]) if m["judge_path"].exists() else None
        if not m["answer_pred"]:
            invalid[f"reader|{m['arm']}"] += 1
        if ok is None:
            invalid[f"ds|{m['arm']}"] += 1
        else:
            per[m["probe_id"]][m["arm"]] = (ok, m["category"], m["conv_id"])
        if m.get("glm_path"):
            g = parse_label(m["glm_path"]) if m["glm_path"].exists() else None
            if g is None:
                invalid[f"glm|{m['arm']}"] += 1
            else:
                glm[m["probe_id"]][m["arm"]] = (g, m["category"], m["conv_id"])
        if m["window_recall"] is not None:
            wr[m["arm"]]["hit" if m["window_recall"] else "miss"] += 1

    def paired(table, filt=lambda v: True):
        both = [v for v in table.values() if "A0" in v and "A1" in v and filt(v)]
        a1 = sum(1 for v in both if v["A1"][0] and not v["A0"][0])
        a0 = sum(1 for v in both if v["A0"][0] and not v["A1"][0])
        return {"n_paired": len(both), "A0_correct": sum(v["A0"][0] for v in both), "A1_correct": sum(v["A1"][0] for v in both),
                "A1_only": a1, "A0_only": a0, "net_A1_minus_A0": a1 - a0, "mcnemar_exact_p": round(mcnemar_exact(a1, a0), 4)}

    ds_all = paired(per)
    glm_all = paired(glm)
    by_cat = {str(c): paired(per, lambda v, c=c: v["A0"][1] == c) for c in CATS}
    by_conv = {cid: paired(per, lambda v, cid=cid: v["A0"][2] == cid) for cid in conv_ids}
    wr_rate = {a: round(wr[a]["hit"] / max(1, wr[a]["hit"] + wr[a]["miss"]), 4) for a in ("A0", "A1")}
    net = ds_all["net_A1_minus_A0"]
    n = ds_all["n_paired"]
    pass_thr, fail_thr = -round(7 * n / 304), -round(15 * n / 304)
    if net <= fail_thr:
        verdict = "REGRESSION"
    elif net >= pass_thr and glm_all["net_A1_minus_A0"] >= -3 and wr_rate["A1"] >= wr_rate["A0"] - 0.03:
        verdict = "NO_REGRESSION_PASS"
    else:
        verdict = "INCONCLUSIVE"
    report = {
        "task": "#2 LoCoMo small-slice no-regression (A0 raw-turn hybrid vs A1 projection index + verbatim source_ref expansion)",
        "slice": {"dataset": "LoCoMo-10 (runs/locomo-data/original/data/locomo10.json)", "conv_ids": conv_ids, "categories": list(CATS),
                  "n_questions": n, "pack_bytes": ca.PACK_BYTES, "pairs_per_cut": PAIRS_PER_CUT, "goal": LOCOMO_GOAL},
        "models": {"author_verifier_reader_judge": ca.MODEL_DS, "rejudge_20pct": ca.MODEL_GLM, "embedding": ca.EMBED_MODEL},
        "catslog_commit": ca.CATSLOG_COMMIT,
        "write_health": wh,
        "price_probe_conv26": {"write_usd": round(cost26, 4), "threshold_usd": PROBE_WRITE_CAP, "write_health_conv26": wh26},
        "paired_ds": ds_all,
        "paired_ds_by_category": by_cat,
        "paired_ds_by_conv": by_conv,
        "paired_glm_20pct": glm_all,
        "glm_vs_ds_agreement": _agreement(per, glm),
        "window_recall_all_gold_in_pack": {a: dict(wr[a]) for a in ("A0", "A1")},
        "window_recall_rate": wr_rate,
        "invalid": dict(invalid),
        "criteria": {"pass_net_ge": pass_thr, "fail_net_le": fail_thr, "glm_net_ge": -3, "window_recall_tolerance_pp": 3},
        "verdict": verdict,
        "deviations": deviations,
        "historical_reference": "diary_only (lossy substitution) 59.35% vs E2 M-hybrid 85.84% on full LoCoMo (-26.5 pp)",
        "spent_usd": round(fe.spent(), 4),
    }
    out = HERE / "reports" / "locomo_lme_noregression.json"
    fe.atomic_write(out, json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


def _agreement(per, glm):
    agree = total = 0
    for pid, arms in glm.items():
        for a, (g, *_r) in arms.items():
            if a in per.get(pid, {}):
                total += 1
                agree += int(per[pid][a][0] == g)
    return {"agree": agree, "total": total, "rate": round(agree / max(1, total), 4)}


def cmd_diag():
    """$0 pack-composition diagnostic, merged into the report under 'diagnostics'."""
    proj = json.loads((LRUN / "projections_locomo_conv-26_conv-41.json").read_text())
    st = collections.Counter()
    for item in load_convs(CONV_IDS):
        cid = item["sample_id"]
        turns, probes = extract_turns(item), probes_for(item)
        dia = {t["dia_id"]: t["turn_idx"] for t in turns}
        tt = [t["text"] for t in turns]
        bm, tv = ca.BM25(tt), ca.embed_texts(tt, f"turns_{cid}")
        qv = ca.embed_texts([p["question"] for p in probes], f"queries_{cid}")
        nodes = node_list(proj, cid)
        bn, nv = ca.BM25([n["search_text"] for n in nodes]), ca.embed_texts([n["search_text"] for n in nodes], f"nodes_{cid}")
        st[f"accepted_nodes_{cid}"] = len(nodes)
        for qi, p in enumerate(probes):
            a0o = ca.argsort_desc(ca.rrf_ranks([bm.scores(p["question"]), ca.dot_scores(tv, qv[qi])]))
            no = ca.argsort_desc(ca.rrf_ranks([bn.scores(p["question"]), ca.dot_scores(nv, qv[qi])]))
            _, a0i, a0s = ca.pack_a0(turns, a0o)
            (a1t, a1i, a1s), _ = ca.pack_a1_and_a3(turns, a0o, nodes, no)
            nt = {ti for k in no[:12] for ti in nodes[k]["turn_indices"]}
            st["q"] += 1
            st["a0_turns"] += len(a0s)
            st["a1_turns"] += len(a1s)
            st["a1_node_selected_turns"] += sum(1 for i in a1s if i in nt)
            st["a1_label_bytes"] += sum(len(l.encode()) for l in a1t.split("\n") if l.startswith("[Note"))
            g = {dia[d] for d in p["evidence"] if d in dia}
            if g:
                st["gold_q"] += 1
                st["gold_in_top12_node_turns"] += int(g <= nt)
                st["gold_in_A0_pack"] += int(g <= a0i)
                st["gold_in_A1_pack"] += int(g <= a1i)
    q = st["q"]
    diag = {"mean_turns_per_pack": {"A0": round(st["a0_turns"] / q, 1), "A1": round(st["a1_turns"] / q, 1),
                                    "A1_node_selected": round(st["a1_node_selected_turns"] / q, 1)},
            "A1_mean_label_bytes": round(st["a1_label_bytes"] / q), "pack_bytes": ca.PACK_BYTES,
            "gold_all_in": {"top12_node_turns": st["gold_in_top12_node_turns"], "A0_pack": st["gold_in_A0_pack"],
                            "A1_pack": st["gold_in_A1_pack"], "n": st["gold_q"]},
            "accepted_nodes": {k[len("accepted_nodes_"):]: v for k, v in st.items() if k.startswith("accepted_nodes_")}}
    out = HERE / "reports" / "locomo_lme_noregression.json"
    rep = json.loads(out.read_text())
    rep["diagnostics"] = diag
    fe.atomic_write(out, json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print(json.dumps(diag, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "diag":
        cmd_diag()
    elif cmd == "write":
        cmd_write(sys.argv[2:] or ["conv-26"])
    elif cmd == "run":
        cmd_run()
    elif cmd == "dry":
        convs = load_convs(CONV_IDS)
        for item in convs:
            t = extract_turns(item)
            c = make_cuts(item["sample_id"], t)
            r = ca.call_helper({"op": "render", "request": c[0]["author_req"]})
            print(item["sample_id"], len(t), "turns", len(c), "cuts", len(probes_for(item)), "probes", r["ok"], len(r["system"]), len(r["payload"]))
