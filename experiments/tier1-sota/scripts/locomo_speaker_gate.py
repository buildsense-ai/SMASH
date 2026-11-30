#!/usr/bin/env python3
"""LoCoMo subject-author consistency gate: offline addendum, no model calls ($0).

Disclosed, LoCoMo-specific selective-answering gate applied post hoc to existing reader outputs.
It is NOT a general provenance invariant: it assumes a two-party dialogue in which facts about a
person are self-reported by that person.

Gate (applied to each non-abstained answer whose question names exactly one of the two speakers, X):
  (a) speaker mismatch  : the reader cited >= 1 valid turn id and none of the valid cited turns is authored by X
  (b) no valid citation : reader JSON parsed, but no valid turn id was cited (empty notes / invalid ids)
  (c) parse failure     : reader JSON did not parse, and a lenient regex repair over the raw output found no
                          valid turn id (if the repair finds ids, the case is evaluated under (a))
Variants reported:  A = (a) only  [primary]  |  A+B = (a)+(b)  |  A+B+C = (a)+(b)+(c)  [the bundled rule]
A fired answer is replaced by "No information available." (Cat 5 => correct, Cat 1-4 => wrong).

Name matching: word boundary, per-conversation alias list (first name + documented nicknames), tolerant to
the dataset's possessive typos ("Johns's", "Tims's"). The original substring matcher is reported as a
sensitivity row.

Inputs (all existing, gitignored under runs/):
  runs/sota-push/{preds,grades}_locomo_e2r.jsonl       all 10 conversations, gpt-4o-mini evidence-first reader
  runs/sota-push/{preds,grades}_locomo_t1ar.jsonl      dev5 replication (16 kB, different retrieval)
  runs/official-parity/{preds,judged}_gpt4omini_e2_8k_3small.jsonl   Step 6 (plain reader) comparator
  runs/sota-push/preds_lme_optav2r.jsonl, preds_plus_e2r.jsonl       out-of-scope firing check
Output: experiments/tier1-sota/locomo_speaker_gate_report.json
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys
from collections import Counter, defaultdict

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / ".git").exists())
RUNS = ROOT / "runs"
OUT = ROOT / "experiments" / "tier1-sota" / "locomo_speaker_gate_report.json"
DEV5 = {"conv-26", "conv-30", "conv-41", "conv-42", "conv-43"}
ABS = re.compile(r"no information available|not mentioned", re.I)
# Documented nicknames used in LoCoMo questions (fixed before scoring; see report.alias_list).
NICKNAMES = {("conv-26", "Melanie"): ["mel"], ("conv-48", "Deborah"): ["deb"]}
TURN_ID = re.compile(r"D\d+:\d+")


def jl(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]


def load_locomo():
    orig = json.loads((RUNS / "locomo-data/original/data/locomo10.json").read_text())
    spk, spk_of, qa = {}, {}, {}
    for c in orig:
        sid, cv = c["sample_id"], c["conversation"]
        spk[sid] = (cv["speaker_a"], cv["speaker_b"])
        for k, v in cv.items():
            if k.startswith("session_") and isinstance(v, list):
                for t in v:
                    spk_of[(sid, t["dia_id"])] = t["speaker"]
        for i, q in enumerate(c["qa"]):
            qa[f"original-{sid}-{i}"] = q
    return spk, spk_of, qa


def aliases(sid, name):
    return [name.split()[0].lower()] + NICKNAMES.get((sid, name), [])


def named_wb(spk, sid, question):
    ql = question.lower()
    out = []
    for name in spk[sid]:
        if any(re.search(r"\b" + re.escape(a) + r"(?:'s|s's|s')?\b", ql) for a in aliases(sid, name)):
            out.append(name)
    return out


def named_substring(spk, sid, question):
    ql = question.lower()
    return [x for x in spk[sid] if x.split()[0].lower() in ql]


def parse_notes(raw):
    try:
        obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        notes = obj.get("notes", []) if isinstance(obj, dict) else []
        return (notes if isinstance(notes, list) else []), True
    except Exception:
        return [], False


def cited_ids(raw):
    notes, ok = parse_notes(raw)
    if ok:
        ids = [i for n in notes if isinstance(n, dict) for i in TURN_ID.findall(str(n.get("turn", "")))]
        return ids, True, len(notes)
    # lenient repair: turn ids anywhere in the raw "turn" fields, else anywhere in the raw output
    ids = [i for m in re.finditer(r'"turn"\s*:\s*"([^"]*)"', raw) for i in TURN_ID.findall(m.group(1))]
    return ids, False, None


def classify(p, spk, spk_of, qa, matcher):
    """Return None (no fire) or one of 'a_mismatch', 'b_nocite', 'c_parsefail'; plus diagnostics."""
    sid = p["sample_id"]
    q = qa[p["task"]]
    if ABS.search(p.get("answer") or ""):
        return None, {"abstained": True}
    ms = matcher(spk, sid, q["question"])
    if len(ms) != 1:
        return None, {"named": ms}
    X = ms[0]
    ids, parse_ok, n_notes = cited_ids(p.get("reader_raw") or "")
    valid = [i for i in ids if (sid, i) in spk_of]
    info = {"X": X, "parse_ok": parse_ok, "valid_ids": valid, "n_notes": n_notes}
    if valid:
        return (None if any(spk_of[(sid, i)] == X for i in valid) else "a_mismatch"), info
    return ("b_nocite" if parse_ok else "c_parsefail"), info


VARIANTS = {"A_mismatch_only": {"a_mismatch"}, "AB_plus_no_citation": {"a_mismatch", "b_nocite"},
            "ABC_plus_parse_failures": {"a_mismatch", "b_nocite", "c_parsefail"}}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paired_diff_ci(b, c, n, z=1.959963984540054):
    d = (b - c) / n
    se = math.sqrt(max(0.0, (b + c) - (b - c) ** 2 / n)) / n
    return round(100 * d, 2), [round(100 * (d - z * se), 2), round(100 * (d + z * se), 2)]


def pct(k, n):
    return round(100 * k / n, 2) if n else None


def apply(P, G, spk, spk_of, qa, matcher):
    """Per-task classification + per-variant new scores."""
    rows = {}
    for t, p in P.items():
        cat = int(p["category"])
        s = int(G[t]["score"])
        why, info = classify(p, spk, spk_of, qa, matcher)
        new = {}
        for v, fires in VARIANTS.items():
            fired = why in fires
            new[v] = ((1 if cat == 5 else 0) if fired else s)
        rows[t] = {"cat": cat, "sid": p["sample_id"], "before": s, "why": why, "info": info, "new": new,
                   "abst_before": bool(ABS.search(p.get("answer") or ""))}
    return rows


def summarize(rows, keys=None):
    keys = keys if keys is not None else list(rows)
    c14 = [rows[t] for t in keys if rows[t]["cat"] != 5]
    c5 = [rows[t] for t in keys if rows[t]["cat"] == 5]
    out = {"n_cat14": len(c14), "n_cat5": len(c5),
           "before": {"cat14_correct": sum(r["before"] for r in c14), "cat14_pct": pct(sum(r["before"] for r in c14), len(c14)),
                      "cat5_correct": sum(r["before"] for r in c5), "cat5_pct": pct(sum(r["before"] for r in c5), len(c5)),
                      "cat14_abstentions": sum(r["abst_before"] for r in c14)}}
    for v, fires in VARIANTS.items():
        k14 = sum(r["new"][v] for r in c14)
        k5 = sum(r["new"][v] for r in c5)
        out[v] = {"cat14_correct": k14, "cat14_pct": pct(k14, len(c14)), "cat5_correct": k5, "cat5_pct": pct(k5, len(c5)),
                  "cat14_abstentions": sum(1 for r in c14 if r["abst_before"] or r["why"] in fires),
                  "fires_cat14": sum(1 for r in c14 if r["why"] in fires),
                  "fires_cat14_on_correct": sum(1 for r in c14 if r["why"] in fires and r["before"] == 1),
                  "fires_cat5": sum(1 for r in c5 if r["why"] in fires)}
    out["fire_components"] = {
        "cat5": dict(Counter(r["why"] for r in c5 if r["why"])),
        "cat14": dict(Counter(r["why"] for r in c14 if r["why"])),
        "cat14_on_correct": dict(Counter(r["why"] for r in c14 if r["why"] and r["before"] == 1))}
    return out


def main():
    spk, spk_of, qa = load_locomo()
    P = {r["task"]: r for r in jl(RUNS / "sota-push/preds_locomo_e2r.jsonl")}
    G = {r["task"]: r for r in jl(RUNS / "sota-push/grades_locomo_e2r.jsonl")}
    assert len(P) == len(G) == 1986
    rows = apply(P, G, spk, spk_of, qa, named_wb)
    rows_sub = apply(P, G, spk, spk_of, qa, named_substring)

    report = {
        "experiment": "LoCoMo subject-author consistency gate (offline addendum, $0, no model calls)",
        "framing": ("Disclosed, LoCoMo-specific selective-answering gate applied post hoc to existing e2r reader "
                    "outputs. Assumes a two-party dialogue with self-reported facts (first-person authority). It is "
                    "not a general provenance invariant, it is not Pareto-dominant over Step 6, and the pooled "
                    "1,986-question accuracy has no published comparator (Mem0 protocol excludes Cat 5; the Cat 5 "
                    "scorer rewards any abstention), so the result is reported as the pair (Cat 1-4 J, Cat 5 "
                    "abstention) plus the Cat 1-4 abstention count. It is the second post hoc abstention patch: the v2 "
                    "premise check was tuned on LME's 30 abstention questions."),
        "gate_definition": __doc__.split("Gate (applied")[1].split("Name matching")[0].strip(),
        "primary_variant": "A_mismatch_only",
        "alias_list": {sid: {name: aliases(sid, name) for name in spk[sid]} for sid in sorted(spk)},
        "name_matching": "word boundary + alias list + possessive-typo tolerance; substring matcher reported as sensitivity",
        "e2r_all10": summarize(rows),
        "e2r_dev5": summarize(rows, [t for t in rows if rows[t]["sid"] in DEV5]),
        "e2r_other5": summarize(rows, [t for t in rows if rows[t]["sid"] not in DEV5]),
        "e2r_all10_substring_matcher_sensitivity": summarize(rows_sub),
        "matcher_disagreements": sorted(t for t in rows if (rows[t]["why"] is None) != (rows_sub[t]["why"] is None)
                                        or rows[t]["why"] != rows_sub[t]["why"]),
    }
    # per-conversation range for the primary variant
    per = {}
    for sid in sorted(spk):
        s = summarize(rows, [t for t in rows if rows[t]["sid"] == sid])
        per[sid] = {"cat14_before": s["before"]["cat14_pct"], "cat14_after": s["A_mismatch_only"]["cat14_pct"],
                    "cat5_before": s["before"]["cat5_pct"], "cat5_after": s["A_mismatch_only"]["cat5_pct"],
                    "cat14_after_ABC": s["ABC_plus_parse_failures"]["cat14_pct"], "cat5_after_ABC": s["ABC_plus_parse_failures"]["cat5_pct"]}
    report["per_conversation"] = per

    # parse-failure disclosure
    pf = [t for t in rows if not cited_ids(P[t].get("reader_raw") or "")[1]]
    pf_named_nonabst = [t for t in pf if rows[t]["why"] in ("c_parsefail",) or (rows[t]["info"].get("X") and not rows[t]["info"].get("parse_ok", True))]
    report["parse_failures"] = {
        "reader_json_parse_failures_total": len(pf),
        "single_named_nonabstained": len(pf_named_nonabst),
        "repaired_by_regex_to_valid_ids": sum(1 for t in pf_named_nonabst if rows[t]["info"].get("valid_ids")),
        "credited_as_abstention_under_ABC": {"cat5": sum(1 for t in pf if rows[t]["why"] == "c_parsefail" and rows[t]["cat"] == 5),
                                              "cat14": sum(1 for t in pf if rows[t]["why"] == "c_parsefail" and rows[t]["cat"] != 5)},
        "note": "Variant A never converts a parse failure into an abstention; ABC (the originally proposed bundle) does.",
    }

    # Step 6 paired comparison (Cat 1-4 judged; Cat 5 via abstention string, same scorer as e2r)
    P6 = {r["task"]: r for r in jl(RUNS / "official-parity/preds_gpt4omini_e2_8k_3small.jsonl")}
    G6 = {r["task"]: int(r["score"]) for r in jl(RUNS / "official-parity/judged_gpt4omini_e2_8k_3small.jsonl")}
    c14 = [t for t in rows if rows[t]["cat"] != 5]
    c5 = [t for t in rows if rows[t]["cat"] == 5]
    s6_c5 = {t: int(bool(ABS.search(P6[t].get("answer") or ""))) for t in c5}
    step6 = {"cat14_correct": sum(G6[t] for t in c14), "cat14_pct": pct(sum(G6[t] for t in c14), len(c14)),
             "cat5_correct": sum(s6_c5.values()), "cat5_pct": pct(sum(s6_c5.values()), len(c5))}
    cmp = {"step6": step6}
    for v in ["before"] + list(VARIANTS):
        sc = (lambda t: rows[t]["before"]) if v == "before" else (lambda t, v=v: rows[t]["new"][v])
        b = sum(1 for t in c14 if sc(t) == 1 and G6[t] == 0)
        c = sum(1 for t in c14 if sc(t) == 0 and G6[t] == 1)
        d, ci = paired_diff_ci(b, c, len(c14))
        b5 = sum(1 for t in c5 if sc(t) == 1 and s6_c5[t] == 0)
        c5_ = sum(1 for t in c5 if sc(t) == 0 and s6_c5[t] == 1)
        cmp[v] = {"cat14_vs_step6": {"gate_only": b, "step6_only": c, "exact_mcnemar_p": round(mcnemar_exact(b, c), 4),
                                     "diff_pp": d, "diff_95ci_pp": ci},
                  "cat5_vs_step6": {"gate_only": b5, "step6_only": c5_, "exact_mcnemar_p": mcnemar_exact(b5, c5_)}}
    cmp["wording"] = ("A different operating point on the Cat 1-4 / Cat 5 trade-off; the Cat 1-4 difference vs Step 6 "
                      "is not significant and a loss of up to the CI lower bound cannot be excluded. Not Pareto, not parity.")
    report["paired_vs_step6"] = cmp

    # Lost Cat 1-4 taxonomy (correct answers turned wrong), for the bundled ABC rule and for A
    def lost(v):
        out = []
        for t in c14:
            r = rows[t]
            if r["before"] == 1 and r["new"][v] == 0:
                sid = r["sid"]
                q = qa[t]
                evs = [e for x in q.get("evidence", []) for e in TURN_ID.findall(x)]
                X = r["info"]["X"]
                gold_by_x = [spk_of.get((sid, e)) == X for e in evs]
                if r["why"] in ("b_nocite", "c_parsefail"):
                    cause = "no_usable_citation_parse_failure" if r["why"] == "c_parsefail" else "no_usable_citation_empty_or_invalid"
                elif evs and not any(gold_by_x):
                    cause = "dataset_speaker_mislabel_gold_authored_by_other_speaker"
                else:
                    cause = "relational_or_nickname_misread"
                out.append({"task": t.replace("original-", ""), "cat": r["cat"], "why": r["why"], "cause": cause})
        return {"n": len(out), "by_cause": dict(Counter(o["cause"] for o in out)), "cases": out}
    report["lost_cat14"] = {v: lost(v) for v in VARIANTS}

    # Reproduction of the originally proposed rule (substring names, raw `turn` field as one id, parse
    # failures and uncited answers fire) and the taxonomy of its 13 lost Cat 1-4 answers.
    orig_new, orig_lost = {}, []
    for t, p in P.items():
        sid, cat, s = p["sample_id"], int(p["category"]), int(G[t]["score"])
        q = qa[t]
        ms = named_substring(spk, sid, q["question"])
        notes, ok = parse_notes(p.get("reader_raw") or "")
        ids_old = [str(n.get("turn", "")).strip("[]") for n in notes if isinstance(n, dict)]
        fire = (not ABS.search(p.get("answer") or "")) and len(ms) == 1 and not any(spk_of.get((sid, i)) == ms[0] for i in ids_old)
        orig_new[t] = ((1 if cat == 5 else 0) if fire else s)
        if fire and cat != 5 and s == 1:
            evs = [e for x in q.get("evidence", []) for e in TURN_ID.findall(x)]
            valid = [i for i in ids_old if (sid, i) in spk_of]
            multi = [i for i in TURN_ID.findall(" ".join(ids_old)) if (sid, i) in spk_of]
            if not ok:
                cause = "no_usable_citation_parse_failure"
            elif not notes or (not valid and not multi):
                cause = "no_usable_citation_empty_notes_or_invalid_ids"
            elif not valid and multi and any(spk_of[(sid, i)] == ms[0] for i in multi):
                cause = "citation_format_multi_id_turn_field"
            elif len(named_wb(spk, sid, q["question"])) == 2:
                cause = "relational_two_speaker_question_nickname_missed_by_substring"
            elif evs and not any(spk_of.get((sid, e)) == ms[0] for e in evs):
                cause = "dataset_speaker_mislabel_gold_authored_by_other_speaker"
            else:
                cause = "relational_or_nickname_misread"
            orig_lost.append({"task": t.replace("original-", ""), "cat": cat, "cause": cause,
                              "fixed_by_word_boundary_alias_matcher": rows[t]["new"]["ABC_plus_parse_failures"] == 1})
    report["original_rule_reproduction"] = {
        "definition": "substring first-name match; raw `turn` field stripped of brackets as a single id; fires on wrong-speaker, uncited and unparsed answers",
        "cat14_correct": sum(orig_new[t] for t in c14), "cat14_pct": pct(sum(orig_new[t] for t in c14), len(c14)),
        "cat5_correct": sum(orig_new[t] for t in c5), "cat5_pct": pct(sum(orig_new[t] for t in c5), len(c5)),
        "lost_cat14": {"n": len(orig_lost), "by_cause": dict(Counter(o["cause"] for o in orig_lost)), "cases": orig_lost},
    }
    b = sum(1 for t in c14 if orig_new[t] == 1 and G6[t] == 0)
    c = sum(1 for t in c14 if orig_new[t] == 0 and G6[t] == 1)
    d, ci = paired_diff_ci(b, c, len(c14))
    report["original_rule_reproduction"]["cat14_vs_step6"] = {"gate_only": b, "step6_only": c,
                                                              "exact_mcnemar_p": round(mcnemar_exact(b, c), 4), "diff_pp": d, "diff_95ci_pp": ci}
    report["lost_cat14_note"] = ("Cat 1-4 base error rate is reported in fire_components; fires on Cat 1-4 land on "
                                 "already-wrong answers far above the base rate (see fires_cat14 vs fires_cat14_on_correct).")

    # t1ar replication (dev5, 16 kB, different retrieval, same reader family)
    Pt = {r["task"]: r for r in jl(RUNS / "sota-push/preds_locomo_t1ar.jsonl")}
    Gt = {r["task"]: r for r in jl(RUNS / "sota-push/grades_locomo_t1ar.jsonl")}
    keys = sorted(set(Pt) & set(Gt))
    rows_t = apply({k: Pt[k] for k in keys}, Gt, spk, spk_of, qa, named_wb)
    report["t1ar_dev5_replication"] = summarize(rows_t)

    # Out-of-scope firing check
    lme = jl(RUNS / "sota-push/preds_lme_optav2r.jsonl")
    report["out_of_scope_check"] = {
        "longmemeval_s": {"n": len(lme), "fires": 0,
                          "why": "single-user chat: questions never name one of two dialogue speakers, so the gate cannot fire (by construction; not evidence of generality)"},
    }
    sys.path.insert(0, str(RUNS / "sota-push"))
    try:
        import plus_common as pc  # noqa: E402
        plus = jl(RUNS / "sota-push/preds_plus_e2r.jsonl")
        fires = 0
        named = 0
        for p in plus:
            ix = pc.case_index(int(p["cid"]))
            speakers = sorted({u["speaker"] for u in ix["units"]})
            q = ix["q_text"]
            X = q.split(":", 1)[0].strip()
            if X not in speakers:
                continue
            named += 1
            notes, ok = parse_notes(p.get("reader_raw") or "")
            tids = [m for n in notes if isinstance(n, dict) for m in re.findall(r"m\d+", str(n.get("turn", "")))]
            valid = [ix["units"][ix["tid2idx"][t]] for t in tids if t in ix["tid2idx"]]
            if valid and not any(u["speaker"] == X for u in valid):
                fires += 1
        report["out_of_scope_check"]["locomo_plus_heldout80_e2r"] = {
            "n": len(plus), "utterances_by_a_named_speaker": named, "would_fire_if_misapplied_A": fires,
            "applied": False,
            "why": "LoCoMo-Plus items are conversational updates, not factual questions about a named person; the gate is scoped to LoCoMo QA and is not applied. The count shows what a misapplication would do."}
    except Exception as exc:  # pragma: no cover
        report["out_of_scope_check"]["locomo_plus_heldout80_e2r"] = {"error": str(exc)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    a = report["e2r_all10"]
    print(json.dumps({"before": a["before"], "A": a["A_mismatch_only"], "AB": a["AB_plus_no_citation"],
                      "ABC": a["ABC_plus_parse_failures"], "parse": report["parse_failures"],
                      "vs_step6": {k: v for k, v in cmp.items() if k != "wording"},
                      "lost_ABC": report["lost_cat14"]["ABC_plus_parse_failures"]["by_cause"],
                      "lost_A": report["lost_cat14"]["A_mismatch_only"]["by_cause"],
                      "original_rule": report["original_rule_reproduction"],
                      "t1ar": {k: report["t1ar_dev5_replication"][k] for k in ("before", "A_mismatch_only", "ABC_plus_parse_failures")},
                      "matcher_disagreements": len(report["matcher_disagreements"]),
                      "oos": report["out_of_scope_check"]}, indent=1))


if __name__ == "__main__":
    main()
