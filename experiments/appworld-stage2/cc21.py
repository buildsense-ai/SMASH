"""PledgeMem cc v2.1: completion_convention with surface-form support + abstention.

v2 failure (Stage 1b dev, 50e1ac9_3): "Give me a comma-separated list of ..." was classified imperative-form and the
note prescribed complete_task() with NO answer. v2.1:
  1. surface form = (lead, embedded), embedded only refined for the imperative lead:
       lead     'question' (ends with '?' or starts with a wh-/aux-word), 'request' (starts with a query cue:
                give me / tell me / list / find out / show me / let me know / name / count / ...; the form key keeps
                the cue itself, so each cue needs its own support), else 'imperative'
       embedded True iff a query cue occurs anywhere after the first word (tell me, give me, let me know,
                how many, how much, what is/are, which, '?', ...)
  2. a strong prescription ("of N verified past tasks of this surface form graded correct, M answered/did not") is
     issued ONLY if the training memory holds >= MIN_SUPPORT official_pass cc edges with the SAME (lead, embedded)
     form and the majority share is >= MIN_AGREE; otherwise ABSTAIN: no verdict, show the nearest anchored examples
     (BM25 over instructions, any form) so the agent decides from the instruction itself.
Thresholds are fixed a priori (not tuned): MIN_SUPPORT=3, MIN_AGREE=0.8. Validation: leave-one-out on train 90 only.
"""
from __future__ import annotations

import re
from collections import Counter

MIN_SUPPORT = 3
MIN_AGREE = 0.8

LEAD_Q = re.compile(r"^\s*(what|how|which|who|whom|whose|when|where|why|is|are|was|were|do|does|did|can|could|will|would|should|has|have|had)\b", re.I)
LEAD_REQ = re.compile(r"^\s*(give me|tell me|let me know|show me|find out|list|name|count|return|report|get me|provide|calculate|compute|figure out)\b", re.I)
EMBED = re.compile(r"\b(tell me|give me|let me know|show me|find out|how many|how much|how long|what is|what are|what was|what's|which (?:one|is|are)|who is|who are)\b|\?", re.I)


def surface_form(instr: str) -> tuple[str, bool]:
    s = instr.strip()
    if s.endswith("?") or LEAD_Q.match(s):
        lead = "question"
    elif LEAD_REQ.match(s):
        lead = "request"
    else:
        lead = "imperative"
    if lead != "imperative":
        return lead, False
    first = re.match(r"\s*\S+", s)
    rest = s[first.end():] if first else s
    return lead, bool(EMBED.search(rest))


def form_key(instr: str) -> str:
    """'question' | 'request:<cue>' (cue-level: 'give me' needs its own support, 'name' does not vouch for it) |
    'imperative' | 'imperative+embedded_query_cue'."""
    lead, emb = surface_form(instr)
    if lead == "request":
        return "request:" + re.sub(r"\s+", " ", LEAD_REQ.match(instr.strip()).group(1).lower())
    return f"{lead}{'+embedded_query_cue' if emb else ''}"


def decide(form: str, passed: list[dict]) -> dict:
    """passed: verified official_pass cc edges (each has 'instruction', 'kind'). Returns the v2.1 decision."""
    st = Counter(e["kind"] for e in passed if form_key(e["instruction"]) == form)
    n = st["query"] + st["action"]
    if n < MIN_SUPPORT:
        return {"form": form, "support": n, "decision": "abstain", "why": f"support {n} < {MIN_SUPPORT}", "stat": dict(st)}
    maj = "query" if st["query"] > st["action"] else "action"
    share = st[maj] / n
    if share < MIN_AGREE:
        return {"form": form, "support": n, "decision": "abstain", "why": f"agreement {share:.2f} < {MIN_AGREE}", "stat": dict(st)}
    return {"form": form, "support": n, "decision": maj, "share": round(share, 3), "stat": dict(st)}


def v2_decide(instr: str, passed: list[dict]) -> str:
    """Stage 1b v2 rule (for the LOO comparison): majority of same v2-form passes, no abstention."""
    import index as ix
    form = ix.instruction_form(instr)
    st = Counter(e["kind"] for e in passed if e["instruction_form"] == form)
    if not st:
        return "none"
    return "action" if st["action"] > st["query"] else "query"


def loo_train90(E_train: list[dict], gold: dict[str, str], instr: dict[str, str], verify=None) -> dict:
    """Leave-one-out on train 90: for task t, the memory is every official_pass cc edge NOT anchored in t.
    gold[t] in {'query','action'} from train ground truth (answer.json is not None). $0, no dev/test data."""
    cc = [e for e in E_train if e["type"] == "completion_convention" and e["source_status"] == "official_pass"]
    if verify is not None:
        cc = [e for e in cc if verify(e)[0] is not None]
    rows, rows_scen = [], []
    for t in sorted(gold):
        for mode, keep in (("loo", lambda e: e["anchor"]["episode"].split("/")[1] != t),
                           ("leave_scenario_out", lambda e: e["anchor"]["episode"].split("/")[1].split("_")[0] != t.split("_")[0])):
            mem = [e for e in cc if keep(e)]
            d = decide(form_key(instr[t]), mem)
            r = {"task_id": t, "gold": gold[t], "form": d["form"], "support": d["support"], "v21": d["decision"],
                 "v2": v2_decide(instr[t], mem)}
            (rows if mode == "loo" else rows_scen).append(r)

    def summ(rs):
        cov = [r for r in rs if r["v21"] != "abstain"]
        return {"n": len(rs), "v21_covered": len(cov), "v21_abstain": len(rs) - len(cov),
                "v21_correct_on_covered": sum(r["v21"] == r["gold"] for r in cov),
                "v21_accuracy_on_covered": round(sum(r["v21"] == r["gold"] for r in cov) / max(1, len(cov)), 4),
                "v21_wrong_prescriptions": sum(r["v21"] != r["gold"] for r in cov),
                "v21_accuracy_abstain_counted_wrong": round(sum(r["v21"] == r["gold"] for r in cov) / max(1, len(rs)), 4),
                "v2_accuracy": round(sum(r["v2"] == r["gold"] for r in rs) / max(1, len(rs)), 4),
                "v2_wrong_prescriptions": sum(r["v2"] not in (r["gold"], "none") for r in rs),
                "forms": dict(Counter(r["form"] for r in rs)),
                "decisions_by_form": {f: dict(Counter(r["v21"] for r in rs if r["form"] == f)) for f in sorted({r["form"] for r in rs})}}
    return {"rule": {"MIN_SUPPORT": MIN_SUPPORT, "MIN_AGREE": MIN_AGREE}, "loo": summ(rows), "leave_scenario_out": summ(rows_scen),
            "rows_loo": rows}
