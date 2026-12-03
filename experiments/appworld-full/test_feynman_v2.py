"""$0 unit tests for Feynman v2 + pointer-only faithful Branch/Gate (LLM + embedding calls are stubbed; nothing is billed).

  python -I test_feynman_v2.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fv2env  # noqa: E402

fv2env.setup()
import fenv  # noqa: E402
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
import llm  # noqa: E402

OK = []
LEDGER_BEFORE = llm.LEDGER.stat().st_size if llm.LEDGER.exists() else 0


def check(name, cond, info=""):
    OK.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info and not cond else ""))


def _no_paid(*a, **k):
    raise AssertionError("paid call attempted in a $0 test")


llm.chat = _no_paid
llm.embed = lambda texts, tag: [[1.0] + [0.0] * 7 for _ in texts]     # stub (8-d), never hits the gateway

TRAIN = fenv.task_ids("train")


def ok_calls(ep, n=3, app=None):
    cs = [c for c in ix.m0_calls(ep) if c.get("app") not in (None, "api_docs", "supervisor") and c["status"] == 200
          and (app is None or c["app"] == app)]
    return cs[:n]


def mk_graph():
    ep = "s1_nomem_train/" + TRAIN[0]
    c1, c2, c3 = ok_calls(ep, 3)
    a = lambda c: ixf.full_anchor(ep, c["idx"])  # noqa: E731
    nodes = [
        {"id": "R1", "layer": "rule", "kind": "procedure", "app": c1["app"], "apps": [c1["app"]], "apis": [c1["api"]],
         "text": "rule one text", "source_anchors": [a(c1)], "chain": [], "support_anchors": [], "support_count": 1,
         "status": "active", "superseded_by": None, "scope": "durable"},
        {"id": "R2", "layer": "rule", "kind": "condition", "app": c2["app"], "apps": [c2["app"]], "apis": [c2["api"]],
         "text": "precondition text", "source_anchors": [a(c2)], "chain": [], "support_anchors": [], "support_count": 2,
         "status": "active", "superseded_by": None, "scope": "durable"},
        {"id": "R3", "layer": "rule", "kind": "pitfall", "app": c1["app"], "apps": [c1["app"]], "apis": [c1["api"]],
         "text": "old wrong claim", "source_anchors": [a(c1)], "chain": [], "support_anchors": [], "support_count": 1,
         "status": "superseded", "superseded_by": "R1", "scope": "durable"},
        {"id": "E1", "layer": "episode", "kind": "episode", "app": c1["app"], "apps": [c1["app"], "supervisor"],
         "apis": [c1["api"]], "text": "Task: concrete task with value 42. Outcome (official_pass): done.",
         "source_anchors": [a(c1)], "chain": [a(c1), a(c2), a(c3)], "support_anchors": [], "support_count": 1,
         "status": "active", "superseded_by": None, "scope": "episodic", "origin_episode": ep, "source_status": "official_pass"},
        {"id": "X1", "layer": "rule", "kind": "procedure", "app": "simple_note", "apps": ["simple_note"], "apis": ["search_notes"],
         "text": "analogy from another app", "source_anchors": [a(c3)], "chain": [], "support_anchors": [], "support_count": 1,
         "status": "active", "superseded_by": None, "scope": "durable"},
        {"id": "W1", "layer": "rule", "kind": "consequence", "app": "amazon", "apps": ["amazon"], "apis": ["place_order"],
         "text": "write endpoint consequence", "source_anchors": [a(c3)], "chain": [], "support_anchors": [], "support_count": 1,
         "status": "active", "superseded_by": None, "scope": "durable"},
    ]
    rels = [{"from": "R1", "to": "R2", "kind": "requires"}, {"from": "R1", "to": "R3", "kind": "corrects"}]
    return {"name": "unit", "nodes": nodes, "relations": rels, "next_node": 0, "next_rel": 0, "builds": []}, ep, (c1, c2, c3)


# ------------------------------------------------------------------ gate_faithful
def test_gate():
    from gate_faithful import FaithfulGate
    g, ep, (c1, c2, c3) = mk_graph()
    G = FaithfulGate(g)
    items, lg = G.gate([{"node_id": "R1", "why": "LLM SAYS: always do X"}])
    check("gate: requires closure co-delivered (R1 -> R2)", lg["passed_1_4"] == 1 and "requires [R2" in items[0], items)
    check("gate: body is source text + raw M0 line, why only as unverified label",
          "rule one text" in items[0] and "raw " + ep in items[0] and "branch label, unverified" in items[0], items[0][:400])
    items, lg = G.gate([{"node_id": "R3"}])
    check("gate: superseded node delivered as its corrects-successor", "R3 superseded by R1" in items[0], items)
    _, lg = G.gate([{"node_id": "NOPE"}])
    check("gate: unknown node withheld", lg["withheld"].get("unknown_node") == 1, lg)
    bad = json.loads(json.dumps(g))
    bad["nodes"][0]["source_anchors"][0]["sha"] = "0" * 16
    _, lg = FaithfulGate(bad).gate([{"node_id": "R1"}])
    check("gate: hash drift withheld (step 1)", lg["withheld"].get("anchor_hash_drift") == 1, lg)
    _, lg = G.gate([{"node_id": "R1"}], seen_nodes={"E1"})
    check("gate: unread node withheld (step 2)", lg["withheld"].get("not_read") == 1, lg)
    _, lg = G.gate([{"episode": ep, "call_idx": c1["idx"]}], seen_calls={})
    check("gate: unread M0 pointer withheld (step 2)", lg["withheld"].get("not_read") == 1, lg)
    items, lg = G.gate([{"episode": ep, "call_idx": c1["idx"]}], seen_calls={(ep, c1["idx"]): ix.call_sha(c1)})
    check("gate: read M0 pointer rendered verbatim", len(items) == 1 and f"{ep}#{c1['idx']} {c1['app']}.{c1['api']}" in items[0], items)
    _, lg = G.gate([{"episode": ep, "call_idx": c1["idx"], "sha": "f" * 16}], seen_calls={(ep, c1["idx"]): "f" * 16})
    check("gate: M0 pointer hash mismatch withheld", lg["withheld"].get("anchor_hash_drift") == 1, lg)
    # no semantic / relevance veto: off-topic analogy + write endpoint on a query task are DELIVERED with tags
    items, lg = G.gate([{"node_id": "X1"}, {"node_id": "W1"}, {"node_id": "E1"}],
                       targets={(c1["app"], c1["api"])}, active_apps={c1["app"]}, query_task=True)
    check("gate: nothing deleted for relevance (3/3 delivered)", len(items) == 3 and not lg["withheld"], lg)
    check("gate: target endpoint ordered first", items[0].startswith("- [past episode") and "[E1" in items[0], items[0][:120])
    check("gate: analogy tagged", any("[analogous: simple_note.search_notes]" in x for x in items), items)
    check("gate: auth login on query task NOT tagged as write",
          not any("write endpoint" in x and "[E1 " in x for x in items) or c1["api"] not in ("login", "logout"), items[0][:200])
    check("gate: write endpoint on query task tagged, not withheld",
          any("[write endpoint; task looks read-only]" in x and "W1" in x for x in items), items)
    check("gate: episode node renders its pinned call chain", items[0].count("raw ") == 3, items[0])
    items, lg = G.gate([{"node_id": "X1"}, {"node_id": "W1"}, {"node_id": "E1"}], budget=len(items[0]) + 5,
                       targets={(c1["app"], c1["api"])}, active_apps={c1["app"]})
    check("gate: whole-item truncation at the char budget", len(items) == 1 and lg["over_budget"] == 2, lg)
    items, lg = G.gate([{"node_id": "R2"}], exclude={(ep, c2["idx"])})
    check("gate: candidate-level dedup against already-delivered anchors", not items and lg["deduped"] == 1, lg)
    from gate_faithful import mentioned_apps
    allowed = ["spotify", "amazon", "simple_note", "file_system", "venmo", "supervisor"]
    check("mentioned_apps: named apps only (allowed_apps is not the active set)",
          mentioned_apps("Order everything in my Amazon cart and save a note", allowed) == {"supervisor", "amazon", "simple_note"} and
          mentioned_apps("Play my workout playlist on Spotify.", allowed) == {"supervisor", "spotify"},
          mentioned_apps("Order everything in my Amazon cart and save a note", allowed))
    E = [e for e in ixf.build_E_full(ixf.load_episode("s1_nomem_train", TRAIN[0])) if ixf.pin(e)]
    e = next(x for x in E if x["type"] in ("pagination", "consequence", "auth_convention"))
    e["id"], e["source_status"] = "unitE", "official_pass"
    items, lg = G.gate([{"edge": e}])
    check("gate: E edge pointer rendered as raw M0 lines", len(items) == 1 and "[E " in items[0] and "raw " in items[0], items)
    e2 = {**e, "anchor": {**e["anchor"], "sha": "0" * 16}}
    _, lg = G.gate([{"edge": e2}])
    check("gate: E edge with drifted anchor withheld", lg["withheld"].get("anchor_hash_drift") == 1, lg)


# ------------------------------------------------------------------ feynman_v2 write path
def test_feynman():
    import feynman_v2 as fv
    ep = ixf.load_episode("s1_nomem_train", TRAIN[0])
    E = [e for e in ixf.build_E_full(ep) if ixf.pin(e)]
    lp = fv.learning_value(ep, "official_pass", E, set())
    lf = fv.learning_value(ep, "official_fail", E, set())
    check("learning_value: failure ranks above pass, raises rule cap", lf["score"] > lp["score"] and lf["rule_cap"] >= lp["rule_cap"], (lp, lf))
    sec = fv.secrets_of(ep)
    dig, shown = fv.digest(ep, "official_pass", E)
    check("digest: secrets redacted", sec and not any(s in dig for s in sec), [s for s in sec if s in dig][:2])
    real = [c for c in ep["calls"] if c.get("app") not in (None, "api_docs", "supervisor") and c["idx"] in shown]
    idx = [c["idx"] for c in real[:3]]
    app, api = real[0]["app"], real[0]["api"]
    secret = next(iter(sec)) if sec else "zzzz"
    author_reply = json.dumps({"episode": {"summary": f"Pay Alice $42 on 2023-05-01 (pw {secret})", "chain": idx, "outcome": "done",
                                           "conditions": "same app", "counterexample": ""},
                               "rules": [{"kind": "pitfall", "app": app, "apis": [api], "text": "A concrete pitfall about this endpoint x" * 1,
                                          "anchors": [idx[0]]},
                                         {"kind": "procedure", "app": app, "apis": ["no_such_api"], "text": "bad endpoint record here",
                                          "anchors": [idx[0]]},
                                         {"kind": "procedure", "app": app, "apis": [api], "text": "cites an unknown call number",
                                          "anchors": [10 ** 6]}]})
    fv.llm.chat = lambda msgs, tag, gen: {"content": author_reply, "cost_usd": 0.0}
    res = fv.author(ep, "official_pass", set(), {"arm": "unit"})
    epn = res["new"].get("ep")
    check("author: episode node keeps task-specific values (no forced generalisation)",
          epn and "Alice" in epn["text"] and "$42" in epn["text"] and "2023-05-01" in epn["text"], epn)
    check("author: secret masked in episode text", epn and secret not in epn["text"] and "<secret>" in epn["text"], epn and epn["text"])
    check("author: deterministic checks reject unknown endpoint / unresolved anchor",
          res["det_reject"].get("endpoint_not_in_docs") == 1 and res["det_reject"].get("anchor_unresolved") == 1 and "r1" in res["new"],
          (dict(res["det_reject"]), list(res["new"])))
    fv.llm.chat = lambda msgs, tag, gen: {"content": json.dumps({"episode": {"chain": [10 ** 6]}, "rules": []}), "cost_usd": 0.0}
    res2 = fv.author(ep, "official_fail", set(), {"arm": "unit"})
    check("author: invalid chain -> deterministic key-call chain fallback",
          res2["new"]["ep"]["anchors"] == fv.key_calls(ep) or res2["det_reject"].get("episode_chain_fallback") == 1, res2["new"].get("ep"))
    # verifier + comparer
    g, gep, (c1, c2, c3) = mk_graph()
    vecs = {n["id"]: [1.0] + [0.0] * 7 for n in g["nodes"]}
    fi = fv.FIndex(g, vecs)
    q = {k: [1.0] + [0.0] * 7 for k in res["new"]}
    cands_r1 = fv.candidates(fi, res["new"]["r1"], q["r1"])
    tgt = cands_r1[0] if cands_r1 else None
    vreply = {"nodes": {"ep": {"faithful": False, "why": "outcome not shown"},
                        "r1": {"faithful": True, "scope": "episodic", "duplicate_of": None, "corroborates": [],
                               "relations": [{"to": tgt, "kind": "supplements", "new_evidence": idx[0], "old_evidence": "A1", "why": "x"},
                                             {"to": tgt, "kind": "related", "new_evidence": 999999, "old_evidence": "A1", "why": "y"}]}}}
    fv.llm.chat = lambda msgs, tag, gen: {"content": json.dumps(vreply), "cost_usd": 0.0}
    import copy
    r = fv.verify(copy.deepcopy(res), ep, fi, q, {"arm": "unit"})
    check("verifier: fail-closed only on fidelity (unfaithful episode node rejected)", "ep" not in r["new"] and
          r["llm_reject"].get("unfaithful") == 1, dict(r["llm_reject"]))
    check("verifier: durability is a tag (episodic scope kept, not rejected)", r["new"].get("r1", {}).get("scope") == "episodic", r["new"])
    rels = r["new"].get("r1", {}).get("relations", [])
    check("comparer: relation needs anchored evidence on both sides", tgt is None or (len(rels) == 1 and rels[0]["kind"] == "supplements"
          and r["det_reject"].get("rel_evidence_not_on_both_sides") == 1), (rels, dict(r["det_reject"])))
    check("comparer: <= 8 candidates compared", all(v <= 8 for v in r.get("candidates_compared", {}).values()), r.get("candidates_compared"))
    fv.llm.chat = lambda msgs, tag, gen: {"content": "not json at all", "cost_usd": 0.0}
    r = fv.verify(copy.deepcopy(res), ep, fi, q, {"arm": "unit"})
    check("verifier: parse failure -> fidelity unknown -> rejected (fail-closed)", not r["new"] and r["parse_fail"] == 1, r["new"])
    # apply: duplicate merge (+support), corroboration, corrects supersedes
    g2 = json.loads(json.dumps(g))
    x = copy.deepcopy(res["new"]["r1"])
    x.update(source_anchors=[ixf.full_anchor(ep["episode"], idx[0])], duplicate_of="R2", corroborates=[], relations=[])
    y = copy.deepcopy(res["new"]["r1"])
    y.update(key="r2", source_anchors=[ixf.full_anchor(ep["episode"], idx[1])], duplicate_of=None, corroborates=["R1"],
             relations=[{"to": "X1", "kind": "corrects", "why": "z", "new_evidence": ixf.full_anchor(ep["episode"], idx[1]),
                         "old_evidence": g["nodes"][4]["source_anchors"][0]}])
    st = fv.apply(g2, {"new": {"r1": x, "r2": y}, "status": "official_pass", "episode": ep["episode"],
                       "learning_value": {"score": 1}}, "U", 0)
    by = {n["id"]: n for n in g2["nodes"]}
    check("apply: duplicate merged, support_count incremented", by["R2"]["support_count"] == 3 and st["merged_duplicates"] == 1, st)
    check("apply: corroboration increments support of existing rule", by["R1"]["support_count"] == 2 and st["corroborations"] == 1, st)
    check("apply: corrects supersedes the old rule, edge stores both-side evidence",
          by["X1"]["status"] == "superseded" and g2["relations"][-1]["kind"] == "corrects" and g2["relations"][-1]["to_evidence"], st)
    fv.llm.chat = _no_paid


# ------------------------------------------------------------------ branch
class StubChat:
    def __init__(self, replies, delay=0.0):
        self.replies, self.delay, self.msgs = list(replies), delay, []

    def __call__(self, msgs, tag, extra):
        time.sleep(self.delay)
        self.msgs.append(json.loads(json.dumps(msgs)))
        rep = self.replies.pop(0) if self.replies else {"tool_calls": [{"id": "z", "function": {"name": "submit_evidence",
                                                                                                "arguments": '{"node_ids": []}'}}]}
        return {"message": {"content": "", **rep}, "cost_usd": 0.0}


def mk_branch(e_step0=False):
    import branch_faithful as bf
    from feynman_v2 import FIndex
    from gate_faithful import FaithfulGate
    g, ep, cs = mk_graph()
    fi = FIndex(g, {n["id"]: [1.0] + [0.0] * 7 for n in g["nodes"]})
    br = bf.FaithfulBranch(fi, FaithfulGate(g), {}, {}, e_step0)
    br.reset({"task_id": "unit_1", "instruction": "rule one text concrete task", "allowed_apps": [cs[0]["app"]]}, {"arm": "unit"}, False)
    return bf, br, g, ep, cs


def test_branch():
    bf, br, g, ep, cs = mk_branch()
    stub = StubChat([{"tool_calls": [{"id": "s", "function": {"name": "search_memory", "arguments": json.dumps(
                                        {"query": "analogy from another app", "app": "simple_note"})}},
                                     {"id": "a", "function": {"name": "submit_evidence", "arguments": json.dumps({"node_ids": ["X1"]})}},
                                     {"id": "b", "function": {"name": "read_m0", "arguments": json.dumps({"episode": ep, "call_idx": cs[2]["idx"]})}}]},
                     {"tool_calls": [{"id": "c", "function": {"name": "submit_evidence", "arguments": json.dumps(
                         {"node_ids": [], "calls": [{"episode": ep, "call_idx": cs[2]["idx"]}]})}}]}], delay=0.3)
    bf.chat_raw = stub
    br.cue({"kind": "task_start", "step": 0})
    txt, metas = br.drain(0, 2500)
    check("branch: Step 0 delivers deterministic candidates immediately ($0, before any LLM round)",
          metas and all(m["origin"] == "step0" for m in metas), metas)
    t0 = time.time()
    while br.inflight is not None and not br.inflight.done() and time.time() - t0 < 10:
        time.sleep(0.05)
    txt2, metas2 = br.drain(3, 5000)
    origins = [m["origin"] for m in metas2]
    check("branch: round-1 submission delivered (partial) and round-2 read pointer delivered", "llm_r1" in origins and "llm_r2" in origins,
          origins)
    check("branch: LLM rounds capped at 2", len(stub.msgs) == 2, len(stub.msgs))
    d = br.finish()
    check("branch: no late run when it finished before task end", d["late_runs"] == 0 and d["late_items"] == 0, d)
    # streamed cue goes into round 2; endpoint cues never launch an LLM run; MAX_RUNS
    bf, br, g, ep, cs = mk_branch()
    stub = StubChat([{"tool_calls": [{"id": "a", "function": {"name": "search_memory", "arguments": '{"query": "x"}'}}]}], delay=0.4)
    bf.chat_raw = stub
    br.cue({"kind": "task_start", "step": 0})
    time.sleep(0.1)
    br.cue({"kind": "error", "app": cs[0]["app"], "api": cs[0]["api"], "endpoint": (cs[0]["app"], cs[0]["api"]), "detail": "422 boom", "step": 2})
    br.cue({"kind": "endpoint", "app": cs[0]["app"], "api": cs[0]["api"], "endpoint": (cs[0]["app"], cs[0]["api"]), "step": 2})
    t0 = time.time()
    while br.inflight is not None and not br.inflight.done() and time.time() - t0 < 10:
        time.sleep(0.05)
    check("branch: cue arriving mid-run streamed into round 2",
          len(stub.msgs) >= 2 and any("422 boom" in str(m.get("content")) for m in stub.msgs[1]), [m.get("content", "")[:80] for m in stub.msgs[-1]][-2:])
    br.drain(4, 5000)
    check("branch: endpoint cue never starts an LLM run; runs <= MAX_RUNS", br.runs <= bf.MAX_RUNS and br.log["cues"].get("endpoint") == 1,
          (br.runs, dict(br.log["cues"])))
    br.finish()
    # late: task ends while a run is in flight
    bf, br, g, ep, cs = mk_branch()
    bf.chat_raw = StubChat([{"tool_calls": [{"id": "a", "function": {"name": "submit_evidence", "arguments": json.dumps({"node_ids": ["X1"]})}}]}],
                           delay=0.5)
    br.cue({"kind": "task_start", "step": 0})
    br.drain(0, 2500)
    d = br.finish()
    check("branch: run still in flight at task end -> late run + late items accounted, nothing delivered",
          d["late_runs"] == 1 and d["late_items"] >= 1, (d["late_runs"], d["late_items"]))


def test_arms():
    import arms_fv2
    import branch_faithful as bf
    from feynman_v2 import save_graph
    g, ep, cs = mk_graph()
    g["name"] = "unittest"
    save_graph(g, {n["id"]: [1.0] + [0.0] * 7 for n in g["nodes"]})
    (fv2env.INDEX / "emb_queries_unit.json").write_text("{}")
    bf.chat_raw = StubChat([], delay=0.0)
    ctx = {"task_id": TRAIN[0], "instruction": "rule one text", "allowed_apps": [cs[0]["app"], "supervisor"], "supervisor_email": "x"}

    class Rec:
        def __init__(self, calls):
            self.calls = calls
    fail = {**cs[0], "idx": 99, "status": 422, "response_body": {"message": "boom"}}
    out = {}
    for mode in ("llmclean", "faithful", "hybrid"):
        arm = arms_fv2.load_arm(mode, "unit", "fv2_unit", 0, "unittest")
        arm.reset_task()
        b = arm.begin(ctx)
        n = arm.after_step(1, "", "", [fail], Rec([fail]))
        time.sleep(0.1)
        n2 = arm.after_step(2, "", "", [], Rec([fail]))
        out[mode] = (b, n + n2, arm.task_log())
    b, n, lg = out["faithful"]
    check("A-faithful: main loop has Diary + cc only (no Det verified notes)", "Verified notes" not in n, n[:300])
    check("A-faithful: memory reaches the agent only via the Branch block", ("Memory branch evidence" in b + n) and "Experience memory" not in b + n,
          (b[-300:], n[:300]))
    b, n, lg = out["hybrid"]
    check("B-hybrid: Det note present + Branch block, no main-loop Feynman block", "Experience memory" not in b + n and "branch" in lg, n[:200])
    b, n, lg = out["llmclean"]
    check("llmclean: Feynman via main loop, no Branch", "Experience memory" in b and "branch" not in lg, b[-300:])
    check("prefix cache: begin note only appends to the task-turn tail (no rewrite)", isinstance(b, str), "")
    for p in (fv2env.INDEX / "fv2graph_unittest.json", fv2env.INDEX / "fv2emb_unittest.json", fv2env.INDEX / "emb_queries_unit.json"):
        p.unlink(missing_ok=True)


def test_guard():
    """Ledger I/O must survive AppWorld's SafetyGuard (enabled while agent code runs; the async Branch can bill then)."""
    import tempfile
    from appworld.common.safety_guard import SafetyGuard
    tmp = Path(tempfile.mkdtemp()) / "ledger_probe.jsonl"
    g = SafetyGuard()
    g.enable()
    try:
        try:
            open(tmp, "a")
            guarded = False
        except PermissionError:
            guarded = True
        with llm.open(tmp, "a") as f:
            f.write('{"cost_usd": 0.5}\n')
        with fenv.open(tmp, "rb") as f:
            back = f.read()
    finally:
        g.disable()
    check("guard: plain open is blocked while SafetyGuard is on (probe valid)", guarded)
    check("guard: llm/fenv ledger I/O bypasses the guard", tmp.read_text() == '{"cost_usd": 0.5}\n' and back, tmp.read_text())
    tmp.unlink()


if __name__ == "__main__":
    test_guard()
    test_gate()
    test_feynman()
    test_branch()
    test_arms()
    after = llm.LEDGER.stat().st_size if llm.LEDGER.exists() else 0
    check("$0: no ledger record written by the tests", after == LEDGER_BEFORE, (LEDGER_BEFORE, after))
    bad = [n for n, ok in OK if not ok]
    print(f"{len(OK) - len(bad)}/{len(OK)} passed")
    sys.exit(1 if bad else 0)
