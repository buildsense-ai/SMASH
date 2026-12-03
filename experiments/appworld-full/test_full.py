"""$0 unit tests for PledgeMem-Full (no LLM calls).

  python -I test_full.py            # handle_flow small-int fix, anchor resolution, gate closure, v2 relevance/semantic gate, v2 triggers, live M0 crash recording
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fenv  # noqa: E402

fenv.setup()
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402

OK = []


def check(name, cond, info=""):
    OK.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info and not cond else ""))


def test_handle_flow():
    calls = [
        {"idx": 0, "step": 1, "app": "amazon", "api": "search_products", "status": 200, "method": "get", "args": {"query": "board"},
         "response_body": [{"product_id": 12, "delivery_days": 1, "rating": 4.5, "id": 7}]},
        {"idx": 1, "step": 2, "app": "amazon", "api": "add_product_to_cart", "status": 200, "method": "post",
         "args": {"product_id": 12, "quantity": 1}, "response_body": {"message": "ok"}},
        {"idx": 2, "step": 3, "app": "amazon", "api": "show_order", "status": 200, "method": "get",
         "args": {"order_id": 3146}, "response_body": {}},
    ]
    calls[0]["response_body"].append({"order_ref": 3146})
    ep = {"episode": "unit/t", "calls": calls}
    E = ixf.handle_flow_edges(ep)
    args = {(e["arg"], e["src_field"]) for e in E}
    check("handle_flow: quantity=1 NOT traced to delivery_days", not any(a == "quantity" for a, _ in args), args)
    check("handle_flow: product_id=12 traced to [].product_id", ("product_id", "[].product_id") in args, args)
    check("handle_flow: large int 3146 traced regardless of key", ("order_id", "[].order_ref") in args, args)
    check("is_id_key", ixf.is_id_key("[].id") and ixf.is_id_key("song_ids") and not ixf.is_id_key("delivery_days"))


def test_resolve():
    ep = "s1_nomem_train/" + fenv.task_ids("train")[0]
    c = ix.m0_calls(ep)[0]
    a = ixf.full_anchor(ep, c["idx"])
    check("anchor resolves with sha", ixf.resolve(a)[0] is not None)
    check("anchor hash drift detected", ixf.resolve({**a, "sha": "0" * 16})[1] == "anchor_hash_drift")
    check("missing anchor detected", ixf.resolve({**a, "call_idx": 10 ** 6})[1] == "anchor_missing")


def test_gate():
    import gate
    ep = "s1_nomem_train/" + fenv.task_ids("train")[0]
    calls = [c for c in ix.m0_calls(ep) if c.get("app") not in (None, "api_docs") and c["status"] == 200]
    c = calls[0]
    a = ixf.full_anchor(ep, c["idx"])
    nodes = {
        "N1": {"id": "N1", "kind": "procedure", "app": c["app"], "apis": [c["api"]], "text": "use A then B", "status": "active",
               "source_anchors": [a]},
        "N2": {"id": "N2", "kind": "condition", "app": c["app"], "apis": [c["api"]], "text": "precondition", "status": "active",
               "source_anchors": [a]},
        "N3": {"id": "N3", "kind": "pitfall", "app": c["app"], "apis": [c["api"]], "text": "old claim", "status": "superseded",
               "superseded_by": "N1", "source_anchors": [a]},
        "N4": {"id": "N4", "kind": "condition", "app": c["app"], "apis": ["no_such_api"], "text": "bad", "status": "active",
               "source_anchors": [a]},
    }
    rels = [{"from": "N1", "to": "N2", "kind": "requires"}, {"from": "N1", "to": "N3", "kind": "corrects"}]
    g = gate.Gate({"nodes": list(nodes.values()), "relations": rels})
    seen = {(ep, c["idx"])}
    ok, why = g.verify_brief({"claim": "x", "node_ids": ["N1"], "source_anchors": [a]}, seen)
    check("gate: requires closure co-delivered", ok is not None and [n["id"] for n in ok["closure"]] == ["N2"], (ok, why))
    ok, why = g.verify_brief({"claim": "x", "node_ids": ["N3"], "source_anchors": [a]}, seen)
    check("gate: superseded node replaced by successor", ok is not None and ok["node_ids"] == ["N1"] and "superseded" in ok["notes"][0], (ok, why))
    ok, why = g.verify_brief({"claim": "x", "node_ids": ["N4"], "source_anchors": [a]}, seen)
    check("gate: endpoint not in current docs withheld", ok is None and why == "endpoint_not_in_docs", why)
    ok, why = g.verify_brief({"claim": "x", "node_ids": ["N1"], "source_anchors": [{**a, "sha": "f" * 16}]}, seen)
    check("gate: hash drift withheld", ok is None and why == "anchor_hash_drift", why)
    ok, why = g.verify_brief({"claim": "x", "node_ids": [], "source_anchors": [a]}, set())
    check("gate: anchor not returned by any tool withheld", ok is None and why == "anchor_not_from_tools", why)
    ok, why = g.verify_brief({"claim": "x", "node_ids": [], "source_anchors": [{"episode": "82e2fac_1", "call_idx": 3, "sha": "ab"}]}, seen)
    check("gate: malformed episode withheld (no crash)", ok is None and why == "anchor_malformed", why)
    ok, why = g.verify_brief({"claim": "call apis.amazon.no_such_api", "node_ids": [], "source_anchors": [a]}, seen)
    check("gate: claim mentioning unknown endpoint withheld", ok is None and why == "endpoint_not_in_docs", why)


def test_gate_v2():
    """Full v2 relevance gate + semantic verifier (semantic verifier stubbed: $0)."""
    import gate
    ep = "s1_nomem_train/" + fenv.task_ids("train")[0]
    calls = [c for c in ix.m0_calls(ep) if c.get("app") not in (None, "api_docs", "supervisor") and c["status"] == 200]
    c = calls[0]
    a = ixf.full_anchor(ep, c["idx"])
    seen = {(ep, c["idx"])}
    g = gate.Gate({"nodes": [], "relations": []})
    yes = lambda claim, raw: (True, "supported", 0.0)  # noqa: E731
    no = lambda claim, raw: (False, "over-generalizes beyond cited calls", 0.0)  # noqa: E731
    # 476b213_2 regression (v1 delivered this on a read-only question task): write endpoint, bare api name, query task
    claim = ("payment_card_id values only come from amazon.show_payment_cards, and place_order needs payment_card_id + "
             "address_id + access_token; orders/history show which card was used")
    tgt = {("amazon", "show_payment_cards"), ("amazon", "show_orders")}
    d, why, _ = g.verify_brief_v2({"claim": claim, "source_anchors": [a]}, seen, tgt, True, semantic=yes)
    check("gate v2: write-endpoint claim withheld on query task (476b213_2)", d is None and why == "write_claim_on_query_task", why)
    d, why, _ = g.verify_brief_v2({"claim": "call apis.amazon.place_order(payment_card_id=...) last", "source_anchors": [a]},
                                  seen, {("amazon", "place_order")}, True, semantic=yes)
    check("gate v2: explicit write endpoint withheld on query task even if targeted", why == "write_claim_on_query_task", why)
    d, why, _ = g.verify_brief_v2({"claim": "call apis.amazon.place_order(payment_card_id=...) last", "source_anchors": [a]},
                                  seen, {("amazon", "place_order")}, False, semantic=yes)
    check("gate v2: same write claim allowed on an action task", d is not None and why is None, why)
    # off-topic endpoint
    d, why, _ = g.verify_brief_v2({"claim": "apis.spotify.show_song_library returns song_id per item", "source_anchors": [a]},
                                  seen, {("amazon", "show_orders")}, False, semantic=yes)
    check("gate v2: off-topic endpoint claim withheld", d is None and why == "off_topic_endpoint", why)
    d, why, _ = g.verify_brief_v2({"claim": "be careful and double-check everything", "source_anchors": [a]},
                                  seen, {("amazon", "show_orders")}, False, semantic=yes)
    check("gate v2: claim referencing no app.api withheld as off-topic", d is None and why == "off_topic_endpoint", why)
    # 3ab5b8b_3 regression: over-generalized claim rejected by the semantic verifier
    claim3 = ("If liked-album song_ids look thin, union song ids from three overlapping sources before downloading: "
              "show_song_library items' song_id, show_album_library items' song_ids[], show_playlist_library items' song_ids")
    tgt3 = {("spotify", "show_liked_albums"), ("spotify", "show_album_library"), ("spotify", "download_song")}
    got = {}
    def no_rec(claim, raw):
        got["raw"] = raw
        return no(claim, raw)
    d, why, info = g.verify_brief_v2({"claim": "apis.spotify.show_album_library: " + claim3, "source_anchors": [a]}, seen,
                                     tgt3, False, semantic=no_rec)
    check("gate v2: over-generalized claim rejected by semantic verifier (3ab5b8b_3)",
          d is None and why == "semantic_unsupported" and "over-generalizes" in info.get("sem_why", ""), (why, info))
    check("gate v2: semantic verifier sees the exact raw cited M0 call", len(got.get("raw", [])) == 1
          and got["raw"][0].startswith(f"{c['app']}.{c['api']}(") and f"status {c['status']}" in got["raw"][0], got)
    def boom(claim, raw):
        raise RuntimeError("gateway down")
    d, why, info = g.verify_brief_v2({"claim": f"apis.{c['app']}.{c['api']}() works", "source_anchors": [a]}, seen,
                                     {(c["app"], c["api"])}, False, semantic=boom)
    check("gate v2: semantic verifier error -> fail-closed", d is None and why == "semantic_unsupported", (why, info))
    stub = lambda content: (lambda msgs, tag, extra: {"content": content, "cost_usd": 0.0})  # noqa: E731
    r1 = gate.semantic_check("x", ["y"], {}, chat=stub("I think it is fine"))
    r2 = gate.semantic_check("x", ["y"], {}, chat=stub('{"supported": "yes"}'))
    r3 = gate.semantic_check("x", ["y"], {}, chat=stub('```json\n{"supported": true, "why": "matches response"}\n```'))
    r4 = gate.semantic_check("x", ["y"], {}, chat=stub('{"supported": false, "why": "extrapolates"}'))
    check("semantic_check: parse error -> NOT supported (fail-closed)", r1[:2] == (False, "parse_fail") and r2[:2] == (False, "parse_fail"),
          (r1, r2))
    check("semantic_check: explicit verdicts parsed", r3[0] is True and r4[0] is False, (r3, r4))
    # valid supported claim passes cleanly
    d, why, info = g.verify_brief_v2({"claim": f"apis.{c['app']}.{c['api']}() returned 200 with these args", "source_anchors": [a]},
                                     seen, {(c["app"], c["api"])}, False, semantic=yes)
    check("gate v2: valid supported, on-topic claim passes cleanly", d is not None and why is None and info.get("sem_why") == "supported",
          (why, info))
    d, why, _ = g.verify_brief_v2({"claim": f"apis.{c['app']}.{c['api']}() ok", "source_anchors": [{**a, "sha": "0" * 16}]},
                                  seen, {(c["app"], c["api"])}, False, semantic=yes)
    check("gate v2: deterministic anchor checks still run first", why == "anchor_hash_drift", why)


def test_triggers_v2():
    """Full v2 trigger selectivity: only 4xx (error) and write_prep start a branch; task_start / new_app suppressed."""
    import arms_full
    arm = arms_full.load_arm("full2", "tc60", "full_unit_v2", 0, "train")
    arm.ctx = {"task_id": "unit", "instruction": "unit"}
    sub = []
    arm._submit = lambda t: sub.append(t["kind"])
    for k in ("task_start", "new_app", "error", "write_prep"):
        arm._trigger(k, "d", 1, [], endpoint=("amazon", "show_orders"))
    check("v2 triggers: only error + write_prep submitted", sub == ["error", "write_prep"], sub)
    check("v2 triggers: task_start/new_app counted as suppressed",
          dict(arm.log["branch_triggers_suppressed"]) == {"task_start": 1, "new_app": 1}, arm.log["branch_triggers_suppressed"])
    v1 = arms_full.load_arm("full", "tc60", "full_unit_v1", 0, "train")
    v1.ctx = arm.ctx
    sub.clear()
    v1._submit = lambda t: sub.append(t["kind"])
    for k in ("task_start", "new_app", "error", "write_prep"):
        v1._trigger(k, "d", 1, [])
    check("v1 arm unchanged: all four triggers submitted", sub == ["task_start", "new_app", "error", "write_prep"], sub)


def test_m0_crash_recording():
    from appworld import AppWorld
    from m0_full import M0RecorderFull
    tid = fenv.task_ids("train")[0]
    with AppWorld(task_id=tid, experiment_name="full_unit_m0", random_seed=100, raise_on_extra_parameters=True) as world:
        rec = M0RecorderFull(world)
        out, s, e = rec.execute("print(apis.amazon.search_product_types(query='chair'))\n")
        out2, s2, e2 = rec.execute("print(apis.api_docs.show_app_descriptions())\n")
        n_official = len(world.requester.requests)
    check("M0 crash: official tracker counted the crashed call", e - s == 1, (s, e, out[:200]))
    check("M0 crash: M0 recorded it (idx 1:1, status None, exception kept)",
          len(rec.calls) == n_official and all(c["idx"] == i for i, c in enumerate(rec.calls)) and rec.calls[0]["status"] is None
          and "exception" in rec.calls[0], json.dumps(rec.calls[:1], default=str)[:400])


if __name__ == "__main__":
    test_handle_flow()
    test_resolve()
    test_gate()
    test_gate_v2()
    test_triggers_v2()
    test_m0_crash_recording()
    bad = [n for n, ok in OK if not ok]
    print(f"{len(OK) - len(bad)}/{len(OK)} passed")
    sys.exit(1 if bad else 0)
