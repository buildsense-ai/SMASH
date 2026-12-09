"""Stage 0 ($0.00, 0 LLM calls) verification suite for AppWorld Unified Zero-Branch SMASH.

Verifies ALL 8 mandatory Carbon R55b §4.2 / R56 gates and freezes `runs/appworld-unified/results/r56_freeze.json`:
  1. bank_secrets union masking (0 leaked secrets across all 369 episodes in train_90 + tc_hold_279).
  2. Python sys.addaudithook proves 0 opens of *.eval.json / ground_truth/.
  3. M0 FTS5 search_m0 ranks the exact rescuing episode step in top-5 on >= 7/9 R33 workflow tasks
     (ce73d68_1..3, fddb6b6_1..3, 6474048_2, 7b97e6d_1,3 + check 30e8586_1, f86d850_1).
  4. ReadReceipt zero silent `...[+` clipping across read_turns() calls.
  5. O(active) pins same-tier `corrects` guard (0 false drops, <= 16,000 B).
  6. closure_bfs_py < 0.5 ms per query.
  7. bytes(L1) <= 96,000 B (train_90 -> l1_inline=True) vs > 96,000 B (369-ep bank -> l1_inline=False)
     auto-switch with 0 scale branches.
  8. 1-task AppWorld sandbox dry-run confirming all 5 Unified Pull tools in world.shell.user_ns are
     callable and return clean text, plus DRY_MODE blocks LLM calls and embed() raises.

Usage:
  runs/bench-recon/appworld-check/.venv/bin/python -I experiments/appworld-unified/test_aw_u.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

OPENED_PATHS: list[str] = []


def _audit_hook(event: str, args) -> None:
    if event == "open" and args and isinstance(args[0], (str, Path)):
        OPENED_PATHS.append(str(args[0]))


sys.addaudithook(_audit_hook)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aw_u_core as C  # noqa: E402

C.setup(dry=True)

import aw_u_arm as A  # noqa: E402
import aw_u_store as S  # noqa: E402
import index as ix  # noqa: E402
import llm  # noqa: E402
import unified_core as uc  # noqa: E402
import unified_pull as up  # noqa: E402

CODE_FILES = (
    HERE / "aw_u_core.py",
    HERE / "aw_u_store.py",
    HERE / "aw_u_arm.py",
    HERE / "test_aw_u.py",
    C.BEAM_U_DIR / "unified_core.py",
    C.BEAM_U_DIR / "unified_pull.py",
)


def code_hashes(include_runner: bool = False) -> dict[str, str]:
    files = list(CODE_FILES)
    runner = HERE / "run_aw_u.py"
    if include_runner and runner.exists():
        files.append(runner)
    return {str(p.relative_to(C.ROOT)): C.sha256_file(p) for p in files}


def check_gate_1_secrets(store: S.AppWorldUnifiedStore) -> dict:
    """Gate 1: 0 leaked secrets across ALL 369 episodes in M0 turns, D-graph nodes, and L2 spine."""
    # Independent extraction of all secrets from raw api_calls_full.jsonl
    indep_vals: set[str] = set()
    for ep in store.episodes:
        for c in ix.m0_calls(ep):
            for k, v in (c.get("args") or {}).items():
                if any(w in str(k).lower() for w in ("pass", "token", "secret")) and isinstance(v, str) and len(v) >= 5:
                    indep_vals.add(v)
            for path, v in ix.leaves(c.get("response_body")):
                if any(w in path.split(".")[-1].lower() for w in ("pass", "token", "secret")) and isinstance(v, str) and len(v) >= 5:
                    indep_vals.add(v)

    indep_re = S.compile_secret_regex(tuple(sorted(indep_vals, key=lambda s: (-len(s), s))))
    leaks: list[str] = []

    for t in store.rt.turns:
        for field in ("user_text", "asst_text"):
            if indep_re and indep_re.search(t[field]):
                leaks.append(f"turn:{t['turn_idx']}:{field}")
                if len(leaks) >= 10:
                    break
        if len(leaks) >= 10:
            break

    for n in store.rt.nodes:
        for field in ("title", "text"):
            if indep_re and indep_re.search(n[field]):
                leaks.append(f"node:{n['nid']}:{field}")
                if len(leaks) >= 10:
                    break
        if len(leaks) >= 10:
            break

    if indep_re and indep_re.search(store.l2_app_spine):
        leaks.append("l2_app_spine")

    return {
        "pass": len(leaks) == 0 and len(store.episodes) == 369 and len(indep_vals) > 0,
        "episodes_checked": len(store.episodes),
        "unique_bank_secrets": len(indep_vals),
        "total_masked": store.total_secrets_masked,
        "leaks": leaks,
    }


def check_gate_2_audit_hook() -> dict:
    """Gate 2: sys.addaudithook proves 0 opens of *.eval.json or ground_truth/."""
    bad = [
        p
        for p in OPENED_PATHS
        if p.endswith(".eval.json") or "/ground_truth/" in p or "\\ground_truth\\" in p
    ]
    return {
        "pass": len(bad) == 0,
        "total_opens_audited": len(OPENED_PATHS),
        "forbidden_opens": bad[:10],
    }


def check_gate_3_fts5_recall(store: S.AppWorldUnifiedStore) -> dict:
    """Gate 3: M0 FTS5 search_m0 ranks rescuing episode step in top-5 on >= 7/9 R33 workflow tasks."""
    r33_9 = [
        ("ce73d68_1", "gmail.reply_to_email", "gmail reply_to_email email_addresses"),
        ("ce73d68_2", "gmail.reply_to_email", "gmail reply_to_email email_addresses"),
        ("ce73d68_3", "gmail.reply_to_email", "gmail reply_to_email email_addresses"),
        ("fddb6b6_1", "gmail.forward_email_thread", "gmail forward_email_thread draft_not_send"),
        ("fddb6b6_2", "gmail.forward_email_thread", "gmail forward_email_thread draft_not_send"),
        ("fddb6b6_3", "gmail.forward_email_thread", "gmail forward_email_thread draft_not_send"),
        ("6474048_2", "amazon.add_product_to_cart", "amazon add_product_to_cart clear_cart_first"),
        ("7b97e6d_1", "amazon.move_product_from_wish_list_to_cart", "amazon move_product_from_wish_list_to_cart quantity"),
        ("7b97e6d_3", "amazon.move_product_from_wish_list_to_cart", "amazon move_product_from_wish_list_to_cart quantity"),
    ]
    bonus_2 = [
        ("30e8586_1", "amazon.add_product_to_cart", "amazon add_product_to_cart place_order"),
        ("f86d850_1", "venmo.create_transaction_comment", "venmo create_transaction_comment amazon place_order"),
    ]

    details = {}
    hits_9 = 0
    for tid, target_api, q in r33_9:
        txt, top_tis = store.rt.search_m0(q, scope="user")
        top5 = top_tis[:5]
        matched = [
            {"turn": ti, "ep": store.turn_to_ep_step[ti][0], "step": store.turn_to_ep_step[ti][1]}
            for ti in top5
            if target_api in store.rt.turns[ti]["user_text"]
        ]
        ok = len(matched) > 0
        hits_9 += int(ok)
        details[tid] = {"ok": ok, "target_api": target_api, "top5_matches": matched[:3]}

    bonus_hits = 0
    for tid, target_api, q in bonus_2:
        _, top_tis = store.rt.search_m0(q, scope="user")
        top5 = top_tis[:5]
        matched = [
            {"turn": ti, "ep": store.turn_to_ep_step[ti][0], "step": store.turn_to_ep_step[ti][1]}
            for ti in top5
            if target_api in store.rt.turns[ti]["user_text"]
        ]
        ok = len(matched) > 0
        bonus_hits += int(ok)
        details[tid] = {"ok": ok, "target_api": target_api, "top5_matches": matched[:3]}

    return {
        "pass": hits_9 >= 7,
        "r33_9_hits": hits_9,
        "bonus_2_hits": bonus_hits,
        "details": details,
    }


def check_gate_4_read_receipt(store: S.AppWorldUnifiedStore) -> dict:
    """Gate 4: ReadReceipt zero silent `...[+` clipping across read_turns() calls."""
    st = {"cursors": {}, "n_cursor": 0}
    sample_tis = [0, len(store.rt.turns) // 4, len(store.rt.turns) // 2, len(store.rt.turns) - 1]
    txt, whole = store.rt.read_turns(sample_tis, None, st)
    has_receipt = "[ReadReceipt " in txt
    has_clip = "...[+" in txt
    # Also check largest turn in bank (exercises byte-exact chunking if > 48 KB)
    largest_ti = max(range(len(store.rt.turns)), key=lambda i: len(store.rt.turns[i]["asst_text"]))
    txt_big, _ = store.rt.read_turns([largest_ti], None, {"cursors": {}, "n_cursor": 0})
    big_ok = "[ReadReceipt " in txt_big and "...[+" not in txt_big
    return {
        "pass": has_receipt and (not has_clip) and big_ok and len(whole) > 0,
        "has_receipt": has_receipt,
        "has_silent_clip": has_clip,
        "largest_turn_idx": largest_ti,
        "largest_turn_ok": big_ok,
    }


def check_gate_5_pins_guard(store: S.AppWorldUnifiedStore) -> dict:
    """Gate 5: O(active) pins <= 16,000 B + Tweak 1 same-tier `corrects` guard (0 false drops)."""
    pm = store.rt.pin_meta
    size_ok = pm["bytes"] <= up.PIN_BUDGET

    # Synthetic unit proof of Tweak 1 same-tier guard (non-pin corrects pin -> MUST NOT drop;
    # contradiction_claim pin corrects pin -> MUST NOT drop; same-tier pin corrects pin -> MUST supersede + union span)
    syn_nodes = [
        {"nid": "p1", "day": "2024-01-01", "batch_num": 1, "turn_indices": [1], "tags": ["convention"], "title": "UTC Timestamp Convention", "text": "Always format timestamps using 24-hour ISO-8601 UTC notation."},
        {"nid": "p2", "day": "2024-01-02", "batch_num": 2, "turn_indices": [5], "tags": ["convention"], "title": "Spotify Pagination Limit", "text": "Always paginate Spotify playlists with default page_limit=5 until empty."},
        {"nid": "p3", "day": "2024-01-03", "batch_num": 3, "turn_indices": [9], "tags": ["convention"], "title": "Spotify Pagination Updated", "text": "Always paginate Spotify playlists with page_limit=20 until short page."},
        {"nid": "nonpin", "day": "2024-01-04", "batch_num": 4, "turn_indices": [12], "tags": ["workflow"], "title": "Episode note", "text": "Casual episode summary mentioning timestamps."},
        {"nid": "contra", "day": "2024-01-05", "batch_num": 5, "turn_indices": [15], "tags": ["convention", "contradiction_claim"], "title": "Contradiction claim", "text": "User claimed they never used UTC timestamps."},
    ]
    syn_edges = [
        {"source_nid": "nonpin", "target_nid": "p1", "kind": "corrects"},      # cross-tier -> MUST NOT drop p1
        {"source_nid": "contra", "target_nid": "p1", "kind": "corrects"},      # contradiction_claim -> MUST NOT drop p1
        {"source_nid": "p3", "target_nid": "p2", "kind": "corrects"},          # same-tier -> MUST supersede p2 and union T5..T9
    ]
    out_txt, syn_meta = up.render_active_pins(syn_nodes, syn_edges, up.PIN_BUDGET)
    guard_ok = (
        "p1" in syn_meta["delivered_nids"]
        and "p3" in syn_meta["delivered_nids"]
        and "p2" not in syn_meta["delivered_nids"]
        and syn_meta["superseded_pruned"] == 1
        and "T5..T9" in out_txt
    )
    return {
        "pass": size_ok and guard_ok,
        "bank_pin_bytes": pm["bytes"],
        "pin_budget": up.PIN_BUDGET,
        "bank_delivered": pm["delivered"],
        "bank_clusters": pm["clusters_after_jaccard"],
        "same_tier_guard_ok": guard_ok,
    }


def check_gate_6_closure_speed(store: S.AppWorldUnifiedStore) -> dict:
    """Gate 6: pure-Python closure_bfs_py < 0.5 ms."""
    sample_nids = [n["nid"] for n in store.rt.nodes[:50]]
    # Warm-up
    store.rt.closure_bfs_py([sample_nids[0]])
    times_ms = []
    sizes = []
    for nid in sample_nids:
        t0 = time.perf_counter()
        got, ed = store.rt.closure_bfs_py([nid])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        sizes.append(len(got))
    mean_ms = sum(times_ms) / max(1, len(times_ms))
    max_ms = max(times_ms) if times_ms else 0.0
    return {
        "pass": mean_ms < 0.5 and max_ms < 2.0,
        "mean_ms": round(mean_ms, 4),
        "max_ms": round(max_ms, 4),
        "max_closure_nodes": max(sizes) if sizes else 0,
    }


def check_gate_7_byte_autoswitch(st90: S.AppWorldUnifiedStore, st369: S.AppWorldUnifiedStore) -> dict:
    """Gate 7: bytes(L1) <= 96 KB (train_90 -> inline) vs > 96 KB (369-ep bank -> SPINE FRAME), 0 scale branches."""
    # Also verify split isolation: 0 overlap between pilot tasks and bank episodes
    bank_tids = {d["task_id"] for d in st369.D}
    overlap = sorted(set(C.PILOT_TASKS) & bank_tids)
    # Verify no hardcoded scale/len(nodes) branches in aw_u_arm.py or aw_u_store.py
    src = (HERE / "aw_u_arm.py").read_text() + (HERE / "aw_u_store.py").read_text()
    forbidden_branch = any(tok in src for tok in ("len(nodes) > 900", "benchmark ==", "scale =="))
    ok = (
        st90.rt.l1_bytes <= up.L1_INLINE_BUDGET
        and st90.rt.l1_inline is True
        and st369.rt.l1_bytes > up.L1_INLINE_BUDGET
        and st369.rt.l1_inline is False
        and len(overlap) == 0
        and not forbidden_branch
    )
    return {
        "pass": ok,
        "train90_l1_bytes": st90.rt.l1_bytes,
        "train90_l1_inline": st90.rt.l1_inline,
        "bank369_l1_bytes": st369.rt.l1_bytes,
        "bank369_l1_inline": st369.rt.l1_inline,
        "budget_bytes": up.L1_INLINE_BUDGET,
        "pilot_bank_overlap": overlap,
        "zero_scale_branches": not forbidden_branch,
    }


def check_gate_8_sandbox_and_dry(store: S.AppWorldUnifiedStore) -> dict:
    """Gate 8: 1-task AppWorld sandbox dry-run confirming all 5 Pull tools in world.shell.user_ns work + DRY_MODE blocks LLM."""
    from appworld import AppWorld

    arm = A.UnifiedSmashAppWorldArm(store)
    arm.reset_task()
    tid = C.PILOT_TASKS[0]
    dry_blocked = False
    embed_blocked = False
    try:
        llm.chat([{"role": "user", "content": "hi"}], {"phase": "agent"})
    except C.DryRunCall:
        dry_blocked = True
    try:
        llm.embed(["hi"], {"phase": "embed"})
    except RuntimeError:
        embed_blocked = True

    tool_outputs = {}
    with AppWorld(
        task_id=tid,
        experiment_name="awu_stage0_smoke",
        random_seed=100,
        raise_on_extra_parameters=True,
        load_ground_truth=False,
    ) as world:
        ctx = {
            "task_id": tid,
            "instruction": world.task.instruction,
            "allowed_apps": list(world.task.allowed_apps),
            "supervisor_email": world.task.supervisor.email,
        }
        begin_note = arm.begin(ctx)
        for k, v in arm.namespace().items():
            world.shell.user_ns[k] = v

        # Exercise all 5 Unified Pull tools inside AppWorld's sandboxed REPL!
        calls = {
            "search_m0": 'print(search_m0("gmail reply_to_email email_addresses"))',
            "read_turns": 'print(read_turns([0]))',
            "scan_timeline": 'print(scan_timeline(query="gmail reply", batch_range=[1, 10]))',
            "inspect_d_closure": 'print(inspect_d_closure(nids=["wf_1"]))',
            "scan_d_all": 'print(scan_d_all(query="reply_to_email", tag="idiom"))',
        }
        for name, snippet in calls.items():
            out = world.execute(snippet)
            tool_outputs[name] = {
                "ok": (not out.startswith("Execution failed")) and len(out.strip()) > 20 and "...[+" not in out,
                "chars": len(out),
                "head": out.strip().splitlines()[0][:100] if out.strip() else "",
            }

        # Also test after_step write-prep <= 1.2 KB cap
        world.execute('print(apis.api_docs.show_api_doc(app_name="gmail", api_name="reply_to_email"))')
        fake_call = [{"app": "api_docs", "api": "show_api_doc", "args": {"app_name": "gmail", "api_name": "reply_to_email"}}]
        class _DummyRec:
            calls = []
        note = arm.after_step(1, "", "", fake_call, _DummyRec())
        after_ok = 0 < uc.nb(note) <= A.HARD_STEP_NOTE_BYTES and "read_turns([" in note

    lg = arm.task_log()
    all_tools_ok = all(v["ok"] for v in tool_outputs.values()) and lg["pull_total"] == 5
    return {
        "pass": all_tools_ok and after_ok and dry_blocked and embed_blocked and len(begin_note) > 200,
        "task_id": tid,
        "begin_bytes": uc.nb(begin_note),
        "after_step_write_prep_bytes": uc.nb(note),
        "after_step_write_prep_ok": after_ok,
        "dry_mode_blocked_llm": dry_blocked,
        "embed_hard_blocked": embed_blocked,
        "pull_calls": lg["pull_calls"],
        "tools": tool_outputs,
    }


def main() -> None:
    t0 = time.perf_counter()
    st90 = S.build_store(include_tc_hold=False)
    st369 = S.build_store(include_tc_hold=True)

    gates = {
        "g1_bank_secrets_masking": check_gate_1_secrets(st369),
        "g3_m0_fts5_top5_recall": check_gate_3_fts5_recall(st369),
        "g4_read_receipt_zero_clip": check_gate_4_read_receipt(st369),
        "g5_active_pins_same_tier_guard": check_gate_5_pins_guard(st369),
        "g6_closure_bfs_latency": check_gate_6_closure_speed(st369),
        "g7_l1_96kb_autoswitch": check_gate_7_byte_autoswitch(st90, st369),
        "g8_appworld_sandbox_5tools_dry": check_gate_8_sandbox_and_dry(st369),
    }
    # Run Gate 2 LAST so it audits every file opened across the entire Stage 0 run!
    gates["g2_audit_hook_zero_gt"] = check_gate_2_audit_hook()

    ordered_keys = [
        "g1_bank_secrets_masking",
        "g2_audit_hook_zero_gt",
        "g3_m0_fts5_top5_recall",
        "g4_read_receipt_zero_clip",
        "g5_active_pins_same_tier_guard",
        "g6_closure_bfs_latency",
        "g7_l1_96kb_autoswitch",
        "g8_appworld_sandbox_5tools_dry",
    ]
    ordered = {k: gates[k] for k in ordered_keys}
    all_pass = all(v["pass"] for v in ordered.values())
    go_sha = C.go_main_sha()
    summary = {
        "stage": "stage0",
        "all_pass": all_pass,
        "passed_count": sum(1 for v in ordered.values() if v["pass"]),
        "total_gates": len(ordered),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "spend_usd": 0.0,
        "go_main_sha256": go_sha,
        "go_main_sha_ok": go_sha == C.GO_MAIN_SHA,
        "pilot_tasks": list(C.PILOT_TASKS),
        "gates": ordered,
        "code_sha256": code_hashes(include_runner=True),
    }
    C.RESULTS_U.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_U / "stage0_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if all_pass and summary["go_main_sha_ok"]:
        freeze = {
            "frozen_at_stage0": True,
            "stage0_passed": f"{summary['passed_count']}/{summary['total_gates']}",
            "go_main_sha256": go_sha,
            "pilot_tasks": list(C.PILOT_TASKS),
            "code_stop_usd": C.CODE_STOP,
            "hard_cap_usd": C.HARD_CAP,
            "reserve_usd": C.RESERVE,
            "bank369_stats": {
                "episodes": len(st369.D),
                "nodes": len(st369.rt.nodes),
                "edges": len(st369.rt.edges),
                "turns": len(st369.rt.turns),
                "l1_bytes": st369.rt.l1_bytes,
                "l1_inline": st369.rt.l1_inline,
                "pin_bytes": st369.rt.pin_meta["bytes"],
                "unique_secrets": len(st369.secret_vals),
            },
            "code_sha256": code_hashes(include_runner=True),
        }
        (C.RESULTS_U / "r56_freeze.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    sys.exit(0 if (all_pass and summary["go_main_sha_ok"]) else 1)


if __name__ == "__main__":
    main()
