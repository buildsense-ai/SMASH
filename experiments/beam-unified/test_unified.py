"""Comprehensive $0 offline unit & cross-scale verification suite for experiments/beam-unified.

Run with either:
  python3 -m unittest -v experiments/beam-unified/test_unified.py
  python3 experiments/beam-unified/test_unified.py

Strictly $0: zero LLM/API calls (LEDGER.dry is always True).
Cached-data tests run against all locally present 100K, 500K, 1M, and 10M diaries/datasets in
`runs/`, skipping gracefully only if a local cache path is absent.
"""
from __future__ import annotations

import ast
import json
import re
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import unified_core as C  # noqa: E402
import unified_pull as P  # noqa: E402

C.LEDGER.dry = True

# Local cache paths (read-only; tests skip gracefully if absent)
DATA_100K = ROOT / "runs" / "cleaning-ablation" / "beam_100k.json"
DATA_500K = ROOT / "runs" / "beam-scale" / "beam_500k.json"
DATA_1M = ROOT / "runs" / "beam-scale" / "beam_1m.json"
DATA_10M = ROOT / "runs" / "beam-v2" / "raw" / "beam_10m.json"

DIARY_100K_DIR = ROOT / "runs" / "beam-catslog" / "diary"
DIARY_500K_DIR = ROOT / "runs" / "beam-scale" / "diary" / "500k"
DIARY_1M_DIR = ROOT / "runs" / "beam-scale" / "diary" / "1m"
DIARY_10M_DIR = ROOT / "runs" / "beam-r51-10m" / "diary" / "10m"


def _make_synthetic_conv(n_batches: int = 4, turns_per_batch: int = 4) -> tuple[dict, dict]:
    """Create a minimal deterministic conversation + diary fixture for offline unit tests."""
    chat = []
    nodes = []
    mid = 1
    t_idx = 0
    for b in range(1, n_batches + 1):
        batch_msgs = []
        day = f"2024-03-{b:02d}"
        for k in range(turns_per_batch):
            u_text = (
                f"Batch {b} turn {k}: working on ui db ci with 300ms latency and 14 tasks at 85% completion."
                if k == 0
                else f"Batch {b} turn {k}: updating service pipeline milestone v{b}.{k}."
            )
            a_text = f"Assistant guidance for batch {b} turn {k} covering Redis and Milvus 2.3.{k}."
            batch_msgs.append({"id": mid, "role": "user", "content": u_text, "time_anchor": f"March {b}, 2024"})
            mid += 1
            batch_msgs.append({"id": mid, "role": "assistant", "content": a_text, "time_anchor": f"March {b}, 2024"})
            mid += 1
            nodes.append(
                {
                    "nid": f"d{b}_e{k}",
                    "day": day,
                    "batch_num": b,
                    "turn_indices": [t_idx],
                    "msg_ids": [mid - 2, mid - 1],
                    "title": f"Milestone B{b}.{k} (300ms)",
                    "text": f"[User] {u_text}",
                    "tags": ["architecture"] if k > 0 else ["feature"],
                }
            )
            t_idx += 1
        chat.append(batch_msgs)

    conv = {
        "conversation_id": "999",
        "chat": chat,
        "probing_questions": {
            "information_extraction": [
                {
                    "question": "What was the latency in ms and how many tasks were at 85%?",
                    "rubric": ["300ms", "14 tasks"],
                    "ideal_answer": "300ms and 14 tasks",
                    "source_chat_ids": [1],
                }
            ]
        },
    }
    diary = {"nodes": nodes, "edges": []}
    return conv, diary


class TestZeroBranchAndContracts(unittest.TestCase):
    def test_zero_scale_branches_in_source(self) -> None:
        """Verify 0 scale branches, 0 node-count switches, and 0 conv-ID special-casing in executable code."""
        scale_literals = {"100k", "500k", "1m", "10m"}
        for fname in ("unified_core.py", "unified_pull.py"):
            src = (HERE / fname).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    self.assertNotIn(
                        node.id,
                        {"HIER_NODE_THRESHOLD", "scale"},
                        f"Forbidden scale identifier {node.id!r} in {fname}:{getattr(node, 'lineno', '?')}",
                    )
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(
                        node.attr,
                        {"hier", "scale"},
                        f"Forbidden scale attribute .{node.attr} in {fname}:{getattr(node, 'lineno', '?')}",
                    )
                if isinstance(node, ast.Compare):
                    for comp in [node.left, *node.comparators]:
                        if isinstance(comp, ast.Constant):
                            if isinstance(comp.value, str):
                                self.assertNotIn(
                                    comp.value.lower(),
                                    scale_literals,
                                    f"Forbidden scale comparison {comp.value!r} in {fname}:{node.lineno}",
                                )
                            elif comp.value == 900:
                                self.fail(f"Forbidden 900-node threshold comparison in {fname}:{node.lineno}")

    def test_frozen_main_go_sha256(self) -> None:
        self.assertTrue(C.go_main_ok(), f"main.go SHA-256 mismatch: {C.go_main_sha()}")

    def test_ledger_defaults_dry_zero_usd(self) -> None:
        self.assertTrue(C.LEDGER.dry)
        with self.assertRaises(C.DryRunCall):
            C.LEDGER.reserve({"model": "zai/glm-5.3-flash", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(C.LEDGER.settled(), 0.0)

    def test_prompt_contract_and_tools(self) -> None:
        flat = " ".join(P.SYSTEM_UNIFIED.split())
        # Softened Rule A (never strict 'emit ONLY:')
        self.assertNotIn("emit ONLY:", flat)
        self.assertIn("emit that single sentence without adding related background facts:", flat)
        # Rule C full milestone chain + dual-clause contradiction
        self.assertIn("v1 -> v2 -> ... -> latest", flat)
        self.assertIn("backed by the multi-turn implementation evidence/code", flat)
        self.assertIn("Could you clarify which statement is correct?", flat)
        # EO named-collaborator + phase-folding
        self.assertIn("named-collaborator", flat)
        self.assertIn("fold adjacent minor updates", flat)
        # No-Step-0-Final + all 5 retrieval tools + date_diff
        self.assertIn('action="final" is disallowed at step 0', flat)
        for tool in ("read_turns", "search_m0", "inspect_d_closure", "scan_timeline", "scan_d_all", "date_diff"):
            self.assertIn(tool, P.ACTIONS)
            self.assertIn(f'"action": "{tool}"', flat)

    def test_no_step0_final_enforcement(self) -> None:
        v0 = P.make_validator(0)
        v1 = P.make_validator(1)
        final_json = json.dumps({"action": "final", "mode": "direct", "response": "answer", "supporting_chat_ids": [1]})
        tool_json = json.dumps({"action": "search_m0", "query": "latency"})
        self.assertEqual(v0(final_json), "no_step0_final")
        self.assertIsNone(v0(tool_json))
        self.assertIsNone(v1(final_json))

        # Defense-in-depth inside answer() even if a caller ignores validator at step 0
        conv, diary = _make_synthetic_conv()
        with P.Runtime(conv, diary) as rt:
            probe = C.extract_probes([conv])[0]
            calls = [
                {"content": final_json},  # step 0: must be rejected
                {"content": tool_json},   # step 1: search_m0
                {"content": final_json},  # step 2: accepted
            ]
            idx = {"k": 0}

            def fake_model(step, msgs, validator):
                rec = calls[idx["k"]]
                idx["k"] += 1
                return rec

            ans, tele = P.answer(rt, probe, fake_model)
            self.assertEqual(ans, "answer")
            self.assertEqual(tele["tools"][0], "rejected_step0_final")
            self.assertEqual(tele["tools"][1], "search_m0")
            self.assertEqual(tele["steps"], 3)


class TestThreeMicroTweaksSynthetic(unittest.TestCase):
    def test_tweak1_same_tier_supersession_guard_and_span_union(self) -> None:
        nodes = [
            {
                "nid": "d1_e0",
                "day": "2024-03-01",
                "batch_num": 1,
                "turn_indices": [5],
                "title": "24-hour time rule",
                "text": "[User] Always use 24-hour time format.",
                "tags": ["instruction"],
            },
            {
                "nid": "d2_e0",
                "day": "2024-03-02",
                "batch_num": 2,
                "turn_indices": [20],
                "title": "Upgrade dayjs v1.11.10",
                "text": "[User] Upgraded dayjs to v1.11.10.",
                "tags": ["feature"],  # non-pin! must NOT supersede d1_e0
            },
            {
                "nid": "d1_e1",
                "day": "2024-03-01",
                "batch_num": 1,
                "turn_indices": [7],
                "title": "User preference for dark UI",
                "text": "[User] Strong preference for dark mode.",
                "tags": ["preference"],
            },
            {
                "nid": "d3_e0",
                "day": "2024-03-03",
                "batch_num": 3,
                "turn_indices": [30],
                "title": "Contradiction claim",
                "text": "[User] Claimed never preferring dark mode.",
                "tags": ["preference", "contradiction_claim"],  # contradiction_claim! must NOT supersede d1_e1
            },
            {
                "nid": "d1_e2",
                "day": "2024-03-01",
                "batch_num": 1,
                "turn_indices": [10],
                "title": "Bullet summary rule",
                "text": "[User] Always respond in 3 bullets.",
                "tags": ["instruction"],
            },
            {
                "nid": "d4_e0",
                "day": "2024-03-04",
                "batch_num": 4,
                "turn_indices": [40],
                "title": "Updated bullet summary rule",
                "text": "[User] Always respond in 5 bullets instead.",
                "tags": ["instruction"],  # same-tier pin! MUST supersede d1_e2 and union T10..T40
            },
            {
                "nid": "d4_e1",
                "day": "2024-03-04",
                "batch_num": 4,
                "turn_indices": [42],
                "title": "Likes green tea",
                "text": "[User] Enjoys matcha.",
                "tags": ["preference"],  # passive preference -> [PREF] on L1
            },
        ]
        edges = [
            {"kind": "corrects", "source_nid": "d2_e0", "target_nid": "d1_e0"},
            {"kind": "corrects", "source_nid": "d3_e0", "target_nid": "d1_e1"},
            {"kind": "corrects", "source_nid": "d4_e0", "target_nid": "d1_e2"},
        ]
        rendered, meta = P.render_active_pins(nodes, edges)
        self.assertIn("d1_e0", rendered, "Non-pin corrects edge must NOT drop instruction pin")
        self.assertIn("d1_e1", rendered, "contradiction_claim corrects edge must NOT drop preference pin")
        self.assertNotIn("d1_e2", rendered, "Same-tier pin corrects edge SHOULD supersede old pin")
        self.assertIn("d4_e0", rendered)
        self.assertIn("T10..T40", rendered, "Superseded pin turn span T10 must union into superseding pin d4_e0")
        self.assertEqual(meta["superseded_pruned"], 1)
        self.assertIn("d4_e1", meta["passive_pref_nids"])
        # Broadened ACTIVE_RULE_RE check
        for w in ("prefer", "prefers", "preference", "preferred"):
            self.assertIsNotNone(P.ACTIVE_RULE_RE.search(f"user {w} json"))

    def test_tweak2_byte_budgeted_inspect_d_closure(self) -> None:
        # Small diary (<= 160 KB): all_days delivered unpaged
        conv, diary = _make_synthetic_conv(n_batches=4, turns_per_batch=3)
        with P.Runtime(conv, diary) as rt:
            out_small = rt.inspect_d_closure(all_days=True, st={"question": "latency"})
            self.assertIn("one result, unpaged", out_small)
            self.assertIn("cursor=null", out_small)

        # Large diary (> 160 KB, > 3 batches): 1-page <= 48 KB stratified overview (cursor=null)
        conv_big, diary_big = _make_synthetic_conv(n_batches=10, turns_per_batch=10)
        for n in diary_big["nodes"]:
            n["text"] = "[User] " + ("Detailed engineering milestone log with Milvus and Redis metrics. " * 35)
        with P.Runtime(conv_big, diary_big) as rt_big:
            out_big = rt_big.inspect_d_closure(all_days=True, st={"question": "Milvus Redis"})
            self.assertIn("Diary stratified overview", out_big)
            self.assertIn("cursor=null", out_big)
            self.assertLessEqual(C.nb(out_big), P.DIARY_PAGE)

    def test_tweak3_fts5_tokens_and_hybrid_scan_timeline(self) -> None:
        self.assertIn("ms", P._tiered_toks("300ms delay"))
        toks = P._tiered_toks("14 tasks at 85% across ui db ci")
        for tok in ("14", "85", "ui", "db", "ci"):
            self.assertIn(tok, toks)

        conv, diary = _make_synthetic_conv(n_batches=6, turns_per_batch=4)
        with P.Runtime(conv, diary) as rt:
            res, hits = rt.search_m0("14 tasks 85 ui db")
            self.assertTrue(hits)
            self.assertIn("search_m0 top", res)

            stxt = rt.scan_timeline("300ms latency")
            self.assertLessEqual(C.nb(stxt), P.SCAN_BUDGET)
            self.assertIn("scan_timeline (hybrid):", stxt)
            self.assertIn("[T0|", stxt)

        # date_diff exact calendar arithmetic
        dd = P.date_diff("2024-03-20", "2024-04-14")
        self.assertIn("25 days = 3 weeks 4 days", dd)


class TestCrossScaleCachedDiaries(unittest.TestCase):
    """$0 cross-scale empirical verification against all locally cached 100K/500K/1M/10M diaries."""

    def test_l1_inline_separation_across_all_cached_scales(self) -> None:
        """Verify 100% of cached 100K/500K/1M diaries inline L1 (<= 96 KB) and 0/2 10M diaries inline L1."""
        checked_small = 0
        max_l1_small = 0
        for label, data_path, diary_dir in (
            ("100k", DATA_100K, DIARY_100K_DIR),
            ("500k", DATA_500K, DIARY_500K_DIR),
            ("1m", DATA_1M, DIARY_1M_DIR),
        ):
            if not (data_path.exists() and diary_dir.exists()):
                continue
            for dp in sorted(diary_dir.glob("conv_*.json")):
                d = json.loads(dp.read_text(encoding="utf-8"))
                corr = {}
                for e in d.get("edges") or []:
                    if e.get("kind") == "corrects":
                        corr.setdefault(e["source_nid"], []).append(e["target_nid"])
                _, pmeta = P.render_active_pins(d["nodes"], d.get("edges") or [])
                pref_tag = pmeta["passive_pref_nids"]
                lines = []
                for n in d["nodes"]:
                    cr = ("|corr->" + ",".join(corr[n["nid"]])) if corr.get(n["nid"]) else ""
                    pt = "[PREF] " if n["nid"] in pref_tag else ""
                    lines.append(f"[{n['nid']}|{P.node_day(n)}|B{n['batch_num']}|{P._span(n)}{cr}] {pt}{n['title']}")
                l1 = (
                    f"=== L1 DIARY SPINE (all {len(lines)} entries in turn order; one line each: "
                    f"[nid|day|batch|turn range|corr->entries it corrects] title) ===\n" + "\n".join(lines)
                )
                l1_b = C.nb(l1)
                max_l1_small = max(max_l1_small, l1_b)
                checked_small += 1
                self.assertLessEqual(
                    l1_b,
                    P.L1_INLINE_BUDGET,
                    f"{label} {dp.name} L1 exceeded 96 KB inline budget: {l1_b} B",
                )
                self.assertLessEqual(pmeta["bytes"], P.PIN_BUDGET, f"{label} {dp.name} pins exceeded 16 KB")

        if checked_small == 0:
            self.skipTest("No cached 100K/500K/1M diaries present")
        self.assertGreaterEqual(checked_small, 66)

        if DIARY_10M_DIR.exists():
            checked_10m = 0
            for cid in ("1", "2"):
                dp = DIARY_10M_DIR / f"conv_{cid}.json"
                if not dp.exists():
                    continue
                d = json.loads(dp.read_text(encoding="utf-8"))
                _, pmeta = P.render_active_pins(d["nodes"], d.get("edges") or [])
                self.assertLessEqual(pmeta["bytes"], P.PIN_BUDGET, f"10m c{cid} pins exceeded 16 KB: {pmeta['bytes']}")
                lines = [f"[{n['nid']}|{P.node_day(n)}|B{n['batch_num']}|{P._span(n)}] {n['title']}" for n in d["nodes"]]
                l1_b = C.nb("\n".join(lines))
                self.assertGreater(l1_b, P.L1_INLINE_BUDGET, f"10m c{cid} should exceed 96 KB L1 budget")
                checked_10m += 1
            self.assertEqual(checked_10m, 2)

    def test_100k_500k_1m_runtime_pins_closure_fts5_and_tools(self) -> None:
        """Verify full Runtime on cached 100K/500K/1M dev conversations:
        - L1 inline = True, pins <= 16 KB, 100% IF/PF pin parity (specifically checking the 4 R54a Tweak-1 cases)
        - closure_bfs_py < 0.5 ms mean
        - C-native FTS5 search_m0@16 recall parity/gain vs R50 (60.4% / 59.6% / 48.1%) in < 3 ms mean
        - inspect_d_closure unpaged on 100K/500K, 1-page stratified overview on 1M all_days
        - scan_timeline <= 32 KB
        """
        scale_specs = [
            ("100k", DATA_100K, DIARY_100K_DIR, ["1", "2", "3", "4", "5"], 0.604),
            ("500k", DATA_500K, DIARY_500K_DIR, ["1", "2", "3", "4", "5"], 0.596),
            ("1m", DATA_1M, DIARY_1M_DIR, ["1", "2", "3", "4", "5"], 0.481),
        ]
        any_ran = False
        for label, data_path, diary_dir, cids, r50_floor in scale_specs:
            if not (data_path.exists() and diary_dir.exists()):
                continue
            any_ran = True
            raw = {str(r["conversation_id"]): r for r in json.loads(data_path.read_text(encoding="utf-8"))}
            convs = [raw[c] for c in cids if c in raw]
            rts = {
                str(c["conversation_id"]): P.Runtime(
                    c, json.loads((diary_dir / f"conv_{c['conversation_id']}.json").read_text(encoding="utf-8"))
                )
                for c in convs
            }
            probes = C.extract_probes(convs)
            gold_map = C.gold_turns_for_convs(convs, {cid: rt.m0 for cid, rt in rts.items()})

            # 1. L1 inline, L2 present, pins <= 16 KB, inspect_d_closure byte-budgeting, scan_timeline <= 32 KB
            bfs_times_ms = []
            for cid, rt in rts.items():
                self.assertTrue(rt.l1_inline, f"{label} c{cid} must inline L1")
                self.assertIn("=== L2 MACRO-SESSION SPINE", rt.spine)
                self.assertIn("=== L1 DIARY SPINE", rt.spine)
                self.assertLessEqual(rt.pin_meta["bytes"], P.PIN_BUDGET)

                # Step-0 messages should NOT emit SPINE FRAME when L1 is inlined
                p0 = next(p for p in probes if p["conv_id"] == cid)
                msgs0 = P.step0_messages(rt, p0)
                self.assertNotIn("=== SPINE FRAME", msgs0[1]["content"])
                self.assertIn("=== QUESTION FRAME", msgs0[1]["content"])

                # inspect_d_closure(all_days=True) byte-budget check
                all_d = rt.inspect_d_closure(all_days=True, st={"question": p0["question"]})
                self.assertIn("cursor=null", all_d)
                if label in ("100k", "500k"):
                    self.assertIn("one result, unpaged", all_d, f"{label} c{cid} all_days should be unpaged")
                else:
                    self.assertIn("Diary stratified overview", all_d, f"{label} c{cid} all_days should be 1-page stratified")
                    self.assertLessEqual(C.nb(all_d), P.DIARY_PAGE)

                # scan_timeline <= 32 KB
                eo_p = next(p for p in probes if p["conv_id"] == cid and p["category"] == "event_ordering")
                stxt = rt.scan_timeline(eo_p["question"])
                self.assertLessEqual(C.nb(stxt), P.SCAN_BUDGET)

                # closure_bfs_py speed (< 0.5 ms)
                seeds = [rt.nodes[0]["nid"], rt.nodes[len(rt.nodes) // 2]["nid"]]
                t0 = time.perf_counter()
                got, _ = rt.closure_bfs_py(seeds)
                bfs_times_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertTrue(set(seeds).issubset(set(got)))

            self.assertLess(sum(bfs_times_ms) / len(bfs_times_ms), 0.5, f"{label} closure_bfs_py too slow")

            # 2. IF/PF gold-turn parity vs legacy slim_pins (100% parity: zero dropped pins!)
            legacy_hits = 0
            unified_hits = 0
            for p in probes:
                if p["category"] not in ("instruction_following", "preference_following"):
                    continue
                gturns = set(gold_map.get(p["probe_id"], []))
                if not gturns:
                    continue
                rt = rts[p["conv_id"]]
                leg_nids = {
                    n["nid"]
                    for n in rt.nodes
                    if any(t in P.INSTR_TAGS for t in P._tags(n)) or "preference" in P._tags(n)
                }
                leg_turns = {ti for n in rt.nodes if n["nid"] in leg_nids for ti in P._tis(n)}
                uni_nids = rt.pin_meta["delivered_nids"] | rt.pref_tag
                uni_turns = {ti for n in rt.nodes if n["nid"] in uni_nids for ti in P._tis(n)}
                for m in re.finditer(r"T(\d+)\.\.T(\d+)", rt.conv_block):
                    lo, hi = int(m.group(1)), int(m.group(2))
                    for gt in gturns:
                        if lo <= gt <= hi:
                            uni_turns.add(gt)
                if gturns & leg_turns:
                    legacy_hits += 1
                    self.assertTrue(
                        bool(gturns & uni_turns),
                        f"{label} {p['probe_id']} dropped a legacy IF/PF gold pin!",
                    )
                    unified_hits += 1
            self.assertEqual(unified_hits, legacy_hits, f"{label} IF/PF pin parity {unified_hits}/{legacy_hits}")

            # 3. C-native FTS5 rank_m0/search_m0@16 recall & latency (< 3 ms mean)
            recalls = []
            fts_ms = []
            for p in probes:
                gturns = set(gold_map.get(p["probe_id"], []))
                if not gturns or p["category"] == "abstention":
                    continue
                rt = rts[p["conv_id"]]
                scope = "all" if P.YOU_ASST_RE.search(p["question"]) else "user"
                t0 = time.perf_counter()
                hits = rt.rank_m0(p["question"], scope=scope, limit=P.SEARCH_M0_TOP)
                fts_ms.append((time.perf_counter() - t0) * 1000.0)
                recalls.append(len(gturns & set(hits)) / len(gturns))
            mean_recall = sum(recalls) / len(recalls)
            mean_ms = sum(fts_ms) / len(fts_ms)
            self.assertGreaterEqual(
                mean_recall,
                r50_floor,
                f"{label} FTS5 search_m0@16 recall {mean_recall:.3f} below R50 floor {r50_floor:.3f}",
            )
            self.assertLess(mean_ms, 3.0, f"{label} FTS5 rank_m0 too slow: {mean_ms:.2f} ms")
            for rt in rts.values():
                rt.close()

        if not any_ran:
            self.skipTest("No cached 100K/500K/1M raw datasets present")

    def test_10m_cached_runtime_invariants(self) -> None:
        """Verify 10M c1 & c2 cached diaries on the exact same zero-branch Runtime."""
        if not (DATA_10M.exists() and (DIARY_10M_DIR / "conv_1.json").exists()):
            self.skipTest("Cached 10M dataset/diaries not present")
        raw = {str(r["conversation_id"]): r for r in json.loads(DATA_10M.read_text(encoding="utf-8"))}
        for cid in ("1", "2"):
            dp = DIARY_10M_DIR / f"conv_{cid}.json"
            if not dp.exists() or cid not in raw:
                continue
            with P.Runtime(raw[cid], json.loads(dp.read_text(encoding="utf-8"))) as rt:
                self.assertFalse(rt.l1_inline, f"10M c{cid} must auto-switch to SPINE FRAME (bytes(L1) > 96 KB)")
                self.assertLessEqual(rt.pin_meta["bytes"], P.PIN_BUDGET)
                self.assertIn("=== L2 MACRO-SESSION SPINE", rt.spine)
                self.assertNotIn("=== L1 DIARY SPINE", rt.spine)

                probes = C.extract_probes([raw[cid]])
                msgs0 = P.step0_messages(rt, probes[0])
                self.assertIn("=== SPINE FRAME", msgs0[1]["content"])
                self.assertIn("=== QUESTION FRAME", msgs0[1]["content"])
                self.assertLessEqual(P.step0_cached_prefix_bytes(rt), 50_000)

                # Full 100-batch scan_timeline uses q_d = 44 // 100 = 0 and stays <= 32 KB
                stxt_full = rt.scan_timeline("sensor latency")
                self.assertLessEqual(C.nb(stxt_full), P.SCAN_BUDGET)
                self.assertIn("0 complementary [User] Diary digests (up to 0/batch)", stxt_full)

                # Narrowed 20-batch scan_timeline uses hybrid verbatim + Diary digests <= 32 KB
                stxt_narrow = rt.scan_timeline("sensor latency", batch_range=[21, 40])
                self.assertLessEqual(C.nb(stxt_narrow), P.SCAN_BUDGET)
                self.assertIn("up to 2/batch", stxt_narrow)

                # inspect_d_closure multi-batch SUM returns 1-page <= 48 KB stratified overview (cursor=null)
                insp = rt.inspect_d_closure(batches=list(range(21, 31)), st={"question": "sensor simulation summary"})
                self.assertIn("Diary stratified overview", insp)
                self.assertIn("cursor=null", insp)
                self.assertLessEqual(C.nb(insp), P.DIARY_PAGE)

                # scan_d_all returns CompletenessReceipt <= 28 KB
                sd = rt.scan_d_all("sensor latency", st={})
                self.assertIn("[CompletenessReceipt", sd)
                self.assertLessEqual(C.nb(sd), P.SCAN_D_BUDGET)

                # closure_bfs_py < 0.5 ms
                t0 = time.perf_counter()
                got, _ = rt.closure_bfs_py([rt.nodes[0]["nid"], rt.nodes[100]["nid"]])
                bfs_ms = (time.perf_counter() - t0) * 1000.0
                self.assertGreaterEqual(len(got), 2)
                self.assertLess(bfs_ms, 0.5)


class TestReadReceiptPagingBoundaries(unittest.TestCase):
    """Cross-suite ReadReceipt budget, chunking, whole-turn count, and UTF-8 multi-byte boundary tests."""

    @staticmethod
    def _load_module(rel_dir: str, mod_name: str):
        import importlib

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        d = ROOT / "experiments" / rel_dir
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        return importlib.import_module(f"experiments.{rel_dir}.{mod_name}")

    def _make_runtimes(self, asst_body: str):
        # 1. beam-unified Runtime
        conv, diary = _make_synthetic_conv(n_batches=1, turns_per_batch=1)
        conv["chat"][0][1]["content"] = asst_body
        rt_beam = P.Runtime(conv, diary)

        # 2. longmemeval-m LongMemEvalRuntime
        lme_m_eval = self._load_module("longmemeval-m", "lme_m_eval")
        item_m = {
            "question_id": "q_bound",
            "question_type": "single-session-assistant",
            "question": "Check payload?",
            "question_date": "2024/06/15 (Sat) 10:00",
            "answer": "ok",
            "answer_session_ids": ["s0"],
            "haystack_dates": ["2024/01/01 (Mon) 09:00"],
            "haystack_session_ids": ["s0"],
            "haystack_sessions": [[{"role": "user", "content": "Payload?"}, {"role": "assistant", "content": asst_body}]],
        }
        rt_lme_m = lme_m_eval.LongMemEvalRuntime(item_m)

        # 3. longmemeval-unified LmeM0Store
        lme_u_core = self._load_module("longmemeval-unified", "lme_u_core")
        rt_lme_u = lme_u_core.LmeM0Store(item_m)

        # 4. beam-10m Beam10MRuntime
        beam10m_spine = self._load_module("beam-10m", "beam10m_spine")
        conv_10m = {
            "conversation_id": "999",
            "chat": [[
                {"id": 1, "role": "user", "content": "Payload?", "time_anchor": "2024-01-01", "index": "1,1", "question_type": "main_question"},
                {"id": 2, "role": "assistant", "content": asst_body, "time_anchor": None, "index": "", "question_type": ""},
            ]],
            "probing_questions": "{}",
        }
        rt_10m = beam10m_spine.Beam10MRuntime(conv_10m, db_path=None)

        # 5. beam-watchdog M0FTS5Runtime
        watchdog_branch = self._load_module("beam-watchdog", "watchdog_branch")
        rt_watchdog = watchdog_branch.M0FTS5Runtime(conv)

        # 6. locomo-unified LocomoRuntime
        locomo_u_core = self._load_module("locomo-unified", "locomo_u_core")
        locomo_conv = {
            "sample_id": "conv-bound",
            "conversation": {
                "speaker_a": "Alice",
                "speaker_b": "Bob",
                "session_1_date_time": "1:00 pm on 7 May, 2023",
                "session_1": [{"dia_id": "D1:1", "speaker": "Alice", "text": asst_body}],
            },
            "qa": [],
        }
        rt_locomo = locomo_u_core.LocomoRuntime(locomo_conv)

        return [
            ("beam-unified", rt_beam, 24_000),
            ("longmemeval-m", rt_lme_m, 24_000),
            ("longmemeval-unified", rt_lme_u, 24_000),
            ("beam-10m", rt_10m, 24_000),
            ("beam-watchdog", rt_watchdog, 24_000),
            ("locomo-unified", rt_locomo, 24_000),
        ]

    def test_24k_30k_48k_50k_and_utf8_multibyte_boundaries(self) -> None:
        payloads = [
            ("24KB_ascii", "A" * 24_000),
            ("30KB_ascii", "B" * 30_000),
            ("48KB_ascii", "C" * 48_000),
            ("50KB_ascii", "D" * 50_000),
            # 3-byte CJK + 4-byte emoji straddling chunk boundaries
            ("35KB_utf8_multibyte", "头" + ("中🚀é" * 3800) + "尾"),
        ]
        for label, body in payloads:
            for suite_name, rt, budget in self._make_runtimes(body):
                with self.subTest(payload=label, suite=suite_name):
                    try:
                        st: dict = {}
                        p1, w1 = rt.read_turns([0], None, st)
                        # Total returned UTF-8 bytes (including chunk header and ReadReceipt) must obey budget
                        self.assertLessEqual(
                            C.nb(p1),
                            budget,
                            f"{suite_name} {label} exceeded {budget:,} B budget: got {C.nb(p1)} B",
                        )
                        # First page of an oversized turn (>budget) is a partial chunk: whole must be 0/1, never 1/1
                        self.assertEqual(w1, [], f"{suite_name} {label} first chunk falsely reported whole turn: {w1}")
                        self.assertIn("whole=0/1", p1, f"{suite_name} {label} receipt missing whole=0/1: {p1[-160:]}")
                        m_cur = re.search(r"cursor=(\"[^\"]+\"|null)\]", p1)
                        self.assertIsNotNone(m_cur, f"missing cursor in receipt: {p1[-160:]}")
                        cur = json.loads(m_cur.group(1))
                        self.assertIsNotNone(cur, f"{suite_name} {label} missing pagination cursor")

                        pages = [p1]
                        whole_seen: list[int] = []
                        while cur is not None:
                            pn, wn = rt.read_turns(None, cur, st)
                            self.assertLessEqual(
                                C.nb(pn),
                                budget,
                                f"{suite_name} {label} follow-up page exceeded {budget:,} B: got {C.nb(pn)} B",
                            )
                            self.assertNotIn("\ufffd", pn)
                            pages.append(pn)
                            whole_seen.extend(wn)
                            m_next = re.search(r"cursor=(\"[^\"]+\"|null)\]", pn)
                            assert m_next is not None
                            cur = json.loads(m_next.group(1))

                        self.assertEqual(whole_seen, [0], f"{suite_name} {label} final chunk must mark turn 0 whole")
                        self.assertIn("whole=1/1", pages[-1])
                        # Reassemble chunk bodies and verify lossless UTF-8 round-trip of `body`
                        reassembled = "".join(
                            pg.split("\n\n[ReadReceipt ", 1)[0].split("\n", 1)[1]
                            for pg in pages
                        )
                        self.assertIn(body, reassembled)
                    finally:
                        rt.close()

    def test_locomo_plus_16k_oversized_turn_boundaries(self) -> None:
        lp_core = self._load_module("locomo-plus-unified", "lp_core")
        for label, body in [("20KB_ascii", "P" * 20_000), ("35KB_utf8", "起" + ("文🚀é" * 3800) + "终")]:
            with self.subTest(payload=label):
                rt = lp_core.CaseRuntime.__new__(lp_core.CaseRuntime)
                rt.turns = [
                    {
                        "tid": "m0",
                        "batch_num": 1,
                        "ndate": "2024-01-10 09:00",
                        "speaker": "Alice",
                        "text": body,
                    }
                ]
                rt._chunks = {}
                st: dict = {}
                p1, w1 = rt.read_turns([0], cursor=None, st=st, include_neighbors=False)
                self.assertLessEqual(C.nb(p1), lp_core.PAGE_TURNS_BYTES)
                self.assertEqual(w1, [])
                self.assertIn("whole=0/1", p1)
                m_cur = re.search(r"cursor=(\"[^\"]+\"|null)\]", p1)
                assert m_cur is not None
                cur = json.loads(m_cur.group(1))
                self.assertIsNotNone(cur)
                pages = [p1]
                whole_seen: list[int] = []
                while cur is not None:
                    pn, wn = rt.read_turns([], cursor=cur, st=st, include_neighbors=False)
                    self.assertLessEqual(C.nb(pn), lp_core.PAGE_TURNS_BYTES)
                    self.assertNotIn("\ufffd", pn)
                    pages.append(pn)
                    whole_seen.extend(wn)
                    m_next = re.search(r"cursor=(\"[^\"]+\"|null)\]", pn)
                    assert m_next is not None
                    cur = json.loads(m_next.group(1))
                self.assertEqual(whole_seen, [0])
                reassembled = "".join(
                    pg.split("\n\n[ReadReceipt ", 1)[0].split("\n", 1)[1]
                    for pg in pages
                )
                self.assertIn(body, reassembled)

    def test_many_short_items_and_unprechunked_oversized_item_respect_exact_page_bytes(self) -> None:
        from experiments import read_receipt_paging as RRP

        # 1. Many short items expand `delivered=[...]` beyond 220 B: total output must still stay <= 24,000 B
        items = list(range(1000, 1450))
        st: dict = {}
        page_txt, shown = RRP.paginate_with_receipt(
            "t", items, lambda idx: f"[T{idx}] " + ("x" * 47), st, page_bytes=24_000
        )
        self.assertLessEqual(RRP.nb(page_txt), 24_000)
        self.assertLess(len(shown), len(items))

        # 2. Single un-prechunked oversized item (e.g. >24 KB diary block) passed directly to paginate_with_receipt
        big_text = "头" + ("日记🚀é" * 3500) + "尾"
        st2: dict = {}
        p1, s1 = RRP.paginate_with_receipt("d", ["d1_e0"], lambda _: big_text, st2, page_bytes=24_000)
        self.assertLessEqual(RRP.nb(p1), 24_000)
        self.assertIn("whole=0/1", p1)
        self.assertEqual(len(s1), 1)
        m_cur = re.search(r"cursor=\"([^\"]+)\"\]", p1)
        self.assertIsNotNone(m_cur)
        cur = m_cur.group(1)
        kind, rest = st2["cursors"].pop(cur)
        self.assertEqual(kind, "d")
        p2, _ = RRP.paginate_with_receipt("d", rest, lambda _: big_text, st2, page_bytes=24_000)
        self.assertLessEqual(RRP.nb(p2), 24_000)
        self.assertIn("whole=1/1", p2)

    def test_lme_m_frozen_guard_has_no_wildcard_bypass(self) -> None:
        import ast
        import hashlib

        scripts = [
            ROOT / "experiments" / "longmemeval-m" / "run_dense_hybrid_m0.py",
            ROOT / "experiments" / "longmemeval-m" / "run_iter_dense_agentic.py",
            ROOT / "experiments" / "locomo-plus-unified" / "run_iter_dense_agentic.py",
        ]
        for sp in scripts:
            src = sp.read_text(encoding="utf-8")
            self.assertNotIn("__allow_self_audit_update__", src)
            tree = ast.parse(src, filename=str(sp))
            checked = 0
            for node in ast.walk(tree):
                target_name = None
                val_node = None
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    target_name = node.targets[0].id
                    val_node = node.value
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    target_name = node.target.id
                    val_node = node.value
                if target_name not in ("expected_protected", "PROTECTED_SHA256") or not isinstance(val_node, ast.Dict):
                    continue
                for k_node, v_node in zip(val_node.keys, val_node.values):
                    # Resolve `HERE / "a" / "b"` paths; skip `C.GO_MAIN` (verified separately)
                    parts: list[str] = []
                    cur = k_node
                    while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div) and isinstance(cur.right, ast.Constant):
                        parts.append(str(cur.right.value))
                        cur = cur.left
                    if not (isinstance(cur, ast.Name) and cur.id == "HERE" and parts):
                        continue
                    target_path = sp.parent.joinpath(*reversed(parts))
                    self.assertTrue(target_path.exists(), f"missing protected path {target_path}")
                    allowed = {
                        str(elt.value)
                        for elt in (v_node.elts if isinstance(v_node, ast.Set) else [v_node])
                        if isinstance(elt, ast.Constant)
                    }
                    self.assertTrue(all(len(h) == 64 for h in allowed), f"non-sha256 entry in {sp.name}: {allowed}")
                    got_sha = hashlib.sha256(target_path.read_bytes()).hexdigest()
                    self.assertIn(got_sha, allowed, f"{sp.name} hash mismatch for {target_path.name}: {got_sha}")
                    checked += 1
            self.assertGreater(checked, 0, f"failed to locate protected hash table in {sp.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
