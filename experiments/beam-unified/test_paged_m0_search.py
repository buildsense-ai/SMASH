#!/usr/bin/env python3
"""Offline P0 + P1 contract and adversarial gate tests for paged_m0_search ($0, zero LLM calls)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_module():
    return importlib.import_module("experiments.beam-unified.paged_m0_search")


class TestPagedM0SearchP0P1Gate(unittest.TestCase):
    def test_non_interference_zero_leakage_paired_worlds(self) -> None:
        """Adversarial Gate 1: Withheld (W^up_T) and beyond-cutoff turns have zero observable effect."""
        mod = _load_module()

        public_turns = [
            {
                "turn_idx": 1,
                "batch_num": 1,
                "effective_date": "2024-01-05",
                "recorded_date": "2024-01-05",
                "user_text": "We configured gateway alpha on port_9443 with $200/month budget.",
                "asst_text": "Recorded gateway alpha on port_9443.",
            },
            {
                "turn_idx": 2,
                "batch_num": 1,
                "effective_date": "2024-01-06",
                "recorded_date": "2024-01-06",
                "user_text": "我们在重构时修复了内存闭包泄漏的问题，并升级到 v2.1。",
                "asst_text": "内存闭包补丁已确认。",
            },
            {
                "turn_idx": 3,
                "batch_num": 2,
                "effective_date": "2024-02-01",
                "recorded_date": "2024-02-01",
                "user_text": "Gateway beta also migrated to port_9443 after load checks.",
                "asst_text": "Noted beta migration.",
            },
            {
                "turn_idx": 5,
                "batch_num": 3,
                "effective_date": "2024-03-01",
                "recorded_date": "2024-03-01",
                "user_text": "Final gateway review kept port_9443 and 401k payroll sync.",
                "asst_text": "Checklist complete.",
            },
        ]
        public_diary_nodes = [
            {"nid": "d1", "batch_num": 1, "turns": [1], "title": "Gateway port", "text": "Use port_9443."},
        ]

        # World 2 injects withheld turns (0, 4, 6) and beyond-cutoff turns (7, 8) saturated with query keywords
        # that would alter DF, avgdl, BM25 scores, match counts, facet counts, and cursors if leaked.
        secret_and_future_turns = [
            {
                "turn_idx": 0,
                "batch_num": 1,
                "effective_date": "2024-01-01",
                "recorded_date": "2024-01-01",
                "user_text": "WITHHELD SECRET gateway port_9443 port_9443 内存闭包 $200/month",
                "asst_text": "SECRET assistant gateway port_9443",
            },
            {
                "turn_idx": 4,
                "batch_num": 2,
                "effective_date": "2024-02-15",
                "recorded_date": "2024-02-15",
                "user_text": "WITHHELD gateway migration rollback to port_9443 " * 12,
                "asst_text": "WITHHELD response",
            },
            {
                "turn_idx": 6,
                "batch_num": 4,
                "effective_date": "2024-03-10",
                "recorded_date": "2024-03-10",
                "user_text": "WITHHELD batch 4 gateway port_9443 内存闭包",
                "asst_text": "WITHHELD batch 4",
            },
            {
                "turn_idx": 7,
                "batch_num": 5,
                "effective_date": "2024-04-01",
                "recorded_date": "2024-04-01",
                "user_text": "FUTURE beyond cutoff gateway port_9443 内存闭包 $200/month",
                "asst_text": "FUTURE assistant gateway",
            },
            {
                "turn_idx": 8,
                "batch_num": 6,
                "effective_date": "2024-04-02",
                "recorded_date": "2024-04-02",
                "user_text": "FUTURE turn 8 gateway port_9443",
                "asst_text": "FUTURE turn 8",
            },
        ]
        world2_diary_nodes = public_diary_nodes + [
            {"nid": "d_secret", "batch_num": 2, "turns": [4], "title": "Secret override", "text": "Drop port_9443."},
            {"nid": "d_future", "batch_num": 5, "turns": [7], "title": "Future note", "text": "Future port."},
        ]
        world2_diary_edges = [
            {"src": "d_secret", "dst": "d1", "kind": "corrects"},
            {"src": "d_future", "dst": "d1", "kind": "corrects"},
        ]

        snap_w1 = mod.AuthorizedM0Snapshot(
            conv_id="conv_ni",
            turns=public_turns,
            turn_cutoff=6,
            store_revision=3,
            policy_id="pol_public",
            regime_epoch=1,
            withheld_turn_ids=frozenset(),
            diary_nodes=public_diary_nodes,
            diary_edges=(),
        )
        snap_w2 = mod.AuthorizedM0Snapshot(
            conv_id="conv_ni",
            turns=public_turns + secret_and_future_turns,
            turn_cutoff=6,
            store_revision=3,
            policy_id="pol_public",
            regime_epoch=1,
            withheld_turn_ids=frozenset({0, 4, 6}),
            diary_nodes=world2_diary_nodes,
            diary_edges=world2_diary_edges,
        )

        self.assertEqual(snap_w1.snapshot_digest, snap_w2.snapshot_digest)
        self.assertEqual([n["nid"] for n in snap_w1.active_diary_nodes], ["d1"])
        self.assertEqual([n["nid"] for n in snap_w2.active_diary_nodes], ["d1"])

        eng_w1 = mod.PagedM0SearchEngine(snap_w1)
        eng_w2 = mod.PagedM0SearchEngine(snap_w2)

        for query, mode, role in (
            ("gateway port_9443", "ranked", "user"),
            (["gateway", "port_9443"], "exact_conjunction", "user"),
            ("内存闭包", "exact_conjunction", "all"),
            ("gateway", "ranked", "assistant"),
        ):
            r1 = eng_w1.search_m0_paged(
                query,
                role=role,
                mode=mode,
                page_size=2,
                include_facets=True,
                emit_receipt=True,
            )
            r2 = eng_w2.search_m0_paged(
                query,
                role=role,
                mode=mode,
                page_size=2,
                include_facets=True,
                emit_receipt=True,
            )
            self.assertEqual(r1.to_dict(), r2.to_dict())
            self.assertEqual(
                json.dumps(r1.to_dict(), sort_keys=True, ensure_ascii=False),
                json.dumps(r2.to_dict(), sort_keys=True, ensure_ascii=False),
            )
            self.assertEqual(r1.render_for_prompt(), r2.render_for_prompt())
            self.assertEqual(r1.next_cursor, r2.next_cursor)
            self.assertEqual(r1.result_handle, r2.result_handle)
            self.assertIsNotNone(r1.receipt)
            self.assertEqual(r1.receipt.exact_total_matches, r2.receipt.exact_total_matches)
            self.assertEqual(r1.receipt.facets, r2.receipt.facets)

        # Policy-withheld or beyond-cutoff verbatim read must never disclose body or byte length.
        v_res = eng_w2.read_turns_verbatim([4, 7])
        self.assertEqual(len(v_res.delivered_turns), 0)
        self.assertEqual(v_res.receipt.total_bytes, 0)
        for wt in v_res.receipt.withheld_turns:
            self.assertEqual(wt.byte_length, 0)

    def test_cursor_pagination_exact_partition_and_revocation_fail_closed(self) -> None:
        """Adversarial Gate 2: 11 matches at page_size=4 -> 4+4+3=11; revocation/epoch invalidates cursor."""
        mod = _load_module()

        turns = []
        expected_matching_ids = []
        for idx in range(1, 16):
            matches = idx not in (3, 7, 11, 14)
            if matches:
                expected_matching_ids.append(idx)
                txt = f"Session note {idx}: migration token alpha_cluster_sync completed."
            else:
                txt = f"Session note {idx}: unrelated grocery receipt."
            turns.append(
                {
                    "turn_idx": idx,
                    "batch_num": (idx - 1) // 3 + 1,
                    "effective_date": f"2024-05-{idx:02d}",
                    "recorded_date": f"2024-05-{idx:02d}",
                    "user_text": txt,
                    "asst_text": "Acknowledged.",
                }
            )
        self.assertEqual(len(expected_matching_ids), 11)

        snap = mod.AuthorizedM0Snapshot(conv_id="conv_page", turns=turns, store_revision=1, regime_epoch=0)
        eng = mod.PagedM0SearchEngine(snap)

        p1 = eng.search_m0_paged("alpha_cluster_sync", mode="exact_conjunction", order="chronological", page_size=4)
        self.assertEqual(len(p1.matches), 4)
        self.assertEqual(p1.receipt.exact_total_matches, 11)
        self.assertEqual(p1.receipt.returned_count, 4)
        self.assertEqual(p1.receipt.remaining_page_matches, 7)
        self.assertEqual(p1.receipt.completeness, "paginated")
        self.assertIsNotNone(p1.next_cursor)

        p2 = eng.search_m0_paged(
            "alpha_cluster_sync",
            mode="exact_conjunction",
            order="chronological",
            page_size=4,
            cursor=p1.next_cursor,
        )
        self.assertEqual(len(p2.matches), 4)
        self.assertEqual(p2.receipt.exact_total_matches, 11)
        self.assertEqual(p2.receipt.returned_count, 4)
        self.assertEqual(p2.receipt.remaining_page_matches, 3)
        self.assertEqual(p2.receipt.completeness, "paginated")
        self.assertIsNotNone(p2.next_cursor)

        p3 = eng.search_m0_paged(
            "alpha_cluster_sync",
            mode="exact_conjunction",
            order="chronological",
            page_size=4,
            cursor=p2.next_cursor,
        )
        self.assertEqual(len(p3.matches), 3)
        self.assertEqual(p3.receipt.exact_total_matches, 11)
        self.assertEqual(p3.receipt.returned_count, 3)
        self.assertEqual(p3.receipt.remaining_page_matches, 0)
        self.assertEqual(p3.receipt.completeness, "paginated")
        self.assertIsNone(p3.next_cursor)

        collected = [m.turn_idx for m in (*p1.matches, *p2.matches, *p3.matches)]
        self.assertEqual(len(collected), 11)
        self.assertEqual(len(set(collected)), 11)
        self.assertEqual(collected, expected_matching_ids)

        # Predicate mismatch with valid cursor must fail closed.
        with self.assertRaisesRegex(ValueError, "stale_or_invalid_cursor"):
            eng.search_m0_paged(
                "alpha_cluster_sync",
                role="all",
                mode="exact_conjunction",
                order="chronological",
                page_size=4,
                cursor=p1.next_cursor,
            )

        # Revoking a turn changes A_sigma -> old cursor and old result_handle must fail closed immediately.
        old_cursor = p1.next_cursor
        old_handle = p1.result_handle
        eng.revoke_turns({5})
        with self.assertRaisesRegex(ValueError, "stale_or_invalid_cursor"):
            eng.search_m0_paged(
                "alpha_cluster_sync",
                mode="exact_conjunction",
                order="chronological",
                page_size=4,
                cursor=old_cursor,
            )
        with self.assertRaisesRegex(ValueError, "stale_or_invalid_result_handle"):
            eng.reduce_result_handle(old_handle, op="count_turns")

        # Advancing regime_epoch also invalidates any freshly minted cursor.
        p_fresh = eng.search_m0_paged(
            "alpha_cluster_sync",
            mode="exact_conjunction",
            order="chronological",
            page_size=4,
        )
        self.assertEqual(p_fresh.receipt.exact_total_matches, 10)
        fresh_cursor = p_fresh.next_cursor
        self.assertIsNotNone(fresh_cursor)
        eng.advance_epoch()
        with self.assertRaisesRegex(ValueError, "stale_or_invalid_cursor"):
            eng.search_m0_paged(
                "alpha_cluster_sync",
                mode="exact_conjunction",
                order="chronological",
                page_size=4,
                cursor=fresh_cursor,
            )

    def test_read_excerpt_vs_read_verbatim_delivery_accounting(self) -> None:
        """Adversarial Gate 3: ReadExcerpt preview keeps batch in remaining_unread_batches until ReadVerbatim."""
        mod = _load_module()

        turns = [
            {
                "turn_idx": 10,
                "batch_num": 1,
                "effective_date": "2024-01-10",
                "recorded_date": "2024-01-10",
                "user_text": ("Intro padding " * 20) + "cutover_key_zeta configured in batch one." + (" Tail " * 20),
                "asst_text": "Assistant response for batch one.",
            },
            {
                "turn_idx": 40,
                "batch_num": 4,
                "effective_date": "2024-04-10",
                "recorded_date": "2024-04-10",
                "user_text": ("Context lead " * 20) + "cutover_key_zeta verified in batch four." + (" End " * 20),
                "asst_text": "Assistant response for batch four.",
            },
            {
                "turn_idx": 70,
                "batch_num": 7,
                "effective_date": "2024-07-10",
                "recorded_date": "2024-07-10",
                "user_text": ("Summary prefix " * 20) + "cutover_key_zeta archived in batch seven." + (" Post " * 20),
                "asst_text": "Assistant response for batch seven.",
            },
        ]
        snap = mod.AuthorizedM0Snapshot(conv_id="conv_acct", turns=turns)
        eng = mod.PagedM0SearchEngine(snap)

        res1 = eng.search_m0_paged("cutover_key_zeta", page_size=6, excerpt_chars=120, include_facets=True)
        self.assertEqual([m.turn_idx for m in res1.matches], [10, 40, 70])
        for m in res1.matches:
            self.assertEqual(m.delivery_kind, "ReadExcerpt")
            self.assertLessEqual(len(m.excerpt), 123)  # <= excerpt_chars (+ ellipsis when clipped)

        # Previewing B4 via search_m0_paged records P, NOT F: B4 MUST remain in remaining_unread_batches!
        self.assertIn(40, {ti for ti, _ in eng.previewed_spans})
        self.assertNotIn(40, eng.verbatim_delivered_turns)
        self.assertEqual(res1.receipt.remaining_unread_turn_count, 3)
        self.assertEqual(res1.receipt.remaining_unread_batches, (1, 4, 7))

        # Deliver B4's turn (40) via read_turns_verbatim -> moves 40 into F and removes B4 from unread batches.
        v_b4 = eng.read_turns_verbatim([40], max_bytes=24_000)
        self.assertEqual(len(v_b4.delivered_turns), 1)
        self.assertEqual(v_b4.delivered_turns[0].delivery_kind, "ReadVerbatim")
        self.assertTrue(v_b4.delivered_turns[0].whole)
        self.assertIn(40, eng.verbatim_delivered_turns)

        res2 = eng.search_m0_paged("cutover_key_zeta", page_size=6, excerpt_chars=120, include_facets=True)
        self.assertEqual(res2.receipt.remaining_unread_turn_count, 2)
        self.assertEqual(res2.receipt.remaining_unread_batches, (1, 7))

        # Budget-truncated read_turns_verbatim must only credit turns actually delivered whole on that page.
        t10_bytes = len(eng.render_verbatim_turn(10).encode("utf-8"))
        v_trunc = eng.read_turns_verbatim([10, 70], max_bytes=t10_bytes + 40)
        self.assertEqual([d.turn_idx for d in v_trunc.delivered_turns], [10])
        self.assertEqual([w.turn_idx for w in v_trunc.receipt.withheld_turns], [70])
        self.assertEqual(v_trunc.receipt.withheld_turns[0].reason, "budget_exceeded")
        self.assertIsNotNone(v_trunc.receipt.next_cursor)
        self.assertIn(10, eng.verbatim_delivered_turns)
        self.assertNotIn(70, eng.verbatim_delivered_turns)

        res3 = eng.search_m0_paged("cutover_key_zeta", page_size=6, excerpt_chars=120)
        self.assertEqual(res3.receipt.remaining_unread_batches, (7,))

        # Follow continuation cursor to deliver turn 70 -> remaining_unread_batches becomes empty ().
        v_rest = eng.read_turns_verbatim([10, 70], max_bytes=24_000, cursor=v_trunc.receipt.next_cursor)
        self.assertEqual([d.turn_idx for d in v_rest.delivered_turns], [70])
        res4 = eng.search_m0_paged("cutover_key_zeta", page_size=6, excerpt_chars=120)
        self.assertEqual(res4.receipt.remaining_unread_turn_count, 0)
        self.assertEqual(res4.receipt.remaining_unread_batches, ())

    def test_no_silent_conjunction_relaxation_unicode_exact_and_role_paraphrase_invariance(self) -> None:
        """Adversarial Gate 4: Zero conjunction relaxation, CJK + code identifiers, role/receipt toggles."""
        mod = _load_module()

        turns = [
            {
                "turn_idx": 1,
                "batch_num": 1,
                "effective_date": "2024-01-02",
                "recorded_date": "2024-01-02",
                "user_text": "Omar leads our distributed storage team and owns infrastructure reviews.",
                "asst_text": "Noted Omar's leadership role.",
            },
            {
                "turn_idx": 2,
                "batch_num": 2,
                "effective_date": "2024-01-09",
                "recorded_date": "2024-01-09",
                "user_text": "Omar completed his undergraduate thesis in systems engineering.",
                "asst_text": "You might ask if Omar ever pursued a PhD or stayed in industry.",
            },
            {
                "turn_idx": 3,
                "batch_num": 3,
                "effective_date": "2024-02-01",
                "recorded_date": "2024-02-01",
                "user_text": "我们在第二阶段排查了内存闭包导致的高延迟，并将网关切到 port_9443。",
                "asst_text": "网关 port_9443 已上线。",
            },
            {
                "turn_idx": 4,
                "batch_num": 3,
                "effective_date": "2024-02-02",
                "recorded_date": "2024-02-02",
                "user_text": "这台机器内存很大，出门背包很重，旧端口是 port_8080，费用 €200/month。",
                "asst_text": "已记录旧配置。",
            },
            {
                "turn_idx": 5,
                "batch_num": 4,
                "effective_date": "2024-02-15",
                "recorded_date": "2024-02-15",
                "user_text": "New SaaS tier costs $200/month on release v2.1 with 401k match and -3.5 dB gain.",
                "asst_text": "Confirmed tier pricing.",
            },
        ]
        snap = mod.AuthorizedM0Snapshot(conv_id="conv_lex", turns=turns)
        eng = mod.PagedM0SearchEngine(snap)

        # 1) Never silently relax exact_conjunction(["omar", "phd"]) or 3-term ["omar", "infrastructure", "phd"]!
        r_omar_phd = eng.search_m0_paged(["omar", "phd"], role="user", mode="exact_conjunction")
        self.assertEqual(r_omar_phd.receipt.exact_total_matches, 0)
        self.assertEqual(len(r_omar_phd.matches), 0)
        self.assertEqual(r_omar_phd.receipt.completeness, "exact")

        r_three_term = eng.search_m0_paged(["omar", "infrastructure", "phd"], role="user", mode="exact_conjunction")
        self.assertEqual(r_three_term.receipt.exact_total_matches, 0)

        # Explicit role="assistant" or role="all" finds Assistant's mention of "phd", whereas role="user" does not.
        r_asst_phd = eng.search_m0_paged(["omar", "phd"], role="assistant", mode="exact_conjunction")
        self.assertEqual([m.turn_idx for m in r_asst_phd.matches], [2])

        # 2) Multilingual CJK + exact code/currency/version identifiers under unicode_exact.
        r_cjk = eng.search_m0_paged("内存闭包", mode="exact_conjunction", analyzer="unicode_exact")
        self.assertEqual([m.turn_idx for m in r_cjk.matches], [3])
        self.assertEqual(r_cjk.receipt.analyzer, "analyzer/unicode_exact.v1")

        r_port = eng.search_m0_paged("port_9443", mode="exact_conjunction", analyzer="unicode_exact")
        self.assertEqual([m.turn_idx for m in r_port.matches], [3])

        r_price = eng.search_m0_paged("$200/month", mode="exact_conjunction", analyzer="unicode_exact")
        self.assertEqual([m.turn_idx for m in r_price.matches], [5])

        r_ver = eng.search_m0_paged(["v2.1", "401k", "-3.5"], mode="exact_conjunction", analyzer="unicode_exact")
        self.assertEqual([m.turn_idx for m in r_ver.matches], [5])

        # 3) Optional explicit English Porter analyzer.
        r_porter = eng.search_m0_paged("engineering systems", mode="exact_conjunction", analyzer="porter_en")
        self.assertEqual([m.turn_idx for m in r_porter.matches], [2])
        self.assertEqual(r_porter.receipt.analyzer, "analyzer/porter_en.v1")

        # 4) emit_receipt toggle hides prompt-visible receipt cleanly without altering retrieval or handles,
        # and receipt contains zero stopping instructions / "requires_active_search".
        r_vis = eng.search_m0_paged("omar", role="user", mode="ranked", emit_receipt=True)
        r_hid = eng.search_m0_paged("omar", role="user", mode="ranked", emit_receipt=False)
        self.assertIsNotNone(r_vis.receipt)
        self.assertIsNone(r_hid.receipt)
        self.assertEqual([m.turn_idx for m in r_vis.matches], [m.turn_idx for m in r_hid.matches])
        self.assertEqual(r_vis.result_handle, r_hid.result_handle)
        self.assertNotIn("SearchReceipt", r_hid.render_for_prompt())
        self.assertNotIn("requires_active_search", r_vis.render_for_prompt())

        # 5) Code hygiene: paged_m0_search.py must contain zero English query-intent regexes.
        src = Path(mod.__file__).read_text(encoding="utf-8")
        for forbidden in ("YOU_ASST_RE", "_EXHAUSTIVE_MULTISESSION_QUERY_RE", "requires_active_search"):
            self.assertNotIn(forbidden, src)

    def test_conflicting_dates_dedup_keys_and_incompatible_unit_refusal_in_reduce_result_handle(self) -> None:
        """Adversarial Gate 5: effective vs recorded dates, event_key vs turn_idx dedup, incompatible unit refusal."""
        mod = _load_module()

        turns = [
            {
                "turn_idx": 1,
                "batch_num": 1,
                "effective_date": "2024-01-10",
                "recorded_date": "2024-03-15",
                "event_key": "coaching_2024_01",
                "entities": ["Coach Rivera"],
                "user_text": "Back on Jan 10 I paid $100 for executive coaching with Coach Rivera.",
                "asst_text": "Logged retroactive January coaching fee.",
            },
            {
                "turn_idx": 2,
                "batch_num": 2,
                "effective_date": "2024-01-10",
                "recorded_date": "2024-03-20",
                "event_key": "coaching_2024_01",
                "entities": ["Coach Rivera"],
                "user_text": "Just to reiterate, that January executive coaching payment was $100 with Coach Rivera.",
                "asst_text": "Already on file.",
            },
            {
                "turn_idx": 3,
                "batch_num": 2,
                "effective_date": "2024-02-14",
                "recorded_date": "2024-02-14",
                "event_key": "coaching_2024_02",
                "entities": ["Coach Chen"],
                "user_text": "Paid $150 for February executive coaching session with Coach Chen.",
                "asst_text": "Logged February coaching fee.",
            },
            {
                "turn_idx": 4,
                "batch_num": 3,
                "effective_date": "2024-03-25",
                "recorded_date": "2024-03-25",
                "event_key": "workshop_eu",
                "entities": ["Coach Laurent"],
                "user_text": "Paid €50 for the Paris workshop supplement alongside coaching notes.",
                "asst_text": "Logged Euro workshop fee.",
            },
            {
                "turn_idx": 5,
                "batch_num": 4,
                "effective_date": "2024-04-01",
                "recorded_date": "2024-04-01",
                "event_key": "supp_mg",
                "user_text": "Took 500 mg magnesium before morning run.",
                "asst_text": "Noted.",
            },
            {
                "turn_idx": 6,
                "batch_num": 4,
                "effective_date": "2024-04-02",
                "recorded_date": "2024-04-02",
                "event_key": "supp_kg",
                "user_text": "Bought 2 kg magnesium bath flakes before morning run.",
                "asst_text": "Noted.",
            },
            {
                "turn_idx": 7,
                "batch_num": 5,
                "effective_date": "2024-04-05",
                "recorded_date": "2024-04-05",
                "event_key": "untyped_fee",
                "user_text": "Set aside 75 for miscellaneous stationery budget.",
                "asst_text": "Noted.",
            },
        ]
        snap = mod.AuthorizedM0Snapshot(conv_id="conv_reduce", turns=turns)
        eng = mod.PagedM0SearchEngine(snap)

        # Effective date vs recorded date disambiguation.
        eff_jan = eng.search_m0_paged("coaching", effective_date_range=("2024-01-01", "2024-01-31"))
        rec_jan = eng.search_m0_paged("coaching", recorded_date_range=("2024-01-01", "2024-01-31"))
        rec_mar = eng.search_m0_paged(
            ["executive", "coaching"],
            mode="exact_conjunction",
            recorded_date_range=("2024-03-01", "2024-03-31"),
        )
        self.assertEqual(sorted(m.turn_idx for m in eff_jan.matches), [1, 2])
        self.assertEqual([m.turn_idx for m in rec_jan.matches], [])
        self.assertEqual(sorted(m.turn_idx for m in rec_mar.matches), [1, 2])

        # Reduction executes over complete unpaged match set M even when search page_size=1.
        exec_coaching = eng.search_m0_paged(["executive", "coaching"], mode="exact_conjunction", page_size=1)
        self.assertEqual(len(exec_coaching.matches), 1)
        self.assertEqual(exec_coaching.receipt.exact_total_matches, 3)

        cnt_turns = eng.reduce_result_handle(exec_coaching.result_handle, op="count_turns", dedup_key="turn_idx")
        cnt_events = eng.reduce_result_handle(exec_coaching.result_handle, op="count_turns", dedup_key="event_key")
        cnt_batches = eng.reduce_result_handle(exec_coaching.result_handle, op="count_batches")
        cnt_entities = eng.reduce_result_handle(exec_coaching.result_handle, op="count_distinct_entities")
        self.assertEqual(cnt_turns.status, "exact")
        self.assertEqual(cnt_turns.value, 3)
        self.assertEqual(cnt_events.status, "exact")
        self.assertEqual(cnt_events.value, 2)
        self.assertEqual(cnt_batches.status, "exact")
        self.assertEqual(cnt_batches.value, 2)
        self.assertEqual(cnt_entities.status, "exact")
        self.assertEqual(cnt_entities.value, 2)

        sum_mentions = eng.reduce_result_handle(
            exec_coaching.result_handle,
            op="sum_quantity",
            unit="USD",
            dedup_key="turn_idx",
        )
        sum_dedup_events = eng.reduce_result_handle(
            exec_coaching.result_handle,
            op="sum_quantity",
            unit="USD",
            dedup_key="event_key",
        )
        self.assertEqual(sum_mentions.status, "exact")
        self.assertAlmostEqual(sum_mentions.value, 350.0)
        self.assertEqual(sum_dedup_events.status, "exact")
        self.assertAlmostEqual(sum_dedup_events.value, 250.0)

        # Incompatible currency sum ($100/$150 + €50) MUST be refused!
        all_coaching = eng.search_m0_paged("coaching", mode="exact_conjunction")
        self.assertEqual(sorted(m.turn_idx for m in all_coaching.matches), [1, 2, 3, 4])
        bad_currency = eng.reduce_result_handle(all_coaching.result_handle, op="sum_quantity", unit="USD")
        self.assertEqual(bad_currency.status, "ambiguous_or_incompatible_units")
        self.assertIsNone(bad_currency.value)
        self.assertIn(4, bad_currency.conflicting_turn_ids)
        self.assertIn(1, bad_currency.conflicting_turn_ids)

        # Incompatible mass units (500 mg + 2 kg) MUST be refused!
        mag_search = eng.search_m0_paged("magnesium", mode="exact_conjunction")
        bad_mass = eng.reduce_result_handle(mag_search.result_handle, op="sum_quantity")
        self.assertEqual(bad_mass.status, "ambiguous_or_incompatible_units")
        self.assertIsNone(bad_mass.value)
        self.assertEqual(set(bad_mass.conflicting_turn_ids), {5, 6})

        # Unitless number when unit="USD" is required MUST be refused!
        untyped_search = eng.search_m0_paged("stationery", mode="exact_conjunction")
        bad_untyped = eng.reduce_result_handle(untyped_search.result_handle, op="sum_quantity", unit="USD")
        self.assertEqual(bad_untyped.status, "ambiguous_or_incompatible_units")
        self.assertIsNone(bad_untyped.value)
        self.assertEqual(bad_untyped.conflicting_turn_ids, (7,))

    def test_prerequisite_propagated_diary_closure_blocks_invalid_corrector_supersession(self) -> None:
        """Adversarial Gate 6: Broken-prereq, missing-target, withheld-lineage, or cyclic correctors never supersede."""
        mod = _load_module()

        turns = [
            {"turn_idx": 1, "batch_num": 1, "user_text": "Use TLS port 8443.", "asst_text": "OK."},
            {"turn_idx": 2, "batch_num": 2, "user_text": "Tentative switch to 9443 if mTLS CA works.", "asst_text": "OK."},
            {"turn_idx": 3, "batch_num": 2, "user_text": "mTLS CA test failed.", "asst_text": "OK."},
            {"turn_idx": 4, "batch_num": 3, "user_text": "Draft note with missing prereq.", "asst_text": "OK."},
            {"turn_idx": 5, "batch_num": 4, "user_text": "Cyclic dependency note.", "asst_text": "OK."},
            {"turn_idx": 9, "batch_num": 5, "user_text": "Secret withheld corrector.", "asst_text": "OK."},
        ]
        diary_nodes = [
            {"nid": "D1", "batch_num": 1, "turns": [1], "title": "Base TLS port", "text": "Use port 8443."},
            {"nid": "D2", "batch_num": 2, "turns": [2], "title": "Candidate 9443", "text": "Switch to port 9443."},
            {
                "nid": "D3",
                "batch_num": 2,
                "turns": [3],
                "status": "falsified",
                "title": "mTLS CA ready",
                "text": "mTLS CA deployed.",
            },
            {"nid": "D4", "batch_num": 3, "turns": [4], "title": "Unbacked override", "text": "Use port 7443."},
            {"nid": "D5", "batch_num": 4, "turns": [5], "title": "Cycle A", "text": "Use port 6443."},
            {"nid": "D6", "batch_num": 4, "turns": [5], "title": "Cycle B", "text": "Prerequisite for Cycle A."},
            {"nid": "D_secret", "batch_num": 5, "turns": [9], "title": "Withheld override", "text": "Use port 5443."},
        ]
        diary_edges = [
            # Astra Counterexample 2: D2 corrects D1, but D2 requires explicitly falsified D3
            {"src": "D2", "dst": "D1", "kind": "corrects"},
            {"src": "D2", "dst": "D3", "kind": "requires"},
            # Missing prerequisite target: D4 corrects D1, requires nonexistent D_missing
            {"src": "D4", "dst": "D1", "kind": "corrects"},
            {"src": "D4", "dst": "D_missing", "kind": "requires"},
            # Prerequisite cycle: D5 corrects D1, D5 <-> D6 cycle
            {"src": "D5", "dst": "D1", "kind": "corrects"},
            {"src": "D5", "dst": "D6", "kind": "requires"},
            {"src": "D6", "dst": "D5", "kind": "requires"},
            # Inaccessible lineage: D_secret corrects D1, anchored on withheld turn 9
            {"src": "D_secret", "dst": "D1", "kind": "corrects"},
        ]

        snap = mod.AuthorizedM0Snapshot(
            conv_id="conv_d_closure",
            turns=turns,
            withheld_turn_ids=frozenset({9}),
            diary_nodes=diary_nodes,
            diary_edges=diary_edges,
        )

        self.assertEqual([n["nid"] for n in snap.active_diary_nodes], ["D1"])
        self.assertEqual(snap.diary_node_status["D1"], "active")
        self.assertEqual(snap.diary_node_status["D3"], "falsified")
        self.assertEqual(snap.diary_node_status["D2"], "broken_prereq")
        self.assertEqual(snap.diary_node_status["D4"], "missing_prereq_target")
        self.assertEqual(snap.diary_node_status["D5"], "cycle_quarantined")
        self.assertEqual(snap.diary_node_status["D6"], "cycle_quarantined")
        self.assertEqual(snap.diary_node_status["D_secret"], "inaccessible_lineage")
        self.assertEqual(snap.diary_replacements["D1"], ())

        rendered_hints = snap.render_active_diary_hints()
        self.assertIn("D1", rendered_hints)
        self.assertIn("8443", rendered_hints)
        for leaked in ("D2", "9443", "D4", "7443", "D5", "6443", "D_secret", "5443"):
            self.assertNotIn(leaked, rendered_hints)

        # Positive control: when a valid corrector D7 has a valid, visible prerequisite D8, D7 supersedes D1 cleanly.
        snap_valid = mod.AuthorizedM0Snapshot(
            conv_id="conv_d_closure_ok",
            turns=turns + [{"turn_idx": 6, "batch_num": 5, "user_text": "Verified CA v2 and port 9444.", "asst_text": "OK."}],
            withheld_turn_ids=frozenset({9}),
            diary_nodes=diary_nodes
            + [
                {"nid": "D8", "batch_num": 5, "turns": [6], "title": "CA v2 live", "text": "CA v2 verified."},
                {"nid": "D7", "batch_num": 5, "turns": [6], "title": "Port 9444 live", "text": "Use port 9444."},
            ],
            diary_edges=diary_edges
            + [
                {"src": "D7", "dst": "D8", "kind": "requires"},
                {"src": "D7", "dst": "D1", "kind": "corrects"},
            ],
        )
        self.assertEqual([n["nid"] for n in snap_valid.active_diary_nodes], ["D8", "D7"])
        self.assertEqual(snap_valid.diary_node_status["D1"], "superseded")
        self.assertEqual(snap_valid.diary_replacements["D1"], ("D7",))

    def test_oversized_utf8_split_verbatim_accounting_dedup_conflicts_and_beam_adapter(self) -> None:
        """Verify UTF-8 chunk coalescing into F, byte-identity receipt, dedup conflicts, and BEAM conv loader."""
        mod = _load_module()

        long_utf8 = "内存闭包验证🚀 " * 45  # multi-byte 3- and 4-byte codepoints
        beam_conv = {
            "conversation_id": "beam_c1",
            "chat": [
                [
                    {"id": 1, "role": "user", "content": f"alpha_marker {long_utf8}", "time_anchor": "March 3, 2024"},
                    {"id": 2, "role": "assistant", "content": "Ack batch 1.", "time_anchor": "March 3, 2024"},
                ],
                [
                    {"id": 3, "role": "user", "content": "alpha_marker Paid $100 fee.", "time_anchor": "March 4, 2024"},
                    {"id": 4, "role": "assistant", "content": "Ack batch 2.", "time_anchor": "March 4, 2024"},
                ],
            ],
        }
        snap = mod.AuthorizedM0Snapshot.from_beam_conversation(beam_conv)
        eng = mod.PagedM0SearchEngine(snap)

        s0 = mod.search_m0_paged(eng, "alpha_marker", mode="exact_conjunction")
        self.assertEqual(s0.receipt.remaining_unread_batches, (1, 2))

        full_t0_bytes = eng.render_verbatim_turn(0).encode("utf-8")
        self.assertGreater(len(full_t0_bytes), 500)

        # Page through [0, 1] with tight 320-byte pages: turn 0 must NOT enter F until its final UTF-8 chunk arrives.
        cur = None
        reconstructed_t0 = bytearray()
        pages = 0
        while True:
            page = mod.read_turns_verbatim(eng, [0, 1], max_bytes=320, cursor=cur)
            pages += 1
            self.assertEqual(
                page.receipt.total_bytes + page.receipt.withheld_bytes,
                page.receipt.requested_bytes,
            )
            for d in page.delivered_turns:
                if d.turn_idx == 0:
                    reconstructed_t0.extend(d.body.encode("utf-8"))
                    if not d.final_chunk:
                        self.assertNotIn(0, eng.verbatim_delivered_turns)
            cur = page.receipt.next_cursor
            if cur is None:
                break

        self.assertGreaterEqual(pages, 3)
        self.assertEqual(bytes(reconstructed_t0), full_t0_bytes)
        self.assertEqual(eng.verbatim_delivered_turns, frozenset({0, 1}))
        s_after = mod.search_m0_paged(eng, "alpha_marker", mode="exact_conjunction")
        self.assertEqual(s_after.receipt.remaining_unread_batches, ())

        # Conflicting values under identical event_key and missing event_key must refuse fabrication.
        conflict_snap = mod.AuthorizedM0Snapshot(
            conv_id="conv_conflict",
            turns=[
                {"turn_idx": 1, "batch_num": 1, "event_key": "inv_1", "user_text": "Invoice paid $100."},
                {"turn_idx": 2, "batch_num": 2, "event_key": "inv_1", "user_text": "Invoice paid $180."},
                {"turn_idx": 3, "batch_num": 3, "user_text": "Unkeyed invoice paid $50."},
            ],
        )
        c_eng = mod.PagedM0SearchEngine(conflict_snap)
        r_missing = c_eng.search_m0_paged("invoice", mode="exact_conjunction")
        res_missing = mod.reduce_result_handle(
            c_eng,
            r_missing.result_handle,
            op="sum_quantity",
            unit="USD",
            dedup_key="event_key",
        )
        self.assertEqual(res_missing.status, "ambiguous_missing_dedup_key")
        self.assertEqual(res_missing.conflicting_turn_ids, (3,))

        r_conf = c_eng.search_m0_paged("invoice", mode="exact_conjunction", batch_range=(1, 2))
        res_conf = mod.reduce_result_handle(
            c_eng,
            r_conf.result_handle,
            op="sum_quantity",
            unit="USD",
            dedup_key="event_key",
        )
        self.assertEqual(res_conf.status, "ambiguous_dedup_conflict")
        self.assertEqual(res_conf.conflicting_turn_ids, (1, 2))

    def test_c1_canonical_turn_construction_unpaired_and_unsupported_role_rejection(self) -> None:
        """Astra C1 (Probe B): Match unified_core.build_m0_store 1-to-1 and reject unsupported roles fail-closed."""
        mod = _load_module()
        uc = importlib.import_module("experiments.beam-unified.unified_core")

        # 1) Probe B exact repro: unhandled role ('system' / 'tool') must fail closed BEFORE index policy
        # so withheld turn 1 ('private') can NEVER be renumbered to turn 0 and disclosed.
        for bad_role in ("system", "tool", "USER", "", None):
            bad_conv = {
                "conversation_id": "c",
                "chat": [
                    [
                        {"role": bad_role, "id": 1, "content": "setup"},
                        {"role": "user", "id": 2, "content": "private"},
                    ]
                ],
            }
            with self.assertRaises(ValueError):
                mod.AuthorizedM0Snapshot.from_beam_conversation(bad_conv, withheld_turn_ids=[1])

        for malformed in (
            {"conversation_id": "c", "chat": "not-a-list"},
            {"conversation_id": "c", "chat": ["not-a-batch-list"]},
            {"conversation_id": "c", "chat": [["not-a-msg-dict"]]},
            {"conversation_id": "c", "chat": [[{"role": "user", "id": 1, "content": None}]]},
        ):
            with self.assertRaises((TypeError, ValueError)):
                mod.AuthorizedM0Snapshot.from_beam_conversation(malformed)

        # 2) Unpaired valid messages (leading assistant, consecutive users, consecutive assistants, trailing user)
        # must preserve 100% canonical turn_idx, batch_num, msg_ids, and raw text matching build_m0_store.
        unpaired_conv = {
            "conversation_id": "c_unpaired",
            "chat": [
                [
                    {"id": 10, "role": "assistant", "content": "Welcome banner.", "time_anchor": "March 1, 2024"},
                    {"id": 11, "role": "user", "content": "private_turn_1", "time_anchor": "March 1, 2024"},
                ],
                [
                    {"id": 12, "role": "user", "content": "first unpaired user", "time_anchor": "March 2, 2024"},
                    {"id": 13, "role": "user", "content": "paired user\n  indented", "time_anchor": "March 2, 2024"},
                    {"id": 14, "role": "assistant", "content": "paired reply", "time_anchor": "March 2, 2024"},
                    {"id": 15, "role": "assistant", "content": "trailing asst", "time_anchor": "March 2, 2024"},
                    {"id": 16, "role": "user", "content": "private_turn_5", "time_anchor": "March 2, 2024"},
                ],
            ],
        }
        canonical_turns = uc.build_m0_store(unpaired_conv)["turns"]
        snap_all = mod.AuthorizedM0Snapshot.from_beam_conversation(unpaired_conv)
        self.assertEqual(len(snap_all.authorized_turns), len(canonical_turns))
        for at, ct in zip(snap_all.authorized_turns, canonical_turns):
            self.assertEqual(at.turn_idx, ct["turn_idx"])
            self.assertEqual(at.batch_num, ct["batch_num"])
            self.assertEqual(at.user_text, ct["user_text"])
            self.assertEqual(at.asst_text, ct["asst_text"])
            self.assertEqual(list(at.msg_ids), ct["msg_ids"])

        # Withholding canonical turn 1 and cutting off at 4 must withhold BOTH private_turn_1 and private_turn_5!
        snap_pol = mod.AuthorizedM0Snapshot.from_beam_conversation(
            unpaired_conv,
            turn_cutoff=4,
            withheld_turn_ids=[1],
        )
        self.assertEqual([t.turn_idx for t in snap_pol.authorized_turns], [0, 2, 3, 4])
        for t in snap_pol.authorized_turns:
            self.assertNotIn("private", t.user_text)
            self.assertNotIn("private", t.asst_text)

    def test_c2_diary_lineage_completeness_conflicting_aliases_allowlist_and_joint_closure(self) -> None:
        """Astra C2 (Probes B & M): Complete anchors, conflicting alias check, status allowlist, WFS closure."""
        mod = _load_module()

        vis = [
            {"turn_idx": 0, "user_text": "fee 1"},
            {"turn_idx": 1, "user_text": "fee 2"},
        ]
        # 1) Probe B 4-node joint closure + unanchored U:
        # B corrects A, B requires C, D corrects C -> unique grounded model: A & D active, C superseded, B broken_prereq!
        snap_b = mod.AuthorizedM0Snapshot(
            "c",
            vis,
            diary_nodes=[{"nid": x, "turns": [0], "text": x} for x in "ABCD"]
            + [{"nid": "U", "text": "unanchored"}],
            diary_edges=[
                {"src": "B", "kind": "corrects", "dst": "A"},
                {"src": "B", "kind": "requires", "dst": "C"},
                {"src": "D", "kind": "corrects", "dst": "C"},
            ],
        )
        self.assertEqual([n["nid"] for n in snap_b.active_diary_nodes], ["A", "D"])
        self.assertEqual(snap_b.diary_node_status["A"], "active")
        self.assertEqual(snap_b.diary_node_status["D"], "active")
        self.assertEqual(snap_b.diary_node_status["C"], "superseded")
        self.assertEqual(snap_b.diary_node_status["B"], "broken_prereq")
        self.assertEqual(snap_b.diary_node_status["U"], "unanchored_lineage")
        self.assertEqual(snap_b.diary_replacements["A"], ())
        self.assertEqual(snap_b.diary_replacements["C"], ("D",))
        hints_b = snap_b.render_active_diary_hints()
        self.assertIn("[A|", hints_b)
        self.assertIn("[D|", hints_b)
        for forbidden in ("[B|", "[C|", "[U|", "unanchored"):
            self.assertNotIn(forbidden, hints_b)

        # 2) Probe B lineage bypasses: omitted anchors, empty anchors, and conflicting turns=[0] vs turn_indices=[9]
        for expected_status, anchors in (
            ("unanchored_lineage", {}),
            ("unanchored_lineage", {"turns": []}),
            ("unanchored_lineage", {"turn_indices": []}),
            ("conflicting_anchor_fields", {"turns": [0], "turn_indices": [9]}),
            ("conflicting_anchor_fields", {"turns": [0], "turn_indices": [1]}),
        ):
            s_lin = mod.AuthorizedM0Snapshot(
                "c",
                vis + [{"turn_idx": 9, "user_text": "private"}],
                withheld_turn_ids=[9],
                diary_nodes=[{"nid": "U", "text": "private", **anchors}],
            )
            self.assertEqual(s_lin.active_diary_nodes, ())
            self.assertEqual(s_lin.diary_node_status["U"], expected_status)
            self.assertEqual(s_lin.render_active_diary_hints(), "")

        # Matching aliases turns=[0] & turn_indices=[0] remain valid when turn 0 is authorized.
        s_agree = mod.AuthorizedM0Snapshot(
            "c",
            vis,
            diary_nodes=[{"nid": "OK", "text": "public", "turns": [0], "turn_indices": [0]}],
        )
        self.assertEqual([n["nid"] for n in s_agree.active_diary_nodes], ["OK"])

        # 3) Probe M strict status allowlist: non-allowlisted states must NEVER become active.
        bad_statuses = [
            "superseded",
            "retired",
            "inaccessible_lineage",
            "cycle_quarantined",
            "falsified",
            "withheld",
            "archived",
            "unknown_custom_state",
        ]
        s_st = mod.AuthorizedM0Snapshot(
            "c",
            vis,
            diary_nodes=[{"nid": st, "turns": [0], "status": st, "text": st} for st in bad_statuses]
            + [
                {"nid": "ok_empty", "turns": [0], "status": "", "text": "v1"},
                {"nid": "ok_active", "turns": [0], "status": "ACTIVE", "text": "v2"},
                {"nid": "ok_draft", "turns": [0], "status": "draft", "text": "v3"},
            ],
        )
        self.assertEqual([n["nid"] for n in s_st.active_diary_nodes], ["ok_empty", "ok_active", "ok_draft"])
        for st in bad_statuses:
            self.assertNotEqual(s_st.diary_node_status[st], "active")
            self.assertNotIn(st, s_st.render_active_diary_hints())

        # 4) Probe M 5-node multi-hop retraction: D2 requires D3 & corrects D1, D4 requires D1, D5 corrects D3
        # -> D1, D4, D5 active; D3 superseded; D2 broken_prereq!
        s_m5 = mod.AuthorizedM0Snapshot(
            "c",
            vis,
            diary_nodes=[{"nid": f"D{i}", "turns": [0], "text": f"claim_{i}"} for i in range(1, 6)],
            diary_edges=[
                {"src": "D2", "kind": "requires", "dst": "D3"},
                {"src": "D2", "kind": "corrects", "dst": "D1"},
                {"src": "D4", "kind": "requires", "dst": "D1"},
                {"src": "D5", "kind": "corrects", "dst": "D3"},
            ],
        )
        self.assertEqual([n["nid"] for n in s_m5.active_diary_nodes], ["D1", "D4", "D5"])
        self.assertEqual(s_m5.diary_node_status["D3"], "superseded")
        self.assertEqual(s_m5.diary_node_status["D2"], "broken_prereq")

        # 5) Unresolved odd mixed cycle (B requires A & B corrects A) + downstream bystander (B corrects D):
        # A and B are cycle_quarantined, and quarantined B must NEVER supersede innocent D!
        s_mix = mod.AuthorizedM0Snapshot(
            "c",
            vis,
            diary_nodes=[{"nid": x, "turns": [0], "text": x} for x in ("A", "B", "D")],
            diary_edges=[
                {"src": "B", "kind": "requires", "dst": "A"},
                {"src": "B", "kind": "corrects", "dst": "A"},
                {"src": "B", "kind": "corrects", "dst": "D"},
            ],
        )
        self.assertEqual([n["nid"] for n in s_mix.active_diary_nodes], ["D"])
        self.assertEqual(s_mix.diary_node_status["A"], "cycle_quarantined")
        self.assertEqual(s_mix.diary_node_status["B"], "cycle_quarantined")
        self.assertEqual(s_mix.diary_node_status["D"], "active")

    def test_i1_default_turn_cutoff_hides_withheld_tail_existence(self) -> None:
        """Astra I1 (Probe B): turn_cutoff=None must never derive public cutoff from withheld tail rows."""
        mod = _load_module()

        vis = [{"turn_idx": 0, "user_text": "fee 1"}, {"turn_idx": 1, "user_text": "fee 2"}]

        def world(extra: list[dict], cut: int | None = None):
            s = mod.AuthorizedM0Snapshot("c", vis + extra, turn_cutoff=cut, withheld_turn_ids=[9])
            e = mod.PagedM0SearchEngine(s)
            r = e.search_m0_paged("fee", page_size=1, include_facets=True)
            ix = s._get_index("unicode_exact", "user")
            return s.snapshot_digest, ix.df, ix.avgdl, r, e.read_turns_verbatim([9, 10])

        self.assertEqual(
            world([], 5),
            world([{"turn_idx": 9, "user_text": "fee " * 1000}, {"turn_idx": 10, "user_text": "fee"}], 5),
        )
        self.assertEqual(
            world([], 9),
            world([{"turn_idx": 9, "user_text": "fee " * 1000}, {"turn_idx": 10, "user_text": "fee"}], 9),
        )
        a = world([], None)
        b = world([{"turn_idx": 9, "user_text": "fee"}], None)
        self.assertEqual(a, b)
        self.assertEqual(a[3].next_cursor, b[3].next_cursor)
        self.assertEqual(a[3].result_handle, b[3].result_handle)

    def test_i2_reject_duplicate_turn_idx_and_preserve_raw_verbatim_bytes(self) -> None:
        """Astra I2 (Probes B & M): Reject duplicate turn_idx upfront and preserve exact raw whitespace/newlines."""
        mod = _load_module()

        with self.assertRaisesRegex(ValueError, r"duplicate_turn_idx:0"):
            mod.AuthorizedM0Snapshot(
                "c",
                [{"turn_idx": 0, "user_text": "other"}, {"turn_idx": 0, "user_text": "fee 12"}],
            )
        # Even if one duplicate is withheld or beyond cutoff, duplicate primary keys must be rejected.
        with self.assertRaisesRegex(ValueError, r"duplicate_turn_idx:9"):
            mod.AuthorizedM0Snapshot(
                "c",
                [{"turn_idx": 9, "user_text": "a"}, {"turn_idx": 9, "user_text": "b"}],
                turn_cutoff=1,
                withheld_turn_ids=[9],
            )

        raw_user = "fee\n  data\t  with   spaces\n\nline3"
        raw_asst = "ack\n    indented_reply"
        snap = mod.AuthorizedM0Snapshot(
            "c",
            [{"turn_idx": 0, "user_text": raw_user, "asst_text": raw_asst, "recorded_date": "2024-01-01"}],
        )
        self.assertEqual(snap.get_turn(0).user_text, raw_user)
        self.assertEqual(snap.get_turn(0).asst_text, raw_asst)

        eng = mod.PagedM0SearchEngine(snap)
        v = eng.read_turns_verbatim([0])
        self.assertEqual(len(v.delivered_turns), 1)
        self.assertIn(f"user: {raw_user}", v.delivered_turns[0].body)
        self.assertIn(f"assistant: {raw_asst}", v.delivered_turns[0].body)
        self.assertEqual(eng.verbatim_delivered_turns, frozenset({0}))

        # Probe M 12 paging trials with raw newlines + indentation + multilingual 4-byte UTF-8
        rows = [
            {
                "turn_idx": i,
                "batch_num": i // 3,
                "user_text": f"fee\n  中文🦜\t{('x  ' * i)}",
                "asst_text": "ack\n  ok",
            }
            for i in range(19)
        ]
        for size in range(1, 13):
            e = mod.PagedM0SearchEngine(
                mod.AuthorizedM0Snapshot("c", rows, turn_cutoff=15, withheld_turn_ids=[2, 5])
            )
            expect = set(range(16)) - {2, 5}
            cur = None
            data = {x: b"" for x in expect}
            while True:
                p1 = e.read_turns_verbatim(list(range(19)), max_bytes=size * size + 3, cursor=cur)
                self.assertLessEqual(p1.receipt.total_bytes, size * size + 3)
                for x in p1.delivered_turns:
                    self.assertEqual(x.offset, len(data[x.turn_idx]))
                    data[x.turn_idx] += x.body.encode("utf-8")
                self.assertTrue(all(x.byte_length == 0 for x in p1.receipt.withheld_turns if x.turn_idx not in expect))
                cur = p1.receipt.next_cursor
                if not cur:
                    break
            for i in expect:
                self.assertEqual(data[i], e.render_verbatim_turn(i).encode("utf-8"))
                self.assertIn(b"fee\n  \xe4\xb8\xad\xe6\x96\x87", data[i])
            self.assertEqual(e.verbatim_delivered_turns, expect)

    def test_i3_no_synthetic_role_tokens_in_role_all_and_no_inferred_effective_date(self) -> None:
        """Astra I3 (Probes B & M): Exclude presentation labels from role='all' index; keep missing dates unknown."""
        mod = _load_module()

        rows = [
            {"turn_idx": i, "batch_num": i // 3, "user_text": f"fee 中文🦜 {'x ' * i}", "asst_text": "ack"}
            for i in range(19)
        ]
        eng = mod.PagedM0SearchEngine(mod.AuthorizedM0Snapshot("c", rows))
        for role_word in ("user", "assistant"):
            for mode in ("exact_conjunction", "ranked"):
                res = eng.search_m0_paged(role_word, role="all", mode=mode)
                self.assertEqual(res.receipt.exact_total_matches, 0)
                self.assertEqual(res.matches, ())

        # Recorded-only turn must NOT match effective_date_range; effective-only turn must NOT match recorded_date_range.
        snap_dates = mod.AuthorizedM0Snapshot(
            "c",
            [
                {"turn_idx": 0, "user_text": "fee rec only", "recorded_date": "2024-01-01"},
                {"turn_idx": 1, "user_text": "fee eff only", "effective_date": "2024-01-01"},
                {"turn_idx": 2, "user_text": "fee multi eff", "event_dates": ["2024-01-01", "2024-02-02"]},
            ],
        )
        self.assertEqual(snap_dates.get_turn(0).effective_date, "")
        self.assertEqual(snap_dates.get_turn(0).effective_dates, ())
        self.assertEqual(snap_dates.get_turn(0).recorded_date, "2024-01-01")
        self.assertEqual(snap_dates.get_turn(1).recorded_date, "")
        self.assertEqual(snap_dates.get_turn(2).effective_dates, ("2024-01-01", "2024-02-02"))

        eng_d = mod.PagedM0SearchEngine(snap_dates)
        eff_res = eng_d.search_m0_paged("fee", effective_date_range=("2024-01-01", "2024-01-01"), order="chronological")
        self.assertEqual([m.turn_idx for m in eff_res.matches], [1, 2])
        eff_feb = eng_d.search_m0_paged("fee", effective_date_range=("2024-02-02", "2024-02-02"))
        self.assertEqual([m.turn_idx for m in eff_feb.matches], [2])
        rec_res = eng_d.search_m0_paged("fee", recorded_date_range=("2024-01-01", "2024-01-01"))
        self.assertEqual([m.turn_idx for m in rec_res.matches], [0])

    def test_i4_strict_units_disjunction_multiplicity_and_arbitrary_precision_decimal(self) -> None:
        """Astra I4 (Probe B): Refuse blank units, alternatives, per-turn multiplicity conflicts, and 28-digit rounding."""
        mod = _load_module()

        def run_single(text: str, *, unit: str | None = None, dedup_key: str = "turn_idx"):
            e = mod.PagedM0SearchEngine(mod.AuthorizedM0Snapshot("c", [{"turn_idx": 0, "user_text": text}]))
            p = e.search_m0_paged("fee")
            return e.reduce_result_handle(p.result_handle, op="sum_quantity", unit=unit, dedup_key=dedup_key)

        # 1) Untyped / unitless quantity with unit=None or blank unit="" MUST be refused.
        r_untyped = run_single("fee 12")
        self.assertEqual(r_untyped.status, "ambiguous_or_incompatible_units")
        self.assertIsNone(r_untyped.value)
        self.assertIsNone(r_untyped.exact_decimal)
        self.assertEqual(r_untyped.conflicting_turn_ids, (0,))

        r_blank_req = run_single("fee $12", unit="   ")
        self.assertEqual(r_blank_req.status, "ambiguous_or_incompatible_units")
        self.assertIsNone(r_blank_req.value)

        # 2) Disjunctive / alternative / range phrasing MUST be refused even if values match or dedup_key='mention'.
        for alt_text in (
            "fee $100 or $100",
            "fee $100 or $120",
            "fee $100/$120",
            "fee $100 vs $100",
            "fee between $100 and $150",
        ):
            for dk in ("turn_idx", "mention"):
                r_alt = run_single(alt_text, dedup_key=dk)
                self.assertEqual(r_alt.status, "ambiguous_alternative_values", msg=f"{alt_text} ({dk})")
                self.assertIsNone(r_alt.value)
                self.assertEqual(r_alt.conflicting_turn_ids, (0,))

        # 3) Multiple quantities in the same turn under default dedup_key='turn_idx' MUST be refused,
        # while explicit dedup_key='mention' sums non-disjunctive mentions cleanly.
        for multi_text in ("fee $12 and $14", "fee $12 and $12"):
            r_multi = run_single(multi_text, dedup_key="turn_idx")
            self.assertEqual(r_multi.status, "ambiguous_dedup_conflict")
            self.assertIsNone(r_multi.value)
            self.assertEqual(r_multi.conflicting_turn_ids, (0,))

        r_mention = run_single("fee $12 and $14", dedup_key="mention")
        self.assertEqual(r_mention.status, "exact")
        self.assertEqual(r_mention.unit, "USD")
        self.assertEqual(r_mention.exact_decimal, "26")

        # 4) Arbitrary-precision Decimal without 28-digit rounding or scientific E+ notation, plus comma currency code.
        r_29 = run_single("fee $12345678901234567890123456789")
        self.assertEqual(r_29.status, "exact")
        self.assertEqual(r_29.unit, "USD")
        self.assertEqual(r_29.exact_decimal, "12345678901234567890123456789")

        r_comma_usd = run_single("fee 1,000.25 USD")
        self.assertEqual(r_comma_usd.status, "exact")
        self.assertEqual(r_comma_usd.unit, "USD")
        self.assertEqual(r_comma_usd.exact_decimal, "1000.25")

        # Multi-turn 50-digit exact sum
        e_big = mod.PagedM0SearchEngine(
            mod.AuthorizedM0Snapshot(
                "c",
                [
                    {"turn_idx": 0, "user_text": "fee $" + ("9" * 50) + ".125"},
                    {"turn_idx": 1, "user_text": "fee $0.875"},
                ],
            )
        )
        p_big = e_big.search_m0_paged("fee")
        r_big = e_big.reduce_result_handle(p_big.result_handle, op="sum_quantity")
        self.assertEqual(r_big.status, "exact")
        self.assertEqual(r_big.unit, "USD")
        self.assertEqual(r_big.exact_decimal, "1" + ("0" * 50))


if __name__ == "__main__":
    unittest.main()
