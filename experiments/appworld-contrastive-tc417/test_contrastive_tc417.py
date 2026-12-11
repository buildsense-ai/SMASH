"""Offline unit tests for SMASH AppWorld 417-TC Contrastive Branch."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import contrastive_arm as ca  # noqa: E402
import runner as rn  # noqa: E402


class TestContrastiveTC417(unittest.TestCase):
    def test_prompt_is_domain_agnostic(self) -> None:
        p = ca.WATCHDOG_SYSTEM_PROMPT.lower()
        for forbidden in ("gmail", "amazon", "venmo", "spotify", "wish_list", "forward_email_thread", "reply_to_email", "place_order"):
            self.assertNotIn(forbidden, p, f"Domain-specific token {forbidden!r} found in WATCHDOG_SYSTEM_PROMPT")

    def test_verify_contrastive_card_enforces_400b_quote_and_secret_masking(self) -> None:
        turn_blob = (
            "[Episode train/t1 | official_pass | step 3]\n"
            "apis.mail.send_item(item_id=12, preserve_meta=True, token='<secret>')\n"
            "output:\n{\"ok\": true}"
        )
        secret_re = re.compile(re.escape("super_secret_tok_999"))
        raw = {
            "invariant": "Use preserve_meta=True when forwarding with edits; never pass super_secret_tok_999 " + ("x" * 300),
            "quote": "preserve_meta=True",
            "do_not_copy": "extra_upload_step super_secret_tok_999 " + ("y" * 200),
            "pointer": "Turn 7",
        }
        card, meta = ca.verify_contrastive_card(raw, turn_k=7, turn_blob=turn_blob, secret_re=secret_re)
        self.assertLessEqual(ca.nb(card), 400)
        self.assertTrue(meta["quote_verified"])
        self.assertIn('[quote: "preserve_meta=True"]', card)
        self.assertNotIn("super_secret_tok_999", card)
        self.assertIn("POINTER: Turn 7", card)

        # Raw quote containing <secret> placeholder must be repinned to a clean verbatim span
        raw_masked_quote = {
            "invariant": "Pass preserve_meta=True.",
            "quote": "token='<secret>'",
            "do_not_copy": "none",
            "pointer": "Turn 7",
        }
        card2, meta2 = ca.verify_contrastive_card(
            raw_masked_quote,
            turn_k=7,
            turn_blob=turn_blob,
            secret_re=secret_re,
            preferred_tokens=["preserve_meta"],
        )
        self.assertTrue(meta2["repinned"])
        self.assertTrue(meta2["quote_verified"])
        self.assertNotIn("<secret>", meta2["verified_quote"])
        self.assertIn("preserve_meta=True", card2)

    def test_secret_key_word_boundaries_and_gateway_budget_cap(self) -> None:
        for secret_field in ("access_token", "user.password", "items[].pin", "api_secret", "auth_token", "authorization", "cvv", "ssn"):
            self.assertTrue(ca.is_secret_key(secret_field), f"Expected secret match for {secret_field!r}")
        for benign_field in ("author", "book.authors[]", "shipping_address", "shopping_cart", "pinned_note", "passengers", "auth.status"):
            self.assertFalse(ca.is_secret_key(benign_field), f"Unexpected false-positive secret match for {benign_field!r}")

        self.assertEqual(rn.normalize_chat_url("http://127.0.0.1:3425/v1"), "http://127.0.0.1:3425/v1/chat/completions")
        self.assertEqual(rn.normalize_chat_url("http://127.0.0.1:3425/v1/chat/completions"), "http://127.0.0.1:3425/v1/chat/completions")
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.jsonl"
            ledger.write_text(json.dumps({"cost_usd": 0.99}) + "\n", encoding="utf-8")
            client = rn.GatewayClient(api_key="magpie", ledger_path=ledger, hard_cap_usd=1.00)
            self.assertAlmostEqual(client.spent_usd(), 0.99, places=4)
            with self.assertRaises(rn.BudgetExceeded):
                client._check_budget()

    def test_online_bank_zero_gt_and_silence_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta_dir = root / "meta"
            (meta_dir / "datasets").mkdir(parents=True)
            (meta_dir / "api_docs" / "standard").mkdir(parents=True)
            (meta_dir / "tasks" / "t1").mkdir(parents=True)
            (meta_dir / "tasks" / "t2").mkdir(parents=True)
            (meta_dir / "datasets" / "train.txt").write_text("t1\nt2\n", encoding="utf-8")
            (meta_dir / "datasets" / "test_challenge.txt").write_text("\n".join(f"tc_{i}" for i in range(417)) + "\n", encoding="utf-8")

            # Fake generic app schema
            (meta_dir / "api_docs" / "standard" / "notes.json").write_text(
                json.dumps(
                    {
                        "share_note": {
                            "method": "POST",
                            "parameters": [
                                {"name": "access_token", "required": True},
                                {"name": "note_id", "required": True},
                                {"name": "keep_tags", "required": False, "default": False},
                            ],
                        },
                        "list_notes": {
                            "method": "GET",
                            "parameters": [
                                {"name": "page_index", "required": False, "default": 0},
                                {"name": "page_limit", "required": False, "default": 5},
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            (meta_dir / "api_docs" / "standard" / "supervisor.json").write_text(
                json.dumps(
                    {
                        "complete_task": {
                            "method": "POST",
                            "parameters": [
                                {"name": "answer", "required": False, "default": None},
                                {"name": "status", "required": False, "default": "success"},
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            (meta_dir / "tasks" / "t1" / "specs.json").write_text(
                json.dumps({"instruction": "Share my budget note with Alex while preserving tags.", "supervisor": {"email": "u1@example.com"}}),
                encoding="utf-8",
            )
            (meta_dir / "tasks" / "t2" / "specs.json").write_text(
                json.dumps({"instruction": "Delete my old calendar reminder.", "supervisor": {"email": "u2@example.com"}}),
                encoding="utf-8",
            )

            m0_t1 = root / "m0" / "train_seed" / "t1"
            m0_t1.mkdir(parents=True)
            calls_t1 = [
                {
                    "idx": 0,
                    "step": 1,
                    "method": "post",
                    "url": "/notes/share",
                    "app": "notes",
                    "api": "share_note",
                    "args": {"access_token": "tok_donor_secret_12345", "note_id": 9, "keep_tags": True},
                    "status": 200,
                    "response_body": {"ok": True},
                },
                {
                    "idx": 1,
                    "step": 2,
                    "method": "post",
                    "url": "/supervisor/complete",
                    "app": "supervisor",
                    "api": "complete_task",
                    "args": {"status": "success"},
                    "status": 200,
                    "response_body": {"ok": True},
                },
            ]
            (m0_t1 / "api_calls_full.jsonl").write_text("\n".join(json.dumps(c) for c in calls_t1) + "\n", encoding="utf-8")
            (m0_t1 / "trajectory.json").write_text(
                json.dumps(
                    {
                        "completed": True,
                        "n_steps": 2,
                        "steps": [
                            {"step": 1, "code": "apis.notes.share_note(access_token='tok_donor_secret_12345', note_id=9, keep_tags=True)", "output": "ok"},
                            {"step": 2, "code": "apis.supervisor.complete_task()", "output": "done"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            meta = ca.MetaStore(meta_dir)
            # Verify 6-round schedule sums to 417
            sched = meta.schedule("test_challenge", 6)
            self.assertEqual(len(sched), 6)
            self.assertEqual(sum(len(r) for r in sched), 417)

            bank = ca.OnlineBank(meta, "test_bank")
            self.assertTrue(bank.add_episode("train_seed", "t1", m0_t1, official_pass=True))
            bank.finalize()

            # Secret must be masked in stored turns
            self.assertNotIn("tok_donor_secret_12345", bank.turns[0]["user_text"])
            self.assertIn("<secret>", bank.turns[0]["user_text"])

            # High-overlap task triggers Watchdog card on show_api_doc(notes, share_note)
            arm = ca.ContrastiveTC417Arm(bank, watchdog_llm_fn=None)
            arm.begin({"task_id": "q1", "instruction": "Share my budget note with Sam and preserve tags."})
            note = arm.after_step(
                1,
                "apis.api_docs.show_api_doc(app_name='notes', api_name='share_note')",
                "doc",
                [{"app": "api_docs", "api": "show_api_doc", "args": {"app_name": "notes", "api_name": "share_note"}, "status": 200}],
            )
            self.assertIn("[Contrastive Watchdog Card | notes.share_note]", note)
            self.assertEqual(arm.log["watchdog_cards_emitted"], 1)
            self.assertTrue(arm.log["watchdog_cards"][0]["quote_verified"])

            # Quiet step stays 100% silent
            quiet = arm.after_step(2, "print(1+1)", "2", [])
            self.assertEqual(quiet, "")
            self.assertEqual(arm.log["silent_steps"], 1)

            # Unrelated task stays silent even on show_api_doc
            arm2 = ca.ContrastiveTC417Arm(bank, watchdog_llm_fn=None)
            arm2.begin({"task_id": "q2", "instruction": "Buy groceries from supermarket checkout."})
            note2 = arm2.after_step(
                1,
                "apis.api_docs.show_api_doc(app_name='notes', api_name='share_note')",
                "doc",
                [{"app": "api_docs", "api": "show_api_doc", "args": {"app_name": "notes", "api_name": "share_note"}, "status": 200}],
            )
            self.assertEqual(note2, "")
            self.assertEqual(arm2.log["watchdog_cards_emitted"], 0)

            # DO_NOT_COPY optional arg names or same-named endpoints on another app must not poison _forbidden_apis
            (meta_dir / "api_docs" / "standard" / "other_app.json").write_text(
                json.dumps(
                    {
                        "share_note": {
                            "method": "POST",
                            "parameters": [{"name": "note_id", "required": True}],
                        }
                    }
                ),
                encoding="utf-8",
            )
            arm3 = ca.ContrastiveTC417Arm(
                bank,
                watchdog_llm_fn=lambda _s, _u, _m: {
                    "content": json.dumps(
                        {
                            "invariant": "Pass keep_tags=True.",
                            "quote": "keep_tags=True",
                            "do_not_copy": "keep_tags=False, list_notes, share_note",
                            "pointer": "Turn 0",
                        }
                    )
                },
            )
            arm3.begin({"task_id": "q3", "instruction": "Share my budget note with Sam and preserve tags."})
            arm3.after_step(
                1,
                "apis.api_docs.show_api_doc(app_name='notes', api_name='share_note')",
                "doc",
                [{"app": "api_docs", "api": "show_api_doc", "args": {"app_name": "notes", "api_name": "share_note"}, "status": 200}],
            )
            self.assertEqual(arm3._forbidden_apis, set())


if __name__ == "__main__":
    unittest.main()
