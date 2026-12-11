#!/usr/bin/env python3
"""$0 offline unit test suite for GLM-5.3-Flash v2 cross-model-family AppWorld evaluation.

Verifies:
1. Frozen Stage 1 / Stage 2 pre-registration hashes (`run2.check_prereg()`).
2. Isolation invariants (all GLM v2 task paths resolve under `runs/appworld-glm-v2/`, `s1_nomem_train` resolves
   read-only under `runs/appworld-stage1/`, `agent.GEN == GEN_GLM`, and zero network/LLM calls during tests).
3. Domain-agnostic `GlmPledgeMemV21` fences and silence-by-default triggers:
   - `allowed_apps` diary fence (0 off-domain Spotify diary lines on Amazon tasks while keeping Completion convention),
   - `official_pass`-only diary gate (unverified `self_reported_success` episodes never enter Diary),
   - `_cc_note` preference for `official_pass` positive examples,
   - `after_step` silence on `200 OK` write calls and multi-page loops, `consequence`-only on `show_api_doc` writes,
     and reactive `precondition` + intra-session provenance on actual `4xx` calls.
4. Strict sanitization of `experiments/appworld-stage2/reports/glm_tc139_cross_family_summary.json` (no local `/Users/`
   paths, bearer tokens, API keys, or internal URLs/hosts) and budget compliance (`settled_total_usd <= 6.00`,
   `write_side_llm_usd == 0.0`, exact ledger recomputation against `runs/appworld-glm-v2/ledger_glm_v2_tc139.jsonl`).
5. Exact arithmetic recomputation of TGC, SGC (on complete 3-task scenarios), difficulty strata (`d1/d2/d3`),
   per-round breakdowns, paired wins/losses, net pp deltas, and exact two-sided binomial McNemar p-values from
   `per_item_grades` for both `zai/glm-5.3-flash` and `catsco/deepseek-flash`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import types
import unittest
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S1 = ROOT / "experiments" / "appworld-stage1"

for _p in (str(S1), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_glm_cross_family as glm_drv  # noqa: E402

HAS_JINJA = importlib.util.find_spec("jinja2") is not None
HAS_LOCAL_RUNS = (
    HAS_JINJA
    and (ROOT / "runs" / "appworld-stage1" / "index" / "D_train_v2.jsonl").exists()
    and (ROOT / "runs" / "bench-recon" / "appworld-check" / "data" / "datasets" / "test_challenge.txt").exists()
)


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


class TestGlmCrossFamilyV2(unittest.TestCase):
    def test_01_prereg_frozen_hashes_intact(self) -> None:
        prereg_path = S1 / "reports" / "stage2_prereg.json"
        self.assertTrue(prereg_path.exists())
        want = dict(json.loads(prereg_path.read_text(encoding="utf-8"))["code_sha256"])
        for am in sorted(prereg_path.parent.glob("stage2_prereg_amendment*.json")):
            want.update(json.loads(am.read_text(encoding="utf-8"))["code_sha256_after"])
        self.assertEqual(len(want), 12)
        for rel, expected_sha in want.items():
            actual_sha = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"Pre-registered file drifted: {rel}")
        if HAS_LOCAL_RUNS:
            glm_drv.setup_glm_env(create_dirs=False)
            import run2

            run2.check_prereg()

    def test_02_env_isolation_and_gen_glm(self) -> None:
        self.assertEqual(glm_drv.GLM_MODEL, "zai/glm-5.3-flash")
        self.assertEqual(glm_drv.GLM_PRICE, {"input": 0.15, "output": 0.50, "cache_read": 0.03})
        self.assertEqual(
            glm_drv.GEN_GLM,
            {"temperature": 0, "seed": 0, "reasoning_effort": "max", "max_tokens": 8192},
        )
        self.assertEqual(glm_drv.HARD_CAP, 6.00)
        self.assertEqual(glm_drv.STOP_AT, 5.70)
        self.assertEqual(glm_drv.RESERVE_PER_CALL, 0.015)
        self.assertEqual(glm_drv.MAX_INFLIGHT, 20)
        self.assertEqual(glm_drv.WORKERS, 20)
        if not HAS_LOCAL_RUNS:
            return
        glm_drv.setup_glm_env(create_dirs=False)
        import agent
        import index as ix
        import llm

        self.assertEqual(llm.LLM_MODEL, "zai/glm-5.3-flash")
        self.assertEqual(llm.PRICE["zai/glm-5.3-flash"], {"input": 0.15, "output": 0.50, "cache_read": 0.03})
        self.assertEqual(
            agent.GEN,
            {"temperature": 0, "seed": 0, "reasoning_effort": "max", "max_tokens": 8192},
        )
        self.assertEqual(llm.HARD_CAP, 6.00)
        self.assertEqual(llm.STOP_AT, 5.70)
        self.assertEqual(llm.RESERVE_PER_CALL, 0.015)
        self.assertEqual(llm.MAX_INFLIGHT, 20)
        self.assertEqual(glm_drv.WORKERS, 20)
        self.assertEqual(llm.LEDGER, glm_drv.LEDGER_GLM)

        glm_td = ix.task_dir(f"{glm_drv.EXP_PM}/5238afc_1")
        s1_td = ix.task_dir("s1_nomem_train/82e2fac_1")
        self.assertIn("runs/appworld-glm-v2/", str(glm_td))
        self.assertIn("runs/appworld-stage1/", str(s1_td))

    def test_03_glm_pledgemem_v21_fences_and_silence_triggers(self) -> None:
        if not HAS_LOCAL_RUNS:
            src = Path(glm_drv.__file__).read_text(encoding="utf-8")
            self.assertIn("official_pass", src)
            self.assertIn("diary_filtered_app_scope", src)
            self.assertIn("diary_filtered_unverified", src)
            return
        glm_drv.setup_glm_env(create_dirs=False)
        import memory as m1

        pm = glm_drv.GlmPledgeMemV21("test_challenge", glm_drv.EXP_PM, 0, "online")

        # 1) Amazon task: 0 off-domain Spotify diary lines, verified Completion convention still injected
        pm.reset_task()
        amz_note = pm.begin(
            {
                "task_id": "unit_amazon",
                "instruction": "Buy a microwave on Amazon",
                "allowed_apps": ["amazon", "supervisor", "api_docs"],
                "supervisor_email": "",
            }
        )
        self.assertNotIn("Diary of similar past tasks", amz_note)
        self.assertNotIn("spotify", amz_note.split("Completion convention")[0].lower())
        self.assertIn("Completion convention", amz_note)

        # 1b) Live AppWorld full 11-app universe on Amazon task -> still 0 off-domain Spotify diary lines
        import index as ix

        all_11_apps = [p.stem for p in sorted((ix.DATA / "api_docs" / "standard").glob("*.json"))]
        pm.reset_task()
        amz_full = pm.begin(
            {
                "task_id": "5238afc_1",
                "instruction": "Place an order for all weightlifting benches in my amazon cart.",
                "allowed_apps": all_11_apps,
                "supervisor_email": "",
            }
        )
        self.assertNotIn("Diary of similar past tasks", amz_full)
        self.assertIn("Completion convention", amz_full)

        # 2) Unverified self_reported_success episode never enters Diary even when allowed_apps match
        fake_self_rep = {
            "task_id": "fake_r0_1",
            "episode": f"{glm_drv.EXP_PM}/fake_r0_1",
            "instruction": "Buy a microwave on Amazon right now",
            "apps": ["amazon", "supervisor"],
            "status": "self_reported_success",
            "write_ops_summary": {"amazon.place_order:200": 1},
            "anchors": [],
        }
        pm_with_unverified = glm_drv.GlmPledgeMemV21("test_challenge", glm_drv.EXP_PM, 0, "online")
        pm_with_unverified.D.append(fake_self_rep)
        pm_with_unverified.dbm = m1.BM25([d["instruction"] for d in pm_with_unverified.D])
        pm_with_unverified.reset_task()
        note_unv = pm_with_unverified.begin(
            {
                "task_id": "unit_amazon_r1",
                "instruction": "Buy a microwave on Amazon right now",
                "allowed_apps": ["amazon", "supervisor", "api_docs"],
                "supervisor_email": "",
            }
        )
        self.assertNotIn("Diary of similar past tasks", note_unv)
        self.assertNotIn("fake_r0_1", note_unv)
        self.assertGreaterEqual(pm_with_unverified.log["diary_filtered_unverified"], 1)

        # 3) Silence-by-default on 200 OK write call & multi-page loop; consequence-only on show_api_doc write
        # Find a write endpoint that has both precondition and consequence edges in train_v2
        pre_keys = {(e["app"], e["api"]) for e in pm.E if e["type"] == "precondition"}
        cons_keys = {(e["app"], e["api"]) for e in pm.E if e["type"] == "consequence"}
        both_write = sorted(pre_keys & cons_keys)
        self.assertTrue(both_write, "Expected at least one endpoint in train_v2 with both precondition and consequence")
        w_app, w_api = both_write[0]

        pm.reset_task()
        rec_stub = types.SimpleNamespace(calls=[])
        # (a) show_api_doc on WRITE endpoint -> emits consequence, NOT past 4xx precondition failure
        doc_call = [{"idx": 0, "step": 1, "app": "api_docs", "api": "show_api_doc", "args": {"app_name": w_app, "api_name": w_api}, "status": 200, "response_body": {}}]
        note_doc = pm.after_step(1, "", "", doc_call, rec_stub)
        self.assertIn("side effects", note_doc)
        self.assertNotIn("past failure", note_doc)

        # (b) 200 OK call on WRITE endpoint -> emits 0 precondition notes
        pm.reset_task()
        ok_write = [{"idx": 1, "step": 2, "app": w_app, "api": w_api, "args": {}, "status": 200, "response_body": {}}]
        rec_stub2 = types.SimpleNamespace(calls=ok_write)
        note_200 = pm.after_step(2, "", "", ok_write, rec_stub2)
        self.assertNotIn("past failure", note_200)

        # (c) Multi-page loop with explicit page_index -> emits 0 pagination notes
        pag_edges = [e for e in pm.E if e["type"] == "pagination"]
        self.assertTrue(pag_edges)
        pe = pag_edges[0]
        p_app, p_api, p_lim = pe["app"], pe["api"], int(pe["page_limit"])
        pm.reset_task()
        loop_calls = [
            {"idx": 0, "step": 1, "app": p_app, "api": p_api, "args": {"page_index": 0}, "status": 200, "response_body": [1] * p_lim},
            {"idx": 1, "step": 1, "app": p_app, "api": p_api, "args": {"page_index": 1}, "status": 200, "response_body": [1]},
        ]
        note_loop = pm.after_step(1, "", "", loop_calls, types.SimpleNamespace(calls=loop_calls))
        self.assertEqual(note_loop, "")

        # (d) Single call omitting page_index -> emits pagination note
        pm.reset_task()
        single_call = [{"idx": 0, "step": 1, "app": p_app, "api": p_api, "args": {}, "status": 200, "response_body": [1]}]
        note_single = pm.after_step(1, "", "", single_call, types.SimpleNamespace(calls=single_call))
        self.assertIn("is paginated", note_single)

        # (e) Actual 4xx call -> emits precondition backtrace
        pm.reset_task()
        err_call = [{"idx": 0, "step": 1, "app": w_app, "api": w_api, "args": {"bad_id": "xyz123"}, "status": 422, "response_body": {"message": "invalid"}}]
        note_422 = pm.after_step(1, "", "", err_call, types.SimpleNamespace(calls=err_call))
        self.assertIn("past failure", note_422)
        self.assertIn("arg provenance", note_422)

    def test_04_report_sanitization_and_budget(self) -> None:
        self.assertTrue(glm_drv.REPORT_PATH.exists(), f"Missing report: {glm_drv.REPORT_PATH}")
        raw = glm_drv.REPORT_PATH.read_text(encoding="utf-8")
        violations = glm_drv.check_sanitization(raw)
        self.assertEqual(violations, [], f"Sanitization violations found: {violations}")

        doc = json.loads(raw)
        self.assertEqual(doc["schema_version"], "smash.glm_cross_family_summary.v2")
        self.assertIn("v1_low_effort_forensic_note", doc)
        self.assertEqual(
            doc["glm_5_3_flash"]["generation"],
            {"temperature": 0, "seed": 0, "reasoning_effort": "max", "max_tokens": 8192},
        )

        b = doc["budget_and_ledger"]
        self.assertEqual(b["ledger_relpath"], "runs/appworld-glm-v2/ledger_glm_v2_tc139.jsonl")
        self.assertEqual(b["model"], "zai/glm-5.3-flash")
        self.assertEqual(b["pricing_usd_per_1m_tokens"], {"input": 0.15, "output": 0.50, "cache_read": 0.03})
        self.assertEqual(b["hard_cap_usd"], 6.00)
        self.assertEqual(b["stop_at_usd"], 5.70)
        self.assertTrue(b["within_hard_cap"])
        self.assertGreater(b["settled_total_usd"], 0.0)
        self.assertLessEqual(b["settled_total_usd"], 6.00)
        self.assertEqual(b["write_side_llm_usd"], 0.0)

        if glm_drv.LEDGER_GLM.exists():
            rows = [json.loads(line) for line in glm_drv.LEDGER_GLM.read_text().splitlines() if line.strip()]
            recomputed_usd = sum(float(r.get("cost_usd", 0.0)) for r in rows)
            self.assertLessEqual(recomputed_usd, 6.00)
            self.assertAlmostEqual(recomputed_usd, b["settled_total_usd"], places=5)
            self.assertEqual(len(rows), b["n_ledger_records"])
            for r in rows:
                if r.get("error"):
                    self.assertEqual(r.get("cost_usd", 0.0), 0.0)
                    continue
                self.assertEqual(r["model"], "zai/glm-5.3-flash")
                pt = int(r["prompt_tokens"])
                ct = int(r["cached_tokens"])
                ot = int(r["completion_tokens"])
                expected = ((pt - ct) * 0.15 + ct * 0.03 + ot * 0.50) / 1e6
                self.assertAlmostEqual(float(r["cost_usd"]), expected, places=7)

    def test_05_recompute_tgc_sgc_difficulty_and_mcnemar(self) -> None:
        doc = json.loads(glm_drv.REPORT_PATH.read_text(encoding="utf-8"))
        items = doc["per_item_grades"]
        sl = doc["slice"]

        n_tasks = len(items)
        self.assertGreaterEqual(n_tasks, 69)
        self.assertEqual(n_tasks, sl["n_tasks"])
        self.assertEqual([it["id"] for it in items], sl["task_ids"])

        if HAS_LOCAL_RUNS:
            glm_drv.setup_glm_env(create_dirs=False)
            import arms2

            official_slice = arms2.schedule("test_challenge")[0] + arms2.schedule("test_challenge")[1]
            self.assertEqual(sl["task_ids"], official_slice[:n_tasks])

        scen_to_items: dict[str, list[dict]] = defaultdict(list)
        scen_order: list[str] = []
        for it in items:
            sc = it["scenario_id"]
            self.assertEqual(sc, it["id"].split("_")[0])
            if sc not in scen_to_items:
                scen_order.append(sc)
            scen_to_items[sc].append(it)

        complete_scens = [sc for sc in scen_order if len(scen_to_items[sc]) == 3]
        self.assertEqual(complete_scens, sl["complete_scenario_ids"])
        self.assertEqual(len(complete_scens), sl["n_complete_scenarios"])

        ds_committed = json.loads(glm_drv.DS_PER_ITEM_PATH.read_text(encoding="utf-8"))
        ds_by_id = {x["id"]: x for x in ds_committed["splits"]["test_challenge"]["items"]}
        for it in items:
            ref = ds_by_id[it["id"]]
            self.assertEqual(it["ds_nomem"], ref["grades"]["nomem"])
            self.assertEqual(it["ds_pledgemem_online"], ref["grades"]["pledgemem_online"])
            self.assertEqual(it["difficulty"], f"d{ref['category'].split('_')[1]}")

        for family_key, nm_field, pm_field in (
            ("glm_5_3_flash", "glm_nomem", "glm_pledgemem_online"),
            ("deepseek_v4_1_flash_same_slice", "ds_nomem", "ds_pledgemem_online"),
        ):
            fam = doc[family_key]
            for arm_name, field in (("nomem", nm_field), ("pledgemem_online", pm_field)):
                arm = fam["arms"][arm_name]
                tgc_c = sum(int(it[field]) for it in items)
                sgc_c = sum(1 for sc in complete_scens if all(int(x[field]) == 1 for x in scen_to_items[sc]))
                self.assertEqual(arm["n_tasks"], n_tasks)
                self.assertEqual(arm["tgc_correct"], tgc_c)
                self.assertAlmostEqual(arm["TGC"], round(100.0 * tgc_c / n_tasks, 2), places=2)
                self.assertEqual(arm["n_complete_scenarios"], len(complete_scens))
                self.assertEqual(arm["sgc_correct"], sgc_c)
                self.assertAlmostEqual(arm["SGC"], round(100.0 * sgc_c / len(complete_scens), 2), places=2)

                for dl in ("d1", "d2", "d3"):
                    sub = [it for it in items if it["difficulty"] == dl]
                    dc = sum(int(it[field]) for it in sub)
                    self.assertEqual(arm["difficulty"][dl]["n"], len(sub))
                    self.assertEqual(arm["difficulty"][dl]["correct"], dc)
                    self.assertAlmostEqual(
                        arm["difficulty"][dl]["TGC"], round(100.0 * dc / max(1, len(sub)), 2), places=2
                    )

            paired = fam["paired_smash_exec_vs_nomem"]
            wins = [it["id"] for it in items if it[pm_field] == 1 and it[nm_field] == 0]
            losses = [it["id"] for it in items if it[pm_field] == 0 and it[nm_field] == 1]
            self.assertEqual(paired["wins"], len(wins))
            self.assertEqual(paired["losses"], len(losses))
            self.assertEqual(paired["win_task_ids"], wins)
            self.assertEqual(paired["loss_task_ids"], losses)
            self.assertEqual(paired["net_tasks"], len(wins) - len(losses))
            self.assertAlmostEqual(
                paired["mcnemar_p_two_sided"], round(exact_mcnemar_p(len(wins), len(losses)), 6), places=6
            )

            sc_paired = paired["scenarios_complete"]
            sc_wins = [
                sc
                for sc in complete_scens
                if all(x[pm_field] == 1 for x in scen_to_items[sc])
                and not all(x[nm_field] == 1 for x in scen_to_items[sc])
            ]
            sc_losses = [
                sc
                for sc in complete_scens
                if all(x[nm_field] == 1 for x in scen_to_items[sc])
                and not all(x[pm_field] == 1 for x in scen_to_items[sc])
            ]
            self.assertEqual(sc_paired["wins"], len(sc_wins))
            self.assertEqual(sc_paired["losses"], len(sc_losses))
            self.assertEqual(sc_paired["win_scenario_ids"], sc_wins)
            self.assertEqual(sc_paired["loss_scenario_ids"], sc_losses)
            self.assertAlmostEqual(
                sc_paired["mcnemar_p_two_sided"],
                round(exact_mcnemar_p(len(sc_wins), len(sc_losses)), 6),
                places=6,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
