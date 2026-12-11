#!/usr/bin/env python3
"""Cross-model-family AppWorld Stage 2 evaluation driver (`zai/glm-5.3-flash`, v2).

Evaluates `No-Mem` (`s2_glm_v2_nomem_tc139`) vs. `$0`-write `SMASH-Exec` (`s2_glm_v2_pledgemem_online_tc139`,
domain-agnostic `GlmPledgeMemV21` online) on the first 2 official online rounds of `Test-Challenge`
(`69 + 70 = 139` tasks, `46` complete 3-task scenarios + `1` trailing task `cb4ee7a_1`) under a strict `$6.00`
USD hard cap, with matched `GEN_GLM` (`reasoning_effort="max"`, `max_tokens=8192`) on both arms.

Invariants:
- All 12 pre-registered Stage 1 / Stage 2 files are untouched and verified via `run2.check_prereg()`.
- Nothing is written into `runs/appworld-stage1/` (read-only for `train_v2` + `s1_nomem_train` M0 anchors),
  `runs/appworld-stage2/`, or `runs/appworld-glm/` (v1 preserved untouched for historical reference).
- All v2 runtime artifacts and ledger records go exclusively under `runs/appworld-glm-v2/`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S1 = ROOT / "experiments" / "appworld-stage1"

RUN_GLM = ROOT / "runs" / "appworld-glm-v2"
AW_ROOT = RUN_GLM / "aw_root"
OUTPUTS = AW_ROOT / "experiments" / "outputs"
INDEX_GLM = RUN_GLM / "index"
RESULTS_GLM = RUN_GLM / "results"
LEDGER_GLM = RUN_GLM / "ledger_glm_v2_tc139.jsonl"
LOCK_GLM = RUN_GLM / ".ledger_glm_v2_tc139.lock"
DATA_SRC = ROOT / "runs" / "bench-recon" / "appworld-check" / "data"

REPORT_PATH = HERE / "reports" / "glm_tc139_cross_family_summary.json"
DS_PER_ITEM_PATH = HERE / "reports" / "per_item_grades.json"

SPLIT = "test_challenge"
EXP_NM = "s2_glm_v2_nomem_tc139"
EXP_PM = "s2_glm_v2_pledgemem_online_tc139"

GLM_MODEL = "zai/glm-5.3-flash"
GLM_PRICE = {"input": 0.15, "output": 0.50, "cache_read": 0.03}
GEN_GLM = {"temperature": 0, "seed": 0, "reasoning_effort": "max", "max_tokens": 8192}
META_APPS = frozenset({"supervisor", "api_docs"})

HARD_CAP = 6.00
WORKERS = 20
RESERVE_PER_CALL = 0.015
MAX_INFLIGHT = 20
STOP_AT = 5.70  # 6.00 - 0.015 * 20

_ORIG_S1_TASK_DIR = None
_MEM = None
GlmPledgeMemV21 = None  # Bound lazily in setup_glm_env() after s2env redirection


def _define_glm_pledgemem_cls():
    """Construct domain-agnostic GlmPledgeMemV21 subclass after s2env paths are redirected."""
    import arms2
    import cc21
    import index as ix
    import memory as m1

    class _GlmPledgeMemV21(arms2.PledgeMemV21):
        """Domain-agnostic PledgeMemV21 with app-scope diary fence, official_pass diary gate,
        and silence-by-default after_step triggers."""

        name = "pledgemem_v21"

        def reset_task(self):
            super().reset_task()
            self._diary_deferred = False
            self._instruction = ""
            self.log.update(
                {
                    "diary_injected": 0,
                    "diary_deferred_injected": 0,
                    "diary_filtered_unverified": 0,
                    "diary_filtered_app_scope": 0,
                }
            )

        @staticmethod
        def _universe_apps() -> set[str]:
            return {p.stem for p in (ix.DATA / "api_docs" / "standard").glob("*.json")} - META_APPS

        def _resolve_task_apps(self, ctx: dict) -> tuple[set[str], bool]:
            allowed = set(ctx.get("allowed_apps") or ()) - META_APPS
            if not allowed:
                return set(), False
            universe = self._universe_apps()
            if universe and allowed < universe:
                return allowed, False
            instr = ctx.get("instruction") or ""
            mentioned = {
                a
                for a in allowed
                if re.search(r"\b" + re.escape(a.replace("_", " ")) + r"s?\b", instr, flags=re.IGNORECASE)
            }
            return mentioned, (not bool(mentioned))

        def _select_diary_items(self, instruction: str, task_apps: set[str]) -> list[str]:
            if not task_apps:
                return []
            sc = self.dbm.scores(instruction)
            eligible = []
            for i, d in enumerate(self.D):
                if sc[i] <= 0:
                    continue
                if d.get("status") != "official_pass":
                    self.log["diary_filtered_unverified"] += 1
                    continue
                d_apps = set(d.get("apps") or ()) - META_APPS
                if not d_apps or not (d_apps <= task_apps):
                    self.log["diary_filtered_app_scope"] += 1
                    continue
                eligible.append(i)
            order = sorted(eligible, key=lambda i: -sc[i])[:3]
            items = []
            for i in order:
                d = self.D[i]
                ok = all(self._anchor_ok(a) for a in d["anchors"][:5])
                if not ok:
                    self.log["withheld"] += 1
                    self.log["withheld_reasons"]["diary_anchor_unresolved"] += 1
                    continue
                items.append(
                    f"- [{d['episode']} | {d['status']}] {d['instruction']} | apps: {', '.join(d['apps'])} | "
                    f"writes: {json.dumps(d['write_ops_summary'])}"
                )
            return items

        def _cc_note(self, instruction: str) -> str:
            form = cc21.form_key(instruction)
            self.log["cc_form"] = form
            ok = []
            for e in self.cc:
                r, why = self.verify(e)
                if r is None:
                    self.log["cc_withheld"] += 1
                    self.log["withheld"] += 1
                    self.log["withheld_reasons"][why] += 1
                else:
                    self.log["cc_verified"] += 1
                    ok.append(e)
            passed = [e for e in ok if e["source_status"] == "official_pass"]
            d = cc21.decide(form, passed)
            self.log["cc_decision"], self.log["cc_support"] = d["decision"], d["support"]
            sc = self.ccbm.scores(instruction) if self.ccbm else []
            # Prefer official_pass examples first; only fall back to self_reported_success if < 2 official_pass match.
            order = sorted(
                range(len(self.cc)),
                key=lambda i: (self.cc[i]["source_status"] != "official_pass", -sc[i], self.cc[i]["id"]),
            )
            okid = {e["id"] for e in ok}
            good = ("official_pass", "self_reported_success")
            if d["decision"] == "abstain":
                ex = [
                    self.cc[i]
                    for i in order
                    if self.cc[i]["id"] in okid and self.cc[i]["source_status"] in good and sc[i] > 0
                ][: self.CC_EXAMPLES]
                if not ex:
                    return ""
                lines = [
                    "Completion convention: no rule given - too few verified past tasks share this instruction's surface form. "
                    "Nearest verified past cases (each traced to its raw complete_task log line):"
                ]
                for e in ex:
                    lines.append(self._ex_line(e))
                    self.log["edge_ids"].append(e["id"])
                return "\n".join(lines)
            na, nq = d["stat"].get("action", 0), d["stat"].get("query", 0)
            verdict = (
                "called apis.supervisor.complete_task() with NO answer argument"
                if na > nq
                else "called apis.supervisor.complete_task(answer=<minimal value>)"
            )
            lines = [
                f"Completion convention (verified: each case traced to its raw past complete_task log line): "
                f"this instruction is {form}-form; of {nq + na} verified past {form}-form tasks graded correct, "
                f"{max(na, nq)} {verdict}"
                + (f" and {min(na, nq)} did the opposite." if min(na, nq) else ".")
                + (" Passing an answer on a do-something task is graded as a failure." if na > nq else "")
            ]
            shown = 0
            for i in order:
                e = self.cc[i]
                if e["id"] not in okid or cc21.form_key(e["instruction"]) != form or e["source_status"] not in good:
                    continue
                lines.append(self._ex_line(e))
                self.log["edge_ids"].append(e["id"])
                shown += 1
                if shown >= self.CC_EXAMPLES:
                    break
            for e in ok:
                if (
                    e["source_status"] == "official_fail"
                    and cc21.form_key(e["instruction"]) == form
                    and e["answer_given"] == (na > nq)
                ):
                    lines.append(self._ex_line(e, "- counter-example "))
                    self.log["edge_ids"].append(e["id"])
                    break
            return "\n".join(lines)

        def begin(self, ctx):
            self._instruction = ctx.get("instruction") or ""
            task_apps, self._diary_deferred = self._resolve_task_apps(ctx)
            items = self._select_diary_items(self._instruction, task_apps)
            packed = m1.pack(items, "Diary of similar past tasks (verified against raw logs):\n", 1500)
            if packed:
                self.log["diary_injected"] += packed.count("\n- [")
            note = ("\n\n" + packed.rstrip("\n")) if packed else ""
            cc = self._cc_note(self._instruction)
            out = note + ("\n\n" + cc if cc else "")
            self.log["begin_chars"] = len(out)
            return out

        def after_step(self, step, code, output, new_calls, rec):
            errs, prep, recall = [], [], []
            real = [c for c in new_calls if c.get("app") and c.get("app") != "api_docs"]
            session = [c for c in rec.calls if c.get("app") and c.get("app") != "api_docs"]

            # ---- Step 2: reactive 4xx recovery (verified precondition fix_diff + intra-session handle_flow provenance)
            for c in real:
                if not ix.is_4xx(c):
                    continue
                sig = ix.error_sig(c)
                good = self._edges("precondition", c["app"], c["api"], 1, lambda e, s=sig: e["error_sig"] == s) or (
                    self._edges("precondition", c["app"], c["api"], 1)
                )
                for e, r in good:
                    self.shown.add(e["id"])
                    self.log["backtraces"] += 1
                    errs.append(self._r_pre(e, r))
                prov = []
                for k, v in (c.get("args") or {}).items():
                    fk = ix.flow_key(v)
                    if k in ix.SKIP_FLOW_ARGS or fk is None:
                        continue
                    src = next(
                        (
                            (p, path)
                            for p in reversed([x for x in session if x["idx"] < c["idx"] and x["status"] == 200])
                            for path, val in ix.leaves(p["response_body"])
                            if ix.flow_key(val) == fk
                        ),
                        None,
                    )
                    prov.append(
                        f"{k}={m1.trunc(json.dumps(v, default=str), 40)} <- this session call#{src[0]['idx']} {src[0]['app']}.{src[0]['api']} `{src[1]}`"
                        if src
                        else f"{k}={m1.trunc(json.dumps(v, default=str), 40)} <- not found in any earlier API output this session"
                    )
                if prov:
                    self.log["flow_provenance"] += 1
                    msg = (
                        c["response_body"].get("message")
                        if isinstance(c["response_body"], dict)
                        else c["response_body"]
                    )
                    errs.append(
                        f"[session] call#{c['idx']} {c['app']}.{c['api']} -> {c['status']} \"{m1.trunc(msg, 120)}\"; arg provenance: "
                        + "; ".join(prov)
                    )

            # ---- write-prep: consequence ONLY on show_api_doc for WRITE endpoints (no speculative 422 dumps)
            doc_endpoints: set[tuple[str, str]] = set()
            for c in new_calls:
                if c.get("app") == "api_docs" and c.get("api") == "show_api_doc":
                    a = c.get("args") or {}
                    app, api = a.get("app_name"), a.get("api_name")
                    if app and api:
                        doc_endpoints.add((app, api))
                        if ix.api_method(app, api) in ix.WRITE and (app, api, "cons") not in self.shown:
                            self.shown.add((app, api, "cons"))
                            for e, r in self._edges("consequence", app, api, 1):
                                self.shown.add(e["id"])
                                prep.append(self._r_cons(e, r))

            # ---- Step 3: auth_convention on newly activated app + triggered pagination
            active = {(c["app"], c["api"]) for c in real} | doc_endpoints
            for c in new_calls:
                if c.get("app") == "api_docs" and c.get("api") in ("show_api_doc", "show_api_descriptions"):
                    a = c.get("args") or {}
                    app_name = a.get("app_name")
                    if app_name and app_name not in META_APPS:
                        if app_name not in self.active_apps:
                            self.active_apps.add(app_name)
                            logged_in = any(
                                x["app"] == app_name and x["api"] == "login" and x["status"] == 200 for x in session
                            )
                            if not logged_in:
                                ok = self._verified(
                                    [e for e in self.auth.get(app_name, []) if e["id"] not in self.shown], 1
                                )
                                for e, r in ok:
                                    self.shown.add(e["id"])
                                    recall.append(self._r_auth(e, r))

            if self._diary_deferred:
                activated_scope = self.active_apps | {
                    c["app"] for c in real if c.get("app") and c["app"] not in META_APPS
                }
                if activated_scope:
                    self._diary_deferred = False
                    d_items = self._select_diary_items(self._instruction, activated_scope)
                    for dit in d_items:
                        recall.append(dit[2:] if dit.startswith("- ") else dit)
                        self.log["diary_deferred_injected"] += 1

            for app, api in sorted(active, key=str):
                if (app, api, "pag") in self.shown:
                    continue
                cands = [e for e in self.by.get(("pagination", app, api), []) if e["id"] not in self.shown]
                if not cands:
                    continue
                ep_calls = [c for c in real if (c.get("app"), c.get("api")) == (app, api)]
                doc_hit = (app, api) in doc_endpoints
                omitted_pi = any("page_index" not in (c.get("args") or {}) for c in ep_calls)
                multi_page = len({(c.get("args") or {}).get("page_index", 0) for c in ep_calls}) > 1
                hit_limit_no_loop = (not multi_page) and any(
                    isinstance(c.get("response_body"), list)
                    and any(len(c["response_body"]) >= int(e["page_limit"]) for e in cands if e.get("page_limit"))
                    for c in ep_calls
                )
                if not (doc_hit or omitted_pi or hit_limit_no_loop):
                    continue
                ok = self._edges("pagination", app, api, 1)
                if ok:
                    e0, r0 = ok[0]
                    if not (doc_hit or omitted_pi):
                        if not any(
                            isinstance(c.get("response_body"), list)
                            and len(c["response_body"]) >= int(e0["page_limit"])
                            for c in ep_calls
                        ):
                            continue
                    self.shown.add((app, api, "pag"))
                    self.shown.add(e0["id"])
                    recall.append(self._r_pag(e0, r0))

            items = [f"- {x}" for x in errs + prep + recall]
            note = m1.pack(
                items,
                "Verified notes (each traced to a raw past API log line; withheld if unverifiable):\n",
            )
            if note:
                self.log["notes"] += 1
                self.log["note_chars"] += len(note)
            return note

    return _GlmPledgeMemV21


def setup_glm_env(create_dirs: bool = True) -> None:
    """Configure runtime monkey-patches in main process and every worker process."""
    global _ORIG_S1_TASK_DIR, GlmPledgeMemV21

    for p in (str(S1), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)

    if create_dirs:
        for d in (RUN_GLM, AW_ROOT, OUTPUTS, INDEX_GLM, RESULTS_GLM):
            d.mkdir(parents=True, exist_ok=True)
        link = AW_ROOT / "data"
        if not link.exists() and not link.is_symlink():
            link.symlink_to(DATA_SRC)

    # Must be set BEFORE importing AppWorld or evaluator so path_store latches AW_ROOT.
    os.environ["APPWORLD_ROOT"] = str(AW_ROOT)

    import index as ix

    if _ORIG_S1_TASK_DIR is None:
        s1_outputs = ix.OUTPUTS

        def _s1_td(episode: str) -> Path:
            exp, tid = episode.split("/")
            return s1_outputs / exp / "tasks" / tid

        _ORIG_S1_TASK_DIR = _s1_td

    import s2env

    # Pre-redirect s2env paths before s2env.setup() / importing arms2 so runs/appworld-stage2 is never touched.
    s2env.RUN2 = RUN_GLM
    s2env.AW_ROOT2 = AW_ROOT
    s2env.OUTPUTS2 = OUTPUTS
    s2env.INDEX2 = INDEX_GLM
    s2env.LEDGER2 = LEDGER_GLM
    s2env.LOCK2 = LOCK_GLM
    s2env.HARD_CAP = HARD_CAP
    s2env.RESERVE_PER_CALL = RESERVE_PER_CALL
    s2env.MAX_INFLIGHT = MAX_INFLIGHT
    s2env.STOP_AT = STOP_AT

    if create_dirs:
        s2env.setup()
    else:
        s2env._done = True

    os.environ["APPWORLD_ROOT"] = str(AW_ROOT)
    s2env.RUN2 = RUN_GLM
    s2env.AW_ROOT2 = AW_ROOT
    s2env.OUTPUTS2 = OUTPUTS
    s2env.INDEX2 = INDEX_GLM
    s2env.LEDGER2 = LEDGER_GLM
    s2env.LOCK2 = LOCK_GLM
    s2env.HARD_CAP = HARD_CAP
    s2env.RESERVE_PER_CALL = RESERVE_PER_CALL
    s2env.MAX_INFLIGHT = MAX_INFLIGHT
    s2env.STOP_AT = STOP_AT

    import agent
    import arms2

    agent.GEN = dict(GEN_GLM)
    arms2.INDEX2 = INDEX_GLM

    orig_s1 = _ORIG_S1_TASK_DIR

    def glm_task_dir(episode: str) -> Path:
        exp, tid = episode.split("/")
        if exp.startswith("s2_glm_"):
            return OUTPUTS / exp / "tasks" / tid
        return orig_s1(episode)

    ix.task_dir = glm_task_dir
    ix.m0_calls.cache_clear()

    import llm

    llm.RUN = RUN_GLM
    llm.LEDGER = LEDGER_GLM
    llm.STAGE1_LEDGER = LEDGER_GLM
    llm.LOCK = LOCK_GLM
    llm.LLM_MODEL = GLM_MODEL
    llm.ALLOWED = {GLM_MODEL, "openai/text-embedding-3-small"}
    llm.PRICE[GLM_MODEL] = dict(GLM_PRICE)
    llm.HARD_CAP = HARD_CAP
    llm.RESERVE_PER_CALL = RESERVE_PER_CALL
    llm.MAX_INFLIGHT = MAX_INFLIGHT
    llm.STOP_AT = STOP_AT
    llm.STAGE1_CAP = HARD_CAP

    state = {"off": 0, "tot": 0.0}

    def spent() -> float:
        if not LEDGER_GLM.exists():
            return 0.0
        with open(LEDGER_GLM, "rb") as f:
            f.seek(state["off"])
            buf = f.read()
        end = buf.rfind(b"\n") + 1
        for line in buf[:end].splitlines():
            if line.strip():
                state["tot"] += json.loads(line).get("cost_usd", 0.0)
        state["off"] += end
        return state["tot"]

    def check_budget() -> float:
        s = llm._locked(spent)
        if s >= STOP_AT:
            raise llm.BudgetExceeded(
                f"GLM v2 spend ${s:.4f} >= stop threshold ${STOP_AT:.2f} (hard cap ${HARD_CAP:.2f})"
            )
        return s

    llm.spent = spent
    llm.combined_spent = spent
    llm.check_budget = check_budget

    if GlmPledgeMemV21 is None:
        GlmPledgeMemV21 = _define_glm_pledgemem_cls()


def load_glm_arm(arm: str, mode: str, split: str, exp: str, r: int):
    import agent

    if arm == "nomem":
        return agent.NoMem()
    if arm == "pledgemem":
        rr = r if mode == "online" else 0
        return GlmPledgeMemV21(split, exp, rr, mode)
    raise ValueError(f"Unsupported GLM arm: {arm}")


def assert_appworld_root_isolated() -> None:
    from appworld.common.path_store import path_store

    got = Path(path_store.root).resolve()
    want = AW_ROOT.resolve()
    assert got == want, f"APPWORLD_ROOT mismatch: path_store.root={got} != {want}"


def _init_worker(arm: str, mode: str, split: str, exp: str, r: int) -> None:
    global _MEM
    setup_glm_env(create_dirs=True)
    assert_appworld_root_isolated()
    import agent

    assert agent.GEN == GEN_GLM, f"Worker agent.GEN mismatch: {agent.GEN} != {GEN_GLM}"
    _MEM = load_glm_arm(arm, mode, split, exp, r)


def _work(task_id: str, exp: str, arm: str) -> dict:
    import agent
    import llm

    assert agent.GEN == GEN_GLM, f"agent.GEN drifted in worker: {agent.GEN}"
    if llm.spent() >= llm.STOP_AT:
        return {"task_id": task_id, "arm": arm, "status": "budget_skip"}
    _MEM.reset_task()
    return agent.run_task(task_id, exp, arm, _MEM, RUN_GLM)


def done_tasks(exp: str) -> set[str]:
    """Return task_ids that completed with status=='ok' and have a saved trajectory.json."""
    res_path = RESULTS_GLM / f"{exp}.jsonl"
    if not res_path.exists():
        return set()
    ok: set[str] = set()
    for line in res_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tid = r.get("task_id")
        if tid and r.get("status") == "ok":
            tp = OUTPUTS / exp / "tasks" / tid / "m0" / "trajectory.json"
            if tp.exists():
                ok.add(tid)
    return ok


def latest_results(exp: str) -> dict[str, dict]:
    res_path = RESULTS_GLM / f"{exp}.jsonl"
    out: dict[str, dict] = {}
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok" or r["task_id"] not in out:
                    out[r["task_id"]] = r
    return out


def mean_task_cost(exp: str, fallback: float = 0.016) -> float:
    rows = [r for r in latest_results(exp).values() if r.get("status") == "ok"]
    if not rows:
        return fallback
    return sum(float(r.get("cost_usd", 0.0)) for r in rows) / len(rows)


def _record_round_once(exp: str, r: int, task_ids: list[str]) -> None:
    rp = RESULTS_GLM / f"{exp}.rounds.jsonl"
    if rp.exists():
        existing = {json.loads(line).get("round") for line in rp.read_text().splitlines() if line.strip()}
        if r in existing:
            return
    with rp.open("a") as fh:
        fh.write(json.dumps({"round": r, "tasks": task_ids, "ts": time.time()}) + "\n")


def run_batch(
    arm: str,
    mode: str,
    exp: str,
    r: int,
    task_ids: list[str],
    workers: int = WORKERS,
    label: str = "",
) -> list[dict]:
    """Run a batch of tasks resumably with up to 3 infrastructure-failure retry attempts."""
    import llm

    RESULTS_GLM.mkdir(parents=True, exist_ok=True)
    res_path = RESULTS_GLM / f"{exp}.jsonl"
    wc_path = RESULTS_GLM / "batch_wall_clock.jsonl"
    already = done_tasks(exp)
    todo = [t for t in task_ids if t not in already]
    tag = f"{exp} r={r}" + (f" ({label})" if label else "")
    print(
        f"[{tag}] batch={len(task_ids)} already_ok={len(task_ids) - len(todo)} todo={len(todo)} "
        f"workers={workers} spent=${llm.spent():.4f} (stop_at=${llm.STOP_AT:.2f}, cap=${llm.HARD_CAP:.2f})",
        flush=True,
    )
    if not todo:
        return []

    t_start = time.time()
    n_todo_initial = len(todo)
    outs: list[dict] = []
    for attempt in range(3):
        if not todo:
            break
        if llm.spent() >= llm.STOP_AT:
            print(f"[{tag}] STOP_AT reached before attempt {attempt}: spent=${llm.spent():.4f}", flush=True)
            break
        retry: list[str] = []
        actual_workers = min(workers, len(todo))
        with ProcessPoolExecutor(
            max_workers=actual_workers,
            initializer=_init_worker,
            initargs=(arm, mode, SPLIT, exp, r),
        ) as ex:
            futs = {ex.submit(_work, t, exp, arm): t for t in todo}
            for f in as_completed(futs):
                tid = futs[f]
                try:
                    out = f.result()
                except Exception as exc:  # noqa: BLE001
                    out = {"task_id": tid, "arm": arm, "status": "crash", "error": repr(exc)[:500]}
                out["round"] = r
                out["exp"] = exp
                out["attempt"] = attempt
                with res_path.open("a") as fh:
                    fh.write(json.dumps(out) + "\n")
                outs.append(out)
                print(
                    json.dumps(
                        {k: out.get(k) for k in ("task_id", "status", "completed", "n_steps", "cost_usd", "wall_s")}
                    ),
                    f"[{tag}] spent=${llm.spent():.4f}",
                    flush=True,
                )
                if out.get("status") == "crash" or (
                    out.get("status") == "error" and "gateway failed" in (out.get("error") or "")
                ):
                    retry.append(tid)
        todo = retry
        if retry:
            print(f"[{tag}] retrying {len(retry)} infra-failed tasks (attempt {attempt + 1})", flush=True)

    wall_s = round(time.time() - t_start, 2)
    with wc_path.open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "exp": exp,
                    "arm": arm,
                    "round": r,
                    "label": label,
                    "workers": workers,
                    "n_tasks_executed": n_todo_initial,
                    "wall_s": wall_s,
                    "ts_end": time.time(),
                }
            )
            + "\n"
        )
    print(f"[{tag}] batch finished in {wall_s:.1f}s ({wall_s / 60.0:.2f} min), spent=${llm.spent():.4f}", flush=True)
    return outs


def run_preflight() -> dict:
    """Step 0: Verify frozen pre-registration hashes, isolated paths, GEN_GLM, and GlmPledgeMemV21 fences."""
    setup_glm_env(create_dirs=True)
    import agent
    import arms2
    import index as ix
    import llm
    import run2

    run2.check_prereg()
    assert_appworld_root_isolated()

    assert agent.GEN == GEN_GLM, f"agent.GEN mismatch: {agent.GEN} != {GEN_GLM}"
    assert llm.LLM_MODEL == GLM_MODEL
    assert llm.PRICE[GLM_MODEL] == GLM_PRICE
    assert llm.HARD_CAP == HARD_CAP and llm.STOP_AT == STOP_AT
    assert llm.RESERVE_PER_CALL == RESERVE_PER_CALL and llm.MAX_INFLIGHT == MAX_INFLIGHT
    assert llm.LEDGER == LEDGER_GLM and llm.STAGE1_LEDGER == LEDGER_GLM
    assert arms2.INDEX2 == INDEX_GLM

    pm = GlmPledgeMemV21(SPLIT, EXP_PM, 0, "online")
    n_d = len(pm.D)
    n_e = len(pm.E)
    assert n_d > 0 and n_e > 0, f"Empty train_v2 memory: D={n_d}, E={n_e}"

    # Verify task_dir routing: s2_glm_* -> runs/appworld-glm-v2, s1_nomem_train -> runs/appworld-stage1 (read-only)
    s1_probe = ix.task_dir(pm.D[0]["episode"])
    glm_probe = ix.task_dir(f"{EXP_PM}/5238afc_1")
    assert "runs/appworld-stage1/" in str(s1_probe) and s1_probe.exists(), f"Bad s1 probe: {s1_probe}"
    assert "runs/appworld-glm-v2/" in str(glm_probe), f"Bad glm-v2 probe: {glm_probe}"

    verified_counts: Counter = Counter()
    withheld_counts: Counter = Counter()
    for e in pm.E:
        res, why = pm.verify(e)
        if res is not None:
            verified_counts[e["type"]] += 1
        else:
            withheld_counts[f"{e['type']}:{why}"] += 1

    # App-scope fence check: Amazon task must receive 0 off-domain Spotify diary lines while keeping Completion convention
    pm.reset_task()
    amazon_begin = pm.begin(
        {
            "task_id": "preflight_amazon_probe",
            "instruction": "Buy a microwave on Amazon",
            "allowed_apps": ["amazon", "supervisor", "api_docs"],
            "supervisor_email": "",
        }
    )
    diary_part = amazon_begin.split("Completion convention")[0]
    assert "spotify" not in diary_part.lower(), f"Off-domain Spotify diary leaked into Amazon probe: {diary_part}"
    assert "Diary of similar past tasks" not in amazon_begin, f"Unexpected diary on unseen Amazon app: {amazon_begin}"
    assert "Completion convention" in amazon_begin, f"Missing Completion convention in Amazon probe: {amazon_begin}"

    # Full 11-app universe check (matching live AppWorld world.task.allowed_apps on 5238afc_1)
    all_11_apps = [p.stem for p in sorted((ix.DATA / "api_docs" / "standard").glob("*.json"))]
    pm.reset_task()
    amazon_full_universe_begin = pm.begin(
        {
            "task_id": "5238afc_1",
            "instruction": "Place an order for all weightlifting benches in my amazon cart.",
            "allowed_apps": all_11_apps,
            "supervisor_email": "",
        }
    )
    assert "Diary of similar past tasks" not in amazon_full_universe_begin, (
        f"Off-domain diary leaked when full 11-app universe passed: {amazon_full_universe_begin}"
    )
    assert "Completion convention" in amazon_full_universe_begin

    # In-scope check: Spotify task DOES receive verified official_pass Spotify diary lines
    pm.reset_task()
    spotify_begin = pm.begin(
        {
            "task_id": "preflight_spotify_probe",
            "instruction": "Like all songs in my Spotify library playlist",
            "allowed_apps": ["spotify", "supervisor", "api_docs"],
            "supervisor_email": "",
        }
    )
    assert "Diary of similar past tasks" in spotify_begin, "Expected verified Spotify diary when spotify is allowed"
    assert "official_fail" not in spotify_begin.split("Completion convention")[0], "Failed diary must never be injected"

    sched = arms2.schedule(SPLIT)[:2]
    info = {
        "prereg_check": "PASS (all 12 frozen Stage 1/2 files match stage2_prereg.json)",
        "appworld_root": str(AW_ROOT.relative_to(ROOT)),
        "ledger": str(LEDGER_GLM.relative_to(ROOT)),
        "model": llm.LLM_MODEL,
        "generation": agent.GEN,
        "workers": WORKERS,
        "price_usd_per_1m": llm.PRICE[GLM_MODEL],
        "hard_cap_usd": llm.HARD_CAP,
        "stop_at_usd": llm.STOP_AT,
        "round_0_tasks": len(sched[0]),
        "round_1_tasks": len(sched[1]),
        "total_slice_tasks": len(sched[0]) + len(sched[1]),
        "train_v2_D_episodes": n_d,
        "train_v2_E_edges": n_e,
        "train_v2_verified_by_type": dict(verified_counts),
        "train_v2_withheld_by_reason": dict(withheld_counts),
        "amazon_probe_begin_chars": len(amazon_begin),
        "amazon_probe_has_diary": "Diary of similar past tasks" in amazon_begin,
        "amazon_probe_has_cc": "Completion convention" in amazon_begin,
        "spotify_probe_has_diary": "Diary of similar past tasks" in spotify_begin,
        "spent_usd": round(llm.spent(), 6),
    }
    bad_reasons = {k: v for k, v in withheld_counts.items() if "anchor_missing" in k or "anchor_hash_drift" in k}
    assert not bad_reasons and sum(verified_counts.values()) > 0, (
        f"Unexpected missing/drifted anchor on train_v2: {bad_reasons}"
    )
    print(json.dumps(info, indent=2), flush=True)
    return info


def _audit_trajectories(exp: str, task_ids: list[str]) -> dict:
    """Compute step-level reasoning_content rate, finish_reason breakdown, off-domain diary leaks, and cart cleaning."""
    import index as ix

    steps_total = 0
    nonempty_rc = 0
    empty_code = 0
    length_stops = 0
    finish_reasons: Counter = Counter()
    off_domain_diary_lines = 0
    unverified_diary_lines = 0
    diary_lines_total = 0

    order_tasks = 0
    order_cart_cleaned = 0

    universe_apps = {p.stem for p in (ix.DATA / "api_docs" / "standard").glob("*.json")} - META_APPS

    for tid in task_ids:
        base = ix.task_dir(f"{exp}/{tid}") / "m0"
        tr = json.loads((base / "trajectory.json").read_text())
        sp = json.loads((ix.DATA / "tasks" / tid / "specs.json").read_text())
        instr = sp.get("instruction") or ""
        mentioned_apps = {
            a
            for a in universe_apps
            if re.search(r"\b" + re.escape(a.replace("_", " ")) + r"s?\b", instr, flags=re.IGNORECASE)
        }
        calls = list(ix.m0_calls(f"{exp}/{tid}"))
        used_apps = (
            {c.get("app") for c in calls if c.get("app")}
            | {
                (c.get("args") or {}).get("app_name")
                for c in calls
                if c.get("app") == "api_docs" and (c.get("args") or {}).get("app_name")
            }
        ) - META_APPS
        task_non_meta = mentioned_apps | used_apps

        bn = tr.get("begin_note") or ""
        if "Diary of similar past tasks" in bn:
            diary_part = bn.split("Completion convention")[0]
            for line in diary_part.splitlines():
                if line.startswith("- ["):
                    diary_lines_total += 1
                    if "| official_pass]" not in line:
                        unverified_diary_lines += 1
                    m_apps = re.search(r"\|\s*apps:\s*([^|]+)\|", line)
                    if m_apps:
                        d_apps = {x.strip() for x in m_apps.group(1).split(",") if x.strip()} - META_APPS
                        if not d_apps or not (d_apps <= mentioned_apps):
                            off_domain_diary_lines += 1

        for s in tr.get("steps", []):
            steps_total += 1
            if (s.get("reasoning_content") or "").strip():
                nonempty_rc += 1
            if not (s.get("code") or "").strip():
                empty_code += 1
            fr = s.get("finish_reason") or "unknown"
            finish_reasons[fr] += 1
            if fr == "length":
                length_stops += 1
            na = s.get("note_appended_next") or ""
            for line in na.splitlines():
                if line.startswith("- [") and "| apps:" in line and "| writes:" in line:
                    diary_lines_total += 1
                    if "| official_pass]" not in line:
                        unverified_diary_lines += 1
                    m_apps = re.search(r"\|\s*apps:\s*([^|]+)\|", line)
                    if m_apps:
                        d_apps = {x.strip() for x in m_apps.group(1).split(",") if x.strip()} - META_APPS
                        if not d_apps or not (d_apps <= task_non_meta):
                            off_domain_diary_lines += 1

        apis = [(c.get("app"), c.get("api"), c.get("status")) for c in calls]
        if any(a == "amazon" and b == "place_order" and st == 200 for a, b, st in apis):
            order_tasks += 1
            if any(
                a == "amazon" and b in ("clear_cart", "delete_product_from_cart") and st == 200
                for a, b, st in apis
            ):
                order_cart_cleaned += 1

    return {
        "steps_total": steps_total,
        "nonempty_reasoning_steps": nonempty_rc,
        "reasoning_content_rate": round(nonempty_rc / max(1, steps_total), 4),
        "empty_code_steps_total": empty_code,
        "finish_reason_length_steps": length_stops,
        "finish_reasons": dict(finish_reasons),
        "diary_lines_total": diary_lines_total,
        "off_domain_diary_lines": off_domain_diary_lines,
        "unverified_diary_lines": unverified_diary_lines,
        "order_tasks_total": order_tasks,
        "order_tasks_cart_cleaned": order_cart_cleaned,
        "cart_cleaning_rate": round(order_cart_cleaned / max(1, order_tasks), 4) if order_tasks else None,
    }


def cmd_pilot30(args: argparse.Namespace) -> dict:
    """Gate 1: Fast 30-task paired pilot (first 10 complete scenarios of Round 0) at workers=20."""
    run_preflight()
    import arms2
    import index as ix
    import llm
    from appworld.evaluator import evaluate_tasks

    sched = arms2.schedule(SPLIT)[:2]
    pilot_ids = sched[0][:30]
    assert len(pilot_ids) == 30

    t0 = time.time()
    _record_round_once(EXP_NM, 0, sched[0])
    run_batch("nomem", "none", EXP_NM, 0, pilot_ids, workers=args.workers, label="gate1_pilot30_nomem")

    _record_round_once(EXP_PM, 0, sched[0])
    run_batch("pledgemem", "online", EXP_PM, 0, pilot_ids, workers=args.workers, label="gate1_pilot30_pledgemem")
    pilot_wall_s = round(time.time() - t0, 2)

    nm_ok = done_tasks(EXP_NM) & set(pilot_ids)
    pm_ok = done_tasks(EXP_PM) & set(pilot_ids)
    assert len(nm_ok) == 30 and len(pm_ok) == 30, f"Pilot30 incomplete: NM={len(nm_ok)}/30 PM={len(pm_ok)}/30"

    ix.m0_calls.cache_clear()
    ev_nm = evaluate_tasks(task_ids=pilot_ids, experiment_name=EXP_NM)
    ev_pm = evaluate_tasks(task_ids=pilot_ids, experiment_name=EXP_PM)

    nm_g = {t: int(bool(ev_nm["individual"][t]["success"])) for t in pilot_ids}
    pm_g = {t: int(bool(ev_pm["individual"][t]["success"])) for t in pilot_ids}
    scens = _group_scenarios_in_order(pilot_ids)
    assert len(scens) == 10 and all(len(g) == 3 for g in scens)

    nm_audit = _audit_trajectories(EXP_NM, pilot_ids)
    pm_audit = _audit_trajectories(EXP_PM, pilot_ids)

    wins = [t for t in pilot_ids if pm_g[t] == 1 and nm_g[t] == 0]
    losses = [t for t in pilot_ids if pm_g[t] == 0 and nm_g[t] == 1]

    pilot_summary = {
        "gate": "Gate 1 (30-task / 10-scenario paired pilot, Round 0 prefix)",
        "n_tasks": 30,
        "n_complete_scenarios": 10,
        "pilot_wall_s": pilot_wall_s,
        "settled_spent_usd": round(llm.spent(), 6),
        "nomem": {
            "tgc_correct": sum(nm_g.values()),
            "TGC": round(100.0 * sum(nm_g.values()) / 30, 2),
            "sgc_correct": sum(1 for g in scens if all(nm_g[t] == 1 for t in g)),
            "SGC": round(100.0 * sum(1 for g in scens if all(nm_g[t] == 1 for t in g)) / 10, 2),
            "audit": nm_audit,
        },
        "pledgemem_online": {
            "tgc_correct": sum(pm_g.values()),
            "TGC": round(100.0 * sum(pm_g.values()) / 30, 2),
            "sgc_correct": sum(1 for g in scens if all(pm_g[t] == 1 for t in g)),
            "SGC": round(100.0 * sum(1 for g in scens if all(pm_g[t] == 1 for t in g)) / 10, 2),
            "audit": pm_audit,
        },
        "paired": {
            "wins": len(wins),
            "losses": len(losses),
            "net_tasks": len(wins) - len(losses),
            "net_tgc_pp": round(100.0 * (len(wins) - len(losses)) / 30, 2),
            "win_task_ids": wins,
            "loss_task_ids": losses,
        },
    }
    (RESULTS_GLM / "gate1_pilot30_summary.json").write_text(json.dumps(pilot_summary, indent=2))
    print("GATE1_PILOT30_SUMMARY:", json.dumps(pilot_summary, indent=2), flush=True)
    assert pm_audit["off_domain_diary_lines"] == 0, f"Off-domain diary leak in pilot30: {pm_audit}"
    assert pm_audit["unverified_diary_lines"] == 0, f"Unverified diary leak in pilot30: {pm_audit}"
    return pilot_summary


def cmd_smoke(_args: argparse.Namespace) -> None:
    """Run 1st task (`sched[0][0]`) on `s2_glm_v2_nomem_tc139` and inspect trajectory + reasoning/content."""
    run_preflight()
    import arms2
    import llm

    sched = arms2.schedule(SPLIT)[:2]
    first_tid = sched[0][0]
    run_batch("nomem", "none", EXP_NM, 0, [first_tid], workers=1, label="smoke_1task")

    tp = OUTPUTS / EXP_NM / "tasks" / first_tid / "m0" / "trajectory.json"
    assert tp.exists(), f"Missing smoke trajectory: {tp}"
    traj = json.loads(tp.read_text())
    steps = traj.get("steps") or []
    assert steps, "Smoke trajectory recorded 0 steps!"

    empty_code_steps = [s["step"] for s in steps if not (s.get("code") or "").strip()]
    finish_reasons = Counter(s.get("finish_reason") for s in steps)
    rc_steps = sum(1 for s in steps if (s.get("reasoning_content") or "").strip())
    s0 = steps[0]
    u0 = s0.get("usage") or {}
    smoke_report = {
        "task_id": first_tid,
        "status": traj.get("status"),
        "completed": traj.get("completed"),
        "n_steps": traj.get("n_steps"),
        "nonempty_reasoning_steps": rc_steps,
        "wall_s": traj.get("wall_s"),
        "empty_code_steps": empty_code_steps,
        "finish_reasons": dict(finish_reasons),
        "generation": traj.get("generation"),
        "step_1": {
            "finish_reason": s0.get("finish_reason"),
            "code_chars": len(s0.get("code") or ""),
            "reasoning_chars": len(s0.get("reasoning_content") or ""),
            "prompt_tokens": u0.get("prompt_tokens", 0),
            "cached_tokens": llm.cached_of(u0),
            "completion_tokens": u0.get("completion_tokens", 0),
            "cost_usd": round(float(s0.get("cost_usd", 0.0)), 6),
        },
        "task_total_cost_usd": round(sum(float(s.get("cost_usd", 0.0)) for s in steps), 6),
        "ledger_spent_usd": round(llm.spent(), 6),
    }
    print("SMOKE_REPORT:", json.dumps(smoke_report, indent=2), flush=True)
    if traj.get("status") != "ok":
        raise RuntimeError(f"Smoke task did not finish with status='ok': {traj.get('status')} {traj.get('error')}")
    if not (s0.get("code") or "").strip():
        raise RuntimeError("Smoke step 1 produced empty python code block!")


def _group_scenarios_in_order(task_ids: list[str]) -> list[list[str]]:
    groups: list[list[str]] = []
    cur: list[str] = []
    cur_scen = None
    for tid in task_ids:
        scen = tid.split("_")[0]
        if cur and scen != cur_scen:
            groups.append(cur)
            cur = []
        cur.append(tid)
        cur_scen = scen
    if cur:
        groups.append(cur)
    return groups


def cmd_execute(args: argparse.Namespace) -> None:
    """Execute Phase A (Round 0 paired), Phase B ($0 accumulation), Phase C (Round 1 interleaved), then eval+report."""
    run_preflight()
    import arms2
    import llm

    sched = arms2.schedule(SPLIT)[:2]
    r0_ids, r1_ids = sched[0], sched[1]
    assert len(r0_ids) == 69 and len(r1_ids) == 70, (len(r0_ids), len(r1_ids))

    # ---------------- Phase A: Round 0 (69 tasks = 23 complete 3-task scenarios)
    print("\n=== PHASE A: ROUND 0 (69 tasks = 23 complete scenarios) ===", flush=True)
    _record_round_once(EXP_NM, 0, r0_ids)
    run_batch("nomem", "none", EXP_NM, 0, r0_ids, workers=args.workers, label="phaseA_r0_nomem")

    _record_round_once(EXP_PM, 0, r0_ids)
    run_batch("pledgemem", "online", EXP_PM, 0, r0_ids, workers=args.workers, label="phaseA_r0_pledgemem")

    nm_r0_done = done_tasks(EXP_NM) & set(r0_ids)
    pm_r0_done = done_tasks(EXP_PM) & set(r0_ids)
    print(
        f"[Phase A complete] NM_r0={len(nm_r0_done)}/69 PM_r0={len(pm_r0_done)}/69 "
        f"spent=${llm.spent():.4f} (mean_nm=${mean_task_cost(EXP_NM):.5f}, mean_pm=${mean_task_cost(EXP_PM):.5f})",
        flush=True,
    )
    assert len(nm_r0_done) == 69 and len(pm_r0_done) == 69, (
        f"Round 0 incomplete: NM={len(nm_r0_done)}/69, PM={len(pm_r0_done)}/69, spent=${llm.spent():.4f}"
    )

    # ---------------- Phase B: Online $0 Accumulation at r=1
    print("\n=== PHASE B: ONLINE $0 ACCUMULATION (r=1 from 69 Round-0 episodes) ===", flush=True)
    spent_before_acc = llm.spent()
    st = arms2.accumulate("pledgemem", EXP_PM, SPLIT, 1)
    spent_after_acc = llm.spent()
    assert math.isclose(spent_before_acc, spent_after_acc, abs_tol=1e-12), "Accumulation must be $0!"
    e_r1_path = INDEX_GLM / f"E_{EXP_PM}_r1.jsonl"
    d_r1_path = INDEX_GLM / f"D_{EXP_PM}_r1.jsonl"
    assert e_r1_path.exists() and e_r1_path.stat().st_size > 0, f"Empty online E index: {e_r1_path}"
    assert d_r1_path.exists() and d_r1_path.stat().st_size > 0, f"Empty online D index: {d_r1_path}"
    with (RESULTS_GLM / f"{EXP_PM}.accumulate.jsonl").open("w") as fh:
        fh.write(json.dumps({"round": 1, **st, "write_cost_usd": 0.0, "ts": time.time()}) + "\n")
    print(f"[Phase B complete] $0 online memory stats: {json.dumps(st)}", flush=True)

    # ---------------- Phase C: Round 1 (70 tasks, interleaved scenario-aligned sub-batches: 24, 24, 22)
    print("\n=== PHASE C: ROUND 1 INTERLEAVED SUB-BATCHES (70 tasks: 24 + 24 + 22) ===", flush=True)
    sub_batches = [r1_ids[0:24], r1_ids[24:48], r1_ids[48:70]]
    assert sum(len(sb) for sb in sub_batches) == 70

    _record_round_once(EXP_PM, 1, r1_ids)
    _record_round_once(EXP_NM, 1, r1_ids)

    for sb_idx, sb in enumerate(sub_batches):
        cur_spent = llm.spent()
        m_pm = mean_task_cost(EXP_PM)
        m_nm = mean_task_cost(EXP_NM)
        done_pm = done_tasks(EXP_PM)
        done_nm = done_tasks(EXP_NM)
        todo_pm = [t for t in sb if t not in done_pm]
        todo_nm = [t for t in sb if t not in done_nm]
        proj_both = len(todo_pm) * m_pm + len(todo_nm) * m_nm

        if cur_spent + proj_both <= STOP_AT:
            chosen = sb
            print(
                f"[Phase C sub-batch {sb_idx + 1}/3] n={len(chosen)} spent=${cur_spent:.4f} + proj=${proj_both:.4f} "
                f"<= STOP_AT=${STOP_AT:.2f} -> RUN FULL SUB-BATCH",
                flush=True,
            )
        else:
            chosen = []
            running_proj = 0.0
            for grp in _group_scenarios_in_order(sb):
                g_pm = sum(1 for t in grp if t not in done_pm) * m_pm
                g_nm = sum(1 for t in grp if t not in done_nm) * m_nm
                if cur_spent + running_proj + (g_pm + g_nm) * 1.08 <= STOP_AT:
                    chosen.extend(grp)
                    running_proj += (g_pm + g_nm) * 1.08
                else:
                    break
            print(
                f"[Phase C sub-batch {sb_idx + 1}/3] tight budget: spent=${cur_spent:.4f}, full_proj=${proj_both:.4f}; "
                f"admitted {len(chosen)}/{len(sb)} scenario-aligned tasks",
                flush=True,
            )
            if not chosen:
                print("[Phase C] Stopping cleanly at scenario boundary before exceeding STOP_AT.", flush=True)
                break

        run_batch("pledgemem", "online", EXP_PM, 1, chosen, workers=args.workers, label=f"phaseC_r1_sb{sb_idx + 1}_pm")
        pm_now_ok = done_tasks(EXP_PM)
        paired_for_nm = [t for t in chosen if t in pm_now_ok]
        run_batch("nomem", "none", EXP_NM, 1, paired_for_nm, workers=args.workers, label=f"phaseC_r1_sb{sb_idx + 1}_nm")

        if len(chosen) < len(sb) or llm.spent() >= STOP_AT:
            print(f"[Phase C] Clean stop after sub-batch {sb_idx + 1}/3 at spent=${llm.spent():.4f}", flush=True)
            break

    evaluate_and_build_report()


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_paired_ids(all_slice_ids: list[str]) -> list[str]:
    """Determine strictly paired task IDs in official order, trimmed to complete scenarios if stopped early."""
    ok_nm = done_tasks(EXP_NM)
    ok_pm = done_tasks(EXP_PM)
    both = [t for t in all_slice_ids if t in ok_nm and t in ok_pm]
    if len(both) == len(all_slice_ids):
        return both
    by_scen: dict[str, list[str]] = defaultdict(list)
    for t in both:
        by_scen[t.split("_")[0]].append(t)
    complete = {s for s, ts in by_scen.items() if len(ts) == 3}
    return [t for t in both if t.split("_")[0] in complete]


def check_sanitization(text: str) -> list[str]:
    patterns = (
        ("local_user_path", r"/Users/"),
        ("bearer_token", r"Bearer\s+"),
        ("sk_api_key", r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{8,}"),
        ("internal_host", r"https?://|127\.0\.0\.1|\blocalhost\b"),
    )
    return [label for label, pat in patterns if re.search(pat, text)]


def _arm_summary_from_grades(
    task_ids: list[str],
    r0_set: set[str],
    complete_scenarios: list[str],
    scen_to_tasks: dict[str, list[str]],
    grades: dict[str, int],
    diff_map: dict[str, int],
) -> dict:
    n_tasks = len(task_ids)
    tgc_correct = sum(int(grades[t]) for t in task_ids)
    n_scen = len(complete_scenarios)
    sgc_correct = sum(1 for sc in complete_scenarios if all(grades[t] == 1 for t in scen_to_tasks[sc]))

    by_round = {}
    for r_idx, r_tids in ((0, [t for t in task_ids if t in r0_set]), (1, [t for t in task_ids if t not in r0_set])):
        if not r_tids:
            continue
        r_set = set(r_tids)
        r_scens = [sc for sc in complete_scenarios if all(t in r_set for t in scen_to_tasks[sc])]
        rc = sum(int(grades[t]) for t in r_tids)
        rsc = sum(1 for sc in r_scens if all(grades[t] == 1 for t in scen_to_tasks[sc]))
        by_round[f"round_{r_idx}"] = {
            "n_tasks": len(r_tids),
            "tgc_correct": rc,
            "TGC": round(100.0 * rc / len(r_tids), 2),
            "TGC_1dp": round(100.0 * rc / len(r_tids), 1),
            "n_complete_scenarios": len(r_scens),
            "sgc_correct": rsc,
            "SGC": round(100.0 * rsc / max(1, len(r_scens)), 2),
            "SGC_1dp": round(100.0 * rsc / max(1, len(r_scens)), 1),
        }

    difficulty = {}
    for dl in (1, 2, 3):
        dtids = [t for t in task_ids if diff_map[t] == dl]
        dc = sum(int(grades[t]) for t in dtids)
        difficulty[f"d{dl}"] = {
            "n": len(dtids),
            "correct": dc,
            "TGC": round(100.0 * dc / max(1, len(dtids)), 2),
            "TGC_1dp": round(100.0 * dc / max(1, len(dtids)), 1),
        }

    return {
        "n_tasks": n_tasks,
        "tgc_correct": tgc_correct,
        "TGC": round(100.0 * tgc_correct / max(1, n_tasks), 2),
        "TGC_1dp": round(100.0 * tgc_correct / max(1, n_tasks), 1),
        "n_complete_scenarios": n_scen,
        "sgc_correct": sgc_correct,
        "SGC": round(100.0 * sgc_correct / max(1, n_scen), 2),
        "SGC_1dp": round(100.0 * sgc_correct / max(1, n_scen), 1),
        "by_round": by_round,
        "difficulty": difficulty,
    }


def _paired_summary(
    task_ids: list[str],
    r0_set: set[str],
    complete_scenarios: list[str],
    scen_to_tasks: dict[str, list[str]],
    pm_grades: dict[str, int],
    nm_grades: dict[str, int],
) -> dict:
    wins = [t for t in task_ids if pm_grades[t] == 1 and nm_grades[t] == 0]
    losses = [t for t in task_ids if pm_grades[t] == 0 and nm_grades[t] == 1]
    both_pass = sum(1 for t in task_ids if pm_grades[t] == 1 and nm_grades[t] == 1)
    both_fail = sum(1 for t in task_ids if pm_grades[t] == 0 and nm_grades[t] == 0)

    pm_tgc = round(100.0 * sum(pm_grades[t] for t in task_ids) / len(task_ids), 2)
    nm_tgc = round(100.0 * sum(nm_grades[t] for t in task_ids) / len(task_ids), 2)

    scen_wins = [
        sc
        for sc in complete_scenarios
        if all(pm_grades[t] == 1 for t in scen_to_tasks[sc])
        and not all(nm_grades[t] == 1 for t in scen_to_tasks[sc])
    ]
    scen_losses = [
        sc
        for sc in complete_scenarios
        if all(nm_grades[t] == 1 for t in scen_to_tasks[sc])
        and not all(pm_grades[t] == 1 for t in scen_to_tasks[sc])
    ]
    scen_both_pass = sum(
        1
        for sc in complete_scenarios
        if all(pm_grades[t] == 1 for t in scen_to_tasks[sc])
        and all(nm_grades[t] == 1 for t in scen_to_tasks[sc])
    )
    scen_both_fail = sum(
        1
        for sc in complete_scenarios
        if not all(pm_grades[t] == 1 for t in scen_to_tasks[sc])
        and not all(nm_grades[t] == 1 for t in scen_to_tasks[sc])
    )
    pm_sgc = round(
        100.0
        * sum(1 for sc in complete_scenarios if all(pm_grades[t] == 1 for t in scen_to_tasks[sc]))
        / len(complete_scenarios),
        2,
    )
    nm_sgc = round(
        100.0
        * sum(1 for sc in complete_scenarios if all(nm_grades[t] == 1 for t in scen_to_tasks[sc]))
        / len(complete_scenarios),
        2,
    )

    by_round = {}
    for r_idx, r_tids in ((0, [t for t in task_ids if t in r0_set]), (1, [t for t in task_ids if t not in r0_set])):
        if not r_tids:
            continue
        rw = [t for t in r_tids if pm_grades[t] == 1 and nm_grades[t] == 0]
        rl = [t for t in r_tids if pm_grades[t] == 0 and nm_grades[t] == 1]
        by_round[f"round_{r_idx}"] = {
            "n_tasks": len(r_tids),
            "wins": len(rw),
            "losses": len(rl),
            "net_tasks": len(rw) - len(rl),
            "exact_net_tgc_pp": round(100.0 * (len(rw) - len(rl)) / len(r_tids), 2),
            "mcnemar_p_two_sided": round(mcnemar_exact(len(rw), len(rl)), 6),
            "win_task_ids": rw,
            "loss_task_ids": rl,
        }

    return {
        "n_tasks": len(task_ids),
        "wins": len(wins),
        "losses": len(losses),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net_tasks": len(wins) - len(losses),
        "net_tgc_pp": round(pm_tgc - nm_tgc, 2),
        "exact_net_tgc_pp": round(100.0 * (len(wins) - len(losses)) / len(task_ids), 4),
        "mcnemar_p_two_sided": round(mcnemar_exact(len(wins), len(losses)), 6),
        "win_task_ids": wins,
        "loss_task_ids": losses,
        "by_round": by_round,
        "scenarios_complete": {
            "n_scenarios": len(complete_scenarios),
            "wins": len(scen_wins),
            "losses": len(scen_losses),
            "both_pass": scen_both_pass,
            "both_fail": scen_both_fail,
            "net_scenarios": len(scen_wins) - len(scen_losses),
            "net_sgc_pp": round(pm_sgc - nm_sgc, 2),
            "exact_net_sgc_pp": round(100.0 * (len(scen_wins) - len(scen_losses)) / len(complete_scenarios), 4),
            "mcnemar_p_two_sided": round(mcnemar_exact(len(scen_wins), len(scen_losses)), 6),
            "win_scenario_ids": scen_wins,
            "loss_scenario_ids": scen_losses,
        },
    }


def _compute_active_wall_clock_s(ledger_rows: list[dict]) -> float:
    wc_path = RESULTS_GLM / "batch_wall_clock.jsonl"
    if wc_path.exists():
        rows = [json.loads(line) for line in wc_path.read_text().splitlines() if line.strip()]
        if rows:
            return round(sum(float(r.get("wall_s", 0.0)) for r in rows), 2)
    ts = sorted(float(r["ts"]) for r in ledger_rows if "ts" in r)
    if len(ts) < 2:
        return 0.0
    # Sum contiguous active spans (gap <= 300s)
    active = 0.0
    for a, b in zip(ts, ts[1:]):
        if b - a <= 300.0:
            active += b - a
    return round(active, 2)


def evaluate_and_build_report() -> dict:
    """Run official AppWorld evaluator on paired tasks and save sanitized v2 summary report."""
    setup_glm_env(create_dirs=True)
    import analyze as an
    import analyze_s1b as a1b
    import arms2
    import index as ix
    import run2

    run2.check_prereg()
    assert_appworld_root_isolated()
    ix.m0_calls.cache_clear()

    sched = arms2.schedule(SPLIT)[:2]
    r0_ids, r1_ids = sched[0], sched[1]
    all_slice_ids = r0_ids + r1_ids
    r0_set = set(r0_ids)

    completed_paired_ids = paired_paired_ids(all_slice_ids)
    assert completed_paired_ids, "No completed paired tasks found!"
    print(f"\n=== OFFICIAL APPWORLD EVALUATION ({len(completed_paired_ids)} paired tasks) ===", flush=True)

    from appworld.evaluator import evaluate_tasks

    ev_nm = evaluate_tasks(task_ids=completed_paired_ids, experiment_name=EXP_NM)
    (RESULTS_GLM / f"{EXP_NM}.eval.json").write_text(json.dumps(ev_nm, indent=1, default=str))

    ev_pm = evaluate_tasks(task_ids=completed_paired_ids, experiment_name=EXP_PM)
    (RESULTS_GLM / f"{EXP_PM}.eval.json").write_text(json.dumps(ev_pm, indent=1, default=str))

    scen_order: list[str] = []
    scen_to_tasks: dict[str, list[str]] = defaultdict(list)
    for t in completed_paired_ids:
        sc = t.split("_")[0]
        if sc not in scen_to_tasks:
            scen_order.append(sc)
        scen_to_tasks[sc].append(t)
    complete_scenarios = [sc for sc in scen_order if len(scen_to_tasks[sc]) == 3]
    complete_scen_set = set(complete_scenarios)
    partial_tasks = [t for t in completed_paired_ids if t.split("_")[0] not in complete_scen_set]

    diff_map = {
        t: int(json.loads((ix.DATA / "tasks" / t / "ground_truth" / "metadata.json").read_text())["difficulty"])
        for t in completed_paired_ids
    }

    ledger_rows = [json.loads(line) for line in LEDGER_GLM.read_text().splitlines() if line.strip()]
    settled_total = sum(float(r.get("cost_usd", 0.0)) for r in ledger_rows)
    write_usd = sum(float(r.get("cost_usd", 0.0)) for r in ledger_rows if r.get("phase") != "agent")
    active_wall_s = _compute_active_wall_clock_s(ledger_rows)

    by_exp_ledger: dict[str, dict] = {}
    for exp in (EXP_NM, EXP_PM):
        erows = [r for r in ledger_rows if r.get("exp") == exp]
        pt = sum(int(r.get("prompt_tokens", 0)) for r in erows)
        ct = sum(int(r.get("cached_tokens", 0)) for r in erows)
        ot = sum(int(r.get("completion_tokens", 0)) for r in erows)
        eu = sum(float(r.get("cost_usd", 0.0)) for r in erows)
        by_exp_ledger[exp] = {
            "calls": len(erows),
            "error_calls": sum(1 for r in erows if r.get("error")),
            "prompt_tokens": pt,
            "cached_tokens": ct,
            "completion_tokens": ot,
            "kv_cache_hit_rate": round(ct / max(1, pt), 4),
            "settled_usd": round(eu, 6),
            "settled_usd_4dp": round(eu, 4),
        }

    all_pt = sum(int(r.get("prompt_tokens", 0)) for r in ledger_rows)
    all_ct = sum(int(r.get("cached_tokens", 0)) for r in ledger_rows)
    all_ot = sum(int(r.get("completion_tokens", 0)) for r in ledger_rows)

    def build_glm_arm_detail(exp: str, ev: dict) -> tuple[dict, dict[str, int]]:
        ind = ev["individual"]
        grades = {t: int(bool(ind[t]["success"])) for t in completed_paired_ids}
        base = _arm_summary_from_grades(
            completed_paired_ids, r0_set, complete_scenarios, scen_to_tasks, grades, diff_map
        )
        lenient_ok = sum(
            1 for t in completed_paired_ids if all(f.get("label") == "no_op_pass" for f in ind[t]["failures"])
        )
        noop_fail = sum(
            1 for t in completed_paired_ids if any(f.get("label") == "no_op_pass" for f in ind[t]["failures"])
        )
        am_tasks = sorted(
            t
            for t in completed_paired_ids
            if any(f["requirement"] == "assert answers match." for f in ind[t]["failures"])
        )

        res = latest_results(exp)
        rr = [res[t] for t in completed_paired_ids if t in res]
        n_rr = len(rr)
        pt = sum(int(r.get("prompt_tokens", 0)) for r in rr)
        ct = sum(int(r.get("cached_tokens", 0)) for r in rr)
        ot = sum(int(r.get("completion_tokens", 0)) for r in rr)

        d = an.diag(exp, completed_paired_ids)
        pag_miss_tasks = an.pagination_miss_tasks(exp, completed_paired_ids)
        tr_audit = _audit_trajectories(exp, completed_paired_ids)

        mem_cnt: Counter = Counter()
        max_steps_hit = 0
        for t in completed_paired_ids:
            tp = ix.task_dir(f"{exp}/{t}") / "m0" / "trajectory.json"
            tr = json.loads(tp.read_text())
            max_steps_hit += int(tr.get("n_steps", 0) >= 50 and not tr.get("completed"))
            ml = tr.get("memory_log") or {}
            for k, v in ml.items():
                if isinstance(v, bool) or v is None:
                    continue
                if isinstance(v, (int, float)):
                    mem_cnt[k] += v
                elif k == "withheld_reasons":
                    for kk, vv in v.items():
                        mem_cnt[f"withheld:{kk}"] += vv
                elif k == "cc_decision":
                    mem_cnt[f"cc_decision:{v}"] += 1
                elif k == "cc_form":
                    mem_cnt[f"cc_form:{v}"] += 1

        detail = {
            "exp": exp,
            **base,
            "lenient_correct": lenient_ok,
            "TGC_lenient": round(100.0 * lenient_ok / len(completed_paired_ids), 2),
            "evaluator_raw_aggregate": ev["aggregate"],
            "efficiency_and_tokens": {
                "mean_interactions": round(sum(int(r.get("n_steps", 0)) for r in rr) / max(1, n_rr), 2),
                "mean_wall_s": round(sum(float(r.get("wall_s", 0.0)) for r in rr) / max(1, n_rr), 2),
                "mean_injected_chars": a1b.injected_chars(exp, completed_paired_ids),
                "max_steps_50_uncompleted_tasks": max_steps_hit,
                "steps_total": tr_audit["steps_total"],
                "nonempty_reasoning_steps": tr_audit["nonempty_reasoning_steps"],
                "reasoning_content_rate": tr_audit["reasoning_content_rate"],
                "finish_reason_length_steps": tr_audit["finish_reason_length_steps"],
                "empty_code_steps_total": tr_audit["empty_code_steps_total"],
                "total_prompt_tokens": pt,
                "total_cached_tokens": ct,
                "total_completion_tokens": ot,
                "mean_prompt_tokens": round(pt / max(1, n_rr)),
                "mean_cached_tokens": round(ct / max(1, n_rr)),
                "mean_output_tokens": round(ot / max(1, n_rr)),
                "kv_cache_hit_rate": round(ct / max(1, pt), 4),
                "task_sum_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rr), 6),
                "ledger_settled_usd": by_exp_ledger[exp]["settled_usd"],
            },
            "diagnostics": {
                "api_calls_total": d.get("calls", 0),
                "calls_401": d.get("401", 0),
                "tasks_with_401": d.get("tasks_with_401", 0),
                "calls_422": d.get("422", 0),
                "tasks_with_422": d.get("tasks_with_422", 0),
                "calls_4xx": d.get("4xx", 0),
                "pagination_miss_calls": d.get("pagination_miss", 0),
                "tasks_pagination_miss": pag_miss_tasks,
                "tasks_no_op_pass_fail": noop_fail,
                "answer_mismatch": len(am_tasks),
                "answer_mismatch_task_ids": am_tasks,
                "order_tasks_total": tr_audit["order_tasks_total"],
                "order_tasks_cart_cleaned": tr_audit["order_tasks_cart_cleaned"],
                "cart_cleaning_rate": tr_audit["cart_cleaning_rate"],
                "diary_lines_total": tr_audit["diary_lines_total"],
                "off_domain_diary_lines": tr_audit["off_domain_diary_lines"],
                "unverified_diary_lines": tr_audit["unverified_diary_lines"],
            },
            "memory_log": dict(sorted(mem_cnt.items())),
        }
        return detail, grades

    glm_nm_detail, glm_nm_grades = build_glm_arm_detail(EXP_NM, ev_nm)
    glm_pm_detail, glm_pm_grades = build_glm_arm_detail(EXP_PM, ev_pm)
    glm_paired = _paired_summary(
        completed_paired_ids, r0_set, complete_scenarios, scen_to_tasks, glm_pm_grades, glm_nm_grades
    )

    def _fail_kind(ind: dict, tid: str) -> str:
        return (
            "answer_mismatch"
            if any(f["requirement"] == "assert answers match." for f in ind[tid]["failures"])
            else "execution_or_state"
        )

    glm_win_kinds = Counter(_fail_kind(ev_nm["individual"], t) for t in glm_paired["win_task_ids"])
    glm_loss_kinds = Counter(_fail_kind(ev_pm["individual"], t) for t in glm_paired["loss_task_ids"])
    glm_paired["failure_attribution"] = {
        "wins_by_nomem_failure": dict(glm_win_kinds),
        "losses_by_pledgemem_failure": dict(glm_loss_kinds),
    }

    ds_doc = json.loads(DS_PER_ITEM_PATH.read_text())
    ds_items_by_id = {it["id"]: it for it in ds_doc["splits"]["test_challenge"]["items"]}
    ds_nm_grades = {t: int(ds_items_by_id[t]["grades"]["nomem"]) for t in completed_paired_ids}
    ds_pm_grades = {t: int(ds_items_by_id[t]["grades"]["pledgemem_online"]) for t in completed_paired_ids}

    ds_nm_summary = _arm_summary_from_grades(
        completed_paired_ids, r0_set, complete_scenarios, scen_to_tasks, ds_nm_grades, diff_map
    )
    ds_pm_summary = _arm_summary_from_grades(
        completed_paired_ids, r0_set, complete_scenarios, scen_to_tasks, ds_pm_grades, diff_map
    )
    ds_paired = _paired_summary(
        completed_paired_ids, r0_set, complete_scenarios, scen_to_tasks, ds_pm_grades, ds_nm_grades
    )

    stats_r1_path = INDEX_GLM / f"stats_{EXP_PM}_r1.json"
    online_r1_stats = json.loads(stats_r1_path.read_text()) if stats_r1_path.exists() else {}
    if online_r1_stats:
        online_r1_stats = {
            **online_r1_stats,
            "total_edges": sum(online_r1_stats.get("edges", {}).values()),
            "write_cost_usd": 0.0,
        }

    per_item = [
        {
            "id": t,
            "scenario_id": t.split("_")[0],
            "round": 0 if t in r0_set else 1,
            "difficulty": f"d{diff_map[t]}",
            "glm_nomem": glm_nm_grades[t],
            "glm_pledgemem_online": glm_pm_grades[t],
            "ds_nomem": ds_nm_grades[t],
            "ds_pledgemem_online": ds_pm_grades[t],
        }
        for t in completed_paired_ids
    ]

    report = {
        "schema_version": "smash.glm_cross_family_summary.v2",
        "suite": "appworld-stage2-glm-cross-family",
        "benchmark": "appworld",
        "appworld_version": "0.1.3.post1",
        "split": SPLIT,
        "slice": {
            "description": (
                "First 2 official online rounds of AppWorld Test-Challenge (rounds 0..1 of 6 in arms2.schedule)"
            ),
            "rounds_included": [0, 1],
            "round_task_counts": {
                "round_0": sum(1 for t in completed_paired_ids if t in r0_set),
                "round_1": sum(1 for t in completed_paired_ids if t not in r0_set),
            },
            "n_tasks": len(completed_paired_ids),
            "n_complete_scenarios": len(complete_scenarios),
            "n_tasks_in_complete_scenarios": 3 * len(complete_scenarios),
            "partial_trailing_task_ids": partial_tasks,
            "complete_scenario_ids": complete_scenarios,
            "task_ids": completed_paired_ids,
        },
        "budget_and_ledger": {
            "ledger_relpath": "runs/appworld-glm-v2/ledger_glm_v2_tc139.jsonl",
            "model": GLM_MODEL,
            "pricing_usd_per_1m_tokens": GLM_PRICE,
            "hard_cap_usd": HARD_CAP,
            "stop_at_usd": STOP_AT,
            "reserve_per_call_usd": RESERVE_PER_CALL,
            "max_inflight": MAX_INFLIGHT,
            "workers": WORKERS,
            "active_wall_clock_s": active_wall_s,
            "active_wall_clock_min": round(active_wall_s / 60.0, 2),
            "n_ledger_records": len(ledger_rows),
            "n_error_records": sum(1 for r in ledger_rows if r.get("error")),
            "models_observed": sorted({r["model"] for r in ledger_rows}),
            "total_prompt_tokens": all_pt,
            "total_cached_tokens": all_ct,
            "total_completion_tokens": all_ot,
            "overall_kv_cache_hit_rate": round(all_ct / max(1, all_pt), 4),
            "write_side_llm_usd": round(write_usd, 6),
            "settled_total_usd": round(settled_total, 6),
            "settled_total_usd_4dp": round(settled_total, 4),
            "within_hard_cap": settled_total <= HARD_CAP,
            "by_experiment": by_exp_ledger,
        },
        "online_accumulation_r1": online_r1_stats,
        "glm_5_3_flash": {
            "model": GLM_MODEL,
            "generation": dict(GEN_GLM),
            "memory_arm_class": "GlmPledgeMemV21",
            "arms": {
                "nomem": glm_nm_detail,
                "pledgemem_online": glm_pm_detail,
            },
            "paired_smash_exec_vs_nomem": glm_paired,
        },
        "deepseek_v4_1_flash_same_slice": {
            "model": "catsco/deepseek-flash",
            "source_report": "experiments/appworld-stage2/reports/per_item_grades.json",
            "arms": {
                "nomem": ds_nm_summary,
                "pledgemem_online": ds_pm_summary,
            },
            "paired_smash_exec_vs_nomem": ds_paired,
        },
        "cross_family_comparison": {
            "n_paired_tasks": len(completed_paired_ids),
            "n_complete_scenarios": len(complete_scenarios),
            "glm_5_3_flash": {
                "nomem_TGC": glm_nm_detail["TGC"],
                "smash_exec_TGC": glm_pm_detail["TGC"],
                "delta_TGC_pp": glm_paired["net_tgc_pp"],
                "nomem_SGC": glm_nm_detail["SGC"],
                "smash_exec_SGC": glm_pm_detail["SGC"],
                "delta_SGC_pp": glm_paired["scenarios_complete"]["net_sgc_pp"],
                "task_wins": glm_paired["wins"],
                "task_losses": glm_paired["losses"],
                "task_mcnemar_p_two_sided": glm_paired["mcnemar_p_two_sided"],
                "scenario_wins": glm_paired["scenarios_complete"]["wins"],
                "scenario_losses": glm_paired["scenarios_complete"]["losses"],
                "scenario_mcnemar_p_two_sided": glm_paired["scenarios_complete"]["mcnemar_p_two_sided"],
                "write_llm_cost_usd": 0.0,
                "total_settled_usd": round(settled_total, 4),
            },
            "deepseek_v4_1_flash": {
                "nomem_TGC": ds_nm_summary["TGC"],
                "smash_exec_TGC": ds_pm_summary["TGC"],
                "delta_TGC_pp": ds_paired["net_tgc_pp"],
                "nomem_SGC": ds_nm_summary["SGC"],
                "smash_exec_SGC": ds_pm_summary["SGC"],
                "delta_SGC_pp": ds_paired["scenarios_complete"]["net_sgc_pp"],
                "task_wins": ds_paired["wins"],
                "task_losses": ds_paired["losses"],
                "task_mcnemar_p_two_sided": ds_paired["mcnemar_p_two_sided"],
                "scenario_wins": ds_paired["scenarios_complete"]["wins"],
                "scenario_losses": ds_paired["scenarios_complete"]["losses"],
                "scenario_mcnemar_p_two_sided": ds_paired["scenarios_complete"]["mcnemar_p_two_sided"],
                "write_llm_cost_usd": 0.0,
            },
            "shared_win_task_ids_both_families": sorted(
                set(glm_paired["win_task_ids"]) & set(ds_paired["win_task_ids"])
            ),
        },
        "v1_low_effort_forensic_note": {
            "preserved_v1_dir": "runs/appworld-glm",
            "v1_generation": {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 4096},
            "v1_nomem_TGC": 76.26,
            "v1_pledgemem_TGC": 73.38,
            "v1_paired_wins_losses": {"wins": 16, "losses": 20},
            "v1_nomem_empty_reasoning_rate": 0.6678,
            "v1_pledgemem_empty_reasoning_rate": 0.6253,
            "v1_cart_cleaning_rate": {"nomem": 0.6322, "pledgemem_online": 0.6047},
            "root_causes_and_v2_fixes": (
                "In v1 (runs/appworld-glm), SMASH-Exec reduced target API errors (answer_mismatch 10->1, "
                "401 24->13, pagination_miss 170->141) but net TGC was 76.26%->73.38% (16W/20L) due to three "
                "domain-agnostic bugs: (1) reasoning_effort='low' disabled zai/glm-5.3-flash CoT on 66.8% of "
                "No-Mem steps (only 1,118 output tokens/task vs 6,965 on DeepSeek-Flash; BEAM runs "
                "zai/glm-5.3-flash at reasoning_effort='max'); (2) PledgeMemArm.begin lacked an allowed_apps "
                "scope fence and official_pass gate, injecting off-domain Spotify diary recipes into Round-0 "
                "Amazon tasks and unverified self_reported_success Round-0 episodes into Round 1; and "
                "(3) after_step proactively dumped past 422 precondition logs onto 200 OK write calls and "
                "show_api_doc lookups even when no 4xx occurred. In v2 (runs/appworld-glm-v2), BOTH No-Mem and "
                "SMASH-Exec run under identical reasoning_effort='max' (max_tokens=8192), and GlmPledgeMemV21 "
                "enforces mechanical allowed_apps diary scoping, official_pass-only diary templates, and "
                "silence-by-default reactive triggers."
            ),
        },
        "per_item_grades": per_item,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    violations = check_sanitization(raw_json)
    assert not violations, f"Sanitization violation(s) in summary report: {violations}"
    REPORT_PATH.write_text(raw_json, encoding="utf-8")

    print(
        json.dumps(
            {
                "report_path": str(REPORT_PATH.relative_to(ROOT)),
                "cross_family_comparison": report["cross_family_comparison"],
                "budget_and_ledger": {
                    k: v for k, v in report["budget_and_ledger"].items() if k != "by_experiment"
                },
            },
            indent=2,
        ),
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="GLM-5.3-Flash v2 cross-family AppWorld Test-Challenge (139 tasks) driver")
    ap.add_argument("cmd", choices=["preflight", "smoke", "pilot30", "execute", "eval_report"])
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args()

    if args.cmd == "preflight":
        run_preflight()
    elif args.cmd == "smoke":
        cmd_smoke(args)
    elif args.cmd == "pilot30":
        cmd_pilot30(args)
    elif args.cmd == "execute":
        cmd_execute(args)
    elif args.cmd == "eval_report":
        evaluate_and_build_report()


if __name__ == "__main__":
    main()
