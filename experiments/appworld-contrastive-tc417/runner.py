"""Resumable parallel runner for SMASH AppWorld 417-TC Contrastive Branch.

Phases:
  dump_meta  : export datasets, api_docs/standard, and task specs.json (never ground_truth/)
  smoke      : 2-task end-to-end controlled live verification (train[0] seed -> train[1] contrastive)
  train_seed : 90 official train tasks under nomem + official grading (builds train_90 seed bank)
  tc417      : 417 test_challenge tasks in 6 zero-GT online rounds (arms2.schedule('test_challenge', 6)),
               followed by post-hoc official grading ONLY after all 6 rounds finish executing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from contrastive_arm import ContrastiveTC417Arm, MetaStore, OnlineBank  # noqa: E402

DEFAULT_GATEWAY_BASE = os.environ.get("SMASH_GATEWAY_URL", "http://127.0.0.1:3425/v1")
DEFAULT_MODEL_NAME = os.environ.get("SMASH_MODEL", "catsco/deepseek-flash")
DEFAULT_HARD_CAP_USD = float(os.environ.get("AW_HARD_CAP", "15.0"))
RESERVE_PER_CALL_USD = 0.02
GEN_MAIN = {"temperature": 0.0, "seed": 0, "reasoning_effort": "low", "max_tokens": 4096}
GEN_WATCHDOG = {
    "temperature": 0.0,
    "seed": 0,
    "reasoning_effort": "low",
    "max_tokens": 4096,
    "response_format": {"type": "json_object"},
}
# Exact SMASH Stage-1/2 price table (USD per 1M tokens)
PRICE = {"input": 0.15, "output": 0.60, "cache_read": 0.003}

DEFAULT_WSL_DISTRO = os.environ.get("APPWORLD_WSL_DISTRO", "ubuntu")
DEFAULT_CHROOT_ROOT = os.environ.get("APPWORLD_CHROOT_ROOT", "/var/lib/appworld-chroot")
DEFAULT_ASSETS_DIR = os.environ.get("APPWORLD_WHEELS_DIR", str(HERE.parents[1] / "runs" / "appworld-wheels"))


class BudgetExceeded(RuntimeError):
    pass


def normalize_chat_url(url: str) -> str:
    u = (url or DEFAULT_GATEWAY_BASE).strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    return u + "/chat/completions"


def win_to_wsl(p: str | Path) -> str:
    s = str(p).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def cached_of(u: dict[str, Any] | None) -> int:
    if not u:
        return 0
    return int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)


def calc_cost(u: dict[str, Any] | None) -> float:
    if not u:
        return 0.0
    c = cached_of(u)
    pt = int(u.get("prompt_tokens") or 0)
    ct = int(u.get("completion_tokens") or 0)
    return ((max(0, pt - c)) * PRICE["input"] + c * PRICE["cache_read"] + ct * PRICE["output"]) / 1e6


class GatewayClient:
    """Thread-safe budget-capped gateway client with 4-attempt jittered backoff retry and JSONL ledger."""

    def __init__(
        self,
        api_key: str,
        ledger_path: Path,
        gateway_url: str = DEFAULT_GATEWAY_BASE,
        model_name: str = DEFAULT_MODEL_NAME,
        hard_cap_usd: float = DEFAULT_HARD_CAP_USD,
        timeout: int = 180,
    ):
        if not api_key:
            raise RuntimeError("Gateway API key missing (set APPWORLD_GATEWAY_API_KEY or use local router token 'magpie')")
        self.api_key = api_key
        self.chat_url = normalize_chat_url(gateway_url)
        self.model_name = model_name
        self.hard_cap_usd = float(hard_cap_usd)
        self.ledger_path = ledger_path
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self._lock = threading.Lock()
        self._spent_usd = 0.0
        if self.ledger_path.exists():
            for ln in self.ledger_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    self._spent_usd += float(json.loads(ln).get("cost_usd") or 0.0)

    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    def _check_budget(self) -> None:
        with self._lock:
            if self._spent_usd + RESERVE_PER_CALL_USD > self.hard_cap_usd:
                raise BudgetExceeded(
                    f"Cumulative spend ${self._spent_usd:.4f} + reserve ${RESERVE_PER_CALL_USD:.2f} "
                    f"exceeds hard cap ${self.hard_cap_usd:.2f}"
                )

    def _log(self, rec: dict[str, Any]) -> None:
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            self._spent_usd += float(rec.get("cost_usd") or 0.0)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(line)

    def chat(
        self,
        messages: list[dict[str, Any]],
        phase: str,
        meta: dict[str, Any],
        gen: dict[str, Any],
        max_attempts: int = 4,
    ) -> dict[str, Any]:
        body = {"model": self.model_name, "messages": messages, **gen}
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_err = ""
        for attempt in range(1, max_attempts + 1):
            self._check_budget()
            t0 = time.monotonic()
            req = urllib.request.Request(self.chat_url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    dt = time.monotonic() - t0
                    env = json.loads(raw)
                    choices = env.get("choices") or []
                    if not choices:
                        raise RuntimeError(f"Empty choices in gateway response: {raw[:400]}")
                    msg = choices[0].get("message") or {}
                    usage = env.get("usage") or {}
                    cost_usd = calc_cost(usage)
                    self._log(
                        {
                            "ts": round(time.time(), 3),
                            "phase": phase,
                            "model": self.model_name,
                            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                            "cached_tokens": cached_of(usage),
                            "completion_tokens": int(usage.get("completion_tokens") or 0),
                            "cost_usd": round(cost_usd, 8),
                            "latency_s": round(dt, 3),
                            **meta,
                        }
                    )
                    return {
                        "content": msg.get("content") or "",
                        "reasoning_content": msg.get("reasoning_content") or "",
                        "finish_reason": choices[0].get("finish_reason"),
                        "usage": usage,
                        "cost_usd": cost_usd,
                        "latency_s": dt,
                    }
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:500]
                except Exception:  # noqa: BLE001
                    pass
                last_err = f"HTTP {e.code}: {err_body}"
                if e.code not in (408, 409, 425, 429, 500, 502, 503, 504) or attempt >= max_attempts:
                    raise RuntimeError(f"Gateway call failed ({phase}, attempt {attempt}): {last_err}") from e
            except (urllib.error.URLError, http.client.HTTPException, socket.timeout, TimeoutError, ConnectionError, OSError) as e:
                last_err = repr(e)
                if attempt >= max_attempts:
                    raise RuntimeError(f"Gateway transport failed ({phase}, attempt {attempt}): {last_err}") from e
            sleep_s = (2 ** attempt) + random.uniform(0.1, 0.9)
            time.sleep(sleep_s)
        raise RuntimeError(f"Gateway call exhausted retries: {last_err}")


def _wsl_cmd(distro: str, args: list[str]) -> list[str]:
    if os.name == "nt":
        return ["wsl.exe", "-d", distro, "-u", "root", "--", *args]
    return args


def dump_meta(distro: str, chroot_root: str, meta_dir: Path) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    sandbox_wsl = win_to_wsl(HERE / "sandbox.sh")
    meta_wsl = win_to_wsl(meta_dir)
    cmd = _wsl_cmd(distro, ["sh", sandbox_wsl, "dump_meta", chroot_root, meta_wsl])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or "DUMP_META_OK" not in r.stdout:
        raise RuntimeError(f"dump_meta failed rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}")
    print(f"[dump_meta] exported task metadata to {meta_dir}", flush=True)


def run_one_task(
    *,
    task_id: str,
    exp_name: str,
    arm_mode: str,
    bank: OnlineBank | None,
    client: GatewayClient,
    run_dir: Path,
    distro: str,
    chroot_root: str,
    assets_win: str,
    timeout_s: int = 900,
    do_grade: bool = True,
) -> dict[str, Any]:
    """Execute one task in an isolated chroot, preserve m0/, and optionally run official grade."""
    attempt = uuid.uuid4().hex
    sandbox_wsl = win_to_wsl(HERE / "sandbox.sh")
    repo_exp_wsl = win_to_wsl(HERE)
    assets_wsl = win_to_wsl(assets_win)
    m0_dest_dir = run_dir / "m0" / exp_name / task_id
    m0_dest_wsl = win_to_wsl(m0_dest_dir)
    receipt_path = run_dir / "receipts" / exp_name / f"{task_id}.json"
    eval_path = run_dir / "evals" / exp_name / f"{task_id}.eval.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    main_phase = f"{exp_name}_main"
    watchdog_phase = f"{exp_name}_watchdog_branch"

    arm: ContrastiveTC417Arm | None = None
    if arm_mode == "contrastive":
        assert bank is not None

        def _watchdog_fn(sys_prompt: str, user_prompt: str, meta: dict[str, Any]) -> dict[str, Any]:
            return client.chat(
                messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                phase=watchdog_phase,
                meta={"exp": exp_name, **meta},
                gen=GEN_WATCHDOG,
            )

        arm = ContrastiveTC417Arm(bank=bank, watchdog_llm_fn=_watchdog_fn)

    cmd_run = _wsl_cmd(
        distro,
        ["sh", sandbox_wsl, "run", chroot_root, attempt, task_id, exp_name, repo_exp_wsl, assets_wsl, str(timeout_s)],
    )
    proc = subprocess.Popen(
        cmd_run,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    done_msg: dict[str, Any] | None = None
    rpc_error: str | None = None
    try:
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            mtype = msg.get("type")
            if mtype == "memory_begin":
                note = arm.begin(msg.get("ctx") or {}) if arm is not None else ""
                resp = {"note": note, "expose_read_turns": False}
                proc.stdin.write(json.dumps(resp, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            elif mtype == "read_turns":
                txt = arm.handle_read_turns(msg.get("turn_indices")) if arm is not None else ""
                proc.stdin.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            elif mtype == "model":
                try:
                    out = client.chat(
                        messages=msg["messages"],
                        phase=main_phase,
                        meta={"exp": exp_name, "task_id": task_id, "step": msg.get("step")},
                        gen=GEN_MAIN,
                    )
                    proc.stdin.write(json.dumps(out, ensure_ascii=False) + "\n")
                except Exception as e:  # noqa: BLE001
                    rpc_error = repr(e)
                    proc.stdin.write(json.dumps({"error": rpc_error}, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            elif mtype == "memory_after_step":
                try:
                    note = (
                        arm.after_step(
                            int(msg.get("step") or 0),
                            str(msg.get("code") or ""),
                            str(msg.get("output") or ""),
                            list(msg.get("new_calls") or []),
                        )
                        if arm is not None
                        else ""
                    )
                    proc.stdin.write(json.dumps({"note": note}, ensure_ascii=False) + "\n")
                except Exception as e:  # noqa: BLE001
                    rpc_error = repr(e)
                    proc.stdin.write(json.dumps({"error": rpc_error}, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            elif mtype == "done":
                done_msg = msg
                break
        proc.wait(timeout=30)
        stderr_txt = proc.stderr.read()[-1000:]

        # Copy m0 out to persistent run_dir
        if done_msg is not None and done_msg.get("status") == "ok":
            m0_dest_dir.mkdir(parents=True, exist_ok=True)
            cmd_copy = _wsl_cmd(
                distro,
                ["sh", sandbox_wsl, "copy_m0", chroot_root, attempt, task_id, exp_name, repo_exp_wsl, assets_wsl, "60", m0_dest_wsl],
            )
            subprocess.run(cmd_copy, capture_output=True, text=True, timeout=60, check=True)

        eval_out: dict[str, Any] | None = None
        if do_grade and done_msg is not None and done_msg.get("status") == "ok":
            cmd_grade = _wsl_cmd(
                distro,
                ["sh", sandbox_wsl, "grade", chroot_root, attempt, task_id, exp_name, repo_exp_wsl, assets_wsl, "120"],
            )
            rg = subprocess.run(cmd_grade, capture_output=True, text=True, encoding="utf-8", timeout=150)
            for gl in rg.stdout.splitlines():
                gl = gl.strip()
                if not gl:
                    continue
                try:
                    gobj = json.loads(gl)
                except json.JSONDecodeError:
                    continue
                if gobj.get("type") == "grade_done":
                    eval_out = gobj["eval"]
                    break
            if eval_out is not None:
                eval_path.write_text(json.dumps(eval_out, ensure_ascii=False, indent=1), encoding="utf-8")
            else:
                rpc_error = f"grade failed rc={rg.returncode}: {rg.stderr[-400:]}"

        receipt = {
            "task_id": task_id,
            "exp_name": exp_name,
            "arm_mode": arm_mode,
            "attempt": attempt,
            "status": (done_msg or {}).get("status") or "error",
            "completed": bool((done_msg or {}).get("completed")),
            "n_steps": int((done_msg or {}).get("n_steps") or 0),
            "wall_s": float((done_msg or {}).get("wall_s") or 0.0),
            "error": (done_msg or {}).get("error") or rpc_error or (stderr_txt if proc.returncode != 0 else ""),
            "graded": eval_out is not None,
            "success": bool(eval_out.get("success")) if eval_out is not None else None,
            "memory_log": arm.task_log() if arm is not None else None,
            "stage_preserved": not do_grade,
        }
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8")
        return receipt
    finally:
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        run_succeeded = done_msg is not None and done_msg.get("status") == "ok"
        if do_grade or not run_succeeded:
            cmd_clean = _wsl_cmd(
                distro,
                ["sh", sandbox_wsl, "cleanup", chroot_root, attempt, task_id, exp_name, repo_exp_wsl, assets_wsl, "30"],
            )
            subprocess.run(cmd_clean, capture_output=True, timeout=60)


def grade_preserved_attempt(
    *,
    task_id: str,
    exp_name: str,
    attempt: str,
    run_dir: Path,
    distro: str,
    chroot_root: str,
    assets_win: str,
) -> dict[str, Any]:
    """Grade a preserved attempt AFTER all online rounds finish, then clean up its stage dir."""
    sandbox_wsl = win_to_wsl(HERE / "sandbox.sh")
    repo_exp_wsl = win_to_wsl(HERE)
    assets_wsl = win_to_wsl(assets_win)
    eval_path = run_dir / "evals" / exp_name / f"{task_id}.eval.json"
    receipt_path = run_dir / "receipts" / exp_name / f"{task_id}.json"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        cmd_grade = _wsl_cmd(
            distro,
            ["sh", sandbox_wsl, "grade", chroot_root, attempt, task_id, exp_name, repo_exp_wsl, assets_wsl, "120"],
        )
        rg = subprocess.run(cmd_grade, capture_output=True, text=True, encoding="utf-8", timeout=150)
        eval_out = None
        for gl in rg.stdout.splitlines():
            gl = gl.strip()
            if not gl:
                continue
            try:
                gobj = json.loads(gl)
            except json.JSONDecodeError:
                continue
            if gobj.get("type") == "grade_done":
                eval_out = gobj["eval"]
                break
        if eval_out is None:
            raise RuntimeError(f"Grading produced no grade_done for {task_id}: rc={rg.returncode} stderr={rg.stderr[-400:]}")
        eval_path.write_text(json.dumps(eval_out, ensure_ascii=False, indent=1), encoding="utf-8")
        if receipt_path.exists():
            rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            rec["graded"] = True
            rec["success"] = bool(eval_out.get("success"))
            rec["stage_preserved"] = False
            receipt_path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        return {"task_id": task_id, "success": bool(eval_out.get("success"))}
    finally:
        cmd_clean = _wsl_cmd(
            distro,
            ["sh", sandbox_wsl, "cleanup", chroot_root, attempt, task_id, exp_name, repo_exp_wsl, assets_wsl, "30"],
        )
        subprocess.run(cmd_clean, capture_output=True, timeout=60)


def build_bank(
    meta: MetaStore,
    run_dir: Path,
    train_exp: str,
    train_ids: list[str],
    online_exp: str | None = None,
    online_ids: list[str] | None = None,
    bank_name: str = "train90",
) -> OnlineBank:
    """Build OnlineBank from train seed (with official eval) + earlier online rounds (NO eval/GT)."""
    bank = OnlineBank(meta=meta, bank_name=bank_name)
    for tid in train_ids:
        ep_eval = run_dir / "evals" / train_exp / f"{tid}.eval.json"
        m0_dir = run_dir / "m0" / train_exp / tid
        if not ep_eval.exists() or not m0_dir.exists():
            continue
        ev = json.loads(ep_eval.read_text(encoding="utf-8"))
        bank.add_episode(train_exp, tid, m0_dir, official_pass=bool(ev.get("success")))
    if online_exp and online_ids:
        for tid in online_ids:
            m0_dir = run_dir / "m0" / online_exp / tid
            if m0_dir.exists():
                bank.add_episode(online_exp, tid, m0_dir, official_pass=None)
    bank.finalize()
    return bank


def run_batch(
    *,
    task_ids: list[str],
    exp_name: str,
    arm_mode: str,
    bank: OnlineBank | None,
    client: GatewayClient,
    run_dir: Path,
    distro: str,
    chroot_root: str,
    assets_win: str,
    workers: int,
    do_grade: bool,
    max_retries: int = 2,
) -> list[dict[str, Any]]:
    """Run a list of tasks with resumability and retry ONLY for ungraded/transport errors."""
    results: list[dict[str, Any]] = []
    pending: list[str] = []
    for tid in task_ids:
        rp = run_dir / "receipts" / exp_name / f"{tid}.json"
        ep = run_dir / "evals" / exp_name / f"{tid}.eval.json"
        if rp.exists():
            rec = json.loads(rp.read_text(encoding="utf-8"))
            if rec.get("status") == "ok":
                if ep.exists() and (rec.get("graded") or not do_grade):
                    results.append(rec)
                    continue
                if not do_grade and rec.get("attempt"):
                    sandbox_wsl = win_to_wsl(HERE / "sandbox.sh")
                    repo_exp_wsl = win_to_wsl(HERE)
                    assets_wsl = win_to_wsl(assets_win)
                    chk = subprocess.run(
                        _wsl_cmd(distro, ["sh", sandbox_wsl, "check_stage", chroot_root, str(rec["attempt"]), tid, exp_name, repo_exp_wsl, assets_wsl, "15"]),
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if "STAGE_OK" in chk.stdout:
                        results.append(rec)
                        continue
        pending.append(tid)

    print(f"[{exp_name}] total={len(task_ids)} already_done={len(results)} pending={len(pending)} workers={workers}", flush=True)
    for attempt_round in range(max_retries + 1):
        if not pending:
            break
        if attempt_round > 0:
            print(f"[{exp_name}] retry pass {attempt_round}/{max_retries} for {len(pending)} errored/ungraded tasks", flush=True)
        still_failed: list[str] = []
        done_count = len(results)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    run_one_task,
                    task_id=tid,
                    exp_name=exp_name,
                    arm_mode=arm_mode,
                    bank=bank,
                    client=client,
                    run_dir=run_dir,
                    distro=distro,
                    chroot_root=chroot_root,
                    assets_win=assets_win,
                    do_grade=do_grade,
                ): tid
                for tid in pending
            }
            for fut in concurrent.futures.as_completed(futs):
                tid = futs[fut]
                try:
                    rec = fut.result()
                except Exception as e:  # noqa: BLE001
                    rec = {"task_id": tid, "status": "error", "error": repr(e), "graded": False}
                ok = rec.get("status") == "ok" and ((not do_grade) or rec.get("graded"))
                if ok:
                    results.append(rec)
                    done_count += 1
                    if done_count % 10 == 0 or done_count == len(task_ids):
                        succ = sum(1 for r in results if r.get("success") is True)
                        print(
                            f"[{exp_name}] progress {done_count}/{len(task_ids)} "
                            f"(graded_pass={succ if do_grade else 'deferred'})",
                            flush=True,
                        )
                else:
                    print(f"[{exp_name}] FAIL {tid}: {rec.get('error', '')[:200]}", flush=True)
                    still_failed.append(tid)
        pending = still_failed
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["dump_meta", "smoke", "train_seed", "tc417"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--gateway-url", default=DEFAULT_GATEWAY_BASE)
    ap.add_argument("--model", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--max-usd", type=float, default=DEFAULT_HARD_CAP_USD)
    ap.add_argument("--distro", default=DEFAULT_WSL_DISTRO)
    ap.add_argument("--chroot-root", default=DEFAULT_CHROOT_ROOT)
    ap.add_argument("--assets-dir", "--assets-win", dest="assets_win", default=DEFAULT_ASSETS_DIR)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    meta_dir = run_dir / "meta"
    if args.phase == "dump_meta":
        dump_meta(args.distro, args.chroot_root, meta_dir)
        return

    if not (meta_dir / "datasets" / "test_challenge.txt").exists():
        dump_meta(args.distro, args.chroot_root, meta_dir)

    meta = MetaStore(meta_dir)
    api_key = (
        os.environ.get("APPWORLD_GATEWAY_API_KEY")
        or os.environ.get("SMASH_GATEWAY_API_KEY")
        or "magpie"
    ).strip()
    client = GatewayClient(
        api_key=api_key,
        ledger_path=run_dir / "ledger.jsonl",
        gateway_url=args.gateway_url,
        model_name=args.model,
        hard_cap_usd=args.max_usd,
    )

    if args.phase == "smoke":
        tids = meta.task_ids("train")[:2]
        print(f"[smoke] Step 1: seed task {tids[0]} under nomem", flush=True)
        r0 = run_one_task(
            task_id=tids[0],
            exp_name="smoke_seed",
            arm_mode="nomem",
            bank=None,
            client=client,
            run_dir=run_dir,
            distro=args.distro,
            chroot_root=args.chroot_root,
            assets_win=args.assets_win,
            do_grade=True,
        )
        print(f"[smoke] seed result: status={r0['status']} graded={r0['graded']} success={r0['success']} steps={r0['n_steps']}", flush=True)
        bank = build_bank(meta, run_dir, "smoke_seed", [tids[0]], bank_name="smoke_bank")
        print(
            f"[smoke] built bank: episodes={len(bank.D)} edges={len(bank.E)} "
            f"write_coords={sum(len(v) for v in bank.write_api_coords.values())} secrets={len(bank._secrets)}",
            flush=True,
        )
        print(f"[smoke] Step 2: contrastive task {tids[1]}", flush=True)
        r1 = run_one_task(
            task_id=tids[1],
            exp_name="smoke_contrastive",
            arm_mode="contrastive",
            bank=bank,
            client=client,
            run_dir=run_dir,
            distro=args.distro,
            chroot_root=args.chroot_root,
            assets_win=args.assets_win,
            do_grade=True,
        )
        print(
            f"[smoke] contrastive result: status={r1['status']} graded={r1['graded']} success={r1['success']} "
            f"steps={r1['n_steps']} log={json.dumps(r1.get('memory_log'), ensure_ascii=False)}",
            flush=True,
        )
        return

    if args.phase == "train_seed":
        train_ids = meta.task_ids("train")
        res = run_batch(
            task_ids=train_ids,
            exp_name="train_seed",
            arm_mode="nomem",
            bank=None,
            client=client,
            run_dir=run_dir,
            distro=args.distro,
            chroot_root=args.chroot_root,
            assets_win=args.assets_win,
            workers=args.workers,
            do_grade=True,
        )
        passed = sum(1 for r in res if r.get("success") is True)
        print(f"[train_seed] DONE: {len(res)}/{len(train_ids)} settled, official_pass={passed}/{len(train_ids)}", flush=True)
        return

    if args.phase == "tc417":
        train_ids = meta.task_ids("train")
        # Verify train_seed is complete
        missing_train = [t for t in train_ids if not (run_dir / "evals" / "train_seed" / f"{t}.eval.json").exists()]
        if missing_train:
            raise RuntimeError(f"train_seed incomplete ({len(missing_train)} missing); run --phase train_seed first")

        rounds = meta.schedule("test_challenge", n_rounds=6)
        exp_name = "tc417_contrastive"
        all_tc_ids = [t for rnd in rounds for t in rnd]
        assert len(all_tc_ids) == 417, len(all_tc_ids)

        # Execute all 6 rounds with ZERO tc417 evals on disk (post-hoc grading deferred until after Round 5!)
        for r_idx, rnd_ids in enumerate(rounds):
            prior_ids = [t for prev in rounds[:r_idx] for t in prev]
            bank = build_bank(
                meta=meta,
                run_dir=run_dir,
                train_exp="train_seed",
                train_ids=train_ids,
                online_exp=exp_name if r_idx > 0 else None,
                online_ids=prior_ids if r_idx > 0 else None,
                bank_name=f"train90_online_r{r_idx}",
            )
            print(
                f"[{exp_name}] === Round {r_idx}/5 ({len(rnd_ids)} tasks) | bank={bank.bank_name} "
                f"episodes={len(bank.D)} edges={len(bank.E)} write_coords={sum(len(v) for v in bank.write_api_coords.values())} "
                f"secrets={len(bank._secrets)} ===",
                flush=True,
            )
            run_batch(
                task_ids=rnd_ids,
                exp_name=exp_name,
                arm_mode="contrastive",
                bank=bank,
                client=client,
                run_dir=run_dir,
                distro=args.distro,
                chroot_root=args.chroot_root,
                assets_win=args.assets_win,
                workers=args.workers,
                do_grade=False,  # Defer grading until ALL 6 rounds finish (100% zero-GT guarantee!)
            )

        # Post-hoc official grading of all 417 tasks
        to_grade: list[tuple[str, str]] = []
        for tid in all_tc_ids:
            ep = run_dir / "evals" / exp_name / f"{tid}.eval.json"
            rp = run_dir / "receipts" / exp_name / f"{tid}.json"
            if ep.exists():
                continue
            if rp.exists():
                rec = json.loads(rp.read_text(encoding="utf-8"))
                if rec.get("status") == "ok" and rec.get("attempt"):
                    to_grade.append((tid, rec["attempt"]))

        print(f"[{exp_name}] === Post-hoc official grading for {len(to_grade)} tasks ===", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, args.workers)) as ex:
            futs = {
                ex.submit(
                    grade_preserved_attempt,
                    task_id=tid,
                    exp_name=exp_name,
                    attempt=att,
                    run_dir=run_dir,
                    distro=args.distro,
                    chroot_root=args.chroot_root,
                    assets_win=args.assets_win,
                ): tid
                for tid, att in to_grade
            }
            graded_done = 0
            for fut in concurrent.futures.as_completed(futs):
                tid = futs[fut]
                try:
                    fut.result()
                    graded_done += 1
                    if graded_done % 25 == 0 or graded_done == len(to_grade):
                        print(f"[{exp_name}] graded {graded_done}/{len(to_grade)}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"[{exp_name}] GRADE ERROR {tid}: {e}", flush=True)

        # Final summary
        graded_total = 0
        passed_total = 0
        for tid in all_tc_ids:
            ep = run_dir / "evals" / exp_name / f"{tid}.eval.json"
            if ep.exists():
                graded_total += 1
                if json.loads(ep.read_text(encoding="utf-8")).get("success"):
                    passed_total += 1
        print(
            f"[{exp_name}] COMPLETE: graded={graded_total}/417 TGC={passed_total}/{graded_total} "
            f"({100.0 * passed_total / max(1, graded_total):.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
