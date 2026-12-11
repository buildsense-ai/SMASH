"""AppWorld sandbox worker for SMASH 417-TC Contrastive Branch.

Runs inside the isolated AppWorld chroot (no network, no ground_truth/ during `run`).
Implements the exact SMASH Stage-1/Stage-2 official `simplified_react_code_agent` scaffold:
  - Prompt: vendor_official/instructions.txt (zero custom prompt engineering)
  - MAX_STEPS = 50, AppWorld(random_seed=100, raise_on_extra_parameters=True)
  - ignore_multiple_calls = True
  - Lossless M0Recorder (m0.py)
  - Communicates with host runner over stdin/stdout JSONL for LLM calls & memory hooks.
"""
from __future__ import annotations

import json
import re
import sys
import time
import traceback
from pathlib import Path

MAX_STEPS = 50
FULL_CODE = r"```python\n(.*?)```"
PARTIAL_CODE = r".*```python\n(.*)"


def _send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def _rpc(obj: dict) -> dict:
    _send(obj)
    line = sys.stdin.readline()
    if not line:
        raise RuntimeError(f"Host RPC closed while waiting for response to {obj.get('type')}")
    resp = json.loads(line)
    if resp.get("error"):
        raise RuntimeError(f"Host RPC error ({obj.get('type')}): {resp['error']}")
    return resp


def text_to_messages(input_str: str) -> list[dict]:
    msgs: list[dict] = []
    last_start = 0
    for m in re.finditer("(USER|ASSISTANT|SYSTEM):\n", input_str, flags=re.IGNORECASE):
        last_end = m.span()[0]
        if not msgs:
            if last_end != 0:
                raise ValueError("Start of the prompt has no assigned role")
        else:
            msgs[-1]["content"] = input_str[last_start:last_end]
        msgs.append({"role": m.group(1).lower(), "content": None})
        last_start = m.span()[1]
    msgs[-1]["content"] = input_str[last_start:]
    return msgs


def extract_code_and_fix_content(text: str) -> tuple[str, str]:
    original = text
    for mt in re.finditer(FULL_CODE, original, flags=re.DOTALL):
        return mt.group(1).strip(), original[: mt.end()]
    pm = re.match(PARTIAL_CODE, original, flags=re.DOTALL)
    if pm:
        code = pm.group(1).strip()
        if not text.endswith("\n"):
            text += "\n"
        return code, text + "```"
    return "", text


def initial_messages(world, prompt_text: str) -> list[dict]:
    from jinja2 import Template

    app_descriptions = json.dumps(
        [{"name": k, "description": v} for k, v in world.task.app_descriptions.items()],
        indent=1,
    )
    out = Template(prompt_text).render(
        {
            "instruction": world.task.instruction,
            "main_user": world.task.supervisor,
            "app_descriptions": app_descriptions,
        }
    )
    return text_to_messages(out + "\n\n")


def run_task(task_id: str, exp_name: str) -> None:
    from appworld import AppWorld
    from m0 import M0Recorder

    AppWorld.init_defaults.load_ground_truth = False
    prompt_path = Path(__file__).resolve().parent / "instructions.txt"
    prompt_text = prompt_path.read_text(encoding="utf-8").lstrip()

    t0 = time.time()
    steps: list[dict] = []
    status = "ok"
    err = None
    begin_note = ""
    completed = False

    with AppWorld(
        task_id=task_id,
        experiment_name=exp_name,
        random_seed=100,
        raise_on_extra_parameters=True,
    ) as world:
        rec = M0Recorder(world)
        task_dir = Path(world.output_directory)
        messages = initial_messages(world, prompt_text)
        ctx = {
            "task_id": task_id,
            "instruction": world.task.instruction,
            "allowed_apps": list(world.task.allowed_apps),
            "supervisor_email": world.task.supervisor.email,
        }
        begin_resp = _rpc({"type": "memory_begin", "ctx": ctx})
        begin_note = str(begin_resp.get("note") or "")
        if begin_note:
            messages[-1]["content"] += begin_note

        if begin_resp.get("expose_read_turns"):
            def read_turns(turn_indices=None, cursor=None):
                r = _rpc({"type": "read_turns", "turn_indices": turn_indices, "cursor": cursor})
                return str(r.get("text") or "")

            world.shell.user_ns["read_turns"] = read_turns

        last_output = None
        pending_note = ""
        try:
            for step in range(1, MAX_STEPS + 1):
                if last_output is not None:
                    nl = "\n" if not last_output.endswith("\n") else ""
                    messages.append(
                        {
                            "role": "user",
                            "content": "Output:\n```\n" + last_output + nl + "```\n\n" + pending_note,
                        }
                    )
                out = _rpc({"type": "model", "step": step, "messages": messages})
                code, fixed = extract_code_and_fix_content(str(out.get("content") or ""))
                messages.append({"role": "assistant", "content": fixed + "\n\n"})
                output, s, e = rec.execute(code)
                new_calls = rec.calls_in(s, e)
                after_resp = _rpc(
                    {
                        "type": "memory_after_step",
                        "step": step,
                        "code": code,
                        "output": output,
                        "new_calls": new_calls,
                        "n_session_calls": len(rec.calls),
                    }
                )
                pending_note = str(after_resp.get("note") or "")
                steps.append(
                    {
                        "step": step,
                        "code": code,
                        "output": output,
                        "reasoning_content": out.get("reasoning_content") or "",
                        "finish_reason": out.get("finish_reason"),
                        "usage": out.get("usage") or {},
                        "cost_usd": out.get("cost_usd", 0.0),
                        "latency_s": round(float(out.get("latency_s") or 0.0), 3),
                        "api_call_idx": [s, e],
                        "note_appended_next": pending_note,
                    }
                )
                last_output = output
                if world.task_completed():
                    break
        except Exception:  # noqa: BLE001
            status = "error"
            err = traceback.format_exc()[-3000:]

        completed = bool(world.task_completed())
        rec.dump(task_dir / "m0")
        traj = {
            "task_id": task_id,
            "experiment": exp_name,
            "status": status,
            "error": err,
            "completed": completed,
            "n_steps": len(steps),
            "wall_s": round(time.time() - t0, 2),
            "begin_note": begin_note,
            "messages": messages,
            "steps": steps,
        }
        (task_dir / "m0" / "trajectory.json").write_text(
            json.dumps(traj, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    _send(
        {
            "type": "done",
            "task_id": task_id,
            "status": status,
            "completed": completed,
            "n_steps": len(steps),
            "wall_s": round(time.time() - t0, 2),
            "error": (err or "")[-500:],
        }
    )


def grade_task(task_id: str, exp_name: str) -> None:
    from contextlib import redirect_stdout
    from appworld.evaluator import evaluate_task

    with redirect_stdout(sys.stderr):
        res = evaluate_task(
            task_id=task_id,
            experiment_name=exp_name,
            suppress_errors=True,
            save_report=False,
        )
    out = res.to_dict(stats_only=True) if hasattr(res, "to_dict") else dict(res)
    _send({"type": "grade_done", "task_id": task_id, "eval": out})


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("Usage: sandbox_worker.py <run|grade> <task_id> <exp_name>")
    op, task_id, exp_name = sys.argv[1], sys.argv[2], sys.argv[3]
    if op == "run":
        run_task(task_id, exp_name)
    elif op == "grade":
        grade_task(task_id, exp_name)
    else:
        raise SystemExit(f"Unknown operation: {op}")


if __name__ == "__main__":
    main()
