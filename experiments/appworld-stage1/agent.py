"""Faithful re-implementation of AppWorld's official `simplified_react_code_agent`
(vendor_official/react_code_agent.py + agent.py @ UPSTREAM_COMMIT) on the installed appworld==0.1.3.post1.

Identical to upstream: prompt = vendor_official/instructions.txt rendered with jinja2 (instruction, main_user,
app_descriptions json indent=1) + "\n\n", split into messages by text_to_messages; observation turns are
"Output:\n```\n...```\n\n"; code extraction regexes with ignore_multiple_calls=True; max_steps=50;
max_prompt_length/max_output_length=None; AppWorld(random_seed=100, raise_on_extra_parameters=True);
break as soon as world.task_completed().
Differences (documented): drop_reasoning_content=True (upstream option) and the LLM is catsco/deepseek-flash
via the local gateway with temperature=0, seed=0, reasoning_effort=low, max_tokens=4096.
Memory arms may append text ONLY at the tail of the task turn (begin) or of an observation turn (after_step),
so the message history stays append-only and the gateway prefix cache is preserved.
"""
from __future__ import annotations

import json
import re
import time
import traceback
from pathlib import Path

from jinja2 import Template

import llm
from m0 import M0Recorder

HERE = Path(__file__).resolve().parent
PROMPT = (HERE / "vendor_official" / "instructions.txt").read_text().lstrip()
MAX_STEPS = 50
GEN = {"temperature": 0, "seed": 0, "reasoning_effort": "low", "max_tokens": 4096}
FULL_CODE = r"```python\n(.*?)```"
PARTIAL_CODE = r".*```python\n(.*)"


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
        return mt.group(1).strip(), original[: mt.end()]  # ignore_multiple_calls=True
    pm = re.match(PARTIAL_CODE, original, flags=re.DOTALL)
    if pm:
        code = pm.group(1).strip()
        if not text.endswith("\n"):
            text += "\n"
        return code, text + "```"
    return "", text


def initial_messages(world) -> list[dict]:
    app_descriptions = json.dumps([{"name": k, "description": v} for k, v in world.task.app_descriptions.items()], indent=1)
    out = Template(PROMPT).render({"instruction": world.task.instruction, "main_user": world.task.supervisor,
                                   "app_descriptions": app_descriptions})
    return text_to_messages(out + "\n\n")


def run_task(task_id: str, experiment: str, arm: str, memory, out_root: Path) -> dict:
    from appworld import AppWorld

    t0 = time.time()
    steps: list[dict] = []
    status = "ok"
    err = None
    with AppWorld(task_id=task_id, experiment_name=experiment, random_seed=100, raise_on_extra_parameters=True) as world:
        rec = M0Recorder(world)
        task_dir = Path(world.output_directory)
        messages = initial_messages(world)
        ctx = {"task_id": task_id, "instruction": world.task.instruction, "allowed_apps": list(world.task.allowed_apps),
               "supervisor_email": world.task.supervisor.email}
        begin_note = memory.begin(ctx)
        if begin_note:
            messages[-1]["content"] += begin_note
        for k, v in memory.namespace().items():
            world.shell.user_ns[k] = v
        last_output = None
        pending_note = ""
        try:
            for step in range(1, MAX_STEPS + 1):
                if last_output is not None:
                    nl = "\n" if not last_output.endswith("\n") else ""
                    messages.append({"role": "user", "content": "Output:\n```\n" + last_output + nl + "```\n\n" + pending_note})
                tag = {"phase": "agent", "arm": arm, "exp": experiment, "task_id": task_id, "step": step}
                out = llm.chat(messages, tag, GEN)
                code, fixed = extract_code_and_fix_content(out["content"])
                messages.append({"role": "assistant", "content": fixed + "\n\n"})
                output, s, e = rec.execute(code)
                new_calls = rec.calls_in(s, e)
                pending_note = memory.after_step(step, code, output, new_calls, rec) or ""
                steps.append({"step": step, "code": code, "output": output, "reasoning_content": out["reasoning_content"],
                              "finish_reason": out["finish_reason"], "usage": out["usage"], "cost_usd": out["cost_usd"],
                              "latency_s": round(out["latency_s"], 3), "api_call_idx": [s, e],
                              "note_appended_next": pending_note})
                last_output = output
                if world.task_completed():
                    break
        except llm.BudgetExceeded as ex:
            status, err = "budget_stop", str(ex)
        except Exception as ex:  # noqa: BLE001
            status, err = "error", traceback.format_exc()[-3000:]
        completed = world.task_completed()
        rec.dump(task_dir / "m0")
    traj = {"task_id": task_id, "arm": arm, "experiment": experiment, "status": status, "error": err,
            "completed": completed, "n_steps": len(steps), "wall_s": round(time.time() - t0, 2),
            "begin_note": begin_note, "memory_log": memory.task_log() if hasattr(memory, "task_log") else None,
            "messages": messages, "steps": steps, "generation": GEN}
    (task_dir / "m0" / "trajectory.json").write_text(json.dumps(traj, ensure_ascii=False, default=str))
    u = [st["usage"] for st in steps]
    return {"task_id": task_id, "arm": arm, "status": status, "completed": completed, "n_steps": len(steps),
            "wall_s": traj["wall_s"], "prompt_tokens": sum(x.get("prompt_tokens", 0) for x in u),
            "cached_tokens": sum(llm.cached_of(x) for x in u), "completion_tokens": sum(x.get("completion_tokens", 0) for x in u),
            "cost_usd": round(sum(st["cost_usd"] for st in steps), 6), "error": (err or "")[-500:]}


class NoMem:
    name = "nomem"

    def reset_task(self):
        pass

    def begin(self, ctx):
        return ""

    def namespace(self):
        return {}

    def after_step(self, step, code, output, new_calls, rec):
        return ""
