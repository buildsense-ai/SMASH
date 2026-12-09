"""Wire Belief Layer B, pull memory tools and F1-F3 into the upstream SmashCLSystem (R8c).

The upstream shim (`runs/cl-bench/upstream/src/systems/smash_cl/system.py`) lives outside
this experiment's owned path, so it is patched at import time instead of edited:
`install_import_hook()` registers a meta-path hook (clbench_leakfree.register_patch) that
patches the class whenever the module is imported, in the parent and in spawned workers
(the worker sitecustomize shim calls it). Disable with SMASH_CL_BELIEF=0 (legacy arm).

What changes per instance:
  F3  `_build_memory_block` first joins pending reflector threads (bounded, 120 s default);
      the barrier record (episodes_reflected vs instance_index) is logged per instance.
  B   the pushed block is rendered from B's key-scoped frontier with F1 ranking against the
      instance prompt; delivered belief ids are logged per instance (R6 forensics gap).
  M3  the solver may answer with `MEMORY <tool> ...` (search / beliefs / belief / episode /
      recent): executed read-only, logged to M0 as memory_query#k / memory_result#k turns,
      at most SMASH_CL_MEMORY_TOOL_CALLS (default 3) per turn; the env is never touched.
  F2  the reflector sees B's ranked, whole-entry view and writes to B through
      apply_reflector_output_b (code admits; anchors and quotes verified against M0).
  M2  on instance completion the episode's outcome (structured metadata, else verdict text)
      is LOGGED for every delivered or cited belief as a pinned `outcome_logged` event (R10b:
      log-only; code derives no status from outcomes, so nothing is falsified in bulk).

R10b (minimal "beyond retrieval" simplification, Fable R9 §2.4):
  * push = `B.render_index_block`, hard-capped at SMASH_CL_PUSH_MAX_CHARS (default and max 2,000):
    counts, the agent's own notes, recent outcomes, <= 3 FTS-matched beliefs, the table line;
  * pull adds `MEMORY sql <SELECT>` (read-only SQLite: M0 attached mode=ro + a B snapshot, authorizer
    allows SELECT/READ/FUNCTION only) and the write path `MEMORY note <text>` / `MEMORY retire <id> <why>`
    (append-only `notes` table in M0, pinned by code to sha256 of the current episode transcript);
  * live per-verb usage counts are logged per episode and in the run artifacts.
"""

from __future__ import annotations

import functools
import os
import re
import threading

import smash_cl
import smash_cl_belief as B
import clbench_leakfree

SYSTEM_MODULE = "src.systems.smash_cl.system"
ENV_FLAG = "SMASH_CL_BELIEF"
_tl = threading.local()


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "1") != "0"


def patch_system_class(cls, module) -> None:
    if getattr(cls, "_smash_b_patched", False):
        return
    orig_init = cls.__init__
    orig_respond = cls.respond
    orig_observe = cls.observe
    orig_artifacts = cls.get_run_artifacts
    orig_system_message = cls._system_message
    orig_cwso = module.completion_with_structured_output

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self.beliefs = B.BeliefLayer()
        self._ctx_keys = frozenset()
        self._bg = frozenset()
        self._ep_keys: dict[int, frozenset] = {}
        self.memtools = B.MemoryTools(self.store, self.beliefs, lambda: (self._ctx_keys, self._bg),
                                      pin_fn=lambda: (self._episode_id, self._episode_turn),
                                      lock=self._reflect_lock)
        # R10b: slim push, <= 2,000 chars whatever --system.memory_char_budget says
        self.push_max_chars = min(B.PUSH_MAX_CHARS, int(os.environ.get("SMASH_CL_PUSH_MAX_CHARS", B.PUSH_MAX_CHARS)))
        self.memory_char_budget = min(int(self.memory_char_budget), self.push_max_chars)
        self._verbs_at_ep_start: dict[str, int] = {}
        self._delivered: set[str] = set()
        self._block_log: list[dict] = []
        self._outcome_log: list[dict] = []
        self._episodes_closed = 0
        self._mem_calls_turn = 0
        self._mem_calls_ep = 0
        self._mem_episodes_with_calls = 0
        self.memory_tool_calls_per_turn = 0 if self.stateless else int(os.environ.get("SMASH_CL_MEMORY_TOOL_CALLS", "3"))
        self.barrier_timeout_s = float(os.environ.get("SMASH_CL_BARRIER_S", "120"))

    def _system_message(self):
        msg = orig_system_message(self)
        if self.memory_tool_calls_per_turn > 0:
            msg = dict(msg)
            msg["content"] += "\n\n" + B.TOOLS_HELP.format(max_calls=self.memory_tool_calls_per_turn)
        return msg

    def _build_memory_block(self, query):
        bar = smash_cl.reflection_barrier(self._reflect_futures, self.barrier_timeout_s)  # F3
        prompt = query.prompt or ""
        with self._reflect_lock:
            bar.update(episodes_closed=self._episodes_closed, episodes_reflected=self._episodes_reflected,
                       instance_index=query.instance_index)
            self._bg = B.background_keys(self._ep_keys.values())
            self._ctx_keys = B.entity_keys(prompt)
            fr = self.beliefs.frontier(self._ctx_keys, self._bg, record_episode=self._episode_id,
                                       ctx_pin="sha256:" + smash_cl.sha256_text(prompt))
        with self._reflect_lock:
            block, ids = B.render_index_block(self.store, self.beliefs, query=prompt,
                                              max_chars=self.memory_char_budget, exclude_episode=self._episode_id,
                                              now_episode=self._episodes_closed)
        self._delivered |= set(ids)
        self._verbs_at_ep_start = dict(self.memtools.verbs)
        self._block_log.append({"instance_index": query.instance_index, "episode_id": self._episode_id,
                                "block_ids": ids, "block_len": len(block), "returned": fr["returned"],
                                "push_max_chars": self.memory_char_budget,
                                "barrier": bar, "block_sha256": smash_cl.sha256_text(block)})
        return block

    def _reflect_async(self, episode_id):
        if episode_id is None:
            return
        transcript = self.store.episode_transcript_text(episode_id)
        with self._reflect_lock:
            self._ep_keys[episode_id] = B.entity_keys(transcript)
        if not self.reflect_enabled or not transcript.strip():
            return
        if len(transcript) > 24000:
            transcript = transcript[:12000] + "\n…[middle turns truncated for consolidation]…\n" + transcript[-12000:]
        with self._reflect_lock:
            bg = B.background_keys(self._ep_keys.values())
            view = self.beliefs.reflector_view(self._ep_keys[episode_id], bg, transcript[:4000],
                                               now_episode=episode_id, budget_chars=6000)  # F2
        user = (f"CURRENT BELIEFS (ranked; one JSON object per line; ids are B-numbers):\n{view}\n\n"
                f"EPISODE {episode_id} TRANSCRIPT:\n{transcript}")

        def _run():
            module.guard.set_call_tag(kind="reflector", episode=episode_id)
            msgs = [{"role": "system", "content": smash_cl.REFLECTOR_PROMPT}, {"role": "user", "content": user}]
            try:
                resp = module.litellm.completion(model=self.reflect_model, messages=msgs)
                payload = smash_cl.extract_json_object(resp.choices[0].message.content or "")
                with self._reflect_lock:
                    if payload:
                        stats = B.apply_reflector_output_b(self.beliefs, payload, episode_id, self.store,
                                                           ctx_keys=self._ep_keys.get(episode_id, ()))
                        module.logger.info("reflector-B ep%s: %s", episode_id, stats)
                    self._episodes_reflected += 1  # counts completed reflections (F3 gate)
            except Exception as exc:  # reflection must never crash a rollout
                module.logger.warning("reflector-B ep%s failed: %s", episode_id, exc)
                with self._reflect_lock:
                    self._episodes_reflected += 1

        t = threading.Thread(target=_run, daemon=True, name=f"reflect-ep{episode_id}")
        t.start()
        self._reflect_futures.append(t)

    def cwso(model, messages, response_schema):
        sysm = getattr(_tl, "system", None)
        if sysm is None or sysm.memory_tool_calls_per_turn <= 0:
            return orig_cwso(model=model, messages=messages, response_schema=response_schema)
        ep, turn = sysm._episode_id, sysm._episode_turn
        k = [0]

        def log(call, out):
            k[0] += 1
            sysm.store.append_turn(ep, turn, f"memory_query#{k[0]}", call)
            sysm.store.append_turn(ep, turn, f"memory_result#{k[0]}", out)

        result, n, extra, added = B.run_with_memory_tools(
            lambda msgs: orig_cwso(model=model, messages=msgs, response_schema=response_schema),
            messages, sysm.memtools, sysm.memory_tool_calls_per_turn, log)
        for r in extra:
            try:
                sysm.record_usage_event(r[1])
            except Exception:
                pass
        sysm.messages.extend(added)
        sysm._mem_calls_turn = n
        sysm._mem_calls_ep += n
        return result

    def respond(self, query):
        _tl.system = self
        self._mem_calls_turn = 0
        try:
            resp = orig_respond(self, query)
        finally:
            _tl.system = None
        md = resp.metadata
        md["memory_tool_calls"] = self._mem_calls_turn
        md["beliefs"] = len(self.beliefs.beliefs)
        if md.get("memory_block_len") and self._block_log:
            last = self._block_log[-1]
            md["memory_block_ids"] = last["block_ids"]
            md["memory_returned"] = last["returned"]
            md["barrier"] = last["barrier"]
        return resp

    def observe(self, observation, next_query=None):
        complete = module.observation_marks_instance_complete(observation)
        ep = self._episode_id
        orig_observe(self, observation, next_query)  # closes the episode and starts the reflector
        if not (complete and ep is not None):
            return
        trace = self.store.read_episode_trace(ep)
        fb = [r for r in trace if r["role"] == "feedback"]
        pin = "sha256:" + (fb[-1]["sha256"] if fb else smash_cl.sha256_text(""))
        pol, basis = B.outcome_polarity(observation.metadata, observation.content or "")
        acts = " ".join(r["content"] for r in trace if r["role"] == "action")
        with self._reflect_lock:
            cited = set(re.findall(r"\bB\d+\b", acts)) & set(self.beliefs.beliefs)
            evs = B.bind_outcome(self.beliefs, self._delivered | self.memtools.delivered, cited, pol, basis,
                                 ep, pin, self._ctx_keys, self._bg)
        verbs = {k: v - self._verbs_at_ep_start.get(k, 0) for k, v in self.memtools.verbs.items()
                 if v - self._verbs_at_ep_start.get(k, 0) > 0}
        self._verbs_at_ep_start = dict(self.memtools.verbs)
        self._outcome_log.append({"episode_id": ep, "polarity": pol, "basis": basis, "pin": pin,
                                  "logged": [e["belief_id"] for e in evs], "cited": sorted(cited),
                                  "delivered_notes": sorted(i for i in self._delivered if i.startswith("N")),
                                  "memory_tool_calls": self._mem_calls_ep, "memory_verbs": verbs})
        self._mem_episodes_with_calls += self._mem_calls_ep > 0
        self._episodes_closed += 1
        self._delivered = set()
        self.memtools.delivered = set()
        self._mem_calls_ep = 0

    def get_run_artifacts(self):
        art = orig_artifacts(self)
        with self._reflect_lock:
            art["belief_layer"] = self.beliefs.to_dict()
        art["block_log"] = list(self._block_log)
        art["outcome_log"] = list(self._outcome_log)
        art["memory_episodes_with_calls"] = self._mem_episodes_with_calls
        art["memory_verbs_total"] = dict(self.memtools.verbs)
        art["notes"] = self.store.read_notes()
        art["push_max_chars"] = self.memory_char_budget
        art["episodes_closed"] = self._episodes_closed
        art["artifact_type"] = "smash_cl_b_r10_minimal"
        return art

    module.completion_with_structured_output = functools.wraps(orig_cwso)(cwso)
    for name, fn in [("__init__", __init__), ("_system_message", _system_message),
                     ("_build_memory_block", _build_memory_block), ("_reflect_async", _reflect_async),
                     ("respond", respond), ("observe", observe), ("get_run_artifacts", get_run_artifacts)]:
        # keep name/doc/signature: the CLI derives --system.* flags from inspect.signature(__init__)
        setattr(cls, name, functools.wraps(getattr(cls, name))(fn))
    cls._smash_b_patched = True


def install_import_hook() -> bool:
    # R12b: SMASH_CL_MODE=last_ep replaces the whole B/pull/reflector patch with the verbatim
    # last-episode push (smash_cl_last_ep.py); the two patches are mutually exclusive.
    import smash_cl_last_ep
    if smash_cl_last_ep.enabled():
        clbench_leakfree.register_patch(SYSTEM_MODULE, lambda m: smash_cl_last_ep.patch_system_class(m.SmashCLSystem, m))
        return True
    if not enabled():
        return False
    clbench_leakfree.register_patch(SYSTEM_MODULE, lambda m: patch_system_class(m.SmashCLSystem, m))
    return True
