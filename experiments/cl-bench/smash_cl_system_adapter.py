"""Tracked SMASH-CL Discriminative System Adapter (`smash_cl_system_adapter.py`).

Provides the canonical `SmashCLDiscSystem` implementation (including immutable
`icl_control` parity mode and per-episode feedback-verified consolidation) plus
lightweight standalone benchmark interface bindings so tests and tooling run
cleanly in a fresh git checkout even when `runs/cl-bench-disc/upstream` is absent.
When `src.interface` / `src.systems.utils` from upstream CL-bench are on `sys.path`,
this module binds directly to the upstream classes and registry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import json
import logging
import os
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Any, Callable, ClassVar, Optional

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    import litellm
except ModuleNotFoundError:  # pragma: no cover
    litellm = None  # type: ignore[assignment]

import smash_cl as base  # noqa: E402
import smash_cl_disc as disc  # noqa: E402
import smash_cl_guard as guard  # noqa: E402

guard.install()

logger = logging.getLogger(__name__)

try:
    from src.errors import ProviderRefusalError
    from src.interface import (
        ContinualLearningSystem,
        Observation,
        Query,
        Response,
        observation_marks_instance_complete,
    )
    from src.registry import register_system
    from src.systems.utils import (
        TokenBudgetTracker,
        completion_with_structured_output,
        count_tokens,
        resolve_context_token_limit,
    )
    from src.usage import UsageEvent

    BOUND_TO_UPSTREAM_SRC = True
except ModuleNotFoundError:
    BOUND_TO_UPSTREAM_SRC = False

    class ProviderRefusalError(RuntimeError):
        """Fallback provider refusal exception when upstream `src.errors` is absent."""

        def __init__(
            self,
            *,
            kind: str = "content_policy",
            message: str = "",
            provider: str | None = None,
            model: str | None = None,
            instance_id: str | None = None,
            instance_index: int | None = None,
        ) -> None:
            super().__init__(message)
            self.kind = kind
            self.provider = provider
            self.model = model
            self.instance_id = instance_id
            self.instance_index = instance_index

    @dataclass
    class UsageEvent:
        """Fallback billable usage record matching `src.usage.UsageEvent`."""

        call_type: str
        model: str
        provider: Optional[str] = None
        input_tokens: Optional[int] = None
        output_tokens: Optional[int] = None
        total_tokens: Optional[int] = None
        reasoning_tokens: Optional[int] = None
        cached_input_tokens: Optional[int] = None
        cache_creation_input_tokens: Optional[int] = None
        cost_usd: Optional[float] = None
        pricing_source: Optional[str] = None
        pricing_error: Optional[str] = None
        response_id: Optional[str] = None
        raw_usage: Optional[dict[str, Any]] = None
        metadata: Optional[dict[str, Any]] = None

        def to_dict(self) -> dict[str, Any]:
            payload = asdict(self)
            if self.cost_usd is not None:
                payload["cost_usd"] = round(float(self.cost_usd), 10)
            return payload

    @dataclass
    class Observation:
        content: str
        instance_complete: bool = True
        metadata: Optional[dict[str, Any]] = None

    @dataclass
    class Query:
        prompt: str
        response_schema: Any
        feedback: Optional[Observation] = None
        instance_id: Optional[str] = None
        instance_index: Optional[int] = None
        metadata: Optional[dict[str, Any]] = None

    @dataclass
    class Response:
        action: Any
        metadata: Optional[dict[str, Any]] = None

    def observation_marks_instance_complete(observation: Observation) -> bool:
        metadata = observation.metadata or {}
        if "instance_complete" in metadata and observation.instance_complete is True:
            return bool(metadata["instance_complete"])
        return bool(observation.instance_complete)

    class ContinualLearningSystem(ABC):
        supports_baseline: bool = True
        parallel_safe: ClassVar[bool] = True

        @abstractmethod
        def respond(self, query: Query) -> Response:
            pass

        def get_run_artifacts(self) -> Optional[dict[str, Any]]:
            return None

        def observe(self, observation: Observation, next_query: Optional[Query] = None) -> None:
            return None

        def record_usage_event(self, event: UsageEvent) -> None:
            if not hasattr(self, "_usage_events"):
                self._usage_events: list[UsageEvent] = []
            self._usage_events.append(event)

        def consume_usage_events(self) -> list[UsageEvent]:
            if not hasattr(self, "_usage_events"):
                self._usage_events = []
            events = list(self._usage_events)
            self._usage_events.clear()
            return events

        @abstractmethod
        def reset(self) -> None:
            pass

        @property
        @abstractmethod
        def name(self) -> str:
            pass

    _LOCAL_REGISTRY: dict[str, type] = {}

    def register_system(sys_name: str) -> Callable[[type], type]:
        def _dec(cls: type) -> type:
            _LOCAL_REGISTRY[sys_name] = cls
            return cls

        return _dec

    def count_tokens(model: str, text: str) -> int:
        if litellm is not None:
            try:
                return len(litellm.encode(model=model, text=text))
            except Exception:
                pass
        return len(text) // 4

    def resolve_context_token_limit(
        model: str,
        configured_max_tokens: int | None,
        *,
        buffer_tokens: int = 1024,
    ) -> int:
        if configured_max_tokens is not None:
            return int(configured_max_tokens)
        if litellm is not None:
            try:
                info = litellm.get_model_info(model)
                max_in = info.get("max_input_tokens")
                if max_in:
                    return max(1, int(max_in) - max(0, buffer_tokens))
            except Exception:
                pass
        return max(1, 128_000 - max(0, buffer_tokens))

    def _message_signature(messages: list[dict[str, Any]]) -> str:
        return json.dumps(
            messages,
            sort_keys=True,
            ensure_ascii=True,
            default=str,
            separators=(",", ":"),
        )

    class TokenBudgetTracker:
        def __init__(self) -> None:
            self.reset()

        def reset(self) -> None:
            self._scale: float = 1.0
            self._exact_signature: str | None = None
            self._exact_tokens: int | None = None

        def count(self, messages: list[dict[str, Any]], estimate_fn: Callable[[list[dict[str, Any]]], int]) -> int:
            if not messages:
                return 0
            sig = _message_signature(messages)
            if self._exact_signature == sig and self._exact_tokens is not None:
                return self._exact_tokens
            est = max(0, int(estimate_fn(messages)))
            if est == 0:
                return 0
            return max(1, int(round(est * self._scale)))

        def note_usage(
            self,
            *,
            messages: list[dict[str, Any]],
            input_tokens: Any,
            estimate_fn: Callable[[list[dict[str, Any]]], int],
        ) -> None:
            if not messages:
                return
            try:
                resolved = int(input_tokens)
            except (TypeError, ValueError):
                return
            if resolved < 0:
                return
            self._exact_signature = _message_signature(messages)
            self._exact_tokens = resolved
            est = max(0, int(estimate_fn(messages)))
            if est > 0:
                self._scale = max(0.01, resolved / est)

    def completion_with_structured_output(
        model: str,
        messages: list[dict[str, Any]],
        response_schema: Any,
    ) -> tuple[Any, UsageEvent]:
        if litellm is None:
            raise RuntimeError("litellm is required for live structured completion calls")
        resp = litellm.completion(model=model, messages=messages)
        content = resp["choices"][0]["message"]["content"] if isinstance(resp, dict) else resp.choices[0].message.content
        data = json.loads(content)
        parsed = response_schema.model_validate(data) if hasattr(response_schema, "model_validate") else response_schema(**data)
        usage = (resp.get("usage") if isinstance(resp, dict) else getattr(resp, "usage", None)) or {}
        in_tok = usage.get("prompt_tokens") if isinstance(usage, dict) else getattr(usage, "prompt_tokens", 0)
        out_tok = usage.get("completion_tokens") if isinstance(usage, dict) else getattr(usage, "completion_tokens", 0)
        return parsed, UsageEvent(call_type="chat", model=model, input_tokens=in_tok, output_tokens=out_tok)


_DEFAULT_COMPLETION_FN = completion_with_structured_output


def _resolve_active_completion_fn(owner_module_name: str, extra_module_names: tuple[str, ...] = ()) -> Callable[..., Any]:
    for mname in (owner_module_name, *extra_module_names, __name__):
        mod = sys.modules.get(mname)
        if mod is not None:
            fn = getattr(mod, "completion_with_structured_output", None)
            if fn is not None and fn is not _DEFAULT_COMPLETION_FN:
                return fn
    return completion_with_structured_output


class ICLParityReferenceSystem(ContinualLearningSystem):
    """Exact chat-completion parity reference matching upstream `ICLSystem`."""

    def __init__(
        self,
        model: str = "gpt-5",
        max_tokens: int | None = None,
        system_prompt: str = "",
        name: str = "icl_baseline",
        reserve_tokens: int = 500,
        provider_mode: str = "litellm_chat",
        **_unused_kwargs: Any,
    ):
        self._name = name
        self.model = model
        self.max_tokens = resolve_context_token_limit(model, max_tokens)
        self.reserve_tokens = reserve_tokens
        self.system_prompt = system_prompt
        self.provider_mode = provider_mode
        self.messages: list[dict[str, Any]] = []
        self._token_budget = TokenBudgetTracker()
        self.truncation_count: int = 0
        self.has_truncated_flag: bool = False
        self.interaction_count: int = 0
        self._host_module_name: str = __name__

    def respond(self, query: Query) -> Response:
        query_content = query.prompt if query.prompt else "(no content)"
        self.interaction_count += 1
        self._add_message("user", query_content)

        schema_tokens = (
            count_tokens(self.model, json.dumps(query.response_schema.model_json_schema()))
            if query.response_schema is not None
            else 0
        )
        sys_msgs = self._system_messages()
        self._truncate_context(prefix_messages=sys_msgs, extra_tokens=schema_tokens)
        llm_messages = [*sys_msgs, *self.messages]

        comp_fn = _resolve_active_completion_fn(self._host_module_name)
        try:
            action, usage_event = comp_fn(
                model=self.model,
                messages=llm_messages,
                response_schema=query.response_schema,
            )
        except ProviderRefusalError:
            raise
        except Exception as exc:
            raise RuntimeError(f"LLM call failed: {exc}") from exc

        self._note_prompt_token_usage(usage_event.input_tokens)
        self.record_usage_event(usage_event)
        assistant_record = action.model_dump_json()
        self._add_message("assistant", assistant_record)

        return Response(
            action=action,
            metadata={
                "interaction_count": self.interaction_count,
                "system_type": "icl",
                "model": self.model,
                "context_tokens": self._count_message_tokens(self.messages),
                "has_truncated": self.has_truncated_flag,
                "truncation_count": self.truncation_count,
            },
        )

    def observe(self, observation: Observation, next_query: Query | None = None) -> None:
        content = (observation.content or "").strip()
        if not content:
            return
        self._add_message("user", f"FEEDBACK: {content}")

    def reset(self) -> None:
        self.messages = []
        self._token_budget.reset()
        self.truncation_count = 0
        self.has_truncated_flag = False
        self.interaction_count = 0

    @property
    def name(self) -> str:
        return self._name

    def _is_anthropic_model(self) -> bool:
        lower = self.model.lower()
        return "anthropic/" in lower or "claude" in lower

    def _system_messages(self) -> list[dict[str, Any]]:
        if not self.system_prompt:
            return []
        if self._is_anthropic_model():
            return [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": self.system_prompt,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            ]
        return [{"role": "system", "content": self.system_prompt}]

    def _estimate_message_tokens(self, messages: list[dict[str, Any]]) -> int:
        if not messages:
            return 0
        if litellm is not None:
            try:
                return litellm.token_counter(model=self.model, messages=messages)
            except Exception:
                pass
        total = 0
        for m in messages:
            total += 4 + count_tokens(self.model, str(m["role"])) + count_tokens(self.model, str(m["content"]))
        return total + 2

    def _count_message_tokens(self, messages: list[dict[str, Any]]) -> int:
        return self._token_budget.count(messages, self._estimate_message_tokens)

    def _note_prompt_token_usage(self, input_tokens: int | None) -> None:
        self._token_budget.note_usage(
            messages=self.messages,
            input_tokens=input_tokens,
            estimate_fn=self._estimate_message_tokens,
        )

    def _add_message(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        self._truncate_context()

    def _truncate_context(
        self,
        *,
        prefix_messages: list[dict[str, Any]] | None = None,
        extra_tokens: int = 0,
    ) -> None:
        available = self.max_tokens - self.reserve_tokens
        while self.messages:
            current_tokens = self._count_message_tokens([*(prefix_messages or []), *self.messages]) + max(0, extra_tokens)
            if current_tokens <= available:
                break
            self.messages.pop(0)
            self.truncation_count += 1
            self.has_truncated_flag = True


@register_system("smash_cl_disc")
class SmashCLDiscSystem(ContinualLearningSystem):
    """Discriminative SMASH-CL aligned with `core/knowledge/discriminative.go` (#43)."""

    supports_baseline = False

    def __init__(
        self,
        model: str = "openai/catsco/deepseek-flash",
        max_tokens: int | None = None,
        system_prompt: str = "",
        name: str = "smash_cl_disc",
        reserve_tokens: int | None = None,
        d_char_budget: int = 5000,
        m0_char_budget: int = 32000,
        reflect: bool = True,
        reflect_model: str = "",
        barrier_timeout_s: float = 45.0,
        stateless: bool = False,
        truncation_policy: str | None = None,
        icl_control: bool = False,
        policy_mode: str = "",
    ):
        if truncation_policy is not None and truncation_policy not in (
            "auto",
            "interaction_group_atomic",
            "icl_fifo",
            "icl_control",
        ):
            raise ValueError(f"Unsupported truncation_policy: {truncation_policy!r}")
        self.icl_control = bool(
            icl_control
            or policy_mode == "icl_control"
            or truncation_policy == "icl_control"
            or os.environ.get("SMASH_CL_ICL_CONTROL") == "1"
        )
        self._name = name
        if self.icl_control and "/" in model:
            self.model = model
        else:
            self.model = model if "/" in model else f"openai/{model}"
        self.max_tokens = resolve_context_token_limit(self.model, max_tokens)
        self._explicit_reserve_tokens = reserve_tokens is not None
        self.reserve_tokens = (500 if self.icl_control else 2000) if reserve_tokens is None else int(reserve_tokens)
        self.user_system_prompt = system_prompt
        self.truncation_policy = "icl_fifo" if self.icl_control else (truncation_policy or "auto")
        self.d_char_budget = int(os.environ.get("SMASH_CL_D_MAX_CHARS", d_char_budget))
        self.m0_char_budget = int(os.environ.get("SMASH_CL_M0_MAX_CHARS", m0_char_budget))
        self.stateless = stateless or os.environ.get("SMASH_CL_STATELESS") == "1"
        self.reflect_enabled = bool(reflect and not self.stateless and not self.icl_control)
        self.reflect_model = reflect_model or self.model
        self.barrier_timeout_s = float(os.environ.get("SMASH_CL_BARRIER_S", barrier_timeout_s))
        self._host_module_name: str = "src.systems.smash_cl_disc.system"

        self._storage_dir = tempfile.mkdtemp(prefix="smash_cl_disc_")
        self.store = disc.EpisodeStoreDisc(Path(self._storage_dir) / "episodes.db")
        self.graph = disc.DiscriminativeHypergraph()

        self.messages: list[dict[str, Any]] = []
        self._token_budget = TokenBudgetTracker()
        self.truncation_count = 0
        self.has_truncated_flag = False
        self.interaction_count = 0
        self._episode_id: int | None = None
        self._episode_turn = 0
        self._last_action_text = ""
        self._episode_actions: list[str] = []
        self._episode_delivered_d_ids: list[str] = []
        self._episodes_closed = 0
        self._episodes_reflected = 0
        self._supervised_episodes = 0
        self._has_changepoint = False
        self._current_route = "raw_m0_passthrough"
        self._reflect_threads: list[threading.Thread] = []
        self._pending_reflect_eps: list[int] = []
        self._reflect_lock = threading.Lock()
        self._needs_memory_refresh = True
        self._block_log: list[dict[str, Any]] = []

    def _get_completion_fn(self) -> Callable[..., Any]:
        return _resolve_active_completion_fn(
            self._host_module_name,
            ("src.systems.smash_cl_disc.system", __name__),
        )

    def _ensure_episode(self, query: Query) -> None:
        if self._episode_id is None:
            self._episode_id = self.store.open_episode(query.instance_id, query.instance_index)
            self._episode_turn = 0
            self._last_action_text = ""
            self._episode_actions = []
            self._episode_delivered_d_ids = []

    def _build_memory_block(self, query: Query) -> str:
        alive = [t for t in self._reflect_threads if t.is_alive()]
        self._reflect_threads = alive
        barrier_info = base.reflection_barrier(alive, timeout_s=self.barrier_timeout_s)

        if self._episodes_closed == 0 and not self.graph.nodes:
            return ""

        prompt = query.prompt or ""
        with self._reflect_lock:
            block, meta = disc.assemble_discriminative_context(
                store=self.store,
                graph=self.graph,
                query_prompt=prompt,
                exclude_episode=self._episode_id,
                now_episode=self._episodes_closed,
                d_max_chars=self.d_char_budget,
                m0_max_chars=self.m0_char_budget,
            )
        self._episode_delivered_d_ids = list(meta.get("d_node_ids") or [])
        meta["episode_id"] = self._episode_id
        meta["instance_index"] = query.instance_index
        meta["barrier"] = barrier_info
        self._block_log.append(meta)
        return block

    def _reflect_single_episode_sync(self, eid: int, extra_ctx_keys: frozenset[str]) -> None:
        out_cls = self.store.classify_episode_outcome(eid)
        tr = self.store.episode_compact_transcript(eid, max_chars=9000)
        if not tr.strip():
            return
        ep_ctx_keys = base.entity_keys(tr) | set(extra_ctx_keys)
        contrast_pair = disc.build_contrastive_pair_digest(self.store, eid)

        with self._reflect_lock:
            closure = self.graph.compute_closure(ctx_keys=frozenset(ep_ctx_keys))
            act_sorted = sorted(
                closure["active_records"],
                key=lambda r: (
                    1.0 if r["scope_match"] > 0 else 0.0,
                    base._lexical_relevance(
                        f"{r['node'].slot_key} {r['node'].proposition} {r['node'].regime}",
                        tr[:2000],
                    ),
                    r["node"].source_ep,
                ),
                reverse=True,
            )
            fal_sorted = sorted(
                closure["falsified_records"],
                key=lambda r: r["node"].source_ep,
                reverse=True,
            )
            frontier_snapshot = {
                "draft_active": [
                    {
                        "id": r["node"].node_id,
                        "slot": r["node"].slot_key,
                        "role": r["node"].role,
                        "prop": r["node"].proposition,
                        "regime": r["node"].regime,
                        "cond": r["node"].conditions,
                        "omit": r["node"].omissions,
                    }
                    for r in act_sorted[:35]
                ],
                "falsified": [
                    {
                        "id": r["node"].node_id,
                        "slot": r["node"].slot_key,
                        "prop": r["node"].proposition,
                    }
                    for r in fal_sorted[:15]
                ],
            }

        graph_json = json.dumps(frontier_snapshot, separators=(",", ":"), ensure_ascii=False)[:7500]
        contrast_txt = (
            f"\n\nE-LAYER CONTRASTIVE TRAJECTORY DIFF (succeeded vs. failed):\n"
            f"{json.dumps(contrast_pair, ensure_ascii=False, separators=(',', ':'))}"
            if contrast_pair
            else ""
        )
        user_msg = (
            f"CURRENT DISCRIMINATIVE FRONTIER D:\n{graph_json}"
            f"{contrast_txt}\n\n"
            f"EPISODE {eid} (outcome={out_cls}) TRANSCRIPT & OUTCOME:\n{tr}"
        )

        guard.set_call_tag(kind="reflector", episode=eid)
        messages = [
            {"role": "system", "content": disc.DISCRIMINATIVE_REFLECTOR_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        comp_fn = self._get_completion_fn()
        parsed, _ = comp_fn(
            model=self.reflect_model,
            messages=messages,
            response_schema=disc.DiscHGUpdate,
        )
        payload = parsed.model_dump()
        with self._reflect_lock:
            stats = disc.apply_discriminative_consolidation(
                self.graph,
                payload,
                episode_id=eid,
                store=self.store,
                ctx_keys=ep_ctx_keys,
                contrast_pair=contrast_pair,
            )
            self._episodes_reflected += 1
        logger.info("discriminative reflector ep%s: %s", eid, stats)

    def _reflect_batch_async(self, episode_ids: list[int], ctx_keys: frozenset[str]) -> None:
        if not self.reflect_enabled or not episode_ids:
            return
        ordered_eps = [int(e) for e in episode_ids]

        def _run() -> None:
            for eid in ordered_eps:
                try:
                    self._reflect_single_episode_sync(eid, ctx_keys)
                except Exception as exc:
                    logger.warning("discriminative reflector ep%s failed: %s", eid, exc)

        t = threading.Thread(target=_run, daemon=True, name=f"disc-reflect-ep{ordered_eps[-1]}")
        t.start()
        self._reflect_threads.append(t)

    def respond(self, query: Query) -> Response:
        self.interaction_count += 1
        self._ensure_episode(query)
        raw_prompt = query.prompt or "(no content)"

        if self.icl_control:
            # Immutable ICL control: independent of supervision, changepoints, or discriminative prompts.
            self._current_route = "raw_m0_passthrough"
            self.store.append_turn(
                self._episode_id,
                self._episode_turn,
                "query",
                raw_prompt,
                meta={"instance_id": query.instance_id, "instance_index": query.instance_index, "route": "icl_control"},
            )
            query_content = query.prompt if query.prompt else "(no content)"
            self._add_message("user", query_content)
            schema_tokens = (
                count_tokens(self.model, json.dumps(query.response_schema.model_json_schema()))
                if query.response_schema is not None
                else 0
            )
            sys_msgs = self._system_messages()
            self._truncate_context(prefix_messages=sys_msgs, extra_tokens=schema_tokens)
            llm_messages = [*sys_msgs, *self.messages]

            guard.set_call_tag(kind="respond", episode=self._episode_id)
            comp_fn = self._get_completion_fn()
            try:
                action, usage_event = comp_fn(
                    model=self.model,
                    messages=llm_messages,
                    response_schema=query.response_schema,
                )
            except ProviderRefusalError:
                raise
            except Exception as exc:
                raise RuntimeError(f"LLM call failed: {exc}") from exc

            self._note_prompt_token_usage(usage_event.input_tokens)
            self.record_usage_event(usage_event)

            assistant_record = action.model_dump_json()
            self._last_action_text = assistant_record
            self._episode_actions.append(assistant_record)
            self._add_message("assistant", assistant_record)
            self.store.append_turn(self._episode_id, self._episode_turn, "action", assistant_record)
            return Response(
                action=action,
                metadata={
                    "interaction_count": self.interaction_count,
                    "system_type": "smash_cl_disc",
                    "policy_mode": "icl_control",
                    "model": self.model,
                    "episode_id": self._episode_id,
                    "context_tokens": self._count_message_tokens(self.messages),
                    "has_truncated": self.has_truncated_flag,
                    "truncation_count": self.truncation_count,
                },
            )

        if self._episodes_closed > 0 and disc.detect_changepoint_notice(raw_prompt):
            with self._reflect_lock:
                self.graph.note_changepoint(at_episode=self._episodes_closed + 1, reason="prompt_drift_notice")
            self._has_changepoint = True

        schema_tokens = (
            count_tokens(self.model, json.dumps(query.response_schema.model_json_schema()))
            if query.response_schema is not None
            else 0
        )
        pre_sys_msgs = self._system_messages()
        pre_sys_toks = self._count_message_tokens(pre_sys_msgs) if pre_sys_msgs else 0
        est_tokens = (
            self._count_message_tokens(self.messages)
            + count_tokens(self.model, raw_prompt)
            + pre_sys_toks
            + schema_tokens
        )
        route_dec = disc.select_context_route(
            cumulative_tokens=est_tokens,
            window_token_limit=self.max_tokens,
            reserve_tokens=self._effective_reserve_tokens(self._current_route),
            supervised_episodes=self._supervised_episodes,
            has_changepoint=self._has_changepoint,
        )
        next_route = route_dec["route"]
        if next_route == "bounded_discriminative" and self._supervised_episodes == 0 and not self._has_changepoint:
            next_route = "raw_m0_passthrough"
        if (
            self._episode_turn == 0
            and self._current_route == "raw_m0_passthrough"
            and next_route == "bounded_discriminative"
        ):
            self.messages = []
            self._needs_memory_refresh = True
        self._current_route = next_route

        self.store.append_turn(
            self._episode_id,
            self._episode_turn,
            "query",
            raw_prompt,
            meta={"instance_id": query.instance_id, "instance_index": query.instance_index, "route": self._current_route},
        )

        parts: list[str] = []
        memory_block_len = 0
        injected_memory_block = ""
        if self._current_route == "bounded_discriminative" and self._needs_memory_refresh:
            try:
                block = self._build_memory_block(query)
                if block:
                    parts.append(block)
                    injected_memory_block = block
                    memory_block_len = len(block.encode("utf-8"))
                self._needs_memory_refresh = False
            except Exception as exc:
                logger.warning("memory block build failed: %s", exc)
        elif self._current_route == "raw_m0_passthrough" and self._episode_turn == 0 and self._episodes_closed > 0:
            self._block_log.append(
                {
                    "episode_id": self._episode_id,
                    "instance_index": query.instance_index,
                    "route": "raw_m0_passthrough",
                    "d_len": 0,
                    "m0_len": est_tokens * 4,
                    "total_len": est_tokens * 4,
                }
            )
            self._needs_memory_refresh = False
        prompt_body = query.prompt if query.prompt else "(no content)"
        parts.append(prompt_body)
        query_content = "\n\n".join(parts)

        sys_msgs = self._system_messages()
        if self._effective_truncation_policy() == "icl_fifo":
            self._add_message("user", query_content)
            self._truncate_context(prefix_messages=sys_msgs, extra_tokens=schema_tokens)
        else:
            self.messages.append({"role": "user", "content": query_content})
            try:
                self._truncate_context(prefix_messages=sys_msgs, extra_tokens=schema_tokens)
            except disc.ContextBudgetOverflowError:
                if injected_memory_block:
                    # Strip optional memory block and re-test whether the required query alone fits
                    self.messages[-1] = {"role": "user", "content": prompt_body}
                    self.truncation_count += 1
                    self.has_truncated_flag = True
                    try:
                        self._truncate_context(prefix_messages=sys_msgs, extra_tokens=schema_tokens)
                    except disc.ContextBudgetOverflowError:
                        self.messages.pop()
                        raise
                else:
                    self.messages.pop()
                    raise

        llm_messages = [*sys_msgs, *self.messages]
        if injected_memory_block and not any(
            injected_memory_block in (m.get("content") or "")
            for m in llm_messages
            if isinstance(m.get("content"), str)
        ):
            self._episode_delivered_d_ids = []
            memory_block_len = 0
            if self._block_log and self._block_log[-1].get("episode_id") == self._episode_id:
                self._block_log[-1]["d_node_ids"] = []

        guard.set_call_tag(kind="respond", episode=self._episode_id)
        comp_fn = self._get_completion_fn()
        try:
            action, usage_event = comp_fn(
                model=self.model,
                messages=llm_messages,
                response_schema=query.response_schema,
            )
        except ProviderRefusalError:
            raise
        except disc.ContextBudgetOverflowError:
            raise
        except Exception as exc:
            raise RuntimeError(f"LLM call failed: {exc}") from exc

        self._note_prompt_token_usage(usage_event.input_tokens)
        self.record_usage_event(usage_event)

        assistant_record = action.model_dump_json()
        self._last_action_text = assistant_record
        self._episode_actions.append(assistant_record)
        self._add_message("assistant", assistant_record)
        self.store.append_turn(self._episode_id, self._episode_turn, "action", assistant_record)

        return Response(
            action=action,
            metadata={
                "interaction_count": self.interaction_count,
                "system_type": "smash_cl_disc",
                "model": self.model,
                "episode_id": self._episode_id,
                "hypergraph_nodes": len(self.graph.nodes),
                "hypergraph_edges": len(self.graph.edges),
                "episodes_reflected": self._episodes_reflected,
                "memory_block_len": memory_block_len,
            },
        )

    def observe(self, observation: Observation, next_query: Query | None = None) -> None:
        instance_complete = observation_marks_instance_complete(observation)
        content = (observation.content or "").strip()
        signal_class = ""
        if self._episode_id is not None:
            meta = dict(observation.metadata or {})
            meta["instance_complete"] = instance_complete
            self.store.append_turn(
                self._episode_id,
                self._episode_turn,
                "feedback",
                content or "(empty feedback)",
                meta=meta,
            )
            signal_class = self.store.record_exec_edge(
                self._episode_id,
                self._episode_turn,
                content,
                instance_complete,
            )

        if self.icl_control:
            if content:
                self._add_message("user", f"FEEDBACK: {content}")
            self._episode_turn += 1
            if instance_complete and self._episode_id is not None:
                outcome = {}
                if observation.metadata:
                    outcome = {
                        k: v
                        for k, v in observation.metadata.items()
                        if isinstance(v, (str, int, float, bool))
                    }
                if not outcome:
                    outcome = {"summary": content[:220] if content else "completed"}
                self.store.close_episode(self._episode_id, outcome)
                self._episodes_closed += 1
                self._episode_id = None
                self._episode_turn = 0
                self._last_action_text = ""
                self._episode_actions = []
                self._episode_delivered_d_ids = []
            return

        if not instance_complete and content:
            msg = f"FEEDBACK: {content}"
            if self._current_route != "raw_m0_passthrough" and (
                self._supervised_episodes > 0 or self._has_changepoint
            ):
                with self._reflect_lock:
                    hint = disc.lookup_watchdog_hint_disc(
                        store=self.store,
                        graph=self.graph,
                        feedback_content=content,
                        last_action=self._last_action_text,
                        exclude_episode=self._episode_id,
                        signal_class=signal_class,
                        now_episode=self._episodes_closed + 1,
                    )
                if hint:
                    msg += f"\n\n{hint}"
            self._add_message("user", msg)

        self._episode_turn += 1

        if instance_complete and self._episode_id is not None:
            outcome = {}
            if observation.metadata:
                outcome = {
                    k: v
                    for k, v in observation.metadata.items()
                    if isinstance(v, (str, int, float, bool))
                }
            if not outcome:
                outcome = {"summary": content[:220] if content else "completed"}
            self.store.close_episode(self._episode_id, outcome)
            ep_outcome = self.store.classify_episode_outcome(self._episode_id)
            if self.store.has_evaluative_outcome(self._episode_id):
                self._supervised_episodes += 1

            with self._reflect_lock:
                self.graph.record_episode_feedback(
                    delivered_ids=self._episode_delivered_d_ids,
                    action_text="\n".join(self._episode_actions),
                    outcome=ep_outcome,
                )
            self._episodes_closed += 1

            use_disc = self._supervised_episodes > 0 or self._has_changepoint
            if next_query is not None and self.reflect_enabled and use_disc:
                self._pending_reflect_eps.append(self._episode_id)
                n_steps = self._episode_turn + 1
                should_flush = (
                    n_steps >= 3
                    or ep_outcome == "failed"
                    or base._is_generic_error(content)
                    or len(self._pending_reflect_eps) >= 3
                    or self._episodes_closed == 1
                )
                if should_flush:
                    batch = list(self._pending_reflect_eps)
                    self._pending_reflect_eps.clear()
                    joined_txt = "\n".join(
                        self.store.episode_transcript_text(eid, max_chars=2500) for eid in batch
                    )
                    self._reflect_batch_async(batch, base.entity_keys(joined_txt))

            if not use_disc and content:
                self._add_message("user", f"FEEDBACK: {content}")

            self._episode_id = None
            self._episode_turn = 0
            self._last_action_text = ""
            self._episode_actions = []
            self._episode_delivered_d_ids = []
            self._needs_memory_refresh = True
            if use_disc:
                self._current_route = "bounded_discriminative"
                self.messages = []

    def reset(self) -> None:
        self.messages = []
        self._token_budget.reset()
        self.truncation_count = 0
        self.has_truncated_flag = False
        self.interaction_count = 0
        self._episode_id = None
        self._episode_turn = 0
        self._last_action_text = ""
        self._episode_actions = []
        self._episode_delivered_d_ids = []

    @property
    def name(self) -> str:
        return self._name

    def get_run_artifacts(self) -> dict[str, Any]:
        base.reflection_barrier(self._reflect_threads, timeout_s=self.barrier_timeout_s)
        with self._reflect_lock:
            graph_dump = self.graph.to_dict()
            closure = self.graph.compute_closure()
        return {
            "artifact_type": "smash_cl_hypergraph",
            "variant": "smash_cl_disc",
            "policy_mode": "icl_control" if self.icl_control else self.truncation_policy,
            "hypergraph": graph_dump,
            "closure_counts": closure["counts"],
            "visible_t_digest": closure["visible_t_digest"],
            "m0_stats": self.store.query_episode_stats(),
            "episodes_closed": self._episodes_closed,
            "episodes_reflected": self._episodes_reflected,
            "block_log": list(self._block_log),
            "model": self.model,
        }

    def _is_anthropic_model(self) -> bool:
        lower = self.model.lower()
        return "anthropic/" in lower or "claude" in lower

    def _effective_reserve_tokens(self, route: str | None = None) -> int:
        active_route = self._current_route if route is None else route
        if self.icl_control or self._explicit_reserve_tokens:
            return self.reserve_tokens
        if active_route == "raw_m0_passthrough":
            return 500
        return self.reserve_tokens

    def _effective_truncation_policy(self, route: str | None = None) -> str:
        active_route = self._current_route if route is None else route
        if self.icl_control:
            return "icl_fifo"
        if self.truncation_policy in ("icl_fifo", "interaction_group_atomic"):
            return self.truncation_policy
        return "icl_fifo" if active_route == "raw_m0_passthrough" else "interaction_group_atomic"

    def _system_messages(self) -> list[dict[str, Any]]:
        if self.icl_control or self._current_route == "raw_m0_passthrough":
            if not self.user_system_prompt:
                return []
            if self._is_anthropic_model():
                return [
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": self.user_system_prompt,
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    }
                ]
            return [{"role": "system", "content": self.user_system_prompt}]
        content = disc.DISCRIMINATIVE_SYSTEM_PROMPT
        if self.user_system_prompt:
            content = (content + "\n\n" + self.user_system_prompt).strip()
        return [{"role": "system", "content": content}] if content else []

    def _add_message(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        if self._effective_truncation_policy() == "icl_fifo":
            self._truncate_context()

    def _estimate_message_tokens(self, messages: list[dict[str, Any]]) -> int:
        if not messages:
            return 0
        if litellm is not None:
            try:
                return litellm.token_counter(model=self.model, messages=messages)
            except Exception:
                pass
        total = 0
        for m in messages:
            total += 4 + count_tokens(self.model, str(m["role"])) + count_tokens(self.model, str(m["content"]))
        return total + 2

    def _count_message_tokens(self, messages: list[dict[str, Any]]) -> int:
        return self._token_budget.count(messages, self._estimate_message_tokens)

    def _note_prompt_token_usage(self, input_tokens: Any) -> None:
        self._token_budget.note_usage(
            messages=self.messages,
            input_tokens=input_tokens,
            estimate_fn=self._estimate_message_tokens,
        )

    def _truncate_context(
        self,
        *,
        prefix_messages: list[dict[str, Any]] | None = None,
        extra_tokens: int = 0,
    ) -> None:
        available = self.max_tokens - self._effective_reserve_tokens()
        prefix = list(prefix_messages or [])
        if self._effective_truncation_policy() == "icl_fifo":
            while self.messages:
                current_tokens = self._count_message_tokens([*prefix, *self.messages]) + max(0, extra_tokens)
                if current_tokens <= available:
                    break
                self.messages.pop(0)
                self.truncation_count += 1
                self.has_truncated_flag = True
            return

        before_len = len(self.messages)
        self.messages = disc.truncate_messages_atomically(
            self.messages,
            max_budget_tokens=available - max(0, extra_tokens),
            count_fn=lambda msgs: self._count_message_tokens([*prefix, *msgs]) if msgs else 0,
        )
        dropped = max(0, before_len - len(self.messages))
        if dropped > 0:
            self.truncation_count += dropped
            self.has_truncated_flag = True


def build_standalone_upstream_bundle() -> tuple[Any, Any, Any, Any]:
    """Return `(interface_mod, usage_mod, icl_mod, disc_sys_mod)` without requiring ignored `runs/`."""
    interface_mod = types.ModuleType("smash_cl_standalone_interface")
    interface_mod.Observation = Observation  # type: ignore[attr-defined]
    interface_mod.Query = Query  # type: ignore[attr-defined]
    interface_mod.Response = Response  # type: ignore[attr-defined]
    interface_mod.ContinualLearningSystem = ContinualLearningSystem  # type: ignore[attr-defined]
    interface_mod.observation_marks_instance_complete = observation_marks_instance_complete  # type: ignore[attr-defined]

    usage_mod = types.ModuleType("smash_cl_standalone_usage")
    usage_mod.UsageEvent = UsageEvent  # type: ignore[attr-defined]

    icl_mod_name = "smash_cl_standalone_icl_system"
    icl_mod = sys.modules.get(icl_mod_name)
    if icl_mod is None:
        icl_mod = types.ModuleType(icl_mod_name)
        sys.modules[icl_mod_name] = icl_mod

    class _StandaloneICLSystem(ICLParityReferenceSystem):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self._host_module_name = icl_mod_name

    icl_mod.ICLSystem = _StandaloneICLSystem  # type: ignore[attr-defined]
    icl_mod.completion_with_structured_output = completion_with_structured_output  # type: ignore[attr-defined]
    icl_mod.count_tokens = count_tokens  # type: ignore[attr-defined]

    disc_mod_name = "smash_cl_standalone_disc_system"
    disc_sys_mod = sys.modules.get(disc_mod_name)
    if disc_sys_mod is None:
        disc_sys_mod = types.ModuleType(disc_mod_name)
        sys.modules[disc_mod_name] = disc_sys_mod

    class _StandaloneSmashCLDiscSystem(SmashCLDiscSystem):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self._host_module_name = disc_mod_name

    disc_sys_mod.SmashCLDiscSystem = _StandaloneSmashCLDiscSystem  # type: ignore[attr-defined]
    disc_sys_mod.completion_with_structured_output = completion_with_structured_output  # type: ignore[attr-defined]
    disc_sys_mod.count_tokens = count_tokens  # type: ignore[attr-defined]
    disc_sys_mod.resolve_context_token_limit = resolve_context_token_limit  # type: ignore[attr-defined]
    disc_sys_mod.TokenBudgetTracker = TokenBudgetTracker  # type: ignore[attr-defined]

    return interface_mod, usage_mod, icl_mod, disc_sys_mod
