"""OpenAI Agents SDK: a budget per run, and what each agent spent.

    from parry.integrations import openai_agents

    result = await openai_agents.run(agent, "Research this", budget=2.0, guard=guard)

One budget covers the whole run: handoffs, agents used as tools and retries. The
SDK calls models through the ``openai`` package, where parry's hooks hold each
call's cost before it is sent. To see the run itself (its spend per agent, or
what is left), open it yourself::

    with guard.run(2.0, max_calls=40) as run:
        result = await Runner.run(agent, "...", run_config=openai_agents.run_config())
    print(run.spent, run.by_agent())
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, Literal

from .. import _state
from .._guard import Parry
from ._common import agent_name, guarded_run

try:
    from agents import RunConfig, Runner
except ImportError as exc:  # pragma: no cover - exercised only without the SDK
    raise ImportError(
        "parry.integrations.openai_agents needs the OpenAI Agents SDK: pip install openai-agents"
    ) from exc

__all__ = ["run", "run_config", "run_streamed", "run_sync"]


def run_config(
    base: RunConfig | None = None, *, agent_budgets: Mapping[str, float] | None = None
) -> RunConfig:
    """``base`` (or a new ``RunConfig``) that bills each model call to the agent
    making it, inside the active ``guard.run()``. ``agent_budgets`` caps agents by
    name, in USD per run.

    It uses ``call_model_input_filter``, the SDK's one hook that runs in the
    model call's own task. A filter you set in ``base`` still runs. The SDK does
    not allow a filter next to ``run_handoff_input_guardrails``; with those set,
    ``base`` is returned as it is and spend is not split by agent.
    """
    config = copy.copy(base) if base is not None else RunConfig()
    if getattr(config, "run_handoff_input_guardrails", None):
        if agent_budgets:
            raise ValueError("agent_budgets can't be combined with run_handoff_input_guardrails")
        return config
    caps = dict(agent_budgets or {})
    inner = config.call_model_input_filter

    def label(data: Any) -> Any:
        guard = _state.context_guard.get() or _state.global_guard
        runs = guard._runs_var.get() if guard is not None else ()
        if runs:
            name = agent_name(data.agent)
            runs[-1]._enter_agent(name, caps.get(name))
        return inner(data) if inner is not None else data.model_data

    config.call_model_input_filter = label
    return config


async def run(
    agent: Any,
    input: Any,
    *,
    budget: float | None = None,
    guard: Parry | None = None,
    scope: str | None = None,
    mode: Literal["reserve", "strict"] | None = None,
    max_calls: int | None = None,
    max_seconds: float | None = None,
    agent_budgets: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> Any:
    """``Runner.run`` inside a run of ``budget`` USD. ``scope`` is the budget
    scope it is part of, such as a tenant. Other arguments go to ``Runner.run``.
    A refused call raises the parry error out of here."""
    kwargs["run_config"] = run_config(kwargs.get("run_config"), agent_budgets=agent_budgets)
    with guarded_run(
        guard, budget, scope=scope, mode=mode, max_calls=max_calls, max_seconds=max_seconds
    ):
        return await Runner.run(agent, input, **kwargs)


def run_sync(
    agent: Any,
    input: Any,
    *,
    budget: float | None = None,
    guard: Parry | None = None,
    scope: str | None = None,
    mode: Literal["reserve", "strict"] | None = None,
    max_calls: int | None = None,
    max_seconds: float | None = None,
    agent_budgets: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> Any:
    """:func:`run` for ``Runner.run_sync``."""
    kwargs["run_config"] = run_config(kwargs.get("run_config"), agent_budgets=agent_budgets)
    with guarded_run(
        guard, budget, scope=scope, mode=mode, max_calls=max_calls, max_seconds=max_seconds
    ):
        return Runner.run_sync(agent, input, **kwargs)


def run_streamed(
    agent: Any,
    input: Any,
    *,
    budget: float | None = None,
    guard: Parry | None = None,
    scope: str | None = None,
    mode: Literal["reserve", "strict"] | None = None,
    max_calls: int | None = None,
    max_seconds: float | None = None,
    agent_budgets: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> Any:
    """:func:`run` for ``Runner.run_streamed``. The SDK works in a task it starts
    here, which keeps the budget until the stream ends."""
    kwargs["run_config"] = run_config(kwargs.get("run_config"), agent_budgets=agent_budgets)
    with guarded_run(
        guard, budget, scope=scope, mode=mode, max_calls=max_calls, max_seconds=max_seconds
    ):
        return Runner.run_streamed(agent, input, **kwargs)
