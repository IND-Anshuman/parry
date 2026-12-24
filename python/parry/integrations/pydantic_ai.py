"""Pydantic AI: a budget that is held before each request.

    from pydantic_ai import Agent
    from parry.integrations.pydantic_ai import ParryBudget

    agent = Agent("openai:gpt-4o", capabilities=[ParryBudget(2.0, guard=guard)])

Pydantic AI's own ``SpendLimits`` adds a response's price after it arrives, so
concurrent runs can each pass the check first. ``ParryBudget`` opens a parry run
around the agent run instead, and parry's SDK hooks hold each request's cost
before it is sent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from .._guard import Parry
from ._common import agent_name, find_guard, guarded_run, warn_unseen, watching

try:
    from pydantic_ai.capabilities import AbstractCapability
except ImportError as exc:  # pragma: no cover - exercised only without pydantic-ai
    raise ImportError(
        "parry.integrations.pydantic_ai needs Pydantic AI 2.x: pip install pydantic-ai-slim"
    ) from exc

__all__ = ["ParryBudget"]


@dataclass
class ParryBudget(AbstractCapability[Any]):
    """One budget per agent run, nested in the active scope or run, so an agent
    another agent calls as a tool spends from its caller's budget.

    ``scope`` names the budget scope the run belongs to: a string, or a function
    of the run context such as ``lambda ctx: ctx.deps.tenant_id``. The other
    limits are those of ``guard.run()``. Spend is billed to the agent's ``name``.
    A refused request raises the parry error out of ``agent.run()``.
    """

    budget: float | None = None
    guard: Parry | None = None
    scope: str | Callable[[Any], str] | None = None
    mode: Literal["reserve", "strict"] | None = None
    max_calls: int | None = None
    max_seconds: float | None = None

    async def wrap_run(self, ctx: Any, *, handler: Any) -> Any:
        scope = self.scope(ctx) if callable(self.scope) else self.scope
        with guarded_run(
            self.guard,
            self.budget,
            scope=scope,
            mode=self.mode,
            max_calls=self.max_calls,
            max_seconds=self.max_seconds,
        ):
            return await handler()

    async def wrap_model_request(self, ctx: Any, *, request_context: Any, handler: Any) -> Any:
        guard = find_guard(self.guard)
        runs = guard._runs_var.get()
        if runs:
            runs[-1]._enter_agent(agent_name(ctx.agent))
        model = str(getattr(ctx.model, "model_name", "unknown"))
        if guard._cost.price(model) is not None:
            guard.check_budget(model, 0)  # stops an unhooked model once the budget is spent
        with watching() as seen:
            response = await handler(request_context)
        if not seen and response.usage.has_values():
            system = str(getattr(ctx.model, "system", "unknown"))
            warn_unseen("Pydantic AI", system, metered=True)
            guard.record_usage(
                system,
                str(response.model_name or model),
                response.usage.input_tokens or 0,
                response.usage.output_tokens or 0,
            )
        return response
