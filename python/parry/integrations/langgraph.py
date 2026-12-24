"""LangChain agents and LangGraph.

A graph needs no adapter: LangGraph carries context variables into its nodes, so
a run around ``invoke`` covers every hooked model call in the graph::

    with guard.run(2.0, max_calls=40) as run:
        graph.invoke(state)

For ``langchain.agents.create_agent``, :class:`BudgetMiddleware` opens one run per
invocation, wherever the agent is invoked from, and can end the agent cleanly::

    from parry.integrations.langgraph import BudgetMiddleware

    agent = create_agent(model, tools=tools, middleware=[BudgetMiddleware(2.0)])
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any, Literal

from .._errors import BudgetExceeded, LoopDetected, RunLimitExceeded
from .._guard import Parry
from .._parry_native import count_tokens
from ._common import find_guard, using, warn_unseen, watching

try:
    from langchain.agents.middleware import AgentMiddleware, AgentState
    from langchain_core.messages import AIMessage
    from typing_extensions import NotRequired
except ImportError as exc:  # pragma: no cover - exercised only without langchain
    raise ImportError(
        "parry.integrations.langgraph needs langchain 1.x: pip install langchain"
    ) from exc

__all__ = ["BudgetMiddleware"]

_STOPS = (BudgetExceeded, RunLimitExceeded, LoopDetected)


class _State(AgentState[Any]):
    parry_run_id: NotRequired[str]


class BudgetMiddleware(AgentMiddleware[Any, Any, Any]):
    """One budget per agent invocation, sub-agents and tools included.

    ``budget``, ``max_calls``, ``max_seconds`` and ``mode`` are those of
    ``guard.run()``. A run nests in the scope or run that is active where the
    agent is invoked. ``name`` bills the calls to an agent of that name inside
    the run. ``on_exceeded="end"`` (the default) finishes the agent with a message
    that says why; ``"raise"`` lets the parry error out of ``invoke``.
    """

    state_schema = _State

    def __init__(
        self,
        budget: float | None = None,
        *,
        guard: Parry | None = None,
        mode: Literal["reserve", "strict"] | None = None,
        max_calls: int | None = None,
        max_seconds: float | None = None,
        name: str | None = None,
        on_exceeded: Literal["end", "raise"] = "end",
    ) -> None:
        super().__init__()
        if on_exceeded not in ("end", "raise"):
            raise ValueError("on_exceeded must be 'end' or 'raise'")
        self._guard = guard
        self._limits: dict[str, Any] = {
            "mode": mode,
            "max_calls": max_calls,
            "max_seconds": max_seconds,
        }
        self._budget = budget
        self._agent = name
        self._on_exceeded = on_exceeded

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any]:
        run = find_guard(self._guard).run(self._budget, **self._limits)
        return {"parry_run_id": run.id}

    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any]:
        return self.before_agent(state, runtime)

    @contextmanager
    def _inside(self, state: Any) -> Iterator[Parry]:
        """The run of this invocation. Nodes run in contexts of their own, so it
        is entered again around each step."""
        guard = find_guard(self._guard)
        with using(guard), guard.run(join=state["parry_run_id"]) as run:
            if self._agent:
                run._enter_agent(self._agent)
            yield guard

    def _stopped(self, exc: Exception) -> Any:
        if self._on_exceeded == "raise":
            raise exc
        return AIMessage(content=f"Stopped by the budget: {exc}")

    def _bill_unseen(self, guard: Parry, request: Any, response: Any, seen: list[int]) -> None:
        """Bill a model whose SDK parry has no hook for."""
        if seen:
            return
        for msg in getattr(response, "result", None) or []:
            usage = getattr(msg, "usage_metadata", None)
            if usage is None:
                continue
            meta = getattr(msg, "response_metadata", None) or {}
            model = str(meta.get("model_name") or meta.get("model") or _model_name(request.model))
            provider = str(meta.get("model_provider") or type(request.model).__name__).lower()
            warn_unseen("LangChain", type(request.model).__name__, metered=True)
            guard.record_usage(
                provider, model, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
            )

    def _precheck(self, guard: Parry, request: Any) -> None:
        """Refuse a call once the budget is spent, hook or no hook."""
        model = _model_name(request.model)
        text = "\n".join(str(m.content) for m in request.messages)
        if guard._cost.price(model) is not None:
            guard.check_budget(model, count_tokens(text, model) if text else 0)

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        with self._inside(request.state) as guard, watching() as seen:
            try:
                self._precheck(guard, request)
                response = handler(request)
            except _STOPS as exc:
                return self._stopped(exc)
            self._bill_unseen(guard, request, response, seen)
            return response

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        with self._inside(request.state) as guard, watching() as seen:
            try:
                self._precheck(guard, request)
                response = await handler(request)
            except _STOPS as exc:
                return self._stopped(exc)
            self._bill_unseen(guard, request, response, seen)
            return response

    # Tools run inside the budget too: a tool may call a sub-agent or a paid API.
    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        with self._inside(request.state):
            return handler(request)

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        with self._inside(request.state):
            return await handler(request)


def _model_name(model: Any) -> str:
    for attr in ("model_name", "model", "model_id"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value:
            return value
    return "unknown"
