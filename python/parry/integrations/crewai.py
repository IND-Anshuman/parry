"""CrewAI: one ceiling for a whole crew, delegation included.

    from parry.integrations import crewai

    output = crewai.kickoff(crew, inputs={...}, budget=5.0, guard=guard,
                            agent_budgets={"Researcher": 2.0})

Every agent in the crew draws on the same budget, however the work is delegated.
CrewAI's OpenAI, Anthropic and Gemini providers call SDKs parry hooks. Models it
reaches another way (LiteLLM, Bedrock) are not in the budget, and parry logs a
warning when a crew made no call it could see.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

from .._guard import Parry
from .._runs import Run
from ._common import agent_name, guarded_run, parry_error, warn_unseen, watching

try:
    from crewai.hooks import HookAborted, InterceptionPoint
    from crewai.hooks.dispatch import get_scoped_hooks, scoped_hooks
except ImportError as exc:  # pragma: no cover - exercised only without crewai
    raise ImportError(
        "parry.integrations.crewai needs CrewAI 1.15 or later: pip install crewai"
    ) from exc

__all__ = ["akickoff", "kickoff"]


def _labeller(run: Run, caps: Mapping[str, float]) -> Any:
    def label(ctx: Any) -> None:
        """Runs in the model call's own thread, right before it."""
        name = agent_name(getattr(ctx, "agent", None), "role")
        run._enter_agent(name, caps.get(name))
        if run.remaining is not None and run.remaining <= 0:
            # CrewAI runs a failed task again, except after an abort.
            raise HookAborted(f"parry: the crew's budget of ${run.budget:g} is spent", "parry")

    return label


@contextmanager
def _guarded(crew: Any, guard: Parry | None, budget: float | None, **kw: Any) -> Iterator[None]:
    if getattr(crew, "stream", False):
        raise ValueError(
            "parry: a streaming crew runs while you read it, after kickoff() returns. Open "
            "guard.run() yourself around kickoff() and the loop that reads the stream."
        )
    caps = dict(kw.pop("agent_budgets") or {})
    with guarded_run(guard, budget, **kw) as run, watching() as seen:
        point = InterceptionPoint.PRE_MODEL_CALL
        hooks = {p: get_scoped_hooks(p) for p in InterceptionPoint}  # keep the caller's
        hooks[point] = [*hooks[point], _labeller(run, caps)]
        with scoped_hooks(hooks):
            try:
                yield
            except Exception as exc:
                refused = parry_error(exc)
                if refused is not None and refused is not exc:
                    raise refused from exc
                raise
        if not seen:
            warn_unseen("CrewAI", f"the models of crew {crew.name or 'crew'!r}", metered=False)


def kickoff(
    crew: Any,
    inputs: dict[str, Any] | None = None,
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
    """``crew.kickoff()`` inside a run of ``budget`` USD.

    ``scope`` is the budget scope the run is part of, such as a tenant.
    ``agent_budgets`` caps agents by role, in USD. A refused call raises the
    parry error. If the budget is already spent when an agent asks for another
    call, CrewAI's ``HookAborted`` stops the crew.
    """
    with _guarded(
        crew,
        guard,
        budget,
        scope=scope,
        mode=mode,
        max_calls=max_calls,
        max_seconds=max_seconds,
        agent_budgets=agent_budgets,
    ):
        return crew.kickoff(inputs=inputs, **kwargs)


async def akickoff(
    crew: Any,
    inputs: dict[str, Any] | None = None,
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
    """:func:`kickoff` for ``crew.akickoff()``."""
    with _guarded(
        crew,
        guard,
        budget,
        scope=scope,
        mode=mode,
        max_calls=max_calls,
        max_seconds=max_seconds,
        agent_budgets=agent_budgets,
    ):
        return await crew.akickoff(inputs=inputs, **kwargs)
