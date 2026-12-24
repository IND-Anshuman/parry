"""What the agent-framework adapters share."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any, Literal

from .. import _patch, _state
from .._errors import ParryError
from .._guard import Parry
from .._runs import Run

log = logging.getLogger("parry")

_warned: set[str] = set()


def find_guard(guard: Parry | None) -> Parry:
    """``guard``, else the active one. An adapter without a guard would be
    silently off, so that is an error."""
    found = guard or _state.context_guard.get() or _state.global_guard
    if found is None:
        raise ValueError("parry: pass guard=, or call parry.install() first")
    return found


@contextmanager
def using(guard: Parry) -> Iterator[None]:
    """Make ``guard`` the active one here and in the tasks and threads started
    from here, with the SDK hooks on."""
    _patch.apply()
    token = _state.context_guard.set(guard)
    try:
        yield
    finally:
        _state.context_guard.reset(token)


@contextmanager
def guarded_run(
    guard: Parry | None,
    budget: float | None = None,
    *,
    scope: str | None = None,
    mode: Literal["reserve", "strict"] | None = None,
    max_calls: int | None = None,
    max_seconds: float | None = None,
) -> Iterator[Run]:
    """A ``guard.run()`` with ``guard`` active, inside ``scope`` if given."""
    g = find_guard(guard)
    with (
        using(g),
        g.scope(scope) if scope is not None else nullcontext(),
        g.run(budget, mode=mode, max_calls=max_calls, max_seconds=max_seconds) as run,
    ):
        yield run


@contextmanager
def watching() -> Iterator[list[int]]:
    """Yields a list that is empty for as long as no hook has seen a call."""
    seen: list[int] = []
    token = _state.watcher.set(seen)
    try:
        yield seen
    finally:
        _state.watcher.reset(token)


def warn_unseen(framework: str, what: str, *, metered: bool) -> None:
    """Say once that calls to ``what`` go around parry's hooks."""
    key = f"{framework}:{what}"
    if key in _warned:
        return
    _warned.add(key)
    after = (
        "They are billed from the usage the framework reports, after each call, so the "
        "budget can stop the next call but holds nothing for this one."
        if metered
        else "They are NOT in the budget."
    )
    log.warning(
        "parry: %s calls to %s don't go through an SDK parry hooks. %s", framework, what, after
    )


def parry_error(exc: BaseException | None) -> ParryError | None:
    """The parry error behind an exception a framework wrapped, if any."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, ParryError):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def agent_name(agent: Any, attr: str = "name") -> str:
    return str(getattr(agent, attr, None) or "agent").strip()
