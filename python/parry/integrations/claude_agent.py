"""Claude Agent SDK: a budget across calls, sessions and workers.

    from parry.integrations import claude_agent

    async for message in claude_agent.query("Fix the tests", budget=2.0, guard=guard):
        ...

The SDK runs Claude Code in a process of its own, so parry's hooks don't see its
requests. ``max_budget_usd`` limits one ``query()`` call and knows nothing of the
others. This adapter joins the two: it holds the call's budget in parry, hands
the held amount to the SDK as ``max_budget_usd``, and bills the cost the SDK
reports when the call ends.

That cost is the SDK's own estimate, and the SDK checks its limit between steps,
so one call can end a little above its budget. parry bills what was reported.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import Any

from .._errors import BudgetExceeded, StateUnavailable
from .._guard import Parry
from .._holds import ToolReservation
from ._common import find_guard

try:
    import claude_agent_sdk as sdk
except ImportError as exc:  # pragma: no cover - exercised only without the SDK
    raise ImportError(
        "parry.integrations.claude_agent needs the Claude Agent SDK: pip install claude-agent-sdk"
    ) from exc

log = logging.getLogger("parry")

__all__ = ["ClaudeBudget", "query"]

# A resumed session reports what it spent before as well. The last total seen per
# session, so that part is not billed again.
_totals: OrderedDict[str, float] = OrderedDict()
_totals_lock = threading.Lock()
_MAX_SESSIONS = 10_000


class ClaudeBudget:
    """The budget of one SDK call or client. Use it with ``ClaudeSDKClient``::

        with ClaudeBudget(2.0, guard=guard) as budget:
            async with ClaudeSDKClient(options=budget.options(my_options)) as client:
                await client.query("...")
                async for message in client.receive_response():
                    budget.observe(message)

    Entering holds ``budget`` USD, or what the active scopes have left if that is
    less, and raises :class:`~parry.BudgetExceeded` when nothing is left.
    Leaving bills the cost seen by :meth:`observe`. If the SDK never reported
    one, it bills the whole hold, unless the call failed before Claude answered.
    """

    def __init__(self, budget: float, *, guard: Parry | None = None, scope: str | None = None):
        if budget <= 0:
            raise ValueError("budget must be > 0")
        self.budget = budget
        self._guard = find_guard(guard)
        self._scope = scope
        self._hold: ToolReservation | None = None
        self._baseline: float | None = 0.0  # None: resumed, earlier spend unknown
        self._last = 0.0  # running total since the last reset
        self._banked = 0.0  # totals from before a /clear
        self._reported = False
        self._answered = False
        self._session: str | None = None

    @property
    def held(self) -> float:
        """USD held for this call: the ``max_budget_usd`` the SDK gets."""
        if self._hold is None:
            raise RuntimeError("enter the ClaudeBudget first")
        return self._hold.amount

    @property
    def spent(self) -> float:
        """USD this call has cost so far, as the SDK reports it."""
        if self._baseline is None:
            # Never more than the SDK let this call spend on its own.
            return self._banked + min(self._last, self.held)
        return self._banked + max(self._last - self._baseline, 0.0)

    def __enter__(self) -> ClaudeBudget:
        guard = self._guard
        scope = guard._resolve_scope(self._scope)
        for attempt in range(5):
            left = [guard._state.available(s) for s in guard._budget_scopes(scope)]
            amount = min([self.budget, *(n for n in left if n is not None)])
            try:
                # With nothing left, ask for the full budget: that is refused.
                self._hold = guard.reserve_tool(amount if amount > 0 else self.budget, scope=scope)
                return self
            except BudgetExceeded:
                if amount <= 0 or attempt == 4:
                    raise  # else another worker took some of it meanwhile
        raise AssertionError("unreachable")

    def options(self, options: Any = None) -> Any:
        """A copy of ``options`` with the held amount as ``max_budget_usd``. A
        lower limit you set yourself is kept."""
        options = options if options is not None else sdk.ClaudeAgentOptions()
        limit = self.held
        if options.max_budget_usd is not None:
            limit = min(limit, options.max_budget_usd)
        if options.resume or options.continue_conversation:
            with _totals_lock:
                self._baseline = _totals.get(options.resume) if options.resume else None
        return dataclasses.replace(options, max_budget_usd=limit)

    def observe(self, message: Any) -> None:
        """Read the cost out of a message, and keep the hold alive."""
        self._answered = self._answered or isinstance(
            message, (sdk.AssistantMessage, sdk.ResultMessage)
        )
        if isinstance(message, sdk.ConversationResetMessage):
            self._banked, self._last, self._baseline = self.spent, 0.0, 0.0
        elif isinstance(message, sdk.ResultMessage):
            total = message.total_cost_usd
            if total:  # a crashed session can report zero
                self._reported = True
                self._last = total
                self._session = message.session_id
        if self._hold is not None:
            try:
                self._hold.renew()
            except StateUnavailable as exc:
                log.warning("%s", exc)

    def __exit__(self, exc_type: Any, *exc: object) -> None:
        hold = self._hold
        if hold is None:
            return
        if self._reported:
            hold.settle(self.spent)
            if self._session is not None:
                with _totals_lock:
                    _totals[self._session] = self._last
                    _totals.move_to_end(self._session)
                    if len(_totals) > _MAX_SESSIONS:
                        _totals.popitem(last=False)
        elif exc_type is not None and not self._answered:
            hold.release()  # Claude Code never started, or never got an answer
        else:
            hold.settle(hold.amount)  # it ran, and nobody knows what it cost


async def query(
    prompt: Any,
    options: Any = None,
    *,
    budget: float,
    guard: Parry | None = None,
    scope: str | None = None,
    **kwargs: Any,
) -> AsyncIterator[Any]:
    """``claude_agent_sdk.query()`` with at most ``budget`` USD, held in the active
    scope (or ``scope``) while it runs. Raises :class:`~parry.BudgetExceeded`
    before starting when the scope has nothing left. When a call reaches its
    budget the SDK ends it with an ``error_max_budget_usd`` result."""
    with ClaudeBudget(budget, guard=guard, scope=scope) as held:
        stream = sdk.query(prompt=prompt, options=held.options(options), **kwargs)
        try:
            async for message in stream:
                held.observe(message)
                yield message
        finally:
            await stream.aclose()  # type: ignore[attr-defined]
