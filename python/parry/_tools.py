"""Paid tools: the budget for calls that cost money but aren't LLM calls."""

from __future__ import annotations

import functools
import inspect
import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from . import _state
from ._budget import BudgetState
from ._errors import BudgetExceeded
from ._holds import ToolReservation, settle_or_queue

if TYPE_CHECKING:
    from ._guard import Parry

_Fn = TypeVar("_Fn", bound=Callable[..., Any])


def denial(guard: Parry, estimate: float) -> str:
    """What a refused tool returns to the agent in place of a result. JSON text,
    because every framework passes a string back to the model unchanged."""
    left = [guard._state.available(s) for s in guard._budget_scopes(guard._active_scope())]
    room = [n for n in left if n is not None]
    return json.dumps(
        {
            "error": "budget_exceeded",
            "message": "This tool was not run: its cost does not fit the remaining budget. "
            "Do not retry it. Continue without it, or finish with what you have.",
            "estimated_cost_usd": round(estimate, 6),
            "remaining_usd": round(max(min(room), 0.0), 6) if room else None,
            "retry_allowed": False,
        }
    )


class ToolMixin:
    """The paid-tool methods of :class:`~parry.Parry`."""

    _state: BudgetState
    _lock: Any
    _tool_spend: float
    _resolve_scope: Any
    _budget_scopes: Any
    _reject: Any
    _check_alerts: Any

    def tool(
        self,
        cost: float | Callable[..., float],
        *,
        actual: Callable[[Any], float] | None = None,
        on_denied: Literal["raise", "return"] = "raise",
        on_error: Literal["charge", "release"] = "charge",
    ) -> Callable[[_Fn], _Fn]:
        """Decorate a function that costs money, sync or async, so each call is
        held against the budget before it runs::

            @guard.tool(cost=0.01)
            def search(query: str) -> str: ...

        ``cost`` is the most one call can cost in USD, or a function of the
        call's arguments that returns it. ``actual`` turns the result into the
        real cost; without it the call is billed at ``cost``.

        A call that does not fit raises :class:`~parry.BudgetExceeded`. With
        ``on_denied="return"`` the function returns a short JSON text instead,
        which tells the agent not to retry, so the run can go on without the tool.

        ``on_error`` says what happens when the function raises: ``"charge"``
        bills ``cost``, since the service may have, and ``"release"`` bills
        nothing. Put this decorator under your framework's own (``@tool``).
        """
        if on_denied not in ("raise", "return"):
            raise ValueError("on_denied must be 'raise' or 'return'")
        if on_error not in ("charge", "release"):
            raise ValueError("on_error must be 'charge' or 'release'")
        if not callable(cost) and cost < 0:
            raise ValueError("tool cost must be >= 0")

        def reserve(args: Any, kwargs: Any) -> ToolReservation | str:
            amount = float(cost(*args, **kwargs) if callable(cost) else cost)
            try:
                return self.reserve_tool(amount)
            except BudgetExceeded:
                if on_denied == "raise":
                    raise
                return denial(self, amount)  # type: ignore[arg-type]

        def failed(res: ToolReservation) -> None:
            if on_error == "charge":
                res.settle(res.amount)
            else:
                res.release()

        def done(res: ToolReservation, result: Any) -> None:
            bill = res.amount
            if actual is not None:
                try:
                    bill = float(actual(result))
                except Exception:
                    res.settle(bill)  # the tool did run: bill it before raising
                    raise
            res.settle(bill)

        def decorate(fn: _Fn) -> _Fn:
            if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
                raise TypeError("guard.tool() can't wrap a generator; use reserve_tool() inside it")
            if inspect.iscoroutinefunction(fn):

                @functools.wraps(fn)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    res = reserve(args, kwargs)
                    if isinstance(res, str):
                        return res
                    try:
                        result = await fn(*args, **kwargs)
                    except BaseException:
                        failed(res)
                        raise
                    done(res, result)
                    return result

                return async_wrapper  # type: ignore[return-value]

            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                res = reserve(args, kwargs)
                if isinstance(res, str):
                    return res
                try:
                    result = fn(*args, **kwargs)
                except BaseException:
                    failed(res)
                    raise
                done(res, result)
                return result

            return wrapper  # type: ignore[return-value]

        return decorate

    def reserve_tool(self, amount: float, *, scope: str | None = None) -> ToolReservation:
        """Set aside ``amount`` USD for a paid tool call that is about to run,
        charging it against the budget so a concurrent call sees it as committed.
        Settle the returned handle with the real cost, or release it to cancel.

        Raises :class:`BudgetExceeded` if the reservation would not fit.
        """
        if amount < 0:
            raise ValueError("tool cost must be >= 0")
        if _state.disabled():
            return ToolReservation(self, None, (), amount, open_=False)  # inert
        scope = self._resolve_scope(scope)
        adm = self._state.admit(
            self._budget_scopes(scope), amount, hold=amount, exhausted_check=False
        )
        if adm.rejection is not None:
            self._reject(adm.rejection, "tool", amount)
        return ToolReservation(self, adm.hold_id, adm.scopes, amount)

    def record_tool(self, amount: float, *, scope: str | None = None) -> None:
        """Charge ``amount`` USD for a paid tool call that already ran, against
        the budget. Raises :class:`BudgetExceeded` if it would not fit."""
        if amount < 0:
            raise ValueError("tool cost must be >= 0")
        if _state.disabled():
            return
        scope = self._resolve_scope(scope)
        adm = self._state.admit(
            self._budget_scopes(scope), amount, charge=amount, exhausted_check=False
        )
        if adm.rejection is not None:
            self._reject(adm.rejection, "tool", amount)
        with self._lock:
            self._tool_spend += amount
        self._check_alerts(adm.scopes)

    def _settle_tool(self, res: ToolReservation, actual: float) -> None:
        charges = {n: actual for n in res._scopes}
        if res._hold_id is not None:
            settle_or_queue(self._state, charges, release=res._hold_id)
        elif actual and charges:
            settle_or_queue(self._state, charges)
        with self._lock:
            self._tool_spend += actual
        self._check_alerts(res._scopes)
