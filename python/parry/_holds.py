"""Budget holds and tool reservations: money set aside while work is in flight."""

from __future__ import annotations

import logging
import threading
import weakref
from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ._budget import BudgetState
from ._errors import StateUnavailable

if TYPE_CHECKING:
    from ._guard import Parry

log = logging.getLogger("parry")

#: Longest gap, in seconds, between renewals of an open hold. A resize also
#: touches the TTL scopes (runs) the hold bills to, so this bounds how stale a
#: run's idle clock gets under a long stream.
_RENEW_INTERVAL = 1.0


# Charges a shared store could not take when their call finished, per state.
_late: weakref.WeakKeyDictionary[BudgetState, deque[tuple[dict[str, float], dict[str, Any]]]]
_late = weakref.WeakKeyDictionary()
_late_lock = threading.Lock()
_MAX_LATE = 10_000


def settle_or_queue(state: BudgetState, charges: Mapping[str, float], **kw: Any) -> None:
    """Settle ``charges``. When the store is unreachable they are kept in memory
    and settled before the next admission (:func:`flush_late`), so an outage
    delays spend instead of losing it. If the store took the charge but its
    answer was lost, it is charged twice: over-counting keeps the budget."""
    try:
        state.settle(charges, **kw)
    except StateUnavailable as exc:
        with _late_lock:
            queue = _late.setdefault(state, deque(maxlen=_MAX_LATE))
            queue.append((dict(charges), kw))
        log.warning("%s The charge is kept and settled when the store is back.", exc)


def flush_late(state: BudgetState) -> int:
    """Settle queued charges, oldest first. Returns how many are left."""
    if state not in _late:
        return 0
    with _late_lock:
        queue = _late.get(state)
        while queue:
            charges, kw = queue[0]
            try:
                state.settle(charges, **kw)
            except StateUnavailable:
                return len(queue)
            queue.popleft()
        _late.pop(state, None)
    return 0


class _Hold:
    """Budget set aside for one call while it is in flight.

    Concurrent calls each check the budget before any of them has been billed,
    so without a hold they all see the same headroom and together overshoot it.
    A hold counts against both the call's scope budget and the guard-wide
    ``max_cost_usd`` until the call is accounted (or fails, or its stream is
    abandoned), so the next concurrent call sees it as committed. ``release`` is
    idempotent and thread-safe.
    """

    __slots__ = (
        "_state",
        "hold_id",
        "scopes",
        "amount",
        "_open",
        "_lock",
        "strict",
        "windows",
        "out_tokens",
        "clamped_to",
        "_renewed_at",
        "__weakref__",
    )

    def __init__(
        self,
        state: BudgetState,
        hold_id: str,
        scopes: tuple[str, ...],
        amount: float,
        *,
        strict: bool = False,
        windows: Mapping[str, float] | None = None,
        out_tokens: int = 0,
    ) -> None:
        self._state = state
        self.hold_id = hold_id
        self.scopes = scopes  # the budgets this hold counts against
        self.amount = amount
        self.strict = strict  # held at the worst case because a strict scope applied
        self.windows: dict[str, float] = dict(windows) if windows else {}
        self.out_tokens = out_tokens  # output tokens this hold was sized for
        self.clamped_to: int | None = None  # max_tokens the request was lowered to
        self._renewed_at: float | None = None
        self._open = True
        self._lock = threading.Lock()

    def renew(self, now: float) -> None:
        """Keep a long call's hold, and the runs it bills to, alive in a shared
        store, where both expire. Re-sends the amount at most once per
        ``_RENEW_INTERVAL`` seconds (or a third of the hold TTL if that is shorter)."""
        ttl = self._state.hold_ttl
        if ttl is None:
            return
        with self._lock:
            if not self._open or (
                self._renewed_at is not None
                and now - self._renewed_at < min(ttl / 3, _RENEW_INTERVAL)
            ):
                return
            self._renewed_at = now
            amount = self.amount
        try:
            self._state.resize(self.hold_id, amount)
        except StateUnavailable as exc:
            log.warning("%s", exc)

    def _window_kw(self) -> dict[str, Any]:
        if self.windows and "windows" in self._state.features:
            return {"windows": self.windows}
        return {}

    def grow(self, amount: float) -> None:
        """Raise the hold to ``amount`` (a stream outgrew its estimate)."""
        with self._lock:
            if not self._open or amount <= self.amount:
                return
            self.amount = amount
        try:
            self._state.resize(self.hold_id, amount)
        except StateUnavailable as exc:
            log.warning("%s", exc)

    def settle(self, charges: Mapping[str, float]) -> None:
        """Charge the call's real cost and drop the hold in one step. A scope
        whose window closed since admission is not charged (it already reset)."""
        with self._lock:
            was_open, self._open = self._open, False
        if was_open:
            settle_or_queue(self._state, charges, release=self.hold_id, **self._window_kw())
        elif any(charges.values()):
            settle_or_queue(self._state, charges, **self._window_kw())

    def charge(self, charges: Mapping[str, float]) -> None:
        """Charge spend that happened mid-call (a timed-out attempt) and keep
        the hold: the call is still running."""
        if not any(charges.values()):
            return
        settle_or_queue(self._state, charges, **self._window_kw())

    def release(self) -> None:
        with self._lock:
            if not self._open:
                return
            self._open = False
        try:
            self._state.release(self.hold_id)
        except StateUnavailable as exc:
            log.warning("%s", exc)


class ToolReservation:
    """A pending budget charge for a paid tool call.

    Returned by :meth:`Parry.reserve_tool`. Call :meth:`settle` with the real
    cost once the tool returns, or :meth:`release` to cancel. It is also a
    context manager: a clean exit settles at the reserved amount, an exception
    releases it.
    """

    __slots__ = ("_guard", "_hold_id", "_scopes", "amount", "_open")

    def __init__(
        self,
        guard: Parry,
        hold_id: str | None,
        scopes: tuple[str, ...],
        amount: float,
        *,
        open_: bool = True,
    ) -> None:
        self._guard = guard
        self._hold_id = hold_id
        self._scopes = scopes
        self.amount = amount
        self._open = open_

    def renew(self) -> None:
        """Keep the reservation alive in a shared store while a long tool runs."""
        if self._open and self._hold_id is not None:
            self._guard._state.resize(self._hold_id, self.amount)

    def settle(self, actual: float) -> None:
        """Replace the reservation with the tool call's real cost."""
        if not self._open:
            return
        if actual < 0:
            raise ValueError("tool cost must be >= 0")
        self._open = False
        self._guard._settle_tool(self, actual)

    def release(self) -> None:
        """Cancel the reservation without charging."""
        if not self._open:
            return
        self._open = False
        if self._hold_id is not None:
            self._guard._state.release(self._hold_id)

    def __enter__(self) -> ToolReservation:
        return self

    def __exit__(self, exc_type: Any, *_: Any) -> None:
        if not self._open:
            return
        self.release() if exc_type is not None else self.settle(self.amount)
