"""Budget state: scoped, period-resetting budgets with in-flight holds.

The guard's single ``max_cost_usd`` caps everything; real deployments also need
a per-tenant cap, a cap that resets every day or hour on its own, and a way to
charge paid *tool* calls against the same limit. All of these are *scopes* in a
budget state. The guard-wide budget is just one more scope, :data:`GLOBAL`.

A scope tracks spend inside a rolling window plus *holds*: money set aside for
a call (or tool) that is in flight but not yet billed, so a concurrent call
sees it as committed. Everything is dollars; the state never knows about tokens
or models. The guard converts tokens to a cost and calls :meth:`admit`,
:meth:`settle` and friends.

:class:`BudgetBook` is the in-process implementation. The shared ones
(:mod:`parry._backends`) implement the same interface against SQLite or Redis
so that every process sharing the store also shares the budgets.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

#: Scope name of the guard-wide ``max_cost_usd`` budget. It can't collide with a
#: user scope name in practice, and it never appears in user-facing output.
GLOBAL = "\x00global"

_NAMED_PERIODS: dict[str, float] = {"minute": 60.0, "hour": 3600.0, "day": 86400.0}


def period_seconds(period: str | float | None) -> float | None:
    """Normalise a budget period to seconds (``None`` = a non-resetting budget)."""
    if period is None:
        return None
    if isinstance(period, bool):  # bool is an int subclass; reject it explicitly
        raise ValueError("budget period must be 'minute'/'hour'/'day' or a number of seconds")
    if isinstance(period, (int, float)):
        if period <= 0:
            raise ValueError("budget period must be > 0 seconds")
        return float(period)
    try:
        return _NAMED_PERIODS[period]
    except KeyError:
        raise ValueError(
            f"unknown budget period {period!r}; use 'minute', 'hour', 'day' or seconds"
        ) from None


@dataclass(frozen=True)
class Rejection:
    """Why a scope refused a charge. ``committed`` is spend plus holds."""

    scope: str
    kind: str  # "exhausted" | "unpriced" | "estimate"
    committed: float
    limit: float


@dataclass(frozen=True)
class Admission:
    """The outcome of :meth:`BudgetState.admit`.

    ``scopes`` are the requested scopes that exist in the state; only those
    were checked, held and charged. ``hold_id`` names the hold, or is ``None``
    when nothing was held (no amount, no scope, or a rejection).
    """

    rejection: Rejection | None
    hold_id: str | None
    scopes: tuple[str, ...]


def evaluate(
    scope: str,
    limit: float | None,
    committed: float,
    need: float,
    *,
    unpriced: bool = False,
    exhausted_check: bool = True,
) -> Rejection | None:
    """The admission rule every backend applies, in this order:

    1. a scope whose committed spend has reached its limit refuses everything;
    2. an unpriced model can't be budgeted, so it is refused (fail closed);
    3. a charge whose estimate would cross the limit is refused.

    A scope with no limit only tracks spend and never refuses.
    """
    if limit is None:
        return None
    if exhausted_check and committed >= limit:
        return Rejection(scope, "exhausted", committed, limit)
    if unpriced:
        return Rejection(scope, "unpriced", committed, limit)
    if committed + need > limit:
        return Rejection(scope, "estimate", committed, limit)
    return None


def _unique(scopes: Sequence[str]) -> list[str]:
    out: list[str] = []
    for s in scopes:
        if s not in out:
            out.append(s)
    return out


class BudgetState:
    """The interface a budget backend implements. All methods are thread-safe;
    in a shared backend they are also atomic across processes."""

    #: True when several processes see the same budgets (and rate limits).
    shared: bool = False

    def configure(self, scope: str, limit: float | None, period: float | None) -> None:
        """Create the scope, or update its limit and period keeping its spend."""
        raise NotImplementedError

    def remove(self, scope: str) -> bool:
        raise NotImplementedError

    def status(self, scope: str) -> tuple[float | None, float, float] | None:
        """``(limit, spent, held)`` in the current window, or None if absent."""
        raise NotImplementedError

    def admit(
        self,
        scopes: Sequence[str],
        need: float,
        *,
        hold: float = 0.0,
        charge: float = 0.0,
        unpriced: bool = False,
        exhausted_check: bool = True,
    ) -> Admission:
        """Check ``need`` against every existing scope (in order) and, if all
        accept, hold ``hold`` and charge ``charge`` in each, atomically."""
        raise NotImplementedError

    def check(self, scopes: Sequence[str], need: float, own_hold: str | None) -> Rejection | None:
        """Read-only: would spend of ``need`` still fit, counting the caller's
        own hold as headroom it may use? (Mid-stream enforcement.)"""
        raise NotImplementedError

    def resize(self, hold_id: str, amount: float) -> None:
        """Change a hold's amount (a stream outgrew its estimate)."""
        raise NotImplementedError

    def settle(self, charges: Mapping[str, float], release: str | None = None) -> None:
        """Add spend to scopes and drop a hold, in one atomic step, so the
        cost is never uncounted in between."""
        raise NotImplementedError

    def release(self, hold_id: str) -> None:
        self.settle({}, hold_id)

    def reset(self) -> None:
        """Zero every scope's spend and restart its window (limits are kept)."""
        raise NotImplementedError

    def acquire(
        self, key: str, rpm: int | None, tpm: int | None, burst: int | None, tokens: int
    ) -> float:
        """Shared rate limiting: seconds to wait, or 0 to go (and the slot is taken)."""
        raise NotImplementedError

    def close(self) -> None:
        """Release connections. Safe to call more than once."""

    # --- conveniences built on the primitives -------------------------------

    def has(self, scope: str | None) -> bool:
        return scope is not None and self.status(scope) is not None

    def limit(self, scope: str | None) -> float | None:
        st = self.status(scope) if scope is not None else None
        return None if st is None else st[0]

    def spent(self, scope: str | None) -> float:
        st = self.status(scope) if scope is not None else None
        return 0.0 if st is None else st[1]

    def held(self, scope: str | None) -> float:
        st = self.status(scope) if scope is not None else None
        return 0.0 if st is None else st[2]

    def available(self, scope: str | None) -> float | None:
        """Dollars left in ``scope`` (limit − spent − held), or ``None`` if the
        scope has no budget."""
        st = self.status(scope) if scope is not None else None
        if st is None or st[0] is None:
            return None
        return st[0] - st[1] - st[2]

    def charge(self, scope: str | None, amount: float) -> None:
        if scope is not None and amount:
            self.settle({scope: amount})

    # The original BudgetBook spelling.
    def set(self, scope: str, limit: float | None, period: float | None) -> None:
        self.configure(scope, limit, period)


class _Scope:
    """One in-process budget. Time is :func:`time.monotonic`, so a wall-clock
    change can't reopen or skip a window."""

    __slots__ = ("limit", "period", "spent", "held", "_start")

    def __init__(self, limit: float | None, period: float | None, now: float) -> None:
        self.limit = limit
        self.period = period
        self.spent = 0.0
        self.held = 0.0
        self._start = now

    def roll(self, now: float) -> None:
        p = self.period
        if p and now - self._start >= p:
            # Jump forward by whole windows so a long-idle scope lands in the
            # current window rather than replaying every elapsed one. Holds
            # stay: those calls are still in flight and bill into this window.
            self._start += ((now - self._start) // p) * p
            self.spent = 0.0


class BudgetBook(BudgetState):
    """In-process budget state: one lock, a dict of scopes, a dict of holds.

    Methods that name a scope with no registered budget are no-ops, so the
    caller can treat "no budget for this scope" and "under budget" alike.
    """

    shared = False

    def __init__(self) -> None:
        self._scopes: dict[str, _Scope] = {}
        self._holds: dict[str, tuple[tuple[str, ...], float]] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def configure(self, scope: str, limit: float | None, period: float | None) -> None:
        if limit is not None and limit < 0:
            raise ValueError("budget limit must be >= 0")
        now = time.monotonic()
        with self._lock:
            s = self._scopes.get(scope)
            if s is None:
                self._scopes[scope] = _Scope(limit, period, now)
                return
            s.limit = limit
            if s.period != period:
                s.period = period
                s._start = now

    def remove(self, scope: str) -> bool:
        with self._lock:
            return self._scopes.pop(scope, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._scopes.clear()

    def reset(self) -> None:
        now = time.monotonic()
        with self._lock:
            for s in self._scopes.values():
                s.spent = 0.0
                s._start = now

    def status(self, scope: str) -> tuple[float | None, float, float] | None:
        now = time.monotonic()
        with self._lock:
            s = self._scopes.get(scope)
            if s is None:
                return None
            s.roll(now)
            return s.limit, s.spent, s.held

    def has(self, scope: str | None) -> bool:  # hot path: no rolling needed
        with self._lock:
            return scope in self._scopes

    def admit(
        self,
        scopes: Sequence[str],
        need: float,
        *,
        hold: float = 0.0,
        charge: float = 0.0,
        unpriced: bool = False,
        exhausted_check: bool = True,
    ) -> Admission:
        now = time.monotonic()
        with self._lock:
            found = [s for s in _unique(scopes) if s in self._scopes]
            for name in found:
                s = self._scopes[name]
                s.roll(now)
                rej = evaluate(
                    name,
                    s.limit,
                    s.spent + s.held,
                    need,
                    unpriced=unpriced,
                    exhausted_check=exhausted_check,
                )
                if rej is not None:
                    return Admission(rej, None, tuple(found))
            for name in found:
                s = self._scopes[name]
                s.held += hold
                s.spent += charge
            hold_id = None
            if hold > 0 and found:
                hold_id = str(next(self._ids))
                self._holds[hold_id] = (tuple(found), hold)
            return Admission(None, hold_id, tuple(found))

    def check(self, scopes: Sequence[str], need: float, own_hold: str | None) -> Rejection | None:
        now = time.monotonic()
        with self._lock:
            own_scopes, own = self._holds.get(own_hold, ((), 0.0)) if own_hold else ((), 0.0)
            for name in _unique(scopes):
                s = self._scopes.get(name)
                if s is None:
                    continue
                s.roll(now)
                headroom = own if name in own_scopes else 0.0
                rej = evaluate(
                    name, s.limit, s.spent + s.held - headroom, need, exhausted_check=False
                )
                if rej is not None:
                    return rej
            return None

    def resize(self, hold_id: str, amount: float) -> None:
        with self._lock:
            entry = self._holds.get(hold_id)
            if entry is None:
                return
            names, old = entry
            for name in names:
                s = self._scopes.get(name)
                if s is not None:
                    s.held = max(0.0, s.held + amount - old)
            self._holds[hold_id] = (names, amount)

    def settle(self, charges: Mapping[str, float], release: str | None = None) -> None:
        now = time.monotonic()
        with self._lock:
            for name, amount in charges.items():
                s = self._scopes.get(name)
                if s is not None and amount:
                    s.roll(now)
                    s.spent += amount
            if release is not None:
                entry = self._holds.pop(release, None)
                if entry is not None:
                    names, amount = entry
                    for name in names:
                        s = self._scopes.get(name)
                        if s is not None:
                            s.held = max(0.0, s.held - amount)

    def acquire(
        self, key: str, rpm: int | None, tpm: int | None, burst: int | None, tokens: int
    ) -> float:
        raise NotImplementedError("the in-process guard uses the native rate limiter")
