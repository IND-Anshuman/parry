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
import logging
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ._version import __version__

log = logging.getLogger("parry")

#: Version of the shared-state store layout (the keys and tables in
#: :mod:`parry._backends`). A store written by a newer protocol is refused.
PROTOCOL_VERSION = 1
#: Seconds between a worker's heartbeat writes to a shared store.
HEARTBEAT_INTERVAL = 60.0
#: Seconds after which a worker that stopped heartbeating counts as gone.
WORKER_TTL = 300.0

#: Scope name of the guard-wide ``max_cost_usd`` budget. It can't collide with a
#: user scope name in practice, and it never appears in user-facing output.
GLOBAL = "\x00global"

_NAMED_PERIODS: dict[str, float] = {"minute": 60.0, "hour": 3600.0, "day": 86400.0}

#: Budget modes. ``"reserve"`` holds the estimate and lets the call that
#: crosses the limit finish; ``"strict"`` never lets spend pass the limit.
BUDGET_MODES = ("reserve", "strict")

#: Features a state backend offers beyond the v1 protocol. The guard uses one
#: only if its name is in ``state.features``, so a third-party backend that
#: knows nothing about them keeps working.
BUILTIN_FEATURES = frozenset({"meta", "strict", "windows"})


@dataclass(frozen=True)
class ScopeMeta:
    """Per-scope settings that sit next to the limit: the budget ``mode``, the
    ``parent`` scope a run belongs to, and the ``ttl`` (seconds of inactivity)
    after which an ephemeral run scope disappears."""

    mode: str = "reserve"
    parent: str | None = None
    ttl: float | None = None


def check_meta_args(mode: str | None, ttl: float | None) -> None:
    """Validate the optional ``configure`` arguments before any write."""
    if mode is not None and mode not in BUDGET_MODES:
        raise ValueError(f"unknown budget mode {mode!r}; use 'reserve' or 'strict'")
    if ttl is not None and (isinstance(ttl, bool) or ttl <= 0):
        raise ValueError("scope ttl must be a number of seconds > 0")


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
class StrictTerms:
    """What a call must be admitted and held at when any scope in its chain is
    strict: ``need`` is the worst-case cost (``None`` when the call's output is
    unbounded) and ``hold`` the amount to set aside. The guard computes these
    for every call; the state decides, because only it knows every scope's mode."""

    need: float | None
    hold: float


@dataclass(frozen=True)
class Rejection:
    """Why a scope refused a charge. ``committed`` is spend plus holds.
    ``strict`` is true when the strict terms were the ones applied."""

    scope: str
    kind: str  # "exhausted" | "unpriced" | "unbounded" | "estimate"
    committed: float
    limit: float
    strict: bool = False


@dataclass(frozen=True)
class Admission:
    """The outcome of :meth:`BudgetState.admit`.

    ``scopes`` are the requested scopes that exist in the state; only those
    were checked, held and charged. ``hold_id`` names the hold, or is ``None``
    when nothing was held (no amount, no scope, or a rejection). ``strict`` is
    true when the strict terms were applied. ``windows`` holds the window start
    of each entry of ``scopes``; pass them back to :meth:`BudgetState.settle`
    so a call that settles after its window rolled does not bill the new one.
    """

    rejection: Rejection | None
    hold_id: str | None
    scopes: tuple[str, ...]
    strict: bool = False
    windows: tuple[float, ...] = ()


def evaluate(
    scope: str,
    limit: float | None,
    committed: float,
    need: float,
    *,
    unpriced: bool = False,
    exhausted_check: bool = True,
    unbounded: bool = False,
) -> Rejection | None:
    """The admission rule every backend applies, in this order:

    1. a scope whose committed spend has reached its limit refuses everything;
    2. an unpriced model can't be budgeted, so it is refused (fail closed);
    3. a call with unbounded output can't be given a worst case, so it is
       refused (``unbounded``, only under strict terms);
    4. a charge whose estimate would cross the limit is refused.

    A scope with no limit only tracks spend and never refuses.
    """
    if limit is None:
        return None
    if exhausted_check and committed >= limit:
        return Rejection(scope, "exhausted", committed, limit)
    if unpriced:
        return Rejection(scope, "unpriced", committed, limit)
    if unbounded:
        return Rejection(scope, "unbounded", committed, limit)
    if committed + need > limit:
        return Rejection(scope, "estimate", committed, limit)
    return None


def with_strict(rej: Rejection | None, strict: bool) -> Rejection | None:
    """``rej`` marked as decided under strict terms, when they applied."""
    return replace(rej, strict=True) if rej is not None and strict else rej


def _unique(scopes: Sequence[str]) -> list[str]:
    out: list[str] = []
    for s in scopes:
        if s not in out:
            out.append(s)
    return out


def _major_minor(version: str) -> tuple[int, int] | None:
    parts = version.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


class _Heartbeat:
    """Announces this worker in a shared store and warns about older ones.

    ``write(worker_id, entry)``, ``read()`` (all entries) and ``prune(ids)``
    are backend callbacks. It must never raise or fail a call: every error is
    logged at DEBUG and swallowed.
    """

    def __init__(
        self,
        write: Callable[[str, dict[str, Any]], None],
        read: Callable[[], dict[str, dict[str, Any]]],
        prune: Callable[[list[str]], None],
    ) -> None:
        self._write, self._read, self._prune = write, read, prune
        self.worker_id = uuid.uuid4().hex
        self._last: float | None = None
        self._warned: set[str] = set()
        self._lock = threading.Lock()

    def maybe_beat(self, now: float) -> None:
        try:
            with self._lock:
                if self._last is not None and now - self._last < HEARTBEAT_INTERVAL:
                    return
                self._last = now  # a failing store is retried next interval, not every call
            self._beat(now)
        except Exception as exc:
            log.debug("parry: worker heartbeat failed (%s)", exc)

    def _beat(self, now: float) -> None:
        self._write(
            self.worker_id, {"parry": __version__, "protocol": PROTOCOL_VERSION, "seen": now}
        )
        stale: list[str] = []
        mine = _major_minor(__version__)
        for wid, entry in self._read().items():
            if wid == self.worker_id:
                continue
            if float(entry.get("seen", 0.0)) < now - WORKER_TTL:
                stale.append(wid)
                continue
            old = str(entry.get("parry", ""))
            theirs = _major_minor(old)
            if mine and theirs and theirs < mine and old not in self._warned:
                self._warned.add(old)
                log.warning(
                    "parry: a worker running parry %s shares this state store. "
                    "Budget features added after %s are enforced only once every "
                    "worker is upgraded.",
                    old,
                    old,
                )
        if stale:
            self._prune(stale)


class BudgetState:
    """The interface a budget backend implements. All methods are thread-safe;
    in a shared backend they are also atomic across processes."""

    #: True when several processes see the same budgets (and rate limits).
    shared: bool = False
    #: Capabilities beyond the v1 protocol (see :data:`BUILTIN_FEATURES`).
    features: frozenset[str] = frozenset()
    #: Seconds an in-flight hold lives in a shared store; ``None`` when holds
    #: never expire (in-process state).
    hold_ttl: float | None = None

    def configure(
        self,
        scope: str,
        limit: float | None,
        period: float | None,
        *,
        mode: str | None = None,
        parent: str | None = None,
        ttl: float | None = None,
    ) -> None:
        """Create the scope, or update its limit and period keeping its spend.

        ``mode``, ``parent`` and ``ttl`` of ``None`` keep the stored value
        (``"reserve"``, no parent and no TTL for a new scope). ``parent=""``
        clears the parent. A scope with a ``ttl`` is treated as absent once
        that many seconds pass without a ``configure``, ``admit``, ``settle`` or
        ``resize`` (a stream renewing its hold) touching it. An unknown ``mode`` raises :class:`ValueError`.
        """
        raise NotImplementedError

    def meta(self, scope: str) -> ScopeMeta | None:
        """The scope's mode, parent and TTL, or ``None`` if it is absent."""
        return ScopeMeta() if self.has(scope) else None

    def remove(self, scope: str) -> bool:
        raise NotImplementedError

    def scope_names(self) -> tuple[str, ...]:
        """Names of the scopes that exist, used to measure how deep the scopes
        below a new link go. Optional: a store that cannot list its scopes
        returns ``()`` and descendants are then not counted."""
        return ()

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
        strict: StrictTerms | None = None,
    ) -> Admission:
        """Check ``need`` against every existing scope (in order) and, if all
        accept, hold ``hold`` and charge ``charge`` in each, atomically.

        If ``strict`` is given and any scope found is in ``"strict"`` mode,
        every scope is checked against ``strict.need`` (an unbounded call is
        refused with kind ``"unbounded"`` when ``need`` is ``None``) and held
        at ``strict.hold``, and the result reports ``strict=True``. Otherwise
        ``strict`` is ignored."""
        raise NotImplementedError

    def check(self, scopes: Sequence[str], need: float, own_hold: str | None) -> Rejection | None:
        """Read-only: would spend of ``need`` still fit, counting the caller's
        own hold as headroom it may use? (Mid-stream enforcement.)"""
        raise NotImplementedError

    def resize(self, hold_id: str, amount: float) -> None:
        """Change a hold's amount (a stream outgrew its estimate)."""
        raise NotImplementedError

    def settle(
        self,
        charges: Mapping[str, float],
        release: str | None = None,
        *,
        windows: Mapping[str, float] | None = None,
    ) -> None:
        """Add spend to scopes and drop a hold, in one atomic step, so the
        cost is never uncounted in between.

        ``windows`` maps a scope to the window start :meth:`admit` reported. A
        scope whose current window starts later than that gets no charge,
        because the window the call was admitted in has closed. The hold is
        still released."""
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

    def protocol(self) -> int:
        """The state-store protocol version this worker speaks."""
        return PROTOCOL_VERSION

    def workers(self) -> dict[str, dict[str, Any]]:
        """Live heartbeat entries ``{worker_id: {"parry", "protocol", "seen"}}``."""
        return {}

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

    __slots__ = ("limit", "period", "spent", "held", "_start", "mode", "parent", "ttl", "touched")

    def __init__(self, limit: float | None, period: float | None, now: float) -> None:
        self.limit = limit
        self.period = period
        self.spent = 0.0
        self.held = 0.0
        self._start = now
        self.mode = "reserve"
        self.parent: str | None = None
        self.ttl: float | None = None
        self.touched = now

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
    features = BUILTIN_FEATURES

    def __init__(self) -> None:
        self._scopes: dict[str, _Scope] = {}
        self._holds: dict[str, tuple[tuple[str, ...], float]] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def _get(self, name: str, now: float) -> _Scope | None:
        """The live scope, or ``None``. A TTL scope idle for ``ttl`` seconds is
        deleted here, lazily. Caller holds the lock."""
        s = self._scopes.get(name)
        if s is not None and s.ttl is not None and now - s.touched >= s.ttl:
            del self._scopes[name]
            return None
        return s

    def configure(
        self,
        scope: str,
        limit: float | None,
        period: float | None,
        *,
        mode: str | None = None,
        parent: str | None = None,
        ttl: float | None = None,
    ) -> None:
        if limit is not None and limit < 0:
            raise ValueError("budget limit must be >= 0")
        check_meta_args(mode, ttl)
        now = time.monotonic()
        with self._lock:
            s = self._get(scope, now)
            if s is None:
                s = self._scopes[scope] = _Scope(limit, period, now)
            else:
                s.limit = limit
                if s.period != period:
                    s.period = period
                    s._start = now
            if mode is not None:
                s.mode = mode
            if parent is not None:
                s.parent = parent or None
            if ttl is not None:
                s.ttl = float(ttl)
            s.touched = now

    def meta(self, scope: str) -> ScopeMeta | None:
        now = time.monotonic()
        with self._lock:
            s = self._get(scope, now)
            return None if s is None else ScopeMeta(s.mode, s.parent, s.ttl)

    def scope_names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._scopes)

    def remove(self, scope: str) -> bool:
        with self._lock:
            return self._get(scope, time.monotonic()) is not None and (
                self._scopes.pop(scope, None) is not None
            )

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
            s = self._get(scope, now)
            if s is None:
                return None
            s.roll(now)
            return s.limit, s.spent, s.held

    def has(self, scope: str | None) -> bool:  # hot path: no rolling needed
        if scope is None:
            return False
        with self._lock:
            return self._get(scope, time.monotonic()) is not None

    def admit(
        self,
        scopes: Sequence[str],
        need: float,
        *,
        hold: float = 0.0,
        charge: float = 0.0,
        unpriced: bool = False,
        exhausted_check: bool = True,
        strict: StrictTerms | None = None,
    ) -> Admission:
        now = time.monotonic()
        with self._lock:
            live = {s: self._get(s, now) for s in _unique(scopes)}
            found = [s for s, sc in live.items() if sc is not None]
            strict_on = strict is not None and any(self._scopes[n].mode == "strict" for n in found)
            unbounded = False
            if strict is not None and strict_on:
                hold = strict.hold
                if strict.need is None:
                    unbounded = True
                else:
                    need = strict.need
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
                    unbounded=unbounded,
                )
                if rej is not None:
                    return Admission(with_strict(rej, strict_on), None, tuple(found), strict_on)
            for name in found:
                s = self._scopes[name]
                s.held += hold
                s.spent += charge
                s.touched = now
            hold_id = None
            if hold > 0 and found:
                hold_id = str(next(self._ids))
                self._holds[hold_id] = (tuple(found), hold)
            windows = tuple(self._scopes[n]._start for n in found)
            return Admission(None, hold_id, tuple(found), strict_on, windows)

    def check(self, scopes: Sequence[str], need: float, own_hold: str | None) -> Rejection | None:
        now = time.monotonic()
        with self._lock:
            own_scopes, own = self._holds.get(own_hold, ((), 0.0)) if own_hold else ((), 0.0)
            for name in _unique(scopes):
                s = self._get(name, now)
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
            now = time.monotonic()
            for name in names:
                s = self._scopes.get(name)
                if s is not None:
                    s.held = max(0.0, s.held + amount - old)
                    s.touched = now  # a stream still running keeps its TTL scope alive
            self._holds[hold_id] = (names, amount)

    def settle(
        self,
        charges: Mapping[str, float],
        release: str | None = None,
        *,
        windows: Mapping[str, float] | None = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            for name, amount in charges.items():
                s = self._get(name, now)
                if s is not None:
                    s.touched = now
                    if amount:
                        s.roll(now)
                        if windows is not None and s._start > windows.get(name, s._start):
                            continue  # admitted in a window that has since closed
                        s.spent += amount
            if release is not None:
                entry = self._holds.pop(release, None)
                if entry is not None:
                    names, amount = entry
                    for name in names:
                        s = self._get(name, now)
                        if s is not None:
                            s.touched = now
                            s.held = max(0.0, s.held - amount)

    def acquire(
        self, key: str, rpm: int | None, tpm: int | None, burst: int | None, tokens: int
    ) -> float:
        raise NotImplementedError("the in-process guard uses the native rate limiter")
