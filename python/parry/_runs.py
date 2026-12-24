"""Nested budgets: scopes with parents, and runs.

A scope may name a *parent*. A call under the scope is checked against, and
charged to, the scope and every ancestor in one atomic state call, so a parent
refuses a call even when the child has room.

A *run* is an ephemeral scope (``run:<id>``) opened with ``guard.run(...)``.
Its parent is the scope that was active when it opened, and it disappears after
``ttl`` seconds without a call. Its id can be handed to another process, which
re-enters the same run with ``guard.run(join=id)``. A run is a ceiling, not a
carve-out: opening one sets nothing aside in its parent.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import Token
from typing import TYPE_CHECKING, Any, Literal

from ._budget import BudgetState, period_seconds
from ._errors import RunLimitExceeded

if TYPE_CHECKING:
    from ._guard import Parry

log = logging.getLogger("parry")

#: Prefix of every run's scope name.
RUN_PREFIX = "run:"
#: Longest chain (a scope plus its ancestors) that is followed.
MAX_CHAIN_DEPTH = 8
#: A run's call and time limits live in two more scopes of the same store, so
#: workers that join it share them: ``:calls`` is a budget counted in calls, and
#: the limit of ``:deadline`` is the wall-clock time the run ends.
_CALLS = ":calls"
_DEADLINE = ":deadline"
#: A run whose tenant this process can't tell (joined, with no budgeted parent).
_UNKNOWN = "\x00unknown"
#: Between a run's scope and an agent's name: ``run:<id>:agent:<name>``.
_AGENT = ":agent:"
#: How much longer than the run those two are kept. Only calls refresh them,
#: while a long stream keeps the run itself alive.
_LIMIT_GRACE = 86_400.0


def split_scope(scope: str | None) -> tuple[str | None, str | None]:
    """``(run id, agent name)`` of a scope name, ``None`` for what it isn't."""
    if scope is None or not scope.startswith(RUN_PREFIX):
        return None, None
    run_id, _, agent = scope[len(RUN_PREFIX) :].partition(_AGENT)
    return run_id, agent or None


#: Seconds a scope's chain is cached on a shared state, so a call does not read
#: the store's metadata every time. In-process states are never cached.
META_TTL = 5.0


def cache_tenant(guard: Parry, scope: str | None) -> str | None:
    """Whose cache entries a call under ``scope`` may use, or ``None`` when no
    tenant is involved. A run is not a tenant: runs of one tenant share, and so do
    runs opened under no tenant. A run whose tenant is unknown shares with nobody."""
    run_id, _ = split_scope(scope)
    if run_id is None:
        return scope
    for run in reversed(guard._runs_var.get()):
        if run.id == run_id:
            return RUN_PREFIX + run_id if run.tenant == _UNKNOWN else run.tenant
    return RUN_PREFIX + run_id


def _walk(state: BudgetState, scope: str) -> tuple[tuple[str, ...], bool]:
    """``(chain, strict)`` for ``scope``: the scope, then each parent, stopping
    on a repeat or at ``MAX_CHAIN_DEPTH``. ``strict`` is true when any scope in
    the chain is strict. A scope with no stored metadata ends the walk."""
    names = [scope]
    strict = False
    cur = scope
    while True:
        meta = state.meta(cur)
        if meta is None:
            break
        strict = strict or meta.mode == "strict"
        parent = meta.parent
        if not parent or parent in names or len(names) >= MAX_CHAIN_DEPTH:
            break
        names.append(parent)
        cur = parent
    return tuple(names), strict


class _ChainCache:
    """The chain of scopes a call is checked against, per scope name."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[float, tuple[str, ...], bool]] = {}

    def _lookup(self, state: BudgetState, scope: str) -> tuple[tuple[str, ...], bool]:
        if "meta" not in state.features:
            return (scope,), False
        ttl = META_TTL
        cacheable = state.shared and ttl > 0
        now = time.monotonic()
        if cacheable:
            with self._lock:
                hit = self._entries.get(scope)
            if hit is not None and hit[0] > now:
                return hit[1], hit[2]
        found = _walk(state, scope)
        if cacheable:
            with self._lock:
                self._entries[scope] = (now + ttl, *found)
        return found

    def chain(self, state: BudgetState, scope: str) -> tuple[str, ...]:
        """``scope`` followed by its parents, nearest first."""
        return self._lookup(state, scope)[0]

    def is_strict(self, state: BudgetState, scope: str | None) -> bool:
        """True when any scope in ``scope``'s chain is in strict mode."""
        return scope is not None and self._lookup(state, scope)[1]

    def exists(self, state: BudgetState, scope: str) -> bool:
        """False once an ephemeral scope has expired. As fresh as the chain."""
        if state.shared and len(self.chain(state, scope)) > 1:
            return True
        return state.has(scope)

    def invalidate(self) -> None:
        with self._lock:
            self._entries.clear()


def _depth_below(state: BudgetState, scope: str) -> int:
    """Levels of existing scopes below ``scope`` (0 when it has no children)."""
    kids: dict[str, list[str]] = {}
    for name in state.scope_names():
        if name == scope:
            continue
        meta = state.meta(name)
        if meta is not None and meta.parent:
            kids.setdefault(meta.parent, []).append(name)
    depth, seen, frontier = 0, {scope}, [scope]
    while frontier:
        frontier = [c for p in frontier for c in kids.get(p, ()) if c not in seen]
        seen.update(frontier)
        depth += bool(frontier)
    return depth


def check_parent(state: BudgetState, scope: str, parent: str) -> None:
    """Raise ``ValueError`` unless ``parent`` can become ``scope``'s parent: it
    must differ from ``scope``, already exist, not lead back to ``scope``, and
    keep every chain through ``scope`` within ``MAX_CHAIN_DEPTH`` levels (the
    ancestors above it plus the scopes already below it), since ancestors past
    that are never checked or charged.
    Reads the store directly (no cache)."""
    if parent == scope:
        raise ValueError(f"parry: budget {scope!r} cannot be its own parent")
    # Only an existing scope can have children (a parent must exist before it is
    # linked), so a new scope, such as every run, skips the descendant scan.
    existed = state.has(scope)
    if not state.has(parent):
        raise ValueError(f"parry: unknown budget parent {parent!r}; set its budget first")
    path = [scope, parent]
    cur = parent
    while True:
        if len(path) > MAX_CHAIN_DEPTH:
            raise ValueError(
                f"parry: budget chain too deep: {scope!r} would have more than "
                f"{MAX_CHAIN_DEPTH} levels ({' -> '.join(path[:MAX_CHAIN_DEPTH])} -> ...)"
            )
        meta = state.meta(cur)
        nxt = meta.parent if meta is not None else None
        if not nxt:
            break
        path.append(nxt)
        if nxt == scope:
            raise ValueError("parry: budget parent cycle: " + " -> ".join(path))
        cur = nxt
    below = _depth_below(state, scope) if existed else 0
    if below and len(path) + below > MAX_CHAIN_DEPTH:
        raise ValueError(
            f"parry: budget chain too deep: linking {scope!r} to {parent!r} would give its "
            f"deepest descendant {len(path) + below} levels, more than {MAX_CHAIN_DEPTH}"
        )


def configure_budget(
    guard: Parry,
    scope: str,
    limit: float,
    period: str | float | None,
    mode: str | None,
    parent: str | None,
) -> None:
    """The body of ``Parry.set_budget``. ``mode`` and ``parent`` of ``None``
    keep what is stored; ``parent=""`` clears the link."""
    state = guard._state
    seconds = period_seconds(period)
    kw: dict[str, Any] = {}
    if mode is not None:
        guard._check_mode(mode)
        kw["mode"] = mode
    if parent is not None:
        kw["parent"] = parent
    if kw and "meta" not in state.features:
        raise ValueError("this state backend does not store budget modes or parents")
    if parent:
        check_parent(state, scope, parent)
    state.configure(scope, limit, seconds, **kw)
    if parent is not None or mode is not None:
        guard._chains.invalidate()


class Run:
    """An ephemeral budget scope. Use it as a context manager (sync or async)
    to make it the active scope; ``id`` can be passed to another process, which
    joins with ``guard.run(join=id)``. Create it with :meth:`Parry.run`."""

    def __init__(
        self,
        guard: Parry,
        run_id: str,
        budget: float | None,
        parent: str | None,
        max_calls: int | None = None,
        deadline: float | None = None,
        max_seconds: float | None = None,
        ttl: float | None = None,
    ) -> None:
        self._guard = guard
        self.ttl = ttl if ttl is not None else guard.run_ttl
        self._spans: list[tuple[Any, Any, Any]] = []  # open telemetry spans, innermost last
        self._agents: dict[str, float | None] = {}  # agents seen here, and their caps
        self._tokens: list[tuple[Token[str | None], Token[tuple[Run, ...]]]] = []
        self.max_calls = max_calls
        self.max_seconds = max_seconds
        self.deadline = deadline  # time.time() at which the run ends
        self.id = run_id
        self.scope = RUN_PREFIX + run_id
        self.budget = budget
        self.parent = parent
        self.tenant: str | None = _UNKNOWN  # the scope around the run that isn't a run

    @classmethod
    def open(
        cls,
        guard: Parry,
        budget: float | None,
        join: str | None,
        ttl: float | None,
        max_calls: int | None = None,
        max_seconds: float | None = None,
        mode: Literal["reserve", "strict"] | None = None,
    ) -> Run:
        """Start a new run (``join=None``) or re-enter an existing one."""
        state = guard._state
        if budget is not None and join is not None:
            raise ValueError("parry: pass either a budget or join=, not both")
        if join is not None and (max_calls is not None or max_seconds is not None):
            raise ValueError("parry: a joined run keeps the limits it was opened with")
        if join is not None and mode is not None:
            raise ValueError("parry: a joined run keeps the mode it was opened with")
        if mode is not None:
            guard._check_mode(mode)
        if max_calls is not None and (isinstance(max_calls, bool) or max_calls < 1):
            raise ValueError("max_calls must be at least 1")
        if max_seconds is not None and max_seconds <= 0:
            raise ValueError("max_seconds must be > 0")
        if "meta" not in state.features:
            raise ValueError("this state backend does not support runs")
        if join is not None:
            scope = RUN_PREFIX + join.removeprefix(RUN_PREFIX)
            meta, status = state.meta(scope), state.status(scope)
            if meta is None or status is None:
                raise ValueError(f"parry: unknown or expired run {join!r}")
            calls, ends = state.status(scope + _CALLS), state.status(scope + _DEADLINE)
            run = cls(
                guard,
                scope[len(RUN_PREFIX) :],
                status[0],
                meta.parent,
                int(calls[0]) if calls and calls[0] else None,
                ends[0] if ends else None,
                ttl=meta.ttl,
            )
            above = (s for s in _walk(state, scope)[0] if not s.startswith(RUN_PREFIX))
            run.tenant = next(above, _UNKNOWN)
            return run
        active = guard._active_scope()
        parent = active if state.has(active) else None
        run_id = uuid.uuid4().hex
        if parent is not None:
            check_parent(state, RUN_PREFIX + run_id, parent)  # refuses an over-deep chain
        ttl_s = ttl if ttl is not None else guard.run_ttl
        state.configure(RUN_PREFIX + run_id, budget, None, mode=mode, parent=parent, ttl=ttl_s)
        deadline = None
        if max_calls is not None:
            state.configure(
                RUN_PREFIX + run_id + _CALLS, float(max_calls), None, ttl=ttl_s + _LIMIT_GRACE
            )
        if max_seconds is not None:
            deadline = time.time() + max_seconds
            state.configure(
                RUN_PREFIX + run_id + _DEADLINE,
                deadline,
                None,
                ttl=ttl_s + max_seconds + _LIMIT_GRACE,
            )
        run = cls(guard, run_id, budget, parent, max_calls, deadline, max_seconds, ttl_s)
        run.tenant = cache_tenant(guard, active)
        return run

    def admit_call(self) -> None:
        """Count one call against the run, or raise :class:`RunLimitExceeded`."""
        if not self._guard._chains.exists(self._guard._state, self.scope):
            # An expired scope checks nothing, and its link to the tenant above
            # it is gone too. Going on would spend outside every budget.
            self._guard._count("run_limit_stops")
            raise RunLimitExceeded(self.id, "expired", self.ttl)
        if self.deadline is not None and time.time() >= self.deadline:
            self._guard._count("run_limit_stops")
            shown = self.max_seconds if self.max_seconds is not None else self.deadline
            raise RunLimitExceeded(self.id, "max_seconds", shown)
        if self.max_calls is not None:
            adm = self._guard._state.admit(
                [self.scope + _CALLS], 1.0, charge=1.0, exhausted_check=False
            )
            if adm.rejection is not None:
                self._guard._count("run_limit_stops")
                raise RunLimitExceeded(self.id, "max_calls", self.max_calls)

    @property
    def calls_remaining(self) -> int | None:
        """Calls left under ``max_calls``, across every worker in the run, or
        ``None`` if it has no such limit."""
        if self.max_calls is None:
            return None
        return int(self._guard._state.available(self.scope + _CALLS) or 0)

    @property
    def seconds_remaining(self) -> float | None:
        """Seconds left under ``max_seconds``, or ``None`` if it has no such limit."""
        return None if self.deadline is None else max(self.deadline - time.time(), 0.0)

    @contextmanager
    def agent(self, name: str, max_usd: float | None = None) -> Iterator[None]:
        """Bill the calls in this block to agent ``name`` as well as the run.
        ``max_usd`` caps the agent. See :meth:`by_agent`."""
        token = self._guard._scope_var.set(self._agent_scope(name, max_usd))
        try:
            yield
        finally:
            self._guard._scope_var.reset(token)

    def _enter_agent(self, name: str, max_usd: float | None = None) -> None:
        """:meth:`agent` for a framework hook that is called right before a model
        call and has no matching "after": the next agent replaces this one, and
        leaving the run restores the scope from before it."""
        self._guard._scope_var.set(self._agent_scope(name, max_usd))

    def _agent_scope(self, name: str, max_usd: float | None) -> str:
        """The scope of one agent, a child of the run, created on first use."""
        if not name:
            raise ValueError("an agent needs a name")
        if max_usd is not None and max_usd < 0:
            raise ValueError("max_usd must be >= 0")
        guard, scope = self._guard, self.scope + _AGENT + name
        known = name in self._agents
        cap = max_usd if max_usd is not None else self._agents.get(name)
        if known and cap == self._agents[name] and guard._chains.exists(guard._state, scope):
            return scope
        state = guard._state
        if not known:
            check_parent(state, scope, self.scope)
            stored = state.status(scope)  # another worker may have set the cap
            if cap is None and stored is not None:
                cap = stored[0]
        state.configure(
            scope,
            cap,
            None,
            mode="strict" if self._strict() else None,
            parent=self.scope,
            ttl=self.ttl + _LIMIT_GRACE,
        )
        guard._chains.invalidate()
        self._agents[name] = cap
        return scope

    def _strict(self) -> bool:
        meta = self._guard._state.meta(self.scope)
        return meta is not None and meta.mode == "strict"

    def by_agent(self) -> dict[str, float]:
        """Dollars spent per agent named in this run by this process (the
        figures include what other workers spent under the same names). Spend
        under no agent is the rest of :attr:`spent`."""
        state = self._guard._state
        return {name: state.spent(self.scope + _AGENT + name) for name in self._agents}

    @property
    def spent(self) -> float:
        """Dollars this run has spent (0.0 once it has expired)."""
        return self._guard._state.spent(self.scope)

    @property
    def remaining(self) -> float | None:
        """Dollars left under this run's own limit, or ``None`` if it has none."""
        return self._guard._state.available(self.scope)

    def __enter__(self) -> Run:
        if not self._guard._state.has(self.scope):
            raise ValueError(f"parry: run {self.id} has expired")
        runs = self._guard._runs_var
        self._tokens.append((self._guard._scope_var.set(self.scope), runs.set((*runs.get(), self))))
        for observer in self._guard._run_observers:
            observer.run_started(self)
        return self

    def __exit__(self, *exc: object) -> None:
        for observer in reversed(self._guard._run_observers):
            observer.run_ended(self, exc[1] if len(exc) > 1 else None)
        scope, runs = self._tokens.pop()
        self._guard._runs_var.reset(runs)
        self._guard._scope_var.reset(scope)

    async def __aenter__(self) -> Run:
        return self.__enter__()

    async def __aexit__(self, *exc: object) -> None:
        self.__exit__(*exc)

    def __repr__(self) -> str:
        return f"Run(id={self.id!r}, budget={self.budget}, parent={self.parent!r})"
