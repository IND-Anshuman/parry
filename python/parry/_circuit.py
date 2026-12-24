"""The loop breaker: stops a runaway agent that repeats one request or keeps
hammering a failing provider.

Rules are set per budget scope (or as a default for every scope) with
``guard.set_circuit``. State lives in this process only, so each worker of a
fleet counts for itself. All timing uses ``time.monotonic``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ._errors import LoopDetected

if TYPE_CHECKING:
    from ._guard import Parry

log = logging.getLogger("parry")

MAX_KEYS = 10_000  # distinct request identities tracked per scope (LRU)


@dataclass(frozen=True)
class CircuitRule:
    max_identical_calls: int | None
    max_consecutive_errors: int | None
    window: float
    cooldown: float


@dataclass
class _ScopeState:
    # request identity -> times of the identical calls still inside the window
    seen: OrderedDict[str, deque[float]] = field(default_factory=OrderedDict)
    errors: int = 0  # consecutive provider errors
    open_until: float | None = None  # set while the error circuit is open


class Circuits:
    """Rules and counters for the loop breaker. Safe to call from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rules: dict[str | None, CircuitRule] = {}  # None is the default rule
        self._state: dict[str | None, _ScopeState] = {}
        self.active = False  # False while no rule is set, so calls skip all of this

    # --- rules --------------------------------------------------------------

    def set_rule(self, scope: str | None, rule: CircuitRule) -> None:
        with self._lock:
            self._rules[scope] = rule
            self.active = True

    def remove(self, scope: str | None) -> bool:
        with self._lock:
            found = self._rules.pop(scope, None) is not None
            self._state.pop(scope, None)
            self.active = bool(self._rules)
            return found

    def reset(self, scope: str | None = None) -> None:
        """Forget the counters (not the rules) of ``scope``, or of every scope."""
        with self._lock:
            if scope is None:
                self._state.clear()
            else:
                self._state.pop(scope, None)

    def _rule(self, scope: str | None) -> CircuitRule | None:
        return self._rules.get(scope) or self._rules.get(None)

    # --- per call -----------------------------------------------------------

    def before(self, scope: str | None, key: str | None) -> None:
        """Raise :class:`LoopDetected` if this call would continue a loop."""
        with self._lock:
            rule = self._rule(scope)
            if rule is None:
                return
            st = self._state.setdefault(scope, _ScopeState())
            now = time.monotonic()
            limit = rule.max_consecutive_errors
            probe = False
            if limit is not None and st.open_until is not None:
                if now < st.open_until:
                    raise LoopDetected(scope, "consecutive_errors", st.errors, limit)
                probe = True  # cooldown over: this call is the half-open probe
            cap = rule.max_identical_calls
            if cap is not None and key is not None:
                times = st.seen.get(key)
                if times is None:
                    times = st.seen[key] = deque()
                    if len(st.seen) > MAX_KEYS:
                        st.seen.popitem(last=False)
                else:
                    st.seen.move_to_end(key)
                while times and now - times[0] >= rule.window:
                    times.popleft()
                if len(times) >= cap:
                    raise LoopDetected(scope, "identical_calls", len(times) + 1, cap)
                times.append(now)
            if probe:
                # Other calls stay blocked until the probe reports, or for another
                # cooldown if it never does (e.g. it was answered from the cache).
                st.open_until = now + rule.cooldown

    def on_error(self, scope: str | None) -> None:
        """A provider error ended a call."""
        if not self.active:
            return
        with self._lock:
            rule = self._rule(scope)
            limit = rule.max_consecutive_errors if rule else None
            if rule is None or limit is None:
                return
            st = self._state.setdefault(scope, _ScopeState())
            st.errors += 1
            if st.errors >= limit:
                st.open_until = time.monotonic() + rule.cooldown
                log.warning(
                    "parry: circuit open for scope %r after %d consecutive errors", scope, st.errors
                )

    def on_success(self, scope: str | None) -> None:
        """A call got a response: the error streak ends and the circuit closes."""
        if not self.active:
            return
        with self._lock:
            st = self._state.get(scope)
            if st is not None:
                st.errors = 0
                st.open_until = None


class CircuitMixin:
    """The public loop-breaker methods of :class:`~parry.Parry`."""

    _circuits: Circuits

    def set_circuit(
        self,
        scope: str | None = None,
        *,
        max_identical_calls: int | None = None,
        max_consecutive_errors: int | None = None,
        window: float = 300.0,
        cooldown: float = 60.0,
    ) -> Parry:
        """Stop runaway loops with a circuit breaker for ``scope``.

        ``max_identical_calls``: the next identical request inside ``window``
        seconds raises :class:`~parry.LoopDetected`. Cache hits count.
        ``max_consecutive_errors``: after this many provider errors in a row
        the circuit opens and every call raises for ``cooldown`` seconds; then
        one call is let through, and its success closes the circuit while its
        failure reopens it. Errors parry raises itself (budget, rate limit)
        are not provider errors.

        ``scope=None`` sets the default rule for every scope without its own;
        a scope's own rule replaces the default entirely. Limits must be at
        least 1 (``None`` leaves that check off). The state is per process.
        """
        for name, value in (
            ("max_identical_calls", max_identical_calls),
            ("max_consecutive_errors", max_consecutive_errors),
        ):
            if value is not None and (isinstance(value, bool) or value < 1):
                raise ValueError(f"{name} must be at least 1")
        if window <= 0:
            raise ValueError("window must be > 0 seconds")
        if cooldown < 0:
            raise ValueError("cooldown must be >= 0 seconds")
        self._circuits.set_rule(
            scope, CircuitRule(max_identical_calls, max_consecutive_errors, window, cooldown)
        )
        return self  # type: ignore[return-value]

    def remove_circuit(self, scope: str | None = None) -> bool:
        """Drop the circuit rule of ``scope`` (``None``: the default rule).
        Returns True if one was set."""
        return self._circuits.remove(scope)

    def reset_circuit(self, scope: str | None = None) -> None:
        """Forget what the breaker has counted for ``scope``, closing its
        circuit. With no argument, every scope is reset. Rules stay."""
        self._circuits.reset(scope)
