"""Budget alerts: a callback (or a log line) before a budget runs out."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._budget import GLOBAL
from ._errors import StateUnavailable
from ._stats import usd

if TYPE_CHECKING:
    from ._guard import Parry

log = logging.getLogger("parry")

DEFAULT_THRESHOLDS = (0.5, 0.75, 0.9)
_MAX_SCOPES = 10_000  # scopes whose last alert is remembered, per alert


@dataclass(frozen=True)
class BudgetAlert:
    """A budget crossed a threshold. ``scope`` is ``None`` for the guard-wide
    ``max_cost_usd``."""

    scope: str | None
    threshold: float  # the fraction crossed, e.g. 0.75
    spent_usd: float
    limit_usd: float

    @property
    def remaining_usd(self) -> float:
        return max(self.limit_usd - self.spent_usd, 0.0)


def log_alert(alert: BudgetAlert) -> None:
    """The callback used when none is given: a warning on the ``parry`` logger."""
    where = f"scope {alert.scope!r}" if alert.scope is not None else "max_cost_usd"
    log.warning(
        "parry: budget %s is %.0f%% spent (%s of %s)",
        where,
        100 * alert.spent_usd / alert.limit_usd,
        usd(alert.spent_usd),
        usd(alert.limit_usd),
    )


class _Rule:
    def __init__(
        self,
        callback: Callable[[BudgetAlert], Any],
        thresholds: tuple[float, ...],
        scope: str | None,
    ) -> None:
        self.callback = callback
        self.thresholds = thresholds
        self.scope = scope
        self._reached: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    def crossed(self, name: str, fraction: float) -> float | None:
        """The threshold to report now, or None. Falling back below one (a new
        period, a raised limit) arms it again."""
        now = max((t for t in self.thresholds if fraction >= t - 1e-9), default=0.0)
        with self._lock:
            before = self._reached.get(name, 0.0)
            self._reached[name] = now
            self._reached.move_to_end(name)
            if len(self._reached) > _MAX_SCOPES:
                self._reached.popitem(last=False)
        return now if now > before else None


class AlertMixin:
    """The alert methods of :class:`~parry.Parry`."""

    _alerts: list[_Rule]
    _state: Any

    def add_budget_alert(
        self,
        callback: Callable[[BudgetAlert], Any] | None = None,
        *,
        thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
        scope: str | None = None,
    ) -> Parry:
        """Call ``callback(alert)`` when a budget's spend crosses a threshold.

        ``thresholds`` are fractions of the limit. Without a ``callback`` parry
        logs a warning. ``scope`` limits the alert to one budget; by default it
        watches every budget, the guard-wide one and runs included.

        Each threshold fires once per budget period and per process, right after
        the call that crossed it; one call that crosses several reports only the
        highest. The callback runs on the calling thread, so keep it short. Its
        errors are logged, never raised. On a shared ``state=`` each billed call
        costs one extra read per budget.
        """
        levels = tuple(sorted(set(thresholds)))
        if not levels or levels[0] <= 0 or levels[-1] > 1:
            raise ValueError("thresholds must be fractions above 0 and up to 1")
        self._alerts.append(_Rule(callback or log_alert, levels, scope))
        return self  # type: ignore[return-value]

    def remove_budget_alerts(self) -> None:
        """Drop every budget alert."""
        self._alerts.clear()

    def _check_alerts(self, names: Iterable[str]) -> None:
        """Look at the budgets a charge just went to."""
        if not self._alerts:
            return
        for name in names:
            rules = [r for r in self._alerts if r.scope is None or r.scope == name]
            if not rules:
                continue
            try:
                status = self._state.status(name)
            except StateUnavailable as exc:
                log.warning("%s", exc)
                return
            if status is None or not status[0]:
                continue
            limit, spent = status[0], status[1]
            for rule in rules:
                threshold = rule.crossed(name, spent / limit)
                if threshold is None:
                    continue
                shown = None if name == GLOBAL else name
                try:
                    rule.callback(BudgetAlert(shown, threshold, spent, limit))
                except Exception as exc:  # an alert must never break a call
                    log.warning("parry: budget alert callback raised (%s)", exc)
