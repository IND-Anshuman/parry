"""Exceptions raised by parry."""

from __future__ import annotations

from typing import Literal

from ._budget import GLOBAL


class ParryError(Exception):
    """Base class for every error parry raises on its own behalf."""


class BudgetExceeded(ParryError):
    """Raised *before* a request is sent when it would push spend past a budget.
    ``scope`` names the budget that refused it (a tenant, a run, an agent in a
    run), or is ``None`` for the guard-wide ``max_cost_usd``."""

    scope: str | None = None

    def __init__(
        self,
        spent_usd: float,
        limit_usd: float,
        estimate_usd: float = 0.0,
        model: str = "",
        scope: str | None = None,
    ):
        self.scope = scope
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd
        self.estimate_usd = estimate_usd
        self.model = model
        detail = f" (next call to {model} estimated at ${estimate_usd:.6f})" if model else ""
        where = f" in scope {scope!r}" if scope is not None else ""
        super().__init__(
            f"parry budget exceeded{where}: spent ${spent_usd:.6f} of ${limit_usd:.6f}{detail}"
        )


class UnpricedModel(BudgetExceeded):
    """Raised *before* a request when ``max_cost_usd`` is set but the model has
    no known price, so parry cannot tell whether the call fits the budget.

    parry fails closed rather than let an unbudgetable call through: an unpriced
    model would otherwise be charged $0 and silently bypass the limit. Register
    a price with ``guard.set_pricing(model, ...)``, or pass ``on_unpriced="ignore"``
    to allow these calls (they are still tracked as unpriced and charged $0).

    It subclasses :class:`BudgetExceeded` so existing ``except BudgetExceeded``
    handlers catch it too.
    """

    def __init__(self, model: str, spent_usd: float, limit_usd: float):
        self.model = model
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd
        self.estimate_usd = 0.0
        # Skip BudgetExceeded's "spent/limit" phrasing; this is a different cause.
        ParryError.__init__(
            self,
            f"parry: no pricing for model {model!r}, so its cost cannot be counted "
            f"toward the ${limit_usd:.6f} budget (${spent_usd:.6f} spent so far). "
            f"Register it with set_pricing(), or pass on_unpriced='ignore' to allow it.",
        )


class UnboundedOutput(BudgetExceeded):
    """Raised *before* a request when a strict budget applies but the call has
    no output bound: it sets no ``max_tokens`` and parry does not know the
    model's maximum output, so no worst-case cost can be held for it.

    Pass ``max_tokens`` on the call, or tell parry the model's limit with
    ``guard.set_pricing(model, ..., max_output_tokens=...)``. It subclasses
    :class:`BudgetExceeded`, so existing handlers catch it too.
    """

    def __init__(self, model: str, scope: str, spent_usd: float, limit_usd: float):
        shown = "max_cost_usd" if scope == GLOBAL else scope
        self.model = model
        self.scope = shown
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd
        self.estimate_usd = 0.0
        ParryError.__init__(
            self,
            f"parry: the budget {shown!r} is strict (${spent_usd:.6f} of ${limit_usd:.6f} "
            f"committed), but this call to {model!r} has no output bound, so its worst-case "
            f"cost is unknown. Pass max_tokens, or set the model's limit with "
            f"guard.set_pricing({model!r}, ..., max_output_tokens=...).",
        )


class LoopDetected(ParryError):
    """Raised *before* a request when the loop breaker (``guard.set_circuit``)
    sees a runaway agent: the same request sent more than ``max_identical_calls``
    times inside the window (``reason="identical_calls"``), or the provider
    failing ``max_consecutive_errors`` times in a row (``reason="consecutive_errors"``).

    It is not a :class:`BudgetExceeded`: it stops a loop whatever it costs.
    ``scope`` is the budget scope the call ran under (``None`` for none),
    ``count`` is how many times the condition has been seen, ``limit`` the
    configured maximum.
    """

    def __init__(
        self,
        scope: str | None,
        reason: Literal["identical_calls", "consecutive_errors"],
        count: int,
        limit: int,
    ):
        self.scope = scope
        self.reason = reason
        self.count = count
        self.limit = limit
        where = f" in scope {scope!r}" if scope is not None else ""
        if reason == "identical_calls":
            what = f"the same request was sent {count} times (limit {limit})"
        else:
            what = f"the provider failed {count} calls in a row (limit {limit})"
        super().__init__(f"parry loop detected{where}: {what}")


class RunLimitExceeded(ParryError):
    """Raised *before* a request when a run (``guard.run(max_calls=...,
    max_seconds=...)``) has made all its calls or used up its time.

    It is not a :class:`BudgetExceeded`: the run stops whatever it has cost.
    ``reason`` is ``"max_calls"`` or ``"max_seconds"`` and ``limit`` the
    configured value. ``"expired"`` means the run saw no call for ``ttl``
    seconds, so its budget is gone and nothing could check the call.
    """

    def __init__(
        self, run_id: str, reason: Literal["max_calls", "max_seconds", "expired"], limit: float
    ):
        self.run_id = run_id
        self.reason = reason
        self.limit = limit
        if reason == "expired":
            super().__init__(
                f"parry run {run_id} has expired after {limit:g} idle seconds; open a new "
                f"one, or pass a longer ttl"
            )
            return
        what = f"{limit:g} calls" if reason == "max_calls" else f"{limit:g} seconds"
        super().__init__(f"parry run {run_id} stopped: its limit of {what} is reached")


class NotGuarded(ParryError):
    """Raised by ``install(strict=True)`` when an installed SDK can't be hooked,
    so its calls would reach the provider without budget or rate limits.
    ``providers`` names the SDKs."""

    def __init__(self, providers: tuple[str, ...]):
        self.providers = providers
        super().__init__(
            f"parry: installed but not hookable (unsupported SDK version?): "
            f"{', '.join(providers)}. Opt a provider out with install({providers[0]}=False), or "
            f"guard its client with parry.http_client()."
        )


class RateLimited(ParryError):
    """Raised when parry's own rate limiter refuses a request.

    With ``on_rate_limit="wait"`` (the default) this only happens when no slot
    frees up within ``max_wait`` seconds; with ``on_rate_limit="raise"`` it
    happens as soon as the bucket is empty.
    """

    def __init__(self, provider: str, model: str, retry_after: float):
        self.provider = provider
        self.model = model
        self.retry_after = retry_after
        super().__init__(
            f"parry rate limit reached for {provider}:{model}; next slot in {retry_after:.3f}s"
        )


class StateUnavailable(ParryError):
    """Raised before a request when the shared state store (SQLite or Redis
    behind ``Parry(state=...)``) can't be reached to admit it.

    parry fails closed: without the store it can't tell whether the call fits a
    shared budget or rate limit, so it doesn't send it. Bookkeeping *after* a
    call (charging its cost) only logs a warning, since the call already ran.
    """
