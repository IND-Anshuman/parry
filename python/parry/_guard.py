"""The guard: one object that owns cache, rate limits, spend and retry policy."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Literal

from . import _pricing, _state
from ._adapters import (
    Adapter,
    UsageDetail,
)
from ._alerts import AlertMixin
from ._backends import open_state
from ._budget import (
    BUDGET_MODES,
    GLOBAL,
    BudgetBook,
    BudgetState,
    Rejection,
    period_seconds,
)
from ._call import (
    _MISS,
    _Call,
    _Flight,
    _MeteredStreamManager,
)
from ._circuit import CircuitMixin, Circuits
from ._deprecations import UNSET, check_cache_options
from ._errors import (
    ParryError,
    RateLimited,
    StateUnavailable,
    UnboundedOutput,
    UnpricedModel,
)
from ._errors_classify import _is_rate_limit
from ._exact import TokenCounter
from ._holds import _Hold, flush_late, settle_or_queue
from ._keys import _AUTH_HEADERS, _DEFAULT_AUTH_HEADER, _Keyring
from ._parry_native import Cache, Cost, RateLimit, Retry
from ._redact import Redactor
from ._runs import Run, _ChainCache, configure_budget
from ._stats import _COUNTERS, CallEvent, ParryStats
from ._storage import SQLiteStore, start_of_today
from ._strict import admit_call, budget_exceeded
from ._tools import ToolMixin

log = logging.getLogger("parry")


class Parry(AlertMixin, ToolMixin, CircuitMixin):
    """A guard rail for LLM calls: cache, rate limit, cost tracking and retry.

    Use it globally with ``parry.install()``, for a block of code with
    ``with Parry(...):``, or for one client with ``guard.wrap(client)``.
    """

    def __init__(
        self,
        *,
        cache: bool | Literal["always"] = True,
        rate_limit: bool = True,
        cost_tracking: bool = True,
        retry: bool = True,
        max_cost_usd: float | None = None,
        on_unpriced: Literal["raise", "ignore"] = "raise",
        cache_ttl: float | None = 3600,
        cache_size: int = 10_000,
        cache_max_bytes: int | None = 256 * 1024 * 1024,
        on_rate_limit: Literal["wait", "raise"] = "wait",
        max_wait: float = 60.0,
        max_attempts: int = 3,
        retry_base_delay: float = 0.5,
        retry_max_delay: float = 30.0,
        storage: str | Path | None = None,
        coalesce: bool = True,
        state: str | Path | BudgetState | None = None,
        budget_period: str | float | None = None,
        cache_partition: Literal["scope"] | None = UNSET,
        pricing_refresh: Literal["daily"] | None = None,
        pricing_cache: str | Path | None = None,
        budget_mode: Literal["reserve", "strict"] = "reserve",
        clamp_max_tokens: bool = False,
        run_ttl: float = 3600.0,
        exact_tokens: Literal["near_limit"] | None = None,
        calibrate_rate_limits: bool = True,
    ) -> None:
        if on_rate_limit not in ("wait", "raise"):
            raise ValueError("on_rate_limit must be 'wait' or 'raise'")
        if on_unpriced not in ("raise", "ignore"):
            raise ValueError("on_unpriced must be 'raise' or 'ignore'")
        if pricing_refresh not in (None, "daily"):
            raise ValueError("pricing_refresh must be None or 'daily'")
        if cache_size is None or cache_size < 1:
            raise ValueError(
                "cache_size must be a positive integer; use cache=False to disable caching"
            )
        if cache_max_bytes is not None and cache_max_bytes < 1:
            raise ValueError("cache_max_bytes must be positive, or None for no memory bound")
        if run_ttl <= 0:
            raise ValueError("run_ttl must be > 0 seconds")
        if exact_tokens not in (None, "near_limit"):
            raise ValueError("exact_tokens must be None or 'near_limit'")
        self.exact_tokens = exact_tokens  # ask the provider to count prompts near a limit
        self._counter = TokenCounter()
        self._circuits = Circuits()  # the loop breaker (set_circuit)
        self.run_ttl = run_ttl  # idle seconds before a guard.run() scope expires
        self._chains = _ChainCache()
        # Replace the built-in rate limits with what response headers report.
        self.calibrate_rate_limits = calibrate_rate_limits
        self._alerts = []
        self._run_observers: list[Any] = []  # told when a run starts and ends (otel)
        self._runs_var: contextvars.ContextVar[tuple[Run, ...]] = contextvars.ContextVar(
            "parry_runs", default=()
        )
        self.cache: bool | Literal["always"] = cache
        self.rate_limit = rate_limit
        self.cost_tracking = cost_tracking
        self.retry = retry
        # Budgets (guard-wide and scoped) live in a state backend: in process by
        # default, or a shared SQLite/Redis store every process sees.
        self._state: BudgetState = open_state(state) if state is not None else BudgetBook()
        self._check_mode(budget_mode)
        self._budget_mode = budget_mode
        # Under a strict budget, lower max_tokens to what the budget can still
        # afford instead of refusing the call.
        self.clamp_max_tokens = clamp_max_tokens
        self._budget_period = period_seconds(budget_period)
        self._max_cost_usd: float | None = None
        self.max_cost_usd = max_cost_usd
        self.cache_partition = check_cache_options(cache, cache_partition)
        self._partition_unset = cache_partition is UNSET
        self._deprecations_shown: set[str] = set()
        self.on_unpriced = on_unpriced
        self.on_rate_limit = on_rate_limit
        self.max_wait = max_wait
        self.cache_ttl = cache_ttl
        # Identical concurrent cache misses wait for one provider call.
        self.coalesce = coalesce
        self._flights: dict[str, _Flight] = {}
        self._flights_lock = threading.Lock()
        self._cache = Cache(
            max_entries=cache_size, ttl_seconds=cache_ttl, max_bytes=cache_max_bytes
        )
        self._limiter = RateLimit()
        self._cost = Cost()
        self._refresher: _pricing.PricingRefresher | None = None
        self._warned_unpriced: set[str] = set()
        env_pricing = os.environ.get(_pricing.PRICING_ENV)
        if env_pricing:
            try:
                self.load_pricing(env_pricing)
            except ValueError as exc:
                log.warning("parry: ignoring %s: %s", _pricing.PRICING_ENV, exc)
        if pricing_refresh == "daily":
            cache_file = Path(pricing_cache) if pricing_cache else _pricing.default_cache_path()
            self._refresher = _pricing.PricingRefresher(self._cost, cache_file)
            self._refresher.start()
        self._retry = Retry(
            max_attempts=max_attempts, base_delay=retry_base_delay, max_delay=retry_max_delay
        )
        self._store: SQLiteStore | None = (
            SQLiteStore(storage, write_behind=True) if storage else None
        )
        self._remote: Any = None  # shared second-level cache (set_cache("redis"))
        self._tpm_configured = False
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(_COUNTERS, 0)
        self._cost_saved = 0.0
        self._context_tokens: list[Any] = []
        self._observers: list[Callable[[CallEvent], None]] = []
        self._keyrings: dict[str, _Keyring] = {}
        self._redactor: Redactor | None = None
        self._scope_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "parry_scope", default=None
        )
        self._tool_spend = 0.0
        self.enforce_stream_budget = True
        # Hold prompt + max_tokens output for each in-flight call (worst case).
        # False holds only the prompt estimate: looser, so concurrent calls can
        # overshoot by their output cost.
        self.budget_reserve_output = True
        # Output tokens to hold for a call that sets no max_tokens. Without it
        # such calls hold only their prompt, so concurrent ones can overshoot
        # by their whole output. Set it to the longest output you expect.
        self.budget_default_output_tokens = 4096

    # --- guard-wide budget -------------------------------------------------

    @property
    def max_cost_usd(self) -> float | None:
        """Guard-wide budget in USD (``None`` = no limit). Settable at runtime."""
        return self._max_cost_usd

    @max_cost_usd.setter
    def max_cost_usd(self, value: float | None) -> None:
        if value is not None and value < 0:
            raise ValueError("max_cost_usd must be >= 0")
        self._max_cost_usd = value
        # In process the global scope always tracks spend, so a limit set later
        # still counts what was spent. A shared store only holds it while a limit
        # is set, so an unlimited guard adds no shared writes.
        if value is not None or not self._state.shared:
            # Never loosen a strict scope here; only the budget_mode setter does.
            strict = self._budget_mode == "strict" and "meta" in self._state.features
            kw = {"mode": "strict"} if strict else {}
            self._state.configure(GLOBAL, value, self._budget_period, **kw)

    @property
    def budget_mode(self) -> str:
        """``"reserve"`` (a call may overshoot by its output) or ``"strict"``
        (spend never passes the limit). Applies to the guard-wide budget."""
        return self._budget_mode

    @budget_mode.setter
    def budget_mode(self, value: str) -> None:
        self._check_mode(value)
        self._budget_mode = value
        if self._max_cost_usd is not None or not self._state.shared:
            kw = {"mode": value} if "meta" in self._state.features else {}
            self._state.configure(GLOBAL, self._max_cost_usd, self._budget_period, **kw)

    def _check_mode(self, mode: str) -> None:
        if mode not in BUDGET_MODES:
            raise ValueError(f"unknown budget mode {mode!r}; use 'reserve' or 'strict'")
        if mode == "strict" and "strict" not in self._state.features:
            raise ValueError("this state backend does not support strict budgets")

    @property
    def _inflight(self) -> float:
        """USD held by in-flight calls and tools against the guard-wide budget."""
        return self._state.held(GLOBAL)

    # --- observers ---------------------------------------------------------

    def add_observer(self, observer: Callable[[CallEvent], None]) -> Callable[[CallEvent], None]:
        """Call ``observer(event)`` once per accounted call (including cache
        hits). Used by the OpenTelemetry exporter; returns the observer so it can
        be removed later. Observer errors are logged, never raised."""
        self._observers.append(observer)
        return observer

    def remove_observer(self, observer: Callable[[CallEvent], None]) -> None:
        with suppress(ValueError):
            self._observers.remove(observer)

    def _emit(self, event: CallEvent) -> None:
        for observer in list(self._observers):
            try:
                observer(event)
            except Exception as exc:  # an observer must never break a call
                log.warning("parry: observer raised (%s)", exc)

    # --- configuration -----------------------------------------------------

    def set_rate_limit(
        self,
        model: str,
        requests_per_minute: int | None = None,
        tokens_per_minute: int | None = None,
        *,
        burst: int | None = None,
        provider: str | None = None,
    ) -> Parry:
        """Limit a model. ``model`` may also be ``"provider:model"``, ``"provider:*"`` or ``"*"``.

        Passing neither limit makes the model unlimited (overriding defaults).
        """
        key = f"{provider}:{model}" if provider else model
        self._limiter.set_limit(key, requests_per_minute, tokens_per_minute, burst)
        if tokens_per_minute:
            self._tpm_configured = True
        return self

    def remove_rate_limit(self, model: str, *, provider: str | None = None) -> bool:
        return self._limiter.remove_limit(f"{provider}:{model}" if provider else model)

    def rate_limit_for(self, provider: str, model: str) -> dict[str, int | None]:
        return dict(self._limiter.limit_for(provider, model))

    def set_pricing(
        self,
        model: str,
        input_per_million: float,
        output_per_million: float,
        *,
        max_output_tokens: int | None = None,
        context_window: int | None = None,
    ) -> Parry:
        """Price a model the built-in table does not know (or override it).

        ``max_output_tokens`` and ``context_window`` set the model's limits the
        same way. Passing either replaces the table's limits for that model."""
        for name, value in (
            ("max_output_tokens", max_output_tokens),
            ("context_window", context_window),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        self._cost.set_pricing(model, input_per_million, output_per_million)
        if max_output_tokens is not None or context_window is not None:
            self._cost.set_limits(model, max_output_tokens, context_window)
        self._warned_unpriced.discard(model)
        return self

    def load_pricing(self, path: str | Path) -> int:
        """Load model prices and limits from a JSON file and return the row count.

        The file is either parry's format (``{"parry_pricing": 1, "models":
        {name: {"input_per_million": ..., "output_per_million": ...}}}``) or a
        LiteLLM ``model_prices_and_context_window.json``. These rows override
        the built-in table. Raises ``ValueError`` if the file is missing or invalid.
        Setting the ``PARRY_PRICING`` environment variable loads a file at construction."""
        count = _pricing.load_file(self._cost, path)
        self._warned_unpriced.clear()
        return count

    def set_keys(
        self, provider: str, keys: list[str], *, header: tuple[str, str] | None = None
    ) -> Parry:
        """Rotate across several API keys for ``provider``, one per request.

        Provider rate limits are enforced per key (per org/project), so spreading
        calls over N keys multiplies the effective limit. parry hands out keys
        round-robin and, on a 429, rests the limited key for its ``Retry-After``
        and sends the next attempt on a different key. The key is injected as a
        request header (a non-semantic field), so caching is unaffected and
        clients need no change.

        ``header`` overrides how the key is carried, as ``(name, template)`` with
        ``{key}`` in the template; the default is chosen from the provider
        (bearer token for OpenAI-shaped SDKs, ``x-api-key`` for Anthropic). A
        ``header`` you pass is always used as given. Without one, parry follows
        the header the client sends (``Authorization`` or ``X-Api-Key``).
        """
        if not keys:
            raise ValueError("set_keys needs at least one key")
        auth = header or _AUTH_HEADERS.get(provider, _DEFAULT_AUTH_HEADER)
        if "{key}" not in auth[1]:
            raise ValueError("header template must contain '{key}'")
        self._keyrings[provider] = _Keyring(
            provider, list(keys), auth, explicit_header=header is not None
        )
        return self

    def remove_keys(self, provider: str) -> bool:
        """Stop rotating keys for ``provider``. Returns True if a pool was set."""
        return self._keyrings.pop(provider, None) is not None

    def set_redaction(
        self,
        enabled: bool = True,
        *,
        redactor: Redactor | None = None,
        patterns: Iterable[str] | None = None,
        extra: Mapping[str, str] | None = None,
    ) -> Parry:
        """Keep PII out of the **persistent** cache.

        When on, a response whose content — or whose request — matches a PII
        pattern is cached in memory for this process but never written to the
        SQLite store, so personal data is not persisted to disk. What is sent to
        the provider and returned to the caller is untouched, and the in-memory
        cache still serves the session. ``patterns`` / ``extra`` configure a
        default :class:`~parry.Redactor`, or pass your own ``redactor``.
        """
        if not enabled:
            self._redactor = None
        else:
            self._redactor = redactor or Redactor(patterns=patterns, extra=extra)
        return self

    def set_cache(
        self,
        backend: str = "memory",
        *,
        path: str | Path | None = None,
        url: str | None = None,
        client: Any = None,
        prefix: str = "{parry}:",
    ) -> Parry:
        """Choose the second-level cache behind the in-memory one.

        ``"memory"``: none. ``"sqlite"`` with ``path=``: a persistent cache on
        this host (same as ``storage(path)``). ``"redis"`` with ``url=`` (or a
        ``client=``): a cache shared by every process on every host; entries
        keep the guard's ``cache_ttl``. A Redis outage is logged and treated as
        a miss, never as an error.
        """
        if backend == "memory":
            if self._store is not None:
                self._store.close()
            self._store = None
            self._remote = None
        elif backend == "sqlite":
            if path is None:
                raise ValueError("set_cache('sqlite') needs path=")
            self.storage(path)
        elif backend == "redis":
            from ._backends import RedisCache

            if client is not None:
                self._remote = RedisCache(client, prefix=prefix)
            elif url is not None:
                self._remote = RedisCache.from_url(url, prefix=prefix)
            else:
                raise ValueError("set_cache('redis') needs url= or client=")
        else:
            raise ValueError(
                f"unknown cache backend {backend!r}; use 'memory', 'sqlite' or 'redis'"
            )
        return self

    def storage(self, path: str | Path) -> Parry:
        """Persist the cache and the spend ledger to a SQLite file."""
        if self._store is not None:
            self._store.close()
        self._store = SQLiteStore(path, write_behind=True)
        return self

    def flush(self) -> None:
        """Commit any queued writes to the SQLite store now.

        Cache entries and ledger rows are written in the background, in
        batches, so a call never waits on disk. They are flushed on their own
        within ~50 ms, at interpreter exit, on ``parry.uninstall()`` and when a
        ``with guard:`` block ends; call this when another process must see
        them immediately (e.g. before ``parry stats --db`` in a script).
        """
        if self._store is not None:
            self._store.flush()

    def clear_cache(self) -> None:
        self._cache.clear()
        if self._store is not None:
            self._store.clear_cache()
        if self._remote is not None:
            self._remote.clear_cache()

    def reset_stats(self) -> None:
        """Zero the session counters and session spend (the budget restarts too)."""
        with self._lock:
            self._counts = dict.fromkeys(_COUNTERS, 0)
            self._cost_saved = 0.0
            self._tool_spend = 0.0
        self._cost.reset()
        if not self._state.shared:  # shared budgets belong to every process
            self._state.reset()

    def reset_budgets(self) -> None:
        """Zero the spend of every budget (guard-wide and scoped) and restart
        their windows. With a shared ``state`` this applies to every process."""
        self._state.reset()

    def close(self) -> None:
        """Flush and close the SQLite store and the state backend."""
        if self._refresher is not None:
            self._refresher.stop()
        if self._store is not None:
            self._store.close()
        left = flush_late(self._state)
        if left:
            log.warning("parry: %d charges never reached the budget store", left)
        self._state.close()

    # --- building blocks for integrations and custom clients ----------------

    def acquire(self, provider: str, model: str, tokens: int = 0) -> None:
        """Block until the rate limiter admits one request (or raise ``RateLimited``)."""
        if _state.disabled():
            return
        waited: float | None = None
        while True:
            wait, waited = self._rate_wait_for(provider, model, tokens, waited)
            if wait <= 0:
                return
            time.sleep(wait)

    async def acquire_async(self, provider: str, model: str, tokens: int = 0) -> None:
        """Async version of :meth:`acquire`."""
        if _state.disabled():
            return
        waited: float | None = None
        while True:
            wait, waited = self._rate_wait_for(provider, model, tokens, waited)
            if wait <= 0:
                return
            await asyncio.sleep(wait)

    def check_budget(
        self, model: str = "", prompt_tokens: int = 0, *, scope: str | None = None
    ) -> None:
        """Raise ``BudgetExceeded`` if a call to ``model`` would cross a budget.

        Checks the ``scope``'s budget (if one is set) first, then the
        guard-wide ``max_cost_usd`` (which also counts paid tool spend). With
        ``on_unpriced="raise"`` (the default), a model with no known price raises
        :class:`UnpricedModel` instead of slipping past the budget at $0.
        """
        scope = self._resolve_scope(scope)
        if _state.disabled() or not self._budget_applies(scope):
            return
        need, unpriced = self._need(model, prompt_tokens)
        adm = self._state.admit(self._budget_scopes(scope), need, unpriced=unpriced)
        if adm.rejection is not None:
            self._reject(adm.rejection, model, need)

    def _budget_scopes(self, scope: str | None) -> list[str]:
        out = list(self._chains.chain(self._state, scope)) if scope is not None else []
        if self._max_cost_usd is not None or not self._state.shared:
            out.append(GLOBAL)
        return out

    def _budget_applies(self, scope: str | None) -> bool:
        if self._max_cost_usd is not None:
            return True
        if scope is None:
            return False
        return self._state.shared or self._state.has(scope)

    def _need(self, model: str, prompt_tokens: int, tier: str = "standard") -> tuple[float, bool]:
        if not model:
            return 0.0, False
        need = self._cost.compute_tiered(model, prompt_tokens, 0, tier=tier) or 0.0
        unpriced = self.on_unpriced == "raise" and self._cost.price(model) is None
        return need, unpriced

    def _reject(self, rej: Rejection, model: str, need: float) -> None:
        self._count("budget_rejections")
        if rej.kind == "unpriced":
            raise UnpricedModel(model, rej.committed, rej.limit)
        if rej.kind == "unbounded":
            raise UnboundedOutput(model, rej.scope, rej.committed, rej.limit)
        estimate = 0.0 if rej.kind == "exhausted" else need
        raise budget_exceeded(rej, estimate, model)

    def _reserve_out(self, max_output: int | None) -> int:
        """Output tokens a call holds under the default (reserve) rule."""
        if not self.budget_reserve_output:
            return 0
        return max_output or self.budget_default_output_tokens

    def _admit(
        self,
        scope: str | None,
        model: str,
        prompt_tokens: int,
        max_output: int | None,
        *,
        strict_output: int | None = None,
        offer_strict: bool = False,
        clampable: bool = False,
        tier: str = "standard",
    ) -> _Hold | None:
        """Check a call against its budgets and hold its worst-case cost, as one
        atomic step (across processes, with a shared state). See
        :func:`parry._strict.admit_call` for ``strict_output``, ``offer_strict``
        and ``clampable``."""
        return admit_call(
            self,
            scope,
            model,
            prompt_tokens,
            max_output,
            strict_output=strict_output,
            offer_strict=offer_strict,
            clampable=clampable,
            tier=tier,
        )

    def _charge(self, scope: str | None, cost: float, hold: _Hold | None = None) -> None:
        """Charge a billed call to its budgets (and drop its hold)."""
        if hold is not None:
            names: tuple[str, ...] = hold.scopes
        else:
            names = ()
            try:
                if not self._state.shared or self._budget_applies(scope):
                    names = tuple(self._budget_scopes(scope))
            except StateUnavailable as exc:
                log.warning("%s", exc)
        charges = {n: cost for n in names if n != GLOBAL or self.cost_tracking}
        if hold is not None:
            hold.settle(charges)
        elif cost and charges:
            settle_or_queue(self._state, charges)
        self._check_alerts(charges)

    def _stream_budget_guard(
        self, scope: str | None, model: str, est_cost: float, hold: _Hold | None = None
    ) -> None:
        """Raise if a stream's running cost no longer fits. The stream's own
        hold is headroom it may use."""
        rej = self._state.check(
            self._budget_scopes(scope), est_cost, hold.hold_id if hold else None
        )
        if rej is not None:
            self._count("budget_rejections")
            raise budget_exceeded(rej, est_cost, model)

    # --- budget scopes and tool spend --------------------------------------

    def _active_scope(self) -> str | None:
        return self._scope_var.get()

    @contextmanager
    def scope(self, name: str) -> Iterator[None]:
        """Run the calls inside this block under budget scope ``name`` (e.g. a
        tenant id). Nestable and async-safe (backed by a ``ContextVar``)."""
        token = self._scope_var.set(name)
        try:
            yield
        finally:
            self._scope_var.reset(token)

    def set_budget(
        self,
        scope: str,
        max_cost_usd: float,
        *,
        period: str | float | None = None,
        mode: Literal["reserve", "strict"] | None = None,
        parent: str | None = None,
    ) -> Parry:
        """Cap spend for a named ``scope`` at ``max_cost_usd``.

        ``period`` makes it a rolling budget that resets on its own: ``"minute"``,
        ``"hour"``, ``"day"`` or a number of seconds. ``None`` never resets (until
        ``reset_stats()``). Scope a call with ``with guard.scope(scope): ...``.

        ``mode`` is ``"reserve"`` or ``"strict"``; ``None`` keeps the scope's
        stored mode (``"reserve"`` for a new one), so changing a limit never
        weakens a strict scope. ``parent`` names an existing scope that every
        call under this one is also checked against and charged to; ``""``
        removes the link, ``None`` keeps it.
        """
        configure_budget(self, scope, max_cost_usd, period, mode, parent)
        return self

    def run(
        self,
        budget: float | None = None,
        *,
        join: str | None = None,
        ttl: float | None = None,
        max_calls: int | None = None,
        max_seconds: float | None = None,
        mode: Literal["reserve", "strict"] | None = None,
    ) -> Run:
        """Open a run: an ephemeral budget scope that expires after ``ttl``
        idle seconds (default ``run_ttl``). Its parent is the active scope, if
        that has a budget. ``join=run_id`` re-enters a run opened elsewhere.

        ``max_calls`` and ``max_seconds`` stop the run whatever it costs: the
        next guarded call raises :class:`~parry.RunLimitExceeded`. Cache hits
        count as calls, retries do not. A call already in flight is not cut off.
        ``mode="strict"`` holds the run to its budget as :meth:`set_budget` does."""
        return Run.open(self, budget, join, ttl, max_calls, max_seconds, mode)

    def remove_budget(self, scope: str) -> bool:
        """Drop a scope's budget. Returns True if one was set."""
        return self._state.remove(scope)

    def budget_remaining(self, scope: str | None = None) -> float | None:
        """Dollars left in ``scope`` this period, or ``None`` if it has no budget.
        With no argument, uses the active scope."""
        return self._state.available(self._resolve_scope(scope))

    def _resolve_scope(self, scope: str | None) -> str | None:
        return scope if scope is not None else self._active_scope()

    def record_usage(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        *,
        estimated: bool = False,
    ) -> float:
        """Record a call made outside parry's hooks. Returns its cost in USD."""
        if _state.disabled():
            return 0.0
        self._count("requests")
        cost = self._record(provider, model, int(input_tokens), int(output_tokens), estimated)
        self._charge(self._active_scope(), cost)
        return cost

    # --- introspection -----------------------------------------------------

    @property
    def total_cost_usd(self) -> float:
        return self._cost.total_cost_usd

    @property
    def stats(self) -> ParryStats:
        with self._lock:
            counts = dict(self._counts)
            saved = self._cost_saved
            tool_spend = self._tool_spend
        totals = self._cost.totals()
        today = lifetime = None
        if self._store is not None and self._store.ok:
            t = self._store.spend(start_of_today())
            life = self._store.spend()
            today = t.cost_usd if t else None
            lifetime = life.cost_usd if life else None
        return ParryStats(
            requests=counts["requests"],
            cache_hits=counts["cache_hits"],
            cache_misses=counts["cache_misses"],
            tokens_cached=counts["tokens_cached"],
            cost_saved_usd=saved,
            total_cost_usd=totals["cost_usd"],
            input_tokens=totals["input_tokens"],
            output_tokens=totals["output_tokens"],
            requests_blocked=counts["requests_blocked"],
            rate_limit_rejections=counts["rate_limit_rejections"],
            budget_rejections=counts["budget_rejections"],
            retries=counts["retries"],
            errors=counts["errors"],
            pii_redacted=counts["pii_redacted"],
            coalesced=counts["coalesced"],
            clamped_requests=counts["clamped"],
            exact_token_counts=counts["exact_counts"],
            loops_detected=counts["loops_detected"],
            run_limit_stops=counts["run_limit_stops"],
            reasoning_tokens=counts["reasoning_tokens"],
            reasoning_exhausted=counts["reasoning_exhausted"],
            tool_cost_usd=tool_spend,
            unpriced_requests=totals["unpriced_requests"],
            estimated_requests=totals["estimated_requests"],
            by_model={k: dict(v) for k, v in self._cost.by_model().items()},
            today_cost_usd=today,
            lifetime_cost_usd=lifetime,
        )

    def doctor(self) -> Any:
        """Diagnose this guard's current session and return a report.

        Flags a low cache hit rate, estimated or unpriced costs, rate-limit
        rejections and spend concentration, each with a one-line fix. Print
        ``guard.doctor().summary()``.
        """
        from ._doctor import Report, diagnose_stats

        return Report(diagnose_stats(self.stats))

    @property
    def is_intercepting(self) -> bool:
        """True when this guard is receiving SDK calls through parry's hooks."""
        from . import _patch

        return _patch.is_installed() and (
            _state.global_guard is self
            or _state.context_guard.get() is self
            or _patch.has_bound_clients(self)
        )

    # --- activation --------------------------------------------------------

    def install(self, **kwargs: Any) -> Parry:
        """Make this the process-wide guard (same as ``parry.install(guard)``)."""
        from . import install

        return install(self, **kwargs)

    def wrap(self, client: Any) -> Any:
        """Guard one SDK client only (same as ``parry.wrap(client, guard)``)."""
        from . import wrap

        return wrap(client, self)

    def __enter__(self) -> Parry:
        from . import _patch

        _patch.apply()
        self._context_tokens.append(_state.context_guard.set(self))
        return self

    def __exit__(self, *exc: object) -> None:
        _state.context_guard.reset(self._context_tokens.pop())
        self.flush()

    async def __aenter__(self) -> Parry:
        return self.__enter__()

    async def __aexit__(self, *exc: object) -> None:
        self.__exit__(*exc)

    def __repr__(self) -> str:
        return (
            f"Parry(cache={self.cache}, rate_limit={self.rate_limit}, cost_tracking={self.cost_tracking}, "
            f"retry={self.retry}, max_cost_usd={self.max_cost_usd})"
        )

    # --- internals used by _Call / patches ----------------------------------

    def _count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counts[name] += n

    def _on_hit(self, tokens: int, cost: float) -> None:
        with self._lock:
            self._counts["cache_hits"] += 1
            self._counts["tokens_cached"] += tokens
            self._cost_saved += cost

    def _warn_unpriced(self, model: str, cost: float | None) -> None:
        """Warn once per model when a recorded call had no known price."""
        if cost is None and model not in self._warned_unpriced:
            self._warned_unpriced.add(model)
            log.warning(
                "parry: no pricing for model %r; its cost is recorded as $0 and does not count "
                "toward max_cost_usd. Use guard.set_pricing(%r, input_per_million=..., "
                "output_per_million=...) to fix.",
                model,
                model,
            )

    def _record(
        self, provider: str, model: str, input_tokens: int, output_tokens: int, estimated: bool
    ) -> float:
        if not self.cost_tracking:
            return self._cost.compute(model, input_tokens, output_tokens) or 0.0
        cost = self._cost.record(provider, model, input_tokens, output_tokens, estimated)
        self._warn_unpriced(model, cost)
        if self._store is not None:
            self._store.record(provider, model, input_tokens, output_tokens, cost, estimated)
        log.debug(
            "parry: %s:%s %d in / %d out tokens, $%.6f%s",
            provider,
            model,
            input_tokens,
            output_tokens,
            cost or 0.0,
            " (estimated)" if estimated else "",
        )
        return cost or 0.0

    def _record_tiered(
        self,
        provider: str,
        model: str,
        detail: UsageDetail,
        tier: str,
        estimated: bool,
        *,
        scope: str | None = None,
        latency_ms: float | None = None,
    ) -> float:
        if detail.reasoning:
            self._count("reasoning_tokens", detail.reasoning)
        if not self.cost_tracking:
            return (
                self._cost.compute_tiered(
                    model,
                    detail.input,
                    detail.output,
                    cached_input_tokens=detail.cached_input,
                    cache_write_5m_tokens=detail.cache_write_5m,
                    cache_write_1h_tokens=detail.cache_write_1h,
                    tier=tier,
                )
                or 0.0
            )
        cost = self._cost.record_tiered(
            provider,
            model,
            detail.input,
            detail.output,
            detail.cached_input,
            detail.cache_write_5m,
            detail.cache_write_1h,
            tier,
            estimated,
        )
        self._warn_unpriced(model, cost)
        if self._store is not None:
            self._store.record(
                provider,
                model,
                detail.total_input,
                detail.output,
                cost,
                estimated,
                scope=scope,
                tier=tier,
                latency_ms=latency_ms,
            )
        log.debug(
            "parry: %s:%s %d in (+%d cached) / %d out tokens, $%.6f%s [%s]",
            provider,
            model,
            detail.input,
            detail.cached_input + detail.cache_write_5m + detail.cache_write_1h,
            detail.output,
            cost or 0.0,
            " (estimated)" if estimated else "",
            tier,
        )
        return cost or 0.0

    def _store_entry(
        self, key: str, blob: str, tokens: int, cost: float, *, persist: bool = True
    ) -> None:
        self._cache.set(key, blob, tokens, cost)
        if persist and self._store is not None:
            self._store.put(key, blob, tokens, cost, self.cache_ttl)
        if persist and self._remote is not None:
            self._remote.put(key, blob, tokens, cost, self.cache_ttl)

    def _pii_blocks_persist(self, call: _Call, blob: str) -> bool:
        """True when redaction is on and this entry (response or request) holds
        PII, so it stays in the in-memory cache but is kept out of SQLite."""
        redactor = self._redactor
        if redactor is None or (self._store is None and self._remote is None):
            return False
        request = call.payload_json() or ""
        if redactor.detect(blob) or (request and redactor.detect(request)):
            self._count("pii_redacted")
            log.debug(
                "parry: PII detected; not persisting %s:%s to disk", call.provider, call.model
            )
            return True
        return False

    def _join_flight(self, key: str) -> tuple[_Flight, bool]:
        """The flight for ``key`` and whether the caller is its new leader."""
        with self._flights_lock:
            flight = self._flights.get(key)
            if flight is not None:
                return flight, False
            flight = self._flights[key] = _Flight()
            return flight, True

    def _end_flight(self, key: str, flight: _Flight) -> None:
        with self._flights_lock:
            if self._flights.get(key) is flight:
                del self._flights[key]
        flight.done()

    def _rate_wait(self, call: _Call, waited_since: float | None) -> tuple[float, float | None]:
        return self._rate_wait_for(call.provider, call.model, call.tpm_tokens(), waited_since)

    def _rate_wait_for(
        self, provider: str, model: str, tokens: int, waited_since: float | None
    ) -> tuple[float, float | None]:
        """Returns ``(seconds_to_sleep, waited_since)``; 0 means go."""
        if not self.rate_limit:
            return 0.0, waited_since
        if self._state.shared:
            rule = self._limiter.limit_for(provider, model)
            paused = self._limiter.paused_for(provider, model)
            rpm, tpm = rule.get("requests_per_minute"), rule.get("tokens_per_minute")
            wait = (
                self._state.acquire(f"{provider}:{model}", rpm, tpm, rule.get("burst"), tokens)
                if (rpm or tpm) and not paused
                else paused
            )
        else:
            wait = self._limiter.try_acquire(provider, model, tokens)
        if wait <= 0:
            return 0.0, waited_since
        now = time.monotonic()
        if waited_since is None:
            self._count("requests_blocked")
            waited_since = now
        if self.on_rate_limit == "raise" or (now - waited_since) + wait > self.max_wait:
            self._count("rate_limit_rejections")
            raise RateLimited(provider, model, wait)
        return wait, waited_since

    def _penalize_key(self, provider: str, key: str | None, exc: BaseException) -> None:
        """On a 429, rest the key that was used so the next attempt rotates off it."""
        if key is None:
            return
        ring = self._keyrings.get(provider)
        if ring is None or not _is_rate_limit(exc):
            return
        _, retry_after = self._retry.classify(exc)
        ring.penalize(key, retry_after)

    def _retry_delay(
        self, exc: BaseException, attempt: int, cap: int | None = None
    ) -> float | None:
        if not self.retry or isinstance(exc, ParryError) or not isinstance(exc, Exception):
            return None
        retryable, retry_after = self._retry.classify(exc)  # billing errors are final
        if not retryable or attempt >= (cap if cap is not None else self._retry.max_attempts):
            return None
        self._retry.note_retry()
        self._count("retries")
        delay = self._retry.delay(attempt, retry_after)
        log.debug(
            "parry: retrying after %s in %.2fs (attempt %d)", type(exc).__name__, delay, attempt + 1
        )
        return delay

    def _invoke(
        self,
        adapter: Adapter,
        original: Callable[..., Any],
        resource: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        is_stream: bool = False,
        kind: str = "call",
    ) -> Any:
        if kind == "stream_helper":
            return self._invoke_stream_helper(adapter, original, resource, args, kwargs)
        if args or _state.disabled():  # odd positional calls, or the kill switch
            return original(resource, *args, **kwargs)
        self._count("requests")
        _state.note_intercept()
        call = _Call(
            self,
            adapter,
            resource,
            kwargs,
            is_async=False,
            async_raw_parse=False,
            is_stream=is_stream,
            kind=kind,
        )
        call.loop_check()
        try:
            hit = call.lookup()
            if hit is not _MISS:
                return hit
            call.admit()
            try:
                result = self._send(call, original, resource, kwargs)
            except BaseException as exc:
                call.fail(exc)  # nothing was billed (or nothing we can see)
                raise
            return call.complete(result)
        finally:
            call.end_flight()

    def _send(
        self, call: _Call, original: Callable[..., Any], resource: Any, kwargs: dict[str, Any]
    ) -> Any:
        attempt, cap = 1, call.attempt_cap()
        while True:
            waited: float | None = None
            while True:
                wait, waited = self._rate_wait(call, waited)
                if wait <= 0:
                    break
                time.sleep(wait)
            key = call.apply_key()
            token = _state.current_call.set(call)
            try:
                result = original(resource, **kwargs)
                call.observe(result, key)
                return result
            except Exception as exc:
                call.attempt_failed(exc, key)
                attempt = max(attempt, call.http_attempts)
                delay = self._retry_delay(exc, attempt, cap)
                if delay is None:
                    self._count("errors")
                    raise
            finally:
                _state.current_call.reset(token)
            time.sleep(delay)
            call.retry_counted = True
            call.recheck_budget()
            attempt += 1

    async def _invoke_async(
        self,
        adapter: Adapter,
        original: Callable[..., Any],
        resource: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        async_raw_parse: bool,
        is_stream: bool = False,
        kind: str = "call",
    ) -> Any:
        if args or _state.disabled():
            result = original(resource, *args, **kwargs)
            return await result if inspect.isawaitable(result) else result
        self._count("requests")
        _state.note_intercept()
        call = _Call(
            self,
            adapter,
            resource,
            kwargs,
            is_async=True,
            async_raw_parse=async_raw_parse,
            is_stream=is_stream,
            kind=kind,
        )
        call.loop_check()
        try:
            hit = await call.lookup_async()
            if hit is not _MISS:
                return hit
            await call.admit_async()
            try:
                result = await self._send_async(call, original, resource, kwargs)
            except BaseException as exc:
                call.fail(exc)
                raise
            return await call.complete_async(result)
        finally:
            call.end_flight()

    def _invoke_stream_helper(
        self,
        adapter: Adapter,
        original: Callable[..., Any],
        resource: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """A method that returns a stream *manager* (Anthropic's
        ``messages.stream()``). The budget is checked and held now; the request
        itself goes out when the manager is entered, and is billed from the
        stream's snapshot when it exits. Not cached, and not retried by parry
        (the SDK retries the connection itself)."""
        if args or _state.disabled():
            return original(resource, *args, **kwargs)
        self._count("requests")
        _state.note_intercept()
        call = _Call(
            self,
            adapter,
            resource,
            kwargs,
            is_async=False,
            async_raw_parse=False,
            kind="stream_helper",
        )
        call.loop_check()
        call.admit()
        try:
            call.apply_key()
            manager = original(resource, **kwargs)
        except BaseException as exc:
            call.fail(exc)
            raise
        wrapped = _MeteredStreamManager(manager, call)
        call._release_hold_on_gc(wrapped)
        return wrapped

    async def _send_async(
        self, call: _Call, original: Callable[..., Any], resource: Any, kwargs: dict[str, Any]
    ) -> Any:
        attempt, cap = 1, call.attempt_cap()
        while True:
            waited: float | None = None
            while True:
                wait, waited = self._rate_wait(call, waited)
                if wait <= 0:
                    break
                await asyncio.sleep(wait)
            key = call.apply_key()
            token = _state.current_call.set(call)
            try:
                result = original(resource, **kwargs)
                if inspect.isawaitable(result):
                    result = await result
                call.observe(result, key)
                return result
            except Exception as exc:
                call.attempt_failed(exc, key)
                attempt = max(attempt, call.http_attempts)
                delay = self._retry_delay(exc, attempt, cap)
                if delay is None:
                    self._count("errors")
                    raise
            finally:
                _state.current_call.reset(token)
            await asyncio.sleep(delay)
            call.retry_counted = True
            call.recheck_budget()
            attempt += 1
