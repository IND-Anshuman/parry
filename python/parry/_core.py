"""The guard: one object that owns cache, rate limits, spend and retry policy."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from . import _state
from ._adapters import (
    Adapter,
    StreamAccumulator,
    Uncacheable,
    UsageDetail,
    _get,
    decode_response,
    encode_response,
    is_given,
    raw_mode,
    request_json,
)
from ._backends import open_state
from ._budget import GLOBAL, BudgetBook, BudgetState, Rejection, period_seconds
from ._errors import BudgetExceeded, ParryError, RateLimited, StateUnavailable, UnpricedModel
from ._parry_native import Cache, Cost, RateLimit, Retry, count_tokens, estimate_tokens
from ._redact import Redactor
from ._storage import SQLiteStore, start_of_today
from ._stream import Finish, instrument_async_stream, instrument_stream

log = logging.getLogger("parry")

_COUNTERS = (
    "requests",
    "cache_hits",
    "cache_misses",
    "tokens_cached",
    "requests_blocked",
    "rate_limit_rejections",
    "budget_rejections",
    "retries",
    "errors",
    "pii_redacted",
    "coalesced",
)


def usd(amount: float) -> str:
    """Dollars, with enough precision that small spends stay visible."""
    if amount == 0 or abs(amount) >= 0.01:
        return f"${amount:.4f}"
    return f"${amount:.6f}"


@dataclass(frozen=True)
class ParryStats:
    """A snapshot of what a guard has done. Cheap to take; safe to keep."""

    requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    tokens_cached: int = 0
    cost_saved_usd: float = 0.0
    total_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    requests_blocked: int = 0
    rate_limit_rejections: int = 0
    budget_rejections: int = 0
    retries: int = 0
    errors: int = 0
    pii_redacted: int = 0
    coalesced: int = 0  # cache hits served by waiting on an identical in-flight call
    tool_cost_usd: float = 0.0
    unpriced_requests: int = 0
    estimated_requests: int = 0
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)
    today_cost_usd: float | None = None
    lifetime_cost_usd: float | None = None

    @property
    def cache_hit_rate(self) -> float:
        lookups = self.cache_hits + self.cache_misses
        return self.cache_hits / lookups if lookups else 0.0

    def __repr__(self) -> str:
        return (
            f"ParryStats(cache_hits={self.cache_hits}, cache_misses={self.cache_misses}, "
            f"tokens_cached={self.tokens_cached}, total_cost_usd={self.total_cost_usd:.6f}, "
            f"cost_saved_usd={self.cost_saved_usd:.6f}, requests={self.requests}, "
            f"requests_blocked={self.requests_blocked}, retries={self.retries}, "
            f"budget_rejections={self.budget_rejections})"
        )

    def summary(self) -> str:
        """A short human-readable report."""
        lines = [
            f"requests        {self.requests}",
            f"cache           {self.cache_hits} hits / {self.cache_misses} misses"
            f" ({self.cache_hit_rate:.0%}), {self.tokens_cached} tokens and"
            f" {usd(self.cost_saved_usd)} saved",
            f"spend           {usd(self.total_cost_usd)} this session"
            f" ({self.input_tokens} in / {self.output_tokens} out tokens)",
        ]
        if self.today_cost_usd is not None:
            lines.append(
                f"                {usd(self.today_cost_usd)} today, {usd(self.lifetime_cost_usd or 0)} lifetime"
            )
        lines.append(
            f"rate limiting   {self.requests_blocked} delayed, {self.rate_limit_rejections} rejected"
        )
        lines.append(f"retries         {self.retries}   budget stops {self.budget_rejections}")
        if self.unpriced_requests:
            lines.append(
                f"unpriced        {self.unpriced_requests} requests (model not in pricing table)"
            )
        if self.pii_redacted:
            lines.append(
                f"pii             {self.pii_redacted} responses kept out of the persistent cache"
            )
        if self.tool_cost_usd:
            lines.append(f"tool spend      {usd(self.tool_cost_usd)} (paid tool calls)")
        for model, t in self.by_model.items():
            lines.append(f"  {model:<40} {t['requests']:>6} req  {usd(t['cost_usd'])}")
        return "\n".join(lines)


class CachedRawResponse:
    """Stands in for ``LegacyAPIResponse`` / ``APIResponse`` on a cache hit made
    through ``.with_raw_response``. Exposes the parts callers actually use."""

    status_code = 200
    http_response = None
    retries_taken = 0

    def __init__(self, parsed: Any) -> None:
        self._parsed = parsed
        self.headers: dict[str, str] = {"x-parry-cache": "hit"}

    def parse(self, *, to: Any = None) -> Any:
        return self._parsed

    def json(self) -> Any:
        return self._parsed.model_dump(mode="json")

    @property
    def text(self) -> str:
        return self._parsed.model_dump_json()

    @property
    def content(self) -> bytes:
        return self.text.encode()

    def read(self) -> bytes:
        return self.content

    def __repr__(self) -> str:
        return f"<CachedRawResponse {type(self._parsed).__name__}>"


class AsyncCachedRawResponse(CachedRawResponse):
    """Async flavour: ``parse()`` / ``json()`` / ``text()`` / ``read()`` are awaitable."""

    async def parse(self, *, to: Any = None) -> Any:  # type: ignore[override]
        return self._parsed

    async def json(self) -> Any:  # type: ignore[override]
        return self._parsed.model_dump(mode="json")

    async def text(self) -> str:  # type: ignore[override]
        return self._parsed.model_dump_json()

    async def read(self) -> bytes:  # type: ignore[override]
        return self._parsed.model_dump_json().encode()


_MISS = object()

# Shortest gap between two mid-stream budget probes against a shared store.
_SHARED_PROBE_INTERVAL = 0.25

# Longest a call waits for an identical in-flight call before going on its own.
# A leader's own HTTP timeout normally ends the wait far sooner.
_FLIGHT_WAIT = 300.0


def _wake(fut: asyncio.Future[None]) -> None:
    if not fut.done():
        fut.set_result(None)


class _Flight:
    """One in-flight leader call for a cache key, which identical concurrent
    calls wait on instead of each paying for the same response. Works across
    threads and event loops."""

    __slots__ = ("owner", "_event", "_waiters", "_lock")

    def __init__(self) -> None:
        self.owner = threading.get_ident()
        self._event = threading.Event()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        self._lock = threading.Lock()

    def done(self) -> None:
        with self._lock:
            self._event.set()
            waiters, self._waiters = self._waiters, []
        for loop, fut in waiters:
            with suppress(RuntimeError):  # that loop has already closed
                loop.call_soon_threadsafe(_wake, fut)

    def wait(self, timeout: float) -> bool:
        return self._event.wait(timeout)

    async def wait_async(self, timeout: float) -> bool:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        with self._lock:
            if self._event.is_set():
                return True
            self._waiters.append((loop, fut))
        try:
            await asyncio.wait_for(fut, timeout)
            return True
        except asyncio.TimeoutError:
            return False


# How each provider carries its API key, for key rotation. Anything not listed
# falls back to a bearer token, which is what every OpenAI-shaped SDK uses.
_AUTH_HEADERS: dict[str, tuple[str, str]] = {
    "openai": ("Authorization", "Bearer {key}"),
    "anthropic": ("x-api-key", "{key}"),
    "groq": ("Authorization", "Bearer {key}"),
    "together": ("Authorization", "Bearer {key}"),
    "mistral": ("Authorization", "Bearer {key}"),
    "cohere": ("Authorization", "Bearer {key}"),
    "google": ("x-goog-api-key", "{key}"),
}
_DEFAULT_AUTH_HEADER = ("Authorization", "Bearer {key}")
_KEY_COOLDOWN_DEFAULT = 1.0  # seconds to rest a key after a 429 with no Retry-After


def _is_rate_limit(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status == 429 or type(exc).__name__ == "RateLimitError"


class _Keyring:
    """A rotating pool of API keys for one provider.

    ``next_key`` hands out keys round-robin, skipping any that are resting after
    a rate-limit response, so load spreads across keys and a 429 on one key moves
    traffic to the others. Thread-safe.
    """

    def __init__(self, provider: str, keys: list[str], header: tuple[str, str]) -> None:
        self.provider = provider
        self.keys = keys
        self.header_name, self.header_template = header
        self._i = 0
        self._resting_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def next_key(self) -> str:
        now = time.monotonic()
        with self._lock:
            n = len(self.keys)
            best_key = self.keys[self._i % n]
            best_until = float("inf")
            for offset in range(n):
                key = self.keys[(self._i + offset) % n]
                until = self._resting_until.get(key, 0.0)
                if until <= now:  # a ready key; take it and advance
                    self._i = (self._i + offset + 1) % n
                    return key
                if until < best_until:  # remember the soonest-ready, as a fallback
                    best_until, best_key = until, key
            # Every key is resting; use the one that frees up soonest.
            return best_key

    def penalize(self, key: str, seconds: float | None) -> None:
        rest = seconds if seconds and seconds > 0 else _KEY_COOLDOWN_DEFAULT
        with self._lock:
            self._resting_until[key] = time.monotonic() + rest

    def header_for(self, key: str) -> tuple[str, str]:
        return self.header_name, self.header_template.format(key=key)


@dataclass(frozen=True)
class CallEvent:
    """What a guarded call did, handed to each registered observer once the call
    is accounted for. Observers (e.g. the OpenTelemetry exporter) turn this into
    a span or metric; parry itself never inspects it."""

    provider: str
    operation: str  # the adapter endpoint, e.g. "chat.completions"
    request_model: str
    response_model: str
    tier: str
    usage: UsageDetail
    cost_usd: float
    estimated: bool
    cached: bool  # served from parry's cache (no provider call)
    start_time_ns: int  # wall-clock, for a span's start/end
    end_time_ns: int
    max_tokens: int | None = None
    response_id: str | None = None
    saved_usd: float = 0.0  # cost avoided, on a cache hit


class _Hold:
    """Budget set aside for one call while it is in flight.

    Concurrent calls each check the budget before any of them has been billed,
    so without a hold they all see the same headroom and together overshoot it.
    A hold counts against both the call's scope budget and the guard-wide
    ``max_cost_usd`` until the call is accounted (or fails, or its stream is
    abandoned), so the next concurrent call sees it as committed. ``release`` is
    idempotent and thread-safe.
    """

    __slots__ = ("_state", "hold_id", "scopes", "amount", "_open", "_lock", "__weakref__")

    def __init__(
        self, state: BudgetState, hold_id: str, scopes: tuple[str, ...], amount: float
    ) -> None:
        self._state = state
        self.hold_id = hold_id
        self.scopes = scopes  # the budgets this hold counts against
        self.amount = amount
        self._open = True
        self._lock = threading.Lock()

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
        """Charge the call's real cost and drop the hold in one step."""
        with self._lock:
            was_open, self._open = self._open, False
        try:
            if was_open:
                self._state.settle(charges, release=self.hold_id)
            elif any(charges.values()):
                self._state.settle(charges)
        except StateUnavailable as exc:
            log.warning("%s", exc)

    def release(self) -> None:
        with self._lock:
            if not self._open:
                return
            self._open = False
        try:
            self._state.release(self.hold_id)
        except StateUnavailable as exc:
            log.warning("%s", exc)


class _Call:
    """Per-request state while a call moves through the guard."""

    __slots__ = (
        "guard",
        "adapter",
        "resource",
        "kwargs",
        "is_async",
        "async_raw_parse",
        "provider",
        "model",
        "tier",
        "mode",
        "streaming",
        "key",
        "scope",
        "hold",
        "flight",
        "kind",
        "_json",
        "_json_done",
        "_prompt_tokens",
        "_start_ns",
        "_probe_tick",
        "_out_chars",
        "_out_tokens",
        "_probe_at",
    )

    def __init__(
        self,
        guard: Parry,
        adapter: Adapter,
        resource: Any,
        kwargs: dict[str, Any],
        is_async: bool,
        async_raw_parse: bool,
        is_stream: bool = False,
        kind: str = "call",
    ):
        self.guard = guard
        self.kind = kind
        self.adapter = adapter
        self.resource = resource
        self.kwargs = kwargs
        self.is_async = is_async
        self.async_raw_parse = async_raw_parse
        self.provider = adapter.provider
        self.model = adapter.model(kwargs)
        self.tier = adapter.tier(kwargs)
        self.mode = raw_mode(kwargs)
        # A stream is requested either by a ``stream=True`` flag (OpenAI,
        # Anthropic) or by calling a dedicated streaming method (Google).
        self.streaming = kwargs.get("stream") is True or is_stream
        self.scope = guard._active_scope()  # tenant/budget scope at call time
        self.hold: _Hold | None = None
        self.flight: _Flight | None = None
        self._json: str | None = None
        self._json_done = False
        self._prompt_tokens: int | None = None
        self._start_ns = time.time_ns()  # wall-clock span start for observers
        self._probe_tick = 0  # throttles mid-stream budget probing
        self._out_chars = 0  # output text already token-counted by the probe
        self._out_tokens = 0
        self._probe_at = 0.0  # last shared-store probe (monotonic), for throttling
        self.key: str | None = None
        if (
            guard.cache
            and kind == "call"  # parse() results hold the caller's own classes
            and self.mode != "stream"
            and adapter.cacheable_request(kwargs)
        ):
            payload = self.payload_json()
            if payload is not None:
                client = getattr(resource, "_client", None)
                base_url = str(getattr(client, "base_url", ""))
                namespace = f"{self.provider}:{adapter.endpoint}:{base_url}"
                if guard.cache_partition == "scope" and self.scope is not None:
                    # Tenants never share entries (or see each other's timing).
                    namespace += f"\x00scope={self.scope}"
                self.key = Cache.make_key(namespace, payload)

    def payload_json(self) -> str | None:
        if not self._json_done:
            self._json_done = True
            try:
                self._json = request_json(self.kwargs)
            except Uncacheable as exc:
                log.debug("parry: request not hashable (%s); skipping cache", exc)
        return self._json

    def prompt_tokens(self) -> int:
        if self._prompt_tokens is None:
            payload = self.payload_json()
            try:
                self._prompt_tokens = estimate_tokens(payload, self.model) if payload else 0
            except ValueError:
                self._prompt_tokens = 0
        return self._prompt_tokens

    # --- cache -------------------------------------------------------------

    def _find(self) -> tuple[Any, int, float] | None:
        """The decoded cached response for this call's key, or None. Counts nothing."""
        g = self.guard
        assert self.key is not None
        found = g._cache.lookup(self.key)
        if found is None and g._store is not None:
            found = g._store.get(self.key)
            if found is not None:
                g._cache.set(self.key, *found)
        if found is None and g._remote is not None:
            found = g._remote.get(self.key)
            if found is not None:
                g._cache.set(self.key, *found)
        if found is None:
            return None
        blob, tokens, cost = found
        try:
            return decode_response(blob), tokens, cost
        except Exception as exc:
            log.debug("parry: dropping unreadable cache entry (%s)", exc)
            g._cache.invalidate(self.key)
            if g._store is not None:
                g._store.delete(self.key)
            if g._remote is not None:
                g._remote.delete(self.key)
            return None

    def _lead_or_follow(self, *, blocking: bool) -> _Flight | None:
        """Join the in-flight call for this key. Returns the flight to wait on,
        or None when this call is the leader (or must not wait)."""
        assert self.key is not None
        flight, leader = self.guard._join_flight(self.key)
        if leader:
            self.flight = flight
            return None
        if blocking and flight.owner == threading.get_ident():
            # The leader runs on this thread (an async task on this thread's
            # loop, or a re-entrant call): blocking here would deadlock it.
            return None
        return flight

    def lookup(self) -> Any:
        if self.key is None or self.streaming:
            return _MISS
        found = self._find()
        if found is None and self.guard.coalesce:
            flight = self._lead_or_follow(blocking=True)
            if flight is not None:
                flight.wait(_FLIGHT_WAIT)
                found = self._find()
                if found is not None:
                    self.guard._count("coalesced")
            elif self.flight is not None:
                found = self._find()  # a previous leader may have just stored it
        return self._serve(found)

    async def lookup_async(self) -> Any:
        if self.key is None or self.streaming:
            return _MISS
        found = self._find()
        if found is None and self.guard.coalesce:
            flight = self._lead_or_follow(blocking=False)
            if flight is not None:
                await flight.wait_async(_FLIGHT_WAIT)
                found = self._find()
                if found is not None:
                    self.guard._count("coalesced")
            elif self.flight is not None:
                found = self._find()
        return self._serve(found)

    def end_flight(self) -> None:
        """Wake the calls waiting on this leader (it has stored its response,
        or failed and they must go ahead on their own)."""
        if self.flight is not None:
            assert self.key is not None
            self.guard._end_flight(self.key, self.flight)
            self.flight = None

    def _serve(self, found: tuple[Any, int, float] | None) -> Any:
        g = self.guard
        if found is None:
            g._count("cache_misses")
            return _MISS
        obj, tokens, cost = found
        g._on_hit(tokens, cost)
        if g._store is not None:
            g._store.record(
                self.provider,
                self.model,
                0,
                0,
                0.0,
                False,
                scope=self.scope,
                tier=self.tier,
                cached=True,
                latency_ms=self._latency_ms(),
                saved_usd=cost,
            )
        log.debug("parry: cache hit %s:%s", self.provider, self.model)
        if g._observers:
            g._emit(self._event(obj, UsageDetail(0, 0), 0.0, False, cached=True, saved=cost))
        if self.mode == "raw":
            return AsyncCachedRawResponse(obj) if self.async_raw_parse else CachedRawResponse(obj)
        return obj

    def _max_tokens(self) -> int | None:
        kw = self.kwargs
        value = (
            kw.get("max_tokens") or kw.get("max_completion_tokens") or kw.get("max_output_tokens")
        )
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def apply_key(self) -> str | None:
        """Inject the next rotating key's auth header for this attempt, if a key
        pool is configured for the provider. Returns the key used (to penalize on
        a 429). The header is a non-semantic field, so the cache key is unchanged
        and a cached response is shared across keys."""
        ring = self.guard._keyrings.get(self.provider)
        if ring is None:
            return None
        key = ring.next_key()
        name, value = ring.header_for(key)
        headers = self.kwargs.get("extra_headers")
        headers = dict(headers) if headers and is_given(headers) else {}
        headers[name] = value
        self.kwargs["extra_headers"] = headers
        return key

    def _event(
        self,
        response: Any,
        detail: UsageDetail,
        cost: float,
        estimated: bool,
        *,
        cached: bool = False,
        saved: float = 0.0,
    ) -> CallEvent:
        return CallEvent(
            provider=self.provider,
            operation=self.adapter.endpoint,
            request_model=self.model,
            response_model=str(_get(response, "model") or self.model),
            tier=self.tier,
            usage=detail,
            cost_usd=cost,
            estimated=estimated,
            cached=cached,
            start_time_ns=self._start_ns,
            end_time_ns=time.time_ns(),
            max_tokens=self._max_tokens(),
            response_id=_get(response, "id"),
            saved_usd=saved,
        )

    # --- budget ------------------------------------------------------------

    def attempt_cap(self) -> int:
        """How many times parry may send this call.

        ``max_attempts`` bounds the total HTTP attempts, counting the retries
        the SDK makes inside each of parry's attempts (OpenAI-shaped and
        Anthropic clients retry twice by default). Without this the two layers
        multiply: 3 parry attempts x 3 SDK attempts = 9 requests per call during
        a 429 storm. A client with ``max_retries=0`` leaves parry as the only
        retry layer, with the full ``max_attempts``.
        """
        cap = self.guard._retry.max_attempts
        sdk = getattr(getattr(self.resource, "_client", None), "max_retries", 0)
        if not isinstance(sdk, int) or isinstance(sdk, bool) or sdk <= 0:
            return cap
        per = sdk + 1
        return max(1, max(cap, per) // per)

    def admit(self) -> None:
        """Check the budget and, if one applies, hold this call's worst-case cost
        until it is accounted. Raises ``BudgetExceeded`` / ``UnpricedModel``."""
        g = self.guard
        if not g._budget_applies(self.scope):
            return
        self.hold = g._admit(self.scope, self.model, self.prompt_tokens(), self._max_tokens())

    def release_hold(self) -> None:
        if self.hold is not None:
            self.hold.release()

    def stream_probe(self, acc: StreamAccumulator) -> None:
        """Called after each stream chunk: estimate spend so far and raise
        ``BudgetExceeded`` mid-generation if a runaway stream crosses the limit."""
        self._probe_tick += 1
        live = getattr(acc, "output_tokens", 0)  # Anthropic reports this cheaply
        if not live and self._probe_tick % 16:
            return  # tokenizing every chunk is wasteful; sample instead
        if self.guard._state.shared:
            # Each probe is a round trip to the shared store: a few per second
            # is plenty to stop a runaway stream.
            now = time.monotonic()
            if now - self._probe_at < _SHARED_PROBE_INTERVAL:
                return
            self._probe_at = now
        out = live or self._count_new_output(acc)
        if out <= 0:
            return
        est = self.guard._cost.compute(self.model, self.prompt_tokens(), out) or 0.0
        self.guard._stream_budget_guard(self.scope, self.model, est, self.hold)
        if self.hold is not None:
            self.hold.grow(est)  # concurrent calls see what this stream really costs

    def _count_new_output(self, acc: StreamAccumulator) -> int:
        """Running output-token estimate, tokenizing only the text added since
        the last probe (re-counting the whole output each time is quadratic in
        the stream's length). With several choices the new text is not all at
        the end, but the amount of it is what the estimate needs."""
        text = acc.output_text()
        if len(text) > self._out_chars:
            self._out_tokens += count_tokens(text[self._out_chars :], self.model)
            self._out_chars = len(text)
        return self._out_tokens

    def _stream_on_feed(self) -> Finish | None:
        g = self.guard
        if not g.enforce_stream_budget or not g._budget_applies(self.scope):
            return None
        return self.stream_probe

    def tpm_tokens(self) -> int:
        if not self.guard._tpm_configured:
            return 0
        max_out = self.kwargs.get("max_tokens") or self.kwargs.get("max_completion_tokens") or 0
        if not isinstance(max_out, int):
            max_out = 0
        return min(self.prompt_tokens() + max_out, 2**32 - 1)

    # --- completion --------------------------------------------------------

    def complete(self, result: Any) -> Any:
        if self.mode == "stream" or (self.mode == "raw" and self.streaming):
            self.account_unread()
            return result
        if self.mode == "raw":
            try:
                parsed = result.parse()
            except BaseException:
                self.release_hold()
                raise
            self.account(parsed)
            return result
        if self.streaming:
            stream = instrument_stream(
                result, self.adapter.accumulator(), self.on_stream_done, self._stream_on_feed()
            )
            self._release_hold_on_gc(stream)
            return stream
        self.account(result)
        return result

    async def complete_async(self, result: Any) -> Any:
        if self.mode == "stream" or (self.mode == "raw" and self.streaming):
            self.account_unread()
            return result
        if self.mode == "raw":
            try:
                parsed = result.parse()
                if inspect.isawaitable(parsed):
                    parsed = await parsed
            except BaseException:
                self.release_hold()
                raise
            self.account(parsed)
            return result
        if self.streaming:
            stream = instrument_async_stream(
                result, self.adapter.accumulator(), self.on_stream_done, self._stream_on_feed()
            )
            self._release_hold_on_gc(stream)
            return stream
        self.account(result)
        return result

    def _latency_ms(self) -> float:
        """Wall time from the call entering the guard until now (for the ledger)."""
        return (time.time_ns() - self._start_ns) / 1e6

    def _release_hold_on_gc(self, stream: Any) -> None:
        """A stream that is dropped without being read or closed never reports
        back, so its hold would pin budget forever. Release it when the stream
        object is collected (``release`` is a no-op if the stream settled)."""
        hold = self.hold
        if hold is None:
            return
        try:
            weakref.finalize(stream, hold.release)
        except TypeError:  # not weak-referenceable: don't risk leaking the hold
            hold.release()

    def account_unread(self) -> None:
        """Bill a response parry cannot read (``.with_streaming_response``, or a
        raw streamed response): its body goes straight to the caller, so its
        usage is never seen. Charge the worst case instead: the prompt estimate
        plus ``max_tokens`` of output. Over-counting keeps the budget a hard
        stop; releasing the hold would let these calls spend without limit."""
        self.account_estimate(UsageDetail(self.prompt_tokens(), self._max_tokens() or 0))

    def account_estimate(self, detail: UsageDetail, response: Any = None) -> None:
        """Charge an estimated usage (no provider-reported counts)."""
        try:
            cost = self.guard._record_tiered(
                self.provider,
                self.model,
                detail,
                self.tier,
                True,
                scope=self.scope,
                latency_ms=self._latency_ms(),
            )
            self.guard._charge(self.scope, cost, self.hold)
            if self.guard._observers:
                self.guard._emit(self._event(response, detail, cost, True))
        except Exception as exc:  # bookkeeping must never break the user's call
            log.warning("parry: bookkeeping failed for %s:%s (%s)", self.provider, self.model, exc)
        finally:
            self.release_hold()

    def account_snapshot(self, stream: Any) -> None:
        """Bill a helper stream (Anthropic ``messages.stream()``) from the
        message snapshot it accumulated. A stream closed before it finished
        has no final usage yet, so its output is counted from the text."""
        snap = None
        if stream is not None:
            try:
                snap = stream.current_message_snapshot
            except Exception:  # nothing received yet
                snap = None
        if snap is None:
            self.account_estimate(UsageDetail(self.prompt_tokens(), 0))
            return
        detail = self.adapter.usage_detailed(snap)
        if detail is not None and _get(snap, "stop_reason"):
            self.account(snap)
            return
        text = "".join(
            str(_get(block, "text", "") or "") for block in (_get(snap, "content", None) or [])
        )
        out = count_tokens(text, self.model) if text else 0
        if detail is None:
            detail = UsageDetail(self.prompt_tokens(), out)
        else:
            detail = detail._replace(output=max(detail.output, out))
        self.account_estimate(detail, snap)

    def account(self, response: Any) -> None:
        try:
            self._account(response)
        finally:
            self.release_hold()  # after the charge, so the spend is never uncounted

    def _account(self, response: Any) -> None:
        try:
            detail = self.adapter.usage_detailed(response)
            estimated = detail is None
            if detail is None:
                detail = UsageDetail(self.prompt_tokens(), 0)
            model = _get(response, "model") or self.model
            cost = self.guard._record_tiered(
                self.provider,
                str(model),
                detail,
                self.tier,
                estimated,
                scope=self.scope,
                latency_ms=self._latency_ms(),
            )
            self.guard._charge(self.scope, cost, self.hold)
            if self.key is not None and self.adapter.cacheable_response(response):
                blob = encode_response(response)
                persist = not self.guard._pii_blocks_persist(self, blob)
                self.guard._store_entry(self.key, blob, detail.total_tokens, cost, persist=persist)
            if self.guard._observers:
                self.guard._emit(self._event(response, detail, cost, estimated))
        except Exception as exc:  # bookkeeping must never break the user's call
            log.warning("parry: bookkeeping failed for %s:%s (%s)", self.provider, self.model, exc)

    def on_stream_done(self, acc: StreamAccumulator) -> None:
        try:
            self._on_stream_done(acc)
        finally:
            self.release_hold()

    def _on_stream_done(self, acc: StreamAccumulator) -> None:
        try:
            detail = acc.usage_detail
            estimated = acc.usage is None
            if detail is None:
                if acc.usage is None:
                    detail = UsageDetail(
                        self.prompt_tokens(), count_tokens(acc.output_text(), self.model)
                    )
                else:
                    detail = UsageDetail(acc.usage[0], acc.usage[1])
            cost = self.guard._record_tiered(
                self.provider,
                self.model,
                detail,
                self.tier,
                estimated,
                scope=self.scope,
                latency_ms=self._latency_ms(),
            )
            self.guard._charge(self.scope, cost, self.hold)
            final = acc.result() if (self.guard._observers or self.key is not None) else None
            if self.guard._observers:
                self.guard._emit(self._event(final, detail, cost, estimated))
            if self.key is not None and final is not None:
                blob = encode_response(final)
                persist = not self.guard._pii_blocks_persist(self, blob)
                self.guard._store_entry(self.key, blob, detail.total_tokens, cost, persist=persist)
        except Exception as exc:
            log.warning(
                "parry: stream bookkeeping failed for %s:%s (%s)", self.provider, self.model, exc
            )


class _MeteredStreamManager:
    """Wraps an SDK stream manager so the call is rate-limited when the request
    is actually sent (on enter) and billed when the stream closes (on exit).
    Everything else is forwarded to the SDK's manager."""

    def __init__(self, manager: Any, call: _Call) -> None:
        self._manager = manager
        self._call = call
        self._stream: Any = None
        self._done = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager, name)

    def _finish(self, *, failed: bool = False) -> None:
        if self._done:
            return
        self._done = True
        if failed:
            self._call.release_hold()  # the request was refused: nothing billed
        else:
            self._call.account_snapshot(self._stream)

    def __enter__(self) -> Any:
        g, waited = self._call.guard, None
        while True:
            wait, waited = g._rate_wait(self._call, waited)
            if wait <= 0:
                break
            time.sleep(wait)
        token = _state.inside.set(True)
        try:
            self._stream = self._manager.__enter__()
        except BaseException:
            self._finish(failed=True)
            raise
        finally:
            _state.inside.reset(token)
        return self._stream

    def __exit__(self, *exc: Any) -> Any:
        try:
            return self._manager.__exit__(*exc)
        finally:
            self._finish()

    async def __aenter__(self) -> Any:
        g, waited = self._call.guard, None
        while True:
            wait, waited = g._rate_wait(self._call, waited)
            if wait <= 0:
                break
            await asyncio.sleep(wait)
        token = _state.inside.set(True)
        try:
            self._stream = await self._manager.__aenter__()
        except BaseException:
            self._finish(failed=True)
            raise
        finally:
            _state.inside.reset(token)
        return self._stream

    async def __aexit__(self, *exc: Any) -> Any:
        try:
            return await self._manager.__aexit__(*exc)
        finally:
            self._finish()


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


class Parry:
    """A guard rail for LLM calls: cache, rate limit, cost tracking and retry.

    Use it globally with ``parry.install()``, for a block of code with
    ``with Parry(...):``, or for one client with ``guard.wrap(client)``.
    """

    def __init__(
        self,
        *,
        cache: bool = True,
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
        cache_partition: Literal["scope"] | None = None,
    ) -> None:
        if on_rate_limit not in ("wait", "raise"):
            raise ValueError("on_rate_limit must be 'wait' or 'raise'")
        if on_unpriced not in ("raise", "ignore"):
            raise ValueError("on_unpriced must be 'raise' or 'ignore'")
        if cache_partition not in (None, "scope"):
            raise ValueError("cache_partition must be None or 'scope'")
        if cache_size is None or cache_size < 1:
            raise ValueError(
                "cache_size must be a positive integer; use cache=False to disable caching"
            )
        if cache_max_bytes is not None and cache_max_bytes < 1:
            raise ValueError("cache_max_bytes must be positive, or None for no memory bound")
        self.cache = cache
        self.rate_limit = rate_limit
        self.cost_tracking = cost_tracking
        self.retry = retry
        # Budgets (guard-wide and scoped) live in a state backend: in process by
        # default, or a shared SQLite/Redis store every process sees.
        self._state: BudgetState = open_state(state) if state is not None else BudgetBook()
        self._budget_period = period_seconds(budget_period)
        self._max_cost_usd: float | None = None
        self.max_cost_usd = max_cost_usd
        self.cache_partition = cache_partition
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
        self._warned_unpriced: set[str] = set()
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
            self._state.configure(GLOBAL, value, self._budget_period)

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

    def set_pricing(self, model: str, input_per_million: float, output_per_million: float) -> Parry:
        """Price a model the built-in table does not know (or override it)."""
        self._cost.set_pricing(model, input_per_million, output_per_million)
        self._warned_unpriced.discard(model)
        return self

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
        (bearer token for OpenAI-shaped SDKs, ``x-api-key`` for Anthropic).
        """
        if not keys:
            raise ValueError("set_keys needs at least one key")
        auth = header or _AUTH_HEADERS.get(provider, _DEFAULT_AUTH_HEADER)
        if "{key}" not in auth[1]:
            raise ValueError("header template must contain '{key}'")
        self._keyrings[provider] = _Keyring(provider, list(keys), auth)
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
        if self._store is not None:
            self._store.close()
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
        if _state.disabled() or not self._budget_applies(scope):
            return
        need, unpriced = self._need(model, prompt_tokens)
        adm = self._state.admit(self._budget_scopes(scope), need, unpriced=unpriced)
        if adm.rejection is not None:
            self._reject(adm.rejection, model, need)

    def _budget_scopes(self, scope: str | None) -> list[str]:
        out = [scope] if scope is not None else []
        if self._max_cost_usd is not None or not self._state.shared:
            out.append(GLOBAL)
        return out

    def _budget_applies(self, scope: str | None) -> bool:
        if self._max_cost_usd is not None:
            return True
        if scope is None:
            return False
        return self._state.shared or self._state.has(scope)

    def _need(self, model: str, prompt_tokens: int) -> tuple[float, bool]:
        if not model:
            return 0.0, False
        need = self._cost.compute(model, prompt_tokens, 0) or 0.0
        unpriced = self.on_unpriced == "raise" and self._cost.price(model) is None
        return need, unpriced

    def _reject(self, rej: Rejection, model: str, need: float) -> None:
        self._count("budget_rejections")
        if rej.kind == "unpriced":
            raise UnpricedModel(model, rej.committed, rej.limit)
        estimate = 0.0 if rej.kind == "exhausted" else need
        raise BudgetExceeded(rej.committed, rej.limit, estimate, model)

    def _admit(
        self, scope: str | None, model: str, prompt_tokens: int, max_output: int | None
    ) -> _Hold | None:
        """Check a call against its budgets and hold its worst-case cost, as one
        atomic step (across processes, with a shared state)."""
        out = max_output if (self.budget_reserve_output and max_output) else 0
        worst = (self._cost.compute(model, prompt_tokens, out) or 0.0) if model else 0.0
        need, unpriced = self._need(model, prompt_tokens)
        adm = self._state.admit(self._budget_scopes(scope), need, hold=worst, unpriced=unpriced)
        if adm.rejection is not None:
            self._reject(adm.rejection, model, need)
        if adm.hold_id is None:
            return None
        return _Hold(self._state, adm.hold_id, adm.scopes, worst)

    def _charge(self, scope: str | None, cost: float, hold: _Hold | None = None) -> None:
        """Charge a billed call to its budgets (and drop its hold)."""
        if hold is not None:
            names: tuple[str, ...] = hold.scopes
        elif not self._state.shared or self._budget_applies(scope):
            names = tuple(self._budget_scopes(scope))
        else:
            names = ()
        charges = {n: cost for n in names if n != GLOBAL or self.cost_tracking}
        if hold is not None:
            hold.settle(charges)
        elif cost and charges:
            try:
                self._state.settle(charges)
            except StateUnavailable as exc:
                log.warning("%s", exc)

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
            raise BudgetExceeded(rej.committed, rej.limit, est_cost, model)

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
        self, scope: str, max_cost_usd: float, *, period: str | float | None = None
    ) -> Parry:
        """Cap spend for a named ``scope`` at ``max_cost_usd``.

        ``period`` makes it a rolling budget that resets on its own: ``"minute"``,
        ``"hour"``, ``"day"`` or a number of seconds. ``None`` never resets (until
        ``reset_stats()``). Scope a call with ``with guard.scope(scope): ...``.
        """
        self._state.configure(scope, max_cost_usd, period_seconds(period))
        return self

    def remove_budget(self, scope: str) -> bool:
        """Drop a scope's budget. Returns True if one was set."""
        return self._state.remove(scope)

    def budget_remaining(self, scope: str | None = None) -> float | None:
        """Dollars left in ``scope`` this period, or ``None`` if it has no budget.
        With no argument, uses the active scope."""
        return self._state.available(self._resolve_scope(scope))

    def _resolve_scope(self, scope: str | None) -> str | None:
        return scope if scope is not None else self._active_scope()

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

    def _settle_tool(self, res: ToolReservation, actual: float) -> None:
        charges = {n: actual for n in res._scopes}
        if res._hold_id is not None:
            self._state.settle(charges, release=res._hold_id)
        elif actual and charges:
            self._state.settle(charges)
        with self._lock:
            self._tool_spend += actual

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
        self._charge(None, cost)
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

    def _record(
        self, provider: str, model: str, input_tokens: int, output_tokens: int, estimated: bool
    ) -> float:
        if not self.cost_tracking:
            return self._cost.compute(model, input_tokens, output_tokens) or 0.0
        cost = self._cost.record(provider, model, input_tokens, output_tokens, estimated)
        if cost is None and model not in self._warned_unpriced:
            self._warned_unpriced.add(model)
            log.warning(
                "parry: no pricing for model %r; its cost is recorded as $0 and does not count "
                "toward max_cost_usd. Use guard.set_pricing(%r, input_per_million=..., "
                "output_per_million=...) to fix.",
                model,
                model,
            )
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
        if cost is None and model not in self._warned_unpriced:
            self._warned_unpriced.add(model)
            log.warning(
                "parry: no pricing for model %r; its cost is recorded as $0 and does not count "
                "toward max_cost_usd. Use guard.set_pricing(%r, input_per_million=..., "
                "output_per_million=...) to fix.",
                model,
                model,
            )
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
            rpm, tpm = rule.get("requests_per_minute"), rule.get("tokens_per_minute")
            wait = (
                self._state.acquire(f"{provider}:{model}", rpm, tpm, rule.get("burst"), tokens)
                if (rpm or tpm)
                else 0.0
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
        retryable, retry_after = self._retry.classify(exc)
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
        try:
            hit = call.lookup()
            if hit is not _MISS:
                return hit
            call.admit()
            try:
                result = self._send(call, original, resource, kwargs)
            except BaseException:
                call.release_hold()  # nothing was billed (or nothing we can see)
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
            try:
                return original(resource, **kwargs)
            except Exception as exc:
                self._penalize_key(call.provider, key, exc)
                delay = self._retry_delay(exc, attempt, cap)
                if delay is None:
                    self._count("errors")
                    raise
                time.sleep(delay)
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
        try:
            hit = await call.lookup_async()
            if hit is not _MISS:
                return hit
            call.admit()
            try:
                result = await self._send_async(call, original, resource, kwargs)
            except BaseException:
                call.release_hold()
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
        call.admit()
        try:
            call.apply_key()
            manager = original(resource, **kwargs)
        except BaseException:
            call.release_hold()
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
            try:
                result = original(resource, **kwargs)
                if inspect.isawaitable(result):
                    result = await result
                return result
            except Exception as exc:
                self._penalize_key(call.provider, key, exc)
                delay = self._retry_delay(exc, attempt, cap)
                if delay is None:
                    self._count("errors")
                    raise
                await asyncio.sleep(delay)
                attempt += 1
