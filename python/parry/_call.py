"""The per-call lifecycle: cache hits, flights, key rotation, retries and accounting."""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
import weakref
from contextlib import suppress
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from . import _exact, _state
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
from ._budget import GLOBAL
from ._calibrate import observe, response_headers
from ._deprecations import PARTITION, SAMPLED, warn_once
from ._errors import LoopDetected, ParryError
from ._errors_classify import maybe_billed
from ._holds import _Hold
from ._keys import auth_header_for
from ._parry_native import Cache, count_tokens, estimate_tokens
from ._runs import cache_tenant
from ._stats import CallEvent
from ._stream import Finish, instrument_async_stream, instrument_stream

if TYPE_CHECKING:
    from ._guard import Parry

log = logging.getLogger("parry")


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
#: Host suffixes that serve OpenAI chat models and want ``max_completion_tokens``.
_OPENAI_HOST_SUFFIXES = (
    ".openai.azure.com",
    ".cognitiveservices.azure.com",
    ".services.ai.azure.com",
)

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
        "transport",
        "http_attempts",
        "last_http_error",
        "retry_counted",
        "_charged_attempts",
        "_reasoning_exhausted",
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
        # parry's transport on the client, if any: it then sees each HTTP attempt.
        self.transport = _state.transport_of(getattr(resource, "_client", None))
        self.http_attempts = 0  # attempts the transport has seen
        self.last_http_error: BaseException | None = None
        self.retry_counted = False  # the coming attempt is already in stats().retries
        self._charged_attempts = False  # a timed-out attempt was billed
        self._reasoning_exhausted = False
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
                partition = cache_tenant(guard, self.scope)
                if partition is not None:
                    if guard.cache_partition == "scope":
                        # Tenants never share entries (or see each other's timing).
                        namespace += f"\x00scope={partition}"
                    elif guard._partition_unset:
                        warn_once(guard, PARTITION)
                if guard.cache is True and adapter.sampled(kwargs):
                    warn_once(guard, SAMPLED)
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
        if ring is None or self.transport is not None:  # the transport does it per attempt
            return None
        key = ring.next_key()
        name, value = auth_header_for(ring, key, getattr(self.resource, "_client", None))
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
            cache_key=self.key,
            scope=self.scope,
            clamped_max_tokens=self.hold.clamped_to if self.hold is not None else None,
            reasoning_exhausted=self._reasoning_exhausted,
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
        per = self._sdk_attempts()
        if self.transport is not None:
            # Attempts are counted as they happen, and parry does the retrying.
            return max(cap, per)
        return max(1, max(cap, per) // per)

    def _sdk_attempts(self) -> int:
        """HTTP attempts the SDK makes for one method call, by its own settings."""
        sdk = getattr(getattr(self.resource, "_client", None), "max_retries", 0)
        if not isinstance(sdk, int) or isinstance(sdk, bool) or sdk <= 0:
            return 1
        return sdk + 1

    def next_http_attempt(self) -> None:
        """Called by the transport before each HTTP attempt of this call. Refuses
        one past the cap, or one a strict budget can no longer pay for."""
        if self.http_attempts:
            last = self.last_http_error
            if self.guard.retry and last is not None and self.http_attempts >= self.attempt_cap():
                raise last  # the SDK retries a timeout on its own: stop it here
            if not self.retry_counted:
                self.guard._count("retries")
            self.recheck_budget()
        self.retry_counted = False
        self.http_attempts += 1

    def recheck_budget(self) -> None:
        """Before a retry that follows a billed timeout: the hold covers one
        attempt, so a strict budget must still have room for another."""
        hold = self.hold
        if hold is None or not hold.strict or not self._charged_attempts:
            return
        rej = self.guard._state.check(hold.scopes, hold.amount, hold.hold_id)
        if rej is not None:
            self.guard._reject(rej, self.model, hold.amount)

    def attempt_failed(self, exc: BaseException, key: str | None) -> None:
        """Bookkeeping for a failed attempt the transport did not see."""
        if self.http_attempts:
            return
        self.account_attempt(exc)  # a timeout may still have been billed
        self.guard._penalize_key(self.provider, key, exc)
        self.observe(exc, key)

    def observe(self, result: Any, key: str | None = None) -> None:
        """Read rate-limit headers off an SDK result or error that carries them,
        when no transport has read them already."""
        if self.http_attempts:
            return
        try:
            observe(self.guard, self.provider, self.model, response_headers(result), key)
        except Exception as exc:  # reading headers must never break a call
            log.debug("parry: could not read rate-limit headers (%s)", exc)

    def admit(self) -> None:
        """Check the budget and, if one applies, hold this call's worst-case cost
        until it is accounted. Raises ``BudgetExceeded`` / ``UnpricedModel`` /
        ``UnboundedOutput``.

        When a strict budget applied, the request goes out with an output cap:
        the one the caller set (lowered if the budget could not afford it and
        clamping is on) or, if they set none, the worst case parry held.

        Near a limit (or with tools or media, under ``exact_tokens``) the
        prompt is first counted by the provider."""
        g = self.guard
        if not g._budget_applies(self.scope):
            return
        if _exact.should_count(self):
            self._use_exact(g._counter.count(self))
        self._hold_budget()

    async def admit_async(self) -> None:
        """:meth:`admit` for async calls: the exact count is awaited."""
        g = self.guard
        if not g._budget_applies(self.scope):
            return
        if _exact.should_count(self):
            self._use_exact(await g._counter.count_async(self))
        self._hold_budget()

    def _use_exact(self, tokens: int | None) -> None:
        """Take the provider's prompt-token count in place of the local estimate."""
        if tokens is not None:
            self._prompt_tokens = tokens
            self.guard._count("exact_counts")

    def _hold_budget(self) -> None:
        g = self.guard
        param = self.output_param()
        strict_out = self.strict_output_tokens()
        hold = g._admit(
            self.scope,
            self.model,
            self.prompt_tokens(),
            self._max_tokens(),
            strict_output=strict_out,
            offer_strict=True,
            clampable=param is not None,
            tier=self.tier,
        )
        self.hold = hold
        if hold is None or not hold.strict or param is None:
            return
        if hold.clamped_to is not None:
            self.kwargs[self._max_tokens_key() or param] = hold.clamped_to
            g._count("clamped")
        elif strict_out is not None and self._max_tokens() is None:
            self.kwargs[param] = strict_out

    def output_param(self) -> str | None:
        """The request parameter parry injects to cap output, or ``None`` when
        the endpoint has none. OpenAI's chat endpoint takes ``max_completion_tokens``
        (``max_tokens`` is rejected by o-series models), but other servers behind
        the OpenAI SDK (a local server, a proxy, Groq, Together) often only know
        ``max_tokens``, so that is sent unless the client targets OpenAI or Azure."""
        param = self.adapter.max_tokens_param
        if param != "max_completion_tokens":
            return param
        client = getattr(self.resource, "_client", None)
        host = (urlparse(str(getattr(client, "base_url", "") or "")).hostname or "").lower()
        if host in ("", "api.openai.com") or host.endswith(_OPENAI_HOST_SUFFIXES):
            return param
        return "max_tokens"

    def _max_tokens_key(self) -> str | None:
        """The request key the caller used for the output cap, if any."""
        for name in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            value = self.kwargs.get(name)
            if value and isinstance(value, int) and not isinstance(value, bool):
                return name
        return None

    def reserve_output_tokens(self) -> int:
        """Output tokens held under the default (reserve) rule."""
        return self.guard._reserve_out(self._max_tokens())

    def strict_output_tokens(self) -> int | None:
        """The most output this call can produce, for a strict budget: the
        caller's ``max_tokens``, else the model's maximum output (cut to what is
        left of its context window after the prompt), else ``None`` (unbounded).
        Needs a known output parameter to inject, so adapters without one
        return ``None`` unless the caller set a cap."""
        if not self.adapter.has_output:
            return 0
        capped = self._max_tokens()
        if capped is not None:
            return capped
        if self.output_param() is None:
            return None
        limits = self.guard._cost.limits(self.model)
        if limits is None or limits[0] is None:
            return None
        max_out, ctx = limits
        if ctx is None:
            return max_out
        return max(1, min(max_out, ctx - self.prompt_tokens()))

    def _storable(self) -> bool:
        """False when parry lowered the request's output cap: the response was
        cut short, and the cache key is for the request as the caller wrote it."""
        return self.hold is None or self.hold.clamped_to is None

    def release_hold(self) -> None:
        if self.hold is not None:
            self.hold.release()

    def loop_check(self) -> None:
        """Count this call against the runs it is part of (raises
        :class:`RunLimitExceeded`), then ask the loop breaker whether it
        continues a loop (raises :class:`LoopDetected`). Runs before the cache lookup, so hits count."""
        g = self.guard
        for run in g._runs_var.get():
            run.admit_call()
        if not g._circuits.active:
            return
        payload = self.payload_json()
        key = None
        if payload:
            key = Cache.make_key(f"loop:{self.provider}:{self.adapter.endpoint}", payload)
        try:
            g._circuits.before(self.scope, key)
        except LoopDetected:
            g._count("loops_detected")
            raise

    def fail(self, exc: BaseException) -> None:
        """The call ended without a response: drop its hold, and tell the loop
        breaker if the provider (not parry) caused it."""
        self.release_hold()
        if isinstance(exc, Exception) and not isinstance(exc, ParryError):
            self.guard._circuits.on_error(self.scope)

    def stream_probe(self, acc: StreamAccumulator) -> None:
        """Called after each stream chunk: estimate spend so far and raise
        ``BudgetExceeded`` mid-generation if a runaway stream crosses the limit."""
        self._probe_tick += 1
        if self.hold is not None:
            self.hold.renew(time.monotonic())  # a long stream must not lose its hold's TTL
        if not self.guard.enforce_stream_budget:
            return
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
        est = (
            self.guard._cost.compute_tiered(self.model, self.prompt_tokens(), out, tier=self.tier)
            or 0.0
        )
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
        if not g._budget_applies(self.scope):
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
        self.guard._circuits.on_success(self.scope)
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
                result,
                self.adapter.accumulator(),
                self.on_stream_done,
                self._stream_on_feed(),
                self,
            )
            self._release_hold_on_gc(stream)
            return stream
        self.account(result)
        return result

    async def complete_async(self, result: Any) -> Any:
        self.guard._circuits.on_success(self.scope)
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
                result,
                self.adapter.accumulator(),
                self.on_stream_done,
                self._stream_on_feed(),
                self,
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
        plus the output tokens the hold was sized for (``max_tokens``, the
        default output allowance, or a strict budget's worst case). Over-counting
        keeps the budget a hard stop; releasing the hold would let these calls
        spend without limit."""
        out = self.hold.out_tokens if self.hold is not None else self.reserve_output_tokens()
        self.account_estimate(UsageDetail(self.prompt_tokens(), out))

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

    def account_attempt(self, exc: BaseException) -> None:
        """Charge a failed attempt the provider may have billed (a timeout: the
        request was sent and the model may have run on). The prompt is billed
        from the local estimate; a strict budget also bills the output it held
        for, since that is the most the attempt can have cost. The hold stays,
        because the call may go on to retry."""
        if not maybe_billed(exc):
            return
        g = self.guard
        try:
            hold = self.hold
            out = hold.out_tokens if hold is not None and hold.strict else 0
            detail = UsageDetail(self.prompt_tokens(), out)
            cost = g._record_tiered(
                self.provider,
                self.model,
                detail,
                self.tier,
                True,
                scope=self.scope,
                latency_ms=self._latency_ms(),
            )
            self._charged_attempts = True
            if hold is None:
                g._charge(self.scope, cost)
            else:
                hold.charge({n: cost for n in hold.scopes if n != GLOBAL or g.cost_tracking})
                g._check_alerts(hold.scopes)
            if g._observers:
                g._emit(self._event(None, detail, cost, True))
        except Exception as err:  # bookkeeping must never break the user's call
            log.warning("parry: bookkeeping failed for %s:%s (%s)", self.provider, self.model, err)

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
            self._note_reasoning(self.adapter.reasoning_exhausted(response, detail))
            cacheable = self._storable() and self.adapter.cacheable_response(response)
            if self.key is not None and cacheable:
                blob = encode_response(response)
                persist = not self.guard._pii_blocks_persist(self, blob)
                self.guard._store_entry(self.key, blob, detail.total_tokens, cost, persist=persist)
            if self.guard._observers:
                self.guard._emit(self._event(response, detail, cost, estimated))
        except Exception as exc:  # bookkeeping must never break the user's call
            log.warning("parry: bookkeeping failed for %s:%s (%s)", self.provider, self.model, exc)

    def _note_reasoning(self, exhausted: bool) -> None:
        if exhausted:
            self._reasoning_exhausted = True
            self.guard._count("reasoning_exhausted")

    def on_stream_done(self, acc: StreamAccumulator) -> None:
        if self.last_http_error is not None and acc.usage is None and not acc.output_text():
            self.release_hold()  # never got a response; the transport billed any timeout
            return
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
            if not acc.complete:
                # Closed or broken mid-stream: the provider's usage, if we saw any,
                # is the start-of-stream figure (Anthropic reports 1 output token
                # there). What was streamed is the better floor.
                seen = count_tokens(acc.output_text(), self.model)
                detail = detail._replace(output=max(detail.output, seen))
                estimated = True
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
            self._note_reasoning(acc.reasoning_exhausted())
            final = acc.result() if (self.guard._observers or self.key is not None) else None
            if self.guard._observers:
                self.guard._emit(self._event(final, detail, cost, estimated))
            if self.key is not None and final is not None and self._storable():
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

    def _finish(self, *, failed: BaseException | None = None) -> None:
        if self._done:
            return
        self._done = True
        if failed is not None:
            self._call.fail(failed)  # the request was refused: nothing billed
        else:
            self._call.guard._circuits.on_success(self._call.scope)
            self._call.account_snapshot(self._stream)

    def __enter__(self) -> Any:
        g, waited = self._call.guard, None
        while True:
            wait, waited = g._rate_wait(self._call, waited)
            if wait <= 0:
                break
            time.sleep(wait)
        token = _state.inside.set(True)
        current = _state.current_call.set(self._call)
        try:
            self._stream = self._manager.__enter__()
            self._call.observe(self._stream)
        except BaseException as exc:
            self._call.observe(exc)
            self._finish(failed=exc)
            raise
        finally:
            _state.current_call.reset(current)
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
        current = _state.current_call.set(self._call)
        try:
            self._stream = await self._manager.__aenter__()
            self._call.observe(self._stream)
        except BaseException as exc:
            self._call.observe(exc)
            self._finish(failed=exc)
            raise
        finally:
            _state.current_call.reset(current)
            _state.inside.reset(token)
        return self._stream

    async def __aexit__(self, *exc: Any) -> Any:
        try:
            return await self._manager.__aexit__(*exc)
        finally:
            self._finish()
