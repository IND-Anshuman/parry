"""parry's HTTP transport: the layer that sees every request an SDK sends.

It wraps the transport of an ``httpx`` or ``httpx2`` client. A request falls in
one of two groups:

* It belongs to a call parry's method hook is running. The hook does the
  metering; the transport adds what only HTTP shows: each real attempt (with the
  SDK's own retries), a fresh pooled key per attempt, and the rate-limit headers.
* No hook saw it (an endpoint parry does not hook, ``client.post``, a renamed
  SDK method, no ``install()`` at all). The transport then checks the budget and
  the rate limit and bills it from the response body. It does not cache.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import sys
import time
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from . import _state
from ._calibrate import observe
from ._call import _Call
from ._errors import ParryError
from ._errors_classify import HTTPFailure, _is_quota_exhausted, _is_rate_limit
from ._keys import auth_header_for
from ._wire import is_stream, recognise, stream_events

if TYPE_CHECKING:
    from ._guard import Parry

log = logging.getLogger("parry")


def _library(obj: Any) -> ModuleType:
    """``httpx`` or ``httpx2``, whichever ``obj`` comes from."""
    return sys.modules[type(obj).__module__.partition(".")[0]]


# --- refusals -------------------------------------------------------------------

_refusal_classes: dict[str, type] = {}


def _refuse(request: Any, exc: ParryError) -> Any:
    """Deliver parry's refusal to the caller. SDKs turn an exception from the
    transport into a connection error (and retry it), so for them the refusal
    travels as a 403 that raises it once the SDK handles the status: OpenAI-style
    SDKs call ``raise_for_status``, Anthropic's reads ``text`` for its own error.
    ``is_success`` must not raise: newer Anthropic SDKs read it while sending."""
    if not any(name.lower().startswith("x-stainless-") for name in request.headers):
        raise exc
    lib = _library(request)
    cls = _refusal_classes.get(lib.__name__)
    if cls is None:

        def raise_for_status(self: Any) -> Any:
            raise self._parry_error

        cls = type(
            "RefusedResponse",
            (lib.Response,),
            {"raise_for_status": raise_for_status, "text": property(raise_for_status)},
        )
        _refusal_classes[lib.__name__] = cls
    response = cls(
        403,
        headers={"x-should-retry": "false"},
        json={"error": {"type": type(exc).__name__, "message": str(exc)}},
        request=request,
    )
    response._parry_error = exc
    return response


# --- one HTTP attempt -------------------------------------------------------------


class _Attempt:
    """What both groups share: the pooled key and the rate-limit headers."""

    def __init__(self, call: _Call) -> None:
        self.call = call
        self.guard = call.guard
        self.key: str | None = None

    def use_key(self, request: Any, client: Any) -> None:
        ring = self.guard._keyrings.get(self.call.provider)
        if ring is not None:
            self.key = ring.next_key()
            name, value = auth_header_for(ring, self.key, client)
            request.headers[name] = value

    def observe(self, headers: Any) -> None:
        try:
            observe(self.guard, self.call.provider, self.call.model, headers, self.key)
        except Exception as exc:  # reading headers must never break a call
            log.debug("parry: could not read rate-limit headers (%s)", exc)

    def failure(self, response: Any, raw: bytes) -> tuple[HTTPFailure, Any]:
        """Classify an error response and rebuild it around the body that was
        read, with ``x-should-retry: false`` when the SDK must not retry it."""
        headers = response.headers
        rebuilt = _library(response).Response(
            response.status_code,
            headers=headers,
            content=raw,
            extensions=response.extensions,
        )
        try:
            body = json.loads(rebuilt.content)
        except ValueError:
            body = None
        exc = HTTPFailure(response.status_code, headers, body)
        self.observe(headers)
        ring = self.guard._keyrings.get(self.call.provider)
        if ring is not None and self.key is not None and _is_rate_limit(exc):
            ring.penalize(self.key, self.guard._retry.classify(exc)[1])
        if _is_quota_exhausted(exc) or self.parry_retries():
            rebuilt.headers["x-should-retry"] = "false"
        return exc, rebuilt

    # Overridden per group.
    def parry_retries(self) -> bool:
        return False

    def prepare(self, request: Any) -> Any:
        return request

    def rate_wait(self) -> float:
        return 0.0

    def failed(self, exc: BaseException) -> None: ...

    def abandon(self) -> None: ...

    def error(self, response: Any, raw: bytes) -> Any:
        return self.failure(response, raw)[1]

    def ok(self, response: Any, is_async: bool) -> Any:
        self.observe(response.headers)
        return response


class _HookedAttempt(_Attempt):
    """An attempt of a call the method hook is running."""

    def parry_retries(self) -> bool:
        # The hook retries with parry's backoff; two layers would multiply. A
        # stream manager is the exception: only the SDK can retry its connect.
        return self.guard.retry and self.call.kind != "stream_helper"

    def prepare(self, request: Any) -> Any:
        self.call.next_http_attempt()
        self.use_key(request, getattr(self.call.resource, "_client", None))
        return request

    def failed(self, exc: BaseException) -> None:
        self.call.last_http_error = exc
        self.call.account_attempt(exc)  # a timeout may still have been billed

    def ok(self, response: Any, is_async: bool) -> Any:
        self.call.last_http_error = None
        return super().ok(response, is_async)


class _WireAttempt(_Attempt):
    """A request no hook saw: admitted, limited and billed here."""

    def __init__(self, call: _Call, body: dict[str, Any]) -> None:
        super().__init__(call)
        self.body = body
        self._waited: float | None = None

    def prepare(self, request: Any) -> Any:
        call = self.call
        self.guard._count("requests")
        _state.note_intercept()
        call.loop_check()
        before = dict(call.kwargs)
        if self.guard._budget_applies(call.scope):
            call._hold_budget()
        injected = {k: v for k, v in call.kwargs.items() if before.get(k) != v}
        if injected:  # a strict budget capped the output
            headers = [(k, v) for k, v in request.headers.items() if k != "content-length"]
            request = type(request)(
                request.method,
                request.url,
                headers=headers,
                content=json.dumps({**self.body, **injected}).encode(),
                extensions=request.extensions,
            )
        sent = {
            n: request.headers[n]
            for n in ("authorization", "x-api-key", "x-goog-api-key")
            if n in request.headers
        }
        self.use_key(request, SimpleNamespace(auth_headers=sent))
        return request

    def rate_wait(self) -> float:
        wait, self._waited = self.guard._rate_wait(self.call, self._waited)
        return wait

    def abandon(self) -> None:
        self.call.release_hold()

    def failed(self, exc: BaseException) -> None:
        self.guard._count("errors")
        self.call.account_attempt(exc)
        self.call.fail(exc)

    def error(self, response: Any, raw: bytes) -> Any:
        exc, rebuilt = self.failure(response, raw)
        self.guard._count("errors")
        self.call.fail(exc)
        return rebuilt

    def ok(self, response: Any, is_async: bool) -> Any:
        self.observe(response.headers)
        self.guard._circuits.on_success(self.call.scope)
        meter = _Meter(self.call, _library(response), response.headers)
        if hasattr(response, "_content"):  # already read (an in-memory transport)
            meter.chunks.append(response.content)
            meter.decoded = True
            meter.finish(True)
            return response
        response.stream = _metered_stream(response.stream, meter, is_async)
        self.call._release_hold_on_gc(response.stream)
        return response


# --- metering a body -------------------------------------------------------------


class _Meter:
    """Keeps a copy of a response body and bills it when the reader is done."""

    def __init__(self, call: _Call, lib: ModuleType, headers: Any) -> None:
        self.call = call
        self.lib = lib
        self.headers = headers
        self.chunks: list[bytes] = []
        self.decoded = False
        self.done = False

    def feed(self, chunk: bytes) -> None:
        self.chunks.append(chunk)
        if self.call.hold is not None:
            self.call.hold.renew(time.monotonic())

    def _text(self) -> str:
        raw = b"".join(self.chunks)
        if not self.decoded and self.headers.get("content-encoding"):
            raw = self.lib.Response(200, headers=self.headers, content=raw).content
        return raw.decode("utf-8", "replace")

    def finish(self, completed: bool) -> None:
        if self.done:
            return
        self.done = True
        call = self.call
        try:
            text = self._text()
            if is_stream(self.headers):
                events, reached_end = stream_events(text)
                acc = call.adapter.accumulator()
                for event in events:
                    acc.feed(event)
                acc.complete = completed or reached_end
                call.on_stream_done(acc)
                return
            body = json.loads(text)
            if isinstance(body, list):  # Gemini streaming without SSE
                acc = call.adapter.accumulator()
                for event in body:
                    acc.feed(event)
                acc.complete = True
                call.on_stream_done(acc)
            else:
                call.account(body)
        except Exception as exc:
            # Not readable (cut off, or an unknown shape): bill the worst case,
            # as for any response parry cannot read.
            log.debug("parry: could not read a response body (%s)", exc)
            call.account_unread()
        finally:
            self.chunks.clear()


_stream_classes: dict[tuple[str, bool], type] = {}


def _metered_stream(inner: Any, meter: _Meter, is_async: bool) -> Any:
    """``inner`` with ``meter`` listening. httpx insists on its own stream base
    class, so the wrapper is made once per library."""
    key = (meter.lib.__name__, is_async)
    cls = _stream_classes.get(key)
    if cls is None:

        def __init__(self: Any, inner: Any, meter: _Meter) -> None:
            self._inner, self._meter = inner, meter

        def __iter__(self: Any) -> Any:
            try:
                for chunk in self._inner:
                    self._meter.feed(chunk)
                    yield chunk
            except BaseException:
                self._meter.finish(False)
                raise
            self._meter.finish(True)

        def close(self: Any) -> None:
            try:
                self._inner.close()
            finally:
                self._meter.finish(False)

        async def __aiter__(self: Any) -> Any:
            try:
                async for chunk in self._inner:
                    self._meter.feed(chunk)
                    yield chunk
            except BaseException:
                self._meter.finish(False)
                raise
            self._meter.finish(True)

        async def aclose(self: Any) -> None:
            try:
                await self._inner.aclose()
            finally:
                self._meter.finish(False)

        body: dict[str, Any] = {"__init__": __init__}
        if is_async:
            body.update(__aiter__=__aiter__, aclose=aclose)
        else:
            body.update(__iter__=__iter__, close=close)
        base = meter.lib.AsyncByteStream if is_async else meter.lib.SyncByteStream
        cls = _stream_classes[key] = type("MeteredByteStream", (base,), body)
    return cls(inner, meter)


# --- transports --------------------------------------------------------------------


class _Transport:
    """Shared by both flavours. ``guard=None`` follows ``with Parry()`` and
    ``install()``. ``standalone`` says requests no hook saw are parry's to
    meter; it is off on an HTTP client that may serve other SDK clients."""

    parry_transport = True
    is_async = False

    def __init__(
        self,
        inner: Any,
        guard: Parry | None = None,
        *,
        standalone: bool = True,
        wrapped: bool = False,
    ) -> None:
        self.inner = inner
        self.guard = guard
        self.standalone = standalone
        self.wrapped = wrapped  # put there by parry.wrap(), so unwrap() removes it

    def _begin(self, request: Any) -> _Attempt | None:
        if _state.bypassed.get() or _state.disabled() or request.method != "POST":
            return None
        call = _state.current_call.get()
        if call is not None:
            return _HookedAttempt(call)
        if not self.standalone:
            return None
        guard = self.guard or _state.context_guard.get() or _state.global_guard
        if guard is None or not isinstance(request.stream, _library(request).ByteStream):
            return None
        if "json" not in request.headers.get("content-type", ""):
            return None
        try:
            body = json.loads(b"".join(request.stream))
        except ValueError:
            return None
        url = str(request.url)
        found = recognise(urlparse(url).hostname or "", request.url.path, body)
        if found is None:
            return None
        adapter, kwargs = found
        resource = SimpleNamespace(_client=SimpleNamespace(base_url=url))
        call = _Call(guard, adapter, resource, kwargs, self.is_async, False, kind="wire")
        return _WireAttempt(call, body)

    def __repr__(self) -> str:
        return f"<parry transport over {self.inner!r}>"


class SyncTransport(_Transport):
    def handle_request(self, request: Any) -> Any:
        attempt = self._begin(request)
        if attempt is None:
            return self.inner.handle_request(request)
        try:
            request = attempt.prepare(request)
            while (wait := attempt.rate_wait()) > 0:
                time.sleep(wait)
        except ParryError as exc:
            attempt.abandon()
            return _refuse(request, exc)
        except BaseException:
            attempt.abandon()
            raise
        try:
            response = self.inner.handle_request(request)
            if response.status_code >= 400:
                raw = b"".join(response.stream)
                response.stream.close()
                return attempt.error(response, raw)
        except BaseException as exc:
            attempt.failed(exc)
            raise
        return attempt.ok(response, False)

    def close(self) -> None:
        self.inner.close()

    def __enter__(self) -> SyncTransport:
        self.inner.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.inner.__exit__(*exc)


class AsyncTransport(_Transport):
    is_async = True

    async def handle_async_request(self, request: Any) -> Any:
        attempt = self._begin(request)
        if attempt is None:
            return await self.inner.handle_async_request(request)
        try:
            request = attempt.prepare(request)
            while (wait := attempt.rate_wait()) > 0:
                await asyncio.sleep(wait)
        except ParryError as exc:
            attempt.abandon()
            return _refuse(request, exc)
        except BaseException:
            attempt.abandon()
            raise
        try:
            response = await self.inner.handle_async_request(request)
            if response.status_code >= 400:
                raw = b"".join([chunk async for chunk in response.stream])
                await response.stream.aclose()
                return attempt.error(response, raw)
        except BaseException as exc:
            attempt.failed(exc)
            raise
        return attempt.ok(response, True)

    async def aclose(self) -> None:
        await self.inner.aclose()

    async def __aenter__(self) -> AsyncTransport:
        await self.inner.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.inner.__aexit__(*exc)


# --- putting it on a client ------------------------------------------------------------


def _attach(http: Any, guard: Parry | None, *, standalone: bool, wrapped: bool) -> bool:
    """Wrap the transports of an httpx / httpx2 client in place."""
    inner = getattr(http, "_transport", None)
    if inner is None:
        return False
    cls: type[_Transport]
    if hasattr(inner, "handle_async_request") and hasattr(http, "aclose"):
        cls = AsyncTransport
    elif hasattr(inner, "handle_request"):
        cls = SyncTransport
    else:
        return False

    def cover(transport: Any) -> Any:
        if transport is None or getattr(transport, "parry_transport", False):
            return transport
        return cls(transport, guard, standalone=standalone, wrapped=wrapped)

    http._transport = cover(inner)
    mounts = getattr(http, "_mounts", None)
    if isinstance(mounts, dict):  # proxies
        for pattern, transport in mounts.items():
            mounts[pattern] = cover(transport)
    return True


def _sdk_made(client: Any, http: Any) -> bool:
    """True when the SDK built this HTTP client itself, so nobody else uses it."""
    return "HttpxClientWrapper" in type(http).__name__ or type(client).__module__.startswith(
        "ollama."
    )


def attach_to_client(client: Any, guard: Parry) -> bool:
    """The transport half of ``parry.wrap``. False when the client has no HTTP
    client parry can reach; the method hooks still guard it."""
    http = getattr(client, "_client", None)
    current = getattr(http, "_transport", None)
    if getattr(current, "parry_transport", False):
        if current.wrapped:  # wrapped again, maybe with another guard
            for t in _transports(http):
                t.guard = guard
        return True
    try:
        return _attach(http, guard, standalone=_sdk_made(client, http), wrapped=True)
    except Exception as exc:
        log.debug("parry: no transport on %s (%s)", type(client).__name__, exc)
        return False


def _transports(http: Any) -> list[Any]:
    found = [getattr(http, "_transport", None)]
    mounts = getattr(http, "_mounts", None)
    if isinstance(mounts, dict):
        found += mounts.values()
    return [t for t in found if getattr(t, "parry_transport", False)]


def detach_from_client(client: Any) -> None:
    """Undo :func:`attach_to_client`. A client made with ``http_client()`` keeps
    its transport."""
    http = getattr(client, "_client", None)

    def bare(transport: Any) -> Any:
        return transport.inner if getattr(transport, "wrapped", False) is True else transport

    if not _transports(http):
        return
    http._transport = bare(http._transport)
    mounts = getattr(http, "_mounts", None)
    if isinstance(mounts, dict):
        for pattern, transport in mounts.items():
            mounts[pattern] = bare(transport)


def _import_library(name: str | None) -> ModuleType:
    for candidate in (name,) if name else ("httpx2", "httpx"):
        try:
            return importlib.import_module(candidate)
        except ImportError:
            continue
    raise ImportError("parry.http_client() needs httpx or httpx2 installed")


def http_client(
    guard: Parry | None = None, *, async_: bool = False, lib: str | None = None, **options: Any
) -> Any:
    """An ``httpx`` / ``httpx2`` client whose every LLM request is guarded.

    Hand it to an SDK: ``OpenAI(http_client=parry.http_client(guard))``. It
    works without ``install()`` and patches nothing: each request is checked
    against the budget and rate limits and billed from its response, on
    endpoints parry knows (chat completions, responses, embeddings, Anthropic
    messages, Gemini, Ollama, Cohere). Add ``guard.wrap(client)`` for caching
    and parry's retries.

    ``guard=None`` uses the active guard (``with Parry()`` or ``install()``) at
    each request. ``async_=True`` makes an ``AsyncClient``. ``lib`` is
    ``"httpx"`` or ``"httpx2"``; by default ``httpx2`` when it is installed.
    Some SDKs accept only one of them. ``options`` go to the client.
    """
    if lib not in (None, "httpx", "httpx2"):
        raise ValueError("lib must be 'httpx', 'httpx2' or None")
    library = _import_library(lib)
    options.setdefault("follow_redirects", True)  # as the SDKs' own clients do
    client = (library.AsyncClient if async_ else library.Client)(**options)
    if not _attach(client, guard, standalone=True, wrapped=False):
        raise RuntimeError(f"parry: unsupported {library.__name__} version (no transport found)")
    return client
