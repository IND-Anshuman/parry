"""Metering for SDK streams without changing what the caller receives.

The OpenAI and Anthropic ``Stream`` / ``AsyncStream`` objects read from a
private ``_iterator`` generator. parry swaps in a generator that feeds each
event to an accumulator and reports when the stream ends, and wraps
``close()``. The caller gets the SDK's own object back, so ``isinstance``,
attributes and context-manager behaviour are exactly the SDK's. (Some SDK
versions define an ``isinstance`` hook that rejects anything but the exact
class, so a proxy could not pass.)

If a stream object has no ``_iterator``, parry falls back to a transparent
proxy.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from . import _state
from ._adapters import StreamAccumulator

Finish = Callable[[StreamAccumulator], None]
OnFeed = Callable[[StreamAccumulator], None]


class _Completion:
    __slots__ = ("acc", "finish", "done")

    def __init__(self, acc: StreamAccumulator, finish: Finish) -> None:
        self.acc = acc
        self.finish = finish
        self.done = False

    def __call__(self, completed: bool) -> None:
        if self.done:
            return
        self.done = True
        self.acc.complete = completed
        self.finish(self.acc)


def _abort(source: Any, close: Callable[[], Any]) -> None:
    """Drop the connection when parry aborts a stream (e.g. mid-stream budget).

    Raising alone leaves the SDK's generator suspended and the HTTP response
    open until garbage collection, while the provider keeps generating and
    billing. Closing it here makes the abort actually stop the spend. Errors
    while closing are swallowed so the caller sees parry's exception."""
    with contextlib.suppress(Exception):
        gen_close = getattr(source, "close", None)
        if gen_close is not None:
            gen_close()
    with contextlib.suppress(Exception):
        close()


async def _abort_async(source: Any, close: Callable[[], Any]) -> None:
    with contextlib.suppress(Exception):
        aclose = getattr(source, "aclose", None)
        if aclose is not None:
            await aclose()
    with contextlib.suppress(Exception):
        result = close()
        if hasattr(result, "__await__"):
            await result


def instrument_stream(
    stream: Any,
    acc: StreamAccumulator,
    finish: Finish,
    on_feed: OnFeed | None = None,
    call: Any = None,
) -> Any:
    source = getattr(stream, "_iterator", None)
    if source is None or not hasattr(source, "__next__"):
        return StreamWrapper(stream, acc, finish, on_feed, call)
    complete = _Completion(acc, finish)
    original_close = stream.close

    def metered() -> Iterator[Any]:
        try:
            for item in source:
                acc.feed(item)
                if on_feed is not None:
                    try:
                        on_feed(acc)  # may raise (e.g. mid-stream budget) to abort
                    except BaseException:
                        _abort(source, original_close)
                        raise
                yield item
        except BaseException:
            complete(False)
            raise
        complete(True)

    def close() -> None:
        try:
            original_close()
        finally:
            complete(False)

    stream._iterator = metered()
    stream.close = close
    return stream


def instrument_async_stream(
    stream: Any,
    acc: StreamAccumulator,
    finish: Finish,
    on_feed: OnFeed | None = None,
    call: Any = None,
) -> Any:
    source = getattr(stream, "_iterator", None)
    if source is None or not hasattr(source, "__anext__"):
        return AsyncStreamWrapper(stream, acc, finish, on_feed, call)
    complete = _Completion(acc, finish)
    original_close = stream.close

    async def metered() -> AsyncIterator[Any]:
        try:
            async for item in source:
                acc.feed(item)
                if on_feed is not None:
                    try:
                        on_feed(acc)  # may raise (e.g. mid-stream budget) to abort
                    except BaseException:
                        await _abort_async(source, original_close)
                        raise
                yield item
        except BaseException:
            complete(False)
            raise
        complete(True)

    async def close() -> None:
        try:
            await original_close()
        finally:
            complete(False)

    stream._iterator = metered()
    stream.close = close
    return stream


# --- fallback proxies -------------------------------------------------------------


class _Proxy:
    __slots__ = ("_parry_stream", "_parry_acc", "_parry_complete", "_parry_on_feed", "_parry_call")

    def __init__(
        self,
        stream: Any,
        acc: StreamAccumulator,
        finish: Finish,
        on_feed: OnFeed | None = None,
        call: Any = None,
    ) -> None:
        object.__setattr__(self, "_parry_stream", stream)
        object.__setattr__(self, "_parry_acc", acc)
        object.__setattr__(self, "_parry_complete", _Completion(acc, finish))
        object.__setattr__(self, "_parry_on_feed", on_feed)
        # Some SDKs send the request only when the stream is first read, so the
        # call stays marked as current while an item is fetched.
        object.__setattr__(self, "_parry_call", call)

    @property  # type: ignore[misc]
    def __class__(self) -> type:  # lets plain isinstance() checks see the SDK type
        return type(self._parry_stream)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._parry_stream, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._parry_stream, name, value)

    def __repr__(self) -> str:
        return f"<parry stream over {self._parry_stream!r}>"


class StreamWrapper(_Proxy):
    __slots__ = ()

    def __iter__(self) -> StreamWrapper:
        return self

    def __next__(self) -> Any:
        token = _state.current_call.set(self._parry_call)
        try:
            item = next(self._parry_stream)
        except StopIteration:
            self._parry_complete(True)
            raise
        except BaseException:
            self._parry_complete(False)
            raise
        finally:
            _state.current_call.reset(token)
        self._parry_acc.feed(item)
        if self._parry_on_feed is not None:
            try:
                self._parry_on_feed(self._parry_acc)
            except BaseException:
                with contextlib.suppress(Exception):
                    self._parry_stream.close()
                self._parry_complete(False)
                raise
        return item

    def __enter__(self) -> StreamWrapper:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._parry_stream.close()
        finally:
            self._parry_complete(False)


class AsyncStreamWrapper(_Proxy):
    __slots__ = ()

    def __aiter__(self) -> AsyncStreamWrapper:
        return self

    async def __anext__(self) -> Any:
        token = _state.current_call.set(self._parry_call)
        try:
            item = await self._parry_stream.__anext__()
        except StopAsyncIteration:
            self._parry_complete(True)
            raise
        except BaseException:
            self._parry_complete(False)
            raise
        finally:
            _state.current_call.reset(token)
        self._parry_acc.feed(item)
        if self._parry_on_feed is not None:
            try:
                self._parry_on_feed(self._parry_acc)
            except BaseException:
                with contextlib.suppress(Exception):
                    await self._parry_stream.close()
                self._parry_complete(False)
                raise
        return item

    async def __aenter__(self) -> AsyncStreamWrapper:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        try:
            await self._parry_stream.close()
        finally:
            self._parry_complete(False)
