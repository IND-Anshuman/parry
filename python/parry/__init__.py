"""parry — zero-config rate limiting, caching, and cost control for LLM calls.

    import parry
    parry.install()   # every OpenAI / Anthropic call is now guarded

See https://github.com/IND-Anshuman/parry for the full documentation.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

from . import _patch, _state
from ._backends import RedisState, SQLiteState
from ._budget import BudgetBook, BudgetState
from ._core import AsyncCachedRawResponse, CachedRawResponse, Parry, ParryStats, ToolReservation
from ._errors import (
    BudgetExceeded,
    ParryError,
    RateLimited,
    StateUnavailable,
    UnpricedModel,
)
from ._parry_native import Cache, Cost, RateLimit, Retry, count_tokens, estimate_tokens
from ._queue import RetryQueue
from ._redact import Redactor

__version__ = "1.0.1"

__all__ = [
    "AsyncCachedRawResponse",
    "BudgetExceeded",
    "Cache",
    "CachedRawResponse",
    "Cost",
    "Parry",
    "ParryError",
    "ParryStats",
    "RateLimit",
    "RateLimited",
    "Redactor",
    "Retry",
    "RetryQueue",
    "ToolReservation",
    "UnpricedModel",
    "StateUnavailable",
    "BudgetState",
    "BudgetBook",
    "SQLiteState",
    "RedisState",
    "bypass",
    "count_tokens",
    "doctor",
    "estimate_tokens",
    "get_guard",
    "install",
    "install_async",
    "is_installed",
    "stats",
    "storage",
    "uninstall",
    "unwrap",
    "wrap",
]

logging.getLogger("parry").addHandler(logging.NullHandler())

_C = TypeVar("_C")


def install(
    guard: Parry | None = None,
    *,
    sync: bool = True,
    async_: bool = True,
    openai: bool = True,
    anthropic: bool = True,
    groq: bool = True,
    together: bool = True,
    google: bool = True,
    ollama: bool = True,
    mistral: bool = True,
    cohere: bool = True,
    **options: Any,
) -> Parry:
    """Guard every supported LLM call in this process.

    Covers OpenAI and Anthropic, the OpenAI-shaped SDKs groq and together,
    Google's ``google-genai``, and the bespoke surfaces ollama, mistral and
    cohere. Providers whose SDK is not installed are skipped, so the defaults are
    safe. Pass ``openai=False`` (etc.) to opt a provider out. (AWS Bedrock is
    guarded per-client via ``parry.integrations.bedrock.guard``, not here, because
    boto3 builds its methods dynamically.)

    Safe to call more than once: methods are never wrapped twice. With no
    arguments a second call returns the guard that is already installed.
    Keyword ``options`` are passed to :class:`Parry` when a new guard is made.
    """
    with _state.lock:
        if guard is None:
            if _state.global_guard is not None and not options:
                guard = _state.global_guard
            else:
                guard = Parry(**options)
        elif options:
            raise TypeError("pass either a Parry instance or Parry options, not both")
        _state.global_guard = guard
        providers = tuple(
            p
            for p, on in (
                ("openai", openai),
                ("anthropic", anthropic),
                ("groq", groq),
                ("together", together),
                ("google", google),
                ("ollama", ollama),
                ("mistral", mistral),
                ("cohere", cohere),
            )
            if on
        )
        _patch.apply(sync=sync, async_=async_, providers=providers)
    if _state.disabled():
        logging.getLogger("parry").warning(
            "parry: %s is set; every LLM call passes straight through to the SDK "
            "(no cache, rate limits, budgets, retries or accounting)",
            _state.DISABLE_ENV,
        )
    return guard


def install_async(guard: Parry | None = None, **options: Any) -> Parry:
    """Like :func:`install`, but only hooks the async clients."""
    return install(guard, sync=False, async_=True, **options)


def uninstall() -> None:
    """Remove every hook and forget the global guard (its queued storage
    writes are flushed first)."""
    with _state.lock:
        _patch.restore()
        guard, _state.global_guard = _state.global_guard, None
    if guard is not None:
        guard.flush()


def is_installed() -> bool:
    return _patch.is_installed() and _state.global_guard is not None


def get_guard() -> Parry | None:
    """The guard that applies right now: ``with Parry()`` block first, then ``install()``."""
    return _state.context_guard.get() or _state.global_guard


def _ensure_global() -> Parry:
    with _state.lock:
        if _state.global_guard is None:
            _state.global_guard = Parry()
        return _state.global_guard


def stats() -> ParryStats:
    """Stats of the active guard (an empty snapshot if nothing is installed)."""
    guard = get_guard()
    return guard.stats if guard is not None else ParryStats()


def doctor() -> Any:
    """Diagnose the active guard and return a report (see :meth:`Parry.doctor`)."""
    from ._doctor import Report, diagnose_stats

    guard = get_guard()
    return guard.doctor() if guard is not None else Report(diagnose_stats(ParryStats()))


def storage(path: str | Path) -> Parry:
    """Persist the global guard's cache and spend ledger to a SQLite file."""
    return _ensure_global().storage(path)


def wrap(client: _C, guard: Parry | None = None) -> _C:
    """Guard a single client instead of the whole process. Returns the client.

    Other clients are unaffected. Note that ``client.with_options(...)``
    returns a fresh client, which needs wrapping again.
    """
    guard = guard or Parry()
    _patch.bind(client, guard)
    _patch.apply()
    return client


def unwrap(client: _C) -> _C:
    _patch.unbind(client)
    return client


@contextmanager
def bypass() -> Iterator[None]:
    """Run the enclosed calls straight against the SDK, with no parry involvement."""
    token = _state.bypassed.set(True)
    try:
        yield
    finally:
        _state.bypassed.reset(token)
