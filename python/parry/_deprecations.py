"""Warnings for what parry 2.0 changes. See "Upgrading to 2.0" in docs/migrating.md."""

from __future__ import annotations

import sys
import warnings
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from ._guard import Parry


class _Unset:
    """The default of an option whose default changes: tells "not passed" from
    ``None``, which keeps today's behaviour in 2.0 as well."""

    def __repr__(self) -> str:
        return "None"


UNSET: Any = _Unset()

SAMPLED = (
    "parry 2.0 will not cache a request that sets temperature > 0 without a seed, or n > 1, "
    "because it asks for an answer that varies. Pass cache='always' to keep caching these."
)
PARTITION = (
    "parry 2.0 will not share cache entries between budget scopes (tenants) by default. Pass "
    "cache_partition='scope' for that behaviour now, or cache_partition=None to keep sharing."
)

#: Packages whose frames are between the caller's code and parry's hook.
_PLUMBING = frozenset({"parry", "openai", "anthropic", "groq", "together", "mistralai", "google"})
_PLUMBING_MORE = frozenset({"ollama", "cohere", "asyncio", "contextlib", "functools"})


def check_cache_options(cache: Any, partition: Any) -> Literal["scope"] | None:
    """Validate ``cache=`` and ``cache_partition=``; returns the partition in effect."""
    if not isinstance(cache, bool) and cache != "always":
        raise ValueError("cache must be True, False or 'always'")
    if partition is UNSET:
        return None
    if partition not in (None, "scope"):
        raise ValueError("cache_partition must be None or 'scope'")
    return partition  # type: ignore[no-any-return]


def warn_once(guard: Parry, message: str) -> None:
    """A ``DeprecationWarning`` once per guard, on the line that made the call,
    since Python hides the ones that point into a library."""
    if message in guard._deprecations_shown:
        return
    guard._deprecations_shown.add(message)
    frame, level = sys._getframe(1), 2
    while frame is not None:
        top = str(frame.f_globals.get("__name__", "")).partition(".")[0]
        if top not in _PLUMBING and top not in _PLUMBING_MORE:
            break
        frame, level = frame.f_back, level + 1  # type: ignore[assignment]
    warnings.warn(message, DeprecationWarning, stacklevel=level)
