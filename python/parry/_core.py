"""Compatibility shim: the guard now lives in ``_guard``, ``_call``, ``_holds``,
``_keys``, ``_stats`` and ``_errors_classify``. This module only re-exports the
old names so existing imports keep working."""

from __future__ import annotations

from ._call import (
    _FLIGHT_WAIT,
    _MISS,
    _SHARED_PROBE_INTERVAL,
    AsyncCachedRawResponse,
    CachedRawResponse,
    _Call,
    _Flight,
    _MeteredStreamManager,
    _wake,
)
from ._errors_classify import _QUOTA_CODES, _error_codes, _is_quota_exhausted, _is_rate_limit
from ._guard import Parry
from ._holds import ToolReservation, _Hold
from ._keys import (
    _AUTH_HEADERS,
    _DEFAULT_AUTH_HEADER,
    _KEY_COOLDOWN_DEFAULT,
    _Keyring,
    auth_header_for,
)
from ._stats import _COUNTERS, CallEvent, ParryStats, usd

__all__ = [
    "AsyncCachedRawResponse",
    "CachedRawResponse",
    "CallEvent",
    "Parry",
    "ParryStats",
    "ToolReservation",
    "_COUNTERS",
    "_AUTH_HEADERS",
    "_DEFAULT_AUTH_HEADER",
    "_FLIGHT_WAIT",
    "_Call",
    "_Flight",
    "_Hold",
    "_KEY_COOLDOWN_DEFAULT",
    "_Keyring",
    "_MISS",
    "_MeteredStreamManager",
    "_QUOTA_CODES",
    "_SHARED_PROBE_INTERVAL",
    "_error_codes",
    "_is_quota_exhausted",
    "_is_rate_limit",
    "_wake",
    "auth_header_for",
    "usd",
]
