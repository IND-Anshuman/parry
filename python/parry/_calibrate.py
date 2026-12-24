"""Rate limits read from provider responses.

Every provider says what its limit is and how much of it is left. parry reads
that from the response headers and replaces its built-in default with it. A
limit set with ``guard.set_rate_limit`` is never touched.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from ._guard import Parry

_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)")
_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
#: A window longer than this, implied by a reset time, is not a per-minute limit.
_MAX_MINUTE_WINDOW = 600.0
_U32 = 2**32 - 1


class Reading(NamedTuple):
    """What one response said. ``pause`` is how long to hold the model (or the
    key) because nothing is left."""

    requests_per_minute: int | None = None
    requests_remaining: int | None = None
    tokens_per_minute: int | None = None
    tokens_remaining: int | None = None
    pause: float | None = None


def duration_seconds(text: str | None) -> float | None:
    """Seconds in OpenAI's reset format: ``"6m0s"``, ``"1.5s"``, ``"6ms"``."""
    if not text:
        return None
    text = text.strip()
    parts = _DURATION.findall(text)
    if parts and "".join(n + u for n, u in parts) == text:
        return sum(float(n) * _UNITS[u] for n, u in parts)
    try:
        return max(float(text), 0.0)
    except ValueError:
        return None


def _until(text: str | None) -> float | None:
    """Seconds until an RFC 3339 time."""
    if not text:
        return None
    try:
        when = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max((when - datetime.now(timezone.utc)).total_seconds(), 0.0)


def _int(value: str | None) -> int | None:
    try:
        n = int(float(value)) if value else None
    except (ValueError, OverflowError):
        return None
    return n if n is None or 0 <= n <= _U32 else None


def _openai(h: Mapping[str, str]) -> Reading:
    out: dict[str, Any] = {}
    pause = 0.0
    for kind in ("requests", "tokens"):
        limit = _int(h.get(f"x-ratelimit-limit-{kind}"))
        left = _int(h.get(f"x-ratelimit-remaining-{kind}"))
        reset = duration_seconds(h.get(f"x-ratelimit-reset-{kind}"))
        if not limit or left is None:
            continue
        used = max(limit - left, 0)
        # The reset time is how long the used part takes to refill, so it gives
        # the window away. Some tiers (and Groq) count requests per day here.
        window = reset * limit / used if reset and used else 60.0
        if window <= _MAX_MINUTE_WINDOW:
            out[f"{kind}_per_minute"] = limit
            out[f"{kind}_remaining"] = left
        elif left == 0 and reset:
            pause = max(pause, reset / used)  # until one more unit is free
    return Reading(**out, pause=pause or None)


def _anthropic(h: Mapping[str, str]) -> Reading:
    limit = _int(h.get("anthropic-ratelimit-requests-limit"))
    left = _int(h.get("anthropic-ratelimit-requests-remaining"))
    pause = 0.0
    # Token limits are not taken over as limits: they leave out cached input and
    # max_tokens, which parry's own token bucket counts. An empty one (counts are
    # rounded to a thousand) still means wait until a thousand tokens are back.
    for kind in ("tokens", "input-tokens", "output-tokens"):
        cap = _int(h.get(f"anthropic-ratelimit-{kind}-limit"))
        reset = _until(h.get(f"anthropic-ratelimit-{kind}-reset"))
        if cap and reset and _int(h.get(f"anthropic-ratelimit-{kind}-remaining")) == 0:
            pause = max(pause, reset * min(1000 / cap, 1.0))
    if not limit or left is None:
        return Reading(pause=pause or None)
    return Reading(requests_per_minute=limit, requests_remaining=left, pause=pause or None)


def read_headers(headers: Mapping[str, str]) -> Reading | None:
    """The rate-limit reading in ``headers``, or ``None`` when there is none.
    The header names decide the format, so gateways and OpenAI-shaped
    providers work whatever parry calls them."""
    if headers.get("anthropic-ratelimit-requests-limit") or headers.get(
        "anthropic-ratelimit-tokens-limit"
    ):
        reading = _anthropic(headers)
    elif headers.get("x-ratelimit-limit-requests") or headers.get("x-ratelimit-limit-tokens"):
        reading = _openai(headers)
    else:
        return None
    return reading if any(v is not None for v in reading) else None


def observe(guard: Parry, provider: str, model: str, headers: Any, key: str | None = None) -> None:
    """Apply a response's rate-limit headers to ``guard``. ``key`` is the pooled
    API key the request used: its limits are the key's, not the pool's, so an
    empty reading rests that key and the model's own limit stays as it is."""
    if headers is None or not guard.rate_limit or not guard.calibrate_rate_limits:
        return
    reading = read_headers(headers)
    if reading is None:
        return
    if key is not None:
        ring = guard._keyrings.get(provider)
        pause = reading.pause
        if not pause and reading.requests_remaining == 0 and reading.requests_per_minute:
            pause = 60.0 / reading.requests_per_minute
        if ring is not None and pause:
            ring.penalize(key, pause)
        return
    applied = guard._limiter.calibrate(provider, model, **reading._asdict())
    if applied and reading.tokens_per_minute:
        guard._tpm_configured = True


def response_headers(obj: Any) -> Any:
    """Headers of an SDK result or error that exposes them: raw responses,
    streams and status errors. Parsed models carry none."""
    for holder in (obj, getattr(obj, "response", None), getattr(obj, "http_response", None)):
        headers = getattr(holder, "headers", None)
        if isinstance(headers, Mapping):
            return headers
    return None
