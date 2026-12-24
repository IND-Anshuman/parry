"""API-key rotation: the keyring and per-provider auth headers."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from typing import Any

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


class _Keyring:
    """A rotating pool of API keys for one provider.

    ``next_key`` hands out keys round-robin, skipping any that are resting after
    a rate-limit response, so load spreads across keys and a 429 on one key moves
    traffic to the others. Thread-safe.
    """

    def __init__(
        self,
        provider: str,
        keys: list[str],
        header: tuple[str, str],
        explicit_header: bool = False,
    ) -> None:
        self.provider = provider
        self.keys = keys
        self.header_name, self.header_template = header
        # True when the caller passed ``header=``; such a header is used as given.
        self.explicit_header = explicit_header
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


def auth_header_for(ring: _Keyring, key: str, client: Any) -> tuple[str, str]:
    """The ``(name, value)`` auth header to send ``key`` with for this client."""
    name, value = ring.header_for(key)
    if ring.explicit_header:
        return name, value
    # An SDK may authenticate with a different header than parry expects
    # (Anthropic SDKs moved from x-api-key to a bearer token). Replace the
    # one the client really sends, or its own key travels alongside ours.
    sent = getattr(client, "auth_headers", None)
    if isinstance(sent, Mapping) and sent:
        # Header names are case-insensitive, but older SDKs merge custom
        # headers into their defaults case-sensitively ("X-Api-Key" vs
        # "x-api-key"), so reuse the exact spelling the client sends.
        by_lower = {str(n).lower(): str(n) for n in sent}
        if name.lower() in by_lower:
            name = by_lower[name.lower()]
        elif "authorization" in by_lower:
            name, value = by_lower["authorization"], f"Bearer {key}"
        elif "x-api-key" in by_lower:
            name, value = by_lower["x-api-key"], key
    return name, value
