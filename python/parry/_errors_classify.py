"""Classifying provider errors: rate limits versus exhausted quota."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any


def _is_rate_limit(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)  # google-genai
    return status == 429 or type(exc).__name__ == "RateLimitError"


# 429s that mean "out of credit" or "over a provider spend cap", not "slow
# down": waiting never fixes them, so retrying only adds requests and latency.
_QUOTA_CODES = frozenset(
    {
        "insufficient_quota",  # OpenAI: no credit left
        "organization_spend_limit_exceeded",  # OpenAI hard spend limits
        "project_spend_limit_exceeded",
        "enforced_spend_limit_reached",  # Anthropic spend cap
        "billing_hard_limit_reached",
        "billing_not_active",
        "billing_error",
    }
)

# The same condition where a provider only says so in words. Kept narrow:
# Gemini words an ordinary per-minute 429 as "exceeded your current quota".
_QUOTA_PHRASES = (
    "credit balance is too low",
    "insufficient balance",
    "insufficient credit",
    "you have reached your api usage limits",
    "you have reached your specified api usage limits",
    "you have reached your specified workspace api usage limits",
)


def _error_nodes(exc: BaseException) -> Iterator[dict[str, Any]]:
    """The dicts of an SDK exception's error body: ``body`` (OpenAI-shaped,
    Anthropic) or ``details`` (google-genai), and what they nest."""
    stack = [getattr(exc, "body", None), getattr(exc, "details", None)]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            yield node
            stack.extend(v for k, v in node.items() if k in ("error", "details", "violations"))
        elif isinstance(node, list):
            stack.extend(node)


def _error_codes(exc: BaseException) -> set[str]:
    """Every provider error code an SDK exception carries, wherever it sits."""
    codes: set[str] = set()
    code = getattr(exc, "code", None)
    if isinstance(code, str):
        codes.add(code)
    for node in _error_nodes(exc):
        codes.update(v for k in ("code", "error_code", "type") if isinstance(v := node.get(k), str))
    return codes


def _is_quota_exhausted(exc: BaseException) -> bool:
    """True when the account is out of credit or over a spend cap, or a Gemini
    daily quota is used up. Waiting and retrying does not help."""
    if _error_codes(exc) & _QUOTA_CODES:
        return True
    text = str(getattr(exc, "message", None) or exc).lower()
    if any(phrase in text for phrase in _QUOTA_PHRASES):
        return True
    return any("PerDay" in str(node.get("quotaId", "")) for node in _error_nodes(exc))


_SECONDS = re.compile(r"(\d+(?:\.\d+)?)s")


def retry_delay_hint(exc: BaseException) -> float | None:
    """The wait Gemini puts in a 429 body: ``RetryInfo.retryDelay``, as "17s"."""
    for node in _error_nodes(exc):
        match = _SECONDS.fullmatch(str(node.get("retryDelay", "")))
        if match:
            return float(match.group(1))
    return None


class HTTPFailure(Exception):
    """An HTTP error response seen by parry's transport, in the shape the
    classifiers above read from an SDK exception."""

    def __init__(self, status: int, headers: Mapping[str, str], body: Any) -> None:
        if isinstance(body, list) and len(body) == 1:
            body = body[0]
        self.status_code = status
        self.headers = headers
        self.body = body
        self.response = self  # where retry-after is looked up
        err = body.get("error") if isinstance(body, dict) else None
        self.message = str(err.get("message", "")) if isinstance(err, dict) else ""
        super().__init__(self.message or f"HTTP {status}")


# Timeouts raised before the request left the client: nothing was generated.
_NEVER_SENT = frozenset({"ConnectTimeout", "PoolTimeout"})


def maybe_billed(exc: BaseException) -> bool:
    """True for a failure the provider may still have billed: a timeout (the
    request was sent, and the model may have run to completion). Connection
    errors, connect and pool timeouts and HTTP error statuses are refused
    before any generation, so they are not charged. SDKs wrap the transport's
    exception, so the cause is checked too."""
    chain = (exc, exc.__cause__)
    if any(type(e).__name__ in _NEVER_SENT for e in chain if e is not None):
        return False
    return "Timeout" in type(exc).__name__ or (
        exc.__cause__ is not None and "Timeout" in type(exc.__cause__).__name__
    )
