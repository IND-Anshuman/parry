"""Counters, stats snapshots and the per-call event handed to observers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ._adapters import (
    UsageDetail,
)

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
    "clamped",
    "exact_counts",
    "loops_detected",
    "run_limit_stops",
    "reasoning_tokens",
    "reasoning_exhausted",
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
    clamped_requests: int = 0  # calls whose max_tokens was lowered to fit a strict budget
    exact_token_counts: int = 0  # prompts counted by the provider (exact_tokens)
    loops_detected: int = 0  # calls the loop breaker stopped (set_circuit)
    run_limit_stops: int = 0  # calls refused by a run's max_calls or max_seconds
    reasoning_tokens: int = 0  # part of output_tokens spent on reasoning, as reported
    reasoning_exhausted: int = 0  # empty answers: reasoning used the whole output allowance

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
        if self.clamped_requests:
            lines.append(
                f"clamped         {self.clamped_requests} requests had max_tokens lowered "
                "to fit a strict budget"
            )
        if self.exact_token_counts:
            lines.append(
                f"exact counts    {self.exact_token_counts} prompts counted by the provider"
            )
        if self.reasoning_tokens:
            share = self.reasoning_tokens / self.output_tokens if self.output_tokens else 0.0
            lines.append(f"reasoning       {self.reasoning_tokens} tokens ({share:.0%} of output)")
        if self.reasoning_exhausted:
            lines.append(
                f"empty answers   {self.reasoning_exhausted} (reasoning used all of max_tokens)"
            )
        if self.run_limit_stops:
            lines.append(f"run limits      {self.run_limit_stops} calls stopped")
        if self.loops_detected:
            lines.append(f"loop breaker    {self.loops_detected} calls stopped")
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
    cache_key: str | None = None  # parry's cache key for the request (None if uncacheable)
    scope: str | None = None  # budget scope the call ran under (``guard.scope(name)``)
    clamped_max_tokens: int | None = None  # max_tokens parry lowered the request to, if it did
    reasoning_exhausted: bool = False  # empty answer: reasoning used the whole output allowance
