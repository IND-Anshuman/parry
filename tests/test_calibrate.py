"""Rate limits taken over from response headers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from conftest import chat, message

import parry
from parry._calibrate import duration_seconds, read_headers


def openai_headers(limit=1000, left=999, reset="60ms", kind="requests"):
    return {
        f"x-ratelimit-limit-{kind}": str(limit),
        f"x-ratelimit-remaining-{kind}": str(left),
        f"x-ratelimit-reset-{kind}": reset,
    }


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("6m0s", 360), ("1.5s", 1.5), ("6ms", 0.006), ("1h2m", 3720), ("12", 12), ("soon", None)],
)
def test_durations(text, seconds):
    assert duration_seconds(text) == (None if seconds is None else pytest.approx(seconds))


def test_openai_requests_and_tokens():
    r = read_headers({**openai_headers(), **openai_headers(30000, 29000, "2s", "tokens")})
    assert r is not None
    assert (r.requests_per_minute, r.requests_remaining) == (1000, 999)
    assert (r.tokens_per_minute, r.tokens_remaining) == (30000, 29000)


def test_a_daily_limit_is_not_read_as_per_minute():
    # Groq: 14400 requests a day, one used, back in 6 seconds.
    assert read_headers(openai_headers(14400, 14399, "6s")) is None
    r = read_headers(openai_headers(100, 0, "24h"))
    assert r is not None
    assert r.requests_per_minute is None
    assert r.pause == pytest.approx(864)


def test_anthropic_requests_only():
    reset = (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat()
    h = {
        "anthropic-ratelimit-requests-limit": "4000",
        "anthropic-ratelimit-requests-remaining": "3999",
        "anthropic-ratelimit-tokens-limit": "80000",
        "anthropic-ratelimit-tokens-remaining": "0",
        "anthropic-ratelimit-tokens-reset": reset.replace("+00:00", "Z"),
    }
    r = read_headers(h)
    assert r is not None
    assert r.requests_per_minute == 4000
    assert r.tokens_per_minute is None
    assert r.pause is not None
    assert 0 < r.pause < 1


def test_junk_headers_are_ignored():
    assert read_headers({}) is None
    assert read_headers({"x-ratelimit-limit-requests": "lots"}) is None


def test_wrapped_client_learns_its_limit(mock, openai_client):
    g = parry.Parry(cache=False)
    parry.wrap(openai_client, g)
    mock.state.headers = openai_headers(7000, 6999, "9ms")
    chat(openai_client)
    assert g._limiter.limit_for("openai", "gpt-4o")["requests_per_minute"] == 7000


def test_an_explicit_limit_wins(mock, openai_client):
    g = parry.Parry(cache=False)
    g.set_rate_limit("openai:*", requests_per_minute=9)
    parry.wrap(openai_client, g)
    mock.state.headers = openai_headers(7000, 6999, "9ms")
    chat(openai_client)
    assert g._limiter.limit_for("openai", "gpt-4o")["requests_per_minute"] == 9


def test_it_can_be_turned_off(mock, openai_client):
    g = parry.Parry(cache=False, calibrate_rate_limits=False)
    parry.wrap(openai_client, g)
    mock.state.headers = openai_headers(7000, 6999, "9ms")
    chat(openai_client)
    assert g._limiter.limit_for("openai", "gpt-4o")["requests_per_minute"] == 500


def test_an_empty_bucket_holds_the_next_call(mock, anthropic_client):
    g = parry.Parry(cache=False, on_rate_limit="raise")
    parry.wrap(anthropic_client, g)
    mock.state.headers = {
        "anthropic-ratelimit-requests-limit": "5",
        "anthropic-ratelimit-requests-remaining": "0",
    }
    message(anthropic_client)
    with pytest.raises(parry.RateLimited):
        message(anthropic_client)
    assert mock.count() == 1


def test_installed_guard_reads_a_429_without_the_transport(mock, openai_client):
    openai = pytest.importorskip("openai")
    g = parry.install(cache=False, retry=False)
    mock.state.headers = openai_headers(60, 0, "60s")
    mock.state.failures.append(429)
    with pytest.raises(openai.RateLimitError):
        chat(openai_client)
    assert g._limiter.limit_for("openai", "gpt-4o")["requests_per_minute"] == 60


def test_with_a_key_pool_only_the_key_rests(mock, openai_client):
    g = parry.Parry(cache=False)
    g.set_keys("openai", ["k1", "k2", "k3"])
    parry.wrap(openai_client, g)
    mock.state.headers = openai_headers(100, 0, "60s")
    chat(openai_client)
    assert g._limiter.limit_for("openai", "gpt-4o")["requests_per_minute"] == 500
    mock.state.headers = {}
    for _ in range(3):
        chat(openai_client)
    used = [
        r["headers"].get("authorization") or r["headers"]["Authorization"] for r in mock.requests
    ]
    assert "Bearer k1" not in used[1:]
