"""Exact prompt-token counts near limits (``exact_tokens="near_limit"``).

Models are priced at $1000 per million tokens, input and output, so a token is
$0.001. A call with ``max_tokens=1000`` then holds about $1.03 under a $1.20
budget, which is inside the 20% margin but affordable by the local estimate.
A provider count of a million tokens is not affordable.
"""

from __future__ import annotations

import pytest
from conftest import priced

import parry
from parry import BudgetExceeded
from parry._exact import EXACT_MARGIN, wants_exact

MODEL = "claude-sonnet-5-5"
TOOL = {
    "name": "get_weather",
    "description": "Weather for a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}
RESPONSES_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    "strict": False,
}


def _msg(client, content: str = "hello", max_tokens: int = 1000, **kwargs):
    return client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": content}],
        **kwargs,
    )


def _near_limit_guard(**kwargs) -> parry.Parry:
    """A guard whose next 1000-token call lands inside the 20% margin."""
    kwargs.setdefault("max_cost_usd", 1.2)
    return priced(parry.install(**kwargs), MODEL)


# --- when counting happens ---------------------------------------------------


def test_off_by_default_never_calls_count_endpoint(mock, anthropic_client):
    _near_limit_guard()
    _msg(anthropic_client, tools=[TOOL])
    assert mock.count("/count_tokens") == 0
    assert mock.count("/messages") == 1


def test_near_limit_exact_count_refuses_what_estimate_allowed(mock, anthropic_client):
    guard = _near_limit_guard(exact_tokens="near_limit")
    mock.state.count_tokens = 1_000_000
    with pytest.raises(BudgetExceeded):
        _msg(anthropic_client)
    assert mock.count("/count_tokens") == 1
    assert mock.count("/messages") == 0
    assert guard.stats.exact_token_counts == 1


def test_near_limit_allows_a_call_the_exact_count_confirms(mock, anthropic_client):
    guard = _near_limit_guard(exact_tokens="near_limit")
    mock.state.count_tokens = 7
    _msg(anthropic_client)
    assert mock.count("/count_tokens") == 1
    assert mock.count("/messages") == 1
    assert guard.stats.exact_token_counts == 1


def test_far_from_limit_skips_counting(mock, anthropic_client):
    guard = _near_limit_guard(exact_tokens="near_limit", max_cost_usd=1000.0)
    _msg(anthropic_client, max_tokens=10)
    assert mock.count("/count_tokens") == 0
    assert mock.count("/messages") == 1
    assert guard.stats.exact_token_counts == 0


def test_no_budget_means_no_counting(mock, anthropic_client):
    priced(parry.install(exact_tokens="near_limit"), MODEL)
    _msg(anthropic_client, tools=[TOOL])
    assert mock.count("/count_tokens") == 0


def test_tools_trigger_exact_counting_even_far_from_limit(mock, anthropic_client):
    guard = _near_limit_guard(exact_tokens="near_limit", max_cost_usd=1000.0)
    _msg(anthropic_client, max_tokens=10, tools=[TOOL])
    assert mock.count("/count_tokens") == 1
    sent = next(r for r in mock.requests if r["path"].endswith("/count_tokens"))["body"]
    assert sent["tools"] == [TOOL]
    assert sent["model"] == MODEL
    assert "max_tokens" not in sent
    assert guard.stats.exact_token_counts == 1


def test_tokens_per_minute_proximity_triggers_counting(mock, anthropic_client):
    guard = _near_limit_guard(exact_tokens="near_limit", max_cost_usd=1000.0)
    guard.set_rate_limit(MODEL, tokens_per_minute=2000)
    _msg(anthropic_client, max_tokens=1700)  # 1700 + prompt >= 80% of 2000
    assert mock.count("/count_tokens") == 1
    assert guard.stats.exact_token_counts == 1


def test_counts_cached_by_payload_hash(mock, anthropic_client):
    guard = _near_limit_guard(exact_tokens="near_limit", max_cost_usd=1000.0, cache=False)
    _msg(anthropic_client, max_tokens=10, tools=[TOOL])
    _msg(anthropic_client, max_tokens=10, tools=[TOOL])
    assert mock.count("/count_tokens") == 1
    assert mock.count("/messages") == 2
    assert guard.stats.exact_token_counts == 2
    _msg(anthropic_client, "something else", max_tokens=10, tools=[TOOL])
    assert mock.count("/count_tokens") == 2


def test_count_endpoint_failure_falls_back_to_local_estimate(mock, anthropic_client):
    guard = _near_limit_guard(exact_tokens="near_limit", max_cost_usd=1000.0)
    mock.state.failures.append(500)
    response = _msg(anthropic_client, max_tokens=10, tools=[TOOL])
    assert response.content[0].text.startswith("echo")
    assert mock.count("/count_tokens") == 1  # tried once, not retried by parry
    assert mock.count("/messages") == 1
    assert guard.stats.exact_token_counts == 0


# --- strict budgets turn it on ----------------------------------------------


def test_strict_mode_turns_on_near_limit_automatically(mock, anthropic_client):
    guard = _near_limit_guard(budget_mode="strict")  # no exact_tokens=
    assert guard.exact_tokens is None
    mock.state.count_tokens = 1_000_000
    with pytest.raises(BudgetExceeded):
        _msg(anthropic_client)
    assert mock.count("/count_tokens") == 1
    assert mock.count("/messages") == 0


def test_strict_mode_counts_tools_far_from_limit(mock, anthropic_client):
    guard = _near_limit_guard(budget_mode="strict", max_cost_usd=1000.0)
    _msg(anthropic_client, max_tokens=10, tools=[TOOL])
    assert mock.count("/count_tokens") == 1
    assert guard.stats.exact_token_counts == 1


def test_strict_scope_budget_counts_without_exact_tokens(mock, anthropic_client):
    guard = priced(parry.install(), MODEL)
    guard.set_budget("tenant", 1.2, mode="strict")
    mock.state.count_tokens = 1_000_000
    with guard.scope("tenant"), pytest.raises(BudgetExceeded):
        _msg(anthropic_client)
    assert mock.count("/count_tokens") == 1
    assert mock.count("/messages") == 0


# --- providers ---------------------------------------------------------------


def test_openai_responses_uses_input_tokens_endpoint(mock, openai_client):
    if not hasattr(getattr(openai_client, "responses", None), "input_tokens"):
        pytest.skip("this openai SDK has no responses.input_tokens")
    guard = priced(parry.install(max_cost_usd=1000.0, exact_tokens="near_limit"), "gpt-4.1")
    mock.state.count_tokens = 42
    openai_client.responses.create(model="gpt-4.1", input="hello", tools=[RESPONSES_TOOL])
    assert mock.count("/input_tokens") == 1
    assert mock.count("/responses") == 1
    body = next(r for r in mock.requests if r["path"].endswith("/input_tokens"))["body"]
    assert body["model"] == "gpt-4.1"
    assert body["input"] == "hello"
    assert guard.stats.exact_token_counts == 1


def test_openai_chat_with_tools_is_not_counted(mock, openai_client):
    guard = priced(parry.install(max_cost_usd=1000.0, exact_tokens="near_limit"), "gpt-4o")
    openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
    )
    assert mock.count("/input_tokens") == 0
    assert mock.count("/chat/completions") == 1
    assert guard.stats.exact_token_counts == 0


async def test_async_anthropic_counts_with_async_client(mock, async_anthropic_client):
    guard = _near_limit_guard(exact_tokens="near_limit", max_cost_usd=1000.0)
    mock.state.count_tokens = 11
    await _msg(async_anthropic_client, max_tokens=10, tools=[TOOL])
    assert mock.count("/count_tokens") == 1
    assert mock.count("/messages") == 1
    assert guard.stats.exact_token_counts == 1


async def test_async_near_limit_refuses_on_the_exact_count(mock, async_anthropic_client):
    _near_limit_guard(exact_tokens="near_limit")
    mock.state.count_tokens = 1_000_000
    with pytest.raises(BudgetExceeded):
        await _msg(async_anthropic_client)
    assert mock.count("/messages") == 0


# --- stats and options ---------------------------------------------------------


def test_stats_count_exact_calls(mock, anthropic_client):
    guard = _near_limit_guard(exact_tokens="near_limit", max_cost_usd=1000.0)
    assert guard.stats.exact_token_counts == 0
    _msg(anthropic_client, "one", max_tokens=10, tools=[TOOL])
    _msg(anthropic_client, "two", max_tokens=10, tools=[TOOL])
    _msg(anthropic_client, "three", max_tokens=10)  # far from the limit, no tools
    assert guard.stats.exact_token_counts == 2
    assert "exact counts" in guard.stats.summary()


def test_invalid_exact_tokens_value_is_rejected():
    with pytest.raises(ValueError):
        parry.Parry(exact_tokens="always")
    assert parry.Parry(exact_tokens="near_limit").exact_tokens == "near_limit"
    assert parry.Parry().exact_tokens is None


def test_wants_exact_detects_tools_and_media():
    assert not wants_exact({"messages": [{"role": "user", "content": "hi"}]})
    assert not wants_exact({"messages": [{"role": "user", "content": "hi"}], "tools": []})
    assert wants_exact({"tools": [TOOL]})
    for part_type in ("image", "image_url", "input_image", "file", "input_file", "document"):
        part = {"type": part_type}
        assert wants_exact({"messages": [{"role": "user", "content": [part]}]})
        assert wants_exact({"input": [{"role": "user", "content": [part]}]})
    text = {"type": "text", "text": "hi"}
    assert not wants_exact({"messages": [{"role": "user", "content": [text]}]})


def test_margin_is_twenty_percent():
    assert pytest.approx(0.2) == EXACT_MARGIN
