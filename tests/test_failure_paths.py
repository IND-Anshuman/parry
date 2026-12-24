"""Failure paths bill what the provider billed: interrupted streams, incomplete
results, timed-out attempts, retries, and Anthropic prompt-cache usage. Unless
a test says otherwise, ``priced_guard`` prices output at $0.001/token and input
at nothing, and ``priced`` prices both at $0.001/token, so every cost is exact."""

from __future__ import annotations

import pytest
from conftest import COMPLETION_TOKENS, PROMPT_TOKENS, chat, message, priced, priced_guard, sdk

import parry
from parry._adapters import request_json
from parry._budget import GLOBAL
from parry._parry_native import estimate_tokens

SONNET = "claude-sonnet-5-5"
SENTENCE = "one two three four five six seven eight"
TOKEN = 0.001  # one output token under priced_guard


def _fast_client(mock):
    """An OpenAI client that gives up after 100 ms and leaves retries to parry."""
    return sdk("openai").OpenAI(
        base_url=f"{mock.url}/v1", api_key="test-key", max_retries=0, timeout=0.1
    )


def _strict(max_out: int, **kwargs) -> parry.Parry:
    guard = priced_guard(budget_mode="strict", **kwargs)
    guard.set_pricing("gpt-4o", 0.0, 1000.0, max_output_tokens=max_out, context_window=None)
    return guard


def _left(guard: parry.Parry) -> float | None:
    """Dollars left under the guard-wide max_cost_usd. budget_remaining() with
    no active scope reports named scopes only, so it returns None here."""
    return guard._state.available(GLOBAL)


def _read(stream, n: int) -> None:
    it = iter(stream)
    for _ in range(n):
        next(it)


# --- interrupted streams ----------------------------------------------------


def test_interrupted_openai_stream_bills_output_seen_so_far(mock, openai_client):
    guard = priced_guard(max_cost_usd=1.0)
    mock.state.reply = SENTENCE
    stream = chat(openai_client, stream=True)
    _read(stream, 4)  # the role chunk and three words
    stream.close()
    cost = guard.stats.total_cost_usd
    assert 0 < cost < len(SENTENCE.split()) * TOKEN
    assert guard.stats.estimated_requests == 1
    assert _left(guard) == pytest.approx(1.0 - cost)  # the hold is gone
    assert guard._inflight == 0.0


def test_interrupted_anthropic_stream_bills_streamed_text_not_start_usage(mock, anthropic_client):
    guard = priced_guard(max_cost_usd=1.0)
    mock.state.reply = SENTENCE
    stream = message(anthropic_client, stream=True)
    _read(stream, 6)  # message_start, block start, four words
    stream.close()
    cost = guard.stats.total_cost_usd
    assert cost > TOKEN  # message_start alone reports 1 output token
    assert cost < len(SENTENCE.split()) * TOKEN
    assert guard.stats.estimated_requests == 1
    assert _left(guard) == pytest.approx(1.0 - cost)


def test_cut_stream_without_usage_is_estimated_from_its_text(mock, openai_client):
    guard = priced_guard(max_cost_usd=1.0)
    mock.state.reply = SENTENCE
    mock.state.stream_cut_after = 4  # the connection ends before the usage chunk
    stream = chat(openai_client, stream=True)
    try:
        for _ in stream:
            pass
    except Exception:  # an SDK may raise on the truncated body; the bill is the same
        pass
    assert guard.stats.total_cost_usd > 0
    assert guard.stats.estimated_requests == 1
    assert guard._inflight == 0.0


# --- incomplete results -----------------------------------------------------


def test_incomplete_responses_result_is_billed_and_not_cached(mock, openai_client):
    if not hasattr(openai_client, "responses"):
        pytest.skip("this openai SDK has no responses API")
    guard = priced_guard()
    mock.state.response_status = "incomplete"
    for _ in range(2):
        openai_client.responses.create(model="gpt-4o", input="hello")
    assert mock.count("/responses") == 2  # the second call was not served from cache
    assert guard.stats.cache_hits == 0
    assert guard.stats.total_cost_usd == pytest.approx(2 * COMPLETION_TOKENS * TOKEN)


def test_incomplete_responses_stream_is_billed(mock, openai_client):
    if not hasattr(openai_client, "responses"):
        pytest.skip("this openai SDK has no responses API")
    guard = priced_guard()
    mock.state.response_status = "incomplete"
    stream = openai_client.responses.create(model="gpt-4o", input="hello", stream=True)
    kinds = [event.type for event in stream]
    assert kinds[-1] == "response.incomplete"
    assert guard.stats.total_cost_usd == pytest.approx(COMPLETION_TOKENS * TOKEN)
    # Nothing was cached from the incomplete stream.
    openai_client.responses.create(model="gpt-4o", input="hello")
    assert mock.count("/responses") == 2


# --- timed-out attempts and retries -----------------------------------------


def test_timed_out_attempt_then_success_charges_both(mock):
    guard = priced(parry.install(cache=False, max_cost_usd=10.0), "gpt-4o")
    mock.state.delays.append(0.5)  # the first attempt outlives the client's 100 ms
    chat(_fast_client(mock), "hello")
    assert mock.count("/chat/completions") == 2
    prompt = estimate_tokens(
        request_json({"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}),
        "gpt-4o",
    )
    real = (PROMPT_TOKENS + COMPLETION_TOKENS) * TOKEN
    assert guard.stats.estimated_requests == 1
    assert guard.stats.total_cost_usd == pytest.approx(prompt * TOKEN + real)
    assert _left(guard) == pytest.approx(10.0 - prompt * TOKEN - real)
    assert guard._inflight == 0.0


def test_timed_out_attempt_strict_charges_worst_case(mock):
    guard = _strict(50, cache=False, max_cost_usd=1.0)
    mock.state.delays.append(0.5)
    chat(_fast_client(mock), "hello")
    assert mock.count("/chat/completions") == 2
    # The attempt that timed out may have produced all 50 tokens it was capped at.
    expected = 50 * TOKEN + COMPLETION_TOKENS * TOKEN
    assert mock.requests[0]["body"]["max_tokens"] == 50
    assert guard.stats.estimated_requests == 1
    assert guard.stats.total_cost_usd == pytest.approx(expected)
    assert _left(guard) == pytest.approx(1.0 - expected)
    assert guard._inflight == 0.0


def test_timed_out_call_that_never_recovers_is_charged_per_attempt(mock):
    guard = priced(parry.install(cache=False, max_attempts=2), "gpt-4o")
    mock.state.delay = 0.5
    with pytest.raises(Exception):  # noqa: B017 - the SDK's APITimeoutError
        chat(_fast_client(mock), "hello")
    assert mock.count("/chat/completions") == 2
    assert guard.stats.estimated_requests == 2
    assert guard.stats.total_cost_usd > 0


def test_retried_5xx_charges_once(mock, openai_client):
    guard = priced(parry.install(cache=False, max_cost_usd=10.0), "gpt-4o")
    mock.state.failures.append(500)
    chat(openai_client)
    assert mock.count("/chat/completions") == 2
    assert guard.stats.estimated_requests == 0  # a refused request is not billed
    assert guard.stats.total_cost_usd == pytest.approx((PROMPT_TOKENS + COMPLETION_TOKENS) * TOKEN)
    assert _left(guard) == pytest.approx(10.0 - 0.015)


# --- Anthropic prompt-cache usage -------------------------------------------


def test_anthropic_cache_write_tokens_billed_at_write_rate(mock, anthropic_client):
    guard = parry.install(cache=False)
    mock.state.cache_write_tokens = 1000
    message(anthropic_client)
    expected = guard._cost.compute_tiered(
        SONNET, PROMPT_TOKENS, COMPLETION_TOKENS, cache_write_5m_tokens=1000
    )
    plain = guard._cost.compute_tiered(SONNET, PROMPT_TOKENS, COMPLETION_TOKENS)
    assert expected > plain
    assert guard.stats.total_cost_usd == pytest.approx(expected)


def test_anthropic_stream_cache_writes_match_non_stream(mock, anthropic_client):
    guard = parry.install(cache=False)
    mock.state.cache_write_tokens = 1000
    mock.state.cache_read_tokens = 500
    mock.state.delta_usage_full = True
    message(anthropic_client)
    non_stream = guard.stats.total_cost_usd
    for _ in message(anthropic_client, stream=True):
        pass
    streamed = guard.stats.total_cost_usd - non_stream
    expected = guard._cost.compute_tiered(
        SONNET,
        PROMPT_TOKENS,
        COMPLETION_TOKENS,
        cached_input_tokens=500,
        cache_write_5m_tokens=1000,
    )
    assert non_stream == pytest.approx(expected)
    assert streamed == pytest.approx(non_stream)


def test_anthropic_1h_cache_write_tier(mock, anthropic_client):
    guard = parry.install(cache=False)
    mock.state.cache_write_tokens = 1000
    mock.state.cache_write_1h = True
    mock.state.delta_usage_full = True
    message(anthropic_client)
    one_hour = guard._cost.compute_tiered(
        SONNET, PROMPT_TOKENS, COMPLETION_TOKENS, cache_write_1h_tokens=1000
    )
    five_min = guard._cost.compute_tiered(
        SONNET, PROMPT_TOKENS, COMPLETION_TOKENS, cache_write_5m_tokens=1000
    )
    assert one_hour > five_min  # the 1h write rate is higher
    assert guard.stats.total_cost_usd == pytest.approx(one_hour)
    for _ in message(anthropic_client, stream=True):
        pass
    assert guard.stats.total_cost_usd == pytest.approx(2 * one_hour)
