"""Regressions from the 1.0 review: cache-key gaps, budget bypasses through the
SDKs' helper methods, and SQLAlchemy-style sqlite URLs."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from conftest import chat

import parry
from parry import BudgetExceeded
from parry._backends import SQLiteState, open_state

# Input is free and output is $0.001/token; the mock returns 5 output tokens,
# so one billed call costs exactly $0.005.
OUT_PER_CALL = 0.005
CLAUDE = "claude-sonnet-5-5"


def _priced(**kwargs) -> parry.Parry:
    g = parry.install(**kwargs)
    for model in ("gpt-4o", CLAUDE):
        g.set_pricing(model, input_per_million=0.0, output_per_million=1000.0)
    return g


# --- cache key -----------------------------------------------------------------


def test_extra_body_is_part_of_the_cache_key(openai_client, mock):
    parry.install(cache=True)
    chat(openai_client, extra_body={"reasoning_effort": "low"})
    chat(openai_client, extra_body={"reasoning_effort": "high"})
    assert mock.count("/chat/completions") == 2
    chat(openai_client, extra_body={"reasoning_effort": "high"})
    assert mock.count("/chat/completions") == 2  # same extra_body: a hit


def test_extra_query_is_part_of_the_cache_key(openai_client, mock):
    parry.install(cache=True)
    chat(openai_client, extra_query={"api-version": "1"})
    chat(openai_client, extra_query={"api-version": "2"})
    assert mock.count() == 2  # (the mock counts paths with their query string)


def test_whitespace_only_stop_sequences_do_not_share_an_entry(openai_client, mock):
    parry.install(cache=True)
    chat(openai_client, stop=["\n"])
    chat(openai_client, stop=["\n\n"])
    assert mock.count("/chat/completions") == 2


def test_trailing_whitespace_in_a_prompt_is_a_different_request(openai_client, mock):
    parry.install(cache=True)
    chat(openai_client, content="hello")
    chat(openai_client, content="hello ")
    assert mock.count("/chat/completions") == 2


# --- parse() ---------------------------------------------------------------------


def _answer_model():
    pydantic = pytest.importorskip("pydantic")

    class Answer(pydantic.BaseModel):
        answer: str

    return Answer


def test_openai_parse_counts_toward_the_budget(openai_client, mock):
    answer = _answer_model()
    if not hasattr(openai_client.chat.completions, "parse"):
        pytest.skip("this openai version has no chat.completions.parse")
    mock.state.reply = '{"answer": "42"}'
    guard = _priced(cache=True, max_cost_usd=OUT_PER_CALL)
    kwargs = {"model": "gpt-4o", "messages": [{"role": "user", "content": "q"}]}
    r = openai_client.chat.completions.parse(response_format=answer, **kwargs)
    assert r.choices[0].message.parsed.answer == "42"
    assert guard.stats.total_cost_usd == pytest.approx(OUT_PER_CALL)
    with pytest.raises(BudgetExceeded):
        openai_client.chat.completions.parse(response_format=answer, **kwargs)
    assert mock.count("/chat/completions") == 1  # refused before sending


def test_openai_parse_is_not_cached(openai_client, mock):
    answer = _answer_model()
    if not hasattr(openai_client.chat.completions, "parse"):
        pytest.skip("this openai version has no chat.completions.parse")
    mock.state.reply = '{"answer": "42"}'
    _priced(cache=True)
    kwargs = {"model": "gpt-4o", "messages": [{"role": "user", "content": "q"}]}
    for _ in range(2):
        r = openai_client.chat.completions.parse(response_format=answer, **kwargs)
        assert r.choices[0].message.parsed.answer == "42"
    assert mock.count("/chat/completions") == 2


def test_anthropic_parse_counts_toward_the_budget(anthropic_client, mock):
    answer = _answer_model()
    if not hasattr(anthropic_client.messages, "parse"):
        pytest.skip("this anthropic version has no messages.parse")
    mock.state.reply = '{"answer": "42"}'
    guard = _priced(cache=False, max_cost_usd=OUT_PER_CALL)
    kwargs = {"model": CLAUDE, "max_tokens": 64, "messages": [{"role": "user", "content": "q"}]}
    anthropic_client.messages.parse(output_format=answer, **kwargs)
    assert guard.stats.total_cost_usd == pytest.approx(OUT_PER_CALL)
    with pytest.raises(BudgetExceeded):
        anthropic_client.messages.parse(output_format=answer, **kwargs)
    assert mock.count("/v1/messages") == 1


# --- Anthropic messages.stream() ---------------------------------------------------


def _stream_kwargs() -> dict:
    return {"model": CLAUDE, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}


def test_anthropic_stream_helper_is_metered_and_budgeted(anthropic_client, mock):
    guard = _priced(cache=False, max_cost_usd=OUT_PER_CALL)
    with anthropic_client.messages.stream(**_stream_kwargs()) as stream:
        assert stream.get_final_text().strip() == "echo: hi"
    assert guard.stats.total_cost_usd == pytest.approx(OUT_PER_CALL)
    with pytest.raises(BudgetExceeded):
        anthropic_client.messages.stream(**_stream_kwargs())
    assert mock.count("/v1/messages") == 1


def test_anthropic_stream_helper_text_stream(anthropic_client):
    guard = _priced(cache=False)
    with anthropic_client.messages.stream(**_stream_kwargs()) as stream:
        assert "".join(stream.text_stream).strip() == "echo: hi"
    assert guard.stats.total_cost_usd == pytest.approx(OUT_PER_CALL)


def test_anthropic_stream_helper_never_entered_releases_its_hold(anthropic_client, mock):
    guard = _priced(cache=False, max_cost_usd=1.0)
    manager = anthropic_client.messages.stream(**_stream_kwargs())
    assert guard._state.held(parry._budget.GLOBAL) > 0
    del manager
    import gc

    gc.collect()
    assert guard._state.held(parry._budget.GLOBAL) == 0
    assert mock.count("/v1/messages") == 0  # the request was never sent


def test_async_anthropic_stream_helper_is_metered(async_anthropic_client, mock):
    guard = _priced(cache=False, max_cost_usd=OUT_PER_CALL)

    async def run() -> str:
        async with async_anthropic_client.messages.stream(**_stream_kwargs()) as stream:
            return await stream.get_final_text()

    assert asyncio.run(run()).strip() == "echo: hi"
    assert guard.stats.total_cost_usd == pytest.approx(OUT_PER_CALL)
    with pytest.raises(BudgetExceeded):
        async_anthropic_client.messages.stream(**_stream_kwargs())
    assert mock.count("/v1/messages") == 1


# --- responses parry cannot read --------------------------------------------------


def test_with_streaming_response_is_charged_at_the_worst_case(openai_client, mock):
    guard = _priced(cache=False, max_cost_usd=0.1)
    kwargs = {"model": "gpt-4o", "messages": [{"role": "user", "content": "q"}], "max_tokens": 100}
    with openai_client.chat.completions.with_streaming_response.create(**kwargs) as r:
        r.read()
    # The body was never visible to parry, so it charged 100 tokens x $0.001.
    assert guard.stats.total_cost_usd == pytest.approx(0.1)
    with (
        pytest.raises(BudgetExceeded),
        openai_client.chat.completions.with_streaming_response.create(**kwargs),
    ):
        pass  # the request goes out on enter, and is refused there
    assert mock.count("/chat/completions") == 1


# --- sqlite URLs -------------------------------------------------------------------


def test_sqlalchemy_style_absolute_sqlite_url(tmp_path):
    posix = tmp_path.as_posix()
    four_slashes = (
        f"sqlite:///{posix}/a.db" if posix.startswith("/") else f"sqlite:////{posix}/a.db"
    )
    st = open_state(four_slashes)
    assert isinstance(st, SQLiteState)
    assert Path(st.path) == tmp_path / "a.db"
    st.close()
