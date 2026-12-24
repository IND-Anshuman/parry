"""Each provider SDK, for real, against the in-process mock server: one upstream
request for two identical calls, a cache hit, and the exact metered cost.

Bedrock is covered for ``converse`` only. ``converse_stream`` is not guarded by parry
in this release, so it is neither hooked nor tested here (the mock does not speak
AWS's binary event-stream encoding either)."""

from __future__ import annotations

import pytest
from conftest import priced, sdk

import parry

MODEL = "test-model"
MESSAGES = [{"role": "user", "content": "hi"}]
# OpenAI-shaped servers only report stream usage when asked; parry meters what it is sent.
USAGE = {"include_usage": True}


def mistral_class():
    """The Mistral client class: top-level in mistralai 1.x, in mistralai.client in 2.x+."""
    mistralai = sdk("mistralai")
    cls = getattr(mistralai, "Mistral", None)
    return cls or sdk("mistralai.client").Mistral


def test_groq_call_is_metered_and_cached(mock):
    groq = sdk("groq")
    guard = priced(parry.install(), MODEL)
    client = groq.Groq(base_url=mock.url, api_key="k", max_retries=0)
    for _ in range(2):
        client.chat.completions.create(model=MODEL, messages=MESSAGES)
    assert mock.count() == 1
    assert guard.stats.cache_hits == 1
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_groq_stream_is_metered(mock):
    groq = sdk("groq")
    guard = priced(parry.install(), MODEL)
    client = groq.Groq(base_url=mock.url, api_key="k", max_retries=0)
    stream = client.chat.completions.create(
        model=MODEL, messages=MESSAGES, stream=True, extra_body={"stream_options": USAGE}
    )
    assert len(list(stream)) > 0
    assert guard.stats.estimated_requests == 0
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_together_call_is_metered_and_cached(mock):
    together = sdk("together")
    guard = priced(parry.install(), MODEL)
    client = together.Together(base_url=mock.url, api_key="k", max_retries=0)
    for _ in range(2):
        client.chat.completions.create(model=MODEL, messages=MESSAGES)
    assert mock.count() == 1
    assert guard.stats.cache_hits == 1
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_together_stream_is_metered(mock):
    together = sdk("together")
    guard = priced(parry.install(), MODEL)
    client = together.Together(base_url=mock.url, api_key="k", max_retries=0)
    stream = client.chat.completions.create(
        model=MODEL, messages=MESSAGES, stream=True, extra_body={"stream_options": USAGE}
    )
    assert len(list(stream)) > 0
    assert guard.stats.estimated_requests == 0
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_mistral_call_is_metered_and_cached(mock):
    Mistral = mistral_class()
    guard = priced(parry.install(), MODEL)
    client = Mistral(api_key="k", server_url=mock.url)
    for _ in range(2):
        client.chat.complete(model=MODEL, messages=MESSAGES)
    assert mock.count() == 1
    assert guard.stats.cache_hits == 1
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_mistral_stream_is_metered(mock):
    Mistral = mistral_class()
    mock.state.stream_usage_always = True
    guard = priced(parry.install(), MODEL)
    client = Mistral(api_key="k", server_url=mock.url)
    stream = client.chat.stream(model=MODEL, messages=MESSAGES)
    assert len(list(stream)) > 0
    assert guard.stats.estimated_requests == 0
    assert guard.total_cost_usd == pytest.approx(0.015)


def google_client(mock):
    genai = sdk("google.genai")
    types = sdk("google.genai.types")
    return genai.Client(api_key="k", http_options=types.HttpOptions(base_url=mock.url))


def test_google_call_is_metered_and_cached(mock):
    client = google_client(mock)
    guard = priced(parry.install(), MODEL)
    for _ in range(2):
        client.models.generate_content(model=MODEL, contents="hi")
    assert mock.count() == 1
    assert guard.stats.cache_hits == 1
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_google_stream_is_metered(mock):
    client = google_client(mock)
    guard = priced(parry.install(), MODEL)
    stream = client.models.generate_content_stream(model=MODEL, contents="hi")
    assert len(list(stream)) > 0
    assert mock.count() == 1
    assert guard.stats.estimated_requests == 0
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_ollama_call_is_metered_and_cached(mock):
    ollama = sdk("ollama")
    guard = priced(parry.install(), MODEL)
    client = ollama.Client(host=mock.url)
    for _ in range(2):
        client.chat(model=MODEL, messages=MESSAGES)
    assert mock.count() == 1
    assert guard.stats.cache_hits == 1
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_ollama_stream_is_metered(mock):
    ollama = sdk("ollama")
    guard = priced(parry.install(), MODEL)
    client = ollama.Client(host=mock.url)
    stream = client.chat(model=MODEL, messages=MESSAGES, stream=True)
    assert len(list(stream)) > 0
    assert mock.count() == 1
    assert guard.stats.estimated_requests == 0
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_cohere_call_is_metered_and_cached(mock):
    cohere = sdk("cohere")
    guard = priced(parry.install(), MODEL)
    client = cohere.ClientV2(api_key="k", base_url=mock.url)
    for _ in range(2):
        client.chat(model=MODEL, messages=MESSAGES)
    assert mock.count() == 1
    assert guard.stats.cache_hits == 1
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_cohere_stream_is_metered(mock):
    cohere = sdk("cohere")
    guard = priced(parry.install(), MODEL)
    client = cohere.ClientV2(api_key="k", base_url=mock.url)
    stream = client.chat_stream(model=MODEL, messages=MESSAGES)
    assert len(list(stream)) > 0
    assert mock.count() == 1
    assert guard.stats.estimated_requests == 0
    assert guard.total_cost_usd == pytest.approx(0.015)


async def test_cohere_async_call_is_metered_and_cached(mock):
    cohere = sdk("cohere")
    guard = priced(parry.install(), MODEL)
    client = cohere.AsyncClientV2(api_key="k", base_url=mock.url)
    for _ in range(2):
        await client.chat(model=MODEL, messages=MESSAGES)
    assert mock.count() == 1
    assert guard.stats.cache_hits == 1
    assert guard.total_cost_usd == pytest.approx(0.015)


async def test_cohere_async_stream_is_metered(mock):
    cohere = sdk("cohere")
    guard = priced(parry.install(), MODEL)
    client = cohere.AsyncClientV2(api_key="k", base_url=mock.url)
    chunks = [event async for event in client.chat_stream(model=MODEL, messages=MESSAGES)]
    assert len(chunks) > 0
    assert mock.count() == 1
    assert guard.stats.estimated_requests == 0
    assert guard.total_cost_usd == pytest.approx(0.015)


def test_bedrock_call_is_metered_not_cached(mock):
    boto3 = sdk("boto3")
    from parry.integrations import bedrock

    guard = priced(parry.install(), MODEL)
    # Bedrock is deliberately not cached: two identical calls are two requests.
    client = bedrock.guard(
        boto3.client(
            "bedrock-runtime",
            region_name="us-east-1",
            endpoint_url=mock.url,
            aws_access_key_id="x",
            aws_secret_access_key="y",
        )
    )
    for _ in range(2):
        client.converse(modelId=MODEL, messages=[{"role": "user", "content": [{"text": "hi"}]}])
    assert mock.count() == 2
    assert guard.stats.cache_hits == 0
    assert guard.stats.estimated_requests == 0
    assert guard.total_cost_usd == pytest.approx(0.030)
