"""parry's HTTP transport: requests no method hook sees, and what it adds to
the calls a hook does see."""

from __future__ import annotations

import asyncio
import gc
import json

import pytest
from conftest import chat, message, priced, sdk

import parry
from parry import _patch


def guard(**kw) -> parry.Parry:
    return priced(priced(parry.Parry(**kw), "gpt-4o"), "claude-sonnet-5-5")


def openai_with(mock, g, **kw):
    openai = pytest.importorskip("openai")
    kw.setdefault("max_retries", 0)
    return openai.OpenAI(
        base_url=f"{mock.url}/v1", api_key="k", http_client=parry.http_client(g), **kw
    )


def test_http_client_meters_without_any_hook(mock):
    g = guard()
    client = openai_with(mock, g)
    assert not _patch.is_installed()
    assert chat(client).choices[0].message.content == "echo: hello"
    assert g.total_cost_usd == pytest.approx(0.015)
    assert "stream_options" not in mock.requests[0]["body"]
    assert g.stats.requests == 1


def test_http_client_streams_are_billed(mock):
    g = guard()
    mock.state.stream_usage_always = True
    text = "".join(
        c.choices[0].delta.content or ""
        for c in chat(openai_with(mock, g), stream=True)
        if c.choices
    )
    assert text.strip() == "echo: hello"
    assert g.total_cost_usd == pytest.approx(0.015)


def test_abandoned_stream_releases_its_hold_and_is_billed(mock):
    g = guard(max_cost_usd=1.0, budget_mode="strict")
    stream = chat(openai_with(mock, g), stream=True, max_tokens=50)
    next(iter(stream))
    stream.close()
    del stream
    gc.collect()
    assert g._inflight == pytest.approx(0.0)
    assert g.total_cost_usd > 0


def test_budget_refusal_reaches_the_caller_through_openai(mock):
    g = guard(max_cost_usd=0.01)
    client = openai_with(mock, g, max_retries=2)
    chat(client)
    with pytest.raises(parry.BudgetExceeded):
        chat(client)
    assert mock.count() == 1  # refused before the wire, and not retried


@pytest.mark.parametrize("stream", [False, True])
def test_budget_refusal_reaches_the_caller_through_anthropic(mock, stream):
    anthropic = pytest.importorskip("anthropic")
    g = guard(max_cost_usd=0.01)
    client = anthropic.Anthropic(base_url=mock.url, api_key="k", http_client=parry.http_client(g))
    message(client)
    assert g.total_cost_usd == pytest.approx(0.015)
    with pytest.raises(parry.BudgetExceeded):
        message(client, stream=stream)
    assert mock.count() == 1


def test_budget_refusal_reaches_the_caller_through_async_anthropic(mock):
    anthropic = pytest.importorskip("anthropic")
    g = guard(max_cost_usd=0.01)

    async def run():
        http = parry.http_client(g, async_=True)
        client = anthropic.AsyncAnthropic(base_url=mock.url, api_key="k", http_client=http)
        await message(client)
        with pytest.raises(parry.BudgetExceeded):
            await message(client)

    asyncio.run(run())
    assert mock.count() == 1


def test_async_http_client(mock):
    openai = pytest.importorskip("openai")
    g = guard(max_cost_usd=0.01)

    async def run():
        client = openai.AsyncOpenAI(
            base_url=f"{mock.url}/v1",
            api_key="k",
            max_retries=0,
            http_client=parry.http_client(g, async_=True),
        )
        await chat(client)
        with pytest.raises(parry.BudgetExceeded):
            await chat(client)

    asyncio.run(run())
    assert g.total_cost_usd == pytest.approx(0.015)
    assert mock.count() == 1


def test_strict_budget_caps_the_output_on_the_wire(mock):
    g = guard(max_cost_usd=0.5, budget_mode="strict")
    g.set_pricing("gpt-4o", 0.0, 1000.0, max_output_tokens=100)
    chat(openai_with(mock, g))
    body = mock.requests[0]["body"]
    assert body.get("max_tokens") or body.get("max_completion_tokens")


@pytest.mark.parametrize(
    ("path", "body", "model"),
    [
        ("/v1/messages", {"model": "m", "max_tokens": 9, "messages": []}, "m"),
        ("/v1beta/models/gem:generateContent", {"contents": []}, "gem"),
        ("/api/chat", {"model": "m", "messages": [], "stream": True}, "m"),
        ("/v1/responses", {"model": "m", "input": "hi"}, "m"),
    ],
)
def test_plain_http_requests_are_metered(mock, path, body, model):
    g = priced(parry.Parry(), model)
    with parry.http_client(g) as client:
        assert client.post(mock.url + path, json=body).status_code == 200
    assert g.total_cost_usd == pytest.approx(0.015)


def test_gemini_wire_stream(mock):
    g = priced(parry.Parry(), "gem")
    with parry.http_client(g) as client:
        client.post(
            f"{mock.url}/v1beta/models/gem:streamGenerateContent?alt=sse", json={"contents": []}
        )
    assert g.total_cost_usd == pytest.approx(0.015)


def test_a_plain_client_gets_the_parry_error_itself(mock):
    g = priced(parry.Parry(max_cost_usd=0.001), "m")
    body = {"model": "m", "messages": []}
    with parry.http_client(g) as client:
        client.post(f"{mock.url}/v1/chat/completions", json=body)
        with pytest.raises(parry.BudgetExceeded):
            client.post(f"{mock.url}/v1/chat/completions", json=body)


def test_other_requests_pass_through(mock):
    g = guard()
    with parry.http_client(g) as client:
        client.post(f"{mock.url}/v1/files", json={"model": "gpt-4o"})
        client.post(f"{mock.url}/v1/messages/count_tokens", json={"model": "m"})
        with parry.bypass():
            client.post(f"{mock.url}/v1/embeddings", json={"model": "m", "input": "x"})
    assert g.stats.requests == 0


def test_wrap_covers_endpoints_without_a_hook(mock, openai_client):
    g = parry.Parry()
    g.set_pricing("text-embedding-3-small", input_per_million=1000.0, output_per_million=0.0)
    parry.wrap(openai_client, g)
    openai_client.embeddings.create(model="text-embedding-3-small", input="x")
    assert g.total_cost_usd == pytest.approx(0.001)
    parry.unwrap(openai_client)
    openai_client.embeddings.create(model="text-embedding-3-small", input="x")
    assert g.total_cost_usd == pytest.approx(0.001)
    assert not getattr(openai_client._client._transport, "parry_transport", False)


def test_wrap_bills_a_hooked_call_once(mock, openai_client):
    g = guard()
    parry.wrap(openai_client, g)
    chat(openai_client)
    assert g.stats.requests == 1
    assert g.total_cost_usd == pytest.approx(0.015)
    chat(openai_client)  # and the cache still works
    assert mock.count() == 1


def test_with_options_copies_stay_guarded(mock, openai_client):
    g = guard(cache=False)
    parry.wrap(openai_client, g)
    chat(openai_client.with_options(timeout=5))
    assert g.total_cost_usd == pytest.approx(0.015)
    assert g.stats.requests == 1


def test_a_shared_http_client_meters_only_hooked_calls(mock):
    openai = pytest.importorskip("openai")
    lib = pytest.importorskip("httpx2")
    g = guard()
    shared = lib.Client()
    mine = openai.OpenAI(base_url=f"{mock.url}/v1", api_key="k", http_client=shared)
    other = openai.OpenAI(base_url=f"{mock.url}/v1", api_key="k", http_client=shared)
    parry.wrap(mine, g)
    chat(other)
    assert g.stats.requests == 0
    chat(mine)
    assert g.stats.requests == 1


def test_attempts_do_not_multiply_with_the_sdk(mock):
    openai = pytest.importorskip("openai")
    g = guard(cache=False, retry_base_delay=0.001, retry_max_delay=0.002)
    client = parry.wrap(openai.OpenAI(base_url=f"{mock.url}/v1", api_key="k", max_retries=2), g)
    mock.state.failures.extend([500] * 10)
    with pytest.raises(openai.InternalServerError):
        chat(client)
    assert mock.count() == 3
    assert g.stats.retries == 2


def test_sdk_timeout_retries_are_billed_and_capped(mock):
    openai = pytest.importorskip("openai")
    g = guard(cache=False, retry_base_delay=0.001, retry_max_delay=0.002)
    client = parry.wrap(
        openai.OpenAI(base_url=f"{mock.url}/v1", api_key="k", max_retries=1, timeout=0.2), g
    )
    mock.state.delays.extend([0.6])
    chat(client, max_tokens=5)
    assert mock.count() == 2
    assert g.stats.retries == 1
    assert g.total_cost_usd > 0.015  # the attempt that timed out may have been billed


def test_a_retry_must_fit_a_strict_budget(mock):
    openai = pytest.importorskip("openai")
    # Each attempt's worst case is about $0.06, so a second one does not fit.
    g = guard(cache=False, max_cost_usd=0.09, budget_mode="strict", retry_base_delay=0.001)
    client = parry.wrap(
        openai.OpenAI(base_url=f"{mock.url}/v1", api_key="k", max_retries=2, timeout=0.2), g
    )
    mock.state.delays.extend([0.6, 0.6, 0.6])
    with pytest.raises(parry.BudgetExceeded):
        chat(client, max_tokens=50)
    assert mock.count() == 1


def test_each_sdk_attempt_uses_a_fresh_pooled_key(mock):
    openai = pytest.importorskip("openai")
    g = guard(cache=False, retry=False)
    g.set_keys("openai", ["k1", "k2"])
    client = parry.wrap(openai.OpenAI(base_url=f"{mock.url}/v1", api_key="k", max_retries=1), g)
    mock.state.failures.append(429)
    mock.state.retry_after = "0"
    chat(client)
    used = [
        next(v for k, v in r["headers"].items() if k.lower() == "authorization")
        for r in mock.requests
    ]
    assert used == ["Bearer k1", "Bearer k2"]


@pytest.mark.parametrize("wrapped", [True, False])
def test_billing_429_is_never_retried(mock, wrapped):
    openai = pytest.importorskip("openai")
    g = guard(cache=False, retry_base_delay=0.001)
    if wrapped:
        client = openai.OpenAI(base_url=f"{mock.url}/v1", api_key="k", max_retries=2)
        parry.wrap(client, g)
    else:
        client = openai_with(mock, g, max_retries=2)
    mock.state.failures.extend([(429, "insufficient_quota")] * 5)
    with pytest.raises(openai.RateLimitError):
        chat(client)
    assert mock.count() == 1


def test_groq_on_plain_httpx(mock):
    groq = sdk("groq")
    g = priced(parry.Parry(), "llama")
    client = groq.Groq(
        base_url=mock.url, api_key="k", http_client=parry.http_client(g, lib="httpx")
    )
    chat(client, model="llama")
    assert g.total_cost_usd == pytest.approx(0.015)


def test_http_client_rejects_an_unknown_library():
    with pytest.raises(ValueError, match="httpx2"):
        parry.http_client(lib="requests")


def test_strict_install_raises_for_an_unhookable_sdk(monkeypatch):
    pytest.importorskip("openai")
    real = _patch._load
    monkeypatch.setattr(
        _patch, "_load", lambda mod, *a: None if mod.startswith("openai.") else real(mod, *a)
    )
    with pytest.raises(parry.NotGuarded) as err:
        parry.install(strict=True)
    assert err.value.providers == ("openai",)
    assert not _patch.is_installed()
    assert parry.get_guard() is None
    parry.install()  # the default still only warns


def test_compressed_bodies_are_read():
    import gzip

    lib = pytest.importorskip("httpx2")
    body = json.dumps(
        {"model": "m", "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "choices": []}
    ).encode()

    class Raw(lib.SyncByteStream):
        def __iter__(self):
            yield gzip.compress(body)

    inner = lib.MockTransport(
        lambda r: lib.Response(
            200,
            headers={"content-type": "application/json", "content-encoding": "gzip"},
            stream=Raw(),
        )
    )
    g = priced(parry.Parry(), "m")
    with parry.http_client(g, lib="httpx2", transport=inner) as client:
        r = client.post("https://x.test/v1/chat/completions", json={"model": "m", "messages": []})
    assert r.json()["model"] == "m"
    assert g.total_cost_usd == pytest.approx(0.015)
