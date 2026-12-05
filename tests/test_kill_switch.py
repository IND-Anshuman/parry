"""PARRY_DISABLE takes parry out of the request path without a code change."""

from __future__ import annotations

import pytest
from conftest import chat, message

import parry
from parry import _state


@pytest.fixture
def disabled(monkeypatch):
    monkeypatch.setenv("PARRY_DISABLE", "1")


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_truthy_values_disable(monkeypatch, value):
    monkeypatch.setenv("PARRY_DISABLE", value)
    assert _state.disabled()


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off"])
def test_other_values_do_not(monkeypatch, value):
    monkeypatch.setenv("PARRY_DISABLE", value)
    assert not _state.disabled()


def test_calls_pass_straight_through(disabled, mock, openai_client, anthropic_client):
    guard = parry.install(max_cost_usd=0.0)  # would refuse every call if active
    chat(openai_client)
    chat(openai_client)
    message(anthropic_client)
    assert mock.count() == 3  # no cache, no budget
    assert guard.stats.requests == 0  # no accounting


async def test_async_calls_pass_straight_through(disabled, mock, async_openai_client):
    guard = parry.install(max_cost_usd=0.0)
    for _ in range(2):
        await async_openai_client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
        )
    assert mock.count() == 2 and guard.stats.requests == 0


def test_wrapped_client_and_context_guard_pass_through(disabled, mock, openai_client):
    guard = parry.Parry(max_cost_usd=0.0)
    guard.wrap(openai_client)
    chat(openai_client)
    with parry.Parry(max_cost_usd=0.0):
        chat(openai_client)
    assert mock.count() == 2


def test_building_blocks_are_inert(disabled):
    guard = parry.Parry(max_cost_usd=0.0)
    guard.check_budget("gpt-4o", 10_000)  # no raise
    guard.acquire("openai", "gpt-4o")
    assert guard.record_usage("openai", "gpt-4o", 100, 100) == 0.0
    guard.record_tool(5.0)
    with guard.reserve_tool(5.0) as held:
        held.settle(5.0)
    assert guard.stats.requests == 0 and guard.stats.tool_cost_usd == 0.0


def test_can_be_flipped_at_runtime(monkeypatch, mock, openai_client):
    parry.install()
    monkeypatch.setenv("PARRY_DISABLE", "1")
    chat(openai_client)
    chat(openai_client)
    assert mock.count() == 2
    monkeypatch.delenv("PARRY_DISABLE")
    chat(openai_client)
    chat(openai_client)
    assert mock.count() == 3  # guarded again: the second call is a cache hit


def test_install_warns_when_disabled(disabled, caplog):
    parry.install()
    assert any("PARRY_DISABLE is set" in r.getMessage() for r in caplog.records)
