"""Run limits, budget alerts, reasoning counters, final billing errors and
charges kept through a store outage."""

from __future__ import annotations

import logging
import time

import pytest
from conftest import chat, message, priced_guard

import parry
from parry._adapters import ANTHROPIC_MESSAGES, OPENAI_RESPONSES
from parry._budget import GLOBAL
from parry._errors import StateUnavailable
from parry._errors_classify import HTTPFailure, _is_quota_exhausted, retry_delay_hint
from parry._holds import flush_late
from parry._wire import GoogleWire

# --- runs -------------------------------------------------------------------


def test_max_calls_counts_cache_hits(mock, openai_client):
    g = priced_guard()
    with g.run(budget=1.0, max_calls=2) as run:
        chat(openai_client)
        chat(openai_client)  # a cache hit still counts: the loop is what we stop
        assert run.calls_remaining == 0
        with pytest.raises(parry.RunLimitExceeded) as err:
            chat(openai_client)
    assert (err.value.reason, err.value.limit) == ("max_calls", 2)
    assert mock.count() == 1
    assert g.stats.run_limit_stops == 1
    chat(openai_client)  # outside the run nothing is limited


def test_retries_are_not_calls(mock, openai_client):
    g = priced_guard(cache=False, retry_base_delay=0.001)
    mock.state.failures.extend([500, 500])
    with g.run(budget=1.0, max_calls=1):
        chat(openai_client)
    assert mock.count() == 3


def test_max_seconds(mock, openai_client):
    g = priced_guard(cache=False)
    with g.run(budget=1.0, max_seconds=0.15) as run:
        chat(openai_client)
        assert run.seconds_remaining > 0
        time.sleep(0.2)
        with pytest.raises(parry.RunLimitExceeded, match=r"0\.15 seconds"):
            chat(openai_client)
        assert run.seconds_remaining == 0


def test_a_nested_scope_and_a_joined_run_share_the_limit(mock, openai_client):
    g = priced_guard(cache=False)
    with g.run(budget=1.0, max_calls=3) as run:
        with g.scope("inner"):
            chat(openai_client)
        with g.run(join=run.id) as joined:
            assert joined.max_calls == 3
            chat(openai_client)
        assert run.calls_remaining is not None
        assert run.calls_remaining < 2


@pytest.mark.parametrize(
    "kw", [{"max_calls": 0}, {"max_seconds": 0}, {"join": "x", "max_calls": 1}]
)
def test_bad_run_limits(kw):
    with pytest.raises(ValueError, match="max_|joined"):
        parry.Parry().run(**kw)


# --- alerts ------------------------------------------------------------------


def test_alerts_fire_once_per_threshold(mock, openai_client):
    g = priced_guard(cache=False, max_cost_usd=0.02)
    seen: list[parry.BudgetAlert] = []
    g.add_budget_alert(seen.append)
    for _ in range(4):  # 25%, 50%, 75%, 100%
        chat(openai_client)
    assert [a.threshold for a in seen] == [0.5, 0.75, 0.9]
    assert seen[0].scope is None
    assert seen[0].remaining_usd == pytest.approx(0.01)
    g.remove_budget_alerts()
    assert not g._alerts


def test_alert_scope_filter_and_failing_callback(mock, openai_client, caplog):
    g = priced_guard(cache=False)
    g.set_budget("a", 0.005)
    g.set_budget("b", 0.005)
    seen = []

    def boom(alert):
        seen.append(alert.scope)
        raise RuntimeError("no")

    g.add_budget_alert(boom, scope="a")
    with caplog.at_level(logging.WARNING, "parry"):
        for name in ("a", "b"):
            with g.scope(name):
                chat(openai_client)
    assert seen == ["a"]
    assert "callback raised" in caplog.text


def test_default_alert_logs(mock, openai_client, caplog):
    g = priced_guard(max_cost_usd=0.005)
    g.add_budget_alert()
    with caplog.at_level(logging.WARNING, "parry"):
        chat(openai_client)
    assert "100% spent" in caplog.text


def test_tool_spend_alerts():
    g = parry.Parry(max_cost_usd=1.0)
    seen = []
    g.add_budget_alert(seen.append, thresholds=[0.5])
    g.record_tool(0.6)
    assert len(seen) == 1


def test_bad_thresholds():
    for bad in ([], [0], [1.5]):
        with pytest.raises(ValueError, match="thresholds"):
            parry.Parry().add_budget_alert(thresholds=bad)


# --- reasoning ----------------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True])
def test_reasoning_that_ate_the_answer(mock, openai_client, stream):
    g = priced_guard()
    events = []
    g.add_observer(events.append)
    mock.state.reasoning_only = 5
    mock.state.stream_usage_always = True
    result = chat(openai_client, stream=stream)
    if stream:
        list(result)
    stats = g.stats
    assert (stats.reasoning_tokens, stats.reasoning_exhausted) == (5, 1)
    assert events[-1].reasoning_exhausted
    assert "empty answers" in stats.summary()
    codes = {f.code for f in g.doctor().findings}
    assert {"reasoning.exhausted", "reasoning.share"} <= codes


def test_an_ordinary_answer_is_not_flagged(mock, openai_client, anthropic_client):
    g = priced_guard()
    chat(openai_client)
    message(anthropic_client)
    assert g.stats.reasoning_exhausted == 0


def test_other_providers_report_reasoning():
    responses = {
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "reasoning"}],
        "usage": {
            "input_tokens": 1,
            "output_tokens": 9,
            "output_tokens_details": {"reasoning_tokens": 9},
        },
    }
    anthropic = {
        "stop_reason": "max_tokens",
        "content": [{"type": "thinking"}],
        "usage": {
            "input_tokens": 1,
            "output_tokens": 9,
            "output_tokens_details": {"thinking_tokens": 9},
        },
    }
    google = {
        "candidates": [{"finishReason": "MAX_TOKENS", "content": {}}],
        "usageMetadata": {"promptTokenCount": 1, "thoughtsTokenCount": 9},
    }
    for adapter, body in (
        (OPENAI_RESPONSES, responses),
        (ANTHROPIC_MESSAGES, anthropic),
        (GoogleWire(), google),
    ):
        detail = adapter.usage_detailed(body)
        assert detail is not None
        assert (detail.output, detail.reasoning) == (9, 9)
        assert adapter.reasoning_exhausted(body, detail)


# --- billing errors ----------------------------------------------------------------


def _failure(status, error):
    return HTTPFailure(status, {}, {"error": error})


@pytest.mark.parametrize(
    "error",
    [
        {"code": "insufficient_quota", "message": "x"},
        {"code": "billing_hard_limit_reached"},
        {"type": "rate_limit_error", "details": {"error_code": "enforced_spend_limit_reached"}},
        {"message": "Your credit balance is too low to access the API"},
        {"details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProject"}]}]},
    ],
)
def test_billing_errors_are_final_everywhere(error):
    exc = _failure(429, error)
    assert _is_quota_exhausted(exc)
    assert parry.Retry().classify(exc)[0] is False


def test_geminis_per_minute_429_is_retried_after_its_hint():
    exc = _failure(
        429,
        {
            "message": "You exceeded your current quota, please check your plan",
            "details": [{"retryDelay": "17s"}, {"violations": [{"quotaId": "PerMinute"}]}],
        },
    )
    assert retry_delay_hint(exc) == 17
    assert parry.Retry().classify(exc) == (True, 17.0)


def test_google_errors_carry_an_integer_code():
    class ServerError(Exception):
        code = 503

    class Teapot(Exception):
        code = 200

    assert parry.Retry().classify(ServerError())[0] is True
    assert parry.Retry().classify(Teapot())[0] is False


def test_retry_call_stops_on_a_billing_error():
    tries = []

    def call():
        tries.append(1)
        raise _failure(429, {"code": "insufficient_quota"})

    with pytest.raises(HTTPFailure):
        parry.Retry(base_delay=0.001).call(call)
    assert len(tries) == 1


# --- outages ------------------------------------------------------------------


def spent(g):
    return g._state.status(GLOBAL)[1]


def test_charges_survive_a_store_outage(mock, openai_client, monkeypatch):
    g = priced_guard(cache=False, max_cost_usd=1.0)
    settle = g._state.settle

    def down(*a, **kw):
        raise StateUnavailable("down")

    monkeypatch.setattr(g._state, "settle", down)
    chat(openai_client)
    assert spent(g) == 0
    monkeypatch.setattr(g._state, "settle", settle)
    chat(openai_client)  # its admission settles the first one
    assert spent(g) == pytest.approx(0.010)
    assert flush_late(g._state) == 0


def test_flush_keeps_what_still_fails():
    from parry._holds import settle_or_queue

    class Down:
        def settle(self, *a, **kw):
            raise StateUnavailable("down")

    state = Down()
    settle_or_queue(state, {"a": 1.0})  # type: ignore[arg-type]
    settle_or_queue(state, {"a": 2.0})  # type: ignore[arg-type]
    assert flush_late(state) == 2  # type: ignore[arg-type]
