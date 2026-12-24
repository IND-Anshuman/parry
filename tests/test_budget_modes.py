"""Budget modes on the guard: strict worst cases, max_tokens injection and
clamping, hold renewal, and late settles. Outputs are priced at $0.001/token
(input free) so every cost is exact."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from conftest import chat, message, priced_guard

import parry
from parry import BudgetExceeded, _budget
from parry._budget import BudgetBook
from parry._call import _Call
from parry._holds import _Hold

OUT = "gpt-4o"


def _strict(max_out: int | None = 100, context: int | None = None, **kwargs) -> parry.Parry:
    """A strict guard whose gpt-4o has the given maximum output."""
    guard = priced_guard(budget_mode="strict", **kwargs)
    guard.set_pricing(OUT, 0.0, 1000.0, max_output_tokens=max_out, context_window=context)
    return guard


# --- modes ------------------------------------------------------------------


def test_default_mode_is_reserve():
    assert parry.Parry().budget_mode == "reserve"
    guard = priced_guard(max_cost_usd=100.0)
    guard.budget_default_output_tokens = 10
    hold = guard._admit(None, OUT, 10, None)
    assert hold is not None and not hold.strict
    assert hold.amount == pytest.approx(0.01)
    assert hold.out_tokens == 10
    hold.release()


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        parry.Parry(budget_mode="lenient")
    with pytest.raises(ValueError):
        parry.Parry().set_budget("t", 1.0, mode="lenient")


def test_budget_mode_setter_reconfigures_the_global_scope():
    guard = parry.Parry(max_cost_usd=1.0)
    assert guard._state.meta(_budget.GLOBAL).mode == "reserve"
    guard.budget_mode = "strict"
    assert guard.budget_mode == "strict"
    assert guard._state.meta(_budget.GLOBAL).mode == "strict"
    guard.budget_mode = "reserve"
    assert guard._state.meta(_budget.GLOBAL).mode == "reserve"


def test_max_cost_change_keeps_a_strict_global():
    guard = parry.Parry(max_cost_usd=1.0, budget_mode="strict")
    guard.max_cost_usd = 2.0
    assert guard._state.meta(_budget.GLOBAL).mode == "strict"


def test_custom_state_without_strict_feature_rejects_strict_mode():
    class Plain(BudgetBook):
        features = frozenset()

    with pytest.raises(ValueError):
        parry.Parry(state=Plain(), budget_mode="strict")
    guard = parry.Parry(state=Plain())
    with pytest.raises(ValueError):
        guard.budget_mode = "strict"
    with pytest.raises(ValueError):
        guard.set_budget("t", 1.0, mode="reserve")  # no "meta" feature either
    guard.set_budget("t", 1.0)  # without mode= it still works


def test_set_budget_without_mode_keeps_strict():
    guard = parry.Parry()
    guard.set_budget("t", 1.0, mode="strict")
    guard.set_budget("t", 2.0)
    assert guard._state.meta("t").mode == "strict"
    assert guard._state.limit("t") == 2.0
    guard.set_budget("t", 2.0, mode="reserve")  # an explicit mode may relax it
    assert guard._state.meta("t").mode == "reserve"


# --- strict worst case ------------------------------------------------------


def test_strict_refuses_when_worst_case_does_not_fit(mock, openai_client):
    _strict(max_out=100, max_cost_usd=0.05)  # worst case 100 x $0.001 = $0.10
    with pytest.raises(BudgetExceeded):
        chat(openai_client)
    assert mock.count("/chat/completions") == 0


def test_strict_injects_max_tokens(mock, openai_client):
    guard = _strict(max_out=50, max_cost_usd=1.0)
    chat(openai_client)
    assert mock.requests[-1]["body"]["max_tokens"] == 50
    assert "max_completion_tokens" not in mock.requests[-1]["body"]
    assert guard.stats.total_cost_usd == pytest.approx(0.005)
    assert guard._inflight == 0.0


def test_strict_keeps_the_callers_own_max_tokens(mock, openai_client):
    _strict(max_out=50, max_cost_usd=1.0)
    chat(openai_client, max_tokens=20)
    body = mock.requests[-1]["body"]
    assert body["max_tokens"] == 20
    assert "max_completion_tokens" not in body


def test_reserve_mode_does_not_touch_the_request(mock, openai_client):
    guard = priced_guard(max_cost_usd=1.0)
    guard.set_pricing(OUT, 0.0, 1000.0, max_output_tokens=50)
    chat(openai_client)
    body = mock.requests[-1]["body"]
    assert "max_tokens" not in body and "max_completion_tokens" not in body


def test_responses_injection_uses_max_output_tokens(mock, openai_client):
    if not hasattr(openai_client, "responses"):
        pytest.skip("this openai SDK has no responses API")
    guard = parry.install(budget_mode="strict", max_cost_usd=1.0)
    guard.set_pricing("gpt-4.1", 0.0, 1000.0, max_output_tokens=40)
    openai_client.responses.create(model="gpt-4.1", input="hello")
    body = mock.requests[-1]["body"]
    assert body["max_output_tokens"] == 40
    assert "max_tokens" not in body


def test_strict_injection_on_anthropic_keeps_the_required_max_tokens(mock, anthropic_client):
    guard = priced_guard(budget_mode="strict", max_cost_usd=1.0)
    message(anthropic_client)  # max_tokens=64 is part of every Anthropic request
    assert mock.requests[-1]["body"]["max_tokens"] == 64
    assert guard.stats.total_cost_usd == pytest.approx(0.005)


def test_strict_worst_case_is_min_of_max_output_and_context_left(monkeypatch, mock, openai_client):
    _strict(max_out=4096, context=1030, max_cost_usd=1.0)
    monkeypatch.setattr(_Call, "prompt_tokens", lambda self: 1000)
    chat(openai_client)
    assert mock.requests[-1]["body"]["max_tokens"] == 30


def test_strict_unbounded_model_without_max_tokens_is_refused(mock, openai_client):
    guard = priced_guard(budget_mode="strict", max_cost_usd=1.0)
    guard.set_pricing("mystery-model", 0.0, 1000.0)  # price but no output limit
    with pytest.raises(parry.UnboundedOutput) as err:
        chat(openai_client, model="mystery-model")
    assert isinstance(err.value, BudgetExceeded)
    assert "mystery-model" in str(err.value)
    assert "max_tokens" in str(err.value) and "max_output_tokens" in str(err.value)
    assert "max_cost_usd" in str(err.value)
    assert mock.count("/chat/completions") == 0
    assert guard.stats.budget_rejections == 1


def test_strict_unbounded_model_with_max_tokens_is_admitted(mock, openai_client):
    guard = priced_guard(budget_mode="strict", max_cost_usd=1.0)
    guard.set_pricing("mystery-model", 0.0, 1000.0)
    chat(openai_client, model="mystery-model", max_tokens=20)
    assert mock.count("/chat/completions") == 1
    assert mock.requests[-1]["body"]["max_tokens"] == 20


def test_scope_mode_strict_applies_under_reserve_guard(mock, openai_client):
    guard = priced_guard()  # reserve guard, no guard-wide limit
    guard.set_pricing(OUT, 0.0, 1000.0, max_output_tokens=100)
    guard.set_budget("strict-t", 0.05, mode="strict")
    guard.set_budget("loose-t", 0.05)
    with guard.scope("strict-t"), pytest.raises(BudgetExceeded):
        chat(openai_client)
    assert mock.count("/chat/completions") == 0
    with guard.scope("loose-t"):
        chat(openai_client)  # reserve mode only checks the prompt
    assert mock.count("/chat/completions") == 1
    assert guard.budget_remaining("loose-t") == pytest.approx(0.045)


# --- clamping ---------------------------------------------------------------


def test_clamp_lowers_max_tokens_to_what_budget_affords(mock, openai_client):
    guard = _strict(max_out=100, max_cost_usd=0.03, clamp_max_tokens=True)
    chat(openai_client)
    assert mock.requests[-1]["body"]["max_tokens"] == 30
    assert guard.stats.clamped_requests == 1
    assert guard._inflight == 0.0


def test_clamp_lowers_the_callers_own_max_tokens(mock, openai_client):
    guard = _strict(max_out=100, max_cost_usd=0.03, clamp_max_tokens=True)
    chat(openai_client, max_tokens=90)
    body = mock.requests[-1]["body"]
    assert body["max_tokens"] == 30
    assert "max_completion_tokens" not in body
    assert guard.stats.clamped_requests == 1


def test_clamp_reports_the_new_cap_to_observers(mock, openai_client):
    guard = _strict(max_out=100, max_cost_usd=0.03, clamp_max_tokens=True)
    events = []
    guard.add_observer(events.append)
    chat(openai_client)
    assert events[-1].clamped_max_tokens == 30


def test_clamp_off_by_default_refuses(mock, openai_client):
    guard = _strict(max_out=100, max_cost_usd=0.03)
    with pytest.raises(BudgetExceeded):
        chat(openai_client)
    assert mock.count("/chat/completions") == 0
    assert guard.stats.clamped_requests == 0


def test_clamp_refuses_below_minimum(mock, openai_client):
    guard = _strict(max_out=100, max_cost_usd=0.01, clamp_max_tokens=True)  # affords 10
    with pytest.raises(BudgetExceeded):
        chat(openai_client)
    assert mock.count("/chat/completions") == 0
    assert guard.stats.clamped_requests == 0
    assert guard.stats.budget_rejections == 1


def test_clamp_leaves_calls_that_fit_alone(mock, openai_client):
    guard = _strict(max_out=100, max_cost_usd=1.0, clamp_max_tokens=True)
    chat(openai_client)
    assert mock.requests[-1]["body"]["max_tokens"] == 100
    assert guard.stats.clamped_requests == 0


# --- unread responses -------------------------------------------------------


def test_account_unread_charges_hold_worst_case_without_max_tokens(openai_client):
    guard = priced_guard(cache=False, max_cost_usd=10.0)
    guard.budget_default_output_tokens = 10
    kwargs = {"model": OUT, "messages": [{"role": "user", "content": "q"}]}
    with openai_client.chat.completions.with_streaming_response.create(**kwargs) as r:
        r.read()
    assert guard.stats.total_cost_usd == pytest.approx(0.01)
    assert guard._inflight == 0.0


def test_account_unread_charges_strict_worst_case(openai_client):
    guard = _strict(max_out=40, max_cost_usd=10.0, cache=False)
    kwargs = {"model": OUT, "messages": [{"role": "user", "content": "q"}]}
    with openai_client.chat.completions.with_streaming_response.create(**kwargs) as r:
        r.read()
    assert guard.stats.total_cost_usd == pytest.approx(0.04)


# --- hold renewal and late settles ------------------------------------------


class _FakeState:
    features = frozenset()

    def __init__(self, hold_ttl: float | None) -> None:
        self.hold_ttl = hold_ttl
        self.resized: list[tuple[str, float]] = []

    def resize(self, hold_id: str, amount: float) -> None:
        self.resized.append((hold_id, amount))


def test_hold_renew_throttled_to_a_third_of_ttl():
    state = _FakeState(1.5)  # a third of the TTL (0.5s) is below the renew interval
    hold = _Hold(state, "h1", ("s",), 0.5)
    hold.renew(0.0)
    hold.renew(0.3)
    assert state.resized == [("h1", 0.5)]
    hold.renew(0.6)
    assert len(state.resized) == 2


def test_hold_renew_is_at_most_a_second_apart_with_the_default_ttl():
    """A run's TTL is touched by each resize, so a long hold TTL (300s) must not
    stretch the gap between renewals to 100s."""
    state = _FakeState(300.0)
    hold = _Hold(state, "h1", ("s",), 0.5)
    hold.renew(0.0)
    hold.renew(0.5)
    assert len(state.resized) == 1
    hold.renew(1.1)
    hold.renew(2.2)
    assert len(state.resized) == 3


@pytest.mark.parametrize(
    ("base_url", "param"),
    [
        ("https://api.openai.com/v1/", "max_completion_tokens"),
        ("https://x.openai.azure.com/openai/v1/", "max_completion_tokens"),
        ("https://x.cognitiveservices.azure.com/openai/v1/", "max_completion_tokens"),
        ("https://x.services.ai.azure.com/openai/v1/", "max_completion_tokens"),
        ("http://localhost:8000/v1/", "max_tokens"),
        ("https://api.groq.com/openai/v1/", "max_tokens"),
    ],
)
def test_output_param_by_host(base_url, param):
    call = SimpleNamespace(
        adapter=SimpleNamespace(max_tokens_param="max_completion_tokens"),
        resource=SimpleNamespace(_client=SimpleNamespace(base_url=base_url)),
    )
    assert _Call.output_param(call) == param


def test_hold_renew_does_nothing_without_a_ttl():
    state = _FakeState(None)
    hold = _Hold(state, "h1", ("s",), 0.5)
    hold.renew(0.0)
    hold.renew(1000.0)
    assert state.resized == []


def test_late_settle_bills_admission_window(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(_budget.time, "monotonic", lambda: clock[0])
    guard = parry.Parry(state=BudgetBook(), cache=False)
    guard.set_pricing(OUT, 0.0, 1000.0)
    guard.set_budget("t", 1.0, period=60)
    hold = guard._admit("t", OUT, 10, 100)
    assert hold is not None and "t" in hold.windows
    clock[0] += 120.0  # the window rolls while the call is in flight
    hold.settle({"t": 0.05})
    assert guard.budget_remaining("t") == pytest.approx(1.0)
    assert guard._state.held("t") == 0.0


def test_settle_in_the_same_window_still_charges(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(_budget.time, "monotonic", lambda: clock[0])
    guard = parry.Parry(state=BudgetBook(), cache=False)
    guard.set_pricing(OUT, 0.0, 1000.0)
    guard.set_budget("t", 1.0, period=60)
    hold = guard._admit("t", OUT, 10, 100)
    assert hold is not None
    clock[0] += 30.0
    hold.settle({"t": 0.05})
    assert guard.budget_remaining("t") == pytest.approx(0.95)


# --- request tier (priority costs more) --------------------------------------


def _priority_priced(guard: parry.Parry, multiplier: float = 2.0) -> None:
    guard._cost.set_pricing_full(OUT, 0.0, 1000.0, fast_multiplier=multiplier)


def test_strict_hold_is_priced_at_the_requests_tier():
    guard = _strict(max_out=50, max_cost_usd=1.0)
    _priority_priced(guard)
    standard = guard._admit(None, OUT, 10, None, strict_output=50, offer_strict=True)
    priority = guard._admit(None, OUT, 10, None, strict_output=50, offer_strict=True, tier="fast")
    assert standard is not None and priority is not None
    assert standard.amount == pytest.approx(0.05)
    assert priority.amount == pytest.approx(0.10)
    standard.release()
    priority.release()


def test_priority_call_is_refused_when_only_the_standard_price_fits(mock, openai_client):
    guard = _strict(max_out=50, max_cost_usd=0.06)
    _priority_priced(guard)
    with pytest.raises(BudgetExceeded):
        chat(openai_client, service_tier="priority")  # worst case 50 tokens x 2 = $0.10
    assert mock.count("/chat/completions") == 0
    chat(openai_client)  # the same call at the standard rate ($0.05) fits
    assert guard._inflight == 0.0


def test_clamp_uses_the_requests_tier(mock, openai_client):
    guard = _strict(max_out=100, max_cost_usd=0.05, clamp_max_tokens=True)
    _priority_priced(guard)
    chat(openai_client, service_tier="priority")
    assert mock.requests[-1]["body"]["max_tokens"] == 25  # $0.05 / ($0.002 per token)


def test_stream_estimate_is_priced_at_the_requests_tier():
    from types import SimpleNamespace

    guard = _strict(max_out=100, max_cost_usd=1.0)
    _priority_priced(guard, 3.0)
    seen: list[float] = []
    fake_guard = SimpleNamespace(
        enforce_stream_budget=True,
        _state=SimpleNamespace(shared=False),
        _cost=guard._cost,
        _stream_budget_guard=lambda scope, model, est, hold=None: seen.append(est),
    )
    call = SimpleNamespace(
        _probe_tick=0,
        hold=None,
        guard=fake_guard,
        model=OUT,
        tier="fast",
        scope=None,
        _probe_at=0.0,
        prompt_tokens=lambda: 0,
    )
    _Call.stream_probe(call, SimpleNamespace(output_tokens=7))
    assert seen == [pytest.approx(7 * 0.003)]  # $0.001 per output token, tripled for priority


# --- clamped answers are not cached ---------------------------------------------


def test_clamped_response_is_not_cached_under_the_unclamped_key(mock, openai_client):
    _strict(max_out=100, max_cost_usd=0.03, clamp_max_tokens=True)
    chat(openai_client, max_tokens=90)
    assert mock.requests[-1]["body"]["max_tokens"] == 30  # clamped to what the budget affords
    chat(openai_client, max_tokens=90)
    assert mock.count("/chat/completions") == 2  # the truncated answer was not served from cache


def test_unclamped_response_is_still_cached(mock, openai_client):
    _strict(max_out=100, max_cost_usd=1.0, clamp_max_tokens=True)
    chat(openai_client, max_tokens=90)
    chat(openai_client, max_tokens=90)
    assert mock.count("/chat/completions") == 1


# --- which parameter parry injects ------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://api.openai.com/v1/", "max_completion_tokens"),
        ("https://myres.openai.azure.com/openai/", "max_completion_tokens"),
        ("http://localhost:8000/v1/", "max_tokens"),
        ("https://api.groq.com/openai/v1/", "max_tokens"),
    ],
)
def test_output_param_follows_the_base_url(base_url, expected):
    from types import SimpleNamespace

    from parry._adapters import OPENAI_CHAT

    call = SimpleNamespace(
        adapter=OPENAI_CHAT, resource=SimpleNamespace(_client=SimpleNamespace(base_url=base_url))
    )
    assert _Call.output_param(call) == expected
