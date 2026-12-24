"""The loop breaker: ``guard.set_circuit`` stops identical-call loops and runs
of provider errors with ``parry.LoopDetected``."""

from __future__ import annotations

import types

import pytest
from conftest import chat, priced_guard

import parry
from parry import BudgetExceeded, LoopDetected, _circuit

openai = pytest.importorskip("openai")

CALL_COST = 0.005  # one mock call under priced_guard


class Clock:
    """A hand-driven stand-in for ``time.monotonic`` inside ``_circuit``."""

    def __init__(self, monkeypatch) -> None:
        self.now = 1000.0
        monkeypatch.setattr(_circuit, "time", types.SimpleNamespace(monotonic=lambda: self.now))

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _guard(**kwargs) -> parry.Parry:
    kwargs.setdefault("cache", False)
    kwargs.setdefault("retry", False)
    return parry.install(**kwargs)


def test_no_circuit_by_default(mock, openai_client):
    guard = _guard()
    for _ in range(20):
        chat(openai_client)
    assert mock.count() == 20
    assert guard.stats.loops_detected == 0


def test_identical_calls_trip_after_limit(mock, openai_client):
    guard = _guard().set_circuit(max_identical_calls=3)
    for _ in range(3):
        chat(openai_client)
    with pytest.raises(LoopDetected) as info:
        chat(openai_client)
    assert info.value.reason == "identical_calls"
    assert info.value.limit == 3
    assert info.value.count == 4
    assert info.value.scope is None
    assert mock.count() == 3  # the fourth never left the process
    assert guard.stats.loops_detected == 1


def test_identical_window_slides(monkeypatch, mock, openai_client):
    clock = Clock(monkeypatch)
    _guard().set_circuit(max_identical_calls=2, window=100.0)
    chat(openai_client)
    clock.advance(60)
    chat(openai_client)
    clock.advance(30)  # t=90: both calls are still inside the window
    with pytest.raises(LoopDetected):
        chat(openai_client)
    clock.advance(20)  # t=110: the first call has left the window, the second has not
    chat(openai_client)
    with pytest.raises(LoopDetected):
        chat(openai_client)
    clock.advance(200)  # everything has expired
    chat(openai_client)
    chat(openai_client)
    assert mock.count() == 5


def test_different_payloads_do_not_trip(mock, openai_client):
    _guard().set_circuit(max_identical_calls=2)
    for i in range(10):
        chat(openai_client, f"question {i}")
    assert mock.count() == 10


def test_cache_hits_count_toward_identical_calls(mock, openai_client):
    guard = _guard(cache=True).set_circuit(max_identical_calls=3)
    for _ in range(3):
        chat(openai_client)  # one miss, then two hits
    assert mock.count() == 1
    assert guard.stats.cache_hits == 2
    with pytest.raises(LoopDetected):
        chat(openai_client)
    assert mock.count() == 1


def test_consecutive_errors_trip_and_cooldown_half_opens(monkeypatch, mock, openai_client):
    clock = Clock(monkeypatch)
    guard = _guard().set_circuit(max_consecutive_errors=2, cooldown=60.0)
    mock.state.failures.extend([400, 400])
    for i in range(2):
        with pytest.raises(openai.BadRequestError):
            chat(openai_client, f"q{i}")
    with pytest.raises(LoopDetected) as info:
        chat(openai_client, "q2")
    assert info.value.reason == "consecutive_errors"
    assert (info.value.count, info.value.limit) == (2, 2)
    assert mock.count() == 2  # the open circuit sent nothing
    clock.advance(30)
    with pytest.raises(LoopDetected):
        chat(openai_client, "q3")
    assert guard.stats.loops_detected == 2

    # Half-open: after the cooldown one call is let through. A failing probe
    # reopens the circuit.
    clock.advance(31)
    mock.state.failures.append(400)
    with pytest.raises(openai.BadRequestError):
        chat(openai_client, "probe-1")
    with pytest.raises(LoopDetected):
        chat(openai_client, "q4")

    # A probe that succeeds closes it.
    clock.advance(61)
    chat(openai_client, "probe-2")
    chat(openai_client, "q5")
    chat(openai_client, "q6")
    assert mock.count() == 6  # q0, q1, probe-1, probe-2, q5, q6


def test_half_open_lets_only_one_probe_through(monkeypatch, mock, openai_client):
    clock = Clock(monkeypatch)
    guard = _guard().set_circuit(max_consecutive_errors=1, cooldown=10.0)
    mock.state.failures.append(400)
    with pytest.raises(openai.BadRequestError):
        chat(openai_client, "a")
    clock.advance(11)
    # Take the probe slot without reporting back, as a call still in flight would.
    guard._circuits.before(None, None)
    with pytest.raises(LoopDetected):
        chat(openai_client, "b")


def test_success_resets_error_count(mock, openai_client):
    _guard().set_circuit(max_consecutive_errors=2)
    for _ in range(3):
        mock.state.failures.append(400)
        with pytest.raises(openai.BadRequestError):
            chat(openai_client, "bad")
        chat(openai_client, "good")  # a response ends the streak, so it never reaches 2
    assert mock.count() == 6


def test_per_scope_rule_overrides_default(mock, openai_client):
    guard = _guard()
    guard.set_circuit(max_identical_calls=2)
    guard.set_circuit("a", max_identical_calls=5)
    with guard.scope("a"):
        for _ in range(5):
            chat(openai_client)
        with pytest.raises(LoopDetected) as info:
            chat(openai_client)
    assert (info.value.scope, info.value.limit) == ("a", 5)
    with guard.scope("b"):  # no rule of its own: the default applies, counted separately
        chat(openai_client)
        chat(openai_client)
        with pytest.raises(LoopDetected) as info:
            chat(openai_client)
    assert (info.value.scope, info.value.limit) == ("b", 2)
    # A scope rule replaces the default entirely: "c" checks errors only.
    guard.set_circuit("c", max_consecutive_errors=3)
    with guard.scope("c"):
        for _ in range(4):
            chat(openai_client)


def test_loop_detected_is_parry_error_not_budget_exceeded(openai_client):
    assert issubclass(LoopDetected, parry.ParryError)
    assert not issubclass(LoopDetected, BudgetExceeded)
    assert "LoopDetected" in parry.__all__
    _guard().set_circuit(max_identical_calls=1)
    chat(openai_client)
    try:
        chat(openai_client)
    except BudgetExceeded:  # pragma: no cover - would be the bug
        pytest.fail("a loop is not a budget error")
    except parry.ParryError as exc:
        assert isinstance(exc, LoopDetected)
        assert "same request" in str(exc)
    else:  # pragma: no cover
        pytest.fail("expected LoopDetected")


def test_reset_circuit(mock, openai_client):
    guard = _guard().set_circuit(max_identical_calls=2)
    guard.set_circuit("a", max_identical_calls=2)
    chat(openai_client)
    chat(openai_client)
    with guard.scope("a"):
        chat(openai_client)
        chat(openai_client)
    with pytest.raises(LoopDetected):
        chat(openai_client)
    guard.reset_circuit("a")  # only scope "a"
    with guard.scope("a"):
        chat(openai_client)
    with pytest.raises(LoopDetected):
        chat(openai_client)
    guard.reset_circuit()  # everything
    chat(openai_client)
    chat(openai_client)
    with pytest.raises(LoopDetected):
        chat(openai_client)
    assert guard.remove_circuit() is True
    assert guard.remove_circuit() is False
    chat(openai_client)  # the "a" rule is still there, the default is gone


def test_reset_closes_an_open_error_circuit(mock, openai_client):
    guard = _guard().set_circuit(max_consecutive_errors=1)
    mock.state.failures.append(400)
    with pytest.raises(openai.BadRequestError):
        chat(openai_client)
    with pytest.raises(LoopDetected):
        chat(openai_client)
    guard.reset_circuit()
    chat(openai_client)


def test_budget_rejections_are_not_errors(mock, openai_client):
    guard = priced_guard(cache=False, retry=False, max_cost_usd=CALL_COST / 2)
    guard.set_circuit(max_consecutive_errors=1)
    chat(openai_client)  # the call that crosses the line is allowed
    for i in range(3):
        with pytest.raises(BudgetExceeded):
            chat(openai_client, f"again {i}")
    assert guard.stats.loops_detected == 0
    assert mock.count() == 1


def test_set_circuit_validates_limits():
    guard = parry.Parry()
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            guard.set_circuit(max_identical_calls=bad)
        with pytest.raises(ValueError):
            guard.set_circuit(max_consecutive_errors=bad)
    with pytest.raises(ValueError):
        guard.set_circuit(window=0)
    with pytest.raises(ValueError):
        guard.set_circuit(cooldown=-1)
    assert guard.set_circuit(max_identical_calls=1) is guard


def test_identity_is_tracked_per_scope_and_bounded():
    circuits = _circuit.Circuits()
    circuits.set_rule(None, _circuit.CircuitRule(1, None, 300.0, 60.0))
    for i in range(_circuit.MAX_KEYS + 50):
        circuits.before(None, f"k{i}")
    assert len(circuits._state[None].seen) == _circuit.MAX_KEYS
    circuits.before(None, "k0")  # evicted long ago, so it is new again


async def test_async_identical_calls_trip(mock, async_openai_client):
    guard = _guard().set_circuit(max_identical_calls=2)
    for _ in range(2):
        await async_openai_client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
        )
    with pytest.raises(LoopDetected):
        await async_openai_client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
        )
    assert mock.count() == 2
    assert guard.stats.loops_detected == 1
