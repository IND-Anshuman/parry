"""Scoped + period budgets, mid-stream enforcement, and tool-spend accounting."""

from __future__ import annotations

import pytest
from conftest import answer_model, chat, priced_guard

import parry
from parry import BudgetExceeded, _budget

# A known, blunt price so costs in these tests are exact: input is free (so the
# pre-call budget check never trips on the prompt), output is $0.001/token and
# the mock returns 5 completion tokens, i.e. $0.005 per model call.
OUT_PER_CALL = 0.005
CLAUDE = "claude-sonnet-5-5"


def _priced(**kwargs) -> parry.Parry:
    g = parry.install(cache=False, **kwargs)  # cache off: every call is real spend
    g.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1000.0)
    return g


# --- BudgetBook unit: period reset -------------------------------------------


def test_period_seconds_parsing():
    assert _budget.period_seconds("minute") == 60.0
    assert _budget.period_seconds("hour") == 3600.0
    assert _budget.period_seconds(30) == 30.0
    assert _budget.period_seconds(None) is None
    for bad in ("week", 0, -5, True):
        with pytest.raises(ValueError):
            _budget.period_seconds(bad)


def test_period_resets_on_its_own(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(_budget.time, "monotonic", lambda: clock[0])
    book = _budget.BudgetBook()
    book.set("t", 1.0, _budget.period_seconds("minute"))
    book.charge("t", 0.8)
    assert book.available("t") == pytest.approx(0.2)
    clock[0] += 61  # past the window
    assert book.available("t") == pytest.approx(1.0)  # spend was zeroed
    book.charge("t", 0.3)
    assert book.available("t") == pytest.approx(0.7)


def test_unregistered_scope_is_unlimited():
    book = _budget.BudgetBook()
    assert book.available("nobody") is None
    book.charge("nobody", 5.0)  # no-op, not an error
    assert book.available("nobody") is None


# --- scoped budgets ----------------------------------------------------------


def test_scope_budget_blocks_after_limit(openai_client):
    guard = _priced()
    guard.set_budget("tenant-a", 2.5 * OUT_PER_CALL)  # 3 calls cross it, the 4th is refused
    with guard.scope("tenant-a"):
        for _ in range(3):
            chat(openai_client)
        with pytest.raises(BudgetExceeded):
            chat(openai_client)


def test_scopes_are_independent(openai_client):
    guard = _priced()
    guard.set_budget("a", 2.5 * OUT_PER_CALL)
    guard.set_budget("b", 1.0)
    with guard.scope("a"):
        for _ in range(3):
            chat(openai_client)
        with pytest.raises(BudgetExceeded):
            chat(openai_client)
    with guard.scope("b"):  # b is untouched by a's overspend
        chat(openai_client)
    assert guard.budget_remaining("b") == pytest.approx(1.0 - OUT_PER_CALL)


def test_unscoped_calls_ignore_scope_budgets(openai_client):
    guard = _priced()
    guard.set_budget("a", 0.0)  # zero budget, but only for scope "a"
    chat(openai_client)  # no active scope -> not subject to "a"
    assert guard.stats.total_cost_usd == pytest.approx(OUT_PER_CALL)


def test_remove_budget(openai_client):
    guard = _priced()
    guard.set_budget("a", 0.0)
    assert guard.remove_budget("a") is True
    assert guard.remove_budget("a") is False
    with guard.scope("a"):
        chat(openai_client)  # budget gone -> allowed


# --- mid-stream enforcement --------------------------------------------------


def _runaway(mock) -> None:
    mock.state.reply = " ".join(["word"] * 40)  # long enough to cross mid-stream


def test_mid_stream_budget_aborts(mock, openai_client):
    guard = parry.install(cache=False, max_cost_usd=0.5)
    guard.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1_000_000.0)
    _runaway(mock)
    with pytest.raises(BudgetExceeded):
        for _ in chat(openai_client, stream=True):
            pass
    assert guard.stats.budget_rejections == 1


def test_mid_stream_abort_closes_the_connection(mock, openai_client):
    # Raising is not enough: the HTTP response must be closed so the provider
    # stops generating (and billing) output nobody will read.
    guard = parry.install(cache=False, max_cost_usd=0.5)
    guard.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1_000_000.0)
    _runaway(mock)
    stream = chat(openai_client, stream=True)
    with pytest.raises(BudgetExceeded) as excinfo:
        for _ in stream:
            pass
    assert excinfo.value is not None  # traceback still held, so GC can't close it for us
    assert stream.response.is_closed


async def test_mid_stream_abort_closes_the_connection_async(mock, async_openai_client):
    guard = parry.install(cache=False, max_cost_usd=0.5)
    guard.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1_000_000.0)
    _runaway(mock)
    stream = await async_openai_client.chat.completions.create(
        model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    with pytest.raises(BudgetExceeded) as excinfo:
        async for _ in stream:
            pass
    assert excinfo.value is not None
    assert stream.response.is_closed


def test_mid_stream_enforcement_can_be_disabled(mock, openai_client):
    guard = parry.install(cache=False, max_cost_usd=0.5)
    guard.enforce_stream_budget = False
    guard.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1_000_000.0)
    _runaway(mock)
    chunks = list(chat(openai_client, stream=True))  # runs to completion, no raise
    assert chunks


def test_scoped_mid_stream_enforcement(mock, openai_client):
    guard = parry.install(cache=False)
    guard.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1_000_000.0)
    guard.set_budget("t", 0.5)
    _runaway(mock)
    with guard.scope("t"), pytest.raises(BudgetExceeded):
        for _ in chat(openai_client, stream=True):
            pass


# --- tool spend --------------------------------------------------------------


def test_record_tool_charges_global_budget(openai_client):
    guard = parry.install(max_cost_usd=0.10)
    guard.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=0.0)
    guard.record_tool(0.09)
    assert guard.stats.tool_cost_usd == pytest.approx(0.09)
    with pytest.raises(BudgetExceeded):  # 0.09 + 0.05 > 0.10
        guard.record_tool(0.05)


def test_reserve_then_settle():
    guard = parry.install()
    guard.set_budget("t", 1.0)
    with guard.scope("t"):
        r = guard.reserve_tool(0.4)
        assert guard.budget_remaining("t") == pytest.approx(0.6)  # reserved, not spent
        r.settle(0.3)
        assert guard.budget_remaining("t") == pytest.approx(0.7)  # actual charge
        r.settle(99)  # already settled -> no-op
    assert guard.stats.tool_cost_usd == pytest.approx(0.3)


def test_reserve_release_does_not_charge():
    guard = parry.install()
    guard.set_budget("t", 1.0)
    guard.reserve_tool(0.4, scope="t").release()
    assert guard.budget_remaining("t") == pytest.approx(1.0)
    assert guard.stats.tool_cost_usd == 0.0


def test_reservation_context_manager():
    guard = parry.install()
    guard.set_budget("t", 1.0)
    with guard.reserve_tool(0.2, scope="t"):
        pass  # clean exit settles at the reserved amount
    assert guard.stats.tool_cost_usd == pytest.approx(0.2)
    with pytest.raises(RuntimeError), guard.reserve_tool(0.2, scope="t"):
        raise RuntimeError("boom")  # exception releases, no charge
    assert guard.stats.tool_cost_usd == pytest.approx(0.2)


def test_tool_reservation_that_overflows_is_refused():
    guard = parry.install()
    guard.set_budget("t", 1.0)
    with pytest.raises(BudgetExceeded):
        guard.reserve_tool(2.0, scope="t")
    with pytest.raises(ValueError):
        guard.record_tool(-1.0)


def test_reset_stats_clears_tool_and_scope_spend(openai_client):
    guard = _priced()
    guard.set_budget("t", 1.0)
    with guard.scope("t"):
        chat(openai_client)
    guard.record_tool(0.1, scope="t")
    assert guard.stats.tool_cost_usd == pytest.approx(0.1)
    guard.reset_stats()
    assert guard.stats.tool_cost_usd == 0.0
    assert guard.budget_remaining("t") == pytest.approx(1.0)


# --- in-flight holds (concurrent calls can't share one headroom) --------------


def _race(openai_client, n: int, *, scope: str | None = None, guard=None) -> tuple[int, int]:
    """Fire ``n`` identical-cost calls at once; return (succeeded, refused)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(i: int) -> bool:
        try:
            if scope is not None:
                with guard.scope(scope):
                    chat(openai_client, content=f"q{i}", max_tokens=5)
            else:
                chat(openai_client, content=f"q{i}", max_tokens=5)
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(one, range(n)))
    return results.count(True), results.count(False)


def test_concurrent_calls_cannot_overshoot_global_budget(mock, openai_client):
    # Each call can cost at most 5 output tokens = $0.005, so $0.02 fits four.
    # Without holds, all ten pass the pre-flight check before any is billed.
    guard = _priced(max_cost_usd=0.02)
    mock.state.delay = 0.3
    ok, refused = _race(openai_client, 10)
    assert (ok, refused) == (4, 6)
    assert guard.total_cost_usd <= 0.02 + 1e-9
    assert guard._inflight == 0.0


def test_concurrent_calls_cannot_overshoot_scope_budget(mock, openai_client):
    guard = _priced()
    guard.set_budget("t", 0.01)
    mock.state.delay = 0.3
    ok, refused = _race(openai_client, 6, scope="t", guard=guard)
    assert (ok, refused) == (2, 4)
    assert guard.budget_remaining("t") == pytest.approx(0.0)


def test_concurrent_calls_without_max_tokens_cannot_overshoot(mock, openai_client):
    # No max_tokens: each call holds budget_default_output_tokens of output
    # instead of nothing, so concurrent calls can't all pass on the same dollars.
    from concurrent.futures import ThreadPoolExecutor

    guard = _priced(max_cost_usd=0.02)
    guard.budget_default_output_tokens = 5  # same worst case as max_tokens=5
    mock.state.delay = 0.3

    def one(i: int) -> bool:
        try:
            chat(openai_client, content=f"q{i}")  # no max_tokens
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(one, range(10)))
    assert (results.count(True), results.count(False)) == (4, 6)
    assert guard.total_cost_usd <= 0.02 + 1e-9
    assert guard._inflight == 0.0


def test_default_output_reserve_is_on_by_default():
    g = parry.Parry()
    assert g.budget_reserve_output is True
    assert g.budget_default_output_tokens > 0


def test_sequential_call_with_large_max_tokens_is_still_admitted(openai_client):
    # The hold is the worst case, but admission only needs the prompt to fit,
    # so a lone call with a generous max_tokens behaves exactly as before.
    guard = _priced(max_cost_usd=0.006)
    chat(openai_client, max_tokens=4096)  # worst case $4.10, actual $0.005
    assert guard.total_cost_usd == pytest.approx(OUT_PER_CALL)
    assert guard._inflight == 0.0


def test_open_stream_holds_budget_until_it_finishes(openai_client):
    guard = _priced(max_cost_usd=0.1)
    stream = chat(openai_client, stream=True, max_tokens=100)  # holds $0.10
    with pytest.raises(BudgetExceeded):
        chat(openai_client, content="other", max_tokens=5)
    for _ in stream:
        pass
    assert guard._inflight == 0.0
    chat(openai_client, content="other", max_tokens=5)  # headroom is back


def test_abandoned_stream_releases_its_hold(openai_client):
    import gc

    guard = _priced(max_cost_usd=0.1)
    stream = chat(openai_client, stream=True, max_tokens=100)
    assert guard._inflight == pytest.approx(0.1)
    del stream
    gc.collect()
    assert guard._inflight == 0.0


def test_failed_call_releases_its_hold(mock, openai_client):
    import openai

    guard = _priced(max_cost_usd=0.1)
    guard.set_budget("t", 0.1)
    mock.state.failures.append(400)
    with guard.scope("t"), pytest.raises(openai.BadRequestError):
        chat(openai_client, max_tokens=50)
    assert guard._inflight == 0.0
    assert guard.budget_remaining("t") == pytest.approx(0.1)


def test_tool_reservation_counts_against_global_budget(openai_client):
    guard = _priced(max_cost_usd=0.01)
    held = guard.reserve_tool(0.01)  # the whole budget, held by a tool in flight
    with pytest.raises(BudgetExceeded):
        chat(openai_client, max_tokens=5)
    held.release()
    assert guard._inflight == 0.0
    chat(openai_client, max_tokens=5)  # headroom is back once the tool releases


def test_openai_parse_counts_toward_the_budget(openai_client, mock):
    answer = answer_model()
    if not hasattr(openai_client.chat.completions, "parse"):
        pytest.skip("this openai version has no chat.completions.parse")
    mock.state.reply = '{"answer": "42"}'
    guard = priced_guard(cache=True, max_cost_usd=OUT_PER_CALL)
    kwargs = {"model": "gpt-4o", "messages": [{"role": "user", "content": "q"}]}
    r = openai_client.chat.completions.parse(response_format=answer, **kwargs)
    assert r.choices[0].message.parsed.answer == "42"
    assert guard.stats.total_cost_usd == pytest.approx(OUT_PER_CALL)
    with pytest.raises(BudgetExceeded):
        openai_client.chat.completions.parse(response_format=answer, **kwargs)
    assert mock.count("/chat/completions") == 1  # refused before sending


def test_anthropic_parse_counts_toward_the_budget(anthropic_client, mock):
    answer = answer_model()
    if not hasattr(anthropic_client.messages, "parse"):
        pytest.skip("this anthropic version has no messages.parse")
    mock.state.reply = '{"answer": "42"}'
    guard = priced_guard(cache=False, max_cost_usd=OUT_PER_CALL)
    kwargs = {"model": CLAUDE, "max_tokens": 64, "messages": [{"role": "user", "content": "q"}]}
    anthropic_client.messages.parse(output_format=answer, **kwargs)
    assert guard.stats.total_cost_usd == pytest.approx(OUT_PER_CALL)
    with pytest.raises(BudgetExceeded):
        anthropic_client.messages.parse(output_format=answer, **kwargs)
    assert mock.count("/v1/messages") == 1


def test_with_streaming_response_is_charged_at_the_worst_case(openai_client, mock):
    guard = priced_guard(cache=False, max_cost_usd=0.1)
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


def test_heartbeat_failure_never_raises():
    def boom(*_):
        raise ConnectionError("down")

    hb = _budget._Heartbeat(write=boom, read=boom, prune=boom)
    hb.maybe_beat(1000.0)  # no exception


@pytest.mark.parametrize("failing", ["read", "prune"])
def test_heartbeat_read_or_prune_failure_never_raises(failing):
    def boom(*_):
        raise ConnectionError("down")

    stale = {"old": {"parry": "1.0.0", "protocol": 1, "seen": 0.0}}
    hb = _budget._Heartbeat(
        write=lambda *_: None,
        read=boom if failing == "read" else (lambda: stale),
        prune=boom if failing == "prune" else (lambda ids: None),
    )
    hb.maybe_beat(10000.0)  # no exception
