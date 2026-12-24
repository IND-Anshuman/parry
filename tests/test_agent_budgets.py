"""Paid tools, spend per agent, runs that expire, and strict budgets after a crash."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import time
import uuid

import pytest
from conftest import chat, priced_guard

import parry
from parry import _patch
from parry._backends import RedisState, SQLiteState
from parry._budget import StrictTerms
from parry._runs import split_scope

# --- paid tools ------------------------------------------------------------------


def test_tool_decorator_bills_and_refuses():
    g = parry.Parry(max_cost_usd=0.05)
    ran = []

    @g.tool(cost=0.02)
    def search(q: str) -> str:
        """Search."""
        ran.append(q)
        return q

    assert (search("a"), search("b")) == ("a", "b")
    with pytest.raises(parry.BudgetExceeded):
        search("c")
    assert ran == ["a", "b"]
    assert g.stats.tool_cost_usd == pytest.approx(0.04)
    assert search.__doc__ == "Search."


def test_tool_denial_is_readable_by_the_agent():
    g = parry.Parry()
    g.set_budget("acme", 0.05)

    @g.tool(cost=lambda n: n / 100, on_denied="return")
    def scrape(n: int) -> str:
        return "ok"

    with g.scope("acme"):
        assert scrape(4) == "ok"
        out = json.loads(scrape(4))
    assert out["error"] == "budget_exceeded"
    assert out["retry_allowed"] is False
    assert out["remaining_usd"] == pytest.approx(0.01)
    assert out["estimated_cost_usd"] == pytest.approx(0.04)


def test_tool_actual_cost_and_errors():
    g = parry.Parry(max_cost_usd=1.0)

    @g.tool(cost=0.5, actual=lambda r: r["cost"])
    def paid():
        return {"cost": 0.1}

    @g.tool(cost=0.2)
    def breaks():
        raise RuntimeError("the API may have billed this")

    @g.tool(cost=0.2, on_error="release")
    def free_failure():
        raise RuntimeError("never sent")

    paid()
    assert g.stats.tool_cost_usd == pytest.approx(0.1)
    with pytest.raises(RuntimeError):
        breaks()
    assert g.stats.tool_cost_usd == pytest.approx(0.3)
    with pytest.raises(RuntimeError):
        free_failure()
    assert g.stats.tool_cost_usd == pytest.approx(0.3)
    assert g._inflight == 0


def test_async_tools_share_the_budget_while_running():
    g = parry.Parry(max_cost_usd=0.05)

    @g.tool(cost=0.02, on_denied="return")
    async def slow():
        await asyncio.sleep(0.01)
        return "ran"

    async def main():
        return await asyncio.gather(*(slow() for _ in range(5)))

    assert asyncio.run(main()).count("ran") == 2


def test_bad_tool_arguments():
    g = parry.Parry()
    for kw in ({"cost": -1}, {"cost": 1, "on_denied": "x"}, {"cost": 1, "on_error": "x"}):
        with pytest.raises(ValueError, match="cost|on_denied|on_error"):
            g.tool(**kw)

    def gen():
        yield 1

    with pytest.raises(TypeError):
        g.tool(cost=1)(gen)


# --- agents ----------------------------------------------------------------------


def test_spend_per_agent_and_a_cap(mock, openai_client):
    g = priced_guard(cache=False)  # one call costs $0.005
    g.set_budget("acme", 1.0)
    with g.scope("acme"), g.run(0.1) as run:
        with run.agent("writer"):
            chat(openai_client)
        with run.agent("researcher", max_usd=0.01):
            chat(openai_client)
            chat(openai_client)
            with pytest.raises(parry.BudgetExceeded, match="agent:researcher") as err:
                chat(openai_client)
            assert err.value.scope == f"{run.scope}:agent:researcher"
        with run.agent("researcher"), pytest.raises(parry.BudgetExceeded):
            chat(openai_client)  # the cap stays
        chat(openai_client)
        assert run.by_agent() == pytest.approx({"writer": 0.005, "researcher": 0.01})
        assert run.spent == pytest.approx(0.02)
    assert g._state.spent("acme") == pytest.approx(0.02)


def test_split_scope():
    assert split_scope("run:ab:agent:The: Boss") == ("ab", "The: Boss")
    assert split_scope("run:ab") == ("ab", None)
    assert split_scope("acme") == (None, None)


def test_a_strict_run(mock, openai_client):
    g = priced_guard(cache=False)
    with g.run(0.02, mode="strict"):
        chat(openai_client, max_tokens=10)
        chat(openai_client, max_tokens=10)
        with pytest.raises(parry.BudgetExceeded):
            chat(openai_client, max_tokens=15)
    with pytest.raises(ValueError, match="joined"):
        g.run(join="x", mode="strict")


def test_an_expired_run_refuses_instead_of_going_unchecked(mock, openai_client):
    g = priced_guard(cache=False)
    g.set_budget("acme", 1.0)
    with g.scope("acme"), g.run(1.0, ttl=0.05):
        chat(openai_client)
        time.sleep(0.1)
        with pytest.raises(parry.RunLimitExceeded, match="expired") as err:
            chat(openai_client)
    assert err.value.reason == "expired"
    assert mock.count() == 1


def test_usage_recorded_by_hand_reaches_the_active_scope():
    g = priced_guard()
    g.set_budget("acme", 0.01)
    with g.scope("acme"), g.run(1.0) as run:
        g.record_usage("openai", "gpt-4o", 0, 10)
        assert run.spent == pytest.approx(0.01)
        with pytest.raises(parry.BudgetExceeded):
            g.check_budget("gpt-4o", 1)
    assert g._state.spent("acme") == pytest.approx(0.01)


def test_entering_a_guard_does_not_search_for_absent_sdks_again(monkeypatch):
    with parry.Parry():
        pass
    searched = []
    real = _patch.importlib.import_module

    def spy(name):
        searched.append(name)
        return real(name)

    monkeypatch.setattr(_patch.importlib, "import_module", spy)
    with parry.Parry():
        pass
    assert not [m for m in searched if m not in sys.modules]
    monkeypatch.setitem(_patch.__dict__, "_missing", {"openai.resources.chat.completions"})
    parry.install()  # an SDK installed meanwhile is found
    assert "openai.resources.chat.completions" not in _patch._missing


# --- a worker that dies mid-call -----------------------------------------------------


REDIS_URL = os.environ.get("REDIS_URL")


@pytest.fixture(params=["sqlite", "redis"])
def store(request, tmp_path):
    states = []
    prefix = f"{{test-{uuid.uuid4().hex}}}:"
    if request.param == "redis" and not REDIS_URL:
        pytest.skip("set REDIS_URL to run against Redis")

    def open_state(ttl=0.05):
        if request.param == "redis":
            state = RedisState.from_url(REDIS_URL, prefix=prefix, hold_ttl=ttl)
        else:
            state = SQLiteState(tmp_path / "s.db", hold_ttl=ttl)
        states.append(state)
        return state

    yield open_state
    for s in states:
        s.close()


TERMS = StrictTerms(0.6, 0.6)


def test_strict_never_gives_back_a_dead_workers_hold(store):
    dead, other = store(), store()
    dead.configure("acme", 1.0, None, mode="strict")
    adm = dead.admit(["acme"], 0.0, hold=0.0, strict=TERMS)
    assert adm.hold_id
    time.sleep(0.1)  # its lease runs out: the provider may still have billed it
    assert other.status("acme")[2] == pytest.approx(0.6)
    assert other.admit(["acme"], 0.0, strict=TERMS).rejection is not None
    # The usage arrives after all: the same liability is corrected, not added to.
    dead.settle({"acme": 0.1}, release=adm.hold_id)
    assert other.status("acme")[1:] == pytest.approx((0.1, 0.0))
    assert other.admit(["acme"], 0.0, strict=TERMS).rejection is None


def test_reserve_mode_still_frees_an_expired_hold(store):
    s = store()
    s.configure("acme", 1.0, None)
    s.admit(["acme"], 0.0, hold=0.6)
    time.sleep(0.1)
    assert s.status("acme")[2] == 0


def test_the_sqlite_purge_keeps_strict_holds(tmp_path):
    s = SQLiteState(tmp_path / "s.db", hold_ttl=0.05)
    s.configure("strict", 1.0, None, mode="strict")
    s.configure("loose", 1.0, None)
    s.admit(["strict"], 0.0, strict=TERMS)
    s.admit(["loose"], 0.0, hold=0.5)
    time.sleep(0.1)
    for _ in range(256):
        s.admit(["loose"], 0.0)
    rows = sqlite3.connect(tmp_path / "s.db").execute("SELECT scope FROM parry_holds").fetchall()
    s.close()
    assert rows == [("strict",)]


def test_a_new_period_or_a_reset_clears_dead_holds(store):
    s = store()
    s.configure("day", 1.0, 0.3, mode="strict")
    s.configure("total", 1.0, None, mode="strict")
    s.admit(["total"], 0.0, strict=TERMS)
    s.admit(["day"], 0.0, strict=TERMS)
    time.sleep(0.4)
    assert s.status("day")[2] == 0
    assert s.status("total")[2] == pytest.approx(0.6)
    s.reset()
    assert s.status("total")[2] == 0
