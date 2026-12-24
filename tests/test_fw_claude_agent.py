"""The SDK's own process is replaced by a scripted stream of its message types."""

from __future__ import annotations

import pytest

sdk = pytest.importorskip("claude_agent_sdk")

import parry  # noqa: E402
from parry._budget import GLOBAL  # noqa: E402
from parry.integrations import claude_agent  # noqa: E402

pytestmark = pytest.mark.asyncio


def result(total, session="s1"):
    return sdk.ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id=session,
        total_cost_usd=total,
    )


@pytest.fixture
def claude(monkeypatch):
    """``claude(*messages)`` scripts the next calls; returns the options they got."""
    seen = []
    script = []

    async def fake(*, prompt, options=None, transport=None):
        seen.append(options)
        for m in script:
            if isinstance(m, BaseException):
                raise m
            yield m

    monkeypatch.setattr(sdk, "query", fake)
    claude_agent._totals.clear()

    def play(*messages):
        script[:] = messages
        return seen

    return play


async def drain(*a, **kw):
    return [m async for m in claude_agent.query(*a, **kw)]


async def test_calls_add_up_and_the_last_one_gets_what_is_left(claude):
    g = parry.Parry()
    g.set_budget("acme", 1.0)
    seen = claude(result(0.4))
    await drain("a", budget=0.5, guard=g, scope="acme")
    await drain("b", budget=0.5, guard=g, scope="acme")
    await drain("c", budget=0.5, guard=g, scope="acme")
    assert [o.max_budget_usd for o in seen] == pytest.approx([0.5, 0.5, 0.2])
    assert g._state.spent("acme") == pytest.approx(1.2)  # what was reported, above the cap
    with pytest.raises(parry.BudgetExceeded):
        await drain("d", budget=0.5, guard=g, scope="acme")
    assert len(seen) == 3


async def test_the_budget_is_held_while_the_call_runs(claude):
    g = parry.Parry()
    g.set_budget("acme", 1.0)
    claude(result(0.1))
    async for _ in claude_agent.query("a", budget=0.8, guard=g, scope="acme"):
        assert g.budget_remaining("acme") == pytest.approx(0.2)
    assert g.budget_remaining("acme") == pytest.approx(0.9)


async def test_several_results_are_one_running_total(claude):
    g = parry.Parry(max_cost_usd=5)
    claude(result(0.1), result(0.3))
    await drain("a", budget=1.0, guard=g)
    assert g._state.spent(GLOBAL) == pytest.approx(0.3)


async def test_a_clear_starts_the_total_over(claude):
    g = parry.Parry(max_cost_usd=5)
    reset = sdk.ConversationResetMessage.__new__(sdk.ConversationResetMessage)
    claude(result(0.3), reset, result(0.1, "s2"))
    await drain("a", budget=1.0, guard=g)
    assert g._state.spent(GLOBAL) == pytest.approx(0.4)


async def test_a_resumed_session_is_not_billed_twice(claude):
    g = parry.Parry(max_cost_usd=5)
    claude(result(0.3))
    await drain("a", budget=1.0, guard=g)
    claude(result(0.5))  # the session's total: 0.2 is new
    await drain("b", sdk.ClaudeAgentOptions(resume="s1"), budget=1.0, guard=g)
    assert g._state.spent(GLOBAL) == pytest.approx(0.5)
    claude(result(9.0, "unknown"))  # earlier spend unknown: at most this call's own limit
    await drain("c", sdk.ClaudeAgentOptions(resume="unknown"), budget=0.25, guard=g)
    assert g._state.spent(GLOBAL) == pytest.approx(0.75)


async def test_failures(claude):
    g = parry.Parry(max_cost_usd=5)
    claude(sdk.CLINotFoundError("no claude"))
    with pytest.raises(sdk.CLINotFoundError):
        await drain("a", budget=1.0, guard=g)
    assert g._state.spent(GLOBAL) == 0
    answer = sdk.AssistantMessage(content=[], model="m")
    claude(answer, sdk.ProcessError("died"))
    with pytest.raises(sdk.ProcessError):
        await drain("a", budget=1.0, guard=g)
    assert g._state.spent(GLOBAL) == pytest.approx(1.0)  # it ran, and nobody knows the cost
    assert g._inflight == 0


async def test_a_lower_limit_of_your_own_is_kept(claude):
    g = parry.Parry()
    seen = claude(result(0.1))
    await drain("a", sdk.ClaudeAgentOptions(max_budget_usd=0.2), budget=1.0, guard=g)
    assert seen[0].max_budget_usd == 0.2
