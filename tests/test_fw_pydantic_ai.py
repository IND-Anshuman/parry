from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("pydantic_ai.capabilities")

from conftest import priced_guard  # noqa: E402
from pydantic_ai import Agent  # noqa: E402
from pydantic_ai.models.openai import OpenAIChatModel  # noqa: E402
from pydantic_ai.models.test import TestModel  # noqa: E402
from pydantic_ai.providers.openai import OpenAIProvider  # noqa: E402

import parry  # noqa: E402
from parry.integrations.pydantic_ai import ParryBudget  # noqa: E402

pytestmark = pytest.mark.asyncio


@pytest.fixture
def model(mock):
    provider = OpenAIProvider(base_url=f"{mock.url}/v1", api_key="k")
    return OpenAIChatModel("gpt-4o", provider=provider)


def agent_with(model, budget, **kw):
    agent = Agent(model, capabilities=[budget], **kw)

    @agent.tool_plain
    def lookup(q: str) -> str:
        """Look something up."""
        return q

    return agent


async def test_the_budget_stops_the_run(mock, model):
    g = priced_guard(cache=False)
    mock.state.tool_calls.extend([("lookup", {"q": "x"})] * 9)
    with pytest.raises(parry.BudgetExceeded):
        await agent_with(model, ParryBudget(0.01, guard=g)).run("hi")
    assert mock.count() == 2


async def test_concurrent_runs_cannot_pass_the_check_together(mock, model):
    g = priced_guard(cache=False)
    g.set_budget("acme", 0.06, mode="strict")
    budget = ParryBudget(guard=g, scope=lambda ctx: ctx.deps)
    agent = Agent(model, deps_type=str, capabilities=[budget], model_settings={"max_tokens": 20})
    mock.state.delay = 1.0
    results = await asyncio.gather(
        *(agent.run("hi", deps="acme") for _ in range(8)), return_exceptions=True
    )
    refused = [r for r in results if isinstance(r, parry.BudgetExceeded)]
    # Each holds $0.02, so three run at once. One more may start after they settle.
    assert 3 <= 8 - len(refused) < 8
    assert mock.count("/chat/completions") == 8 - len(refused)
    assert g._state.spent("acme") == pytest.approx(0.005 * (8 - len(refused)))
    assert g._state.spent("acme") <= 0.06


async def test_spend_per_agent_across_delegation(mock, model):
    g = priced_guard(cache=False)
    inner = Agent(model, name="researcher", capabilities=[ParryBudget(guard=g)])
    outer = Agent(model, name="writer", capabilities=[ParryBudget(1.0, guard=g)])

    @outer.tool_plain
    async def research(q: str) -> str:
        """Research."""
        return (await inner.run(q)).output

    mock.state.tool_calls.append(("research", {"q": "x"}))
    with g.run(1.0) as run:
        await outer.run("hi")
    assert run.spent == pytest.approx(0.015)


async def test_a_model_without_a_hook_is_billed_afterwards(caplog):
    g = priced_guard(cache=False)
    g.set_pricing("test", 1000.0, 1000.0)
    await Agent(TestModel(), capabilities=[ParryBudget(1.0, guard=g)]).run("hi")
    assert g.total_cost_usd > 0
    assert "don't go through an SDK parry hooks" in caplog.text
