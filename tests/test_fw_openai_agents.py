from __future__ import annotations

import pytest

pytest.importorskip("agents")

from agents import Agent, OpenAIChatCompletionsModel, RunConfig, Runner, function_tool  # noqa: E402
from conftest import priced_guard  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

import parry  # noqa: E402
from parry.integrations import openai_agents  # noqa: E402

pytestmark = pytest.mark.asyncio


@pytest.fixture
def model(mock):
    client = AsyncOpenAI(base_url=f"{mock.url}/v1", api_key="k", max_retries=0)
    return OpenAIChatCompletionsModel(model="gpt-4o", openai_client=client)


@function_tool
def lookup(q: str) -> str:
    """Look something up."""
    return q


async def test_the_budget_stops_the_run(mock, model):
    g = priced_guard(cache=False)
    g.set_budget("acme", 1.0)
    mock.state.tool_calls.extend([("lookup", {"q": "x"})] * 9)
    agent = Agent(name="a", model=model, tools=[lookup])
    with pytest.raises(parry.BudgetExceeded):
        await openai_agents.run(agent, "hi", budget=0.01, guard=g, scope="acme")
    assert mock.count() == 2
    assert g._state.spent("acme") == pytest.approx(0.01)


async def test_spend_is_split_between_agents(mock, model):
    g = priced_guard(cache=False)
    inner = Agent(name="researcher", model=model)
    tool = inner.as_tool(tool_name="research", tool_description="Research.")
    outer = Agent(name="writer", model=model, tools=[tool])
    mock.state.tool_calls.append(("research", {"input": "x"}))
    with g.run(1.0) as run:
        await Runner.run(outer, "hi", run_config=openai_agents.run_config())
    assert run.by_agent() == pytest.approx({"writer": 0.010, "researcher": 0.005})


async def test_agent_caps_and_the_callers_filter(mock, model):
    g = priced_guard(cache=False)
    seen = []

    def mine(data):
        seen.append(data.agent.name)
        return data.model_data

    mock.state.tool_calls.extend([("lookup", {"q": "x"})] * 9)
    agent = Agent(name="a", model=model, tools=[lookup])
    with pytest.raises(parry.BudgetExceeded):
        await openai_agents.run(
            agent,
            "hi",
            budget=1.0,
            guard=g,
            agent_budgets={"a": 0.005},
            run_config=RunConfig(call_model_input_filter=mine),
        )
    assert mock.count() == 1
    assert seen == ["a", "a"]


async def test_streamed_runs_keep_the_budget_after_the_call_returns(mock, model):
    g = priced_guard(cache=False)
    g.set_budget("acme", 1.0)
    mock.state.stream_usage_always = True
    agent = Agent(name="a", model=model)
    result = openai_agents.run_streamed(agent, "hi", budget=1.0, guard=g, scope="acme")
    async for _ in result.stream_events():
        pass
    assert g._state.spent("acme") == pytest.approx(0.005)


async def test_without_a_guard_it_refuses_to_run(mock, model):
    with pytest.raises(ValueError, match="guard"):
        await openai_agents.run(Agent(name="a", model=model), "hi", budget=1.0)
