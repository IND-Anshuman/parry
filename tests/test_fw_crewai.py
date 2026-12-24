from __future__ import annotations

import pytest

pytest.importorskip("crewai")

from conftest import priced_guard  # noqa: E402
from crewai import LLM, Agent, Crew, Task  # noqa: E402
from crewai.tools import tool  # noqa: E402

import parry  # noqa: E402
from parry.integrations import crewai as adapter  # noqa: E402


@pytest.fixture
def make_crew(mock):
    llm = LLM(model="openai/gpt-4o", base_url=f"{mock.url}/v1", api_key="k", max_retries=0)

    def make(*roles, tools=(), **kw):
        agents = [
            Agent(role=r, goal="g", backstory="b", llm=llm, tools=list(tools), max_retry_limit=2)
            for r in roles
        ]
        tasks = [Task(description=f"do {a.role}", expected_output="x", agent=a) for a in agents]
        return Crew(agents=agents, tasks=tasks, verbose=False, **kw)

    return make


def test_the_crew_shares_one_budget(mock, make_crew):
    g = priced_guard(cache=False)
    g.set_budget("acme", 1.0)
    adapter.kickoff(make_crew("Researcher", "Writer"), budget=1.0, guard=g, scope="acme")
    n = mock.count()
    assert n >= 2
    assert g._state.spent("acme") == pytest.approx(0.005 * n)


def test_spend_per_agent(mock, make_crew):
    g = priced_guard(cache=False)
    with g.run(1.0) as outer:
        adapter.kickoff(make_crew("Researcher", "Writer"), guard=g)
    assert outer.spent == pytest.approx(0.005 * mock.count())


def test_the_crew_stops_when_the_budget_is_gone(mock, make_crew):
    from crewai.hooks import HookAborted

    g = priced_guard(cache=False)
    with pytest.raises((parry.BudgetExceeded, HookAborted)):
        adapter.kickoff(make_crew("a", "b", "c", "d"), budget=0.01, guard=g)
    assert mock.count() == 2


def test_an_agents_own_cap(mock, make_crew):
    g = priced_guard(cache=False)

    @tool("lookup")
    def lookup(q: str) -> str:
        """Look something up."""
        return q

    mock.state.tool_calls.extend([("lookup", {"q": "x"})] * 9)
    crew = make_crew("Researcher", tools=[lookup])
    with pytest.raises(parry.BudgetExceeded) as err:
        adapter.kickoff(crew, budget=1.0, guard=g, agent_budgets={"Researcher": 0.005})
    assert err.value.scope.endswith("agent:Researcher")
    assert mock.count() == 1


@pytest.mark.asyncio
async def test_async(mock, make_crew):
    g = priced_guard(cache=False)
    await adapter.akickoff(make_crew("Writer"), budget=1.0, guard=g)
    assert g.total_cost_usd == pytest.approx(0.005 * mock.count())


def test_streaming_crews_are_refused_with_advice(make_crew):
    with pytest.raises(ValueError, match=r"guard\.run"):
        adapter.kickoff(make_crew("a", stream=True), budget=1.0, guard=parry.Parry())
