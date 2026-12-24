from __future__ import annotations

import operator
from typing import Annotated, TypedDict

import pytest

pytest.importorskip("langchain")
pytest.importorskip("langchain_openai")

from conftest import priced_guard  # noqa: E402
from langchain.agents import create_agent  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402

import parry  # noqa: E402
from parry.integrations.langgraph import BudgetMiddleware  # noqa: E402

ASK = {"messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def model(mock):
    return ChatOpenAI(model="gpt-4o", base_url=f"{mock.url}/v1", api_key="k", max_retries=0)


def lookup(q: str) -> str:
    """Look something up."""
    return q


def test_one_budget_per_invocation(mock, model):
    g = priced_guard(cache=False)  # $0.005 a call
    g.set_budget("acme", 1.0)
    agent = create_agent(
        model, tools=[lookup], middleware=[BudgetMiddleware(0.01, guard=g, name="helper")]
    )
    mock.state.tool_calls.extend([("lookup", {"q": "x"})] * 5)
    with g.scope("acme"):
        out = agent.invoke(ASK)
    assert mock.count() == 2  # the third call was refused
    assert "Stopped by the budget" in out["messages"][-1].content
    assert g._state.spent("acme") == pytest.approx(0.01)
    mock.state.tool_calls.clear()
    assert "echo" in agent.invoke(ASK)["messages"][-1].content  # a fresh budget


def test_raise_and_max_calls(mock, model):
    g = priced_guard(cache=False)
    agent = create_agent(
        model,
        tools=[lookup],
        middleware=[BudgetMiddleware(max_calls=1, guard=g, on_exceeded="raise")],
    )
    mock.state.tool_calls.extend([("lookup", {"q": "x"})] * 5)
    with pytest.raises(parry.RunLimitExceeded):
        agent.invoke(ASK)


@pytest.mark.asyncio
async def test_async(mock, model):
    g = priced_guard(cache=False)
    agent = create_agent(model, tools=[lookup], middleware=[BudgetMiddleware(0.01, guard=g)])
    mock.state.tool_calls.extend([("lookup", {"q": "x"})] * 5)
    out = await agent.ainvoke(ASK)
    assert "Stopped by the budget" in out["messages"][-1].content


def test_a_tool_that_calls_an_agent_spends_from_the_same_budget(mock, model):
    g = priced_guard(cache=False)
    g.set_budget("acme", 1.0)
    inner = create_agent(model, middleware=[BudgetMiddleware(guard=g)])

    def delegate(q: str) -> str:
        """Ask the other agent."""
        return inner.invoke(ASK)["messages"][-1].content

    outer = create_agent(model, tools=[delegate], middleware=[BudgetMiddleware(0.01, guard=g)])
    mock.state.tool_calls.append(("delegate", {"q": "x"}))
    out = outer.invoke(ASK)
    assert "Stopped by the budget" in out["messages"][-1].content
    assert mock.count() == 2


def test_a_model_without_a_hook_is_billed_afterwards(caplog):
    g = priced_guard(cache=False)
    usage = {"input_tokens": 0, "output_tokens": 10, "total_tokens": 10}
    reply = AIMessage("hi", usage_metadata=usage, response_metadata={"model_name": "gpt-4o"})
    fake = GenericFakeChatModel(messages=iter([reply]))
    agent = create_agent(fake, middleware=[BudgetMiddleware(1.0, guard=g)])
    agent.invoke(ASK)
    assert g.total_cost_usd == pytest.approx(0.01)
    assert "don't go through an SDK parry hooks" in caplog.text


def test_a_plain_graph_needs_no_adapter(mock, model):
    g = priced_guard(cache=False)

    class S(TypedDict):
        out: Annotated[list[str], operator.add]

    def node(name):
        return lambda s: {"out": [model.invoke(name).content]}

    graph = StateGraph(S)
    for n in ("a", "b", "c"):  # three branches at once, each in its own thread
        graph.add_node(n, node(n))
        graph.add_edge(START, n)
        graph.add_edge(n, END)
    app = graph.compile()
    with g.run(100.0) as run:
        app.invoke({"out": []})
    assert run.spent == pytest.approx(0.015)
    with pytest.raises(parry.RunLimitExceeded), g.run(100.0, max_calls=2):
        app.invoke({"out": []})
