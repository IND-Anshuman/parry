# Budgets for agents

One agent run can make hundreds of model calls, hand work to other agents and
pay for tools. parry gives the whole run one budget and holds each call's cost
against it *before* the call is sent, so calls made at the same moment can't all
pass the check on the same dollar.

```python
import parry

guard = parry.install()
guard.set_budget("acme", 50.0, period="day", mode="strict")

with guard.scope("acme"), guard.run(2.0, max_calls=40, max_seconds=300) as run:
    my_agent(...)

print(run.spent, run.by_agent())
```

That works for any framework that calls a provider SDK parry
[hooks](integrations.md), because the budget follows Python's context variables
into tasks and into threads the framework starts with a copied context. The
adapters below add what a framework needs on top.

## Which adapter

| Framework | Use | What it adds |
|---|---|---|
| LangGraph | `with guard.run(2.0): graph.invoke(...)` | nothing needed |
| LangChain `create_agent` | `langgraph.BudgetMiddleware` | a run per invocation, a clean stop, models parry has no hook for |
| OpenAI Agents SDK | `openai_agents.run(...)` | spend and caps per agent |
| Pydantic AI | `ParryBudget` capability | a run per `agent.run()`, spend per agent |
| CrewAI | `crewai.kickoff(...)` | spend and caps per agent, no pointless task retries |
| Claude Agent SDK | `claude_agent.query(...)` | a budget across calls and sessions |

All live in `parry.integrations`. They take the same arguments: `budget` (USD),
`guard` (the active guard by default), `scope` (such as a tenant), `mode`
(`"reserve"` or `"strict"`), `max_calls` and `max_seconds`. An adapter with no
guard to use raises `ValueError`: it never runs unguarded by accident.

### LangChain and LangGraph

```python
from langchain.agents import create_agent
from parry.integrations.langgraph import BudgetMiddleware

agent = create_agent(model, tools=tools, middleware=[BudgetMiddleware(2.0, max_calls=40)])
```

At the limit the agent ends with a message that says why. Pass
`on_exceeded="raise"` to get the exception. Put the middleware first in the list
so that other middleware's model calls are inside the budget too. An agent
called from another agent's tool spends from the outer budget.

### OpenAI Agents SDK

```python
from parry.integrations import openai_agents

result = await openai_agents.run(
    agent, "Research this", budget=2.0, scope="acme", agent_budgets={"researcher": 0.5}
)
```

There are also `run_sync` and `run_streamed`. To read the spend afterwards, open
the run yourself and pass `run_config=openai_agents.run_config()` to
`Runner.run`. Splitting spend by agent uses `call_model_input_filter`; a filter
of your own still runs.

### Pydantic AI

```python
from pydantic_ai import Agent
from parry.integrations.pydantic_ai import ParryBudget

agent = Agent(
    "openai:gpt-4o",
    deps_type=Deps,
    capabilities=[ParryBudget(2.0, scope=lambda ctx: ctx.deps.tenant_id)],
)
```

### CrewAI

```python
from parry.integrations import crewai

output = crewai.kickoff(crew, inputs, budget=5.0, agent_budgets={"Researcher": 2.0})
```

Every agent draws on one budget, however the crew delegates. Agents are named by
their role. `akickoff` is the async version. A crew with `stream=True` runs while
you read it, so open `guard.run()` around the loop instead.

### Claude Agent SDK

```python
from parry.integrations import claude_agent

async for message in claude_agent.query("Fix the failing test", budget=2.0, scope="acme"):
    ...
```

Claude Code runs in a process of its own, where parry's hooks don't reach. So
parry holds the budget, passes the held amount to the SDK as `max_budget_usd`,
and bills the cost the SDK reports. When the scope has less left than `budget`,
the call gets what is left. The reported cost is the SDK's own estimate, and it
checks its limit between steps, so a call can end slightly above its budget. A
strict scope is therefore not exact for these calls. Spend shows up in
`stats.tool_cost_usd`. For `ClaudeSDKClient`, use `claude_agent.ClaudeBudget`.

## Paid tools

```python
@guard.tool(cost=0.01)
def search(query: str) -> str: ...

@guard.tool(cost=lambda pages: 0.002 * pages, on_denied="return")
def scrape(pages: int) -> str: ...
```

`cost` is the most a call can cost. It is held while the tool runs, then billed;
`actual=` computes the real cost from the result. Put the decorator below the
framework's own (`@tool`, `@function_tool`).

By default a tool that doesn't fit raises `BudgetExceeded`, which stops most
agents. With `on_denied="return"` the agent gets this as the tool's result, and
can finish without the tool:

```json
{"error": "budget_exceeded", "message": "This tool was not run: ...",
 "estimated_cost_usd": 0.04, "remaining_usd": 0.01, "retry_allowed": false}
```

A tool that raises is billed at `cost`, since the service may have charged for
it. `on_error="release"` bills nothing.

## Spend per agent

```python
with guard.run(5.0) as run:
    with run.agent("researcher", max_usd=2.0):
        ...
    with run.agent("writer"):
        ...
run.by_agent()          # {"researcher": 1.12, "writer": 0.31}
```

The adapters do this for you. Agents sit side by side under the run: when one
calls another, each is billed for its own calls. `by_agent()` lists the agents
this process has named, with the spend of every worker in the run.

## When a call is refused

| Exception | Meaning |
|---|---|
| `BudgetExceeded` | a budget has no room. `e.scope` says which: a tenant, the run, or `run:<id>:agent:<name>`. `None` is `max_cost_usd` |
| `RunLimitExceeded` | `e.reason` is `"max_calls"`, `"max_seconds"`, or `"expired"` for a run idle longer than its `ttl` |
| `LoopDetected` | the same request over and over ([loop breaker](configuration.md#stopping-a-loop)) |

## What this can't stop

- Calls made outside your process, for example with a leaked key. Set a limit
  at the provider too.
- Models a framework reaches without an SDK parry hooks. The LangChain and
  Pydantic AI adapters bill those after each call, so the budget can stop the
  next call but holds nothing for the one in flight. For CrewAI they are not
  billed. parry logs a warning in each case.
