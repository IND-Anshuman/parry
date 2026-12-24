# parry

**LLM budgets that hold, per customer and per agent run, inside your Python process.**

parry holds a call's cost against a budget *before* the call is sent and settles
the real cost afterwards, so calls made at the same moment can't all spend the
same last dollar. There is no gateway to run. It works with the OpenAI and
Anthropic SDKs, Google Gen AI, Mistral, Groq, Together, Ollama, Cohere and AWS
Bedrock, and with LangGraph, the OpenAI Agents SDK, Pydantic AI, CrewAI and the
Claude Agent SDK.

[![CI](https://github.com/IND-Anshuman/parry/actions/workflows/ci.yml/badge.svg)](https://github.com/IND-Anshuman/parry/actions/workflows/ci.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/IND-Anshuman/parry/badge)](https://scorecard.dev/viewer/?uri=github.com/IND-Anshuman/parry)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12%20|%203.13%20|%203.14-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Documentation: [www.anshumanbuilds.dev/parry](https://www.anshumanbuilds.dev/parry/)**

```python
import parry

guard = parry.install()
guard.set_budget("acme", 50.0, period="day", mode="strict")   # a customer

with guard.scope("acme"), guard.run(2.0, max_calls=40) as run:  # one agent run
    my_agent(...)            # raises before the call that would not fit

print(run.spent, run.by_agent())
```

It also does the rest of what people write around an LLM client: response
caching, rate limits, retries and cost tracking. The hot path (hashing, LRU
cache, token buckets, the pricing ledger) is Rust, exposed through
[PyO3](https://pyo3.rs), and adds about 0.07 ms to a call.

## How well the budget holds

32 threads made 640 calls against one shared $0.50 budget. The test compares the
limit with what a mock provider billed:

| Mode | Billed | Over the limit |
|---|---|---|
| `strict` | $0.4885 | $0 |
| `reserve` (default) | $0.4844 | $0 in this run, $0.0014 in another |

Strict never passes the limit, apart from error in the prompt-token count.
Reserve admits a call when its prompt fits, so it can pass the limit by one
call's output per concurrent call. On a shared store, a strict budget keeps the
money of a worker that crashed mid-call set aside, because the provider may have
billed it. The method, the known exceptions and the tests behind each claim are in
[docs/budget-correctness.md](docs/budget-correctness.md).

### Compared with other budgets

As documented by each project on 2026-12-22:

| | Where it runs | Calls in flight at the same time |
|---|---|---|
| **parry** | in your process; SQLite or Redis to share it | held before the call; `strict` refuses what doesn't fit |
| [Pydantic AI `SpendLimits`](https://pydantic.dev/docs/ai/harness/spend/) | in your process, Pydantic AI only | cost is added after the response, so concurrent runs can all pass the check |
| [LiteLLM proxy](https://docs.litellm.ai/docs/proxy/budget_reservation) | a gateway you host | an estimate is held, but a call is let in when only part of it fits, unless you turn on [fail-closed budgets](https://docs.litellm.ai/docs/proxy/fail_closed_budgets) |
| [Cloudflare AI Gateway](https://developers.cloudflare.com/ai-gateway/features/spend-limits/) | a hosted gateway | cost is recorded after the call, so a burst can briefly pass the limit |

A gateway sees every language and service you run, and parry sees one Python
codebase. parry can't stop a leaked key used somewhere else, so set a limit at
your provider as well.

## Install

```bash
pip install llm-parry
```

The package is published as `llm-parry`; you import it as `parry`. Wheels are `abi3`, so one wheel per platform covers Python 3.10 – 3.14.

From source (needs a Rust toolchain):

```bash
pip install "git+https://github.com/IND-Anshuman/parry.git"
```

## Quickstart

```python
import parry
import openai

parry.install()  # ← this is the only line you add

client = openai.OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
)
# ↑ cached, rate-limited, cost-tracked, retried on transient failure

print(parry.stats())
# ParryStats(cache_hits=0, cache_misses=1, tokens_cached=0, total_cost_usd=0.000043, ...)
```

Run the same request again and it comes back from memory: no network round
trip and no cost.

## Agents

```python
from parry.integrations import openai_agents

result = await openai_agents.run(agent, "Research this", budget=2.0, scope="acme")
```

There are adapters for LangChain and LangGraph, the OpenAI Agents SDK, Pydantic
AI, CrewAI and the Claude Agent SDK. Each gives a run one budget that covers
handoffs and sub-agents. Paid tools can draw on the same budget:

```python
@guard.tool(cost=0.01, on_denied="return")   # the agent reads the refusal and moves on
def search(query: str) -> str: ...
```

See [docs/agents.md](docs/agents.md).

## What you get

- ✅ **Budget limits**: `max_cost_usd=10` raises `parry.BudgetExceeded` *before* sending once spend (plus what in-flight calls hold) has reached the limit. In the default `"reserve"` mode the one call that crosses the line, because of its output, is allowed to finish. In `"strict"` mode spend never passes the limit, apart from prompt-token count error. Scopes can have parents, and a `guard.run(budget=...)` gives one agent run its own cap. See [docs/budget-correctness.md](docs/budget-correctness.md).
- ✅ **Alerts and telemetry**: a callback at 50, 75 and 90% of a budget, and OpenTelemetry spans and metrics with a [Grafana dashboard](examples/grafana/).
- ✅ **Cost tracking**: per session and per model, and per day and lifetime when you turn on SQLite storage.
- ✅ **Per-model rate limiting**: a token bucket per `provider:model`. It starts from a safe default and takes over your account's real limit from the provider's response headers.
- ✅ **Retry with exponential backoff and jitter** on 429s, timeouts, connection errors, 5xx and overload. It honours `Retry-After` and never retries 400/401/403/404.
- ✅ **Streaming**: streams pass through untouched, are metered, and the assembled result is cached for the next non-streaming call.
- ✅ **Sync and async clients**, `.with_raw_response`, the OpenAI Responses API, and Anthropic `beta.messages`.
- ✅ **LangChain and LlamaIndex**: both work through `install()`, and both also have callback handlers.
- ✅ **Response caching**: identical requests are served from an in-memory LRU (10,000 entries, 1 h TTL by default).

## Before / after

Before, every script reinvents the same thing:

```python
for attempt in range(5):
    try:
        if prompt in my_cache:
            return my_cache[prompt]
        time.sleep(my_rate_limiter.wait_time("gpt-4o"))
        r = client.chat.completions.create(model="gpt-4o", messages=msgs)
        my_spend += r.usage.prompt_tokens * 2.5e-6 + r.usage.completion_tokens * 1e-5
        if my_spend > BUDGET:
            raise RuntimeError("over budget")
        my_cache[prompt] = r
        return r
    except openai.RateLimitError:
        time.sleep(2 ** attempt)
```

After:

```python
parry.install(max_cost_usd=10)
r = client.chat.completions.create(model="gpt-4o", messages=msgs)
```

## When to use parry

1. **A product with customers.** Each tenant gets a daily budget that every
   worker shares, and one tenant can't spend another's.
2. **Agents that run on their own.** Each run gets a ceiling in dollars, calls
   and minutes, sub-agents and paid tools included.
3. **Batch jobs that hit 429s.** The token bucket spaces requests out *before*
   the provider rejects them, and retries absorb the 429s that still happen.
4. **Evals and CI.** Re-running a script stops re-paying for every unchanged
   call, because identical requests come from the cache.

## When NOT to use parry

- **As a full API gateway.** parry runs inside your process. It can share
  budgets, rate limits and the cache across workers and hosts
  (`state="redis://..."`, `set_cache("redis", ...)`), but it doesn't do
  request routing, fallbacks between providers or central key management.
- **When you need sampled outputs to vary.** Identical requests return the
  same cached answer even at `temperature=1`. Turn caching off with
  `parry.install(cache=False)` or `with parry.bypass():`.

## Configuration

```python
from parry import Parry

guard = Parry(
    cache=True,              # response cache
    rate_limit=True,         # per-model token buckets
    cost_tracking=True,      # accumulate spend
    retry=True,              # retry transient failures
    max_cost_usd=10.0,       # hard stop (default: None)
    cache_ttl=3600,          # seconds (None = no expiry, still size-bounded)
    cache_size=10_000,       # entries; the cache is always bounded
    on_rate_limit="wait",    # or "raise" → parry.RateLimited
    max_wait=60.0,           # longest parry will wait for a rate-limit slot
    max_attempts=3,          # total attempts per request, including the first
    storage="parry.db",      # optional SQLite persistence (cache + ledger)
    state=None,              # "sqlite:///x.db" / "redis://..." to share budgets
                             # and rate limits across processes and hosts
    budget_mode="reserve",   # or "strict": never over the limit (docs/budget-correctness.md)
)
guard.set_rate_limit("gpt-4o", requests_per_minute=60)
guard.set_rate_limit("gpt-4o-mini", requests_per_minute=500, tokens_per_minute=200_000)
guard.set_pricing("my-finetune", input_per_million=3.0, output_per_million=12.0)

guard.set_budget("org", 500.0, period="day", mode="strict")
guard.set_budget("acme", 50.0, period="day", parent="org")   # checked against both
guard.add_budget_alert(lambda a: print(a.scope, a.threshold))  # at 50%, 75% and 90%
with guard.scope("acme"), guard.run(2.0, max_calls=40):      # one agent run, $2 and 40 calls at most
    ...

parry.install(guard)        # whole process
with guard:                 # ...or just this block
    ...
guard.wrap(client)          # ...or just this client, down to its HTTP requests

print(guard.stats.summary())
```

Every option, default and failure mode is documented in
[docs/configuration.md](docs/configuration.md).

## Integrations

**LangChain.** `ChatOpenAI` and `ChatAnthropic` call the official SDKs
underneath, so `parry.install()` covers them, caching included:

```python
import parry
from langchain_openai import ChatOpenAI

parry.install()
llm = ChatOpenAI(model="gpt-4o-mini")
llm.invoke("What is a token bucket?")   # second identical call is a cache hit
```

If you'd rather not hook the SDK globally, add the callback. It does rate
limiting, budget enforcement and cost tracking, but not caching, because
LangChain callbacks can't return a response. A callback checks the budget before
a call but holds nothing for it:

```python
from parry import Parry
from parry.integrations.langchain import ParryCallback

guard = Parry(max_cost_usd=5)
llm = ChatOpenAI(model="gpt-4o-mini", callbacks=[ParryCallback(guard)])
```

**LlamaIndex.**

```python
from llama_index.core import Settings
from llama_index.core.callbacks import CallbackManager
from parry.integrations.llamaindex import ParryHandler

Settings.callback_manager = CallbackManager([ParryHandler(guard)])
```

More detail is in [docs/integrations.md](docs/integrations.md).

## Benchmarks

Measured with [`benches/overhead_bench.py`](benches/overhead_bench.py), which drives the
real OpenAI SDK through an in-memory HTTP transport. No network is involved,
so the difference between rows is parry's own cost. Release build:

<!-- BENCH:START -->
| Path | Time per call | parry overhead |
|---|---|---|
| Unguarded SDK call (baseline, in-memory transport) | 604 µs | — |
| Guarded, cache miss | 669 µs | +65 µs (0.065 ms) |
| Guarded, cache hit (no HTTP at all) | 10 µs | 0.02× the baseline |

_Linux x86_64, Python 3.13.5, openai 2.54.0, median of 5 batches of 1000 calls._
<!-- BENCH:END -->

## How it works

`parry.install()` replaces `create` on the SDK resource classes
(`openai.resources.chat.completions.Completions`, `...Responses`,
`anthropic.resources.messages.Messages` and their async twins) with a thin
hook. On each call the hook finds the active guard and runs:

`cache lookup → budget pre-check → rate-limit acquire → original create (with retry) → record cost → store in cache`

With no active guard, the hook calls the original method directly. See
[docs/architecture.md](docs/architecture.md).

## Links

- Documentation: <https://www.anshumanbuilds.dev/parry/>
- Migrating from LiteLLM / Helicone, and a comparison: [docs/migrating.md](docs/migrating.md)
- Budgets for agents and their frameworks: [docs/agents.md](docs/agents.md)
- Recipes (multi-tenant, FastAPI, agents, batch, fine-tunes): [docs/recipes.md](docs/recipes.md)
- Source: <https://github.com/IND-Anshuman/parry>
- Issues and pricing updates: <https://github.com/IND-Anshuman/parry/issues>
- Changelog: [CHANGELOG.md](CHANGELOG.md)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)

## Project

- Compatibility (supported Python and SDK versions, versioning, deprecations): [COMPATIBILITY.md](COMPATIBILITY.md)
- Where the project is going: [ROADMAP.md](ROADMAP.md)
- Who decides, and how to become a maintainer: [GOVERNANCE.md](GOVERNANCE.md)
- Reporting a vulnerability: [SECURITY.md](SECURITY.md)

## License

MIT. See [LICENSE](LICENSE).
