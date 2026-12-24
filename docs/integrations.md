# Integrations

For agent frameworks (LangGraph, OpenAI Agents SDK, Pydantic AI, CrewAI, Claude
Agent SDK), start with [Budgets for agents](agents.md). This page covers model
SDKs, callbacks and telemetry.

## Which option should I use?

| | `parry.install()` | `ParryCallback` / `ParryHandler` |
|---|---|---|
| Caching | ✅ | ❌ (callbacks can't return a response) |
| Rate limiting | ✅ | ✅ |
| Budget | ✅ | ✅ |
| Cost tracking | ✅ exact usage from the SDK | ✅ usage reported by the framework |
| Works for | anything built on the `openai` / `anthropic` SDKs | any chat model / LLM the framework supports |
| Global side effects | hooks the SDK classes | none |

You can use both with the same guard. When the SDK hook has already handled a
call, the callback doesn't count it again.

**Budget modes and callbacks.** A callback can't change the request or hold
output while a call runs. It checks the prompt estimate against every scope in
the chain before the call and charges the real usage afterwards, so parents and
runs apply, but a strict scope is checked like a reserve one. parry can't set
`max_tokens` through a callback, and the strict bound in
[budget-correctness.md](budget-correctness.md) doesn't hold for calls that only
pass through one. The loop breaker (`set_circuit`) is not applied either. Use
`parry.install()` (or `guard.wrap(client)`) where you need those.

## LangChain

`langchain-openai` and `langchain-anthropic` call the official SDKs, so
`install()` covers them, caching included. That holds for `invoke`, `ainvoke`,
`stream` and batch calls:

```python
import parry
from langchain_openai import ChatOpenAI

parry.install()
llm = ChatOpenAI(model="gpt-4o-mini")
llm.invoke("What is a token bucket?")
llm.invoke("What is a token bucket?")   # cache hit, no network
```

For chat models from other providers, or to avoid global hooks, use the
callback:

```python
from parry import Parry
from parry.integrations.langchain import ParryCallback

guard = Parry(max_cost_usd=5)
guard.set_rate_limit("gpt-4o-mini", requests_per_minute=100)

llm = ChatOpenAI(model="gpt-4o-mini", callbacks=[ParryCallback(guard)])
# or per call:  chain.invoke(inputs, config={"callbacks": [ParryCallback(guard)]})
```

The callback sets `raise_error = True`, so `BudgetExceeded` and `RateLimited`
stop the run instead of being swallowed by LangChain's callback manager. It
reads token usage from `AIMessage.usage_metadata`, falls back to
`llm_output["token_usage"]`, and estimates with tiktoken as a last resort.

## LlamaIndex

LlamaIndex's `OpenAI` and `Anthropic` LLMs call the official SDKs too, so
`install()` covers them:

```python
import parry
from llama_index.llms.openai import OpenAI

parry.install()
llm = OpenAI(model="gpt-4o-mini")
```

The callback handler adds rate limiting, budget and cost tracking at the
LlamaIndex event level:

```python
from llama_index.core import Settings
from llama_index.core.callbacks import CallbackManager
from parry import Parry
from parry.integrations.llamaindex import ParryHandler

guard = Parry(max_cost_usd=1)
Settings.callback_manager = CallbackManager([ParryHandler(guard)])
engine = index.as_query_engine()
engine.query("...")
print(guard.stats.summary())
```

(`ServiceContext` has been removed from LlamaIndex. `Settings` replaces it.)

## More providers

`install()` also guards several non-OpenAI/Anthropic SDKs when they are
installed — no extra arguments, same guard:

| Provider | SDK | Hooked surface |
|---|---|---|
| Groq | `groq` | `chat.completions.create` (OpenAI-shaped) |
| Together | `together` | `chat.completions.create` (OpenAI-shaped) |
| Google | `google-genai` | `Models.generate_content` / `generate_content_stream` |
| Ollama | `ollama` | `Client.chat` / `AsyncClient.chat` |
| Mistral | `mistralai` | `Chat.complete` / `complete_async` / `stream` / `stream_async` |
| Cohere | `cohere` | `BaseCohere.chat` / `chat_stream`, and the v2 clients (`ClientV2` / `AsyncClientV2`) `chat` / `chat_stream` |
| AWS Bedrock | `boto3` | `converse` on a guarded client ([below](#aws-bedrock-converse)); `converse_stream` is not guarded in this release |

Each row's sync client surfaces are exercised against the real, current SDK in
the `sdk-matrix` CI job (Bedrock: `converse` only), as is Cohere's async v2
client. Cohere v1 and the async surfaces of Groq, Together, Ollama, Mistral
and Google are not yet.
Groq and Together streams are metered and cached, like OpenAI's. Google,
Ollama, Mistral and Cohere streams are metered but not cached.

```python
import parry
from groq import Groq

parry.install()                      # groq, together, google, ollama, mistral,
client = Groq()                      # cohere are all covered when installed
client.chat.completions.create(model="llama-3.3-70b-versatile", messages=[...])
```

Opt a provider out with its flag, e.g. `parry.install(google=False)`. Groq and
Together are Stainless-generated clients whose chat surface mirrors OpenAI's, so
one code path covers them and any future SDK of the same shape. Models these
providers serve are often not in parry's pricing table, and Cohere has no
entries at all. `on_unpriced` defaults to `"raise"`, so with a budget set
(`max_cost_usd` or a scope budget) a call to an unpriced model raises
`parry.UnpricedModel`. Add a price with `guard.set_pricing(...)`, or pass
`on_unpriced="ignore"` to let such calls through at `$0`. With no budget set,
nothing is rejected: cost is recorded as `$0` (and estimated for streams), a
warning is logged once per model (when `cost_tracking` is on, the default), and rate limiting, caching and retry work
as usual.

### AWS Bedrock (Converse)

boto3 builds its client methods dynamically, so `install()` can't hook them.
Guard a client explicitly:

```python
import boto3, parry
from parry.integrations import bedrock

parry.install()                                   # or pass a Parry to guard(...)
client = bedrock.guard(boto3.client("bedrock-runtime"))
client.converse(modelId="anthropic.claude-...", messages=[...])
```

The non-streaming `converse` call is metered, rate-limited, budgeted and
retried. Responses are plain dicts, so they are not cached. `converse_stream`
is not guarded by parry in this release: its calls are not metered, budgeted
or cached, and they go straight to boto3.

## OpenTelemetry

parry can emit spans and metrics using the OpenTelemetry GenAI semantic
conventions. You configure OpenTelemetry (providers and exporters); parry only
emits. Install the SDK with `pip install "llm-parry[otel]"`, then:

```python
import parry
from parry.integrations import otel

parry.install()
otel.instrument()          # spans now flow to your configured provider
```

Each accounted call (cache hits included) becomes a `CLIENT` span named
`"{operation} {model}"` with `gen_ai.*` attributes — `gen_ai.request.model`,
`gen_ai.response.model`, `gen_ai.usage.input_tokens` / `output_tokens`,
`gen_ai.usage.cache_read.input_tokens` / `cache_creation.input_tokens` — plus
`parry.*` extensions: `parry.cost.usd`, `parry.cost.estimated`,
`parry.pricing.tier`, `parry.cache.hit` and `parry.cost.saved_usd` on a hit.

Each `guard.run()` is an `invoke_agent` span around its calls, with
`parry.run.id`, `parry.scope` (the tenant), `parry.budget.limit_usd` and
`parry.budget.spent_usd`. With `max_calls` it also has
`gen_ai.agent.iteration_budget` and `.consumed`, the names
[proposed](https://github.com/open-telemetry/semantic-conventions-genai/issues/425)
for the GenAI conventions, which may still change. The spend is read from the
budget, so it is right even when the call spans are sampled away. Calls billed to
an agent carry `gen_ai.agent.name`.

| Metric | Type | Labels |
|---|---|---|
| `parry.cost.usd` | counter | provider, model, `parry.scope`, `gen_ai.agent.name` |
| `parry.budget.limit` / `.spent` / `.held` | gauge | `parry.scope` (`max_cost_usd` for the guard-wide budget) |
| `parry.calls.refused` | counter | `parry.reason`: `budget`, `rate_limit`, `loop`, `run_limit` |
| `gen_ai.client.token.usage` | histogram | provider, model, `gen_ai.token.type` |
| `gen_ai.client.operation.duration` | histogram | provider, model, `parry.cache.hit` |

Run ids are never a metric label, and budget gauges cover at most 500 scopes. With
a very large number of tenants, pass `metrics=False` or drop `parry.scope` in your
collector. Each collection reads the budget store. When several workers share a
store, every one reports the same gauges: take the `max`, not the `sum`.

[`examples/grafana/parry-budgets.json`](../examples/grafana/parry-budgets.json) is
a Grafana dashboard for these metrics in Prometheus: import it and pick your data
source.

`instrument()` returns a handle; call `handle.uninstrument()` to stop. Pass a
specific `guard=` or `tracer=` if you don't want the process-wide ones. The
underlying hook is `guard.add_observer(fn)`, which calls `fn(event)` with a
`CallEvent` per call — use it directly to feed metrics or any other sink.

## LiteLLM

If you call models through LiteLLM, change one import and every call is guarded
— cache, rate limiting, budget, cost tracking, retry and any OpenTelemetry
export you've set up — while LiteLLM still makes the actual call and returns its
usual `ModelResponse`:

```python
from parry_litellm import completion       # was: from litellm import completion

completion(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
completion(model="claude-sonnet-5-5", messages=[...])   # any model LiteLLM routes
```

`import parry_litellm as litellm` works too: any name the shim doesn't define
proxies to the real `litellm`. The guard used is whatever `parry.install()` or a
`with Parry():` block has active; with none installed the shim keeps its own
default guard (set yours with `parry_litellm.configure(guard)`). The provider
label for rate limiting and cost comes from LiteLLM's own routing, so a
`set_rate_limit` / `set_pricing` keyed on that provider applies. Install the
extra with `pip install "llm-parry[litellm]"`.

## Anything else

If a library calls `client.chat.completions.create`, `client.responses.create`
or `client.messages.create` on the official SDKs, `install()` already covers
it. For any other client, call the guard's building blocks around your own
call:

```python
guard.check_budget("my-model", prompt_tokens=parry.count_tokens(prompt, "my-model"))
guard.acquire("myprovider", "my-model")            # or: await guard.acquire_async(...)
response = my_client.generate(prompt)
guard.record_usage("myprovider", "my-model", response.in_tokens, response.out_tokens)
```

The Rust primitives also work on their own:

```python
from parry import Cache, RateLimit, Cost, Retry

Retry(max_attempts=5).call(flaky_function, arg, kw=1)
RateLimit().acquire("p", "m", timeout=10)
Cost().compute("gpt-4o", input_tokens=1200, output_tokens=300)
```
