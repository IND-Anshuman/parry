# Configuration

Everything has a default. You only need this page when the defaults don't
fit.

## Ways to activate a guard

```python
import parry
from parry import Parry

parry.install()                       # global guard with defaults
parry.install(max_cost_usd=10)        # global guard with options
parry.install(Parry(...))             # global guard you built yourself

with Parry(cache=False) as guard:     # only inside this block (thread/task-local)
    ...

client = parry.wrap(openai.OpenAI(), Parry(...))   # only this client
```

When more than one applies, the most specific one wins: a client bound with
`wrap()` (or made with `parry.http_client(guard)`), then the innermost `with Parry():` block, then `install()`.
`with parry.bypass():` turns parry off for everything inside it.

`install()` can be called any number of times. Methods are never wrapped
twice, and calling it again with no arguments returns the guard already
installed. Calling it with options creates and installs a new guard.

| `install()` argument | Default | Meaning |
|---|---|---|
| `guard` | `None` | install this `Parry` instead of creating one |
| `sync` / `async_` | `True` / `True` | hook sync / async clients (`parry.install_async()` = async only) |
| `openai` / `anthropic` / ... | `True` | which SDKs to hook |
| `strict` | `False` | raise `parry.NotGuarded` when an installed SDK can't be hooked. By default parry logs a warning and that SDK's calls are not guarded |
| `**options` | | passed to `Parry(...)` |

### Guarding the HTTP client

`wrap()` and `install()` hook SDK methods. `parry.http_client()` works one layer
down, on the requests themselves, and patches nothing:

```python
client = openai.OpenAI(http_client=parry.http_client(guard))
client = openai.AsyncOpenAI(http_client=parry.http_client(guard, async_=True))
```

It checks the budget, the run limits, the loop breaker and the rate limit
before each request, bills it from the response body (streams included) and
rotates pooled keys. It knows chat completions, responses, embeddings,
Anthropic messages, Gemini, Ollama and Cohere, whichever method or library sent
the request. Any other request passes through untouched. It doesn't cache, count prompts with
`exact_tokens`, retry, or stop a stream halfway: use
`guard.wrap(client)` for those. `lib="httpx"` or `"httpx2"` picks the library
when an SDK accepts only one of them (Groq and Together take `httpx`).

`wrap(client)` puts the same transport on OpenAI, Anthropic, Groq, Together and
Ollama clients, next to the method hooks. A call is billed once: by the hook if
there is one, by the transport otherwise. If you passed your own `http_client=`
to the SDK, other clients may share it, so the transport then only assists the
hooked calls and leaves the rest alone.

## `Parry(...)` options

| Option | Default | Meaning |
|---|---|---|
| `cache` | `True` | serve identical requests from the cache. `"always"` keeps caching requests that ask for varied answers in 2.0 too. See [Caching](#caching) |
| `cache_ttl` | `3600` | seconds an entry lives; `None` = until evicted by size |
| `cache_size` | `10_000` | maximum entries. The cache is **always** bounded; `None`/`0` is rejected |
| `cache_max_bytes` | `256 MiB` | memory bound for the in-memory cache (keys + values); `None` = entry bound only |
| `coalesce` | `True` | identical requests that miss at the same time wait for one provider call |
| `state` | `None` | where budgets and rate limits live: in process (default), `"sqlite:///path.db"` or `"redis://host:6379/0"` to share them across processes. See [below](#sharing-budgets-and-rate-limits-across-processes) |
| `budget_period` | `None` | make `max_cost_usd` a rolling budget: `"minute"`, `"hour"`, `"day"` or seconds |
| `cache_partition` | `None` | `"scope"`: tenants (budget scopes) never share cache entries. The default in 2.0. See [below](#per-tenant-cache-isolation) |
| `rate_limit` | `True` | apply per-model token buckets |
| `on_rate_limit` | `"wait"` | `"wait"`: sleep until a slot frees; `"raise"`: raise `parry.RateLimited` immediately |
| `max_wait` | `60.0` | in `"wait"` mode, give up and raise `RateLimited` after this many seconds |
| `calibrate_rate_limits` | `True` | replace the built-in rate limits with the ones the provider reports. See [Rate limits](#rate-limits) |
| `cost_tracking` | `True` | record spend per model |
| `max_cost_usd` | `None` | hard budget for this guard's session |
| `retry` | `True` | retry transient failures |
| `max_attempts` | `3` | total HTTP attempts, including the first **and the SDK's own retries** (see [Retry](#retry)) |
| `retry_base_delay` | `0.5` | first backoff delay in seconds (doubles each attempt, ±50% jitter) |
| `retry_max_delay` | `30.0` | cap for any single delay, including server `Retry-After` values |
| `storage` | `None` | path to a SQLite file for a persistent cache and spend ledger |
| `budget_mode` | `"reserve"` | mode of the guard-wide `max_cost_usd` scope: `"reserve"` or `"strict"`. See [Budget modes](#budget-modes) |
| `clamp_max_tokens` | `False` | in strict mode, lower a call's `max_tokens` to what the budget can afford instead of refusing it |
| `exact_tokens` | `None` | `"near_limit"`: ask the provider to count the prompt when a call is within 20% of a limit or carries tools or media |
| `run_ttl` | `3600` | idle seconds before a `guard.run()` scope expires |
| `pricing_refresh` | `None` | `"daily"`: fetch LiteLLM's price list in the background and keep it fresh. Off by default. See [Pricing](#pricing) |
| `pricing_cache` | `None` | where the refreshed price list is cached (default: `parry/litellm_prices.json` under `$XDG_CACHE_HOME`, `%LOCALAPPDATA%` on Windows, or `~/.cache`) |

`PARRY_PRICING=/path/prices.json` is read when a guard is created. It is not a
constructor option. See [Pricing](#pricing).

All boolean switches and `max_cost_usd` are plain attributes, so you can
change them at runtime (`guard.cache = False`).

## Rate limits

```python
guard.set_rate_limit("gpt-4o", requests_per_minute=60)
guard.set_rate_limit("gpt-4o-mini", requests_per_minute=500, tokens_per_minute=200_000)
guard.set_rate_limit("claude-opus-5-5", requests_per_minute=50, burst=5)
guard.set_rate_limit("openai:*", requests_per_minute=3_000)   # every OpenAI model
guard.set_rate_limit("*", requests_per_minute=100)            # everything else
guard.set_rate_limit("gpt-4o")                                # no limits: unlimited
guard.set_rate_limit("gpt-4o", requests_per_minute=60, provider="azure")  # one provider only
```

Each `provider:model` pair gets its **own** bucket, because providers enforce
limits per model. When a call comes in, parry uses the first rule that
matches, in this order: `provider:model`, `model`, `provider:*`, `*`, then
the limit the provider reported, then the built-in default.

The built-in defaults are starting points: 500 RPM for OpenAI models and 1,000
RPM for Anthropic models. From the first response on, parry reads the real
limit and what is left of it from the response headers (OpenAI's
`x-ratelimit-*`, also sent by many compatible servers, and Anthropic's
`anthropic-ratelimit-requests-*`), and holds calls when nothing is left. Some details:

- A limit you set with `set_rate_limit` always wins over the headers.
- An SDK's parsed answers don't expose their headers. parry sees them on every
  response of a wrapped client or a `parry.http_client()`. With `install()`
  alone it sees them on errors, streams and raw responses only.
- A daily limit is not turned into a per-minute one. When it is used up, parry
  pauses the model until the next unit is free.
- Anthropic's token limits leave out cached input, so parry doesn't take them
  over. It only pauses when one is empty.
- With a [key pool](#multiple-api-keys) the headers describe one key, so an
  empty one rests that key and the model's limit stays as it is.

A bucket holds `burst` requests (default: the per-minute rate) and refills
continuously. With `requests_per_minute=60`, 60 back-to-back calls go through
and the 61st waits about one second.

`tokens_per_minute` counts the estimated prompt tokens plus `max_tokens` of
each request.

Cache hits never consume rate-limit capacity.

## Multiple API keys

Providers enforce their rate limits per key (per org or project), so spreading
calls over several keys multiplies the effective limit. Give the guard a pool
and it rotates one key per request:

```python
guard.set_keys("openai", [key_one, key_two, key_three])
guard.set_keys("anthropic", [key_a, key_b])            # uses x-api-key
guard.remove_keys("openai")                            # stop rotating
```

Keys are handed out round-robin. On a `429`, parry rests that key for its
`Retry-After` and sends the retry on a different key. The key is injected as a
request header — a non-semantic field — so the cache key is unchanged (a cached
response is shared across keys) and your client needs no changes; the key it was
constructed with is simply overridden per call.

The header is chosen from the provider (bearer token for OpenAI-shaped SDKs,
`x-api-key` for Anthropic), and follows whichever of `Authorization` or
`X-Api-Key` the client really sends. Override it for anything else. A header you
pass is always used as given, whatever the client sends:

```python
guard.set_keys("myprovider", [k1, k2], header=("X-Api-Key", "{key}"))
```

Rotation spreads load across keys; it does not raise parry's own limiter. If you
also call `set_rate_limit`, set it to the combined capacity of all keys.

## Pricing

The built-in table covers current OpenAI and Anthropic models (`parry pricing`
prints it). Dated snapshots and fine-tunes resolve to their family:
`gpt-4o-2024-08-06` uses `gpt-4o` pricing, and `ft:gpt-4o-mini:acme::x` uses
`gpt-4o-mini`. Bedrock-style ids such as `anthropic.claude-opus-5-5` work too.

```python
guard.set_pricing("my-finetune", input_per_million=3.0, output_per_million=12.0)
guard.set_pricing("gpt-4o", input_per_million=2.0, output_per_million=8.0)  # negotiated rate
```

An override only beats a more specific built-in row if it is at least as
specific. Overriding `gpt-4o` does not reprice `gpt-4o-mini`.

A model also has limits: its maximum output tokens and its context window.
Strict budgets use the maximum output to bound a call that sets no
`max_tokens`. Set them with the price:

```python
guard.set_pricing("my-finetune", 3.0, 12.0, max_output_tokens=16_384, context_window=128_000)
```

Passing either limit replaces both limits for that model, so a fine-tune never
inherits another model's context window.

**Loading prices from a file.** `guard.load_pricing(path)` reads a JSON file and
returns the number of rows loaded. The file is either parry's own format or a
copy of LiteLLM's `model_prices_and_context_window.json`:

```json
{"parry_pricing": 1, "models": {"my-finetune": {
  "input_per_million": 3.0, "output_per_million": 12.0,
  "max_output_tokens": 16384, "context_window": 128000}}}
```

These rows beat the built-in table. Optional keys in parry's format are
`cached_input_per_million`, `cache_write_5m_per_million`,
`cache_write_1h_per_million`, `batch_multiplier` and `provider`. A missing or invalid file raises
`ValueError`. Set `PARRY_PRICING=/path/prices.json` and every guard loads the
file when it is created. A bad file there logs a warning and the built-in table
stays. This lets a price change land without a parry release.

**Refreshing prices.** `Parry(pricing_refresh="daily")` starts a background
thread that downloads LiteLLM's price list over HTTPS, caches it at
`pricing_cache`, and checks again every 24 hours. It is off by default, so
parry makes no network call unless you ask for it. Refreshed rows beat the generated part of the built-in table and lose to its
hand-checked rows on a tie. `set_pricing`, `load_pricing` and `PARRY_PRICING`
beat both. A failed download logs one warning and leaves the current prices in
place. `PARRY_DISABLE` stops the download.

What the recorded cost includes:
- OpenAI: `prompt_tokens` and `completion_tokens` at standard short-context
  rates. Cached-input discounts, batch and flex tiers are not modelled, so
  the recorded cost is an upper bound.
- Anthropic: prompt-cache writes count at 1.25× and cache reads at 0.1× the
  input price, matching Anthropic's billing.
- Streams that don't report usage (OpenAI without
  `stream_options={"include_usage": True}`) are estimated with tiktoken and
  counted in `stats.estimated_requests`.

## Budget

`max_cost_usd` is checked **before** every call that isn't cached. parry
estimates the prompt's input cost with tiktoken and refuses the call if
`spent + estimate` would exceed the limit. In the default reserve mode, the call
that crosses the line (because of its output) is allowed to finish (see
[Budget modes](#budget-modes) for strict mode); every call after it raises
`parry.BudgetExceeded`. Cache hits are free and are always served.

The budget covers the guard's session. `guard.reset_stats()` restarts it.

**Concurrent calls can't share one headroom.** Each admitted call *holds* its
worst-case cost — the prompt estimate plus `max_tokens` of output (or
`max_completion_tokens` / `max_output_tokens`) — against both its scope budget
and `max_cost_usd` until the call is accounted. The check and the hold are one
atomic step, so fifty threads (or asyncio tasks) can't all pass on the same
remaining dollars. The hold is released when the call is billed, when it fails,
and when an abandoned stream is garbage-collected. A call with no `max_tokens`
holds its prompt estimate plus `guard.budget_default_output_tokens` of output
(4096 by default; raise it for long-output or reasoning models). A stream's
hold grows with its output.

Admission itself is unchanged: a call is let in when its *prompt* fits, so a
lone call with a generous `max_tokens` still runs exactly as before. Holds only
change what concurrent calls see. `BudgetExceeded.spent_usd` includes what
in-flight calls hold. To hold only the prompt estimate (looser: concurrent
calls can then overshoot by their output), set
`guard.budget_reserve_output = False`.

### Per-tenant budgets that reset on their own

`max_cost_usd` is one cap for the whole guard. For a multi-tenant app you want a
cap *per* tenant, and often one that resets every day or hour by itself:

```python
guard.set_budget("acme", 50.0, period="day")     # $50/day for this tenant
guard.set_budget("globex", 5.0, period="hour")   # $5/hour for that one
guard.set_budget("trial-user", 0.25)             # a one-off cap, no reset

with guard.scope("acme"):            # calls in here count against "acme"
    client.chat.completions.create(...)

guard.budget_remaining("acme")       # dollars left in the current window
guard.remove_budget("trial-user")    # drop a scope's cap
```

A scope's budget is checked **and** the guard-wide `max_cost_usd` is checked —
a call must fit both. Calls made with no active scope are subject only to
`max_cost_usd`. `period` is `"minute"`, `"hour"`, `"day"` or a number of
seconds; the window resets automatically the first time a call lands after it
elapses (it uses a monotonic clock, so a system-clock change can't skip or
reopen a window). `guard.scope(...)` is backed by a `ContextVar`, so it is
nestable and safe across threads and async tasks.

### Stopping a runaway stream mid-generation

The pre-call budget check can't see a stream that starts cheap and then runs
away. parry also checks the budget **during** a stream: as output accumulates it
estimates the spend and raises `parry.BudgetExceeded` from the iterator the
moment the limit is crossed, so a loop that is printing tokens stops there
instead of after the whole (billable) response arrives. parry also closes the
HTTP response at that point, so the provider stops generating — and billing —
output nobody will read. It applies to any guard with a budget (`max_cost_usd`
or a scope). Turn it off with `guard.enforce_stream_budget = False`.

The running estimate tokenizes only the text added since the last check, so it
stays cheap on very long streams; it errs a few percent high, the safe
direction for a budget.

### Charging paid tools against the budget

Agents spend money on more than model calls — a web search or a code-execution
tool has a price too. Count it against the same budget:

```python
guard.record_tool(0.004)                      # a tool that already ran
guard.record_tool(0.01, scope="acme")         # against a tenant's budget

# or reserve before, settle after (so a concurrent call sees it as committed):
res = guard.reserve_tool(0.05, scope="acme")
try:
    price = run_paid_tool()
    res.settle(price)                          # the real cost
except Exception:
    res.release()                              # cancel, charge nothing

with guard.reserve_tool(0.05):                 # context manager: settles the
    run_paid_tool()                            # reserved amount, releases on error
```

For a function, the decorator does this for you, and can hand the agent a readable
refusal instead of an exception. See [Paid tools](agents.md#paid-tools):

```python
@guard.tool(cost=0.05, on_denied="return")
def run_paid_tool(): ...
```

Tool spend counts toward both the scope budget and `max_cost_usd`, and shows up
as `stats.tool_cost_usd`. `reserve_tool` / `record_tool` raise `BudgetExceeded`
if the charge wouldn't fit.

### Budget modes

Every budget scope, and the guard-wide `max_cost_usd`, has a mode:

- `"reserve"` (default): a call is admitted when its prompt fits, and it holds
  its prompt plus its output allowance while it runs. Spend can pass the limit
  by at most one call's output per concurrent call.
- `"strict"`: a call is admitted only if its prompt plus its worst-case output
  fits. Spend never passes the limit, apart from the error in parry's local
  prompt-token count.

```python
guard = Parry(max_cost_usd=10, budget_mode="strict")
guard.set_budget("acme", 50.0, period="day", mode="strict")
guard.set_budget("acme", 80.0)          # no mode=: acme stays strict
```

`set_budget()` without `mode=` keeps the stored mode, so raising a limit never
weakens a strict scope. To make a strict scope reserve again, pass
`mode="reserve"`. Under a strict scope parry sets the request's output cap
(`max_completion_tokens` for OpenAI chat, `max_tokens` for Anthropic and
OpenAI-compatible SDKs, `max_output_tokens` for Responses) when the call has
none. A call with no cap, for a model whose maximum output parry doesn't know,
raises `parry.UnboundedOutput`.

`clamp_max_tokens=True` lowers a call's cap to what the budget can still afford
instead of refusing the call (at least 16 tokens must fit). `stats.clamped_requests`
counts these.

[Budget correctness](budget-correctness.md) states each bound exactly, lists the
known exceptions, and names the test that pins each one.

### Nested budgets and runs

`parent=` links a scope to another. A call is checked against, and charged to,
the scope, its parent, and so on up the chain (8 levels at most) in one atomic
step:

```python
guard.set_budget("org", 500.0, period="day")
guard.set_budget("acme", 50.0, period="day", parent="org")   # parent must exist
guard.set_budget("acme", 60.0, parent="")                    # "" removes the link
```

`guard.run(budget)` opens an ephemeral scope for one agent run. Its parent is
the active scope, if that scope has a budget:

```python
with guard.scope("acme"):
    with guard.run(2.0) as run:         # also async: `async with guard.run(2.0)`
        agent.work()
    print(run.spent, run.remaining)
```

A run is a ceiling and not a carve-out: it can't spend more than its parent has
left, and its budget is not reserved out of the parent's. It expires after
`run_ttl` idle seconds (`guard.run(2.0, ttl=600)` overrides it per run). To
spend from the same run in another process, pass `run.id` along and join with
`guard.run(join=run_id)`. Both guards must share a `state=`.

A run is in reserve mode unless a scope above it is strict. `guard.run(2.0,
mode="strict")` holds the run itself to its limit. A run that saw no call for
`ttl` seconds has expired, and the next call under it raises
`parry.RunLimitExceeded` with `reason="expired"`, since nothing is left to check
it against. `run.agent(name, max_usd=...)` splits a run by agent: see
[Spend per agent](agents.md#spend-per-agent).

A run can also stop on something other than money:

```python
with guard.run(2.0, max_calls=40, max_seconds=300) as run:
    agent.work()                        # raises parry.RunLimitExceeded
    print(run.calls_remaining, run.seconds_remaining)
```

Every guarded call counts, cache hits included, because a loop answered from the
cache is still a loop. Retries don't count. The limits are checked before a
call, so one already in flight finishes. Workers that join the run share its
limits, and calls in a scope or run nested inside it count too. The error has
`run_id`, `reason` (`"max_calls"` or `"max_seconds"`) and `limit`, and is not a
`BudgetExceeded`.

### Budget alerts

```python
guard.add_budget_alert(lambda a: notify(f"{a.scope}: {a.spent_usd:.2f} of {a.limit_usd:.2f}"))
guard.add_budget_alert(thresholds=[0.8], scope="acme")     # no callback: logs a warning
```

An alert fires right after the call that takes a budget past 50%, 75% or 90%
(`thresholds=` changes them). It watches every budget unless you name a
`scope`; `a.scope` is `None` for `max_cost_usd`. Each threshold fires once per
period and per process, so four workers on one shared budget can each report
it. The callback runs on the thread that made the call: keep it short. If it
raises, parry logs the error. `guard.remove_budget_alerts()` drops them all.

### Exact token counts

parry counts a prompt locally. That is close for text and loose for images,
files and tool definitions. `Parry(exact_tokens="near_limit")` asks the
provider's token-count endpoint (Anthropic `count_tokens`, OpenAI Responses
`input_tokens`) instead, only when the answer can change the decision: the call
carries tools or media, or its cost is within 20% of a budget or a
tokens-per-minute limit. The count is a request of its own. parry doesn't bill
or cache it, and if it fails parry keeps the local estimate.
`stats.exact_token_counts` counts them.

A call under a strict budget does this near its limit even when the option is off,
because the count is what the strict bound rests on.

### Stopping a loop

An agent stuck in a loop can spend a lot before it reaches a budget. The loop
breaker stops it earlier:

```python
guard.set_circuit(max_identical_calls=5, window=300)         # the same request, 6th time
guard.set_circuit("acme", max_consecutive_errors=10, cooldown=60)
```

`max_identical_calls`: once a request has been sent that many times inside
`window` seconds, the next identical one raises `parry.LoopDetected`. Cache
hits count.
`max_consecutive_errors`: after that many provider errors in a row, every call
raises for `cooldown` seconds. Then one call is let through. If it succeeds the
circuit closes, and if it fails the circuit stays open. Errors parry raises
itself (budget, rate limit) don't count.
`scope=None` sets the default rule, and a scope's own rule replaces it
entirely. `guard.remove_circuit(scope)` drops a rule and
`guard.reset_circuit(scope)` clears what has been counted. The state is per
process. `LoopDetected` has `scope`, `reason` (`"identical_calls"` or
`"consecutive_errors"`), `count` and `limit`. It is not a `BudgetExceeded`.

## Retry

parry retries `RateLimitError` (429), timeouts, connection errors, 408, 409,
425, overload (529) and every 5xx. It never retries 400, 401, 403, 404 or 422.
It waits `retry_base_delay × 2^(attempt-1)` with equal jitter, capped at
`retry_max_delay`. When the server sends `retry-after-ms` or `retry-after`,
that value is used instead, capped at the same limit.

Errors that waiting can't fix are never retried, by parry or by the SDK of a
wrapped client: an account out of credit, a spend cap, a disabled billing
account, or a used-up Gemini daily quota, even though they arrive as a 429.
When Gemini names a delay in the error body, parry waits that long.

**SDK retries never multiply with parry's.** The OpenAI and Anthropic SDKs
(and the OpenAI-shaped groq / together SDKs) retry twice by default
(`max_retries=2`), inside each of parry's attempts. `max_attempts` is therefore
a cap on **total HTTP attempts**.

On a wrapped client (`guard.wrap(client)`) parry sees each attempt, does the
retrying itself and stops at `max(max_attempts, max_retries + 1)`. Each attempt
uses the next pooled key, and a strict budget must have room for a retry after a
timeout that may have been billed. With `install()` alone parry makes `max(max_attempts, max_retries + 1)
// (max_retries + 1)` attempts of its own (at least one). With the defaults
that is one parry attempt of up to three SDK tries — 3 requests, not
`3 × 3 = 9` — and a client's own `max_retries` is never cut short.

| Client `max_retries` | `max_attempts` | Requests at most |
|---|---|---|
| `0` | `3` | 3 (parry retries) |
| `2` (SDK default) | `3` | 3 (the SDK retries) |
| `2` | `6` | 6 (2 parry × 3 SDK) |
| `5` | `3` | 6 (the SDK's setting wins) |

To let parry own every retry (consistent policy, key rotation on each 429,
counted in `stats.retries`), wrap the client, or create it with `max_retries=0`. To keep only
the SDK's retries, set `retry=False`.

## Caching

The cache key is a blake3 hash of:

- the provider, the endpoint and the client's `base_url`, so OpenAI, Azure
  and a local server never share entries
- every request field **except** `stream`, `stream_options`, `timeout`,
  `extra_headers`, `user`, `metadata`, `store`, `service_tier`,
  `safety_identifier`, `prompt_cache_key`, `prompt_cache_retention` and
  `background`. `extra_body`, `extra_query` and `betas` **are** part of the
  key, because they carry parameters that change the answer.

The request JSON is canonicalised first: object keys are sorted. Strings are
kept exactly, whitespace included, so `stop=["\n"]` and `stop=["\n\n"]` are
different requests. Changing `temperature`, `response_format`,
`system`, `tools`, `max_tokens` or anything else semantic is a cache miss.

Not cached: streaming requests (they never *read* the cache), Responses API
calls with `background=True`, responses that are not `completed`, and
Anthropic `pause_turn` responses.

**Requests that ask for varied answers.** Today parry caches these too: with
`temperature` above 0 and no `seed`, or `n` above 1, a repeat returns the first
answer. parry 2.0 will stop caching them, and 1.5 warns when it caches one. Pass
`cache="always"` to keep caching them. Requests that leave `temperature` unset
are cached in 2.0 as well.

When a text-only stream runs to completion, parry rebuilds the full response
and caches it, so the next identical **non-streaming** call is a hit.

**Identical concurrent misses make one call.** When several identical requests
miss at the same time — a burst of users asking the same thing, or a fan-out
that repeats a prompt — the first is sent and the others wait for its response,
then are served from the cache (`stats.coalesced` counts them). If that call
fails or its response can't be cached, the waiters go ahead on their own, so a
failure is never serialised behind another. Works across threads and asyncio
tasks; turn it off with `Parry(coalesce=False)`.

**Memory is bounded twice.** `cache_size` caps the number of entries and
`cache_max_bytes` (256 MiB by default) caps their total size, so a run of very
large responses can't use gigabytes. Small responses only ever meet the entry
limit.

## Sharing budgets and rate limits across processes

A web app runs several workers, often on several hosts. With in-process state
each one has its own `max_cost_usd`, tenant budgets and 500-RPM bucket, so the
real limits are multiplied by the worker count. Point every guard at one store
instead:

```python
# every process on one host
parry.install(state="sqlite:///var/lib/myapp/parry-state.db", max_cost_usd=50,
              budget_period="day")

# every process on every host  (pip install "llm-parry[redis]")
parry.install(state="redis://redis.internal:6379/0", max_cost_usd=50,
              budget_period="day")
```

With a shared `state`:

- **Budgets are shared.** `max_cost_usd`, every `set_budget(...)` scope and
  paid-tool spend count calls from all processes. Checking a call and holding
  its worst-case cost is one atomic step in the store (one SQLite
  `BEGIN IMMEDIATE` transaction, or one Redis Lua script), so workers can't
  overshoot together.
- **Rate limits are shared.** Each `provider:model` has one bucket (GCRA, the
  same rules as the in-process limiter) for every process. Rules still come
  from each process's `set_rate_limit(...)` calls, so configure them the same
  way everywhere.
- **Spend survives restarts.** Re-running `set_budget(...)` at startup updates
  the limit and keeps what was spent. `reset_stats()` only resets this
  process's counters; `guard.reset_budgets()` zeroes every budget for every
  process.
- **Windows align to UTC.** `budget_period="day"` (or a scope's `period=`)
  resets at 00:00 UTC, so every process agrees when a window starts.
- **Crashed workers don't pin budget.** A call's hold is a lease that expires
  after 15 minutes if it is never settled.
- **The store must be reachable.** If it isn't, the call is refused with
  `parry.StateUnavailable` before anything is sent (fail closed). Charging a
  call that already ran only logs a warning.

Each guarded call costs a few store round trips (admit, rate-limit slot,
settle): well under a millisecond with SQLite on local disk, about one network
round trip each with Redis. Unscoped calls on a guard with no `max_cost_usd`
skip the budget round trips entirely. SQLite needs a local disk (its locking
is unreliable on network file systems); use Redis for several hosts. Keys in
Redis share the `{parry}:` hash tag, so it also works on Redis Cluster; give
each application its own prefix with `RedisState(client, prefix="{myapp}:")`.

The response cache is separate. `storage="parry.db"` shares it between
processes on one host; `guard.set_cache("redis", url=...)` shares it across
hosts. A Redis cache outage is a cache miss, never an error.

### Per-tenant cache isolation

Identical requests share a cache entry across scopes by default. For a
multi-tenant app that must keep tenants fully apart (no shared answers, and no
timing side channel), partition the cache by scope:

```python
parry.install(cache_partition="scope")
```

A run is not a tenant: runs for the same tenant share entries, and so do runs
opened under no scope. A run another process joins shares with its tenant when the
tenant has a budget. Otherwise parry can't tell whose it is, and it shares with
nobody.

This becomes the default in 2.0. Until then parry warns when a call under a scope
uses the shared cache. Passing `cache_partition=None` yourself keeps one shared
cache, now and in 2.0.

## Persistence

```python
parry.install(storage="parry.db")     # or guard.storage("parry.db")
guard.set_cache("sqlite", path="parry.db")
guard.set_cache("memory")             # back to memory only
```

The SQLite file holds cache entries (with their TTL) and one ledger row per
call. `guard.stats.today_cost_usd` and `lifetime_cost_usd` come from it. Run
`parry stats --db parry.db` for a report.

Writes are **batched in the background** so a call never waits on a disk
commit: cache entries and ledger rows are queued and committed together about
every 50 ms (WAL mode, `synchronous=NORMAL`). The guard always reads its own
writes. Other processes — `parry stats --db`, the dashboard — see them within
that interval; everything queued is flushed at interpreter exit, on
`parry.uninstall()` and when a `with guard:` block ends. Call `guard.flush()`
when another process must see them immediately.

## Stats

```python
s = guard.stats          # or parry.stats() for the active guard
s.cache_hits, s.cache_misses, s.cache_hit_rate, s.tokens_cached, s.cost_saved_usd
s.total_cost_usd, s.input_tokens, s.output_tokens, s.by_model
s.requests_blocked, s.rate_limit_rejections, s.budget_rejections, s.retries, s.errors
s.unpriced_requests, s.estimated_requests, s.tool_cost_usd, s.today_cost_usd, s.lifetime_cost_usd
s.clamped_requests, s.exact_token_counts, s.loops_detected, s.run_limit_stops
s.reasoning_tokens, s.reasoning_exhausted
print(s.summary())
```

`clamped_requests` counts calls whose `max_tokens` parry lowered to fit a strict
budget, `exact_token_counts` counts prompts the provider counted, and
`loops_detected` counts calls the loop breaker stopped. Observers get the same
detail per call: `CallEvent.clamped_max_tokens` is the cap parry lowered the
request to, or `None`.

`reasoning_tokens` is the part of `output_tokens` a reasoning model spent
thinking, when the provider reports it (OpenAI, Anthropic, Gemini). It is already
in the cost. `reasoning_exhausted` counts answers that came back empty because
reasoning used the whole output allowance. You pay for those in full, so
`guard.doctor()` warns about them; raise `max_tokens` or lower the reasoning effort.
`CallEvent.reasoning_exhausted` marks the call.

For a persisted ledger, `parry doctor --db parry.db` prints plain-language
findings, and `parry stats --serve --db parry.db` opens a small read-only
dashboard (spend, per-model totals, the doctor's findings) at
`http://127.0.0.1:8787`. It uses only the standard library, binds to localhost,
and serves aggregates only — never request or response content. It's a local
developer view, not a hosted service; set `--host` / `--port` to change where it
listens.

## Keeping PII off disk

parry's persistent cache (`storage=...`) writes response bodies to the SQLite
file. Turn on redaction and any response — or request — that matches a PII
pattern is cached **in memory for the process but never written to disk**, so
personal data isn't persisted:

```python
guard.set_redaction()                                  # default detectors
guard.set_redaction(patterns=["email", "ssn"])         # only these
guard.set_redaction(extra={"account": r"ACCT-\d+"})    # add your own
guard.set_redaction(False)                             # off
```

Defaults detect email, SSN, credit card, phone, IPv4 and `sk-/pk-/rk-` keys.
Patterns are intentionally broad — a false positive only means "don't persist",
the safe direction. What is sent to the provider and returned to the caller is
untouched; the in-memory cache still serves the session; `stats.pii_redacted`
counts the responses kept off disk. (With no `storage`, nothing is persisted
anyway, so there is nothing to redact.)

The `Redactor` is also a standalone utility if you want to scrub text yourself —
parry never rewrites provider payloads for you:

```python
from parry import Redactor
clean, hits = Redactor().redact("ping me at a@b.com")   # ("ping me at [REDACTED:email]", 1)
```

## Logging

parry logs to the `parry` logger. At `DEBUG` it logs one line per call with
the model, token counts, cost and cache hits. Request and response bodies are
never logged at any level.

```python
logging.getLogger("parry").setLevel(logging.DEBUG)
```

## Kill switch

Set `PARRY_DISABLE=1` (or `true` / `yes` / `on`) to take parry out of the
request path without a code change: every hooked SDK call, wrapped client,
framework callback and the LiteLLM shim pass straight through — no cache, rate
limits, budgets, retries or accounting. It is read on every call, so flipping
it at runtime works too, and `install()` logs a warning while it is set.

## Failure modes

| Situation | What parry does |
|---|---|
| Model missing from the pricing table | records the call at $0, logs one warning per model, counts `unpriced_requests`. The budget can't see that spend; use `set_pricing` |
| Rate limit exhausted | `"wait"`: sleeps, then raises `parry.RateLimited` after `max_wait`. `"raise"`: raises at once |
| Budget reached | raises `parry.BudgetExceeded` before sending |
| Strict budget and the call has no output bound | raises `parry.UnboundedOutput` (a `BudgetExceeded`) before sending |
| Loop breaker tripped | raises `parry.LoopDetected` before sending |
| Run out of calls or time | raises `parry.RunLimitExceeded` before sending |
| Shared `state` store fails after the response arrived | keeps the charge in memory and settles it before the next call. If the store took it but its answer was lost, it is charged twice. Charges still queued when the process exits are lost, with a warning on `guard.close()` |
| SQLite file corrupt, locked or read-only | logs a warning and continues in memory |
| Shared `state` store unreachable | refuses the call with `parry.StateUnavailable` before sending it |
| Redis cache unreachable | logs one warning; treats lookups as misses |
| Cached entry no longer matches the SDK's types (after an SDK upgrade) | drops the entry and treats the call as a miss |
| Request contains something that can't be hashed | skips the cache for that call; everything else still applies |
| parry's own bookkeeping raises | logs a warning; your response is still returned |
| SDK not installed | `install()` skips it |
| SDK installed but not hookable | logs a warning; `install(strict=True)` raises `parry.NotGuarded` |
| Retries exhausted | re-raises the SDK's last exception unchanged |

## Helper methods and responses parry can't read

- `chat.completions.parse(...)`, `responses.parse(...)` and Anthropic's
  `messages.parse(...)`: rate limits, budgets and cost tracking apply. They are
  never cached, because their results hold your own classes.
- Anthropic's `messages.stream(...)` helper: the budget is checked when you
  call it, and the call is billed from the stream's final message when its
  `with` block exits. OpenAI's `.stream(...)` helpers go through `create()`, so
  they are covered like `create(stream=True)`. Helpers are not cached, and
  mid-stream budget enforcement doesn't apply to them.
- `.with_streaming_response`, and `create(stream=True)` through
  `.with_raw_response`: parry never sees these bodies, so it charges the worst
  case it reserved (the prompt estimate plus `max_tokens` of output) and marks
  the cost as estimated. Set `max_tokens` on these calls; without it only the
  prompt is charged.

## What isn't intercepted

- batches, files, images and audio
- embeddings, unless the client is wrapped or uses `parry.http_client()`
