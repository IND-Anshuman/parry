# parry: a Rust-core Python library for caching, rate limits and a spending cap on LLM calls

*It hooks the OpenAI, Anthropic and other SDKs you already use and does the per-call work in Rust through PyO3. This post covers what it does and where it falls short.*

![parry: caching, rate limits and a spending cap for LLM calls in Python](images/01-cover.png)

Say you're tuning prompts for an eval script with two hundred test cases. You reword one prompt and run the script again, and it sends all two hundred requests. You pay for all of them, although 199 are byte-for-byte the same as last time.

Or you start a batch job over a few thousand documents before lunch and come back to a traceback: a 429 from the provider, raised somewhere in the middle, with no record of what finished. Or an agent gets stuck in a loop of tool calls that cost a few cents each, and nothing in your code knows how much it has spent.

Each of these is easy to fix once. The trouble is that every project fixes them again by hand, usually in the same shape:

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

The bugs in that loop are easy to spot. It checks the budget after the money is gone, it retries a 429 that means "out of quota" as if waiting would help, and its prices are wrong the day a provider changes them. I wrote parry so this code could live in one tested library instead of in every script.

## What parry is

parry is a Python library. You install it with `pip install llm-parry` and add one line:

```python
import parry
import openai

parry.install(max_cost_usd=10)

client = openai.OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
)

print(parry.stats())
```

From then on that call is cached, rate-limited, metered against a $10 cap and retried on transient failures. Your call sites stay as they are, and you keep the official SDK objects and response types.

`install()` replaces the `create` methods on the SDK's resource classes with a thin hook. Each call goes through the same steps: look in the cache, check the budget, wait for a rate-limit slot, make the real call (with retries), record the cost and store the result. If you'd rather not patch anything globally, `parry.wrap(client)` guards a single client, and `with guard:` guards one block of code.

![The six steps parry runs on every guarded call](images/02-pipeline.png)

It supports OpenAI (including the Responses API), Anthropic, Groq, Together, Mistral, Google Gen AI, Ollama, Cohere's v2 client and AWS Bedrock's `converse`, and it has integrations for LangChain and LlamaIndex.

## The Rust core

Every guarded call does the same bookkeeping. It canonicalises the request, hashes it, looks it up in the cache, counts tokens for the cost estimate, takes a rate-limit slot and works out the cost. Because that runs on every call, it lives in a Rust extension of about 2,500 lines, exposed to Python through PyO3. The Python side, about 7,400 lines, hooks the SDKs and runs the steps in order.

![The Python layer and the Rust core, with the crates the core uses](images/03-rust-core.png)

Most of the Rust side is well-known crates:

- `blake3` hashes the canonicalised request JSON into the cache key.
- `moka` is the cache, bounded by entry count and by memory, with a TTL per entry.
- `governor` provides the token buckets for requests and tokens per minute.
- `tiktoken-rs` counts tokens for the budget estimate. OpenAI models get their real encoding; other providers' models get an approximation.

The pricing table is generated into Rust source and compiled in. Hashing, token counting and rate-limit waits release the GIL, so other Python threads keep running meanwhile. The package has no Python dependencies of its own, and the wheels use the stable ABI (abi3), so one wheel per platform covers Python 3.10 to 3.14 and `pip install` needs no Rust toolchain.

An LLM call takes hundreds of milliseconds, and Rust doesn't shorten that. It keeps parry's own overhead in the tens of microseconds with every feature on. The numbers are further down.

## Four situations

### You keep re-running the same prompts

This is the eval script from the start of the post. With parry installed, a repeated request comes from an in-memory cache (10,000 entries and a one-hour expiry by default). It never reaches the network, so it costs nothing and returns in microseconds.

The match has to be exact. The cache key is a hash of the provider, the endpoint, the client's base URL and every request field that can change the answer, so a different `temperature`, system prompt, tool list or `max_tokens` is a miss. Fields that can't change the output, like `timeout` or `user`, stay out of the key.

I ran that scenario as a demo. It used the real OpenAI SDK pointed at a local fake server, so no API key was involved: 200 support-ticket cases on `gpt-4o-mini`, with `gpt-4o` grading every 20th answer, run twice with one case edited in between. The fake server also returned one 429 on purpose. This is what `parry.get_guard().stats.summary()` printed at the end:

```
requests        420
cache           209 hits / 211 misses (50%), 45079 tokens and $0.0216 saved
spend           $0.0217 this session (32850 in / 12660 out tokens)
rate limiting   0 delayed, 0 rejected
retries         1   budget stops 0
  openai:gpt-4o-mini                          201 req  $0.0119
  openai:gpt-4o                                10 req  $0.009737
```

The second run sent one request, for the edited case, and the other 209 calls came from the cache. parry retried the 429 without the script noticing. The dollar amounts are small because `gpt-4o-mini` is cheap; what matters is that the second run paid for one call instead of 210.

![Run 1 sends 210 calls to the API; run 2 sends 1 and serves 209 from the cache](images/04-eval-rerun.png)

### A batch job keeps hitting 429s

parry keeps a token bucket per `provider:model`. The defaults follow the providers' published tier-1 limits, and you can set your own:

```python
guard = parry.get_guard()
guard.set_rate_limit("gpt-4o-mini", requests_per_minute=500, tokens_per_minute=200_000)
```

The bucket spaces requests out before the provider has to reject them. When a 429 happens anyway, parry retries with exponential backoff and jitter and honours the `Retry-After` header if the provider sends one. Timeouts, connection errors, 5xx responses and overload errors get the same treatment.

A 400, 401, 403 or 404 fails at once, because sending it again won't help. Since 1.1 the same goes for a 429 that means you're out of quota or have hit your spend limit: parry raises it immediately instead of backing off and trying again.

### An agent that won't stop spending

parry checks `max_cost_usd` before each call that isn't served from the cache. It estimates the cost of the prompt, and if what you've spent plus that estimate would go over the limit, the call isn't sent and you get `parry.BudgetExceeded`:

```python
parry.install(max_cost_usd=5)

try:
    run_agent(task)
except parry.BudgetExceeded as e:
    print(f"Stopped at ${e.spent_usd:.2f}")
```

parry can't know in advance how long an answer will be, so the call that crosses the limit because of its output is allowed to finish, and every call after it is refused. You can overshoot by at most one call's output.

![Illustration: total spend climbs toward a $5 cap; call 8 is allowed to finish over the cap and call 9 is refused](images/05-budget.png)

With concurrency, ten async tasks could check the budget at the same moment, all see the same $0.50 of room, and all go ahead. To stop that, each call in flight reserves its worst-case cost: the prompt estimate plus `max_tokens` of output, or 4,096 tokens of output if you didn't set `max_tokens`. The check and the reservation are one atomic step, and the reservation is released when the call is billed or fails.

### Several workers, one budget

A budget that lives in one process doesn't help much when you run eight web workers on three machines. parry can keep the shared state in Redis or in a SQLite file, and then budgets and rate limits apply across all of them:

```python
from parry import Parry

guard = Parry(max_cost_usd=200, state="redis://localhost:6379/0")
guard.set_budget("acme", 50.0, period="day")   # this customer gets $50 a day
parry.install(guard)

with guard.scope("acme"):
    client.chat.completions.create(...)
```

A call inside a scope has to fit both that scope's budget and the global cap, and scopes reset on their own when the period ends. If a worker crashes mid-call, its reservation expires, so the budget isn't blocked forever. If your customers mustn't share cached answers, `cache_partition="scope"` keeps each scope's cache entries apart.

## What it costs at runtime

I measured the overhead with the real OpenAI SDK talking to an in-memory HTTP transport. No network is involved, so the difference between the rows is parry's own work:

![Median time per call: 604 µs plain, 669 µs through parry on a cache miss, 10 µs on a cache hit](images/06-overhead.png)

That's a release build on Linux x86_64 with Python 3.13 and openai 2.54.0, taking the median of 5 batches of 1,000 calls. The script is `benches/overhead_bench.py` in the repository if you want to run it on your own machine.

## What parry doesn't do

parry isn't a gateway. It runs inside your process, and it doesn't route requests between providers, fall back to a second model when one is down, or manage keys centrally. If you need those, use LiteLLM's proxy or a hosted gateway. parry can sit under LiteLLM's Python library, and the docs show how.

The cache ignores randomness. Two identical requests get the same answer even at `temperature=1`. For evals and repeated pipelines that's what you want, and for sampling it's wrong. Turn the cache off with `parry.install(cache=False)`, or skip it for one block with `with parry.bypass():`.

Costs come from a price table. parry ships one, and `guard.set_pricing(...)` adds prices for fine-tunes and anything missing. When a model has no price and a budget is set, parry refuses the call with `parry.UnpricedModel` instead of counting it as $0. I chose that on purpose, but it means you'll hit the error with new or uncommon models until they're priced. Cohere models are in that state today.

The budget check uses an estimate. Before a call, parry only has a token estimate of the prompt, because the real count comes back with the response. The cost it records after the call uses the usage numbers the provider returns.

It's Python only. There's no TypeScript or Go version, and the roadmap starts one only if enough people ask for it.

It patches SDK classes. That's how it needs no configuration, and it's also the weak point, because a new SDK release can move a method. Since 1.1, `install()` logs a warning when it can't hook an installed SDK, instead of quietly leaving its calls unguarded, and CI runs the tests against the current releases of nine provider SDKs to catch that kind of breakage early.

It's young. parry 1.0 shipped in December 2026, and I'm the only maintainer so far. The repository's `GOVERNANCE.md` sets out how decisions are made and how someone becomes a maintainer, because a library in your call path shouldn't depend on one person. Today it still does.

## What changed in 1.1

Version 1.1 was mostly groundwork. Every supported provider is now tested against its real SDK instead of only against fakes, and that turned up real bugs: Cohere's v2 client had never been guarded at all, and its async streaming broke under parry. Both are fixed. The release also fixes a security issue where, with key rotation on, an Anthropic client could send its own key alongside the rotated one.

Releases are now signed with build provenance that you can check with `gh attestation verify`. The format that workers share through Redis or SQLite is documented as a versioned protocol, with a conformance suite.

The roadmap is public in `ROADMAP.md`, and the next release is about budget accuracy. Part of that is syncing the price table from LiteLLM's published price list, so new models get prices without waiting for a parry release.

If you call LLM APIs from Python and have written that retry-and-cache loop more than once, try parry on one script:

```bash
pip install llm-parry
```

- Code: https://github.com/IND-Anshuman/parry
- Docs: https://www.anshumanbuilds.dev/parry/

Bug reports are welcome, and so are pull requests that fix a wrong price in the table.
