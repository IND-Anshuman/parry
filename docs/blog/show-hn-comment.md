Title (80 characters, HN's limit):

Show HN: Parry – Rust-backed caching, rate limits and spend caps for Python LLMs

URL: https://github.com/IND-Anshuman/parry

First comment (plain text: HN renders only *italics* and lines indented by two spaces as code):

Hi HN. parry is a Python library that sits under the OpenAI, Anthropic and other LLM SDKs. It adds response caching, per-model rate limits, retries with backoff, cost tracking and a hard budget, and you keep your existing call sites:

  import parry
  parry.install(max_cost_usd=10)
  # every client.chat.completions.create(...) after this is guarded

I built it because I kept writing the same loop around every script: a dict for a cache, a sleep for rate limits, a try/except for 429s, and a running total of spend that I only checked after the money was gone.

install() replaces the create methods on the SDK resource classes with a hook, which is monkeypatching. If you'd rather not touch globals, parry.wrap(client) guards a single client. Since 1.1, install() logs a warning when it can't hook an installed SDK, and CI runs against the current releases of nine provider SDKs, so a method that moves in a new SDK release should show up as a failing test before it shows up in your app.

The per-call bookkeeping is a Rust extension built with PyO3, about 2,500 lines next to about 7,400 lines of Python. It uses blake3 for the cache key, moka for the cache, governor for the token buckets and tiktoken-rs for token estimates, and it releases the GIL while it hashes, counts tokens and waits. Rust doesn't speed up the LLM call itself. It keeps parry's own overhead small: in the repo's benchmark (real OpenAI SDK, in-memory transport), a cache miss adds about 65 µs and a cache hit returns in about 10 µs.

What it doesn't do:

- It isn't a gateway. There's no routing, provider fallback or central key management. Budgets and rate limits can be shared across processes and hosts through Redis or SQLite.
- Identical requests get the same cached answer even at temperature=1. If you're sampling, turn the cache off with cache=False or parry.bypass().
- The budget is checked before each call from an estimate, so the one call that crosses the limit is allowed to finish. Its output length isn't known in advance.
- With a budget set, a model with no price raises UnpricedModel instead of being counted as $0. Cohere models are in that state until their prices are added.
- It's Python only and young (1.0 shipped this month), and I'm the only maintainer so far.

I'd most like feedback on two things: whether the budget behaviour matches what you'd expect from a "hard cap", and which provider or SDK surface you'd need before you tried it.

Longer write-up with examples: <Medium link>
Docs: https://www.anshumanbuilds.dev/parry/
