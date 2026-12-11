# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.1] - 2026-12-11

### Fixed

- **The cache could return one request's answer for a different request.**
  `extra_body`, `extra_query` and `betas` were left out of the cache key,
  though they carry parameters that change the answer (reasoning settings, an
  API version, beta features). They are now part of it.
- **Strings in the cache key are no longer trimmed.** `stop=["\n"]` and
  `stop=["\n\n"]` shared one entry, as did prompts differing only in leading
  or trailing whitespace. Strings are now hashed exactly. Existing cache
  entries whose requests had surrounding whitespace simply miss once.
- **Budget bypasses through the SDKs' helper methods.** `chat.completions.parse()`,
  `responses.parse()` and Anthropic's `messages.parse()` and `messages.stream()`
  send their request without going through `create()`, so they never counted
  toward `max_cost_usd`. They are now budgeted and metered (and never cached).
- **`.with_streaming_response` spent without limit.** Its hold was released
  and nothing was charged. parry can't read that body, so it now charges the
  worst case it reserved (prompt estimate plus `max_tokens`), marked as
  estimated. The same applies to `create(stream=True)` through
  `.with_raw_response`.
- `sqlite:////abs/path.db` (SQLAlchemy-style, four slashes) opened `//abs/path.db`.
- Several processes opening the same new SQLite state file at once could fail
  with "database is locked" (seen on macOS): setting it up now retries until
  the connection timeout.
- Releases now run the full CI suite first and publish only if it passes, and
  the Apple Silicon wheel builds on `macos-15` (`macos-14` runners are retired).

## [1.0.0] - 2026-12-07

**First stable release.** From here the public API — everything exported from
`parry`, the `Parry(...)` options and the `parry` command line — follows Semantic
Versioning: breaking changes only in a new major version.

This release is about **holding the line under real load**: budgets and rate
limits that hold across every worker and host, under concurrency, streams that
really stop, no paying twice for one answer, and a guard that stays off the
disk's critical path. It lifts the old "not for multi-process deployments"
caveat.

### Added

- **Budgets and rate limits shared across processes and hosts.**
  `Parry(state="sqlite:///path.db")` (one host) or `state="redis://..."` (many
  hosts, `parry[redis]` extra) puts `max_cost_usd`, every scope budget, paid-tool
  spend and the per-model rate-limit buckets in a store every worker shares.
  Admission is atomic in the store (a SQLite `BEGIN IMMEDIATE` transaction or a
  Redis Lua script), holds are leases that expire if a worker crashes, budget
  windows align to UTC, and spend survives restarts. An unreachable store refuses
  the call with the new `parry.StateUnavailable` (fail closed).
  `guard.reset_budgets()` resets shared budgets; `reset_stats()` no longer does
  when the state is shared. `SQLiteState`, `RedisState` and the `BudgetState`
  interface are public for custom stores.
- **`budget_period`** makes `max_cost_usd` a rolling budget (`"day"`, ...).
- **Redis response cache.** `guard.set_cache("redis", url=...)` adds a cache
  shared across hosts behind the in-memory one; outages are treated as misses.
- **`cache_partition="scope"`** keeps tenants' cache entries apart.
- **A richer ledger.** Rows now record the budget scope, pricing tier, latency
  and cache hits (with the spend they saved). `parry stats --db` and the
  dashboard report spend per scope and cache savings; older ledgers are upgraded
  in place.
- **`PARRY_DISABLE` kill switch.** Set `PARRY_DISABLE=1` to make every hook,
  wrapped client, callback and the LiteLLM shim pass straight through to the
  SDK, with no code change or redeploy. Read per call, so it can be flipped at
  runtime.
- **Coalescing of identical concurrent misses.** Identical requests that miss
  the cache at the same moment now make one provider call; the rest wait for it
  and are served from the cache (`stats.coalesced`). Waiters go ahead on their
  own if the call fails or its response can't be cached. Threads and asyncio
  alike; disable with `Parry(coalesce=False)`.
- **`cache_max_bytes`** (default 256 MiB) bounds the in-memory cache by size as
  well as entry count, so large responses can't exhaust memory.
  `Cache(max_bytes=...)` on the native cache.
- `guard.flush()` commits queued SQLite writes immediately; `guard.close()`
  flushes and closes the SQLite store and the state backend.

### Changed

- **Budgets hold under concurrency.** Each admitted call now holds its
  worst-case cost (prompt + `max_tokens` output) against its scope budget and
  `max_cost_usd` until it is accounted, with check-and-hold as one atomic step,
  so concurrent calls can no longer overshoot a budget together. Admission of a
  single call is unchanged. Tool reservations now count against `max_cost_usd`
  too. `guard.budget_reserve_output = False` holds only the prompt estimate.
  `BudgetExceeded.spent_usd` now includes what in-flight calls hold.
- **Calling `set_budget()` again keeps the scope's spend.** It updates the limit
  and period instead of starting the scope over, so re-running setup code (a
  worker restart, a config reload) can't wipe a tenant's spend for the day.
  Use `guard.reset_budgets()` to zero spend on purpose.
- **parry and SDK retries no longer multiply.** `max_attempts` now caps total
  HTTP attempts including the SDK's own `max_retries`: with default clients a
  failing call makes at most 3 requests instead of 9. Clients with
  `max_retries=0` keep parry as the only retry layer, unchanged.
- **SQLite writes are batched off the hot path.** Cache entries and ledger rows
  are committed by a background writer (WAL, `synchronous=NORMAL`) instead of
  one commit per write — about 30× less time per call spent on storage. The
  guard reads its own writes; other processes see them within ~50 ms, and
  everything is flushed at exit, on `uninstall()` and at the end of a
  `with guard:` block.
- The mid-stream budget check tokenizes only newly streamed text instead of the
  whole output on every check (≈160× less tokenizing on a 10k-token stream).

### Fixed

- **A mid-stream budget abort now closes the HTTP response.** Previously the
  exception was raised but the connection stayed open until garbage collection,
  so the provider could keep generating — and billing — the rest of the output.

## [0.5.0] - 2026-11-23

This release is about **budget correctness** — parry's defensible ground. Cap
spend per tenant on a self-resetting window, stop a runaway stream the moment it
crosses the line, and charge paid tools against the same budget.

### Added

- **Per-tenant budgets with automatic reset.** `guard.set_budget(scope, usd,
  period=...)` caps spend for a named scope (e.g. a tenant), optionally on a
  rolling `"minute"` / `"hour"` / `"day"` window that resets itself (monotonic
  clock, so a system-clock change can't skip or reopen a window). Scope calls
  with `with guard.scope(scope): ...` — nestable and async-safe via a
  `ContextVar`. A call must fit both its scope budget and the guard-wide
  `max_cost_usd`; `guard.budget_remaining(scope)` reports what's left.
- **Mid-stream budget enforcement.** A streaming response that starts cheap and
  runs away is now stopped mid-generation: parry estimates spend as output
  accumulates and raises `BudgetExceeded` from the iterator the moment the limit
  (scope or `max_cost_usd`) is crossed, instead of after the whole billable
  response arrives. Disable with `guard.enforce_stream_budget = False`.
- **Tool-spend accounting.** `guard.record_tool(usd)` charges a paid tool call
  (web search, code exec, …) against the budget; `guard.reserve_tool(usd)`
  reserves before the call and returns a handle to `settle(actual)` or
  `release()` (also a context manager). Tool spend counts toward both the scope
  budget and `max_cost_usd`, and surfaces as `stats.tool_cost_usd`. Both raise
  `BudgetExceeded` if the charge wouldn't fit.

## [0.4.0] - 2026-11-15

This release is about **operating the guard in production**: see what it's doing
through a local dashboard, run fire-and-forget work off-thread with backoff, and
keep personal data out of the persistent cache.

### Added

- **PII redaction (keep PII off disk).** `guard.set_redaction()` keeps personal
  data out of the persistent cache: a response — or request — that matches a PII
  pattern is cached in memory for the process but never written to the SQLite
  store. What is sent to the provider and returned to the caller is untouched;
  `stats.pii_redacted` counts what was kept off disk. Ships a standalone
  `parry.Redactor` (email, SSN, credit card, phone, IPv4, API-key defaults;
  custom patterns; a `redact()` utility) — parry never rewrites provider
  payloads itself.
- `parry.RetryQueue` — a background worker-pool queue that runs callables
  off-thread and retries transient failures with backoff, without blocking the
  caller. Re-schedules a retry after its delay without tying up a worker, uses
  the same `Retry` classifier as the inline guard, and returns a standard
  `concurrent.futures.Future` per `submit`. For fire-and-forget and batch work;
  pair with `Parry(retry=False)` so retries aren't doubled.
- `parry stats --serve` — a local, read-only dashboard over a persisted ledger
  (spend, per-model totals, and the doctor's findings), standard-library only
  and bound to localhost by default. It serves aggregates, never request or
  response content; `--host` / `--port` change where it listens. A developer
  convenience alongside `parry stats` / `parry doctor`, not a hosted service.

## [0.3.0] - 2026-11-05

This release is about **production credibility**: export to your own telemetry,
diagnose the guard, spread load over multiple keys, and drop into existing
LiteLLM code — plus guides for migrating and common patterns.

### Added

- **OpenTelemetry GenAI exporter** (`parry.integrations.otel.instrument()`).
  Emits one `CLIENT` span per accounted call — cache hits included — with
  `gen_ai.*` usage and request/response attributes plus `parry.*` extensions
  (cost, pricing tier, cache hit, saved cost). parry emits spans into your own
  configured provider; it does not configure OpenTelemetry. Install with the
  `parry[otel]` extra. Backed by a general `guard.add_observer(fn)` hook that
  delivers a `CallEvent` per call for any sink (metrics, logs, custom).
- `parry doctor` — a diagnostic that turns the guard's counters into
  plain-language findings with a one-line fix each: low cache hit rate,
  estimated or unpriced costs, rate-limit rejections and spend concentration.
  Available as `guard.doctor()` / `parry.doctor()` on a live guard (returns a
  `Report`), and as `parry doctor --db parry.db` over a persisted ledger (exit
  code 2 when something is actionable, so it can gate a pipeline).
- **Multi-key rotation** (`guard.set_keys(provider, keys)`). Rotates across
  several API keys one per request to multiply per-org/per-project rate limits;
  on a `429` it rests the limited key for its `Retry-After` and retries on
  another. The key is injected as a request header (non-semantic), so caching is
  unaffected and clients need no change. Defaults to a bearer token, `x-api-key`
  for Anthropic; override with `header=(name, template)`. `remove_keys` stops it.
- **LiteLLM shim** (`parry_litellm`). `from parry_litellm import completion`
  (or `import parry_litellm as litellm`) guards every LiteLLM call — cache, rate
  limiting, budget, cost, retry and OpenTelemetry — while LiteLLM still makes the
  call and returns its `ModelResponse`. The provider label comes from LiteLLM's
  routing; unknown attributes proxy to the real `litellm`. Uses the active guard,
  or its own default (`parry_litellm.configure(...)`). Extra: `parry[litellm]`.
- **Migration guides and recipes.** [docs/migrating.md](docs/migrating.md)
  covers moving from LiteLLM and from Helicone (or any logging proxy) with a
  comparison table and when parry is / isn't the right tool;
  [docs/recipes.md](docs/recipes.md) adds copy-pasteable patterns for
  multi-tenant SaaS, FastAPI, agent cost-runaway, OpenAI-compatible providers,
  fine-tune pricing and large batch jobs.

### Changed

- `parry pricing --provider` now accepts any provider (not just openai /
  anthropic), matching the providers added in 0.2.0.

## [0.2.0] - 2026-11-03

This release is about **cost-model correctness** and **provider reach**: parry's
numbers now line up with the provider bill across cache, batch and fast tiers,
it refuses to silently undercharge an unpriced model, and `install()` guards six
more SDKs.

### Added

- **Pricing tiers.** Cost now models cached input, 5-minute and 1-hour cache
  writes, batch and fast/priority tiers, not just the standard tier. New
  `Cost.compute_tiered()`, `Cost.record_tiered()` and `Cost.tier_rates()`, and a
  `parry pricing --tiers` view. OpenAI cached input bills at 10%, batch at 50%,
  priority at 1.75×; Anthropic cache reads at 10%, 5m writes at 1.25×, 1h writes
  at 2×, batch at 50%, fast at 2×.
- **Cache-aware usage.** Adapters split cache-read and cache-write tokens out of
  the reported usage (`UsageDetail`), so a cached Anthropic or OpenAI call is
  billed at the cache rate instead of the full input rate.
- **Fail-closed unpriced models.** A new `on_unpriced` option (default
  `"raise"`) makes a call to a model with no known price raise `UnpricedModel`
  rather than slip past `max_cost_usd` at $0. Pass `on_unpriced="ignore"` for the
  old behaviour.
- **Anthropic 4.7+ tokenizer multiplier.** The newer Anthropic tokenizer
  produces ~30% more tokens; nine affected models now apply a 1.30× multiplier in
  pre-flight token and budget estimates.
- **More providers, same `install()`.** Groq and Together (OpenAI-shaped,
  covered by one generic duck-typed patcher), Google `google-genai`
  (`generate_content` + streaming, with cached-content and thinking tokens),
  Ollama, Mistral and Cohere. Each has an `install()` flag and no-ops when its
  SDK is absent.
- **AWS Bedrock Converse** via `parry.integrations.bedrock.guard(client)`
  (per-client, because boto3 builds methods dynamically).
- **Pricing sync from LiteLLM.** `scripts/sync_pricing.py` maps LiteLLM's live
  price database into parry's table (fail-closed: a model without a finite input
  *and* output price is skipped), with a `--check` mode for CI.
- Guides for the OpenAI Agents SDK and Pydantic AI (both covered by the existing
  SDK hooks; documentation only).

### Changed

- `parry.install()` gained per-provider flags: `openai`, `anthropic`, `groq`,
  `together`, `google`, `ollama`, `mistral`, `cohere` (all default on).
- The patcher is now method- and stream-aware, so it can hook surfaces beyond
  `create` (e.g. Google's `generate_content_stream`, Mistral's `complete`).
- The docs site reads its version from `pyproject.toml` instead of hardcoding it.

### Fixed

- Release workflow: the package version is bumped to 0.2.0 (publishing 0.1.0
  again collided with the existing PyPI release), and PyPI publish now uses
  `skip-existing` so a re-run or a race between wheel jobs can't fail the release.

## [0.1.0] - 2026-10-25

### Added

- Published on PyPI as `llm-parry`; imported as `parry`.
- `parry.install()` hooks OpenAI chat completions, the OpenAI Responses API,
  Anthropic messages and Anthropic beta messages, on sync and async clients,
  including `.with_raw_response` and `stream=True`.
- `Parry` guard: response cache (blake3 key, bounded LRU with TTL), per-model
  token-bucket rate limiting with tier-1 defaults, cost tracking with a dated
  pricing table, a `max_cost_usd` budget, and retry with exponential backoff,
  jitter and `Retry-After`.
- Scoping: `with Parry():`, `parry.wrap(client)` and `parry.bypass()`.
- Optional SQLite persistence for the cache and the spend ledger, plus the
  `parry stats` / `parry pricing` CLI.
- LangChain `ParryCallback` and LlamaIndex `ParryHandler`.
- Standalone Rust primitives: `Cache`, `RateLimit`, `Cost`, `Retry`,
  `count_tokens` and `estimate_tokens`.
