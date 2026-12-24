# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.5.0] - 2026-12-22

The last 1.x feature release. It warns about the two cache defaults that change in
2.0. See [Upgrading to 2.0](docs/migrating.md#upgrading-to-20).

### Deprecated

- **Caching requests that ask for varied answers** (`temperature` above 0 without
  a `seed`, or `n` above 1). 2.0 will not cache them. Pass the new `cache="always"`
  to keep it.
- **Sharing cache entries between budget scopes by default.** 2.0 will keep tenants
  apart. Pass `cache_partition=None` to keep sharing, or `"scope"` for the new
  behaviour now.

Each raises a `DeprecationWarning` once per guard. Nothing else changes in 1.5.

### Fixed

- `cache_partition="scope"` gave every `guard.run()`, and every agent in one, a
  cache of its own, so agent runs never shared an answer. Runs now use their
  tenant's cache. A joined run whose tenant isn't known still shares with nobody.
- With recent Anthropic SDKs, a call refused by `parry.http_client()` raised
  `APIConnectionError`. It raises parry's own error again, such as `BudgetExceeded`.
- `exact_tokens` did nothing on Anthropic SDKs that only have `count_tokens` under
  `client.beta`, such as 0.40.

## [1.4.0] - 2026-12-22

Budgets for agent frameworks. Read Changed before upgrading if you use strict
budgets on a shared store, or the LangChain or LlamaIndex callback.

### Added

- **Agent framework adapters**, each giving a run one budget that covers
  sub-agents: `parry.integrations.langgraph`, `openai_agents`, `pydantic_ai`,
  `crewai` and `claude_agent`. See [docs/agents.md](docs/agents.md).
- **Paid tools.** `@guard.tool(cost=...)` holds a tool's cost before it runs. With
  `on_denied="return"` the agent gets a readable refusal instead of an exception.
- **Spend per agent.** `run.agent(name, max_usd=...)` and `run.by_agent()`.
- **`guard.run(..., mode="strict")`** holds a run to its own limit.
- **Telemetry.** `otel.instrument()` also emits an `invoke_agent` span per run and
  metrics for cost, tokens, duration, refusals and every budget. There is a Grafana
  dashboard in `examples/grafana/`. `metrics=False` leaves metrics out.
- `BudgetExceeded.scope` names the budget that refused the call, and the message
  says it.

### Changed

- **A strict budget on a shared store no longer frees the hold of a worker that
  died mid-call.** The hold counts until the call is settled, the period ends or
  the budgets are reset. A strict budget without a period loses that amount until
  you reset it. Upgrade every worker on the store: older ones still free such
  holds.
- A call under a run that has expired raises `RunLimitExceeded` with
  `reason="expired"`. It used to go through with only `max_cost_usd` to check it.

### Fixed

- `guard.record_usage()` and `guard.check_budget()` now use the active scope or
  run. They used only the guard-wide budget, so calls guarded by `ParryCallback`
  (LangChain) and `ParryHandler` (LlamaIndex) never counted against a tenant.
- `with Parry():` and `parry.wrap()` no longer search for absent provider SDKs each
  time. That took about 80 ms per use in a test environment, and blocked the event
  loop in async code.

## [1.3.0] - 2026-12-22

This release closes the gaps where a call could get past parry unseen. A
wrapped client is now guarded down to its HTTP requests. Read Changed before
upgrading. The store protocol is still v1.

### Added

- **`parry.http_client()`** returns an `httpx` / `httpx2` client whose LLM
  requests are checked, limited and billed on the wire, without patching the
  SDK. It covers chat completions, responses, embeddings, Anthropic messages,
  Gemini, Ollama and Cohere.
- **`install(strict=True)`** raises the new `parry.NotGuarded` when an installed
  SDK can't be hooked, instead of logging a warning.
- **Rate limits from response headers.** parry takes over the request and token
  limits OpenAI-style headers report, and Anthropic's request limits, and holds
  calls when nothing is left. A limit you set always wins.
  `calibrate_rate_limits=False` turns it off.
- **Budget alerts.** `guard.add_budget_alert(callback)` reports a budget passing
  50%, 75% and 90%. Without a callback it logs a warning. The event is
  `parry.BudgetAlert`.
- **Call and time limits on a run.** `guard.run(2.0, max_calls=40,
  max_seconds=300)` raises the new `parry.RunLimitExceeded`. Workers that join
  the run share the limits. Counted in `stats.run_limit_stops`.
- **Reasoning tokens.** `stats.reasoning_tokens` counts them, and
  `stats.reasoning_exhausted` and `CallEvent.reasoning_exhausted` flag answers
  that came back empty because reasoning used the whole output allowance.
  `guard.doctor()` reports both.

### Changed

- **`wrap(client)` covers more.** On OpenAI, Anthropic, Groq, Together and
  Ollama clients it now also guards the HTTP client the SDK made. Endpoints with
  no method hook, such as embeddings and `client.post(...)`, are billed and can
  be refused: under a budget an unpriced embedding model raises
  `parry.UnpricedModel`. Copies from `with_options()` stay guarded.
- On a wrapped client parry does the retrying instead of the SDK. The most
  requests per call is the same as before.
- The default Anthropic limit is 1,000 requests per minute, up from 50, to match
  the lowest limit of Anthropic's Start tier. An account below that gets
  429s until the first response header corrects it.
- `UsageDetail` has a new last field, `reasoning`. Code that unpacks it into
  exactly five names, or compares it with a five-item tuple, needs updating.
- `wrap()` logs a warning when it finds nothing to guard on the object.

### Fixed

- **Billing errors are final in every retry path:** `Retry.call`, `RetryQueue`,
  the guard, and the SDK's own retries on a wrapped client. More of them are
  recognised: `billing_hard_limit_reached`, Anthropic's "credit balance is too
  low" and usage-limit messages, and Gemini's daily quotas.
- google-genai errors are retried by status. parry looked only for
  `status_code`, which they don't have. The delay in a Gemini 429 body is used.
- **Strict budgets on a wrapped client:** an SDK retry after a timeout is billed
  and has to fit the budget. parry's own retries after a billed timeout are
  checked again for every client.
- A charge that a shared store could not take is kept and settled before the
  next call, instead of being lost.

## [1.2.0] - 2026-12-21

This release makes budgets hold under concurrency and across processes, and
lets you choose how tight they are. Read Changed before upgrading: a few
failure paths now bill where they used to bill nothing. Defaults keep 1.1
behaviour (`reserve` mode, no refresh, no loop breaker), the store protocol is
still v1, and no public name changed. The bounds each mode keeps, and the
tests that pin them, are in
[docs/budget-correctness.md](docs/budget-correctness.md).

### Added

- **Budget modes.** Every scope, and the guard-wide `max_cost_usd`, is
  `"reserve"` (today's behaviour: spend can pass the limit by at most one
  call's output per concurrent call) or `"strict"` (spend never passes the
  limit, apart from the error in the prompt-token count). Set it with
  `Parry(budget_mode=...)` or `set_budget(..., mode=...)`. A `set_budget()`
  without `mode=` keeps a strict scope strict. Under a strict scope a call
  with no `max_tokens` gets one injected: `max_completion_tokens` for OpenAI
  chat, `max_output_tokens` for Responses, `max_tokens` otherwise. A call that
  has no output bound raises the new `parry.UnboundedOutput`, a subclass of
  `BudgetExceeded`.
- **`clamp_max_tokens=True`** lowers a strict call's `max_tokens` to what the
  budget can still afford (at least 16 tokens) instead of refusing it.
  `stats().clamped_requests` and `CallEvent.clamped_max_tokens` report it.
- **Nested budgets.** `set_budget("acme", 50, parent="org")` checks and charges
  the whole chain in one atomic step, up to 8 levels. `guard.run(budget)`
  opens an ephemeral scope for one agent run (`parry.Run`, sync and async
  context manager). It expires after `run_ttl` idle seconds, and another
  worker joins it with `guard.run(join=run.id)` on a shared `state=`.
- **Exact token counts.** `exact_tokens="near_limit"` asks the provider to
  count the prompt when a call is within 20% of a limit or carries tools or
  media. It uses Anthropic `count_tokens` and the OpenAI Responses
  `input_tokens` endpoint, falls back to the local estimate on failure, and
  is counted in `stats().exact_token_counts`.
- **Loop breaker.** `guard.set_circuit(...)` raises the new `parry.LoopDetected`
  after `max_identical_calls` identical requests inside a window, or
  `max_consecutive_errors` provider errors in a row. It also has
  `remove_circuit()` and `reset_circuit()`, and counts in
  `stats().loops_detected`.
- **Model limits and embedding prices.** The pricing table carries each model's
  maximum output tokens and context window, and embedding rows. `set_pricing()`
  takes `max_output_tokens=` and `context_window=`.
- **Runtime pricing.** `guard.load_pricing(path)` and the `PARRY_PRICING`
  environment variable load a parry-format or LiteLLM-format JSON file that
  beats the built-in table. `pricing_refresh="daily"` (off by default) keeps a
  cached copy of LiteLLM's price list fresh, at `pricing_cache`. A weekly
  GitHub workflow opens a pull request with the regenerated table.
- **Store additions, protocol still v1.** Scope metadata (mode, parent, TTL)
  lives in new `{p}m:<scope>` keys and a new `parry_scope_meta` table. `admit`
  and `settle` take optional trailing arguments for strict terms and admission
  windows, and there is a new `meta` script. A 1.1 worker on the same store
  keeps working with v1 semantics. See
  [docs/store-protocol.md](docs/store-protocol.md).
- **A concurrency benchmark.** `benches/budget_bench.py` measures overshoot
  against one shared budget with the real OpenAI SDK, in reserve and strict
  mode, and runs in the CI `bench` job.
- `CallEvent` now carries `cache_key` (parry's cache key for the request, or `None`
  when the request is uncacheable) and `scope` (the budget scope the call ran under),
  so observers can tie each call to a cache entry and a tenant.

### Changed

- **Holds are priced at the request's tier.** A `service_tier="priority"`
  OpenAI call is now held at the priority rate in every budget mode, so near a
  limit it is refused sooner than a standard call.
- **`account_unread` charges the default output.** A response parry can't
  read, from a call with no `max_tokens`, is now charged
  `budget_default_output_tokens` of output (4096 by default) and not $0.
- **Timed-out attempts are charged.** An attempt that times out may have been
  billed, so parry charges its prompt in reserve mode, and its prompt plus
  worst-case output in strict mode, before it retries. Connection and pool
  timeouts, which fire before the request is sent, are not charged.
- **A call that settles after its budget window rolled bills the closed
  window.** It used to bill the new one. The same holds across `reset_stats()`,
  `reset_budgets()` and a `set_budget` that changes the period: a call
  admitted before is not billed after.
- **Admission rule order.** A scope refuses a call for the first of these:
  exhausted, unpriced model, unbounded output (strict only), estimate too
  large.
- **Internal.** The Lua scripts moved from `_backends.py` to a new `_lua.py`,
  and the guard's new logic lives in `_strict.py`, `_runs.py`, `_exact.py`,
  `_circuit.py` and `_pricing.py`. The pricing ledger memoises lookups per
  model, so a synced table of about 7,500 rows costs one scan per model.

### Fixed

- **Interrupted streams billed too little.** A stream the caller closes early,
  or that the connection cuts off, now bills the output seen so far, estimated
  from the streamed text when the provider sent no usage. An Anthropic stream
  closed early is no longer billed from the single output token in its
  `message_start` event.
- **Anthropic cache-write tokens were lost in streams whose `message_delta`
  event reported `input_tokens`.** The merge now keeps the fields from
  `message_start` and overlays only the fields the later event reports, so
  streamed and non-streamed calls bill the same cache writes.

## [1.1.0] - 2026-12-13

This release is groundwork for the budget work planned in
[ROADMAP.md](ROADMAP.md): the shared store is frozen as protocol v1, every
supported provider is tested against its real SDK, releases are signed, and the
project's governance and compatibility policy are written down. Along the way
it fixes the bugs below. Each fix changes behaviour that was wrong, so read
the Fixed section before upgrading.

### Fixed

- **Calls without `max_tokens` now hold output against the budget.** Such a
  call used to hold $0 for its output while in flight, so concurrent calls
  could overshoot `max_cost_usd` or a scope budget together. It now holds
  `budget_default_output_tokens` (4096 by default) of output until it is
  accounted. Near a limit, while other calls are in flight, a call can now be
  refused that 1.0 would have admitted. Sequential workloads see no
  difference.
- **Quota and spend-limit 429s are no longer retried.** A 429 for
  `insufficient_quota`, OpenAI's `organization_spend_limit_exceeded` and
  `project_spend_limit_exceeded`, or Anthropic's `enforced_spend_limit_reached`
  won't succeed on a retry, so parry now raises it at once instead of backing
  off and trying again.
- **Security: Anthropic key rotation sent the client's own key alongside the
  rotated one.** Key rotation now replaces the auth header the client actually
  sends, instead of adding a second one. Header names are matched
  case-insensitively, which also covers older Anthropic SDKs (0.40.x sends the
  header as `X-Api-Key`). A client that sends both `X-Api-Key` and
  `Authorization` (for example with both `ANTHROPIC_API_KEY` and
  `ANTHROPIC_AUTH_TOKEN` set) gets only one of them replaced, and the other
  still goes to the same provider host.
- **`set_keys(..., header=...)` is honoured again when the client sends
  `Authorization`.** An explicit `header=` is always used as given.
- **Cohere v2 clients were never guarded.** `chat` and `chat_stream` on
  `cohere.ClientV2` and `cohere.AsyncClientV2` bypassed budgets, metering and
  caching. They are hooked now, so these calls count toward `max_cost_usd`
  once they complete (a stream broken off early is not charged), are
  rate-limited, and non-streaming responses are cached. With a budget set,
  these calls now need a price: call `guard.set_pricing(...)` or pass
  `on_unpriced="ignore"`, or they raise `parry.UnpricedModel`.
- **Cohere's async `chat_stream` raised `TypeError` under parry.** The hook
  wrapped an async generator function as a coroutine, so `async for` over the
  result failed. It now streams correctly.

### Added

- **A warning when an installed SDK can't be hooked.** If an SDK is installed
  but none of its methods could be hooked (usually an unsupported version),
  `install()` logs a warning that its calls are not guarded, instead of
  silently leaving them unguarded.
- **Store protocol v1.** The layout that workers share through
  `state="sqlite:///..."` or `state="redis://..."` is frozen as protocol v1 and
  documented in [docs/store-protocol.md](docs/store-protocol.md), with a
  conformance suite in `tests/conformance/`. The store now carries a protocol
  version record, and a worker refuses a store written with a newer protocol
  with `parry.StateUnavailable`. Each worker writes a heartbeat to the store and
  logs a warning when it sees a worker running an older parry `major.minor`.
  Both are new keys that 1.0 workers ignore. Workers older than 1.1 write no
  heartbeat, so they are not detected. A SQLite state file created by 1.0
  is upgraded in place, and its budgets and holds are kept.
- **Real-SDK CI.** A new `sdk-matrix` job drives the real `groq`, `together`,
  `mistralai`, `google-genai`, `ollama`, `cohere` and `boto3` packages against a
  mock server. The existing `sdk-compat` job now runs the suite (minus the
  LangChain and LlamaIndex tests) against the declared floors, openai 1.40.0
  and anthropic 0.40.0.
- **Release attestations.** Every wheel and the sdist carry a GitHub
  build-provenance attestation, and PyPI publishes a PEP 740 attestation for
  each file. [SECURITY.md](SECURITY.md) explains how to verify them.
- **CodeQL scanning.** CodeQL analyses the Python code and the workflow files
  on every push to `main`, on pull requests and weekly.
- **Workflow checkouts no longer keep credentials.** Every `actions/checkout`
  step sets `persist-credentials: false`.
- **Governance, compatibility and roadmap documents.**
  [GOVERNANCE.md](GOVERNANCE.md), [COMPATIBILITY.md](COMPATIBILITY.md) and
  [ROADMAP.md](ROADMAP.md).

### Changed

- **The classifier is now `Development Status :: 4 - Beta`.** This reflects the
  project's age and size. The compatibility rules in
  [COMPATIBILITY.md](COMPATIBILITY.md) still hold for all of 1.x.
- **Release builds no longer use a shared compiler cache.** sccache was removed
  from the release workflow, so a poisoned cache can't reach published wheels.
- **The README's budget wording now matches the behaviour.** `max_cost_usd`
  refuses calls before sending once spend plus in-flight holds reaches the
  limit, and the one call that crosses the line because of its output is
  allowed to finish.
- **Extras floors are unchanged.** They stay `openai>=1.40` and
  `anthropic>=0.40`. openai versions before 1.55.3 need `httpx<0.28`, which you
  have to pin yourself (see [COMPATIBILITY.md](COMPATIBILITY.md)). The OpenAI
  Responses API needs openai 1.66 or later.
- **The integrations page lists the providers tested in CI.**
  [docs/integrations.md](docs/integrations.md) lists Groq, Together, Mistral,
  Google Gen AI, Ollama, Cohere and AWS Bedrock as exercised against their real
  SDKs. For Bedrock, only `converse` is guarded. `converse_stream` is not
  guarded in this release.
- **Internal: `parry._core` was split into focused modules.** `parry._core`
  remains as a re-export shim, so imports from it keep working. Monkeypatching
  a name on `parry._core` no longer affects the module that uses it. The
  public API is unchanged.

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
