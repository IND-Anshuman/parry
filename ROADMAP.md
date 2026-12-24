# Roadmap

This page summarises the phases and the release each one is planned for. The
full reasoning, the alternatives that were rejected and the problem-by-problem
map are in the design document:
[docs/superpowers/specs/2026-12-12-budget-engine-direction-design.md](docs/superpowers/specs/2026-12-12-budget-engine-direction-design.md).
Section numbers below refer to it.

There are no dates. Release numbers and some details are proposals that the
maintainer may still change. The open items are the 2.0 caching rule and the
TypeScript demand gate. Each is marked "(proposal)" below. The design document
is the source if this page and it ever disagree.

The direction: parry is meant to be the library you use to keep LLM spend from
running away, per customer and per agent run, without running a gateway. Python
comes first. A TypeScript client is a possible later step, gated on demand.

## Release 1.1: Phase 1, Foundations (§5.2)

Phase 1's planned work changes no behaviour; fixing what it uncovered did. Release 1.1 also
ships the fixes below. This phase does the groundwork that later phases touch.

- Split `_core.py` along its existing seams, by moving code and not rewriting
  it. The public API stays the same.
- Move the tests in `tests/test_review_fixes.py` into the files they belong to,
  then delete it.
- Add the `sdk-matrix` CI job, which tests the real `google-genai`, `groq`,
  `together`, `mistralai`, `cohere`, `ollama` and `boto3` packages. A provider
  that can't pass end to end comes off the README's supported list.
- Release hygiene: PyPI Trusted Publishing with signed attestations, and a
  better Scorecard score.
- Freeze the store layout as protocol v1, documented in
  [docs/store-protocol.md](docs/store-protocol.md), with a conformance suite.
- Governance files: [GOVERNANCE.md](GOVERNANCE.md),
  [COMPATIBILITY.md](COMPATIBILITY.md) and this roadmap.

Release 1.1 also includes the fixes already made on 2026-12-12 (§5.1): a default
output-token hold when a call sets no `max_tokens`, a warning when an installed
SDK has no hookable methods, no retries for quota and spend-limit 429s, and the
Anthropic key-rotation fix (the `X-Api-Key` header-casing half of it came from
Phase 1 testing). Phase 1 work added two Cohere fixes: `ClientV2` and
`AsyncClientV2` are now guarded, and the async `chat_stream` no longer raises
`TypeError`. One change that is not a fix also ships in 1.1: the classifier
moves to `Development Status :: 4 - Beta`.

## Release 1.2: Phase 2, Budget correctness (§5.3)

Shipped in 1.2.0. What each item does is in
[docs/budget-correctness.md](docs/budget-correctness.md) and
[docs/configuration.md](docs/configuration.md).

- **Pricing data** synced from LiteLLM's price list, including max-output and
  context-window figures and embedding prices. A weekly CI run opens a PR with
  the regenerated table. A runtime override (`PARRY_PRICING` or
  `guard.load_pricing(path)`) lets a price change land without a release, and
  an opt-in `pricing_refresh="daily"` fetches the upstream file. It is off by
  default.
- **`budget_mode` per scope.** `"reserve"` stays the default and
  today's
  behaviour. `"strict"` admits a call only if the prompt plus the worst-case
  output fits. An opt-in `clamp_max_tokens=True` lowers a request's
  `max_tokens` to what the budget can afford instead of refusing it.
- **Exact token counts** with opt-in `exact_tokens="near_limit"`, which asks
  the provider to count only when the local estimate is close to a limit or the
  request has images, files or tools.
- **Nested budgets.** Static parents (`set_budget("acme", ..., parent="org")`)
  and runs (`guard.run(budget=...)`), charged atomically across the whole
  chain, with runs that can be joined from another worker by id.
- **Failure-path accounting:** tests and fixes for interrupted streams,
  `incomplete` Responses API results, retried calls whose first attempt was
  billed, and Anthropic cache-write tokens.
- **A loop breaker,** `guard.set_circuit(...)`, which raises
  `parry.LoopDetected`.
- **A published concurrency benchmark** that measures overshoot against one
  shared budget.

## Release 1.3: Phase 3, Never silently off (§5.4)

Shipped in 1.3.0. What each item does is in
[docs/configuration.md](docs/configuration.md).

- **A transport-level hook,** `parry.http_client()`, also put on a client by
  `guard.wrap()`: metering, budgets, rate-limit headers and key rotation on the
  requests themselves. `install()` keeps working as before.
- **`install(strict=True)`,** which raises when an installed SDK can't be hooked.
- **Rate limits read from response headers,** with the built-in defaults used
  only until the first one arrives.
- **Budget alerts, call and time limits on a run, reasoning-token counters,** and
  billing errors that no layer retries.

## Release 1.4: Phase 4, Adoption (§5.5)

Shipped in 1.4.0, except the case study.

- **Adapters** for LangGraph, the OpenAI Agents SDK, Pydantic AI, the Claude Agent
  SDK and CrewAI, plus paid-tool budgets and spend per agent
  ([docs/agents.md](docs/agents.md)).
- **OpenTelemetry** run spans and budget metrics, with a Grafana dashboard in
  `examples/grafana/`.
- **Strict budgets that survive a crashed worker.**
- **Repositioning** of the README and site around budgets that hold under
  concurrency. Caching is a secondary section.
- **Open: one real case study.** If you run parry in production, please open an
  issue.

## Release 1.5: last 1.x release (§5.8, §5.7)

Shipped in 1.5.0. It carries the deprecation warnings for the 2.0 changes below,
and nothing else new. How to prepare is in
[docs/migrating.md](docs/migrating.md#upgrading-to-20). 2.0 comes after 1.5 has been
out long enough for the warnings to be seen.

## Release 2.0: Breaking changes (§5.7)

- `cache_partition` defaults to `"scope"`, so tenants don't share cache entries
  unless they opt in.
- No caching (proposal) for requests that explicitly set `temperature > 0` without a
  `seed`, or that set `n > 1`. `cache="always"` restores today's behaviour.
  Requests that leave temperature unset keep caching.

The store protocol stays v1-compatible unless a concrete need forces a v2.

## Phase 5: TypeScript client (§5.6)

A small TypeScript client, `@parry/budget` (a working name), that does admit and settle against
the shared store and wraps the Vercel AI SDK and the official SDKs through
their fetch hooks. It ships on its own npm version line.

It is built only after a demand signal (proposal): five independent GitHub issues
asking for it, or one adopter committing to dogfood it. The
conformance fixtures already exist in `tests/conformance/`. What is left is
adding rate limiting and the Phase 2 additions to them, and bringing
`docs/store-protocol.md` up to date.

## Not planned

Hosted dashboards or log storage, provider routing and fallback, key vaulting,
semantic caching, a sidecar proxy, and native Go or Java support are outside
the design (§2).
