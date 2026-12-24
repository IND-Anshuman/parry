# parry: from "LLM guard" to the correct per-tenant budget engine

**Date:** 2026-12-12
**Status:** ready for owner approval
**Scope:** every problem raised in the 2026-12-12 critique (items 1–21), plus what
the three field studies found.

---

## 1. Intent

parry should become the library people reach for when the question is *"how do I
stop my LLM spend from running away, per customer and per agent run, without
running a gateway?"* Today it is a well-engineered Python guard that sells itself on
caching. The research says caching is the weakest reason anyone would adopt it, and
that the strongest reason, a dollar cap that actually holds, is the one nobody in
the market gets right.

**Why this direction.** Three field studies (competitors, user pain, technical
feasibility) agree:

- **The unmet need is strict caps under concurrency.** Pre-call USD caps that hold
  under concurrency and across workers, per tenant and per run, are the top unmet
  need.
  - Provider caps lag and stop at project or key level. OpenAI's docs admit
    overshoot, and Google's caps are "not hard caps".
  - Gateways check spend first and record it after the call, and their own docs say
    so: Vercel calls its budget "a soft cap" and Cloudflare is "eventually
    consistent".
  - LiteLLM reserves budget before a call in its proxy. Since v1.84 that is on by
    default, but a call that does not fit is still admitted unless fail-closed
    enforcement is on (updated 2026-12-22).
  - Pydantic AI's `SpendLimits` has tenant scopes but no reservation step. Its docs
    say concurrent runs overshoot, and a maintainer issue (#13783) asks for
    reservations.
- **parry already has the hard part.** It holds budget atomically before each call,
  in process and across processes (Lua on Redis), and resizes holds as streams
  grow.
- **The gateway segment is crowded and well funded.** Palo Alto/Portkey, Cloudflare,
  Vercel, Kong, Bifrost, Langfuse, and LiteLLM's Rust rewrite are all there.
  Gateways also miss calls made directly with a provider key, which in-process
  enforcement catches.
- **TypeScript is about half of provider-SDK traffic.** Weekly downloads: anthropic
  53M on PyPI vs 83M on npm; openai 99M vs 69M. Python leads clearly for agent
  frameworks (langgraph is 73% Python). Hence: Python first, with a cheap hedge
  toward TypeScript.

## 2. Goals, non-goals, anti-goals

### Goals

1. **The budget promise is literally true.**
   - In the default `"reserve"` mode, overshoot is bounded by one call's output, and
     the docs say so.
   - In `"strict"` mode, spend never exceeds the limit under any concurrency, across
     processes sharing a store. The only exception is provider token-count error,
     which is measured and published.
   - Each bound is stated in the docs and tested.
2. **Budgets fit how agents run.** Run, then tenant, then org, nested, so a sub-agent
   spends from its parent's budget.
3. **Cost is correct on failure paths:** retries, interrupted streams, incomplete
   responses, cache-write tokens, and responses parry can't read.
4. **Pricing is complete and current without a release.** Every model on every
   provider parry claims to support has a price and a max-output figure, and the
   table refreshes on its own.
5. **parry is never silently off.** It either guards a call or says loudly that it
   isn't.
6. **Trust signals that pass a platform team's review:** signed releases, more than
   one maintainer, a compatibility policy and an honest maturity label.
7. **It works with the agent frameworks people use:** LangGraph, OpenAI Agents SDK,
   Pydantic AI, Claude Agent SDK, CrewAI.

### Non-goals

- A hosted dashboard or log storage. parry exports OpenTelemetry and ships a Grafana
  dashboard file; that's the line.
- Provider routing, fallback, load balancing or key vaulting. That's gateway work.
  parry works *behind* any gateway.
- Semantic caching. Its hit-rate gains come with wrong-answer risk, and it pulls the
  product toward a different market.
- A sidecar proxy. Considered and dropped (see §4).
- Native Go or Java support.

### Anti-goals (failures even if the code works)

- A budget feature whose docs promise more than the code enforces.
- A default that silently changes program output, for example by serving a sampled
  answer from cache, without the user having asked for it.
- Adding runtime dependencies. `dependencies = []` is part of the trust story.
- Breaking 1.x users in a minor release. Breaking changes are batched into 2.0.

## 3. Constraints

- **One maintainer today.** Every phase must be finishable by one person; anything
  that multiplies maintenance (per-language bindings) needs a demand gate.
- **Packaging stays as it is:**
  - Python 3.10–3.14.
  - abi3 wheels built by maturin.
  - No new runtime dependencies. Optional extras are fine.
- **Supported SDKs span several generations.** `openai>=1.40` and `anthropic>=0.40`
  cover three HTTP stacks (httpx, then httpx2), and Anthropic v2 authenticates with
  `Authorization: Bearer`. CI must test the oldest supported version and the newest.
- **Pricing data must be redistributable.** LiteLLM's JSON is MIT, apart from its
  `enterprise/` directory. Check the `genai-prices` licence before using it.

## 4. Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | **Multi-language library.** Rust core with napi-rs (Node) and Go bindings. | Reaches every language with no infrastructure, but needs three or four SDK-patching layers maintained by one person. Most product logic (admission, holds, backends, adapters, about 4.5k lines) is Python today and would have to move to Rust first, about 1.5–2.5k lines of new Rust. | Rejected for now |
| B | **Library plus Rust sidecar proxy.** | One codebase serves every language, but it lands in the most crowded segment. It misses direct-key calls and gives up parry's in-process advantage. | Rejected |
| C | **Python-first budget engine, with a documented store protocol as the TypeScript hedge.** | Smallest scope, and aimed at the strongest evidence. "Global" is reached in steps: every Python AI app first, then TypeScript through a thin client that shares the same Redis budgets, once demand shows up. | **Chosen** (owner approved 2026-12-12) |

The hedge is what keeps C from being a dead end. If the Redis/SQLite key layout and
Lua scripts are a versioned, documented protocol with conformance tests, a small
TypeScript client can join the same budgets without porting parry.

## 5. The design

### 5.1 Already done (2026-12-12, uncommitted working tree)

Each item was fixed test-first, and the full suite passes (297 passed, 12 skipped).

- **Item 6, partly.** A call with no `max_tokens` now holds
  `budget_default_output_tokens` (default 4096) instead of $0 for output, and the
  README's "hard stop" wording now matches the behaviour.
- **Item 10, partly.** `install()` logs a warning when an installed SDK has no
  hookable methods.
- **Retry discipline (from the user-pain study).** 429s for `insufficient_quota`,
  OpenAI `*_spend_limit_exceeded` and Anthropic `enforced_spend_limit_reached` are no
  longer retried.
- **Security bug found during research.** Key rotation for Anthropic now replaces
  the header the client actually sends. Before, the client's own key travelled next
  to the rotated one.
- **Item 5, partly.** The classifier is now `Development Status :: 4 - Beta`.

### 5.2 Phase 1: Foundations (no behaviour change)

Do this first, because every later phase touches these files.

- **Item 18.** Split `_core.py` (2,000+ lines) along its existing seams. Split by
  moving code, not rewriting it; the public API is unchanged.
  - `_guard.py`: `Parry`, configuration, budgets API.
  - `_call.py`: the per-call lifecycle (`_Call`).
  - `_holds.py`: `_Hold`, `ToolReservation`.
  - `_keys.py`: `_Keyring`, the auth-header logic.
  - `_errors_classify.py`: retry, quota and rate-limit classification.
- **Item 19.** Move the tests in `tests/test_review_fixes.py` into the behaviour
  files they belong to, then delete it.
- **Item 9.** Test real SDKs in CI.
  - Add an `sdk-matrix` CI job that installs the actual `google-genai`, `groq`,
    `together`, `mistralai`, `cohere`, `ollama` and `boto3` (Bedrock) packages.
  - Extend the mock server so it speaks each provider's wire format.
  - Any provider that can't pass end to end is removed from the README's supported
    list until it can.
- **Item 5.** Release hygiene:
  - PyPI Trusted Publishing with signed attestations.
  - Tighten the Scorecard score; SLSA provenance if it's cheap.
- **Freeze the store protocol as v1.** *(My call; moved here from Phase 5, because
  Phase 2 changes the store.)*
  - Write `docs/store-protocol.md` describing today's Redis and SQLite layout
    (`{parry}:b:<scope>`, `{parry}:scopes`, the Lua scripts) as **protocol v1**.
  - Add a `{parry}:protocol` version key, written on first use.
  - Add a conformance suite.
  - **Rule for every 1.x minor:** a mixed fleet of old and new workers sharing one
    store keeps working.
    - New features that need new keys (parent links, per-scope mode, runs) write
      them *alongside* the v1 keys and activate only when configured.
    - Old workers ignore those keys and keep v1 semantics on the scopes they touch.
    - The docs say plainly that strict guarantees need every worker upgraded, and a
      new worker logs a warning when it sees an old one (via a heartbeat key with
      versions).
- **Item 17.** Governance files:
  - `GOVERNANCE.md`: decision-making, how to become a maintainer.
  - `COMPATIBILITY.md`: supported SDK ranges, Python range, deprecation policy of
    one minor release of warnings before removal.
  - A public roadmap that mirrors this document.

### 5.3 Phase 2: Budget correctness (the product)

**Item 8: pricing data.**
- **Source: LiteLLM's `model_prices_and_context_window.json`** (owner decision,
  2026-12-12).
  - MIT, except its `enterprise/` directory. About 7.5k entries, with
    `max_input_tokens` and `max_output_tokens`.
  - Extend the existing `scripts/sync_pricing.py` to emit max-output and
    context-window figures and embedding prices.
  - Run it in CI on a weekly schedule, opening a PR with the regenerated
    `pricing_generated.rs`; `--check` keeps failing CI when the file is stale.
- Ship the synced table compiled in, as today, so it works offline.
- Also allow a runtime override file (`PARRY_PRICING=path.json` or
  `guard.load_pricing(path)`), so a price change doesn't need a parry release.
- Hand-curated rows keep winning on an equal-length prefix.
- Add an opt-in `pricing_refresh="daily"`. It fetches the upstream JSON into a local
  cache file. It is off by default, because a library shouldn't make network calls
  unasked.
- Price embeddings too. It's cheap once the data is there, and closes part of item 14.

**Item 6: the rest of the budget leak.**
- **`budget_mode`, a property of each scope.** *(My call.)*
  - It is stored with the scope in the shared store, so one worker can't weaken
    another worker's guarantee on the same scope.
  - `set_budget(..., mode="strict")` sets it per scope; `Parry(budget_mode=...)` sets
    the guard-wide scope.
  - In a chain, the strictest mode of any scope in the chain applies.
- **`"reserve"` mode** (default; today's behaviour):
  - Admit on prompt cost.
  - Hold prompt plus `max_tokens`, or `budget_default_output_tokens` (4096) when
    `max_tokens` is absent.
  - The call that crosses the line is allowed to finish.
  - The per-model worst case is **not** used in this mode during 1.x. Holding 128k
    tokens for gpt-5 would refuse concurrent calls that work today.
- **`"strict"` mode** admits a call only if prompt plus worst-case output fits.
  - **Worst case.** `max_tokens` if set. Otherwise parry *injects*
    `max_tokens = min(model.max_output_tokens, context_window − prompt)`. This never
    truncates anything, because it equals what the model could produce anyway; it
    just makes the bound explicit.
  - **Unbounded models.** A model with no known max-output figure, called without
    `max_tokens`, is refused, the same fail-closed rule as unpriced models.
  - **Prompt-estimate error.** Strict turns on `exact_tokens="near_limit"`
    automatically, so the prompt side is counted exactly whenever it matters.
  - **Long streams.** A live stream renews its hold lease, so a hold's TTL can't
    expire under it.
  - **Window boundaries.** A call bills into the window it was admitted in, even if
    it settles after the window rolls.
  - **The promise, stated in the docs and asserted by tests and the benchmark:**
    spend never exceeds the limit, except by the residual error of provider-side
    token counting, which is measured and published.
- **`clamp_max_tokens=True`** (opt-in). When the remaining budget can't cover the
  worst case, parry *lowers* the request's `max_tokens` to what the budget can afford
  and records that it did, instead of refusing. That gives a truly hard cap without
  refusing work.
  - It changes output (truncation), so it is never on by default.
- `account_unread` (`.with_streaming_response`, where usage isn't visible) charges
  the same worst case as the hold, instead of 0 output tokens.

**Item 7: token counts.**
- Keep local tiktoken as the default.
- Add `exact_tokens="near_limit"` (opt-in). It calls Anthropic
  `/v1/messages/count_tokens` or OpenAI `/v1/responses/input_tokens` only when:
  - the local estimate lands within 20% of a budget or TPM limit, or
  - the request carries images, files or tools.
- Counts are cached by the existing payload hash.
- Either way, the ×1.3 Claude multiplier stays only as the offline fallback.

**Goal 2: nested budgets.** *(My call, from the builder check.)*

Today a nested `guard.scope()` *replaces* the outer scope: `_budget_scopes()`
returns only `[scope, GLOBAL]`. That behaviour stays, so nothing changes for 1.x
users. Chains are declared explicitly:

- **Static parents.** `set_budget("acme", 50, period="day", parent="org")` links a
  tenant to an org scope.
  - The link is stored with the scope in the shared store, so every worker sees the
    same chain.
  - `_budget_scopes()` walks the parent links, and the walk is cycle-checked when the
    parent is set.
- **Runs.** `with guard.run(budget=2.0) as run:` opens an ephemeral scope.
  - Its parent is whichever scope is active when it opens; a run inside a run nests.
  - A run's budget is a **ceiling**, not a carve-out. Sibling runs compete for the
    parent's remaining money; nothing is set aside when the run opens.
- **Atomic charging.** One `admit`/`settle` checks and charges the whole chain
  atomically. The backends already take a list of scopes.
- **Runs across processes.**
  - A run has a serialisable `run.id`. `guard.run(join=run_id)` re-enters it from
    another worker, for example a Celery task running a sub-agent.
  - Runs live in the store and expire `run_ttl` after their last activity.

**Goal 3: failure paths.**
- Write tests for each of these: interrupted stream; `incomplete` Responses-API
  result; retried call whose first attempt was billed; Anthropic cache-write tokens.
- Fix whatever fails.

**Loop breaker (item 14, from the user-pain study).**
- `guard.set_circuit(max_identical_calls=…, max_consecutive_errors=…)`, per scope.
- It raises `parry.LoopDetected`, and it is separate from dollar caps.

**Proof of correctness (item 15).**
- A published, reproducible benchmark: N concurrent workers against one shared
  budget.
- It measures overshoot for parry, for Pydantic AI `SpendLimits`, and for LiteLLM's
  proxy reservation where it can be run locally.
- The headline claim becomes a measured number, not an adjective.

### 5.4 Phase 3: Never silently off (items 10, 20, 21)

- **Transport-level hook.**
  - `parry.http_client()` returns an httpx or httpx2 client whose transport does
    usage metering, rate-limit header calibration, and key rotation from real
    response headers.
  - `parry.wrap(client)` installs it.
  - **`install()` alone keeps working exactly as today** *(my call)*: method hooks
    still meter usage, so users who never pass a client lose nothing.
  - Metering, header calibration and key rotation become one shared component,
    called from either the transport (when present) or the method hook (otherwise).
    It's one implementation with two entry points, and the method hook skips its
    part when it sees a parry transport on the client, so nothing is counted twice.
  - On the transport path, each real HTTP attempt is seen, which removes the
    guesswork around `_client.max_retries` (item 20).
- **`strict=True` on `install()`.** If an installed SDK can't be hooked, raise
  instead of warning.
- **Lead with explicit wrapping.** The docs present `guard.wrap(client)` first and
  `install()` second. That answers the "monkey-patching might be doing nothing"
  objection.
- **Rate-limit calibration (item 21).**
  - Add `Limiter::calibrate(...)` in Rust, fed from response headers:
    - OpenAI: `x-ratelimit-{limit,remaining,reset}-{requests,tokens}`.
    - Anthropic: `anthropic-ratelimit-*`.
    - Gemini: `RetryInfo.retryDelay` in the 429 body.
  - The hardcoded defaults apply only until the first response arrives.
  - Update Anthropic's stale 50 RPM default.
- **Added on 2026-12-22 after the community research:**
  - Budget threshold alerts next to the hard stop.
  - Call and time limits on a run, independent of dollars.
  - Reasoning tokens in stats, with a flag for answers that came back empty
    because reasoning used the whole output allowance.
  - Billing errors are final in every retry path.

### 5.5 Phase 4: Adoption (items 2, 3, 4, 13, 14, 15, 16)

- **Framework adapters**, each a thin package entry point:
  - LangGraph: per-graph-run budget.
  - OpenAI Agents SDK: per-run spending controller, matching OpenAI's cookbook
    pattern.
  - Pydantic AI: a `SpendLimits` store adapter, so Pydantic users get parry's
    reservations.
  - Claude Agent SDK: a cumulative budget across calls, where the SDK's own budget is
    per call only.
  - CrewAI: a shared ceiling across delegation.
- **OTel budget attributes** following the semantic-conventions-genai proposal
  (#425), plus a Grafana dashboard JSON in `examples/`. That covers item 13 without a
  hosted product.
- **Repositioning (items 3, 4).**
  - README and site lead with "per-tenant budgets that hold under concurrency", the
    benchmark number, and a comparison table with the soft-cap quotes and links.
  - Caching moves to a secondary section aimed at evals and CI.
  - State plainly what parry can't stop: leaked keys used elsewhere need provider-side
    caps.
- **Changed after research on 2026-12-22, approved by the owner:**
  - Pydantic AI gets a capability, not a `SpendLimits` store: a store can only read
    and add, so it cannot reserve.
  - Added: strict holds survive a dead worker, `guard.tool()` with a readable
    refusal, and spend and caps per agent. The CrewAI and Hugging Face forum threads
    ask for all three.
  - Not added: falling back to a cheaper model, because it changes program output.
- **One real case study** from a dogfooded workload or an early adopter (item 15).
- **Naming (item 16).** Keep `llm-parry`. Moving docs to a project domain or GitHub
  org is a later, owner-only call.

### 5.6 Phase 5: TypeScript hedge (item 1)

- **The store protocol is already frozen and documented** (Phase 1, §5.2) and has
  been extended through Phase 2.
- **Before any TS client starts:**
  - Publish the conformance suite as a language-neutral fixture set: request and
    expected-state JSON pairs.
  - Bring `store-protocol.md` up to date, covering each Lua script's contract,
    hold/settle semantics, the clock source (`redis.call('TIME')`), parent links and
    runs.
- **TypeScript client.** Build `@parry/budget`, a TS client that only does
  admit/settle against the store, wrapping the Vercel AI SDK and the official SDKs
  through their fetch hooks. Build it only after a stated demand signal (§7).

### 5.7 Breaking changes, batched into 2.0 (items 11, 12)

- **Item 12.** `cache_partition` defaults to `"scope"`: tenants never share cache
  entries unless they opt in. This only affects code that uses scopes.
- **Item 11.** No cache for requests that explicitly set `temperature > 0` without a
  `seed`, or that set `n > 1`; `cache="always"` restores today's behaviour.
  Requests with temperature *unset* keep caching, so the eval and notebook loop
  still works. (My call; see §7.)
- **Deprecation warnings** for both ship in the last 1.x minor release.

### 5.8 Release mapping *(my call)*

- **1.1:** Phase 1, plus the fixes already done (§5.1).
- **1.2:** Phase 2 (budget correctness).
- **1.3:** Phase 3 (never silently off).
- **1.4:** Phase 4 (adoption).
- **1.5:** the last 1.x release. It carries the deprecation warnings for §5.7 and
  nothing else new.
- **2.0:** the §5.7 breaking changes. The protocol stays v1-compatible unless a
  concrete need forces a v2.
- **Phase 5's TS client** ships on its own npm version line whenever its demand
  signal fires.

## 6. Problem-by-problem map

| # | Problem | Where it's handled |
|---|---|---|
| 1 | Python-only | §5.2 protocol freeze, §5.6 gated TS client |
| 2 | In-process ceiling | Repositioned as the strength: §1, §5.5; explicit wrap §5.4 |
| 3 | Exact cache low value | Demoted in messaging §5.5; safer defaults §5.7 |
| 4 | Commoditisation | Differentiate on strictness, nesting, failure accounting, adapters §5.3, §5.5 |
| 5 | Bus factor, label | Label done §5.1; signing + governance §5.2; second maintainer §7 |
| 6 | Budget leak | Partly done §5.1; rest §5.3 |
| 7 | Approximate tokens | §5.3 exact counting near limits |
| 8 | Pricing | §5.3 synced source + runtime override |
| 9 | Fake-only provider tests | §5.2 real-SDK CI matrix |
| 10 | Silent fail-open | Warning done §5.1; strict mode + transport §5.4 |
| 11 | Caching sampled output | §5.7 (2.0) |
| 12 | Tenant-blind cache | Opt-in exists; default flips in 2.0 §5.7 |
| 13 | No visibility | OTel attributes + Grafana file §5.5 |
| 14 | Missing capabilities | Embeddings pricing, loop breaker, nested budgets in scope; routing/vault are non-goals |
| 15 | No proof | Concurrency benchmark §5.3, case study §5.5 |
| 16 | Naming / domain | Keep name; domain is owner's call §5.5 |
| 17 | Governance | §5.2 |
| 18 | `_core.py` size | §5.2 split |
| 19 | `test_review_fixes.py` | §5.2 |
| 20 | Retry layers via private field | §5.4 transport metering |
| 21 | Tier-1 rate defaults | §5.4 header calibration |

## 7. Decisions

1. **Pricing source: LiteLLM JSON** (owner, 2026-12-12).
2. **Item 11 default for 2.0:** cache unless the request explicitly sets
   `temperature > 0` without a `seed`, or sets `n > 1` (proposal accepted by
   default; the owner may revisit before 1.5).
3. **TypeScript demand signal:** 5 independent GitHub issues asking
   for it, or one adopter committing to dogfood it (proposal accepted by default).
4. **Second maintainer:** open, owner-only. Recruit from early adopters of the
   framework adapters, or from contributors. Not a build task.

## 8. Left to the builder

- Exact module boundaries in the `_core.py` split, within the seams in §5.2.
- Mock-server structure for each provider's wire format.
- The exact `exact_tokens` threshold (20% is a starting point).
- Benchmark harness design, as long as it's reproducible from the repo.
- How the transport hook fabricates a response on a cache hit.
- Order of work within a phase.
