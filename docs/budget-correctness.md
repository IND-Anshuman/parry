# Budget correctness

This page says exactly how far spend can go past a budget, what each bound
depends on, and which test pins it. If a statement here stops being true, the
test named next to it fails.

Every budget scope has a mode: `"reserve"` or `"strict"`. The guard-wide
`max_cost_usd` is a scope too (`budget_mode=` on `Parry(...)` sets its mode).

```python
guard = Parry(max_cost_usd=10, budget_mode="strict")   # the guard-wide limit
guard.set_budget("acme", 50.0, period="day", mode="strict")
```

## The two modes

### reserve (the default)

A call is let in when its prompt fits. While it runs, it holds its prompt
estimate plus its output allowance against every scope it touches: `max_tokens`
(or `max_completion_tokens`, `max_output_tokens`) if the call sets one, else
`guard.budget_default_output_tokens` (4096). The check and the hold are one
atomic step.

**Bound:** spend can pass the limit by at most one call's output per concurrent
call. The call that crosses the line because of its output finishes, and every
call after it is refused.

Pinned by `test_reserve_overshoot_bounded_by_one_output_per_worker`
(`tests/test_budget_bench.py`).

### strict

A call is let in only when its prompt plus its **worst-case output** fits. The
worst case is the call's own `max_tokens`. When the call has none, it is the
model's maximum output (cut to what the context window leaves after the
prompt), and parry puts that number into the request so the provider cannot
exceed it:

| Endpoint | Parameter parry injects |
|---|---|
| OpenAI chat completions (OpenAI or Azure OpenAI host) | `max_completion_tokens` |
| OpenAI SDK pointed at another host (Groq, Together, Mistral, a local server, a proxy) | `max_tokens` |
| OpenAI Responses | `max_output_tokens` |
| Anthropic messages | `max_tokens` |

A caller's own cap is never raised or replaced, except by `clamp_max_tokens`
below. parry picks the parameter by the client's `base_url` host: `api.openai.com`
and `*.openai.azure.com`, `*.cognitiveservices.azure.com` and
`*.services.ai.azure.com` get `max_completion_tokens`, any other host gets
`max_tokens`. Pinned by `test_strict_injects_max_tokens`,
`test_output_param_follows_the_base_url` and
`test_responses_injection_uses_max_output_tokens`
(`tests/test_budget_modes.py`).

**Bound:** spend never goes over the limit, except for the error in the
prompt-token count and the known exceptions below. Every worst-case figure
(the hold, the admission estimate, the clamp and the stream estimate) is priced
at the request's own tier, so a `service_tier="priority"` call is held at the
priority rate, in reserve mode as well as strict (so a priority call near a
reserve-mode limit is refused sooner than a standard one). Pinned by `test_strict_hold_is_priced_at_the_requests_tier`,
`test_priority_call_is_refused_when_only_the_standard_price_fits`,
`test_clamp_uses_the_requests_tier` and
`test_stream_estimate_is_priced_at_the_requests_tier`. parry counts the prompt locally, so a prompt it
undercounts can cost more than it held. With
`exact_tokens="near_limit"` parry asks the provider to count the prompt when the
call is within 20% of a limit or carries tools or media, which narrows the
error where it matters.

Pinned by `test_strict_never_overshoots_small_run` (zero overshoot when the
count is exact), `test_strict_prompt_error_stays_within_residual` (overshoot
stays inside the prompt error when the count is off by 10%) and
`test_chain_admit_is_atomic_under_concurrency` (concurrent calls cannot share
one headroom across a chain). The first two are in `tests/test_budget_bench.py`,
the third in `tests/test_nested_budgets.py`.

What strict refuses:

- **A call with no output bound.** If the call sets no cap and parry does not
  know the model's maximum output, the call raises `parry.UnboundedOutput` (a
  `BudgetExceeded`). Pass `max_tokens`, or tell parry the limit with
  `guard.set_pricing(model, ..., max_output_tokens=...)`. Pinned by
  `test_strict_unbounded_model_without_max_tokens_is_refused`.
- **A call parry can't cap.** Google Gen AI, Ollama, Cohere and Bedrock have no
  request parameter parry injects. Under a strict scope they are refused with
  `UnboundedOutput` unless the call itself carries a `max_tokens`,
  `max_completion_tokens` or `max_output_tokens` key.

`clamp_max_tokens=True` changes the refusal for lack of room: parry lowers the
call's cap to what the tightest scope can still afford and admits it, if at
least 16 tokens fit. Without it the call is refused with `BudgetExceeded`.
`stats().clamped_requests` counts the lowered calls.

### A worker that dies mid-call

On a shared store every hold has a lease (`hold_ttl`, 900 s). When a worker dies
after the provider accepted its request, the lease runs out, but the call may
still be billed. So a lease that runs out proves nothing about the money:

- a **strict** scope keeps counting the hold. It goes away when the call is
  settled after all (which replaces it, and is not charged on top), when the
  budget's period ends, or on `guard.reset_budgets()`.
- a **reserve** scope frees it, as before.

A strict budget with no period therefore loses the held amount for good if a
worker crashes. Give long-lived strict budgets a period, or reset them. The
`parry.budget.held` metric shows money stuck this way.
Every worker on the store must run 1.4 or later: an older one still
frees expired holds (`test_strict_never_gives_back_a_dead_workers_hold`).

### Known exceptions to the strict bound

These can push spend past a strict limit:

- **The SDK's own retries, with `install()` alone.** An SDK client built with
  `max_retries > 0` retries inside the SDK, below parry, and a retry the provider
  bills is invisible. Since 1.3 a client passed to `guard.wrap()` (OpenAI,
  Anthropic, Groq, Together, Ollama) doesn't have this gap: parry sees every HTTP
  attempt, bills one that timed out, and admits the next one against the
  budget. For other clients set `max_retries=0` and let parry retry.
- **`with_streaming_response` usage.** parry cannot read usage from these
  calls, so it charges the hold, not the real usage.
- **Providers without a token-count endpoint.** `exact_tokens` falls back to
  the local estimate for them.
- **Cached strict answers.** The cache key is computed before parry injects
  `max_tokens`. A response produced under an injected cap (the model's maximum
  output) can be served later to the same prompt from a guard with no strict
  budget. A response cut short by `clamp_max_tokens` is never cached
  (`test_clamped_response_is_not_cached_under_the_unclamped_key`).
- **Anthropic prompt-cache writes.** The hold prices the prompt at the standard
  input rate. A call that writes to Anthropic's prompt cache bills those
  tokens at 1.25x (5 minute) or 2x (1 hour) the input rate, and the hold does
  not include that premium. parry cannot tell from the request how many prompt
  tokens will be written, and holding the 2x rate for every Anthropic prompt
  would refuse calls that fit. The overshoot is at most the premium on the
  written tokens, per call. Cache reads and the priority tier
  are priced correctly (batch is not sent through the hold path).
- **Slow non-streaming calls.** Only streams renew their hold. A non-streaming
  call that runs longer than `hold_ttl` (900 s by default) loses its hold on the
  reserve scopes of a shared store, and other workers see that money as free
  until it settles. Strict scopes keep counting it (next section).
- **Claude Agent SDK calls.** The SDK enforces its own limit between steps, in
  another process, so a call can end a little above what parry held for it.
- **Parent links on other workers.** A parent link set on one worker reaches the
  others within `META_TTL` (5 s). During that time the new ancestor is not
  checked on those workers.
- **Two workers closing a cycle.** The cycle check reads the store before the
  write, so two workers that each set one half of a cycle (A to B, B to A) at
  the same moment can both pass it. The chain walk then stops at the repeat.

## Scopes that depend on each other

**Parents.** `guard.set_budget("acme", 50, parent="org")` links a scope to a
parent. A call under `acme` is checked against `acme` and `org` (and the
guard-wide limit) in one atomic step, and every level is charged. The chain
can be 8 levels deep (the scope included), and a cycle, an unknown parent or a
link that would make the chain deeper than that is refused with `ValueError`
(`test_parent_depth_capped`, and for a scope that already has children
`test_linking_a_scope_with_descendants_counts_their_depth`; a custom state store
that does not implement `scope_names()` cannot report children, so only the
ancestors are measured there).
`set_budget()` without `mode=` or `parent=` keeps what is stored, so changing a
limit never turns a strict scope into a reserve one. If any scope in a chain is
strict, the whole chain is checked as strict.

**Runs.** `guard.run(budget)` opens a scope that expires after `run_ttl` idle
seconds (default 3600). It is a **ceiling**: it can only spend what its parent
still has, and its budget is not carved out of the parent's. Two runs of $5
under a $9 parent share the $9. Any call, settle, reconfigure or hold renewal by a running stream renews the TTL (a stream renews at least once a second).
`run.id` can be handed to another process, which joins with
`guard.run(join=run.id)` and spends from the same budget. This needs a shared
`state=`. Pinned by `test_run_is_a_ceiling_not_a_carve_out` and
`test_run_id_join_from_second_guard`.

**Propagation delay.** A guard caches a scope's chain (its modes and parents)
for `META_TTL`, 5 seconds, when the state is shared (SQLite or Redis). A mode or
parent changed by one worker reaches the others within 5 seconds. Budget
amounts are not cached: spend and holds are read from the store on every
admission. An in-process state has no delay. Pinned by
`test_chain_is_cached_on_shared_state_only` and
`test_chain_cache_entries_expire`.

## Calls that settle late

A budget with a `period` bills a call to the window the call was **admitted**
in. If the window rolls while the call is in flight, the charge goes to the
closed window and the new window starts at zero. The charge is dropped, not
moved. The same applies to `reset_budgets()`, `reset_stats()` and to a
`set_budget` that changes the period: a call admitted before any of them is not
billed after it. Pinned by `test_settle_after_window_roll_skips_charge`
(`tests/test_strict_store.py`).

## Failure paths

- A stream cut off before it ends bills the output seen so far, estimated from
  the streamed text when the provider sent no usage.
- An attempt that times out is charged: its prompt in reserve mode, its prompt
  and worst-case output in strict mode. Connection and pool timeouts, which
  fire before the request is sent, are not charged.
- A call retried after a 5xx is charged once.
- `account_unread` (a response parry cannot read) charges the default output
  allowance when the call set no `max_tokens`.
- Anthropic cache writes bill at the write rate, for 5-minute and 1-hour
  writes, in streams and in plain calls.

These are pinned by `tests/test_failure_paths.py`.

## Mixed fleets

Several workers can share one budget through `state="sqlite:///..."` or
`state="redis://..."`. Modes and parents are new keys and a new table next to
the protocol v1 ones, so a 1.1 worker keeps working on a store that 1.2 workers
use. It does not know about them, though. It admits every call as reserve,
ignores parents, and its `remove()` of a scope leaves the new metadata behind
(a 1.2 worker clears it when it next creates that scope).

So **the strict guarantee holds only while every worker on the store runs
1.2 or later.** Each worker writes a heartbeat and logs a warning when it sees
an older `major.minor`. Workers older than 1.1 write none and are not detected.
The store format is described in [store-protocol.md](store-protocol.md).

## The benchmark

`benches/budget_bench.py` drives the real OpenAI SDK through an in-memory
transport against one shared SQLite budget, with a mock provider that prices
and tallies every request. It reports how far the provider's own tally goes
past the limit.

```bash
python benches/budget_bench.py --workers 32 --calls 20 --update-docs
```

`--update-docs` rewrites the block below. `--processes` uses processes instead
of threads and `--redis URL` shares the budget through Redis. Competitors
(pydantic-ai, a LiteLLM proxy) are listed as skipped when they are not
installed.

<!-- BUDGET-BENCH:START -->
| Setup | Workers x calls | Admitted | Refused | Billed USD | Limit USD | Overshoot USD | Overshoot |
|---|---|---|---|---|---|---|---|
| parry reserve | 32 x 20 | 51 | 589 | 0.484432 | 0.500000 | 0.000000 | 0.00% |
| parry strict | 32 x 20 | 47 | 593 | 0.488514 | 0.500000 | 0.000000 | 0.00% |
| parry strict, prompt error 10% | 32 x 20 | 44 | 596 | 0.483094 | 0.500000 | 0.000000 | 0.00% |
- skipped: pydantic-ai not installed
- skipped: set LITELLM_PROXY_URL to a local LiteLLM proxy
<!-- BUDGET-BENCH:END -->

Measured on 2026-12-22 on Windows, Python 3.14.7 from `.venv`, release build,
with the default settings of `python benches/budget_bench.py --update-docs`: 32
worker threads of 20 calls each, one shared SQLite budget of $0.50, a mock
provider with no network (model priced at $1 / $10 per million tokens, maximum
output 2000 tokens). The strict rows bill the provider's own tally to $0.488514
and $0.483094, under the limit. In this run the reserve row also stayed under
the limit ($0.484432). Reserve mode can overshoot by one call's output: an
earlier run of the same settings overshot by $0.001414 (0.28%), so the reserve
row varies between runs and strict does not. Redis and process-based runs
(`--redis`, `--processes`) were not run for this table, so no claim here covers
them.
