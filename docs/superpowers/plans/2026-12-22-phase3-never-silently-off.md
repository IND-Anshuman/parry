# Phase 3: Never silently off (release 1.3.0)

**Spec:** `docs/superpowers/specs/2026-12-12-budget-engine-direction-design.md` §5.4.
**Constraints:** no breaking 1.x changes, store protocol stays v1, no commits, no
network in tests, one full test run at the end.

## Decisions

1. **Transport (`_transport.py`).** `SyncTransport` / `AsyncTransport` wrap any
   httpx or httpx2 transport by duck typing.
   - A request sent by a hooked method (`_state.current_call` is set) is one
     *attempt* of that call. The transport rotates the key, reads the headers,
     charges timed-out attempts and counts attempts. Metering stays with the
     method hook.
   - A request no hook saw is a *wire* call. The transport admits, rate-limits
     and bills it from the JSON or SSE body, reusing `_Call` with `kind="wire"`.
     It never reads or writes the cache.
   - A refusal reaches SDK callers as the parry exception itself, not as the
     SDK's connection error.
2. **Who retries.** With a transport and `retry=True`, a failing status is
   marked `x-should-retry: false`, so parry is the only retry layer and
   `max_attempts` counts real HTTP attempts. Billing errors are marked final
   even with `retry=False`.
3. **Shared clients.** `wrap(client)` meters unhooked requests only when the
   HTTP client was made by the SDK. A caller-supplied `httpx.Client` may serve
   other clients, so there the transport only assists hooked calls.
4. **Calibration.** Explicit `set_rate_limit` rules always win; calibrated
   values replace only the built-in defaults. OpenAI-style request limits whose
   reset implies a daily window are not read as per-minute. Anthropic token
   limits are not applied, because they exclude cached input and `max_tokens`,
   which parry's token bucket counts. With a key pool the reading rests the key
   instead of changing the model's limit.
5. **Run limits** use two extra scopes per run in the existing store
   (`run:<id>:calls`, `run:<id>:deadline`), so joined workers share them with no
   protocol change.
6. **M5.** A charge that fails after admission is queued in memory and settled
   before the next admission.

## Tasks

- [x] Rust: `RateLimit.calibrate`, default Anthropic 1,000 RPM, retry classifier
      calls the Python billing check
- [x] `_calibrate.py`, `_errors_classify.py`
- [x] `_transport.py`, `_wire.py`, `http_client`, `wrap`, `install(strict=True)`
- [x] `_alerts.py`, run limits, `RunLimitExceeded`
- [x] Reasoning tokens in usage, stats, events, doctor
- [x] Late charges
- [x] Tests, docs, changelog, version
