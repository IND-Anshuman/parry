# Architecture

```
python/parry/                     src/ (Rust, compiled to parry._parry_native)
├── __init__.py   public API      ├── lib.rs         module definition
├── _patch.py     SDK hooks       ├── cache.rs       blake3 key + moka LRU/TTL
├── _guard.py     Parry guard     ├── rate_limit.rs  governor token buckets
├── _call.py      per-call flow   ├── cost.rs        pricing table + ledger
├── _holds.py     budget holds    ├── retry.rs       backoff + classification
├── _strict.py    strict budgets  └── tokenize.rs    canonical JSON, tiktoken
├── _runs.py      parents, runs
├── _exact.py     exact counts
├── _circuit.py   loop breaker
├── _pricing.py   price files, refresh
├── _lua.py       Redis scripts
├── _keys.py      key rotation
├── _stats.py     stats, events
├── _errors_classify.py  429 vs quota
├── _core.py      compat re-exports
├── _adapters.py  per-endpoint
├── _stream.py    stream proxies
├── _storage.py   SQLite
└── integrations/ LangChain, LlamaIndex
```

## The split

**Rust** holds the state that has to be fast and thread-safe and never needs
a Python object. That's the cache (values are strings), the rate-limit
buckets, the spend ledger, the retry policy, request canonicalisation and
token counting. Every type is `Sync` and frozen, so one instance can be shared
across threads and asyncio tasks with no Python-level locking. Hashing and
token counting release the GIL.

**Python** handles everything that touches SDK objects: replacing methods,
serialising pydantic responses, wrapping streams, raising exceptions, and
sleeping. Sleeping lives in Python because sync code has to `time.sleep` and
async code has to `await asyncio.sleep`. The rate limiter's `try_acquire`
therefore returns "seconds to wait" instead of blocking.

## A call, step by step

1. **Hook.** `Completions.create` (and the other seven targets) is replaced
   by a function that calls `_state.active_guard(self)`. With no guard, it
   calls the original method and nothing else happens.
2. **`_Call`** (`_call.py`, created by `Parry` in `_guard.py`). Collects the model, whether this is a stream, whether it came
   through `.with_raw_response` (detected by the `X-Stainless-Raw-Response`
   header the SDK adds), and the cache key. The key is
   `blake3(provider:endpoint:base_url ∥ canonical_json(semantic kwargs))`.
3. **Cache lookup** (non-streaming only): moka, then SQLite if enabled. On a
   hit, the stored JSON is validated back into the original SDK type
   (`ChatCompletion`, `Message`, `Response`, ...). Raw-response calls get a
   `CachedRawResponse` with `.parse()` and `.headers`.
4. **Loop check and budget admission.** The loop breaker (`_circuit.py`) runs
   first, before the cache lookup, if `set_circuit` set a rule. Then, if a
   budget applies, the guard resolves the scope's chain of parents (`_runs.py`,
   cached for 5 seconds on shared stores). If `exact_tokens` is on and the
   call is near a limit or carries tools or media, it asks the provider to
   count the prompt (`_exact.py`). Then it sends the store two sets of terms in
   one atomic `admit`: the **reserve** terms (prompt plus the output allowance)
   and the **strict** terms (prompt plus worst-case output, `_strict.py`). The
   store applies the strict terms if any scope in the chain is strict, because
   only it knows every scope's mode. A strict call without a `max_tokens` gets
   one injected into the request. The hold it returns is settled with the real
   cost, together with the window each scope was in at admission.
5. **Rate limit:** non-blocking `try_acquire`, and the caller sleeps for as
   long as it says.
6. **Original `create`**, inside the retry loop. Each retry reacquires a
   rate-limit slot.
7. **Completion:**
   - non-streaming: read `usage`, record the cost, store the response
   - streaming: return a transparent proxy that feeds an accumulator. When
     the stream ends, it records usage (from the stream, or estimated) and
     caches the rebuilt response if the stream was text only and completed
   - Bookkeeping errors are logged and never reach the caller.
   - A failed attempt that the provider may have billed (a timeout) is charged
     before the retry decision. See
     [budget-correctness.md](budget-correctness.md) for the bounds each budget
     mode keeps.

## Why patch the class instead of the client?

Users create clients everywhere: inside LangChain, inside LlamaIndex, inside
their own helpers. Patching the resource *class* catches all of them,
including clients created before `install()` ran. `with_raw_response`
wrappers bind `self.create` lazily, so they see the hook too. The hooks are
inert without a guard, so importing parry by itself changes nothing.

`parry.wrap(client)` uses the same hooks but binds a guard to one client
object, so other clients stay untouched. It is the better default when you
create the client yourself: it also covers the layer below.

## The transport

A method hook can't see what happens under it: the SDK's own retries, the
response headers, or a method parry has no hook for. `_transport.py` wraps the
transport of an `httpx` or `httpx2` client, by duck typing, since the two
libraries share no classes. `wrap()` puts it on the SDK's HTTP client and
`http_client()` returns a client that has it.

A context variable holds the call whose request is being sent. If it is set,
the request is one attempt of a hooked call: the transport counts it, picks the
key, reads the headers and tells the SDK not to retry (`x-should-retry: false`)
so parry's backoff is the only one. If it isn't, no hook saw the request:
`_wire.py` recognises the endpoint from the URL and body, and the transport
admits and bills the request itself. Either way a request is billed once.

SDKs turn any exception from a transport into a connection error and retry it.
A refusal therefore travels as a response whose status check raises the parry
exception.

## SDK compatibility

The hooks rely on:

- `openai.resources.chat.completions.Completions.create` / `AsyncCompletions`
- `openai.resources.responses.Responses.create` / `AsyncResponses`
- `anthropic.resources.messages.Messages.create` / `AsyncMessages`
- `anthropic.resources.beta.messages.Messages.create` / `AsyncMessages`
- the Stainless `X-Stainless-Raw-Response` header convention
- pydantic v2 `model_dump_json` / `model_validate_json` on response types

Missing targets are skipped. CI runs the suite against the newest SDKs and
against a pinned older pair so that SDK changes that break the hooks show up
as test failures.
