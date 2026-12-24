# Store protocol v1

parry shares budgets and rate limits between processes through a state store
(`Parry(state="sqlite:///..." | "redis://...")`). This page describes the
store layout exactly, so that another implementation, such as a client in a
different language, can read and write the same keys and tables. Release 1.1
freezes it as protocol v1.

The reference implementation is `BudgetBook` in `parry/_budget.py`. The two
shared backends are `SQLiteState` and `RedisState` in `parry/_backends.py`.
Where this page and the code disagree, the code wins and this page has a bug.

## Versioning

A store records the protocol version it was created with. Every worker
checks it before its first operation and refuses a store written by a
different version, with a `StateUnavailable` error that says to upgrade.

| Backend | Where | Written |
|---|---|---|
| Redis | the string `{p}protocol` | by the `protocol` script, with `SET NX`, before the first other script of each `RedisState` |
| SQLite | the row `('protocol', '1')` in `parry_meta` | by `INSERT OR IGNORE` when the file is opened |

The current version is `PROTOCOL_VERSION = 1`. `BudgetState.protocol()` returns
the version a worker speaks.

**The 1.x rule.** Within parry 1.x, a new feature that needs shared state adds
new keys or tables next to the v1 ones. It stays inactive until someone
configures it. A worker that doesn't know the feature ignores the new keys and
keeps v1 behaviour. The v1 keys, scripts and tables below never change the
meaning or position of existing arguments, returns, keys or columns. Parry 1.2
adds optional trailing ones (see "v1 additions in parry 1.2").

The catch: a guarantee that depends on a new feature holds only when every
worker sharing the store has been upgraded. An old worker doesn't enforce what
it doesn't know about.

**Heartbeat.** To make that visible, each worker announces itself in the store
and warns about older ones.

- Every `HEARTBEAT_INTERVAL` (60 seconds) at most, after an `admit` and after a
  shared `acquire`, a worker writes `{"parry": <version>, "protocol": 1,
  "seen": <unix time>}` under a random worker id.
- It then reads the other entries. An entry whose `seen` is older than
  `WORKER_TTL` (300 seconds) is stale and is deleted.
- If a live entry has a lower parry `major.minor` than this worker's, the
  worker logs one warning per such version: budget features added after that
  version are enforced only once every worker is upgraded.
- The heartbeat never fails a call. Every error is logged at DEBUG and
  dropped, and the next beat is a full interval later. `BudgetState.workers()`
  returns the live entries.
- Workers older than 1.1 write no heartbeat, so they are not detected.

## Redis keys

`{p}` is the key prefix. It defaults to `{parry}:`. The braces are a Redis
Cluster hash tag, so every key of one prefix lands in one slot and the
scripts can touch several keys at once. A custom prefix should keep a
hash-tagged part, for example `{myapp}:`, and each application sharing a Redis
needs its own.

`<scope>` is the scope name and `<key>` the rate-limit key, both as given.

| Key | Type | Contents | Written by | Expiry |
|---|---|---|---|---|
| `{p}b:<scope>` | hash | `lim` (limit in dollars, `''` for none), `period` (seconds, `''` for none), `start` (window start, unix seconds), `spent` | `configure` (creates and updates), `admit` and `settle` (add to `spent`), the window roll inside every script that loads the scope, `reset` | none |
| `{p}h:<scope>` | hash | hold id to held amount in dollars | `admit` (adds), `resize` (replaces), `settle` (removes), the purge of expired holds | none; Redis drops the key when it is empty |
| `{p}x:<scope>` | sorted set | hold id scored by its lease expiry, in unix seconds | the same scripts as `{p}h:<scope>`, always together with it | none; same |
| `{p}scopes` | set | every configured scope name | `configure` (`SADD`) and `remove` (`SREM`, outside Lua) | none |
| `{p}protocol` | string | the protocol version, `1` | `protocol` (`SET NX`) | none |
| `{p}workers` | hash | worker id to JSON `{"parry", "protocol", "seen"}` | the heartbeat, outside Lua (`HSET`, `HDEL` of stale ids) | the whole key gets `EXPIRE` of `WORKER_TTL * 4` (1200 s) on each beat |
| `{p}r:<key>\x00tokens` | string | token-bucket theoretical arrival time (TAT), unix seconds, 6 decimals | `acquire` | `PX` set on each write to the time until TAT, plus 1000 ms |
| `{p}r:<key>\x00requests` | string | request-bucket TAT, same format | `acquire` | same |

`\x00` is a NUL byte. The response cache, if used, keeps entries under
`{p}c:`; it is separate from the state store and not part of this protocol.

`remove(scope)` is `DEL` of the three keys `{p}b:`, `{p}h:` and `{p}x:` of that
scope plus `SREM` of `{p}scopes`. These are plain commands, not a script.
`reset()` reads `{p}scopes` and runs the `reset` script once per scope.

Floats cross the script boundary as text: Python `repr(float)` going in,
`%.17g` coming out. A scope with no limit is stored with `lim` equal to `''`
and returned by `status` as an empty first element.

## Lua scripts

Each script is one atomic step on the server. Eight do the work; `protocol` is
the ninth and only guards the version. Parry 1.2 adds a tenth, `meta`, and
optional trailing keys and arguments on `admit`, `settle` and `configure`; they
are described under "v1 additions in parry 1.2" and the layouts below are the v1
calls. Scripts are registered with
`register_script`, so the client sends `EVALSHA` and falls back to `EVAL`.

**Shared prelude.** Every script except `protocol` starts with it.

- `now()` is `redis.call('TIME')` as seconds with microseconds. The server
  clock is the only clock, so hosts never disagree.
- `f(x)` formats a number as `%.17g`.
- `load(bkey, hkey, xkey, t)` reads one scope and returns `{lim|false, spent,
  held}`, or nil when the hash has no `spent` field (the scope doesn't exist).
  Before returning it applies two repairs. If the scope has a `period` and `t
  >= start + period`, the window has rolled: `spent` becomes 0 and `start` is
  set to `floor(t / period) * period`. Holds are not touched by a roll. Then it
  purges expired holds: every id in `{p}x:` scored at or below `t` is removed
  from both `{p}x:` and `{p}h:`. `held` is the sum of what is left in `{p}h:`.

In the layouts below, "triple" means the three keys `{p}b:<scope>`,
`{p}h:<scope>`, `{p}x:<scope>`, in that order, repeated per scope.

### `admit`

| | |
|---|---|
| KEYS | one triple per requested scope, in request order (duplicates already removed) |
| ARGV | 1 `n` (scope count), 2 `need`, 3 `hold`, 4 `charge`, 5 `unpriced` (`0`/`1`), 6 `exhausted_check` (`0`/`1`), 7 `hold_id` (`''` when `hold` is 0), 8 `ttl` (hold lease, seconds) |
| Returns | `{0, mask}` when admitted, else `{1, mask, kind, index, committed, limit}` |

`mask` is a string with one character per scope, `1` if the scope exists. The
client reports the existing scopes from it. On a rejection `kind` is
`exhausted`, `unpriced` or `estimate`, `index` is the 1-based position of the
refusing scope and `committed` and `limit` are `%.17g` text.

The script loads every scope first, then applies the admission rule to each
existing scope that has a limit, in order, and returns on the first refusal
without writing anything. Only when all pass does it write, for each existing
scope: add `charge` to `spent` if it is not 0, and, if `hold` is positive,
`HSET` the hold id in `{p}h:` and `ZADD` it to `{p}x:` with score `t + ttl`. A
rejected admit still rolls windows and purges expired holds, because `load`
does. The client generates the hold id (a random hex string) only when `hold`
is positive, and returns no hold when no scope exists. With no scopes at all
it does not call the script.

### `check`

| | |
|---|---|
| KEYS | one triple per scope |
| ARGV | 1 `n`, 2 `need`, 3 `own_hold` id (`''` for none) |
| Returns | `{0}`, or `{1, index, committed, limit}` (kind is always `estimate`) |

Read-only apart from the repairs `load` makes. For each existing limited
scope it computes `committed = spent + held - own`, where `own` is the amount
of the caller's hold in that scope's `{p}h:` hash (0 if absent), and refuses
when `committed + need > limit`. The exhausted rule is not applied.

### `settle`

| | |
|---|---|
| KEYS | one triple per scope, over the union of the charged scopes and the scopes the released hold covers |
| ARGV | 1 `n`, 2 `hold_id` (`''` for none), then `n` charge amounts, one per scope in KEYS order |
| Returns | `0` |

For each scope: if the charge is not 0 and the scope exists, add it to
`spent`; then, if a hold id is given, `HDEL` it from `{p}h:` and `ZREM` it from
`{p}x:`. Charge and release happen in one script, so the cost is never both
uncounted and unheld. A charge on a scope that doesn't exist is dropped.
`release` is `settle` with no charges.

The Redis client finds the scopes of a hold from a map in its own process, kept
when `admit` returned the hold. Settling, releasing or resizing a hold from
another process is a no-op for the hold part; its lease then expires. The
SQLite backend stores the scopes with the hold and has no such limit.

### `resize`

| | |
|---|---|
| KEYS | four keys per scope the hold covers: `{p}b:<scope>`, `{p}h:<scope>`, `{p}x:<scope>`, `{p}m:<scope>` |
| ARGV | 1 `hold_id`, 2 `amount`, 3 `ttl` |
| Returns | `0` |

For each scope where the hold exists, replace its amount and move its lease
expiry to `t + ttl`. Resizing renews the lease, so a long stream keeps its
hold alive. It also renews the expiry of a TTL scope (a run), like `admit` and
`settle`, so a run does not expire under a stream still billed to it. A hold
that was already purged is not recreated; `resize` does not run `load`, so a hold that expired but has not been purged yet is renewed.

### `configure`

| | |
|---|---|
| KEYS | 1 `{p}b:<scope>`, 2 `{p}scopes` |
| ARGV | 1 scope name, 2 limit (`''` for none), 3 period (`''` for none) |
| Returns | `0` |

Adds the scope to `{p}scopes`. If the budget hash is new it is created with
`lim`, `period`, `start` set to the start of the current window (or `t` when
there is no period) and `spent` 0. If it exists, `lim` and `period` are
replaced and `spent` is kept; `start` is reset only when the period changed.

### `status`

| | |
|---|---|
| KEYS | one triple |
| ARGV | none |
| Returns | `{}` when the scope doesn't exist, else `{limit, spent, held}` as text, `limit` empty when there is none |

### `reset`

| | |
|---|---|
| KEYS | 1 `{p}b:<scope>` |
| ARGV | none |
| Returns | `0` |

If the scope exists, sets `spent` to 0 and restarts the window at `t` (not
aligned to its period, so a call admitted earlier in the same period sees a
later start and is not billed to the new window). The next roll realigns it, so
the first window after a reset is shorter than the period: a `"day"` budget reset
at 10:00 UTC rolls at the next 00:00 UTC.
Limits and holds are kept. The client calls it once per member
of `{p}scopes`, so a reset is atomic per scope but not across scopes.

### `acquire`

| | |
|---|---|
| KEYS | 1 `{p}r:<key>\x00tokens`, 2 `{p}r:<key>\x00requests` |
| ARGV | 1 `tpm`, 2 `rpm`, 3 `burst`, 4 `tokens`; `''` for a missing value |
| Returns | the wait in seconds as text; `'0'` means admitted and the slots are taken |

Shared rate limiting with GCRA (see Semantics). If `tpm` is set, the token
bucket takes `n = clamp(tokens, 1, tpm)` units with burst `tpm`. If `rpm` is
set, the request bucket takes 1 unit with burst `burst`, or `rpm` when none.
If either bucket would refuse, the script returns the longer wait and writes
nothing, so a refusal burns no slot in the other bucket. Otherwise it writes
both new TATs with a `PX` expiry.

### `protocol`

| | |
|---|---|
| KEYS | 1 `{p}protocol` |
| ARGV | 1 this worker's protocol version |
| Returns | the stored version |

`SET key version NX`; if the key already existed, returns what is stored. The
client compares it with its own version and raises `StateUnavailable` on a
mismatch. It runs once per `RedisState`, lazily before the first other
script, so building the object makes no network call.

## SQLite tables

The tables live in one file on a local disk. The file may also hold the
`storage=` data; names don't clash. It runs in WAL mode.

| Table | Columns | Role |
|---|---|---|
| `parry_budgets` | `scope` (primary key), `lim` (null for none), `period` (null for none), `start`, `spent` | one row per scope |
| `parry_holds` | `id`, `scope`, `amount`, `expires`; primary key `(id, scope)`; index on `(scope, expires)` | one row per scope a hold covers |
| `parry_buckets` | `key` (primary key), `tat` | GCRA state; keys are `<key>\x00tokens` and `<key>\x00requests` |
| `parry_meta` | `key` (primary key), `value` | holds `('protocol', '1')` |
| `parry_workers` | `id` (primary key), `parry`, `protocol`, `seen` | heartbeat entries |

Every operation is one transaction opened with `BEGIN IMMEDIATE`, which takes
the write lock up front, so check-then-update is atomic across processes. A
Python exception rolls it back. Times come from `time.time()` on the calling
host, so hosts sharing a file must be one machine.

| Operation | What the transaction does |
|---|---|
| `configure` | upsert the row; `lim` and `period` are replaced, `spent` is kept, `start` is reset only when the period changed |
| `remove` | delete the budget row and the holds of that scope |
| `status` | load the scope (below) and return it |
| `admit` | load every requested scope, apply the admission rule in order, return on the first refusal; else add `charge` to `spent` and insert one `parry_holds` row per existing scope with `expires = now + hold_ttl`. Every 256th admit first deletes expired holds |
| `check` | load each scope; `own` is the amount of the caller's unexpired hold row for that scope |
| `resize` | update `amount` and set `expires = now + hold_ttl` on every row with that hold id; renew `touched` of the hold's TTL scopes |
| `settle` | for each charge whose scope exists, add it to `spent`; delete the rows with the released hold id |
| `reset` | for every budget row: `spent = 0`, `start = now` |
| `acquire` | read both buckets, run GCRA, and write both `tat` values only if neither refuses |

"Load" rolls the window when `now >= start + period` (spent to 0, `start`
aligned to the epoch) and sums the holds whose `expires` is later than now.
Expired rows are ignored at once and deleted later.

The heartbeat uses its own connection with a 0.25 second busy timeout: one
short `BEGIN IMMEDIATE` that upserts this worker, deletes rows older than
`WORKER_TTL` and reads the rest. If the file is busy the beat is skipped.

When a file is opened, the schema is created if missing, `parry_meta` is read,
and a value other than the worker's protocol raises `StateUnavailable`.

## Semantics

**Scopes and units.** A scope is a named budget in dollars. A limit of null
means the scope only tracks spend and never refuses. Names that were never
configured are skipped, not refused. The guard-wide budget is the scope
`\x00global`.

**Admission.** `admit(scopes, need, hold, charge, unpriced, exhausted_check)`
checks the requested scopes in order and stops at the first refusal. For a
scope with a limit, `committed = spent + held` and the rules, in this order,
are:

1. if `exhausted_check` is on and `committed >= limit`, refuse as `exhausted`;
2. if `unpriced` is set, refuse as `unpriced` (an unpriced model can't be
   budgeted, so parry fails closed);
3. if `committed + need > limit`, refuse as `estimate`.

If every scope accepts, each existing scope gets `charge` added to `spent` and
one hold of `hold` dollars when `hold > 0`. The whole chain is all or nothing.
A refusal changes no spend or holds. The result lists the existing scopes in
request order without duplicates, and a hold id or none.

**Holds.** A hold is money set aside for a call in flight, so a concurrent
call sees it as committed. It is identified by an opaque id that the store
chooses. `resize` changes its amount, for a stream that outgrew its estimate.
`settle(charges, release)` adds charges to `spent` and drops the hold in one
step. `release(id)` drops it without charging. `check(scopes, need, own_hold)`
is the read-only mid-stream test: the caller's own hold counts as headroom, so
it is subtracted from `committed`, and the exhausted rule is skipped.

**Leases.** In a shared store a hold is a lease. It expires `hold_ttl` seconds
(default 900) after `admit`, or after the last `resize`, so a worker that
crashes mid-call can't pin a budget forever. Expired holds stop counting at
once, except in a scope whose metadata says `mode = strict` (since parry 1.4).
There an expired hold keeps counting, and can still be settled or resized, until
its window rolls or `reset` runs. Both drop expired holds.

**Windows.** A scope with a `period` resets its spend when the period ends. In
shared stores windows align to the epoch (`floor(now / period) * period`), so
a `"day"` budget resets at 00:00 UTC for every worker. A roll zeroes `spent`
and keeps holds. `reset` zeroes `spent` everywhere and restarts every window at
the moment of the reset (not at the aligned boundary; the next roll realigns it,
so that first window is shorter than the period),
and also keeps holds. Spend persists across restarts. The in-process
`BudgetBook` keeps no epoch alignment and is not part of this wire protocol.

**Rate limiting.** `acquire(key, rpm, tpm, burst, tokens)` uses the generic cell
rate algorithm. Per bucket: `interval = 60 / per_minute`, `tolerance = interval
* burst`, `start = max(tat, now)`, `new_tat = start + n * interval`, and
`wait = max(0, new_tat - now - tolerance)`. A wait above 0 refuses the bucket
and leaves its TAT alone. The call returns the longest wait, or 0 when every
configured bucket accepted and took its slot. `BudgetBook` doesn't implement
it; the in-process guard uses its own limiter.

**Failure.** If the store can't be reached when a call is admitted, parry
raises `StateUnavailable` instead of spending blind.

## v1 additions in parry 1.2

Parry 1.2 adds per-scope settings and strict budgets without changing the
protocol version. Everything below is new keys, a new table or optional
trailing arguments and return elements. A 1.1 worker never sends or reads
them, so its calls behave exactly as described above.

**Scope metadata.** Each scope may carry a mode (`reserve` or `strict`), a
parent scope name and a TTL in seconds. A scope with no metadata is `reserve`,
with no parent and no TTL.

| Backend | Where |
|---|---|
| Redis | the hash `{p}m:<scope>` with fields `mode`, `parent`, `ttl` (each present only when set) |
| SQLite | the table `parry_scope_meta` (`scope` primary key, `mode`, `parent`, `ttl`, `touched`) |

`CREATE TABLE IF NOT EXISTS parry_scope_meta` runs when a file is opened, so a
1.1 file gains the table in place. A scope with no row is `reserve` with no
parent and no TTL. SQLite writes a row only when `mode`, `parent` or `ttl` was
given, so a plain scope keeps the v1 layout.

- `configure` takes `KEYS` `{p}b:<scope>`, `{p}scopes`, `{p}m:<scope>` and
  `ARGV` scope, limit, period, then `mode` (`''` keeps the stored mode),
  `parent_op` (`keep`, `clear` or `set`), `parent` and `ttl` (`''` for none).
  A scope with a TTL is not added to `{p}scopes`.
- `meta` is a new script. `KEYS` are `{p}b:<scope>` and `{p}m:<scope>`. It
  returns `{}` when the scope doesn't exist, else `{mode, parent, ttl}` as
  text, with `''` for a missing parent or TTL and `reserve` for a missing mode.
- `remove(scope)` also deletes `{p}m:<scope>`, or the `parry_scope_meta` row.
  A 1.1 worker's `remove` doesn't know about the metadata. The SQLite backend
  drops metadata left behind when it creates a scope that has none.

**TTL scopes.** A scope with a TTL (a run) is treated as absent once TTL
seconds pass without a `configure`, `admit`, `settle` or `resize` touching it.

- Redis: `configure`, `admit`, `settle` and `resize` run `PEXPIRE` with the TTL
  on `{p}b:`, `{p}h:`, `{p}x:` and `{p}m:` of that scope, so the keys vanish
  together. (`configure` sets it only on `{p}b:` and `{p}m:`; the other two keys
  are created later by `admit` and carry the expiry from then on.)
- SQLite: the metadata row keeps `touched`. Loading a scope whose `touched` is
  at least `ttl` seconds old deletes its budget row, holds and metadata. A
  `configure`, a successful `admit`, a `resize` and a `settle` (including the
  scopes of a released hold) renew `touched`.

**Strict terms.** `admit` takes optional strict terms: a worst-case `need`
(null when the call's output is unbounded) and a `hold`. If any existing scope
in the request has mode `strict`, every existing scope is checked against the
strict `need` and held at the strict `hold`, and the result is flagged strict.
Otherwise the terms are ignored and v1 behaviour applies. The rule order is
now: exhausted, unpriced, unbounded, estimate. The new kind `unbounded` is
returned for a limited scope when the strict terms have no `need`; a scope
with no limit never refuses.

`admit` additions (Redis):

| | |
|---|---|
| KEYS | after the triples, one `{p}m:<scope>` per requested scope, in the same order |
| ARGV | 9 strict flag (`'1'` when strict terms are given, else `'0'`), 10 `strict_need` (`''` for unbounded), 11 `strict_hold` |
| Returns | admitted: `{0, mask, strict, start_1..start_n}`; rejected: `{1, mask, kind, index, committed, limit, strict}` |

`strict` is `'0'` or `'1'`. The script switches to the v2 form only when it
gets ARGV 9 and at least `4n` keys. A v1 call (8 arguments, `3n` keys) gets the
v1 reply, `{0, mask}` or the six-element rejection. When the strict terms
apply, the hold written is `strict_hold`, not ARGV 3. A hold id is still only
written when it is non-empty and the applied hold is positive.

`admit` additions (SQLite): the same rule inside the transaction. Mode comes
from `parry_scope_meta`.

**Admission windows.** `admit` reports the window start of every requested
scope: the 4th element `load` now returns, after any roll. In Redis they are
the `start_1..start_n` elements, with `''` for an absent scope. The client
keeps those of existing scopes in request order. `settle` takes them back so
that a call which settles after its window rolled does not bill the new one.

`settle` additions (Redis):

| | |
|---|---|
| KEYS | after the triples, one `{p}m:<scope>` per scope |
| ARGV | after the `n` amounts, `n` window starts, `''` for none |

For each scope whose amount is not 0: if its current window start, after any
roll, is later than the given start, the charge is dropped. The hold is still
released. With no window starts the call is the v1 call. A scope's window
start also changes when `configure` changes its period and when `reset` runs,
so a call admitted before either is not billed to the new window.

**Additions in parry 1.4.** `check` takes an optional trailing meta key per scope
and `status` an optional trailing meta key, both to find strict scopes. `reset`
takes the scope's holds and expiries keys too. Without them a script behaves as in
v1. A worker older than 1.4 drops the expired holds of strict scopes.

**Mixed fleets.** A 1.1 worker keeps working on a store that 1.2 workers use:
its scripts, its `configure` and its `remove` are unchanged, and a 1.2 worker
doesn't need the new keys or table to exist. But the guarantees that depend on
the additions hold only when every worker is on 1.2: a 1.1 worker doesn't read
the mode, so it admits a strict scope on the v1 estimate. It doesn't renew TTL
scopes or send window starts. The heartbeat warns when it sees an older
worker.

## Conformance

`tests/conformance/` holds language-neutral JSON fixtures, one file per
scenario, and `tests/conformance/README.md` describes the format. They cover
admission, holds, settle, resize, check, reset, configure, unlimited scopes,
scope metadata and strict terms.
They avoid time (period rolls and lease expiry), because the Redis scripts read
the server clock and a test can't fake it; those behaviours are covered by the
clock-patched tests. Rate limiting is not covered by the fixtures.

To check a new implementation:

1. Build a state object that exposes `configure`, `remove`, `status`, `admit`,
   `check`, `resize`, `settle`, `release` and `reset`.
2. For each fixture, start from an empty store and replay `steps` in order.
   Keep a map from each `as` name to the hold id the store returned.
3. After each step that has `expect`, compare. Numbers match within an
   absolute `1e-9`; everything else matches exactly.

`tests/test_store_conformance.py` does this for `BudgetBook` and
`SQLiteState`, and for `RedisState` when `REDIS_URL` is set:

```
python -m pytest tests/test_store_conformance.py -q
REDIS_URL=redis://localhost:6379/0 python -m pytest tests/test_store_conformance.py -q
```

A backend that disagrees with `BudgetBook` on a fixture has a bug; don't change
the fixture to fit it.
