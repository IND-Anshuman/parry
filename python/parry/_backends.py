"""Shared state: budgets and rate limits that every process sees.

A guard's in-process state (:class:`~parry._budget.BudgetBook` and the native
rate limiter) covers one process. A web app runs several workers, often on
several hosts, and a per-process ``max_cost_usd`` or 500-RPM bucket is then
multiplied by the worker count. ``Parry(state=...)`` points the guard at a
store that all of them share:

* ``"sqlite:///path/to/parry-state.db"`` — :class:`SQLiteState`, for processes
  on one host. Every operation is one ``BEGIN IMMEDIATE`` transaction.
* ``"redis://host:6379/0"`` — :class:`RedisState`, for several hosts. Every
  operation is one Lua script, so it is atomic on the server.

Both implement :class:`~parry._budget.BudgetState` with the same rules as the
in-process book (:func:`~parry._budget.evaluate`), plus GCRA rate limiting
with the native limiter's semantics. Differences from in-process state:

* Budget windows use wall-clock time aligned to the epoch (a ``"day"`` budget
  resets at 00:00 UTC), so every process agrees on when a window starts.
* In-flight holds are *leases* that expire after ``hold_ttl`` seconds, so a
  worker that crashes mid-call can't pin a budget forever.
* Spend persists across restarts. ``reset_stats()`` doesn't touch it;
  ``guard.reset_budgets()`` does, for every process.

If the store can't be reached when a call is admitted, parry raises
:class:`~parry.StateUnavailable` rather than spend blind (fail closed).
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from ._budget import Admission, BudgetBook, BudgetState, Rejection, _unique, evaluate
from ._errors import StateUnavailable

log = logging.getLogger("parry")

#: Seconds an in-flight hold lives in a shared store unless settled or renewed.
#: Matches the SDKs' default request timeout, with margin.
DEFAULT_HOLD_TTL = 900.0


def open_state(spec: str | Path | BudgetState) -> BudgetState:
    """Build a budget state from ``Parry(state=...)``."""
    if isinstance(spec, BudgetState):
        return spec
    if isinstance(spec, Path):
        return SQLiteState(spec)
    if not isinstance(spec, str):
        raise TypeError(f"state must be a URL string, a Path or a BudgetState, not {spec!r}")
    if spec == "memory":
        return BudgetBook()
    if spec.startswith("sqlite://"):
        path = spec[len("sqlite://") :]
        # sqlite:///C:/x.db on Windows → C:/x.db; sqlite:///var/x.db → /var/x.db;
        # SQLAlchemy-style sqlite:////var/x.db → /var/x.db (not //var/x.db).
        while path.startswith("//"):
            path = path[1:]
        if len(path) > 3 and path[0] == "/" and path[2] == ":":
            path = path[1:]
        if not path:
            raise ValueError("sqlite state needs a path: 'sqlite:///path/to/parry-state.db'")
        return SQLiteState(path)
    if spec.startswith(("redis://", "rediss://", "unix://")):
        return RedisState.from_url(spec)
    raise ValueError(
        f"unknown state {spec!r}; use 'memory', 'sqlite:///path.db' or 'redis://host:port/db'"
    )


def _aligned(now: float, period: float | None) -> float:
    """Start of the window containing ``now``. Windows align to the epoch so
    every process (and host) agrees where they begin."""
    return (now // period) * period if period else now


def _gcra(
    tat: float | None, now: float, per_minute: int, burst: int, n: int
) -> tuple[float, float]:
    """Generic cell rate algorithm: returns ``(wait, new_tat)``. ``wait`` > 0
    means refuse and leave the bucket as it is."""
    interval = 60.0 / per_minute
    tolerance = interval * burst
    start = max(tat if tat is not None else now, now)
    new_tat = start + n * interval
    return max(0.0, new_tat - now - tolerance), new_tat


# --- SQLite -------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS parry_budgets (
    scope  TEXT PRIMARY KEY,
    lim    REAL,
    period REAL,
    start  REAL NOT NULL,
    spent  REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS parry_holds (
    id      TEXT NOT NULL,
    scope   TEXT NOT NULL,
    amount  REAL NOT NULL,
    expires REAL NOT NULL,
    PRIMARY KEY (id, scope)
);
CREATE INDEX IF NOT EXISTS parry_holds_scope ON parry_holds (scope, expires);
CREATE TABLE IF NOT EXISTS parry_buckets (
    key TEXT PRIMARY KEY,
    tat REAL NOT NULL
);
"""


class SQLiteState(BudgetState):
    """Budgets and rate limits shared by every process using one SQLite file.

    The file may be the same one passed to ``storage=`` (tables don't clash),
    but must be on a local disk: SQLite locking is unreliable on network file
    systems. For several hosts use :class:`RedisState`.
    """

    shared = True

    def __init__(
        self, path: str | Path, *, hold_ttl: float = DEFAULT_HOLD_TTL, timeout: float = 10.0
    ) -> None:
        self.path = str(path)
        self.hold_ttl = hold_ttl
        self._lock = threading.Lock()
        self._admits = itertools.count()
        try:
            conn = sqlite3.connect(
                self.path, timeout=timeout, isolation_level=None, check_same_thread=False
            )
        except sqlite3.Error as exc:
            raise StateUnavailable(f"parry: state store {self.path} unavailable ({exc})") from exc
        # Switching a new file to WAL, or creating its tables, while other
        # processes do the same can fail with "database is locked" at once:
        # SQLite doesn't always run its busy handler for these steps. Retry
        # with backoff until the timeout runs out.
        deadline = time.monotonic() + timeout
        delay = 0.01
        while True:
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(_SCHEMA)
                break
            except sqlite3.OperationalError as exc:
                busy = "locked" in str(exc) or "busy" in str(exc)
                if not busy or time.monotonic() + delay > deadline:
                    conn.close()
                    raise StateUnavailable(
                        f"parry: state store {self.path} unavailable ({exc})"
                    ) from exc
                time.sleep(delay)
                delay = min(delay * 2, 0.25)
            except sqlite3.Error as exc:
                conn.close()
                raise StateUnavailable(
                    f"parry: state store {self.path} unavailable ({exc})"
                ) from exc
        self._conn: sqlite3.Connection | None = conn

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One write transaction. ``BEGIN IMMEDIATE`` takes the write lock up
        front, so check-then-update is atomic across processes."""
        with self._lock:
            conn = self._conn
            if conn is None:
                raise StateUnavailable(f"parry: state store {self.path} is closed")
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                raise StateUnavailable(f"parry: state store {self.path} failed ({exc})") from exc

    def _load(
        self, c: sqlite3.Connection, scope: str, now: float
    ) -> tuple[float | None, float, float] | None:
        row = c.execute(
            "SELECT lim, period, start, spent FROM parry_budgets WHERE scope = ?", (scope,)
        ).fetchone()
        if row is None:
            return None
        lim, period, start, spent = row
        if period and now >= start + period:
            spent = 0.0
            c.execute(
                "UPDATE parry_budgets SET start = ?, spent = 0 WHERE scope = ?",
                (_aligned(now, period), scope),
            )
        (held,) = c.execute(
            "SELECT COALESCE(SUM(amount), 0) FROM parry_holds WHERE scope = ? AND expires > ?",
            (scope, now),
        ).fetchone()
        return lim, float(spent), float(held)

    def configure(self, scope: str, limit: float | None, period: float | None) -> None:
        if limit is not None and limit < 0:
            raise ValueError("budget limit must be >= 0")
        now = time.time()
        with self._tx() as c:
            c.execute(
                "INSERT INTO parry_budgets (scope, lim, period, start, spent)"
                " VALUES (?, ?, ?, ?, 0)"
                " ON CONFLICT (scope) DO UPDATE SET lim = excluded.lim,"
                " start = CASE WHEN parry_budgets.period IS excluded.period"
                "         THEN parry_budgets.start ELSE excluded.start END,"
                " period = excluded.period",
                (scope, limit, period, _aligned(now, period)),
            )

    def remove(self, scope: str) -> bool:
        with self._tx() as c:
            gone = c.execute("DELETE FROM parry_budgets WHERE scope = ?", (scope,)).rowcount
            c.execute("DELETE FROM parry_holds WHERE scope = ?", (scope,))
        return gone > 0

    def status(self, scope: str) -> tuple[float | None, float, float] | None:
        with self._tx() as c:
            return self._load(c, scope, time.time())

    def admit(
        self,
        scopes: Sequence[str],
        need: float,
        *,
        hold: float = 0.0,
        charge: float = 0.0,
        unpriced: bool = False,
        exhausted_check: bool = True,
    ) -> Admission:
        now = time.time()
        with self._tx() as c:
            if next(self._admits) % 256 == 0:
                c.execute("DELETE FROM parry_holds WHERE expires <= ?", (now,))
            loaded = [(s, self._load(c, s, now)) for s in _unique(scopes)]
            found = tuple(s for s, st in loaded if st is not None)
            for name, st in loaded:
                if st is None:
                    continue
                lim, spent, held = st
                rej = evaluate(
                    name,
                    lim,
                    spent + held,
                    need,
                    unpriced=unpriced,
                    exhausted_check=exhausted_check,
                )
                if rej is not None:
                    return Admission(rej, None, found)
            if charge:
                c.executemany(
                    "UPDATE parry_budgets SET spent = spent + ? WHERE scope = ?",
                    [(charge, s) for s in found],
                )
            hold_id = None
            if hold > 0 and found:
                hold_id = uuid.uuid4().hex
                c.executemany(
                    "INSERT INTO parry_holds (id, scope, amount, expires) VALUES (?, ?, ?, ?)",
                    [(hold_id, s, hold, now + self.hold_ttl) for s in found],
                )
            return Admission(None, hold_id, found)

    def check(self, scopes: Sequence[str], need: float, own_hold: str | None) -> Rejection | None:
        now = time.time()
        with self._tx() as c:
            for name in _unique(scopes):
                st = self._load(c, name, now)
                if st is None:
                    continue
                own = 0.0
                if own_hold:
                    row = c.execute(
                        "SELECT amount FROM parry_holds WHERE id = ? AND scope = ? AND expires > ?",
                        (own_hold, name, now),
                    ).fetchone()
                    own = float(row[0]) if row else 0.0
                lim, spent, held = st
                rej = evaluate(name, lim, spent + held - own, need, exhausted_check=False)
                if rej is not None:
                    return rej
        return None

    def resize(self, hold_id: str, amount: float) -> None:
        with self._tx() as c:
            # Renewing the lease too: a long stream keeps its hold alive.
            c.execute(
                "UPDATE parry_holds SET amount = ?, expires = ? WHERE id = ?",
                (amount, time.time() + self.hold_ttl, hold_id),
            )

    def settle(self, charges: Mapping[str, float], release: str | None = None) -> None:
        now = time.time()
        with self._tx() as c:
            for name, amount in charges.items():
                if amount and self._load(c, name, now) is not None:
                    c.execute(
                        "UPDATE parry_budgets SET spent = spent + ? WHERE scope = ?",
                        (amount, name),
                    )
            if release is not None:
                c.execute("DELETE FROM parry_holds WHERE id = ?", (release,))

    def reset(self) -> None:
        now = time.time()
        with self._tx() as c:
            rows = c.execute("SELECT scope, period FROM parry_budgets").fetchall()
            c.executemany(
                "UPDATE parry_budgets SET spent = 0, start = ? WHERE scope = ?",
                [(_aligned(now, period), scope) for scope, period in rows],
            )

    def acquire(
        self, key: str, rpm: int | None, tpm: int | None, burst: int | None, tokens: int
    ) -> float:
        now = time.time()
        with self._tx() as c:
            checks: list[tuple[str, int, int, int]] = []
            if tpm:
                checks.append((f"{key}\x00tokens", tpm, tpm, min(max(tokens, 1), tpm)))
            if rpm:
                checks.append((f"{key}\x00requests", rpm, burst or rpm, 1))
            wait = 0.0
            updates: list[tuple[str, float]] = []
            for bucket, per_minute, cap, n in checks:
                row = c.execute("SELECT tat FROM parry_buckets WHERE key = ?", (bucket,)).fetchone()
                w, new_tat = _gcra(row[0] if row else None, now, per_minute, cap, n)
                if w > 0:
                    wait = max(wait, w)
                else:
                    updates.append((bucket, new_tat))
            if wait > 0:
                return wait  # both buckets untouched: no slot is burned on a refusal
            c.executemany(
                "INSERT INTO parry_buckets (key, tat) VALUES (?, ?)"
                " ON CONFLICT (key) DO UPDATE SET tat = excluded.tat",
                updates,
            )
            return 0.0

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


# --- Redis --------------------------------------------------------------------

# Shared Lua prelude. ``load`` rolls a budget's window, purges expired holds
# and returns {limit|false, spent, held}, or nil when the scope doesn't exist.
_LUA_PRELUDE = """
local function now()
  local t = redis.call('TIME')
  return tonumber(t[1]) + tonumber(t[2]) / 1000000
end
local function load(bkey, hkey, xkey, t)
  local v = redis.call('HMGET', bkey, 'lim', 'period', 'start', 'spent')
  if not v[4] then return nil end
  local lim = tonumber(v[1]) or false
  local period = tonumber(v[2])
  local start = tonumber(v[3]) or t
  local spent = tonumber(v[4]) or 0
  if period and period > 0 and t >= start + period then
    spent = 0
    redis.call('HSET', bkey, 'start', string.format('%.6f', math.floor(t / period) * period),
               'spent', '0')
  end
  local expired = redis.call('ZRANGEBYSCORE', xkey, '-inf', t)
  if #expired > 0 then
    redis.call('HDEL', hkey, unpack(expired))
    redis.call('ZREMRANGEBYSCORE', xkey, '-inf', t)
  end
  local held = 0
  local vals = redis.call('HVALS', hkey)
  for i = 1, #vals do held = held + tonumber(vals[i]) end
  return {lim, spent, held}
end
local function f(x) return string.format('%.17g', x) end
"""

# KEYS: (budget, holds, hold-expiries) per scope. ARGV: n, need, hold, charge,
# unpriced, exhausted_check, hold_id, ttl.
# Returns {0, mask} or {1, mask, kind, index, committed, limit}.
_LUA_ADMIT = (
    _LUA_PRELUDE
    + """
local n = tonumber(ARGV[1])
local need = tonumber(ARGV[2])
local hold = tonumber(ARGV[3])
local charge = tonumber(ARGV[4])
local unpriced = ARGV[5] == '1'
local exhausted = ARGV[6] == '1'
local t = now()
local states, mask = {}, ''
for i = 1, n do
  local st = load(KEYS[3*i-2], KEYS[3*i-1], KEYS[3*i], t)
  states[i] = st or false
  mask = mask .. (st and '1' or '0')
end
for i = 1, n do
  local st = states[i]
  if st and st[1] then
    local committed = st[2] + st[3]
    local kind = false
    if exhausted and committed >= st[1] then kind = 'exhausted'
    elseif unpriced then kind = 'unpriced'
    elseif committed + need > st[1] then kind = 'estimate' end
    if kind then return {1, mask, kind, i, f(committed), f(st[1])} end
  end
end
for i = 1, n do
  if states[i] then
    if charge ~= 0 then redis.call('HINCRBYFLOAT', KEYS[3*i-2], 'spent', ARGV[4]) end
    if hold > 0 then
      redis.call('HSET', KEYS[3*i-1], ARGV[7], ARGV[3])
      redis.call('ZADD', KEYS[3*i], t + tonumber(ARGV[8]), ARGV[7])
    end
  end
end
return {0, mask}
"""
)

# KEYS: triples per scope. ARGV: n, need, own_hold_id ('' for none).
# Returns {0} or {1, index, committed, limit}.
_LUA_CHECK = (
    _LUA_PRELUDE
    + """
local n = tonumber(ARGV[1])
local need = tonumber(ARGV[2])
local t = now()
for i = 1, n do
  local st = load(KEYS[3*i-2], KEYS[3*i-1], KEYS[3*i], t)
  if st and st[1] then
    local own = 0
    if ARGV[3] ~= '' then own = tonumber(redis.call('HGET', KEYS[3*i-1], ARGV[3]) or '0') or 0 end
    local committed = st[2] + st[3] - own
    if committed + need > st[1] then return {1, i, f(committed), f(st[1])} end
  end
end
return {0}
"""
)

# KEYS: triples per scope. ARGV: n, hold_id ('' for none), then one charge per scope.
_LUA_SETTLE = (
    _LUA_PRELUDE
    + """
local n = tonumber(ARGV[1])
local t = now()
for i = 1, n do
  local amount = ARGV[2 + i]
  if tonumber(amount) ~= 0 and load(KEYS[3*i-2], KEYS[3*i-1], KEYS[3*i], t) then
    redis.call('HINCRBYFLOAT', KEYS[3*i-2], 'spent', amount)
  end
  if ARGV[2] ~= '' then
    redis.call('HDEL', KEYS[3*i-1], ARGV[2])
    redis.call('ZREM', KEYS[3*i], ARGV[2])
  end
end
return 0
"""
)

# KEYS: (holds, hold-expiries) per scope. ARGV: hold_id, amount, ttl.
_LUA_RESIZE = (
    _LUA_PRELUDE
    + """
local t = now()
for i = 1, #KEYS / 2 do
  if redis.call('HEXISTS', KEYS[2*i-1], ARGV[1]) == 1 then
    redis.call('HSET', KEYS[2*i-1], ARGV[1], ARGV[2])
    redis.call('ZADD', KEYS[2*i], t + tonumber(ARGV[3]), ARGV[1])
  end
end
return 0
"""
)

# KEYS: budget, scope-set. ARGV: scope, limit ('' none), period ('' none).
_LUA_CONFIGURE = (
    _LUA_PRELUDE
    + """
local t = now()
local p = tonumber(ARGV[3])
local start = t
if p and p > 0 then start = math.floor(t / p) * p end
redis.call('SADD', KEYS[2], ARGV[1])
if redis.call('EXISTS', KEYS[1]) == 0 then
  redis.call('HSET', KEYS[1], 'lim', ARGV[2], 'period', ARGV[3],
             'start', string.format('%.6f', start), 'spent', '0')
  return 0
end
local old = redis.call('HGET', KEYS[1], 'period')
redis.call('HSET', KEYS[1], 'lim', ARGV[2], 'period', ARGV[3])
if old ~= ARGV[3] then redis.call('HSET', KEYS[1], 'start', string.format('%.6f', start)) end
return 0
"""
)

# KEYS: budget, holds, hold-expiries. Returns {} or {limit|'', spent, held}.
_LUA_STATUS = (
    _LUA_PRELUDE
    + """
local st = load(KEYS[1], KEYS[2], KEYS[3], now())
if not st then return {} end
return {st[1] and f(st[1]) or '', f(st[2]), f(st[3])}
"""
)

# KEYS: budget. Zero spend and restart the window, keeping the limit.
_LUA_RESET = (
    _LUA_PRELUDE
    + """
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
local t = now()
local p = tonumber(redis.call('HGET', KEYS[1], 'period'))
local start = t
if p and p > 0 then start = math.floor(t / p) * p end
redis.call('HSET', KEYS[1], 'spent', '0', 'start', string.format('%.6f', start))
return 0
"""
)

# KEYS: token bucket, request bucket. ARGV: tpm, rpm, burst, tokens ('' = none).
# Returns the wait in seconds as a string ('0' = admitted, slots taken).
_LUA_ACQUIRE = (
    _LUA_PRELUDE
    + """
local t = now()
local wait, updates = 0, {}
local function gcra(key, per_minute, burst, n)
  local interval = 60.0 / per_minute
  local tolerance = interval * burst
  local tat = tonumber(redis.call('GET', key)) or t
  if tat < t then tat = t end
  local new = tat + n * interval
  local w = new - t - tolerance
  if w > 0 then
    if w > wait then wait = w end
  else
    updates[#updates + 1] = {key, new}
  end
end
local tpm, rpm, burst = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
if tpm then
  local n = tonumber(ARGV[4]) or 0
  if n < 1 then n = 1 end
  if n > tpm then n = tpm end
  gcra(KEYS[1], tpm, tpm, n)
end
if rpm then gcra(KEYS[2], rpm, burst or rpm, 1) end
if wait > 0 then return f(wait) end
for i = 1, #updates do
  local ttl = math.ceil((updates[i][2] - t) * 1000) + 1000
  redis.call('SET', updates[i][1], string.format('%.6f', updates[i][2]), 'PX', ttl)
end
return '0'
"""
)


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class RedisState(BudgetState):
    """Budgets and rate limits shared by every process (on any host) using one
    Redis. Each operation is a single Lua script, so it is atomic.

    All keys share the hash tag in ``prefix`` (default ``{parry}:``), so the
    scripts also run on Redis Cluster. Use a different prefix per application
    sharing one Redis. Needs ``pip install 'llm-parry[redis]'``.
    """

    shared = True

    def __init__(
        self, client: Any, *, prefix: str = "{parry}:", hold_ttl: float = DEFAULT_HOLD_TTL
    ) -> None:
        self._r = client
        self.prefix = prefix
        self.hold_ttl = hold_ttl
        self._hold_scopes: dict[str, tuple[str, ...]] = {}
        self._lock = threading.Lock()
        try:
            import redis

            self._errors: tuple[type[BaseException], ...] = (redis.RedisError, OSError)
        except ImportError:  # a duck-typed client in tests
            self._errors = (OSError, ConnectionError)
        self._scripts = {
            name: client.register_script(src)
            for name, src in (
                ("admit", _LUA_ADMIT),
                ("check", _LUA_CHECK),
                ("settle", _LUA_SETTLE),
                ("resize", _LUA_RESIZE),
                ("configure", _LUA_CONFIGURE),
                ("status", _LUA_STATUS),
                ("reset", _LUA_RESET),
                ("acquire", _LUA_ACQUIRE),
            )
        }

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> RedisState:
        try:
            import redis
        except ImportError:
            raise ImportError(
                "Parry(state='redis://...') needs the redis package: pip install 'llm-parry[redis]'"
            ) from None
        return cls(redis.Redis.from_url(url), **kwargs)

    # --- keys ----------------------------------------------------------------

    def _triple(self, scope: str) -> list[str]:
        p = self.prefix
        return [f"{p}b:{scope}", f"{p}h:{scope}", f"{p}x:{scope}"]

    def _run(self, name: str, keys: list[str], args: list[Any]) -> Any:
        try:
            return self._scripts[name](keys=keys, args=args)
        except self._errors as exc:
            raise StateUnavailable(f"parry: Redis state store failed ({exc})") from exc

    # --- BudgetState -----------------------------------------------------------

    def configure(self, scope: str, limit: float | None, period: float | None) -> None:
        if limit is not None and limit < 0:
            raise ValueError("budget limit must be >= 0")
        self._run(
            "configure",
            [f"{self.prefix}b:{scope}", f"{self.prefix}scopes"],
            [
                scope,
                "" if limit is None else repr(float(limit)),
                "" if period is None else repr(float(period)),
            ],
        )

    def remove(self, scope: str) -> bool:
        try:
            gone = self._r.delete(*self._triple(scope))
            self._r.srem(f"{self.prefix}scopes", scope)
        except self._errors as exc:
            raise StateUnavailable(f"parry: Redis state store failed ({exc})") from exc
        return bool(gone)

    def status(self, scope: str) -> tuple[float | None, float, float] | None:
        out = self._run("status", self._triple(scope), [])
        if not out:
            return None
        lim, spent, held = (_text(v) for v in out)
        return (float(lim) if lim else None), float(spent), float(held)

    def admit(
        self,
        scopes: Sequence[str],
        need: float,
        *,
        hold: float = 0.0,
        charge: float = 0.0,
        unpriced: bool = False,
        exhausted_check: bool = True,
    ) -> Admission:
        names = _unique(scopes)
        if not names:
            return Admission(None, None, ())
        hold_id = uuid.uuid4().hex if hold > 0 else ""
        keys = [k for s in names for k in self._triple(s)]
        out = self._run(
            "admit",
            keys,
            [
                len(names),
                repr(float(need)),
                repr(float(hold)),
                repr(float(charge)),
                int(unpriced),
                int(exhausted_check),
                hold_id,
                repr(float(self.hold_ttl)),
            ],
        )
        mask = _text(out[1])
        found = tuple(s for s, m in zip(names, mask, strict=True) if m == "1")
        if int(out[0]) == 1:
            kind, index = _text(out[2]), int(out[3])
            rej = Rejection(names[index - 1], kind, float(_text(out[4])), float(_text(out[5])))
            return Admission(rej, None, found)
        if not hold_id or not found:
            return Admission(None, None, found)
        with self._lock:
            self._hold_scopes[hold_id] = found
        return Admission(None, hold_id, found)

    def check(self, scopes: Sequence[str], need: float, own_hold: str | None) -> Rejection | None:
        names = _unique(scopes)
        if not names:
            return None
        keys = [k for s in names for k in self._triple(s)]
        out = self._run("check", keys, [len(names), repr(float(need)), own_hold or ""])
        if int(out[0]) == 0:
            return None
        index = int(out[1])
        return Rejection(names[index - 1], "estimate", float(_text(out[2])), float(_text(out[3])))

    def resize(self, hold_id: str, amount: float) -> None:
        with self._lock:
            names = self._hold_scopes.get(hold_id, ())
        if not names:
            return
        keys = [k for s in names for k in self._triple(s)[1:]]
        self._run("resize", keys, [hold_id, repr(float(amount)), repr(float(self.hold_ttl))])

    def settle(self, charges: Mapping[str, float], release: str | None = None) -> None:
        with self._lock:
            held = self._hold_scopes.pop(release, ()) if release else ()
        names = _unique([*charges, *held])
        if not names:
            return
        keys = [k for s in names for k in self._triple(s)]
        amounts = [repr(float(charges.get(s, 0.0))) for s in names]
        # Scopes that were only charged (not held) still get the HDEL; it's a no-op.
        self._run("settle", keys, [len(names), release or "", *amounts])

    def reset(self) -> None:
        try:
            scopes = [_text(s) for s in self._r.smembers(f"{self.prefix}scopes")]
        except self._errors as exc:
            raise StateUnavailable(f"parry: Redis state store failed ({exc})") from exc
        for scope in scopes:
            self._run("reset", [f"{self.prefix}b:{scope}"], [])

    def acquire(
        self, key: str, rpm: int | None, tpm: int | None, burst: int | None, tokens: int
    ) -> float:
        p = self.prefix
        out = self._run(
            "acquire",
            [f"{p}r:{key}\x00tokens", f"{p}r:{key}\x00requests"],
            [tpm or "", rpm or "", burst or "", int(tokens)],
        )
        return float(_text(out))

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._r.close()


# --- Redis response cache -------------------------------------------------------


class RedisCache:
    """A shared second-level response cache in Redis, behind the in-memory one
    (``guard.set_cache("redis", url=...)``). Same interface as the SQLite
    store's cache half. Fails soft: any Redis error is logged and the call is
    treated as a cache miss, since a cache must never block a request."""

    def __init__(self, client: Any, *, prefix: str = "{parry}:") -> None:
        self._r = client
        self.prefix = f"{prefix}c:"
        self._warned = False
        self.ok = True

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> RedisCache:
        try:
            import redis
        except ImportError:
            raise ImportError(
                "set_cache('redis') needs the redis package: pip install 'llm-parry[redis]'"
            ) from None
        return cls(redis.Redis.from_url(url), **kwargs)

    def _fail(self, exc: BaseException) -> None:
        if not self._warned:
            self._warned = True
            log.warning("parry: Redis cache unavailable (%s); serving from memory only", exc)

    def get(self, key: str) -> tuple[str, int, float] | None:
        try:
            raw = self._r.get(self.prefix + key)
        except Exception as exc:
            self._fail(exc)
            return None
        if raw is None:
            return None
        header, _, value = _text(raw).partition("\n")
        tokens, _, cost = header.partition(" ")
        return value, int(tokens), float(cost)

    def put(self, key: str, value: str, tokens: int, cost_usd: float, ttl: float | None) -> None:
        payload = f"{int(tokens)} {cost_usd!r}\n{value}"
        try:
            if ttl:
                self._r.set(self.prefix + key, payload, px=max(1, int(ttl * 1000)))
            else:
                self._r.set(self.prefix + key, payload)
        except Exception as exc:
            self._fail(exc)

    def delete(self, key: str) -> None:
        try:
            self._r.delete(self.prefix + key)
        except Exception as exc:
            self._fail(exc)

    def clear_cache(self) -> None:
        try:
            batch: list[Any] = []
            for k in self._r.scan_iter(match=self.prefix + "*", count=500):
                batch.append(k)
                if len(batch) >= 500:
                    self._r.delete(*batch)
                    batch.clear()
            if batch:
                self._r.delete(*batch)
        except Exception as exc:
            self._fail(exc)

    def flush(self) -> None:
        """Writes are synchronous; nothing to flush."""

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._r.close()
