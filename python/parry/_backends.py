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
import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from ._budget import (
    BUILTIN_FEATURES,
    HEARTBEAT_INTERVAL,
    PROTOCOL_VERSION,
    WORKER_TTL,
    Admission,
    BudgetBook,
    BudgetState,
    Rejection,
    ScopeMeta,
    StrictTerms,
    _Heartbeat,
    _unique,
    check_meta_args,
    evaluate,
    with_strict,
)
from ._errors import StateUnavailable
from ._lua import (
    _LUA_ACQUIRE,
    _LUA_ADMIT,
    _LUA_CHECK,
    _LUA_CONFIGURE,
    _LUA_META,
    _LUA_PROTOCOL,
    _LUA_RESET,
    _LUA_RESIZE,
    _LUA_SETTLE,
    _LUA_STATUS,
)
from ._version import __version__

__all__ = [
    "HEARTBEAT_INTERVAL",
    "PROTOCOL_VERSION",
    "WORKER_TTL",
    "RedisCache",
    "RedisState",
    "SQLiteState",
    "open_state",
]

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
CREATE TABLE IF NOT EXISTS parry_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT OR IGNORE INTO parry_meta (key, value) VALUES ('protocol', '1');
CREATE TABLE IF NOT EXISTS parry_workers (
    id       TEXT PRIMARY KEY,
    parry    TEXT NOT NULL,
    protocol INTEGER NOT NULL,
    seen     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS parry_scope_meta (
    scope   TEXT PRIMARY KEY,
    mode    TEXT,
    parent  TEXT,
    ttl     REAL,
    touched REAL
);
"""


#: Busy timeout for heartbeat statements; a busy file just skips the beat.
_HEARTBEAT_TIMEOUT = 0.25


def _protocol_error(stored: object) -> StateUnavailable:
    return StateUnavailable(
        f"parry: this state store speaks protocol {stored}; parry {__version__} speaks "
        f"protocol {PROTOCOL_VERSION}. Upgrade parry on this worker."
    )


class SQLiteState(BudgetState):
    """Budgets and rate limits shared by every process using one SQLite file.

    The file may be the same one passed to ``storage=`` (tables don't clash),
    but must be on a local disk: SQLite locking is unreliable on network file
    systems. For several hosts use :class:`RedisState`.
    """

    shared = True
    features = BUILTIN_FEATURES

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
                row = conn.execute("SELECT value FROM parry_meta WHERE key = 'protocol'").fetchone()
                if row is None or row[0] != str(PROTOCOL_VERSION):
                    conn.close()
                    raise _protocol_error(row[0] if row else None)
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
        self._hb_conn: sqlite3.Connection | None = None
        self._hb_lock = threading.Lock()
        self._hb_rows: dict[str, dict[str, Any]] = {}
        self._heartbeat = _Heartbeat(self._hb_write, self._hb_read, self._hb_prune)

    # --- worker heartbeat ------------------------------------------------------

    def _hb_connection(self) -> sqlite3.Connection:
        """A dedicated connection with a short busy timeout, so a contended
        file makes the heartbeat skip a beat instead of stalling a call."""
        if self._hb_conn is None:
            if self._conn is None:
                raise StateUnavailable(f"parry: state store {self.path} is closed")
            self._hb_conn = sqlite3.connect(
                self.path, timeout=_HEARTBEAT_TIMEOUT, isolation_level=None, check_same_thread=False
            )
        return self._hb_conn

    def _hb_write(self, worker_id: str, entry: dict[str, Any]) -> None:
        # One short transaction: record this worker, drop stale ones, and keep
        # the surviving rows for _hb_read.
        with self._hb_lock:
            c = self._hb_connection()
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute(
                    "INSERT INTO parry_workers (id, parry, protocol, seen) VALUES (?, ?, ?, ?)"
                    " ON CONFLICT (id) DO UPDATE SET parry = excluded.parry,"
                    " protocol = excluded.protocol, seen = excluded.seen",
                    (worker_id, entry["parry"], entry["protocol"], entry["seen"]),
                )
                c.execute("DELETE FROM parry_workers WHERE seen < ?", (entry["seen"] - WORKER_TTL,))
                rows = c.execute("SELECT id, parry, protocol, seen FROM parry_workers").fetchall()
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise
        self._hb_rows = {i: {"parry": v, "protocol": p, "seen": float(t)} for i, v, p, t in rows}

    def _hb_read(self) -> dict[str, dict[str, Any]]:
        return self._hb_rows

    def _hb_prune(self, ids: list[str]) -> None:
        """Stale rows were already deleted by :meth:`_hb_write`."""

    def workers(self) -> dict[str, dict[str, Any]]:
        try:
            with self._hb_lock:
                rows = (
                    self._hb_connection()
                    .execute("SELECT id, parry, protocol, seen FROM parry_workers")
                    .fetchall()
                )
        except sqlite3.Error as exc:
            raise StateUnavailable(f"parry: state store {self.path} failed ({exc})") from exc
        cutoff = time.time() - WORKER_TTL
        return {
            i: {"parry": v, "protocol": p, "seen": float(t)} for i, v, p, t in rows if t >= cutoff
        }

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
        full = self._load_full(c, scope, now)
        return None if full is None else full[:3]

    def _load_full(
        self, c: sqlite3.Connection, scope: str, now: float
    ) -> tuple[float | None, float, float, float] | None:
        """:meth:`_load` plus the window start, after any roll."""
        row = c.execute(
            "SELECT b.lim, b.period, b.start, b.spent, m.ttl, m.touched, m.mode FROM parry_budgets b"
            " LEFT JOIN parry_scope_meta m ON m.scope = b.scope WHERE b.scope = ?",
            (scope,),
        ).fetchone()
        if row is None:
            return None
        lim, period, start, spent, ttl, touched, mode = row
        if ttl is not None and now - (now if touched is None else touched) >= ttl:
            # An ephemeral scope (a run) idle past its TTL: delete it lazily.
            c.execute("DELETE FROM parry_budgets WHERE scope = ?", (scope,))
            c.execute("DELETE FROM parry_holds WHERE scope = ?", (scope,))
            c.execute("DELETE FROM parry_scope_meta WHERE scope = ?", (scope,))
            return None
        if period and now >= start + period:
            spent = 0.0
            start = _aligned(now, period)
            c.execute(
                "UPDATE parry_budgets SET start = ?, spent = 0 WHERE scope = ?",
                (start, scope),
            )
            # Expired holds were taken in a window that has now closed.
            c.execute("DELETE FROM parry_holds WHERE scope = ? AND expires <= ?", (scope, now))
        # A strict scope counts a hold past its lease: the worker that took it
        # may have died after the provider billed the call. It goes when it is
        # settled, or when the window rolls.
        (held,) = c.execute(
            "SELECT COALESCE(SUM(amount), 0) FROM parry_holds WHERE scope = ?"
            " AND (expires > ? OR ? = 'strict')",
            (scope, now, mode),
        ).fetchone()
        return lim, float(spent), float(held), float(start)

    def configure(
        self,
        scope: str,
        limit: float | None,
        period: float | None,
        *,
        mode: str | None = None,
        parent: str | None = None,
        ttl: float | None = None,
    ) -> None:
        if limit is not None and limit < 0:
            raise ValueError("budget limit must be >= 0")
        check_meta_args(mode, ttl)
        now = time.time()
        with self._tx() as c:
            if self._load(c, scope, now) is None:
                # New (or expired) scope: drop metadata a 1.1 worker's remove() left behind.
                c.execute("DELETE FROM parry_scope_meta WHERE scope = ?", (scope,))
            c.execute(
                "INSERT INTO parry_budgets (scope, lim, period, start, spent)"
                " VALUES (?, ?, ?, ?, 0)"
                " ON CONFLICT (scope) DO UPDATE SET lim = excluded.lim,"
                " start = CASE WHEN parry_budgets.period IS excluded.period"
                "         THEN parry_budgets.start ELSE excluded.start END,"
                " period = excluded.period",
                (scope, limit, period, _aligned(now, period)),
            )
            row = c.execute(
                "SELECT mode, parent, ttl FROM parry_scope_meta WHERE scope = ?", (scope,)
            ).fetchone()
            if row is None and mode is None and parent is None and ttl is None:
                return  # a plain scope keeps the v1 layout: no metadata row
            old_mode, old_parent, old_ttl = row or (None, None, None)
            new_parent = old_parent if parent is None else (parent or None)
            c.execute(
                "INSERT INTO parry_scope_meta (scope, mode, parent, ttl, touched)"
                " VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT (scope) DO UPDATE SET mode = excluded.mode,"
                " parent = excluded.parent, ttl = excluded.ttl, touched = excluded.touched",
                (
                    scope,
                    mode or old_mode or "reserve",
                    new_parent,
                    old_ttl if ttl is None else float(ttl),
                    now,
                ),
            )

    def meta(self, scope: str) -> ScopeMeta | None:
        with self._tx() as c:
            if self._load(c, scope, time.time()) is None:
                return None
            row = c.execute(
                "SELECT mode, parent, ttl FROM parry_scope_meta WHERE scope = ?", (scope,)
            ).fetchone()
        if row is None:
            return ScopeMeta()
        return ScopeMeta(row[0] or "reserve", row[1] or None, row[2])

    def scope_names(self) -> tuple[str, ...]:
        with self._tx() as c:
            return tuple(r[0] for r in c.execute("SELECT scope FROM parry_budgets"))

    def remove(self, scope: str) -> bool:
        with self._tx() as c:
            self._load(c, scope, time.time())  # an expired TTL scope is already gone
            gone = c.execute("DELETE FROM parry_budgets WHERE scope = ?", (scope,)).rowcount
            c.execute("DELETE FROM parry_holds WHERE scope = ?", (scope,))
            c.execute("DELETE FROM parry_scope_meta WHERE scope = ?", (scope,))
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
        strict: StrictTerms | None = None,
    ) -> Admission:
        adm = self._admit(
            scopes,
            need,
            hold=hold,
            charge=charge,
            unpriced=unpriced,
            exhausted_check=exhausted_check,
            strict=strict,
        )
        self._heartbeat.maybe_beat(time.time())
        return adm

    def _admit(
        self,
        scopes: Sequence[str],
        need: float,
        *,
        hold: float,
        charge: float,
        unpriced: bool,
        exhausted_check: bool,
        strict: StrictTerms | None,
    ) -> Admission:
        now = time.time()
        with self._tx() as c:
            if next(self._admits) % 256 == 0:
                c.execute(
                    "DELETE FROM parry_holds WHERE expires <= ? AND scope NOT IN"
                    " (SELECT scope FROM parry_scope_meta WHERE mode = 'strict')",
                    (now,),
                )
            loaded = [(s, self._load_full(c, s, now)) for s in _unique(scopes)]
            found = tuple(s for s, st in loaded if st is not None)
            strict_on = strict is not None and self._any_strict(c, found)
            unbounded = False
            if strict is not None and strict_on:
                hold = strict.hold
                if strict.need is None:
                    unbounded = True
                else:
                    need = strict.need
            for name, st in loaded:
                if st is None:
                    continue
                lim, spent, held, _ = st
                rej = evaluate(
                    name,
                    lim,
                    spent + held,
                    need,
                    unpriced=unpriced,
                    exhausted_check=exhausted_check,
                    unbounded=unbounded,
                )
                if rej is not None:
                    return Admission(with_strict(rej, strict_on), None, found, strict_on)
            if charge:
                c.executemany(
                    "UPDATE parry_budgets SET spent = spent + ? WHERE scope = ?",
                    [(charge, s) for s in found],
                )
            if found:
                self._touch(c, found, now)
            hold_id = None
            if hold > 0 and found:
                hold_id = uuid.uuid4().hex
                c.executemany(
                    "INSERT INTO parry_holds (id, scope, amount, expires) VALUES (?, ?, ?, ?)",
                    [(hold_id, s, hold, now + self.hold_ttl) for s in found],
                )
            windows = tuple(st[3] for _, st in loaded if st is not None)
            return Admission(None, hold_id, found, strict_on, windows)

    @staticmethod
    def _any_strict(c: sqlite3.Connection, scopes: Sequence[str]) -> bool:
        for s in scopes:
            row = c.execute("SELECT mode FROM parry_scope_meta WHERE scope = ?", (s,)).fetchone()
            if row is not None and row[0] == "strict":
                return True
        return False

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
                        "SELECT amount FROM parry_holds h WHERE id = ? AND scope = ?"
                        " AND (expires > ? OR EXISTS (SELECT 1 FROM parry_scope_meta m"
                        " WHERE m.scope = h.scope AND m.mode = 'strict'))",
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
            # Renewing the lease too: a long stream keeps its hold alive, and
            # counts as activity for its TTL scopes (a run must not expire
            # under a stream that is still being billed to it).
            now = time.time()
            c.execute(
                "UPDATE parry_holds SET amount = ?, expires = ? WHERE id = ?",
                (amount, now + self.hold_ttl, hold_id),
            )
            c.execute(
                "UPDATE parry_scope_meta SET touched = ? WHERE ttl IS NOT NULL AND scope IN"
                " (SELECT scope FROM parry_holds WHERE id = ?)",
                (now, hold_id),
            )

    def settle(
        self,
        charges: Mapping[str, float],
        release: str | None = None,
        *,
        windows: Mapping[str, float] | None = None,
    ) -> None:
        now = time.time()
        with self._tx() as c:
            touched: list[str] = []
            for name, amount in charges.items():
                st = self._load_full(c, name, now)
                if st is None:
                    continue
                touched.append(name)
                if amount:
                    if windows is not None and st[3] > windows.get(name, st[3]):
                        continue  # admitted in a window that has since closed
                    c.execute(
                        "UPDATE parry_budgets SET spent = spent + ? WHERE scope = ?",
                        (amount, name),
                    )
            if touched:
                self._touch(c, touched, now)
            if release is not None:
                c.execute(
                    "UPDATE parry_scope_meta SET touched = ? WHERE ttl IS NOT NULL AND scope IN"
                    " (SELECT scope FROM parry_holds WHERE id = ?)",
                    (now, release),
                )
                c.execute("DELETE FROM parry_holds WHERE id = ?", (release,))

    @staticmethod
    def _touch(c: sqlite3.Connection, scopes: Sequence[str], now: float) -> None:
        """Renew the idle clock of TTL scopes (a no-op for scopes without one)."""
        c.executemany(
            "UPDATE parry_scope_meta SET touched = ? WHERE scope = ? AND ttl IS NOT NULL",
            [(now, s) for s in scopes],
        )

    def reset(self) -> None:
        now = time.time()
        with self._tx() as c:
            rows = c.execute("SELECT scope FROM parry_budgets").fetchall()
            # The window restarts now (not at the aligned boundary), so a call
            # admitted before the reset sees a later start and is not billed.
            c.executemany(
                "UPDATE parry_budgets SET spent = 0, start = ? WHERE scope = ?",
                [(now, scope) for (scope,) in rows],
            )
            c.execute("DELETE FROM parry_holds WHERE expires <= ?", (now,))

    def acquire(
        self, key: str, rpm: int | None, tpm: int | None, burst: int | None, tokens: int
    ) -> float:
        wait = self._acquire(key, rpm, tpm, burst, tokens)
        self._heartbeat.maybe_beat(time.time())
        return wait

    def _acquire(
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
        with self._hb_lock:
            if self._hb_conn is not None:
                self._hb_conn.close()
                self._hb_conn = None
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


# --- Redis --------------------------------------------------------------------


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
    features = BUILTIN_FEATURES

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
                ("meta", _LUA_META),
                ("status", _LUA_STATUS),
                ("reset", _LUA_RESET),
                ("acquire", _LUA_ACQUIRE),
                ("protocol", _LUA_PROTOCOL),
            )
        }
        self._protocol_ok = False
        self._heartbeat = _Heartbeat(self._hb_write, self._hb_read, self._hb_prune)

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
            if not self._protocol_ok:
                self._check_protocol()
            return self._scripts[name](keys=keys, args=args)
        except self._errors as exc:
            raise StateUnavailable(f"parry: Redis state store failed ({exc})") from exc

    def _check_protocol(self) -> None:
        """Record this store's protocol if new, refuse it if it isn't ours.
        Runs once, on the first script, so constructing a state stays offline."""
        stored = _text(
            self._scripts["protocol"](keys=[f"{self.prefix}protocol"], args=[PROTOCOL_VERSION])
        )
        if stored != str(PROTOCOL_VERSION):
            raise _protocol_error(stored)
        self._protocol_ok = True

    # --- worker heartbeat ------------------------------------------------------

    def _hb_write(self, worker_id: str, entry: dict[str, Any]) -> None:
        key = f"{self.prefix}workers"
        self._r.hset(key, worker_id, json.dumps(entry))
        self._r.expire(key, int(WORKER_TTL * 4))  # an abandoned store cleans itself up

    def _hb_read(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for wid, raw in self._r.hgetall(f"{self.prefix}workers").items():
            try:
                out[_text(wid)] = json.loads(_text(raw))
            except ValueError:
                continue
        return out

    def _hb_prune(self, ids: list[str]) -> None:
        self._r.hdel(f"{self.prefix}workers", *ids)

    def workers(self) -> dict[str, dict[str, Any]]:
        try:
            entries = self._hb_read()
        except self._errors as exc:
            raise StateUnavailable(f"parry: Redis state store failed ({exc})") from exc
        cutoff = time.time() - WORKER_TTL
        return {i: e for i, e in entries.items() if float(e.get("seen", 0.0)) >= cutoff}

    # --- BudgetState -----------------------------------------------------------

    def configure(
        self,
        scope: str,
        limit: float | None,
        period: float | None,
        *,
        mode: str | None = None,
        parent: str | None = None,
        ttl: float | None = None,
    ) -> None:
        if limit is not None and limit < 0:
            raise ValueError("budget limit must be >= 0")
        check_meta_args(mode, ttl)
        parent_op = "keep" if parent is None else ("clear" if parent == "" else "set")
        self._run(
            "configure",
            [f"{self.prefix}b:{scope}", f"{self.prefix}scopes", f"{self.prefix}m:{scope}"],
            [
                scope,
                "" if limit is None else repr(float(limit)),
                "" if period is None else repr(float(period)),
                mode or "",
                parent_op,
                parent or "",
                "" if ttl is None else repr(float(ttl)),
            ],
        )

    def meta(self, scope: str) -> ScopeMeta | None:
        out = self._run("meta", [f"{self.prefix}b:{scope}", f"{self.prefix}m:{scope}"], [])
        if not out:
            return None
        mode, parent, ttl = (_text(v) for v in out)
        return ScopeMeta(mode or "reserve", parent or None, float(ttl) if ttl else None)

    def scope_names(self) -> tuple[str, ...]:
        try:
            return tuple(_text(v) for v in self._r.smembers(f"{self.prefix}scopes"))
        except self._errors as exc:
            raise StateUnavailable(f"parry: Redis state store failed ({exc})") from exc

    def remove(self, scope: str) -> bool:
        try:
            gone = self._r.delete(*self._triple(scope))
            self._r.delete(f"{self.prefix}m:{scope}")
            self._r.srem(f"{self.prefix}scopes", scope)
        except self._errors as exc:
            raise StateUnavailable(f"parry: Redis state store failed ({exc})") from exc
        return bool(gone)

    def status(self, scope: str) -> tuple[float | None, float, float] | None:
        out = self._run("status", [*self._triple(scope), f"{self.prefix}m:{scope}"], [])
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
        strict: StrictTerms | None = None,
    ) -> Admission:
        names = _unique(scopes)
        if not names:
            return Admission(None, None, ())
        # A hold id is needed when either the v1 hold or the strict hold is
        # positive; the script says which one applied.
        wants_hold = hold > 0 or (strict is not None and strict.hold > 0)
        hold_id = uuid.uuid4().hex if wants_hold else ""
        keys = [k for s in names for k in self._triple(s)]
        keys += [f"{self.prefix}m:{s}" for s in names]
        args: list[Any] = [
            len(names),
            repr(float(need)),
            repr(float(hold)),
            repr(float(charge)),
            int(unpriced),
            int(exhausted_check),
            hold_id,
            repr(float(self.hold_ttl)),
            "1" if strict is not None else "0",
            "" if strict is None or strict.need is None else repr(float(strict.need)),
            repr(float(strict.hold)) if strict is not None else "0",
        ]
        out = self._run("admit", keys, args)
        mask = _text(out[1])
        found = tuple(s for s, m in zip(names, mask, strict=True) if m == "1")
        if int(out[0]) == 1:
            kind, index = _text(out[2]), int(out[3])
            strict_on = len(out) > 6 and _text(out[6]) == "1"
            rej = Rejection(
                names[index - 1], kind, float(_text(out[4])), float(_text(out[5])), strict_on
            )
            adm = Admission(rej, None, found, strict_on)
        else:
            strict_on = len(out) > 2 and _text(out[2]) == "1"
            starts = [_text(v) for v in out[3 : 3 + len(names)]]
            windows = tuple(float(st) for st, m in zip(starts, mask, strict=False) if m == "1")
            applied = strict.hold if strict is not None and strict_on else hold
            if not hold_id or not found or applied <= 0:
                adm = Admission(None, None, found, strict_on, windows)
            else:
                with self._lock:
                    self._hold_scopes[hold_id] = found
                adm = Admission(None, hold_id, found, strict_on, windows)
        self._heartbeat.maybe_beat(time.time())
        return adm

    def check(self, scopes: Sequence[str], need: float, own_hold: str | None) -> Rejection | None:
        names = _unique(scopes)
        if not names:
            return None
        keys = [k for s in names for k in self._triple(s)]
        keys += [f"{self.prefix}m:{s}" for s in names]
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
        keys = [k for s in names for k in (*self._triple(s), f"{self.prefix}m:{s}")]
        self._run("resize", keys, [hold_id, repr(float(amount)), repr(float(self.hold_ttl))])

    def settle(
        self,
        charges: Mapping[str, float],
        release: str | None = None,
        *,
        windows: Mapping[str, float] | None = None,
    ) -> None:
        with self._lock:
            held = self._hold_scopes.pop(release, ()) if release else ()
        names = _unique([*charges, *held])
        if not names:
            return
        keys = [k for s in names for k in self._triple(s)]
        keys += [f"{self.prefix}m:{s}" for s in names]
        amounts = [repr(float(charges.get(s, 0.0))) for s in names]
        starts = [repr(float(windows[s])) if windows and s in windows else "" for s in names]
        # Scopes that were only charged (not held) still get the HDEL; it's a no-op.
        self._run("settle", keys, [len(names), release or "", *amounts, *starts])

    def reset(self) -> None:
        try:
            scopes = [_text(s) for s in self._r.smembers(f"{self.prefix}scopes")]
        except self._errors as exc:
            raise StateUnavailable(f"parry: Redis state store failed ({exc})") from exc
        for scope in scopes:
            self._run("reset", self._triple(scope), [])

    def acquire(
        self, key: str, rpm: int | None, tpm: int | None, burst: int | None, tokens: int
    ) -> float:
        p = self.prefix
        out = self._run(
            "acquire",
            [f"{p}r:{key}\x00tokens", f"{p}r:{key}\x00requests"],
            [tpm or "", rpm or "", burst or "", int(tokens)],
        )
        self._heartbeat.maybe_beat(time.time())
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
