"""Optional SQLite persistence for the response cache and the spend ledger.

Persistence is opt-in (``Parry(storage="parry.db")``). Any SQLite failure
(corrupt file, read-only disk, locked database) disables the store with a
warning; parry keeps working from memory.

The guard opens its store with ``write_behind=True``: cache entries and ledger
rows are queued and committed in batches by a background thread, so a guarded
call never waits on a disk commit. The process always reads its own writes
(pending cache entries are served from an overlay, and ledger queries flush
first); other processes see them within ``flush_interval`` seconds. Pending
writes are flushed on ``close()``, ``flush()`` and interpreter exit.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import sqlite3
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("parry")

# Commit a batch once this many writes are queued, or after flush_interval.
_BATCH = 64
_LIVE_STORES: weakref.WeakSet[SQLiteStore] = weakref.WeakSet()


def _flush_all_at_exit() -> None:
    for store in list(_LIVE_STORES):
        with contextlib.suppress(Exception):
            store.close()


atexit.register(_flush_all_at_exit)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    tokens     INTEGER NOT NULL DEFAULT 0,
    cost_usd   REAL NOT NULL DEFAULT 0,
    expires_at REAL
);
CREATE TABLE IF NOT EXISTS ledger (
    ts            REAL NOT NULL,
    provider      TEXT NOT NULL,
    model         TEXT NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd      REAL,
    estimated     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ledger_ts ON ledger (ts);
"""

# Columns added after the first release, as (name, declaration). Older ledgers
# are upgraded in place when opened; existing rows read as unscoped, standard
# tier, billed calls with no latency recorded.
_LEDGER_UPGRADES = (
    ("scope", "TEXT"),
    ("tier", "TEXT NOT NULL DEFAULT 'standard'"),
    ("cached", "INTEGER NOT NULL DEFAULT 0"),
    ("latency_ms", "REAL"),
    ("saved_usd", "REAL NOT NULL DEFAULT 0"),
)

# Billed calls only: cache hits are ledger rows too, but they are not requests
# that reached a provider, and every existing report counts those.
_BILLED = "cached = 0"


@dataclass(frozen=True)
class SpendSummary:
    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: float


@dataclass(frozen=True)
class CacheSummary:
    hits: int
    saved_usd: float


@dataclass(frozen=True)
class LedgerHealth:
    requests: int
    estimated: int  # requests whose usage was estimated, not reported by the SDK
    unpriced: int  # requests with no known price (cost_usd IS NULL)


class SQLiteStore:
    def __init__(
        self,
        path: str | Path,
        *,
        max_entries: int = 100_000,
        write_behind: bool = False,
        flush_interval: float = 0.05,
    ) -> None:
        self.path = str(path)
        self.max_entries = max_entries
        self._lock = threading.Lock()  # guards the connection
        self._conn: sqlite3.Connection | None = None
        self._writes = 0
        self._write_behind = write_behind
        self._flush_interval = flush_interval
        # Queued writes and the cache rows they will create (read-your-writes).
        self._cv = threading.Condition(threading.Lock())
        self._pending: list[tuple[str, tuple[Any, ...]]] = []
        self._overlay: dict[str, tuple[str, int, float, float | None]] = {}
        self._closing = False
        self._writer: threading.Thread | None = None
        try:
            conn = sqlite3.connect(self.path, check_same_thread=False, timeout=5.0)
            conn.executescript(_SCHEMA)
            have = {row[1] for row in conn.execute("PRAGMA table_info(ledger)")}
            for name, decl in _LEDGER_UPGRADES:
                if name not in have:
                    conn.execute(f"ALTER TABLE ledger ADD COLUMN {name} {decl}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS ledger_scope ON ledger (scope, ts) WHERE scope IS NOT NULL"
            )
            with contextlib.suppress(sqlite3.DatabaseError):
                conn.execute("PRAGMA journal_mode=WAL")
                # Safe in WAL mode (no corruption on crash); skips an fsync per commit.
                conn.execute("PRAGMA synchronous=NORMAL")
            conn.commit()
            self._conn = conn
        except sqlite3.DatabaseError as exc:
            log.warning(
                "parry: storage %s unavailable (%s); continuing in memory only", self.path, exc
            )
        if write_behind and self._conn is not None:
            _LIVE_STORES.add(self)

    # --- write queue -------------------------------------------------------

    def _enqueue(self, sql: str, params: tuple[Any, ...]) -> None:
        if self._conn is None:
            return
        with self._cv:
            self._pending.append((sql, params))
            if self._write_behind:
                if self._writer is None and not self._closing:
                    self._writer = threading.Thread(
                        target=self._run, name="parry-sqlite-writer", daemon=True
                    )
                    self._writer.start()
                self._cv.notify()
        if not self._write_behind or self._writer is None:
            self.flush()

    def _run(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: bool(self._pending) or self._closing)
                if self._closing:
                    return  # close() flushes what is left
                # Let a burst accumulate into one transaction.
                self._cv.wait_for(
                    lambda: len(self._pending) >= _BATCH or self._closing,
                    timeout=self._flush_interval,
                )
            self.flush()

    def flush(self) -> None:
        """Commit every queued write now."""
        with self._lock:
            with self._cv:
                batch, self._pending = self._pending, []
                self._overlay.clear()  # rows become visible in the DB under _lock
            if not batch or self._conn is None:
                return
            try:
                for sql, params in batch:
                    self._conn.execute(sql, params)
                    if sql == _PUT_SQL:
                        self._writes += 1
                        if self._writes % 256 == 0:
                            self._evict()
                self._conn.commit()
            except sqlite3.Error as exc:
                self._fail(exc)

    @property
    def ok(self) -> bool:
        return self._conn is not None

    def _fail(self, exc: Exception) -> None:
        log.warning("parry: storage %s failed (%s); continuing in memory only", self.path, exc)
        with self._cv:
            self._pending.clear()
            self._overlay.clear()
        conn, self._conn = self._conn, None
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()

    # --- cache -------------------------------------------------------------

    def get(self, key: str) -> tuple[str, int, float] | None:
        with self._cv:
            queued = self._overlay.get(key)
        if queued is not None:
            value, tokens, cost, expires = queued
            if expires is None or expires >= time.time():
                return value, tokens, cost
        with self._lock:
            if self._conn is None:
                return None
            try:
                row = self._conn.execute(
                    "SELECT value, tokens, cost_usd, expires_at FROM cache WHERE key = ?", (key,)
                ).fetchone()
                if row is None:
                    return None
                if row[3] is not None and row[3] < time.time():
                    self._conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                    self._conn.commit()
                    return None
                return row[0], int(row[1]), float(row[2])
            except sqlite3.Error as exc:
                self._fail(exc)
                return None

    def put(self, key: str, value: str, tokens: int, cost_usd: float, ttl: float | None) -> None:
        expires = time.time() + ttl if ttl else None
        if self._conn is None:
            return
        with self._cv:
            self._overlay[key] = (value, tokens, cost_usd, expires)
        self._enqueue(_PUT_SQL, (key, value, tokens, cost_usd, expires))

    def delete(self, key: str) -> None:
        self.flush()  # rare; keep it ordered after any queued put of the same key
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                self._conn.commit()
            except sqlite3.Error as exc:
                self._fail(exc)

    def clear_cache(self) -> None:
        self.flush()
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute("DELETE FROM cache")
                self._conn.commit()
            except sqlite3.Error as exc:
                self._fail(exc)

    def _evict(self) -> None:
        assert self._conn is not None
        self._conn.execute(
            "DELETE FROM cache WHERE expires_at IS NOT NULL AND expires_at < ?", (time.time(),)
        )
        (count,) = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()
        excess = count - self.max_entries
        if excess > 0:
            self._conn.execute(
                "DELETE FROM cache WHERE key IN (SELECT key FROM cache ORDER BY expires_at ASC LIMIT ?)",
                (excess,),
            )

    # --- ledger ------------------------------------------------------------

    def record(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float | None,
        estimated: bool,
        *,
        scope: str | None = None,
        tier: str = "standard",
        cached: bool = False,
        latency_ms: float | None = None,
        saved_usd: float = 0.0,
    ) -> None:
        """One ledger row: a billed call, or (``cached=True``) a cache hit
        that cost nothing and saved ``saved_usd``."""
        self._enqueue(
            _LEDGER_SQL,
            (
                time.time(),
                provider,
                model,
                input_tokens,
                output_tokens,
                cost_usd,
                int(estimated),
                scope,
                tier,
                int(cached),
                latency_ms,
                saved_usd,
            ),
        )

    def spend(self, since: float | None = None) -> SpendSummary | None:
        self.flush()
        with self._lock:
            if self._conn is None:
                return None
            try:
                row = self._conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),"
                    f" COALESCE(SUM(cost_usd), 0) FROM ledger WHERE ts >= ? AND {_BILLED}",
                    (since or 0.0,),
                ).fetchone()
            except sqlite3.Error as exc:
                self._fail(exc)
                return None
        return SpendSummary(int(row[0]), int(row[1]), int(row[2]), float(row[3]))

    def spend_by_scope(self, since: float | None = None) -> list[tuple[str, SpendSummary]]:
        """Billed spend per budget scope (e.g. tenant), most expensive first.
        Calls made outside any scope are left out."""
        self.flush()
        with self._lock:
            if self._conn is None:
                return []
            try:
                rows = self._conn.execute(
                    "SELECT scope, COUNT(*), SUM(input_tokens), SUM(output_tokens),"
                    " COALESCE(SUM(cost_usd), 0) FROM ledger"
                    f" WHERE ts >= ? AND scope IS NOT NULL AND {_BILLED}"
                    " GROUP BY scope ORDER BY 5 DESC",
                    (since or 0.0,),
                ).fetchall()
            except sqlite3.Error as exc:
                self._fail(exc)
                return []
        return [(r[0], SpendSummary(int(r[1]), int(r[2]), int(r[3]), float(r[4]))) for r in rows]

    def cache_summary(self, since: float | None = None) -> CacheSummary | None:
        """Cache hits recorded in the ledger and the spend they avoided."""
        self.flush()
        with self._lock:
            if self._conn is None:
                return None
            try:
                row = self._conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(saved_usd), 0) FROM ledger"
                    " WHERE ts >= ? AND cached = 1",
                    (since or 0.0,),
                ).fetchone()
            except sqlite3.Error as exc:
                self._fail(exc)
                return None
        return CacheSummary(int(row[0]), float(row[1]))

    def spend_by_model(self, since: float | None = None) -> list[tuple[str, SpendSummary]]:
        self.flush()
        with self._lock:
            if self._conn is None:
                return []
            try:
                rows = self._conn.execute(
                    "SELECT provider || ':' || model, COUNT(*), SUM(input_tokens), SUM(output_tokens),"
                    f" COALESCE(SUM(cost_usd), 0) FROM ledger WHERE ts >= ? AND {_BILLED}"
                    " GROUP BY provider, model ORDER BY 5 DESC",
                    (since or 0.0,),
                ).fetchall()
            except sqlite3.Error as exc:
                self._fail(exc)
                return []
        return [(r[0], SpendSummary(int(r[1]), int(r[2]), int(r[3]), float(r[4]))) for r in rows]

    def ledger_health(self, since: float | None = None) -> LedgerHealth | None:
        self.flush()
        with self._lock:
            if self._conn is None:
                return None
            try:
                row = self._conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(estimated), 0),"
                    " SUM(CASE WHEN cost_usd IS NULL THEN 1 ELSE 0 END)"
                    f" FROM ledger WHERE ts >= ? AND {_BILLED}",
                    (since or 0.0,),
                ).fetchone()
            except sqlite3.Error as exc:
                self._fail(exc)
                return None
        return LedgerHealth(int(row[0]), int(row[1]), int(row[2] or 0))

    def close(self) -> None:
        """Flush queued writes and close. Safe to call more than once."""
        with self._cv:
            self._closing = True
            writer = self._writer
            self._cv.notify_all()
        if writer is not None and writer is not threading.current_thread():
            writer.join(timeout=5.0)
        self.flush()
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
        _LIVE_STORES.discard(self)


_PUT_SQL = (
    "INSERT OR REPLACE INTO cache (key, value, tokens, cost_usd, expires_at) VALUES (?, ?, ?, ?, ?)"
)
_LEDGER_SQL = (
    "INSERT INTO ledger (ts, provider, model, input_tokens, output_tokens, cost_usd, estimated,"
    " scope, tier, cached, latency_ms, saved_usd) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def start_of_today() -> float:
    lt = time.localtime()
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
