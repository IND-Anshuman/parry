"""Per-scope metadata in the state stores: mode, parent and run TTL.

Parametrised over every backend: in-process, SQLite and (when ``REDIS_URL`` is
set) Redis. TTL expiry is clock-driven, so the Redis case skips it: Redis reads
its own clock inside the script.
"""

from __future__ import annotations

import os
import sqlite3
from uuid import uuid4

import pytest

from parry import _backends, _budget, _lua
from parry._backends import RedisState, SQLiteState
from parry._budget import BUDGET_MODES, BudgetBook, BudgetState, ScopeMeta

REDIS_URL = os.environ.get("REDIS_URL")

# The SQLite schema as 1.1 shipped it: no parry_scope_meta table.
SCHEMA_1_1 = """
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
"""


@pytest.fixture(params=["memory", "sqlite", "redis"])
def backend(request, tmp_path):
    kind = request.param
    if kind == "memory":
        yield kind, BudgetBook()
    elif kind == "sqlite":
        state = SQLiteState(tmp_path / "s.db")
        yield kind, state
        state.close()
    else:
        if not REDIS_URL:
            pytest.skip("set REDIS_URL to run the Redis backend")
        state = RedisState.from_url(REDIS_URL, prefix=f"{{m{uuid4().hex}}}:")
        yield kind, state
        for key in state._r.scan_iter(match=state.prefix + "*"):
            state._r.delete(key)
        state.close()


@pytest.fixture
def clocked(backend, monkeypatch):
    """The backend plus a one-element list holding its (patched) clock."""
    kind, state = backend
    if kind == "redis":
        pytest.skip("Redis expires keys on its own clock; a test cannot fake it")
    clock = [1000.0]
    if kind == "memory":
        monkeypatch.setattr(_budget.time, "monotonic", lambda: clock[0])
    else:
        monkeypatch.setattr(_backends.time, "time", lambda: clock[0])
    return state, clock


def test_mode_defaults_to_reserve(backend):
    _, state = backend
    assert state.meta("t") is None
    state.configure("t", 1.0, None)
    assert state.meta("t") == ScopeMeta(mode="reserve", parent=None, ttl=None)
    assert BUDGET_MODES == ("reserve", "strict")


def test_configure_without_mode_keeps_strict(backend):
    _, state = backend
    state.configure("t", 1.0, None, mode="strict", parent="org")
    state.configure("t", 2.0, None)  # what set_budget() without mode= does
    assert state.meta("t") == ScopeMeta(mode="strict", parent="org", ttl=None)
    assert state.status("t") == (2.0, 0.0, 0.0)
    state.configure("t", 2.0, None, mode="reserve")  # only an explicit mode changes it
    assert state.meta("t").mode == "reserve"


def test_invalid_mode_rejected(backend):
    _, state = backend
    with pytest.raises(ValueError, match="mode"):
        state.configure("t", 1.0, None, mode="loose")
    assert state.meta("t") is None  # nothing was written
    state.configure("t", 1.0, None, mode="strict")
    with pytest.raises(ValueError, match="mode"):
        state.configure("t", 1.0, None, mode="")
    assert state.meta("t").mode == "strict"


def test_invalid_ttl_rejected(backend):
    _, state = backend
    for bad in (0, -1.0):
        with pytest.raises(ValueError, match="ttl"):
            state.configure("t", 1.0, None, ttl=bad)
    assert state.meta("t") is None


def test_parent_set_and_clear(backend):
    _, state = backend
    state.configure("org", 10.0, None)
    state.configure("a", 1.0, None, parent="org")
    assert state.meta("a").parent == "org"
    state.configure("a", 1.0, None)  # None keeps
    assert state.meta("a").parent == "org"
    state.configure("a", 1.0, None, parent="")  # "" clears
    assert state.meta("a").parent is None
    state.configure("a", 1.0, None, parent="other")
    assert state.meta("a").parent == "other"


def test_ttl_round_trips(backend):
    _, state = backend
    state.configure("run", 1.0, None, mode="strict", parent="org", ttl=120.0)
    assert state.meta("run") == ScopeMeta(mode="strict", parent="org", ttl=120.0)
    state.configure("run", 2.0, None)  # None keeps the TTL
    assert state.meta("run").ttl == 120.0


def test_ttl_scope_expires_after_inactivity(clocked):
    state, clock = clocked
    state.configure("run", 1.0, None, ttl=10.0)
    state.configure("keep", 1.0, None)  # no TTL: never expires
    clock[0] += 9.0
    assert state.status("run") == (1.0, 0.0, 0.0)  # status does not renew it
    assert state.has("run")
    clock[0] += 1.5  # 10.5 s since configure
    assert state.status("run") is None
    assert state.meta("run") is None
    assert not state.has("run")
    clock[0] += 100_000.0
    assert state.status("keep") is not None
    # An expired scope is absent: admit ignores it, and it can be configured afresh.
    adm = state.admit(["run"], 5.0, hold=5.0)
    assert adm.scopes == () and adm.hold_id is None
    state.configure("run", 3.0, None)
    assert state.status("run") == (3.0, 0.0, 0.0)
    assert state.meta("run") == ScopeMeta()  # the old TTL and mode did not survive


@pytest.mark.parametrize("touch", ["configure", "admit", "settle"])
def test_activity_renews_ttl(clocked, touch):
    state, clock = clocked
    state.configure("run", 5.0, None, ttl=10.0)
    for _ in range(3):  # 3 x 6 s: far past one TTL, never idle for 10 s
        clock[0] += 6.0
        if touch == "configure":
            state.configure("run", 5.0, None)
        elif touch == "admit":
            state.admit(["run"], 0.0)
        else:
            state.settle({"run": 0.0})
        assert state.has("run"), f"{touch} did not renew the TTL"
    clock[0] += 10.5
    assert not state.has("run")


def test_releasing_a_hold_renews_ttl(clocked):
    state, clock = clocked
    state.configure("run", 5.0, None, ttl=10.0)
    adm = state.admit(["run"], 0.5, hold=0.5)
    clock[0] += 9.0
    state.settle({}, adm.hold_id)
    clock[0] += 9.0  # 18 s after the admit, 9 s after the release
    assert state.has("run")


def test_expired_scope_forgets_spend_and_holds(clocked):
    state, clock = clocked
    state.configure("run", 5.0, None, ttl=10.0)
    state.settle({"run": 2.0})
    state.admit(["run"], 1.0, hold=1.0)
    clock[0] += 11.0
    assert state.status("run") is None
    state.configure("run", 5.0, None)
    assert state.status("run") == (5.0, 0.0, 0.0)


def test_remove_drops_meta(backend):
    _, state = backend
    state.configure("t", 1.0, None, mode="strict", parent="org", ttl=60.0)
    assert state.remove("t") is True
    assert state.meta("t") is None
    assert state.remove("t") is False
    state.configure("t", 1.0, None)  # a fresh scope starts from defaults
    assert state.meta("t") == ScopeMeta()


def test_sqlite_1_1_file_gains_meta_table_in_place(tmp_path):
    path = tmp_path / "old.db"
    raw = sqlite3.connect(path, isolation_level=None)
    raw.executescript(SCHEMA_1_1)
    raw.execute(
        "INSERT INTO parry_budgets (scope, lim, period, start, spent) VALUES (?, ?, ?, ?, ?)",
        ("t", 1.0, None, 0.0, 0.25),
    )
    tables = {r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "parry_scope_meta" not in tables
    raw.close()

    state = SQLiteState(path)
    try:
        assert state.status("t") == (1.0, 0.25, 0.0)
        assert state.meta("t") == ScopeMeta()
        state.configure("t", 1.0, None, mode="strict")
        assert state.meta("t").mode == "strict"
        assert state.status("t") == (1.0, 0.25, 0.0)
    finally:
        state.close()
    check = sqlite3.connect(path)
    tables = {r[0] for r in check.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    check.close()
    assert "parry_scope_meta" in tables


def test_sqlite_v1_remove_leaves_no_stale_meta(tmp_path):
    """A 1.1 worker's remove() knows nothing about the meta table; a later
    configure of the same name must not inherit the old mode."""
    state = SQLiteState(tmp_path / "s.db")
    try:
        state.configure("t", 1.0, None, mode="strict", parent="org")
        raw = sqlite3.connect(tmp_path / "s.db", isolation_level=None)
        raw.execute("DELETE FROM parry_budgets WHERE scope = 't'")  # what 1.1's remove() does
        raw.close()
        assert state.meta("t") is None
        state.configure("t", 1.0, None)
        assert state.meta("t") == ScopeMeta()
    finally:
        state.close()


def test_old_style_configure_call_still_works(backend):
    _, state = backend
    state.configure("t", 1.0, None)  # the three-argument 1.1 call
    state.configure("t", 2.0, 3600.0)
    state.set("u", 0.5, None)  # the original BudgetBook spelling
    assert state.status("t")[0] == 2.0
    assert state.status("u") == (0.5, 0.0, 0.0)
    assert state.meta("t") == ScopeMeta()


def test_backends_advertise_features(backend):
    _, state = backend
    assert state.features == frozenset({"meta", "strict", "windows"})


def test_base_state_defaults():
    class Minimal(BudgetState):
        def status(self, scope):
            return (1.0, 0.0, 0.0) if scope == "here" else None

    s = Minimal()
    assert s.features == frozenset()
    assert s.hold_ttl is None
    assert s.meta("here") == ScopeMeta()
    assert s.meta("gone") is None


def test_lua_sources_moved_but_reexported():
    assert _backends._LUA_ADMIT is _lua._LUA_ADMIT
    for name in (
        "ACQUIRE",
        "ADMIT",
        "CHECK",
        "CONFIGURE",
        "META",
        "PROTOCOL",
        "RESET",
        "RESIZE",
        "SETTLE",
        "STATUS",
    ):
        full = f"_LUA_{name}"
        assert getattr(_backends, full) is getattr(_lua, full), full
    assert not any(n.startswith("_LUA_") for n in vars(_budget))
