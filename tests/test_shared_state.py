"""Shared state: budgets and rate limits every process sees (Parry(state=...))."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from conftest import chat

import parry
from parry import BudgetExceeded, StateUnavailable, _backends
from parry._backends import SQLiteState, open_state
from parry._budget import GLOBAL, BudgetBook

OUT_PER_CALL = 0.005  # 5 output tokens at $1000/M; input is free


def _priced(**kwargs) -> parry.Parry:
    g = parry.install(cache=False, **kwargs)
    g.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1000.0)
    return g


# --- open_state ----------------------------------------------------------------


def test_open_state_parses_specs(tmp_path):
    assert isinstance(open_state("memory"), BudgetBook)
    st = open_state(f"sqlite:///{tmp_path.as_posix()}/a.db")
    assert isinstance(st, SQLiteState) and Path(st.path) == tmp_path / "a.db"
    assert isinstance(open_state(tmp_path / "b.db"), SQLiteState)
    with pytest.raises(ValueError):
        open_state("postgres://nope")
    with pytest.raises(ValueError):
        open_state("sqlite://")


def test_unusable_store_fails_loudly(tmp_path):
    with pytest.raises(StateUnavailable):
        SQLiteState(tmp_path / "missing-dir" / "x.db")


# --- SQLiteState unit -------------------------------------------------------------


def test_two_handles_share_one_budget(tmp_path):
    a, b = SQLiteState(tmp_path / "s.db"), SQLiteState(tmp_path / "s.db")
    a.configure("t", 1.0, None)
    adm = a.admit(["t"], 0.0, hold=0.4)
    assert adm.rejection is None and adm.hold_id
    assert b.available("t") == pytest.approx(0.6)  # the other "process" sees the hold
    b.settle({"t": 0.3})
    a.settle({"t": 0.1}, release=adm.hold_id)
    assert b.status("t") == (1.0, pytest.approx(0.4), 0.0)


def test_configure_keeps_spend_across_restarts(tmp_path):
    st = SQLiteState(tmp_path / "s.db")
    st.configure("t", 1.0, None)
    st.settle({"t": 0.7})
    st.close()
    st = SQLiteState(tmp_path / "s.db")
    st.configure("t", 2.0, None)  # a worker restarting re-runs its setup
    assert st.status("t") == (2.0, pytest.approx(0.7), 0.0)


def test_admission_rules_match_the_in_process_book(tmp_path):
    for st in (BudgetBook(), SQLiteState(tmp_path / "s.db")):
        st.configure("t", 1.0, None)
        assert st.admit(["t"], 0.0, unpriced=True).rejection.kind == "unpriced"
        assert st.admit(["t"], 1.5).rejection.kind == "estimate"
        st.settle({"t": 1.0})
        assert st.admit(["t"], 0.0).rejection.kind == "exhausted"
        assert st.admit(["nobody"], 9.9).rejection is None  # unknown scope: unlimited
        st.reset()
        assert st.available("t") == pytest.approx(1.0)


def test_expired_hold_is_not_counted(tmp_path, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(_backends.time, "time", lambda: clock[0])
    st = SQLiteState(tmp_path / "s.db", hold_ttl=60)
    st.configure("t", 1.0, None)
    st.admit(["t"], 0.0, hold=0.9)  # a worker that then crashes, never settling
    assert st.available("t") == pytest.approx(0.1)
    clock[0] += 61
    assert st.available("t") == pytest.approx(1.0)  # the lease ran out


def test_windows_align_to_the_epoch(tmp_path, monkeypatch):
    clock = [86400.0 * 100 + 3600]  # 01:00 UTC
    monkeypatch.setattr(_backends.time, "time", lambda: clock[0])
    st = SQLiteState(tmp_path / "s.db")
    st.configure("t", 1.0, 86400.0)
    st.settle({"t": 0.8})
    clock[0] = 86400.0 * 101 - 1  # 23:59:59 the same day
    assert st.spent("t") == pytest.approx(0.8)
    clock[0] = 86400.0 * 101 + 1  # just after midnight UTC
    assert st.spent("t") == 0.0


def test_shared_rate_limit_is_one_bucket(tmp_path, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(_backends.time, "time", lambda: clock[0])
    a, b = SQLiteState(tmp_path / "s.db"), SQLiteState(tmp_path / "s.db")
    assert a.acquire("openai:gpt-4o", 2, None, None, 0) == 0.0
    assert b.acquire("openai:gpt-4o", 2, None, None, 0) == 0.0
    wait = a.acquire("openai:gpt-4o", 2, None, None, 0)  # burst of 2 is used up
    assert wait == pytest.approx(30.0)
    clock[0] += 30
    assert b.acquire("openai:gpt-4o", 2, None, None, 0) == 0.0


def test_refused_acquire_burns_no_slot(tmp_path, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(_backends.time, "time", lambda: clock[0])
    st = SQLiteState(tmp_path / "s.db")
    # The token bucket is empty; the request bucket must not lose its slot.
    assert st.acquire("k", 10, 100, None, 100) == 0.0
    assert st.acquire("k", 10, 100, None, 50) > 0
    clock[0] += 60
    assert st.acquire("k", 10, 100, None, 1) == 0.0


# --- through the guard ---------------------------------------------------------------


def test_guards_on_one_store_share_a_scope_budget(tmp_path, openai_client):
    db = f"sqlite:///{(tmp_path / 's.db').as_posix()}"
    g1 = _priced(state=db)
    g1.set_budget("acme", 2.5 * OUT_PER_CALL)
    g2 = parry.Parry(cache=False, state=db)  # another worker
    g2.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1000.0)
    g2.set_budget("acme", 2.5 * OUT_PER_CALL)
    with g1.scope("acme"):
        chat(openai_client, content="one")
        chat(openai_client, content="two")
    g2.wrap(openai_client)
    with g2.scope("acme"):
        chat(openai_client, content="three")  # crosses the line
        with pytest.raises(BudgetExceeded):
            chat(openai_client, content="four")
    assert g1.budget_remaining("acme") < 0


def test_shared_global_budget_and_reset(tmp_path, openai_client):
    db = tmp_path / "s.db"
    guard = _priced(state=db, max_cost_usd=OUT_PER_CALL)
    chat(openai_client)
    with pytest.raises(BudgetExceeded):
        chat(openai_client, content="again")
    guard.reset_stats()  # session counters only; shared spend stays
    with pytest.raises(BudgetExceeded):
        chat(openai_client, content="again")
    guard.reset_budgets()
    chat(openai_client, content="again")


def test_unlimited_guard_makes_no_shared_writes(tmp_path, openai_client):
    guard = _priced(state=tmp_path / "s.db")
    chat(openai_client)
    assert guard._state.status(GLOBAL) is None


def test_store_outage_fails_closed(tmp_path, mock, openai_client):
    guard = _priced(state=tmp_path / "s.db", max_cost_usd=1.0)
    guard._state.close()
    with pytest.raises(StateUnavailable):
        chat(openai_client)
    assert mock.count() == 0  # nothing was sent


# --- several real processes ------------------------------------------------------------

_WORKER = textwrap.dedent(
    """
    import json, sys
    from concurrent.futures import ThreadPoolExecutor
    import openai, parry

    url, state = sys.argv[1], sys.argv[2]
    guard = parry.install(cache=False, state=state, max_cost_usd=0.02, coalesce=False)
    guard.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1000.0)
    client = openai.OpenAI(base_url=url + "/v1", api_key="k", max_retries=0)

    def one(i):
        try:
            client.chat.completions.create(
                model="gpt-4o", max_tokens=5,
                messages=[{"role": "user", "content": f"q{i}"}],
            )
            return True
        except parry.BudgetExceeded:
            return False

    with ThreadPoolExecutor(4) as pool:
        print(json.dumps(sum(pool.map(one, range(4)))))
    """
)


def test_processes_cannot_overshoot_a_shared_budget(tmp_path, mock):
    # $0.02 fits four $0.005 calls in total. Three processes x four concurrent
    # calls each would spend $0.06 with per-process budgets.
    script = tmp_path / "worker.py"
    script.write_text(_WORKER)
    state = f"sqlite:///{(tmp_path / 'shared.db').as_posix()}"
    mock.state.delay = 0.3
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent)}
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), mock.url, state],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(3)
    ]
    succeeded = 0
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err
        succeeded += json.loads(out.strip().splitlines()[-1])
    assert succeeded == 4
    assert mock.count("/chat/completions") == 4
    final = SQLiteState(tmp_path / "shared.db").status(GLOBAL)
    assert final[1] == pytest.approx(0.02) and final[2] == 0.0


def test_sqlalchemy_style_absolute_sqlite_url(tmp_path):
    posix = tmp_path.as_posix()
    four_slashes = (
        f"sqlite:///{posix}/a.db" if posix.startswith("/") else f"sqlite:////{posix}/a.db"
    )
    st = open_state(four_slashes)
    assert isinstance(st, SQLiteState)
    assert Path(st.path) == tmp_path / "a.db"
    st.close()


# --- protocol record and worker heartbeat -------------------------------------


def _meta(path, key):
    with sqlite3.connect(path) as c:
        row = c.execute("SELECT value FROM parry_meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def _set_meta(path, key, value):
    c = sqlite3.connect(path, isolation_level=None)
    c.execute("UPDATE parry_meta SET value = ? WHERE key = ?", (value, key))
    c.close()


def _insert_worker(path, wid, *, parry_version, seen, protocol=1):
    c = sqlite3.connect(path, isolation_level=None)
    c.execute(
        "INSERT INTO parry_workers (id, parry, protocol, seen) VALUES (?, ?, ?, ?)",
        (wid, parry_version, protocol, seen),
    )
    c.close()


def _make_1_0_file(path, *, scope, lim, spent):
    c = sqlite3.connect(path, isolation_level=None)
    c.executescript(
        """
        CREATE TABLE parry_budgets (
            scope TEXT PRIMARY KEY, lim REAL, period REAL,
            start REAL NOT NULL, spent REAL NOT NULL DEFAULT 0
        );
        CREATE TABLE parry_holds (
            id TEXT NOT NULL, scope TEXT NOT NULL, amount REAL NOT NULL,
            expires REAL NOT NULL, PRIMARY KEY (id, scope)
        );
        CREATE INDEX parry_holds_scope ON parry_holds (scope, expires);
        CREATE TABLE parry_buckets (key TEXT PRIMARY KEY, tat REAL NOT NULL);
        """
    )
    c.execute(
        "INSERT INTO parry_budgets (scope, lim, period, start, spent) VALUES (?, ?, NULL, 0, ?)",
        (scope, lim, spent),
    )
    c.close()


def test_sqlite_store_records_protocol_1(tmp_path):
    st = SQLiteState(tmp_path / "s.db")
    assert st.protocol() == 1
    assert _meta(tmp_path / "s.db", "protocol") == "1"


def test_sqlite_refuses_a_newer_protocol(tmp_path):
    SQLiteState(tmp_path / "s.db").close()
    _set_meta(tmp_path / "s.db", "protocol", "2")
    with pytest.raises(StateUnavailable, match="speaks protocol 2; parry .* speaks protocol 1"):
        SQLiteState(tmp_path / "s.db")


def test_sqlite_upgrades_a_1_0_file_in_place(tmp_path):
    _make_1_0_file(tmp_path / "s.db", scope="acme", lim=5.0, spent=1.25)
    st = SQLiteState(tmp_path / "s.db")
    assert st.status("acme") == (5.0, 1.25, 0.0)
    assert st.protocol() == 1


def test_sqlite_heartbeat_lists_this_worker(tmp_path):
    st = SQLiteState(tmp_path / "s.db")
    st.configure("a", 1.0, None)
    st.admit(["a"], 0.1, hold=0.1)
    (entry,) = st.workers().values()
    assert entry["parry"] == parry.__version__ and entry["protocol"] == 1


def test_older_live_worker_is_warned_about(tmp_path, caplog):
    st = SQLiteState(tmp_path / "s.db")
    _insert_worker(tmp_path / "s.db", "old", parry_version="0.9.0", seen=time.time())
    st.configure("a", 1.0, None)
    st.admit(["a"], 0.1)
    assert "a worker running parry 0.9.0 shares this state store" in caplog.text


def test_stale_worker_is_pruned_not_warned(tmp_path, caplog):
    st = SQLiteState(tmp_path / "s.db")
    _insert_worker(tmp_path / "s.db", "old", parry_version="0.9.0", seen=time.time() - 1000)
    st.configure("a", 1.0, None)
    st.admit(["a"], 0.1)
    assert "0.9.0" not in caplog.text
    with sqlite3.connect(tmp_path / "s.db") as c:
        ids = {r[0] for r in c.execute("SELECT id FROM parry_workers")}
    assert "old" not in ids and len(ids) == 1


def test_acquire_alone_records_the_worker(tmp_path):
    st = SQLiteState(tmp_path / "s.db")
    assert st.acquire("k", 60, None, None, 1) == 0.0
    (entry,) = st.workers().values()
    assert entry["parry"] == parry.__version__
