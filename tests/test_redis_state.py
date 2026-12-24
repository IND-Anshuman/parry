"""Redis backends.

The cache tier runs everywhere against a small in-memory fake client. The
budget/rate-limit state runs Lua on the server, so those tests need a real
Redis: set REDIS_URL (CI starts one as a service container).
"""

from __future__ import annotations

import fnmatch
import os
import uuid

import pytest
from conftest import chat

import parry
from parry import StateUnavailable
from parry._backends import RedisCache, RedisState

# --- cache tier (fake client) --------------------------------------------------


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.down = False

    def _check(self) -> None:
        if self.down:
            raise ConnectionError("redis is down")

    def get(self, key):
        self._check()
        return self.data.get(key)

    def set(self, key, value, px=None):
        self._check()
        self.data[key] = value

    def delete(self, *keys):
        self._check()
        return sum(self.data.pop(k, None) is not None for k in keys)

    def scan_iter(self, match, count=None):
        self._check()
        return [k for k in list(self.data) if fnmatch.fnmatch(k, match.replace("[", "[[]"))]

    def close(self):
        pass


def test_redis_cache_is_shared_between_guards(mock, openai_client):
    shared = FakeRedis()
    parry.install().set_cache("redis", client=shared)
    chat(openai_client)
    parry.uninstall()
    guard = parry.install()  # another worker, empty memory cache
    guard.set_cache("redis", client=shared)
    chat(openai_client)
    assert mock.count() == 1 and guard.stats.cache_hits == 1
    guard.clear_cache()
    assert shared.data == {}


def test_redis_cache_outage_is_a_miss_not_an_error(mock, openai_client, caplog):
    shared = FakeRedis()
    shared.down = True
    guard = parry.install()
    guard.set_cache("redis", client=shared)
    chat(openai_client)
    chat(openai_client)  # still served from memory
    assert mock.count() == 1
    assert any("Redis cache unavailable" in r.getMessage() for r in caplog.records)


def test_pii_stays_out_of_redis(mock, openai_client):
    shared = FakeRedis()
    guard = parry.install()
    guard.set_cache("redis", client=shared)
    guard.set_redaction()
    chat(openai_client, content="mail me at alice@example.com")
    assert shared.data == {} and guard.stats.pii_redacted == 1


def test_redis_cache_roundtrip_values():
    cache = RedisCache(FakeRedis())
    cache.put("k", "line one\nline two", 12, 0.25, ttl=60)
    assert cache.get("k") == ("line one\nline two", 12, 0.25)
    assert cache.get("missing") is None


def test_state_errors_become_state_unavailable():
    class Broken:
        def register_script(self, src):
            def run(keys, args):
                raise ConnectionError("no route to redis")

            return run

    state = RedisState(Broken())
    with pytest.raises(StateUnavailable):
        state.admit(["t"], 0.0)


# --- budget and rate-limit state (real Redis) ---------------------------------------

REDIS_URL = os.environ.get("REDIS_URL")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="set REDIS_URL to run against Redis")


@pytest.fixture
def redis_state():
    redis = pytest.importorskip("redis")
    client = redis.Redis.from_url(REDIS_URL)
    prefix = f"{{parry-test-{uuid.uuid4().hex[:8]}}}:"
    yield lambda: RedisState(redis.Redis.from_url(REDIS_URL), prefix=prefix)
    for key in client.scan_iter(match=prefix.replace("{", "[{]") + "*"):
        client.delete(key)


@needs_redis
def test_redis_handles_share_one_budget(redis_state):
    a, b = redis_state(), redis_state()
    a.configure("t", 1.0, None)
    adm = a.admit(["t"], 0.0, hold=0.4)
    assert adm.rejection is None and adm.hold_id
    assert b.available("t") == pytest.approx(0.6)
    b.settle({"t": 0.3})
    a.settle({"t": 0.1}, release=adm.hold_id)
    limit, spent, held = b.status("t")
    assert (limit, held) == (1.0, 0.0) and spent == pytest.approx(0.4)


@needs_redis
def test_redis_admission_rules_match_the_book(redis_state):
    st = redis_state()
    st.configure("t", 1.0, None)
    assert st.admit(["t"], 0.0, unpriced=True).rejection.kind == "unpriced"
    assert st.admit(["t"], 1.5).rejection.kind == "estimate"
    st.settle({"t": 1.0})
    assert st.admit(["t"], 0.0).rejection.kind == "exhausted"
    assert st.admit(["nobody"], 9.9).rejection is None
    st.reset()
    assert st.available("t") == pytest.approx(1.0)


@needs_redis
def test_redis_check_counts_own_hold_as_headroom(redis_state):
    st = redis_state()
    st.configure("t", 1.0, None)
    adm = st.admit(["t"], 0.0, hold=0.6)
    assert st.check(["t"], 0.9, adm.hold_id) is None  # 0.6 of it is ours
    assert st.check(["t"], 1.1, adm.hold_id).kind == "estimate"
    st.resize(adm.hold_id, 0.8)
    assert st.held("t") == pytest.approx(0.8)


@needs_redis
def test_redis_rate_limit_is_one_bucket(redis_state):
    a, b = redis_state(), redis_state()
    assert a.acquire("openai:gpt-4o", 2, None, None, 0) == 0.0
    assert b.acquire("openai:gpt-4o", 2, None, None, 0) == 0.0
    assert a.acquire("openai:gpt-4o", 2, None, None, 0) == pytest.approx(30.0, abs=0.5)


@needs_redis
def test_guards_share_a_budget_through_redis(redis_state, openai_client):
    from parry import BudgetExceeded

    guard = parry.install(cache=False, state=redis_state(), max_cost_usd=0.005)
    guard.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1000.0)
    chat(openai_client)
    other = parry.Parry(cache=False, state=redis_state(), max_cost_usd=0.005)
    other.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1000.0)
    other.wrap(openai_client)
    with pytest.raises(BudgetExceeded):
        chat(openai_client, content="again")


@needs_redis
def test_redis_expired_hold_is_not_counted(redis_state):
    import time

    st = redis_state()
    st.hold_ttl = 1.0
    st.configure("t", 1.0, None)
    st.admit(["t"], 0.0, hold=0.9)  # a worker that crashes, never settling
    assert st.available("t") == pytest.approx(0.1)
    time.sleep(1.3)
    assert st.available("t") == pytest.approx(1.0)


@needs_redis
def test_redis_configure_keeps_spend_and_remove_drops_it(redis_state):
    st = redis_state()
    st.configure("t", 1.0, 86400.0)
    st.settle({"t": 0.7})
    redis_state().configure("t", 2.0, 86400.0)  # a restarting worker
    assert st.status("t") == (2.0, pytest.approx(0.7), 0.0)
    assert st.remove("t") and st.status("t") is None
    assert not st.remove("t")


@needs_redis
def test_redis_token_bucket_refusal_burns_no_request_slot(redis_state):
    st = redis_state()
    # 2 requests/min (burst 2) and 100 tokens/min on one key.
    assert st.acquire("k", 2, 100, None, 100) == 0.0  # 1st request slot, every token
    assert st.acquire("k", 2, 100, None, 50) > 0  # tokens empty: refused
    # The refusal must not have taken the 2nd request slot...
    assert st.acquire("k", 2, None, None, 0) == 0.0
    # ...and now both are used.
    assert st.acquire("k", 2, None, None, 0) > 0


@needs_redis
def test_redis_concurrent_calls_cannot_overshoot(redis_state, mock, openai_client):
    from concurrent.futures import ThreadPoolExecutor

    from parry import BudgetExceeded

    guard = parry.install(cache=False, state=redis_state(), max_cost_usd=0.02)
    guard.set_pricing("gpt-4o", input_per_million=0.0, output_per_million=1000.0)
    mock.state.delay = 0.3

    def one(i):
        try:
            chat(openai_client, content=f"q{i}", max_tokens=5)
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(10) as pool:
        results = list(pool.map(one, range(10)))
    assert results.count(True) == 4
    assert mock.count("/chat/completions") == 4


@needs_redis
def test_redis_processes_cannot_overshoot(redis_state, tmp_path, mock):
    import json
    import subprocess
    import sys
    from pathlib import Path

    from test_shared_state import _WORKER

    state = redis_state()
    script = tmp_path / "worker.py"
    # Same worker as the SQLite test, pointed at Redis under this test's prefix.
    script.write_text(
        _WORKER.replace(
            "guard = parry.install(cache=False, state=state,",
            "import redis\n"
            "state = parry.RedisState(redis.Redis.from_url(state), prefix=sys.argv[3])\n"
            "guard = parry.install(cache=False, state=state,",
        )
    )
    mock.state.delay = 0.3
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent)}
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), mock.url, REDIS_URL, state.prefix],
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


@needs_redis
def test_redis_protocol_key_uses_the_prefix(redis_state):
    st = redis_state()
    st.configure("a", 1.0, None)
    assert st._r.get(f"{st.prefix}protocol") in (b"1", "1")
    assert st.protocol() == 1


@needs_redis
def test_redis_refuses_a_newer_protocol(redis_state):
    st = redis_state()
    st._r.set(f"{st.prefix}protocol", "2")
    with pytest.raises(StateUnavailable, match="speaks protocol 2"):
        st.configure("a", 1.0, None)


@needs_redis
def test_redis_heartbeat_lists_this_worker(redis_state):
    st = redis_state()
    st.configure("a", 1.0, None)
    st.admit(["a"], 0.1, hold=0.1)
    (entry,) = st.workers().values()
    assert entry["parry"] == parry.__version__ and entry["protocol"] == 1
