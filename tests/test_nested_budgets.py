"""Nested budgets: static parents and runs, in process and across guards that
share a SQLite store. Outputs are priced at $0.001/token (input free), and every
call asks for 5 output tokens, so one call costs exactly $0.005."""

from __future__ import annotations

import threading
import time

import pytest
from conftest import chat

import parry
from parry import BudgetExceeded, _runs
from parry._budget import GLOBAL
from parry._runs import MAX_CHAIN_DEPTH, _ChainCache

OUT = "gpt-4o"
CALL = 0.005


def _price(guard: parry.Parry) -> parry.Parry:
    guard.set_pricing(OUT, 0.0, 1000.0, max_output_tokens=100)
    return guard


def _guard(**kwargs) -> parry.Parry:
    """An installed guard with no cache, so repeated calls all reach the mock."""
    return _price(parry.install(cache=False, **kwargs))


def _call(client):
    return chat(client, max_tokens=5)


@pytest.fixture
def shared(tmp_path):
    """Make guards that all share one SQLite state file."""
    guards: list[parry.Parry] = []

    def make(**kwargs) -> parry.Parry:
        guard = _price(parry.Parry(cache=False, state=tmp_path / "state.db", **kwargs))
        guards.append(guard)
        return guard

    yield make
    for guard in guards:
        guard.close()


def _client(mock, guard):
    """An OpenAI client bound to ``guard`` only."""
    openai = pytest.importorskip("openai")
    client = openai.OpenAI(base_url=f"{mock.url}/v1", api_key="test-key", max_retries=0)
    return parry.wrap(client, guard)


# --- static parents ---------------------------------------------------------


def test_scope_without_parent_unchanged(mock, openai_client):
    guard = _guard()
    guard.set_budget("a", 1.0)
    guard.set_budget("b", 1.0)
    assert guard._budget_scopes("a") == ["a", GLOBAL]
    assert guard._budget_scopes(None) == [GLOBAL]
    with guard.scope("a"), guard.scope("b"):  # the inner scope replaces the outer one
        assert guard._budget_scopes(guard._active_scope()) == ["b", GLOBAL]
        _call(openai_client)
    assert guard._state.spent("b") == pytest.approx(CALL)
    assert guard._state.spent("a") == 0.0


def test_parent_chain_charges_every_level(mock, openai_client):
    guard = _guard()
    guard.set_budget("org", 1.0)
    guard.set_budget("team", 0.5, parent="org")
    guard.set_budget("user", 0.1, parent="team")
    assert guard._budget_scopes("user") == ["user", "team", "org", GLOBAL]
    with guard.scope("user"):
        _call(openai_client)
    for name in ("user", "team", "org", GLOBAL):
        assert guard._state.spent(name) == pytest.approx(CALL), name
    assert guard._state.held("org") == 0.0


def test_parent_refuses_when_child_has_room(mock, openai_client):
    guard = _guard()
    guard.set_budget("org", 0.0075)  # two calls get in; the third finds it spent
    guard.set_budget("team", 1.0, parent="org")
    with guard.scope("team"):
        _call(openai_client)
        _call(openai_client)
        with pytest.raises(BudgetExceeded):
            _call(openai_client)
    assert mock.count("/chat/completions") == 2
    assert guard.budget_remaining("team") > 0.9  # the child never ran out


def test_parent_cycle_rejected():
    guard = parry.Parry()
    guard.set_budget("org", 1.0)
    guard.set_budget("a", 1.0, parent="org")
    with pytest.raises(ValueError, match=r"budget parent cycle: org -> a -> org"):
        guard.set_budget("org", 1.0, parent="a")
    with pytest.raises(ValueError):
        guard.set_budget("a", 1.0, parent="a")
    assert guard._state.meta("org").parent is None


def test_unknown_parent_rejected():
    guard = parry.Parry()
    with pytest.raises(ValueError, match="ghost"):
        guard.set_budget("t", 1.0, parent="ghost")
    assert not guard._state.has("t")  # nothing was written


def test_parent_depth_capped(mock, openai_client):
    """A chain longer than MAX_CHAIN_DEPTH is refused up front, never cut off silently."""
    guard = _guard()
    guard.set_budget("s0", 1.0)
    for i in range(1, MAX_CHAIN_DEPTH):
        guard.set_budget(f"s{i}", 1.0, parent=f"s{i - 1}")
    top = MAX_CHAIN_DEPTH - 1
    with pytest.raises(ValueError, match="too deep"):
        guard.set_budget(f"s{top + 1}", 1.0, parent=f"s{top}")
    assert not guard._state.has(f"s{top + 1}")
    chain = guard._chains.chain(guard._state, f"s{top}")
    assert chain == tuple(f"s{i}" for i in range(top, -1, -1))
    with guard.scope(f"s{top}"):
        _call(openai_client)
    assert guard._state.spent("s0") == pytest.approx(CALL)  # the top ancestor is charged


def test_linking_a_scope_with_descendants_counts_their_depth():
    """The depth check covers the scopes below the one being linked, not only above."""
    guard = _guard()
    guard.set_budget("a0", 1.0)
    for i in range(1, 5):  # a0 <- a1 <- a2 <- a3 <- a4: five levels
        guard.set_budget(f"a{i}", 1.0, parent=f"a{i - 1}")
    guard.set_budget("p0", 1.0)
    for i in range(1, 4):  # p0 <- p1 <- p2 <- p3: four levels
        guard.set_budget(f"p{i}", 1.0, parent=f"p{i - 1}")
    with pytest.raises(ValueError, match="too deep"):
        guard.set_budget("a0", 1.0, parent="p3")  # a4 would sit nine levels down
    assert guard._state.meta("a0").parent is None  # the link was not written
    guard.set_budget("a2", 1.0, parent="p2")  # p0..p2 above, a3 and a4 below: six levels


def test_run_under_a_full_chain_is_refused():
    guard = _guard()
    guard.set_budget("s0", 1.0)
    for i in range(1, MAX_CHAIN_DEPTH):
        guard.set_budget(f"s{i}", 1.0, parent=f"s{i - 1}")
    with guard.scope(f"s{MAX_CHAIN_DEPTH - 1}"), pytest.raises(ValueError, match="too deep"):
        guard.run(1.0)


def test_set_budget_keeps_or_clears_the_parent():
    guard = parry.Parry()
    guard.set_budget("org", 1.0)
    guard.set_budget("t", 1.0, parent="org")
    guard.set_budget("t", 2.0)  # no parent= keeps the link
    assert guard._state.meta("t").parent == "org"
    assert guard._state.limit("t") == 2.0
    guard.set_budget("t", 2.0, parent="")  # an empty parent removes it
    assert guard._state.meta("t").parent is None
    assert guard._budget_scopes("t") == ["t", GLOBAL]


def test_strict_parent_makes_the_chain_strict():
    guard = parry.Parry()
    guard.set_budget("org", 1.0, mode="strict")
    guard.set_budget("team", 1.0, parent="org")
    guard.set_budget("other", 1.0)
    chains = guard._chains
    assert chains.is_strict(guard._state, "team")
    assert not chains.is_strict(guard._state, "other")
    assert not chains.is_strict(guard._state, None)


def test_parent_link_visible_to_second_guard_on_shared_state(monkeypatch, mock, shared):
    monkeypatch.setattr(_runs, "META_TTL", 0)
    a, b = shared(), shared()
    a.set_budget("org", 1.0)
    a.set_budget("team", 1.0)
    client = _client(mock, b)
    with b.scope("team"):
        _call(client)
    assert a._state.spent("team") == pytest.approx(CALL)
    assert a._state.spent("org") == 0.0
    a.set_budget("team", 1.0, parent="org")  # linked by the other guard
    with b.scope("team"):
        _call(client)
    assert a._state.spent("team") == pytest.approx(2 * CALL)
    assert a._state.spent("org") == pytest.approx(CALL)


def test_chain_is_cached_on_shared_state_only(shared):
    for guard, cached in ((parry.Parry(), False), (shared(), True)):
        guard.set_budget("org", 1.0)
        guard.set_budget("t", 1.0, parent="org")
        reads: list[str] = []
        real = guard._state.meta

        def counting(scope, real=real, reads=reads):
            reads.append(scope)
            return real(scope)

        guard._state.meta = counting
        guard._chains.invalidate()
        assert guard._chains.chain(guard._state, "t") == ("t", "org")
        first = len(reads)
        assert guard._chains.chain(guard._state, "t") == ("t", "org")
        assert (len(reads) == first) is cached


def test_chain_cache_entries_expire(monkeypatch, shared):
    guard = shared()
    guard.set_budget("org", 1.0)
    guard.set_budget("t", 1.0, parent="org")
    cache = _ChainCache()
    assert cache.chain(guard._state, "t") == ("t", "org")
    guard._state.configure("t", 1.0, None, parent="")  # changed behind the cache's back
    assert cache.chain(guard._state, "t") == ("t", "org")  # still cached
    monkeypatch.setattr(_runs, "META_TTL", 0)
    assert cache.chain(guard._state, "t") == ("t",)


# --- runs -------------------------------------------------------------------


def test_run_is_a_ceiling_not_a_carve_out(mock, openai_client):
    guard = _guard()
    guard.set_budget("org", 0.009)
    with guard.scope("org"):
        first, second = guard.run(0.008), guard.run(0.008)
    assert first.parent == second.parent == "org"
    assert guard._state.available("org") == pytest.approx(0.009)  # nothing set aside
    with first:
        _call(openai_client)
    with second:
        _call(openai_client)  # fits: the parent has spent only $0.005
        with pytest.raises(BudgetExceeded):
            _call(openai_client)  # the parent is spent, though the run has room
    assert second.spent == pytest.approx(CALL)
    assert second.remaining == pytest.approx(0.008 - CALL)
    assert guard._state.spent("org") == pytest.approx(2 * CALL)


def test_run_parent_is_the_active_scope_only_if_it_has_a_budget():
    guard = parry.Parry()
    guard.set_budget("org", 1.0)
    with guard.scope("org"):
        assert guard.run(1.0).parent == "org"
    with guard.scope("no-budget"):
        assert guard.run(1.0).parent is None
    run = guard.run()  # a run with no limit still tracks spend
    assert run.budget is None and run.remaining is None
    assert run.scope == f"run:{run.id}"


def test_run_inside_run_nests(mock, openai_client):
    guard = _guard()
    with guard.run(0.05) as outer:
        with guard.run(0.01) as inner:
            assert inner.parent == outer.scope
            assert guard._active_scope() == inner.scope
            assert guard._chains.chain(guard._state, inner.scope) == (inner.scope, outer.scope)
            _call(openai_client)
        assert guard._active_scope() == outer.scope
    assert guard._active_scope() is None
    assert outer.parent is None
    assert inner.spent == outer.spent == pytest.approx(CALL)
    assert outer.remaining == pytest.approx(0.05 - CALL)


def test_run_id_join_from_second_guard(mock, shared):
    a, b = shared(), shared()
    run = a.run(0.05)
    joined = b.run(join=run.id)
    assert (joined.id, joined.scope, joined.budget) == (run.id, run.scope, 0.05)
    with run:
        _call(_client(mock, a))
    with joined:
        _call(_client(mock, b))
    assert run.spent == joined.spent == pytest.approx(2 * CALL)
    assert b.run(join=run.scope).id == run.id  # the scope name works too


def test_join_unknown_run_raises():
    with pytest.raises(ValueError, match="unknown or expired run"):
        parry.Parry().run(join="deadbeef")


def test_join_with_budget_rejected():
    guard = parry.Parry()
    run = guard.run(1.0)
    with pytest.raises(ValueError):
        guard.run(1.0, join=run.id)


def test_run_ttl_must_be_positive():
    with pytest.raises(ValueError):
        parry.Parry(run_ttl=0)
    with pytest.raises(ValueError):
        parry.Parry(run_ttl=-1)


def test_run_expires_after_ttl(monkeypatch, mock, openai_client):
    real, skew = time.monotonic, [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: real() + skew[0])
    guard = _guard()
    run = guard.run(1.0, ttl=10)
    skew[0] = 6.0
    with run:
        _call(openai_client)  # a call renews the run
    skew[0] = 12.0  # 6 s since the call
    assert guard._state.has(run.scope)
    skew[0] = 17.0  # 11 s since the call
    assert not guard._state.has(run.scope)
    assert run.spent == 0.0
    with pytest.raises(ValueError, match="expired"), run:
        pass
    with pytest.raises(ValueError, match="unknown or expired run"):
        guard.run(join=run.id)


def test_run_uses_the_guards_default_ttl():
    guard = parry.Parry(run_ttl=42.0)
    with pytest.raises(ValueError, match="ttl"):
        guard.run(1.0, ttl=0)  # an explicit 0 is an error, not "use the default"
    run = guard.run(1.0)
    assert guard._state.meta(run.scope).ttl == 42.0
    other = guard.run(1.0, ttl=7)
    assert guard._state.meta(other.scope).ttl == 7.0


async def test_async_run_context_manager(mock, async_openai_client):
    guard = _guard()
    async with guard.run(0.05) as run:
        assert guard._active_scope() == run.scope
        await async_openai_client.chat.completions.create(
            model=OUT, messages=[{"role": "user", "content": "hi"}], max_tokens=5
        )
    assert guard._active_scope() is None
    assert run.spent == pytest.approx(CALL)


# --- atomicity --------------------------------------------------------------


def test_chain_admit_is_atomic_under_concurrency(mock, openai_client):
    guard = _guard()
    guard.set_budget("org", 0.02, mode="strict")
    guard.set_budget("team", 1.0, parent="org")
    mock.state.delay = 0.05  # keep calls in flight so their holds overlap
    threads_n = 16
    gate = threading.Barrier(threads_n)
    served, refused, other = [], [], []

    def worker() -> None:
        gate.wait()
        try:
            with guard.scope("team"):
                _call(openai_client)
            served.append(1)
        except BudgetExceeded:
            refused.append(1)
        except Exception as exc:  # anything else is a bug
            other.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(threads_n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not other, other
    assert len(served) + len(refused) == threads_n
    assert 1 <= len(served) <= 4
    assert mock.count("/chat/completions") == len(served)
    assert mock.count("/chat/completions") * CALL <= 0.02 + 1e-9
    assert guard._state.spent("org") <= 0.02 + 1e-9
    assert guard._state.held("org") == 0.0
    assert guard._state.held("team") == 0.0
