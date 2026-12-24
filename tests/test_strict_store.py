"""Strict terms and admission windows in ``admit`` and ``settle``.

Parametrised over every backend: in-process, SQLite and (when ``REDIS_URL`` is
set) Redis. Window rolls are clock-driven, so the Redis case skips them: Redis
reads its own clock inside the script.
"""

from __future__ import annotations

import os
import time
from uuid import uuid4

import pytest

from parry import _backends, _budget
from parry._backends import RedisState, SQLiteState
from parry._budget import (
    Admission,
    BudgetBook,
    Rejection,
    StrictTerms,
    evaluate,
)

REDIS_URL = os.environ.get("REDIS_URL")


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
        state = RedisState.from_url(REDIS_URL, prefix=f"{{s{uuid4().hex}}}:")
        yield kind, state
        for key in state._r.scan_iter(match=state.prefix + "*"):
            state._r.delete(key)
        state.close()


@pytest.fixture
def clocked(backend, monkeypatch):
    """The backend plus a one-element list holding its (patched) clock."""
    kind, state = backend
    if kind == "redis":
        pytest.skip("Redis rolls windows on its own clock; a test cannot fake it")
    clock = [1000.0]
    if kind == "memory":
        monkeypatch.setattr(_budget.time, "monotonic", lambda: clock[0])
    else:
        monkeypatch.setattr(_backends.time, "time", lambda: clock[0])
    return state, clock


def test_evaluate_rule_order_with_unbounded():
    base = {"scope": "s", "limit": 1.0, "committed": 1.0, "need": 0.0}
    assert evaluate(**base, unpriced=True, unbounded=True).kind == "exhausted"
    base["committed"] = 0.0
    assert evaluate(**base, unpriced=True, unbounded=True).kind == "unpriced"
    assert evaluate(**base, unbounded=True).kind == "unbounded"
    assert evaluate(**base) is None
    assert evaluate("s", None, 5.0, 1.0, unbounded=True) is None  # no limit never refuses
    assert evaluate("s", 1.0, 0.5, 0.75).kind == "estimate"
    assert Rejection("s", "estimate", 0.0, 1.0).strict is False
    adm = Admission(None, None, ())
    assert adm.strict is False and adm.windows == ()


def test_reserve_scope_ignores_strict_terms(backend):
    _, state = backend
    state.configure("a", 1.0, None)  # reserve
    adm = state.admit(
        ["a"], 0.1, hold=0.1, strict=StrictTerms(need=2.0, hold=2.0)
    )  # would be refused as strict
    assert adm.rejection is None
    assert adm.strict is False
    assert state.status("a")[2] == pytest.approx(0.1)  # held at the v1 hold, not the strict one


def test_strict_scope_admits_on_worst_case(backend):
    _, state = backend
    state.configure("a", 1.0, None, mode="strict")
    adm = state.admit(["a"], 0.1, hold=0.1, strict=StrictTerms(need=2.0, hold=2.0))
    assert adm.rejection is not None
    assert adm.rejection.kind == "estimate"
    assert adm.rejection.strict is True
    assert adm.strict is True
    assert adm.hold_id is None
    assert state.status("a") == (1.0, 0.0, 0.0)
    ok = state.admit(["a"], 0.1, hold=0.1, strict=StrictTerms(need=0.5, hold=0.5))
    assert ok.rejection is None and ok.strict is True and ok.hold_id is not None


def test_strict_scope_without_terms_keeps_v1_behaviour(backend):
    _, state = backend
    state.configure("a", 1.0, None, mode="strict")
    adm = state.admit(["a"], 0.1, hold=0.1)  # no strict terms: the estimate rules
    assert adm.rejection is None and adm.strict is False
    assert state.status("a")[2] == pytest.approx(0.1)


def test_strict_unbounded_refused_kind_unbounded(backend):
    _, state = backend
    state.configure("a", 1.0, None, mode="strict")
    state.configure("r", 1.0, None)
    adm = state.admit(["a"], 0.1, strict=StrictTerms(need=None, hold=0.0))
    assert adm.rejection is not None
    assert adm.rejection.kind == "unbounded"
    assert adm.rejection.strict is True and adm.strict is True
    assert (adm.rejection.committed, adm.rejection.limit) == (0.0, 1.0)
    # A chain with no strict scope doesn't care that the output is unbounded.
    plain = state.admit(["r"], 0.1, strict=StrictTerms(need=None, hold=0.0))
    assert plain.rejection is None and plain.strict is False


def test_strict_unbounded_loses_to_exhausted_and_unpriced(backend):
    _, state = backend
    state.configure("a", 1.0, None, mode="strict")
    terms = StrictTerms(need=None, hold=0.0)
    assert state.admit(["a"], 0.0, unpriced=True, strict=terms).rejection.kind == "unpriced"
    state.settle({"a": 1.0})
    assert state.admit(["a"], 0.0, strict=terms).rejection.kind == "exhausted"


def test_strictest_mode_in_chain_applies(backend):
    _, state = backend
    state.configure("a", 1.0, None)  # reserve
    state.configure("b", None, None, mode="strict")  # strict, no limit
    terms = StrictTerms(need=2.0, hold=2.0)
    adm = state.admit(["a", "b"], 0.1, hold=0.1, strict=terms)
    assert adm.rejection is not None
    assert adm.rejection.scope == "a"
    assert adm.rejection.kind == "estimate"
    assert adm.strict is True
    # Only the reserve scope: the strict terms are ignored.
    solo = state.admit(["a"], 0.1, strict=terms)
    assert solo.rejection is None and solo.strict is False


def test_strict_hold_amount_is_strict_hold(backend):
    _, state = backend
    state.configure("a", 5.0, None, mode="strict")
    state.configure("r", 5.0, None)
    strict = StrictTerms(need=0.5, hold=0.75)
    adm = state.admit(["r", "a"], 0.1, hold=0.1, strict=strict)
    assert adm.rejection is None and adm.hold_id is not None
    assert state.status("a")[2] == pytest.approx(strict.hold)
    assert state.status("r")[2] == pytest.approx(strict.hold)  # every scope is held
    state.settle({"a": 0.5, "r": 0.5}, adm.hold_id)
    assert state.status("a")[2] == pytest.approx(0.0)
    assert state.status("r")[2] == pytest.approx(0.0)


def test_strict_zero_hold_makes_no_hold(backend):
    _, state = backend
    state.configure("a", 5.0, None, mode="strict")
    adm = state.admit(["a"], 0.1, hold=0.1, strict=StrictTerms(need=0.5, hold=0.0))
    assert adm.rejection is None and adm.hold_id is None
    assert state.status("a")[2] == pytest.approx(0.0)


def test_admission_reports_window_starts(backend):
    _, state = backend
    state.configure("a", 1.0, 86400.0)
    state.configure("b", 1.0, None)
    adm = state.admit(["a", "missing", "b"], 0.1, hold=0.1)
    assert adm.scopes == ("a", "b")
    assert len(adm.windows) == len(adm.scopes)
    assert all(isinstance(w, float) for w in adm.windows)
    # The start is stable until the window rolls: the same value on a later admit.
    again = state.admit(["a", "b"], 0.1)
    assert again.windows == adm.windows


def test_settle_after_window_roll_skips_charge(clocked):
    state, clock = clocked
    state.configure("a", 1.0, 60.0)
    adm = state.admit(["a"], 0.5, hold=0.5)
    assert adm.windows and adm.hold_id is not None
    clock[0] += 61.0
    state.settle({"a": 0.5}, adm.hold_id, windows=dict(zip(adm.scopes, adm.windows, strict=True)))
    limit, spent, held = state.status("a")
    assert limit == 1.0
    assert spent == 0.0  # the charge belonged to the closed window
    assert held == 0.0  # but the hold is released


def test_settle_in_same_window_still_charges(clocked):
    state, clock = clocked
    state.configure("a", 1.0, 60.0)
    adm = state.admit(["a"], 0.5, hold=0.5)
    clock[0] += 5.0
    state.settle({"a": 0.25}, adm.hold_id, windows=dict(zip(adm.scopes, adm.windows, strict=True)))
    assert state.status("a") == (1.0, pytest.approx(0.25), pytest.approx(0.0))


def test_settle_windows_apply_per_scope(clocked):
    state, clock = clocked
    state.configure("a", 1.0, 60.0)
    state.configure("b", 1.0, 3600.0)  # still in its window after 61 s
    adm = state.admit(["a", "b"], 0.5, hold=0.5)
    clock[0] += 61.0
    state.settle(
        {"a": 0.5, "b": 0.5},
        adm.hold_id,
        windows=dict(zip(adm.scopes, adm.windows, strict=True)),
    )
    assert state.status("a")[1] == 0.0
    assert state.status("b")[1] == pytest.approx(0.5)


def test_settle_without_windows_keeps_v1_semantics(clocked):
    state, clock = clocked
    state.configure("a", 1.0, 60.0)
    adm = state.admit(["a"], 0.5, hold=0.5)
    clock[0] += 61.0
    state.settle({"a": 0.5}, adm.hold_id)  # no windows: bills the current window
    assert state.status("a") == (1.0, pytest.approx(0.5), pytest.approx(0.0))


def test_settle_windows_ignore_unknown_scopes(backend):
    _, state = backend
    state.configure("a", 1.0, None)
    state.settle({"a": 0.25}, windows={"other": 0.0})  # no entry for "a": it is charged
    assert state.status("a")[1] == pytest.approx(0.25)


# --- Redis only: the v1 script contract ----------------------------------------


def _redis_only(backend) -> RedisState:
    kind, state = backend
    if kind != "redis":
        pytest.skip("Redis only")
    return state


def test_v1_admit_args_still_work_on_new_script(backend):
    state = _redis_only(backend)
    state.configure("t", 1.0, None, mode="strict")  # a strict scope that a v1 worker can't see
    keys = state._triple("t")
    v1 = ["1", "0.25", "0.25", "0", "0", "1", "hold-v1", "900.0"]
    out = state._scripts["admit"](keys=keys, args=v1)
    assert len(out) == 2
    assert int(out[0]) == 0 and out[1] in (b"1", "1")
    assert state.status("t")[2] == pytest.approx(0.25)  # held at the v1 amount: no strict terms
    # A v1 rejection keeps its six elements.
    v1_big = ["1", "5.0", "0", "0", "0", "1", "", "900.0"]
    rej = state._scripts["admit"](keys=keys, args=v1_big)
    assert len(rej) == 6 and int(rej[0]) == 1


def test_v1_settle_args_still_work_on_new_script(backend):
    state = _redis_only(backend)
    state.configure("t", 1.0, None)
    adm = state.admit(["t"], 0.25, hold=0.25)
    keys = state._triple("t")
    state._scripts["settle"](keys=keys, args=["1", adm.hold_id, "0.25"])
    assert state.status("t") == (1.0, pytest.approx(0.25), pytest.approx(0.0))


def test_redis_admit_and_settle_renew_ttl(backend):
    state = _redis_only(backend)
    state.configure("run", 5.0, None, ttl=100.0)
    b = state._triple("run")[0]
    state._r.pexpire(b, 1000)
    adm = state.admit(["run"], 0.5, hold=0.5)
    assert state._r.pttl(b) > 50_000  # admit renewed the expiry of b
    state._r.pexpire(b, 1000)
    state.settle({"run": 0.5}, adm.hold_id)
    assert state._r.pttl(b) > 50_000  # so did settle
    assert state._r.pttl(f"{state.prefix}m:run") > 50_000


def test_settle_after_reset_in_the_same_window_skips_charge(backend):
    """A call admitted before ``reset`` is not billed to the window ``reset`` opens,
    even when the reset happens inside the window the call was admitted in."""
    _, state = backend
    state.configure("a", 1.0, 86400.0)
    adm = state.admit(["a"], 0.5, hold=0.5)
    time.sleep(0.02)
    state.reset()
    windows = dict(zip(adm.scopes, adm.windows, strict=True))
    state.settle({"a": 0.5}, adm.hold_id, windows=windows)
    assert state.status("a")[1] == 0.0
    after = state.admit(["a"], 0.1, hold=0.1)  # a call admitted after the reset is billed
    state.settle(
        {"a": 0.1}, after.hold_id, windows=dict(zip(after.scopes, after.windows, strict=True))
    )
    assert state.status("a")[1] == pytest.approx(0.1)


def test_resize_renews_a_ttl_scope(clocked):
    """A stream renewing its hold keeps the run it is billed to alive."""
    state, clock = clocked
    state.configure("run", 5.0, None, ttl=10.0)
    adm = state.admit(["run"], 0.5, hold=0.5)
    clock[0] += 8.0
    state.resize(adm.hold_id, 0.6)
    clock[0] += 8.0  # 16 s after the admit, 8 s after the resize
    assert state.has("run")
    clock[0] += 8.0  # 16 s after the resize
    assert not state.has("run")


def test_redis_resize_renews_ttl(backend):
    state = _redis_only(backend)
    state.configure("run", 5.0, None, ttl=100.0)
    adm = state.admit(["run"], 0.5, hold=0.5)
    b = state._triple("run")[0]
    state._r.pexpire(b, 1000)
    state.resize(adm.hold_id, 0.6)
    assert state._r.pttl(b) > 50_000
