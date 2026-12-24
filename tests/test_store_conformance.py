"""Store protocol conformance: replay the JSON fixtures in tests/conformance/
against every state backend. The fixtures are language-neutral; see
tests/conformance/README.md for the format."""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from parry._backends import RedisState, SQLiteState
from parry._budget import BudgetBook, StrictTerms

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "conformance"
REDIS_URL = os.environ.get("REDIS_URL")
TOLERANCE = 1e-9

EXPECTED_CASES = [
    "admit_within_limit_holds",
    "admit_over_limit_rejects_estimate",
    "exhausted_scope_refuses_everything",
    "unpriced_rejected_only_where_limited",
    "holds_count_as_committed",
    "settle_charges_and_releases_atomically",
    "resize_grows_hold",
    "check_counts_own_hold_as_headroom",
    "chain_is_all_or_nothing",
    "missing_scopes_are_ignored",
    "reset_zeroes_spend_keeps_limits",
    "configure_updates_limit_keeps_spend",
    "unlimited_scope_only_tracks",
    "configure_meta_round_trips",
    "remove_drops_meta",
    "strict_scope_uses_worst_case",
    "strict_unbounded_is_refused",
    "strictest_mode_in_chain_applies",
]

#: (backend, fixture name) pairs known to disagree with the reference, with why.
KNOWN_DIFFERENCES: dict[tuple[str, str], str] = {}


def _load_fixtures() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(FIXTURES.glob("*.json"))]


CASES = _load_fixtures()


def _close(actual, expected) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    return abs(actual - expected) <= TOLERANCE


def _same_rejection(actual, expected, where: str) -> None:
    if expected is None:
        assert actual is None, f"{where}: unexpected rejection {actual}"
        return
    assert actual is not None, f"{where}: expected rejection {expected}, got none"
    assert actual.scope == expected["scope"], where
    assert actual.kind == expected["kind"], where
    assert _close(actual.committed, expected["committed"]), f"{where}: committed {actual.committed}"
    assert _close(actual.limit, expected["limit"]), f"{where}: limit {actual.limit}"


def replay(state, case: dict) -> None:
    holds: dict[str, str] = {}

    def hold_id(step: dict) -> str | None:
        name = step.get("hold")
        if name is None:
            return None
        assert name in holds, f"step {step!r} names unknown hold {name!r}"
        return holds[name]

    for i, step in enumerate(case["steps"]):
        where = f"{case['name']} step {i} ({step['op']})"
        op = step["op"]
        if op == "configure":
            extra = {k: step[k] for k in ("mode", "parent") if k in step}
            state.configure(step["scope"], step["limit"], step["period"], **extra)
        elif op == "meta":
            got = state.meta(step["scope"])
            want = step["expect"]
            if want is None:
                assert got is None, f"{where}: {got}"
            else:
                assert got is not None, f"{where}: scope missing"
                assert got.mode == want["mode"], f"{where}: mode {got.mode}"
                assert got.parent == want["parent"], f"{where}: parent {got.parent}"
        elif op == "remove":
            assert state.remove(step["scope"]) == step["expect"], where
        elif op == "admit":
            extra = {}
            if "strict" in step:
                terms = step["strict"]
                extra["strict"] = StrictTerms(need=terms["need"], hold=terms["hold"])
            adm = state.admit(
                step["scopes"],
                step["need"],
                hold=step.get("hold", 0.0),
                charge=step.get("charge", 0.0),
                unpriced=step.get("unpriced", False),
                exhausted_check=step.get("exhausted_check", True),
                **extra,
            )
            want = step["expect"]
            _same_rejection(adm.rejection, want["rejection"], where)
            assert (adm.hold_id is not None) == want["held"], f"{where}: held={adm.hold_id}"
            assert list(adm.scopes) == want["scopes"], f"{where}: scopes {adm.scopes}"
            if "strict" in want:
                assert adm.strict == want["strict"], f"{where}: strict={adm.strict}"
                if adm.rejection is not None:
                    assert adm.rejection.strict == want["strict"], f"{where}: rejection.strict"
            if "as" in step and adm.hold_id is not None:
                holds[step["as"]] = adm.hold_id
        elif op == "check":
            rej = state.check(step["scopes"], step["need"], hold_id(step))
            _same_rejection(rej, step["expect"]["rejection"], where)
        elif op == "resize":
            state.resize(hold_id(step), step["amount"])
        elif op == "settle":
            state.settle(step.get("charges", {}), hold_id(step))
        elif op == "release":
            state.release(hold_id(step))
        elif op == "reset":
            state.reset()
        elif op == "status":
            got = state.status(step["scope"])
            want = step["expect"]
            if want is None:
                assert got is None, f"{where}: {got}"
            else:
                assert got is not None, f"{where}: scope missing"
                assert all(_close(g, w) for g, w in zip(got, want, strict=True)), (
                    f"{where}: {got} != {want}"
                )
        else:
            raise AssertionError(f"{where}: unknown op")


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
            pytest.skip("set REDIS_URL to run the Redis conformance backend")
        state = RedisState.from_url(REDIS_URL, prefix=f"{{c{uuid4().hex}}}:")
        yield kind, state
        for key in state._r.scan_iter(match=state.prefix + "*"):
            state._r.delete(key)
        state.close()


def test_every_expected_fixture_exists():
    assert sorted(c["name"] for c in CASES) == sorted(EXPECTED_CASES)
    for path in FIXTURES.glob("*.json"):
        assert json.loads(path.read_text(encoding="utf-8"))["name"] == path.stem
        assert b"\r\n" not in path.read_bytes()


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_conformance(backend, case):
    kind, state = backend
    reason = KNOWN_DIFFERENCES.get((kind, case["name"]))
    if reason:
        pytest.xfail(reason)
    replay(state, case)


def test_protocol_doc_names_every_script_and_key():
    doc = (ROOT / "docs" / "store-protocol.md").read_text(encoding="utf-8")
    for name in (
        "admit",
        "check",
        "settle",
        "resize",
        "configure",
        "status",
        "reset",
        "acquire",
        "protocol",
        "meta",
    ):
        assert f"`{name}`" in doc
    for key in (
        "{p}b:<scope>",
        "{p}h:<scope>",
        "{p}x:<scope>",
        "{p}m:<scope>",
        "{p}scopes",
        "{p}protocol",
        "{p}workers",
        "{p}r:<key>",
    ):
        assert key in doc
