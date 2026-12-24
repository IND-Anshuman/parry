from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

import parry
from parry import Parry

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "scripts" / "testdata" / "litellm_sample.json"
WORKFLOW = ROOT / ".github" / "workflows" / "sync-pricing.yml"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("PARRY_PRICING", raising=False)
    monkeypatch.delenv("PARRY_DISABLE", raising=False)
    # The refresher warns once per process; each test starts with a fresh slate.
    monkeypatch.setattr(parry._pricing, "_fetch_warned", False)


@pytest.fixture
def guards():
    made: list[Parry] = []
    yield made
    for guard in made:
        guard.close()


def _no_fetch(url, timeout=30.0):
    raise AssertionError("the network must not be touched")


def _parry_file(tmp_path: Path, models: dict) -> Path:
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"parry_pricing": 1, "models": models}), encoding="utf-8")
    return path


# --- pricing_refresh -------------------------------------------------------


def test_refresh_is_off_by_default(monkeypatch):
    monkeypatch.setattr(parry._pricing, "_fetch", _no_fetch)
    guard = Parry()
    assert guard._refresher is None
    guard.close()


def test_refresh_loads_fresh_cache_without_fetching(monkeypatch, tmp_path, guards):
    monkeypatch.setattr(parry._pricing, "_fetch", _no_fetch)
    cache = tmp_path / "p.json"
    cache.write_bytes(SAMPLE.read_bytes())

    guard = Parry(pricing_refresh="daily", pricing_cache=cache)
    guards.append(guard)
    assert guard._refresher.loaded.wait(5)

    assert guard._cost.limits("gpt-4o-x") is not None  # a refreshed row


def test_refresh_fetches_when_cache_stale_and_writes_atomically(monkeypatch, tmp_path, guards):
    body = SAMPLE.read_bytes()
    calls: list[str] = []

    def fetch(url, timeout=30.0):
        calls.append(url)
        return body

    monkeypatch.setattr(parry._pricing, "_fetch", fetch)
    cache = tmp_path / "sub" / "p.json"
    cache.parent.mkdir()
    cache.write_text("{}", encoding="utf-8")
    old = time.time() - 3 * 86400
    os.utime(cache, (old, old))

    guard = Parry(pricing_refresh="daily", pricing_cache=cache)
    guards.append(guard)
    assert guard._refresher.loaded.wait(5)

    assert len(calls) == 1
    assert cache.read_bytes() == body
    assert not list(cache.parent.glob("*.tmp"))
    assert guard._cost.limits("gpt-4o-x") is not None


def test_refresh_failure_keeps_compiled_table(monkeypatch, tmp_path, caplog, guards):
    def fetch(url, timeout=30.0):
        raise OSError("network down")

    monkeypatch.setattr(parry._pricing, "_fetch", fetch)
    with caplog.at_level("WARNING", logger="parry"):
        guard = Parry(pricing_refresh="daily", pricing_cache=tmp_path / "p.json")
        guards.append(guard)
        assert guard._refresher.loaded.wait(5)

    assert any(
        r.levelname == "WARNING" and "pricing refresh" in r.getMessage() for r in caplog.records
    )
    assert guard._cost.price("gpt-4o") == (2.5, 10.0)


def test_refresh_never_fetches_when_parry_disable_is_set(monkeypatch, tmp_path, guards):
    monkeypatch.setenv("PARRY_DISABLE", "1")
    monkeypatch.setattr(parry._pricing, "_fetch", _no_fetch)
    guard = Parry(pricing_refresh="daily", pricing_cache=tmp_path / "p.json")
    guards.append(guard)
    assert guard._refresher.loaded.wait(5)
    assert not (tmp_path / "p.json").exists()
    assert guard._cost.price("gpt-4o") == (2.5, 10.0)


def test_invalid_pricing_refresh_value_rejected():
    with pytest.raises(ValueError):
        Parry(pricing_refresh="hourly")


# --- load_pricing ----------------------------------------------------------


def test_load_pricing_litellm_format():
    guard = Parry()
    assert guard.load_pricing(SAMPLE) == 3


def test_load_pricing_parry_format(tmp_path):
    path = _parry_file(
        tmp_path,
        {
            "my-ft": {
                "input_per_million": 3.0,
                "output_per_million": 12.0,
                "max_output_tokens": 8192,
                "context_window": 128000,
            }
        },
    )
    guard = Parry()
    assert guard.load_pricing(path) == 1
    assert guard._cost.price("my-ft") == (3.0, 12.0)
    assert guard._cost.limits("my-ft") == (8192, 128000)


def test_load_pricing_beats_hand_row(tmp_path):
    path = _parry_file(tmp_path, {"gpt-4o": {"input_per_million": 1.0, "output_per_million": 2.0}})
    guard = Parry()
    assert guard._cost.price("gpt-4o") == (2.5, 10.0)
    guard.load_pricing(path)
    assert guard._cost.price("gpt-4o") == (1.0, 2.0)


def test_load_pricing_missing_file_raises(tmp_path):
    with pytest.raises(ValueError):
        Parry().load_pricing(tmp_path / "nope.json")


def test_load_pricing_invalid_file_raises(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        Parry().load_pricing(bad_json)

    not_an_object = tmp_path / "list.json"
    not_an_object.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError):
        Parry().load_pricing(not_an_object)

    no_output = _parry_file(tmp_path, {"m": {"input_per_million": 1.0}})
    with pytest.raises(ValueError):
        Parry().load_pricing(no_output)

    negative = _parry_file(tmp_path, {"m": {"input_per_million": -1.0, "output_per_million": 1.0}})
    with pytest.raises(ValueError):
        Parry().load_pricing(negative)


def test_parry_format_tiers_reach_the_ledger(tmp_path):
    path = _parry_file(
        tmp_path,
        {
            "tiered": {
                "input_per_million": 1.0,
                "output_per_million": 2.0,
                "cached_input_per_million": 0.25,
                "batch_multiplier": 0.5,
                "long_context_threshold": 200000,
                "long_input_per_million": 2.0,
                "long_output_per_million": 4.0,
            }
        },
    )
    guard = Parry()
    guard.load_pricing(path)
    rates = guard._cost.tier_rates("tiered")
    assert rates["cached_input_per_million"] == pytest.approx(0.25)
    assert rates["batch_multiplier"] == pytest.approx(0.5)


def test_env_parry_pricing_loaded_at_construction(monkeypatch, tmp_path):
    path = _parry_file(
        tmp_path, {"env-model": {"input_per_million": 4.0, "output_per_million": 8.0}}
    )
    monkeypatch.setenv("PARRY_PRICING", str(path))
    assert Parry()._cost.price("env-model") == (4.0, 8.0)


def test_env_parry_pricing_bad_file_warns(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("PARRY_PRICING", str(tmp_path / "missing.json"))
    with caplog.at_level("WARNING", logger="parry"):
        guard = Parry()
    assert any("PARRY_PRICING" in r.getMessage() for r in caplog.records)
    assert guard._cost.price("gpt-4o") == (2.5, 10.0)


# --- set_pricing -----------------------------------------------------------


def test_set_pricing_accepts_limits():
    guard = Parry()
    result = guard.set_pricing("my-ft", 3.0, 12.0, max_output_tokens=100, context_window=1000)
    assert result is guard
    assert guard._cost.price("my-ft") == (3.0, 12.0)
    assert guard._cost.limits("my-ft-2024") == (100, 1000)


def test_set_pricing_without_limits_keeps_old_behaviour():
    guard = Parry()
    guard.set_pricing("my-ft", 3.0, 12.0)
    assert guard._cost.price("my-ft") == (3.0, 12.0)
    assert guard._cost.limits("my-ft") is None


@pytest.mark.parametrize("bad", [0, -5, 1.5, True])
def test_set_pricing_rejects_bad_limits(bad):
    with pytest.raises(ValueError):
        Parry().set_pricing("my-ft", 1.0, 2.0, max_output_tokens=bad)


# --- the sync workflow -----------------------------------------------------


def test_sync_workflow_is_weekly_and_checks():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "schedule:" in text
    assert "cron:" in text
    assert "sync_pricing.py --check" in text
    assert "gh pr create" in text
    assert "Sync pricing from LiteLLM" in text
    assert "workflow_dispatch" in text


def test_sync_workflow_uses_only_pinned_actions():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    pinned = {
        line.split("uses:")[1].split("#")[0].strip() for line in ci.splitlines() if "uses:" in line
    }
    for line in WORKFLOW.read_text(encoding="utf-8").splitlines():
        if "uses:" in line:
            assert line.split("uses:")[1].split("#")[0].strip() in pinned
