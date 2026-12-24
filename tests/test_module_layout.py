import importlib

import pytest

import parry
import parry._core as core

HOMES = {
    "_errors_classify": ["_is_rate_limit", "_QUOTA_CODES", "_error_codes", "_is_quota_exhausted"],
    "_keys": ["_DEFAULT_AUTH_HEADER", "_KEY_COOLDOWN_DEFAULT", "_Keyring", "auth_header_for"],
    "_holds": ["_Hold", "ToolReservation"],
    "_stats": ["_COUNTERS", "usd", "ParryStats", "CallEvent"],
    "_call": [
        "CachedRawResponse",
        "AsyncCachedRawResponse",
        "_Flight",
        "_Call",
        "_MeteredStreamManager",
    ],
    "_guard": ["Parry"],
}


@pytest.mark.parametrize("module,names", HOMES.items())
def test_core_shim_reexports_old_names(module, names):
    home = importlib.import_module(f"parry.{module}")
    for name in names:
        assert getattr(core, name) is getattr(home, name)


def test_public_classes_report_their_new_home():
    assert parry.Parry.__module__ == "parry._guard"
    assert parry.ToolReservation.__module__ == "parry._holds"
    assert parry.ParryStats.__module__ == "parry._stats"


@pytest.mark.parametrize("module", list(HOMES))
def test_new_modules_log_under_the_parry_logger(module):
    log = getattr(importlib.import_module(f"parry.{module}"), "log", None)
    assert log is None or log.name == "parry"


def test_no_module_is_over_1200_lines():
    from pathlib import Path

    pkg = Path(parry.__file__).parent
    sizes = {p.name: len(p.read_text(encoding="utf-8").splitlines()) for p in pkg.glob("_*.py")}
    assert max(sizes.values()) <= 1200, sizes
