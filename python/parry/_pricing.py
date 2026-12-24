"""Map LiteLLM's model-price database into parry's pricing rows.

This module uses the standard library only and imports nothing from parry at
module level. ``scripts/sync_pricing.py`` loads it by path, so the sync tool
runs without the built extension, and the package uses the same code to turn a
fetched table into rows for ``Cost.load_refreshed``. The second half of the
module is the runtime side: loading pricing files and refreshing the table.

A row is a dict with these keys: ``provider``, ``model``, ``input``,
``output`` (USD per million tokens), ``long_threshold``, ``long_input``,
``long_output``, ``cached_input``, ``cache_write_5m``, ``cache_write_1h``,
``batch`` and ``fast`` (a multiplier on the whole call), plus the model's
limits: ``max_output`` (LiteLLM ``max_output_tokens``) and ``context_window``
(LiteLLM ``max_input_tokens``). Unknown values are ``None``.

Fail closed: an entry is skipped unless it has a finite, non-negative input
price and output price. An embedding entry needs only the input price, and its
output price is ``0.0``. A half-priced model would silently undercharge, so it
is refused.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Literal

log = logging.getLogger("parry")

PRICING_ENV = "PARRY_PRICING"

LITELLM_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
)

# parry prices text generation and embeddings; it skips images, audio, rerank, etc.
MODES = {"chat", "completion", "responses", "embedding"}

_ABOVE_RE = re.compile(r"_above_(\d+)k_tokens$")
_PER_MILLION = 1_000_000.0


def _num(value: Any) -> float | None:
    """A finite, non-negative float, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) and f >= 0.0 else None


def _per_million(value: Any) -> float | None:
    n = _num(value)
    return None if n is None else n * _PER_MILLION


def _limit(value: Any) -> int | None:
    """A positive whole number of tokens, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or value != int(value)):
        return None
    n = int(value)
    return n if n > 0 else None


def canonical_name(key: str) -> str:
    """Drop a single leading ``provider/`` segment so names match parry's
    lookup (``gemini/gemini-3-pro`` -> ``gemini-3-pro``). Bedrock's
    ``anthropic.*`` form is left for parry's own canonicalisation."""
    return key.split("/", 1)[1] if "/" in key else key


def map_entry(key: str, entry: dict[str, Any]) -> dict[str, Any] | None:
    """One LiteLLM entry -> a parry pricing row, or None if unpriceable / off-scope."""
    if not isinstance(entry, dict) or key == "sample_spec":
        return None
    mode = entry.get("mode")
    if mode is not None and mode not in MODES:
        return None

    inp = _per_million(entry.get("input_cost_per_token"))
    # Embeddings have no output tokens, so their output price is always zero.
    out = 0.0 if mode == "embedding" else _per_million(entry.get("output_cost_per_token"))
    if inp is None or out is None:  # fail closed
        return None

    row: dict[str, Any] = {
        "provider": str(entry.get("litellm_provider") or "unknown"),
        "model": canonical_name(key),
        "input": inp,
        "output": out,
        "long_threshold": None,
        "long_input": inp,
        "long_output": out,
        "cached_input": _per_million(entry.get("cache_read_input_token_cost")),
        "cache_write_5m": _per_million(entry.get("cache_creation_input_token_cost")),
        "cache_write_1h": None,
        "batch": None,
        "fast": None,
        # LiteLLM's bare ``max_tokens`` is ambiguous (sometimes the context
        # window, sometimes the output cap), so it is ignored.
        "max_output": _limit(entry.get("max_output_tokens")),
        "context_window": _limit(entry.get("max_input_tokens")),
    }

    # Long-context tier: smallest "_above_Nk_tokens" override present.
    thresholds = sorted(
        int(m.group(1)) for k in entry if (m := _ABOVE_RE.search(k)) and k.startswith("input_cost")
    )
    if thresholds:
        n = thresholds[0]
        li = _per_million(entry.get(f"input_cost_per_token_above_{n}k_tokens"))
        lo = _per_million(entry.get(f"output_cost_per_token_above_{n}k_tokens"))
        if li is not None and lo is not None:
            row["long_threshold"] = n * 1000
            row["long_input"] = li
            row["long_output"] = lo

    # Batch tier -> a multiplier off the base input rate.
    batch_in = _num(entry.get("input_cost_per_token_batches"))
    base_in = _num(entry.get("input_cost_per_token"))
    if batch_in is not None and base_in:
        row["batch"] = round(batch_in / base_in, 6)

    return row


def build_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Map a whole LiteLLM table. Rows are deduplicated by canonical model name
    and sorted by ``(provider, model)``."""
    rows: dict[str, dict[str, Any]] = {}
    for key, entry in data.items():
        row = map_entry(key, entry)
        if row is not None:
            rows[row["model"]] = row
    return sorted(rows.values(), key=lambda r: (r["provider"], r["model"]))


# --- runtime loading -------------------------------------------------------
#
# Everything below is used by the package only. The sync script needs just the
# mapping above.

# Optional keys of the parry file format -> row keys. Prices are per million
# tokens, the same unit the rows use.
_PARRY_PRICE_KEYS = {
    "cached_input_per_million": "cached_input",
    "cache_write_5m_per_million": "cache_write_5m",
    "cache_write_1h_per_million": "cache_write_1h",
    "long_input_per_million": "long_input",
    "long_output_per_million": "long_output",
}


def _parry_number(model: str, key: str, value: Any) -> float:
    n = _num(value)
    if n is None:
        raise ValueError(f"pricing for {model!r}: {key} must be a finite, non-negative number")
    return n


def _parry_row(model: str, entry: Any) -> dict[str, Any]:
    """One entry of the parry file format -> a pricing row. Raises ValueError."""
    if not isinstance(model, str) or not model:
        raise ValueError("pricing: model names must be non-empty strings")
    if not isinstance(entry, dict):
        raise ValueError(f"pricing for {model!r}: expected an object")
    for key in ("input_per_million", "output_per_million"):
        if key not in entry:
            raise ValueError(f"pricing for {model!r}: {key} is required")
    inp = _parry_number(model, "input_per_million", entry["input_per_million"])
    out = _parry_number(model, "output_per_million", entry["output_per_million"])

    row: dict[str, Any] = {
        "provider": str(entry.get("provider") or "custom"),
        "model": model,
        "input": inp,
        "output": out,
        "long_threshold": None,
        "long_input": inp,
        "long_output": out,
        "cached_input": None,
        "cache_write_5m": None,
        "cache_write_1h": None,
        "batch": None,
        "fast": None,
        "max_output": None,
        "context_window": None,
    }
    for key, target in _PARRY_PRICE_KEYS.items():
        if entry.get(key) is not None:
            row[target] = _parry_number(model, key, entry[key])
    if entry.get("batch_multiplier") is not None:
        row["batch"] = _parry_number(model, "batch_multiplier", entry["batch_multiplier"])
    for key, target in (
        ("long_context_threshold", "long_threshold"),
        ("max_output_tokens", "max_output"),
        ("context_window", "context_window"),
    ):
        if entry.get(key) is not None:
            n = _limit(entry[key])
            if n is None:
                raise ValueError(f"pricing for {model!r}: {key} must be a positive whole number")
            row[target] = n
    if entry.get("provider"):
        # Only an explicit provider asks for that provider's standard cache
        # and batch ratios on tiers the file leaves unset.
        row["tier_provider"] = str(entry["provider"])
    return row


def parse_rows(data: Any) -> list[dict[str, Any]]:
    """Normalise a pricing document to rows.

    Two formats are accepted. A mapping with a ``"models"`` key is parry's own
    format (``{"parry_pricing": 1, "models": {name: {"input_per_million": ...,
    "output_per_million": ...}}}``). Any other mapping is read as LiteLLM's
    ``model_prices_and_context_window.json``. Raises ``ValueError`` on anything
    else, or on a malformed parry entry."""
    if not isinstance(data, dict):
        raise ValueError("pricing data must be a JSON object")
    if "models" in data:
        models = data["models"]
        if not isinstance(models, dict):
            raise ValueError("pricing: 'models' must be an object")
        return [_parry_row(name, entry) for name, entry in models.items()]
    return build_rows(data)


def apply_rows(cost: Any, rows: list[dict[str, Any]], *, tier: Literal["user", "refreshed"]) -> int:
    """Load ``rows`` into a ``Cost`` ledger and return how many were loaded.

    The ``"user"`` tier adds to the overrides (a row replaces the one for the
    same model and beats every table row). The ``"refreshed"`` tier replaces
    the whole refreshed table."""
    if tier == "refreshed":
        return int(cost.load_refreshed(rows))
    if tier != "user":
        raise ValueError("tier must be 'user' or 'refreshed'")
    for row in rows:
        cost.set_pricing_full(
            row["model"],
            row["input"],
            row["output"],
            long_context_threshold=row.get("long_threshold"),
            long_input_per_million=row.get("long_input"),
            long_output_per_million=row.get("long_output"),
            cached_input_per_million=row.get("cached_input"),
            cache_write_5m_per_million=row.get("cache_write_5m"),
            cache_write_1h_per_million=row.get("cache_write_1h"),
            batch_multiplier=row.get("batch"),
            fast_multiplier=row.get("fast"),
            provider=row.get("tier_provider"),
        )
        if row.get("max_output") is not None or row.get("context_window") is not None:
            cost.set_limits(row["model"], row.get("max_output"), row.get("context_window"))
    return len(rows)


def load_file(cost: Any, path: str | Path) -> int:
    """Read a pricing file into the user tier. Raises ``ValueError`` if the
    file is missing, unreadable or invalid."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read pricing file {str(path)!r}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"pricing file {str(path)!r} is not UTF-8 text") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"pricing file {str(path)!r} is not valid JSON: {exc}") from exc
    return apply_rows(cost, parse_rows(data), tier="user")


def default_cache_path() -> Path:
    """Where the refreshed LiteLLM table is cached: ``$XDG_CACHE_HOME``, else
    ``%LOCALAPPDATA%`` on Windows, else ``~/.cache``, then
    ``parry/litellm_prices.json``."""
    base = os.environ.get("XDG_CACHE_HOME")
    if not base and sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "parry" / "litellm_prices.json"


def _fetch(url: str, timeout: float = 30.0) -> bytes:
    """Download ``url``. Tests replace this; nothing else touches the network."""
    if not url.lower().startswith("https://"):
        raise ValueError("pricing URL must use https")
    request = urllib.request.Request(url, headers={"User-Agent": "parry-pricing-refresh"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return bytes(response.read())


_fetch_warned = False
_fetch_warned_lock = threading.Lock()


def _warn_once(message: str, *args: Any) -> None:
    """Log one refresh WARNING per process, then fall back to debug."""
    global _fetch_warned
    with _fetch_warned_lock:
        first = not _fetch_warned
        _fetch_warned = True
    (log.warning if first else log.debug)(message, *args)


def _kill_switch_set() -> bool:
    from . import _state  # imported late: this module must load without the package

    return bool(_state.disabled())


class PricingRefresher(threading.Thread):
    """Keeps the refreshed pricing tier current from LiteLLM's table.

    On start it loads the cache file at once if there is one. If the file is
    missing or older than ``interval`` seconds it fetches the table, writes the
    file atomically and loads it. Then it sleeps ``interval`` and checks again.
    A failure logs one warning per process and leaves the compiled table (and
    whatever was loaded last) in place. It never fetches while ``PARRY_DISABLE``
    is set.

    ``loaded`` is set once the first pass is over, whether or not it succeeded.
    """

    def __init__(self, cost: Any, cache_path: str | Path, *, interval: float = 86400.0) -> None:
        super().__init__(name="parry-pricing-refresh", daemon=True)
        if interval <= 0:
            raise ValueError("interval must be positive")
        self._cost = cost
        self._path = Path(cache_path)
        self._interval = float(interval)
        self._stop_event = threading.Event()
        self.loaded = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        first = True
        try:
            while not self._stop_event.is_set():
                try:
                    self._pass(first)
                except Exception as exc:  # a refresh must never take the app down
                    _warn_once("parry: pricing refresh failed, keeping current prices (%s)", exc)
                if first:
                    first = False
                    self.loaded.set()
                if self._stop_event.wait(self._interval):
                    break
        finally:
            self.loaded.set()

    def _pass(self, first: bool) -> None:
        age: float | None
        try:
            age = time.time() - self._path.stat().st_mtime
        except OSError:
            age = None
        if first and age is not None:
            try:
                self._load_cache()
            except Exception as exc:
                _warn_once("parry: pricing cache %s is unusable (%s)", self._path, exc)
                age = None  # fetch a replacement
        if age is not None and age <= self._interval:
            return
        if _kill_switch_set():
            return
        body = _fetch(LITELLM_URL)
        rows = parse_rows(json.loads(body))
        if not rows:
            raise ValueError("the fetched table has no priceable models")
        self._write(body)
        apply_rows(self._cost, rows, tier="refreshed")
        log.debug("parry: refreshed pricing for %d models", len(rows))

    def _load_cache(self) -> None:
        rows = parse_rows(json.loads(self._path.read_bytes()))
        apply_rows(self._cost, rows, tier="refreshed")

    def _write(self, body: bytes) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(f"{self._path.name}.{os.getpid()}.{self.ident}.tmp")
        try:
            tmp.write_bytes(body)
            os.replace(tmp, self._path)
        finally:
            tmp.unlink(missing_ok=True)
