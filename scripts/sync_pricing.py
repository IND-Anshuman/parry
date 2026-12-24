#!/usr/bin/env python3
"""Sync parry's pricing table from LiteLLM's model-price database.

LiteLLM publishes ``model_prices_and_context_window.json`` (thousands of models,
with cache/batch tiers and per-model provenance). This tool maps those entries
into parry's pricing schema and writes the Rust source at
``src/pricing_generated.rs``. Hand-curated rows in ``src/cost.rs`` win on an
equal-length prefix, so a sync only ever *adds* breadth — it never overwrites a
model parry prices more accurately.

Fail closed: a model is skipped unless it has a finite, non-negative input *and*
output price (an embedding needs only the input price). A half-priced model
would silently undercharge, so we refuse it (the rule LiteLLM-derived guards
like floe-guard adopt). The mapping itself lives in ``python/parry/_pricing.py``
so the package can reuse it for runtime refreshes; the rows also carry each
model's max-output and context-window limits.

    python scripts/sync_pricing.py                 # fetch the live LiteLLM table
    python scripts/sync_pricing.py --file x.json   # map a local snapshot
    python scripts/sync_pricing.py --check         # CI: fail if the file is stale
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _load_mapping() -> Any:
    """Load ``python/parry/_pricing.py`` by path. Importing ``parry`` would need
    the built extension; the mapping is stdlib-only, so this tool does not."""
    path = ROOT / "python" / "parry" / "_pricing.py"
    spec = importlib.util.spec_from_file_location("parry_pricing_map", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the pricing mapping from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_mapping = _load_mapping()

# The mapping lives in the package so the runtime refresh shares it. These
# names are re-exported under the names this script has always had.
LITELLM_URL = _mapping.LITELLM_URL
TEXT_MODES = _mapping.MODES
canonical_name = _mapping.canonical_name
map_entry = _mapping.map_entry
build_rows = _mapping.build_rows
_num = _mapping._num
_per_million = _mapping._per_million

DEFAULT_OUT = ROOT / "src" / "pricing_generated.rs"


def _rust_f64(x: float) -> str:
    r = repr(float(x))
    # Rust needs a decimal point or exponent; repr() of a float always has one.
    return r


def _rust_opt_f64(x: float | None) -> str:
    return "None" if x is None else f"Some({_rust_f64(x)})"


def _rust_opt_u64(x: int | None) -> str:
    return "None" if x is None else f"Some({x})"


def render_row(row: dict[str, Any]) -> str:
    return (
        f"    crate::cost::ModelPricing {{ provider: {json.dumps(row['provider'])}, "
        f"model: {json.dumps(row['model'])}, pricing: crate::cost::Pricing::full("
        f"{_rust_f64(row['input'])}, {_rust_f64(row['output'])}, "
        f"{_rust_opt_u64(row['long_threshold'])}, {_rust_f64(row['long_input'])}, "
        f"{_rust_f64(row['long_output'])}, {_rust_opt_f64(row['cached_input'])}, "
        f"{_rust_opt_f64(row['cache_write_5m'])}, {_rust_opt_f64(row['cache_write_1h'])}, "
        f"{_rust_opt_f64(row['batch'])}, {_rust_opt_f64(row['fast'])}), "
        f"max_output: {_rust_opt_u64(row.get('max_output'))}, "
        f"context_window: {_rust_opt_u64(row.get('context_window'))} }},"
    )


def render_block(rows: list[dict[str, Any]], source: str) -> str:
    body = "\n".join(render_row(r) for r in rows)
    note = f"    // {len(rows)} models synced from {source}"
    inner = f"{note}\n{body}" if body else note
    return f"    // SYNC:START\n{inner}\n    // SYNC:END"


def splice(existing: str, block: str) -> str:
    # Function replacement so model names with regex-special characters are
    # inserted literally.
    return re.sub(
        r" *// SYNC:START.*? *// SYNC:END",
        lambda _: block,
        existing,
        count=1,
        flags=re.DOTALL,
    )


def load(url: str | None, file: str | None) -> dict[str, Any]:
    if file:
        return json.loads(Path(file).read_text(encoding="utf-8"))
    with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310 (fixed https host)
        return json.loads(resp.read().decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--url", default=LITELLM_URL, help="LiteLLM JSON URL (default: canonical)")
    ap.add_argument("--file", help="map a local JSON snapshot instead of fetching")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="generated Rust file to write")
    ap.add_argument("--check", action="store_true", help="exit 1 if --out is stale (CI)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    try:
        data = load(args.url, args.file)
        rows = build_rows(data)
        block = render_block(rows, args.file or args.url)
        updated = splice(out.read_text(encoding="utf-8"), block)
    except Exception as exc:
        # Exit 2, so --check's exit 1 only ever means "stale" (the workflow relies on it).
        print(f"parry: could not build the pricing table ({exc!r})", file=sys.stderr)
        return 2

    if args.check:
        if out.read_text(encoding="utf-8") != updated:
            print(f"parry: {out} is out of sync; run scripts/sync_pricing.py", file=sys.stderr)
            return 1
        print(f"parry: {out} is up to date ({len(rows)} synced models)")
        return 0

    out.write_text(updated, encoding="utf-8")
    print(f"parry: wrote {len(rows)} synced models to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
