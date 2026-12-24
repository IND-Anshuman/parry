"""Measure how far real spend overshoots a shared budget under concurrency.

Many workers send calls through the real OpenAI SDK at once. The SDK talks to
an in-memory mock provider (an ``httpx.MockTransport``), so no network is used.
The mock prices every request it serves, and that tally is the spend that is
measured. Parry's own ledger is not used for the numbers.

Rows:

- ``reserve``: the default reserve mode.
- ``strict``: strict mode, worst case per call.
- ``strict`` with a 10% prompt-count error: the provider counts 10% more prompt
  tokens than parry estimates. This is the one residual strict mode allows.

Competitors are measured only when installed. Otherwise the output names the
skip reason.

Run:  python benches/budget_bench.py [--workers 32] [--calls 20] [--limit 0.5]
          [--processes] [--redis redis://host:6379/0] [--json PATH] [--update-docs]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing
import os
import random
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

try:  # openai 3.x moved to httpx2; older releases use httpx
    import httpx2 as httpx
except ImportError:
    import httpx
import openai

from parry import BudgetExceeded, Parry, estimate_tokens
from parry._adapters import request_json

MODEL = "bench-model"
INPUT_PER_M = 1.0
OUTPUT_PER_M = 10.0
MAX_OUTPUT = 2000
CONTEXT = 128_000
MIN_COMPLETION = 100
PROMPT = "Summarise the following support ticket in one sentence. " * 20
OUTPUT_LIMIT_KEYS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
README = Path(__file__).resolve().parents[1] / "docs" / "budget-correctness.md"
MARKER_START = "<!-- BUDGET-BENCH:START -->"
MARKER_END = "<!-- BUDGET-BENCH:END -->"


@dataclass
class BenchResult:
    name: str
    mode: str
    workers: int
    calls: int
    admitted: int
    refused: int
    billed_usd: float
    limit_usd: float
    overshoot_usd: float
    overshoot_pct: float


class _Provider:
    """The provider side of the benchmark. It prices and tallies each request it serves."""

    def __init__(self, *, seed: int, prompt_error: float, latency: float) -> None:
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._prompt_error = prompt_error
        self._latency = latency
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.served = 0

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        time.sleep(self._latency)
        # Output caps are not prompt tokens, so they stay out of the count.
        sent = {k: v for k, v in body.items() if k not in OUTPUT_LIMIT_KEYS}
        counting = request.url.path.endswith("/input_tokens")
        if counting and "input" in sent:
            # Strict mode asks the provider to count the prompt. Count it as the
            # chat call that follows will be billed, and bill nothing for the count.
            sent["messages"] = sent.pop("input")
        prompt = math.ceil(estimate_tokens(request_json(sent), MODEL) * (1 + self._prompt_error))
        if counting:
            counted = {"object": "response.input_tokens", "input_tokens": prompt}
            return httpx.Response(200, json=counted)
        cap = next((body[k] for k in OUTPUT_LIMIT_KEYS if k in body), None)
        with self._lock:
            completion = self._rng.randint(MIN_COMPLETION, MAX_OUTPUT)
            if cap is not None:
                completion = min(completion, int(cap))
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.served += 1
        reply = {
            "id": "chatcmpl-bench",
            "object": "chat.completion",
            "created": 0,
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Done."},
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        }
        return httpx.Response(200, json=reply)


def _open_guard(spec: str | Path) -> Parry:
    guard = Parry(state=spec, cache=False, rate_limit=False, retry=False, coalesce=False)
    guard.set_pricing(
        MODEL,
        INPUT_PER_M,
        OUTPUT_PER_M,
        max_output_tokens=MAX_OUTPUT,
        context_window=CONTEXT,
    )
    return guard


def _drive(
    guard: Parry, scope: str, *, calls: int, seed: int, prompt_error: float, latency: float
) -> tuple[int, int, int, int]:
    """One worker: its own provider and SDK client, ``calls`` calls under ``scope``."""
    provider = _Provider(seed=seed, prompt_error=prompt_error, latency=latency)
    http = httpx.Client(transport=httpx.MockTransport(provider.handle))
    client = guard.wrap(
        openai.OpenAI(
            api_key="bench",
            base_url="http://bench.local/v1",
            max_retries=0,
            http_client=http,
        )
    )
    admitted = refused = 0
    with guard.scope(scope):
        for i in range(calls):
            try:
                client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": f"ticket {seed}-{i}. {PROMPT}"}],
                )
            except BudgetExceeded:
                refused += 1
            else:
                admitted += 1
    return admitted, refused, provider.prompt_tokens, provider.completion_tokens


@contextmanager
def _importable_by_workers() -> Iterator[None]:
    """Put this file's directory on ``sys.path`` while workers are spawned.

    A spawned process unpickles ``_process_job`` by module name before it runs
    any code of ours, and it takes its ``sys.path`` from the parent's at spawn
    time. A caller may have loaded this module by path, as the tests do."""
    here = str(Path(__file__).resolve().parent)
    added = here not in sys.path
    if added:
        sys.path.insert(0, here)
    try:
        yield
    finally:
        if added and here in sys.path:
            sys.path.remove(here)


def _process_job(job: dict[str, Any]) -> tuple[int, int, int, int]:
    """Entry point for a spawned worker process. It opens its own guard on the shared state."""
    guard = _open_guard(job["spec"])
    try:
        return _drive(
            guard,
            job["scope"],
            calls=job["calls"],
            seed=job["seed"],
            prompt_error=job["prompt_error"],
            latency=job["latency"],
        )
    finally:
        guard.close()


@contextmanager
def _state_dir(tmp: Path | None) -> Iterator[Path]:
    if tmp is not None:
        tmp.mkdir(parents=True, exist_ok=True)
        yield tmp
        return
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def run_parry(
    *,
    workers: int,
    calls: int,
    limit: float,
    mode: Literal["reserve", "strict"],
    state: Literal["sqlite", "redis"] = "sqlite",
    processes: bool = False,
    latency: float = 0.02,
    prompt_error: float = 0.0,
    seed: int = 1234,
    tmp: Path | None = None,
    redis_url: str | None = None,
) -> BenchResult:
    """Run ``workers`` x ``calls`` requests against one budget of ``limit`` USD."""
    if mode not in ("reserve", "strict"):
        raise ValueError(f"mode must be 'reserve' or 'strict', not {mode!r}")
    if state == "redis" and not redis_url:
        raise ValueError("state='redis' needs redis_url")
    if workers < 1 or calls < 1 or limit <= 0:
        raise ValueError("workers and calls must be at least 1, limit above 0")

    scope = f"bench-{uuid.uuid4().hex[:8]}"
    name = f"parry {mode}"
    if prompt_error:
        name += f", prompt error {prompt_error:.0%}"

    with _state_dir(tmp) as directory:
        spec: str | Path = redis_url if state == "redis" else directory / "budget.db"
        guard = _open_guard(spec)
        try:
            guard.set_budget(scope, limit, mode=mode)
            if processes:
                ctx = multiprocessing.get_context("spawn")
                jobs = [
                    {
                        "spec": spec,
                        "scope": scope,
                        "calls": calls,
                        "seed": seed + i,
                        "prompt_error": prompt_error,
                        "latency": latency,
                    }
                    for i in range(workers)
                ]
                with (
                    _importable_by_workers(),
                    ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool,
                ):
                    parts = list(pool.map(_process_job, jobs))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [
                        pool.submit(
                            _drive,
                            guard,
                            scope,
                            calls=calls,
                            seed=seed + i,
                            prompt_error=prompt_error,
                            latency=latency,
                        )
                        for i in range(workers)
                    ]
                    parts = [f.result() for f in futures]
            guard.remove_budget(scope)
        finally:
            guard.close()

    admitted = sum(p[0] for p in parts)
    refused = sum(p[1] for p in parts)
    prompt_total = sum(p[2] for p in parts)
    completion_total = sum(p[3] for p in parts)
    billed = (prompt_total * INPUT_PER_M + completion_total * OUTPUT_PER_M) / 1_000_000
    overshoot = max(0.0, billed - limit)
    return BenchResult(
        name=name,
        mode=mode,
        workers=workers,
        calls=calls,
        admitted=admitted,
        refused=refused,
        billed_usd=billed,
        limit_usd=limit,
        overshoot_usd=overshoot,
        overshoot_pct=overshoot / limit * 100,
    )


def _pydantic_ai_result() -> str:
    if importlib.util.find_spec("pydantic_ai") is None:
        return "skipped: pydantic-ai not installed"
    module = importlib.import_module("pydantic_ai")
    if not hasattr(module, "SpendLimits"):
        return "skipped: pydantic-ai has no SpendLimits"
    return "skipped: pydantic-ai runner is not implemented in this release"


def _litellm_result() -> str:
    if not os.environ.get("LITELLM_PROXY_URL"):
        return "skipped: set LITELLM_PROXY_URL to a local LiteLLM proxy"
    return "skipped: LiteLLM runner is not implemented in this release"


def run_competitors(*, workers: int, calls: int, limit: float) -> list[BenchResult | str]:
    """Measure installed competitors. Each one that is missing yields a skip message."""
    del workers, calls, limit  # reserved for runners that are not wired up yet
    return [_pydantic_ai_result(), _litellm_result()]


def render_table(results: list[BenchResult], notes: list[str]) -> str:
    lines = [
        "| Setup | Workers x calls | Admitted | Refused | Billed USD | Limit USD "
        "| Overshoot USD | Overshoot |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.workers} x {r.calls} | {r.admitted} | {r.refused} "
            f"| {r.billed_usd:.6f} | {r.limit_usd:.6f} | {r.overshoot_usd:.6f} "
            f"| {r.overshoot_pct:.2f}% |"
        )
    lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines)


def update_readme(table: str, readme: Path = README) -> None:
    text = readme.read_text(encoding="utf-8")
    start = text.find(MARKER_START)
    end = text.find(MARKER_END)
    if start == -1 or end == -1 or end < start:
        raise RuntimeError(f"{readme} needs {MARKER_START} and {MARKER_END} markers")
    head = text[: start + len(MARKER_START)]
    readme.write_text(f"{head}\n{table}\n{text[end:]}", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Budget overshoot under concurrency.")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--calls", type=int, default=20, help="calls per worker")
    ap.add_argument("--limit", type=float, default=0.5, help="budget in USD")
    ap.add_argument("--processes", action="store_true", help="spawn processes, not threads")
    ap.add_argument("--redis", metavar="URL", help="share the budget through Redis")
    ap.add_argument("--json", metavar="PATH", type=Path, help="also write results as JSON")
    ap.add_argument(
        "--update-docs",
        action="store_true",
        help="rewrite the table in docs/budget-correctness.md",
    )
    args = ap.parse_args(argv)

    common: dict[str, Any] = {
        "workers": args.workers,
        "calls": args.calls,
        "limit": args.limit,
        "processes": args.processes,
        "state": "redis" if args.redis else "sqlite",
        "redis_url": args.redis,
    }
    results = [
        run_parry(**common, mode="reserve"),
        run_parry(**common, mode="strict"),
        run_parry(**common, mode="strict", prompt_error=0.1),
    ]
    competitors = run_competitors(workers=args.workers, calls=args.calls, limit=args.limit)
    measured = [r for r in competitors if isinstance(r, BenchResult)]
    notes = [r for r in competitors if isinstance(r, str)]
    results.extend(measured)

    print(
        f"Model {MODEL} at ${INPUT_PER_M}/${OUTPUT_PER_M} per million tokens, "
        f"max output {MAX_OUTPUT}. Provider tally measures spend."
    )
    table = render_table(results, notes)
    print(table)

    if args.json:
        payload = {"results": [asdict(r) for r in results], "skipped": notes}
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.update_docs:
        update_readme(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
