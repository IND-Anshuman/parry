from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "benches" / "budget_bench.py"


def _load_bench():
    # The benchmark lives outside the package, so load it by path. Spawned worker
    # processes re-import it by name, so register it under the name they will use.
    if "budget_bench" in sys.modules:
        return sys.modules["budget_bench"]
    spec = importlib.util.spec_from_file_location("budget_bench", BENCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["budget_bench"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench()


def test_strict_never_overshoots_small_run(tmp_path):
    result = bench.run_parry(
        workers=8, calls=5, limit=0.05, mode="strict", latency=0.0, tmp=tmp_path
    )
    assert result.admitted >= 1
    assert result.admitted + result.refused == 40
    assert result.billed_usd <= result.limit_usd + 1e-9
    assert result.overshoot_usd == 0.0


def test_strict_prompt_error_stays_within_residual(tmp_path):
    result = bench.run_parry(
        workers=8,
        calls=5,
        limit=0.05,
        mode="strict",
        prompt_error=0.1,
        latency=0.0,
        tmp=tmp_path,
    )
    # The only allowed excess is the prompt-count error: 10% of the prompt cost.
    assert result.overshoot_usd <= 0.1 * result.limit_usd


def test_reserve_overshoot_bounded_by_one_output_per_worker(tmp_path):
    result = bench.run_parry(
        workers=8, calls=5, limit=0.05, mode="reserve", latency=0.0, tmp=tmp_path
    )
    # Reserve mode may overshoot by one call's output per concurrent call.
    assert result.overshoot_usd <= 8 * bench.MAX_OUTPUT * bench.OUTPUT_PER_M / 1_000_000


def test_reserve_row_counts_every_attempt(tmp_path):
    result = bench.run_parry(
        workers=4, calls=3, limit=0.05, mode="reserve", latency=0.0, tmp=tmp_path
    )
    assert result.mode == "reserve"
    assert result.name == "parry reserve"
    assert result.admitted + result.refused == 12


def test_processes_mode_runs(tmp_path):
    result = bench.run_parry(
        workers=2,
        calls=2,
        limit=0.05,
        mode="strict",
        processes=True,
        latency=0.0,
        tmp=tmp_path,
    )
    assert result.admitted + result.refused == 4
    assert result.billed_usd <= result.limit_usd + 1e-9


def test_run_parry_rejects_bad_arguments(tmp_path):
    with pytest.raises(ValueError):
        bench.run_parry(workers=1, calls=1, limit=0.05, mode="loose", tmp=tmp_path)
    with pytest.raises(ValueError):
        bench.run_parry(workers=1, calls=1, limit=0.05, mode="strict", state="redis")


def test_provider_tally_respects_output_cap():
    provider = bench._Provider(seed=1, prompt_error=0.0, latency=0.0)
    body = {
        "model": bench.MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 50,
    }
    request = bench.httpx.Request("POST", "http://bench.local/v1/chat/completions", json=body)
    response = provider.handle(request)
    usage = response.json()["usage"]
    assert usage["completion_tokens"] <= 50
    assert provider.served == 1
    assert provider.prompt_tokens == usage["prompt_tokens"]
    assert provider.completion_tokens == usage["completion_tokens"]


def test_competitors_are_skipped_when_missing(monkeypatch):
    monkeypatch.delenv("LITELLM_PROXY_URL", raising=False)
    monkeypatch.setattr(bench.importlib.util, "find_spec", lambda name: None)
    results = bench.run_competitors(workers=2, calls=2, limit=0.05)
    assert all(isinstance(r, str) for r in results)
    assert all("skipped" in r for r in results)
    assert "LITELLM_PROXY_URL" in results[1]


def test_main_writes_json(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("LITELLM_PROXY_URL", raising=False)
    out = tmp_path / "bench.json"
    rc = bench.main(["--workers", "2", "--calls", "2", "--limit", "0.05", "--json", str(out)])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "| Setup |" in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [r["mode"] for r in data["results"]] == ["reserve", "strict", "strict"]
    assert all("overshoot_pct" in r for r in data["results"])
    assert len(data["skipped"]) == 2


def test_update_docs_needs_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers here\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        bench.update_readme("| table |", readme=readme)


def test_update_docs_replaces_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        f"before\n{bench.MARKER_START}\nold\n{bench.MARKER_END}\nafter\n",
        encoding="utf-8",
    )
    bench.update_readme("| new |", readme=readme)
    text = readme.read_text(encoding="utf-8")
    assert "| new |" in text
    assert "old" not in text
    assert text.startswith("before\n")
    assert text.rstrip().endswith("after")


def test_ci_bench_job_runs_budget_bench():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert (
        'python benches/budget_bench.py --workers 32 --calls 20 | tee -a "$GITHUB_STEP_SUMMARY"'
        in ci
    )
