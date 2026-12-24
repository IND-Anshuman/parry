# Phase 1: Foundations (release 1.1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship parry 1.1: split `_core.py` along its seams, test every supported provider against its real SDK, freeze the shared store as protocol v1 with a conformance suite, sign releases, and publish governance and compatibility policy. No budget, cache or retry behaviour changes.

**Architecture:** Pure moves and additions. `_core.py` becomes a re-export shim over six focused modules. The store gains two additive pieces (a protocol version record and a worker heartbeat) that 1.0 workers ignore. Real-SDK tests run against the existing in-process mock HTTP server, extended to speak each provider's wire format.

**Tech Stack:** Python 3.10–3.14, PyO3/maturin (Rust core untouched), pytest, Redis 7 (Lua), SQLite, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-12-budget-engine-direction-design.md` (§5.2 is this phase; §5.1 lists fixes already in the working tree that ship with 1.1).

**Scope:** This plan covers Phase 1 only. Phases 2–4 (releases 1.2–1.4), the 1.5 deprecations and 2.0 each get their own plan, written once the previous phase has landed, because each depends on the code this phase reshapes.

## Global Constraints

- **Never commit, branch or open a PR in this repository** (owner rule). Every task ends with a checkpoint, not a commit. Leave all changes in the working tree.
- `dependencies = []` in `pyproject.toml` stays empty. No new runtime dependencies; test-only packages go in CI install lines or the `dev` extra.
- Python 3.10–3.14, abi3 wheels via maturin, Rust toolchain `1.99.1`. No Rust changes in this phase.
- The public API is unchanged: `parry.__all__` and every name importable from `parry` stay identical.
- Every new module logs through `logging.getLogger("parry")`, never `__name__`, so existing `caplog` assertions and users' logging config keep working.
- GitHub Actions are pinned by full commit SHA with a `# vX.Y.Z` comment, as in the existing workflows. Look up the SHA with `gh api repos/<owner>/<action>/commits/<tag> --jq .sha`; never invent one.
- Done means: `python -m pytest -q` green, `uvx ruff check python tests benches examples` clean, `uvx ruff format --check python tests benches examples` clean.
- Docs follow the existing voice in `docs/`: plain sentences, short paragraphs, no marketing words.

## Review Focus

1. **Code that reaches into `parry._core`.** Users and tests import private names from it (`tests/test_keys.py` imports `_Keyring`) and monkeypatch attributes on it (`tests/test_cache.py:153` patches `decode_response`). Imports must keep working through the shim; a monkeypatch on the shim silently does nothing, so in-repo patches must target the module that uses the name. Pinned by `test_core_shim_reexports_old_names` (Task 1).
2. **A Redis shared with a non-default prefix or on Redis Cluster.** The protocol and heartbeat keys must carry the same `prefix` (and so the same `{…}` hash tag) as the budget keys. Pinned by `test_redis_protocol_key_uses_the_prefix` (Task 3).
3. **A store written by a newer parry**, or one holding garbage in the protocol slot. Expected: a clear `StateUnavailable` naming both versions, not silent misbehaviour. Pinned by `test_sqlite_refuses_a_newer_protocol` and `test_redis_refuses_a_newer_protocol` (Task 3).
4. **A SQLite state file created by parry 1.0.** Opening it with 1.1 must upgrade it in place without touching budgets or holds. Pinned by `test_sqlite_upgrades_a_1_0_file_in_place` (Task 3).
5. **A heartbeat write that fails** (Redis blip, locked SQLite file). Heartbeats are advisory; a failure must never fail or slow a guarded call. Pinned by `test_heartbeat_failure_never_raises` (Task 3).

---

### Task 1: Split `_core.py` into focused modules

**Files:**
- Create: `python/parry/_errors_classify.py`, `python/parry/_keys.py`, `python/parry/_holds.py`, `python/parry/_stats.py`, `python/parry/_call.py`, `python/parry/_guard.py`
- Modify: `python/parry/_core.py` (becomes a shim), `python/parry/__init__.py`, `python/parry/_doctor.py`, `python/parry/_state.py`, `tests/test_cache.py`, `tests/test_keys.py`, `docs/architecture.md`
- Test: `tests/test_module_layout.py`

**Interfaces:**
- Produces (where each name lives after the move; contents move verbatim, only imports change):
  - `_errors_classify.py`: `_is_rate_limit`, `_QUOTA_CODES`, `_error_codes`, `_is_quota_exhausted`
  - `_keys.py`: `_DEFAULT_AUTH_HEADER`, `_KEY_COOLDOWN_DEFAULT`, `_Keyring`, and `auth_header_for(ring: _Keyring, key: str, client: Any) -> tuple[str, str]` (the header-selection block now inside `_Call.apply_key`, lifted out unchanged; `apply_key` calls it)
  - `_holds.py`: `_Hold`, `ToolReservation`
  - `_stats.py` *(my call; the spec's list had no home for these)*: `_COUNTERS`, `usd`, `ParryStats`, `CallEvent`
  - `_call.py`: `CachedRawResponse`, `AsyncCachedRawResponse`, `_MISS`, `_SHARED_PROBE_INTERVAL`, `_FLIGHT_WAIT`, `_wake`, `_Flight`, `_Call`, `_MeteredStreamManager`
  - `_guard.py`: `Parry`
  - `_core.py`: re-exports every name above, with `__all__` listing them and a docstring saying it exists for compatibility only.
- Import direction (no cycles): `_guard` → `_call` → `_holds`, `_keys`, `_stats`, `_errors_classify`. Modules that need `Parry` only for type hints import it under `TYPE_CHECKING`.

- [ ] **Step 1: Write the failing layout test** in `tests/test_module_layout.py`

```python
import importlib
import pytest
import parry
import parry._core as core

HOMES = {
    "_errors_classify": ["_is_rate_limit", "_QUOTA_CODES", "_error_codes", "_is_quota_exhausted"],
    "_keys": ["_DEFAULT_AUTH_HEADER", "_KEY_COOLDOWN_DEFAULT", "_Keyring", "auth_header_for"],
    "_holds": ["_Hold", "ToolReservation"],
    "_stats": ["_COUNTERS", "usd", "ParryStats", "CallEvent"],
    "_call": ["CachedRawResponse", "AsyncCachedRawResponse", "_Flight", "_Call", "_MeteredStreamManager"],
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
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_module_layout.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'parry._errors_classify'`).

- [ ] **Step 3: Record the baseline**

Run: `python -m pytest -q` and note the totals (the working tree today: 297 passed, 12 skipped, plus the new layout failures).

- [ ] **Step 4: Move the leaf modules** (`_errors_classify`, `_keys`, `_stats`, `_holds`)

Cut each block from `_core.py` into its new file with exactly the imports it uses, and import it back into `_core.py`. Lift the auth-header block of `_Call.apply_key` into `_keys.auth_header_for` unchanged. Run `python -m pytest -q` after each file; totals must match Step 3.

- [ ] **Step 5: Move `_call.py` and `_guard.py`**

Same method. `_core.py` ends as imports plus `__all__`. Point `__init__.py`, `_doctor.py` and `_state.py` (its `TYPE_CHECKING` import) at the new homes. Change `tests/test_cache.py:153` to `monkeypatch.setattr(parry._call, "decode_response", broken)` (the shim's copy is not the one `_Call._find` calls) and `tests/test_keys.py:12` to `from parry._keys import _Keyring`.

- [ ] **Step 6: Run everything**

Run: `python -m pytest -q && uvx ruff check python tests && uvx ruff format --check python tests`
Expected: Step 3 totals plus the new layout tests, all passing; ruff clean.

- [ ] **Step 7: Update `docs/architecture.md`**

Replace the `_core.py  Parry guard` line in the tree with the six modules and a one-line role each, and change "A call, step by step" references from `_core` to `_call`/`_guard`.

- [ ] **Step 8: Checkpoint** (no commit). `git status` shows only the files listed in this task added or modified on top of the pre-existing working tree.

---

### Task 2: Fold `tests/test_review_fixes.py` into the behaviour files

**Files:**
- Modify: `tests/test_cache.py`, `tests/test_budget.py`, `tests/test_patch.py`, `tests/test_shared_state.py`, `tests/conftest.py`
- Delete: `tests/test_review_fixes.py`

**Interfaces:**
- Produces: `conftest.priced_guard(**kwargs) -> parry.Parry` (today's `_priced`: installs and prices `gpt-4o` and `claude-sonnet-5-5` at $0 input, $1000/M output, so one mock call costs exactly $0.005). Destination files import it with `from conftest import priced_guard`.

| Test (today in `test_review_fixes.py`) | Destination |
|---|---|
| `test_extra_body_is_part_of_the_cache_key`, `test_extra_query_is_part_of_the_cache_key`, `test_whitespace_only_stop_sequences_do_not_share_an_entry`, `test_trailing_whitespace_in_a_prompt_is_a_different_request`, `test_openai_parse_is_not_cached` | `test_cache.py` |
| `test_openai_parse_counts_toward_the_budget`, `test_anthropic_parse_counts_toward_the_budget`, `test_with_streaming_response_is_charged_at_the_worst_case` | `test_budget.py` |
| the four `*stream_helper*` tests | `test_patch.py` |
| `test_sqlalchemy_style_absolute_sqlite_url` | `test_shared_state.py` |

- [ ] **Step 1: Record the collected count**

Run: `python -m pytest --collect-only -q | tail -1` and note N.

- [ ] **Step 2: Move the tests and their helpers** (`_answer_model`, `_stream_kwargs`, `OUT_PER_CALL`, `CLAUDE`) next to the tests that use them; `_priced` becomes `conftest.priced_guard`. Rename any test whose name already exists in its destination. Delete `tests/test_review_fixes.py`.

- [ ] **Step 3: Verify nothing was lost**

Run: `python -m pytest --collect-only -q | tail -1` → exactly N. Then `python -m pytest -q` → green, and `grep -rn review_fixes tests docs CONTRIBUTING.md` → no hits.

- [ ] **Step 4: Checkpoint** (no commit).

---

### Task 3: Protocol version record and worker heartbeat

**Files:**
- Create: `python/parry/_version.py`
- Modify: `python/parry/__init__.py`, `python/parry/_budget.py`, `python/parry/_backends.py`
- Test: `tests/test_shared_state.py` (SQLite), `tests/test_redis_state.py` (Redis; skips without `REDIS_URL`), `tests/test_budget.py` (heartbeat helper)

**Interfaces:**
- Produces:
  - `parry._version.__version__ = "1.0.1"`; `parry/__init__.py` re-exports it (Task 11 bumps it). This lets `_backends` read the version without importing the package root. `__main__.py` and `integrations/otel.py` keep importing `__version__` from the package, which still works.
  - `parry._backends.PROTOCOL_VERSION: int = 1`, `HEARTBEAT_INTERVAL = 60.0`, `WORKER_TTL = 300.0`
  - `BudgetState.protocol() -> int` (base class and `BudgetBook` return `PROTOCOL_VERSION`)
  - `BudgetState.workers() -> dict[str, dict[str, Any]]`: live heartbeat entries `{worker_id: {"parry": str, "protocol": int, "seen": float}}`; `BudgetBook` returns `{}`
  - `class _Heartbeat(write: Callable[[str, dict], None], read: Callable[[], dict[str, dict]], prune: Callable[[list[str]], None])` with `maybe_beat(now: float) -> None`. Writes this worker's entry on its first call and then at most once per `HEARTBEAT_INTERVAL`, prunes entries older than `WORKER_TTL`, and logs one warning per older version seen. Any exception inside is logged at DEBUG and swallowed. Worker id: `uuid4().hex`, one per state instance.
- Store layout (additive; 1.0 workers never read these):
  - Redis: `{prefix}protocol` (string `"1"`, written with `SET … NX` on first script run), `{prefix}workers` (hash: worker id → JSON entry).
  - SQLite: `parry_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)` with row `('protocol', '1')` via `INSERT OR IGNORE`; `parry_workers(id TEXT PRIMARY KEY, parry TEXT NOT NULL, protocol INTEGER NOT NULL, seen REAL NOT NULL)`. Both added to `_SCHEMA` with `CREATE TABLE IF NOT EXISTS`.
- Rules:
  - A stored protocol that is not the integer `PROTOCOL_VERSION` raises `StateUnavailable` with the exact text `parry: this state store speaks protocol {stored}; parry {__version__} speaks protocol 1. Upgrade parry on this worker.` SQLite checks when the state opens; Redis checks lazily on its first script run (construction never touches the server today, and that stays true).
  - `SQLiteState.admit` and `RedisState.admit` call `self._heartbeat.maybe_beat(time.time())` after the admit itself.
  - Warning text when an older worker is live: `parry: a worker running parry {old} shares this state store. Budget features added after {old} are enforced only once every worker is upgraded.` Compare `(major, minor)` only.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_shared_state.py
def test_sqlite_store_records_protocol_1(tmp_path):
    st = SQLiteState(tmp_path / "s.db")
    assert st.protocol() == 1
    assert _meta(tmp_path / "s.db", "protocol") == "1"

def test_sqlite_refuses_a_newer_protocol(tmp_path):
    SQLiteState(tmp_path / "s.db").close()
    _set_meta(tmp_path / "s.db", "protocol", "2")
    with pytest.raises(StateUnavailable, match="speaks protocol 2; parry .* speaks protocol 1"):
        SQLiteState(tmp_path / "s.db")

def test_sqlite_upgrades_a_1_0_file_in_place(tmp_path):
    _make_1_0_file(tmp_path / "s.db", scope="acme", lim=5.0, spent=1.25)  # 1.0 schema only
    st = SQLiteState(tmp_path / "s.db")
    assert st.status("acme") == (5.0, 1.25, 0.0)
    assert st.protocol() == 1

def test_sqlite_heartbeat_lists_this_worker(tmp_path):
    st = SQLiteState(tmp_path / "s.db")
    st.configure("a", 1.0, None)
    st.admit(["a"], 0.1, hold=0.1)
    (entry,) = st.workers().values()
    assert entry["parry"] == parry.__version__ and entry["protocol"] == 1

def test_older_live_worker_is_warned_about(tmp_path, caplog):
    st = SQLiteState(tmp_path / "s.db")
    _insert_worker(tmp_path / "s.db", "old", parry_version="1.0.1", seen=time.time())
    st.configure("a", 1.0, None)
    st.admit(["a"], 0.1)
    assert "a worker running parry 1.0.1 shares this state store" in caplog.text

def test_stale_worker_is_pruned_not_warned(tmp_path, caplog):
    st = SQLiteState(tmp_path / "s.db")
    _insert_worker(tmp_path / "s.db", "old", parry_version="1.0.1", seen=time.time() - 1000)
    st.configure("a", 1.0, None)
    st.admit(["a"], 0.1)
    assert "1.0.1" not in caplog.text
    assert "old" not in st.workers()

# tests/test_budget.py
def test_heartbeat_failure_never_raises():
    def boom(*_):
        raise ConnectionError("down")
    hb = _Heartbeat(write=boom, read=boom, prune=boom)
    hb.maybe_beat(1000.0)  # no exception

# tests/test_redis_state.py (inside the existing REDIS_URL-gated section)
def test_redis_protocol_key_uses_the_prefix(redis_client):
    prefix = f"{{t{uuid.uuid4().hex}}}:"
    st = RedisState(redis_client, prefix=prefix)
    st.configure("a", 1.0, None)
    assert redis_client.get(f"{prefix}protocol") in (b"1", "1")

def test_redis_refuses_a_newer_protocol(redis_client):
    prefix = f"{{t{uuid.uuid4().hex}}}:"
    redis_client.set(f"{prefix}protocol", "2")
    with pytest.raises(StateUnavailable, match="speaks protocol 2"):
        RedisState(redis_client, prefix=prefix).configure("a", 1.0, None)
```

`_meta`, `_set_meta`, `_insert_worker` and `_make_1_0_file` are small `sqlite3` helpers in the test file. `_make_1_0_file` creates exactly the three tables in today's `_SCHEMA` and one `parry_budgets` row. Use the existing Redis client fixture in `test_redis_state.py` if there is one; otherwise add `redis_client` built from `REDIS_URL`.

- [ ] **Step 2: Run them to confirm they fail**

Run: `python -m pytest tests/test_shared_state.py tests/test_budget.py -q -k "protocol or heartbeat or worker or 1_0"`
Expected: FAIL (`AttributeError: 'SQLiteState' object has no attribute 'protocol'`, `ImportError: _Heartbeat`).

- [ ] **Step 3: Implement** `_version.py`, the `BudgetState.protocol()`/`workers()` defaults, `_Heartbeat`, the SQLite schema additions and checks, and the Redis lazy protocol check plus heartbeat, per the Interfaces block. In Redis, prune and read with `HGETALL`/`HDEL` outside Lua; heartbeats don't need atomicity.

- [ ] **Step 4: Run the tests to confirm they pass**

Run: `python -m pytest -q` (and, with a local Redis, `REDIS_URL=redis://localhost:6379/0 python -m pytest -q tests/test_redis_state.py tests/test_shared_state.py`)
Expected: all pass. Without Redis, the two Redis tests skip.

- [ ] **Step 5: Checkpoint** (no commit).

---

### Task 4: Store protocol v1 document and conformance suite

**Files:**
- Create: `docs/store-protocol.md`, `tests/conformance/README.md`, `tests/conformance/*.json` (one file per case below), `tests/test_store_conformance.py`

**Interfaces:**
- Consumes: `BudgetState` (`configure`, `remove`, `status`, `admit`, `check`, `resize`, `settle`, `release`, `reset`), `PROTOCOL_VERSION` from Task 3.
- Produces: a language-neutral fixture format that Phase 5 publishes unchanged:

```json
{
  "name": "holds_count_as_committed",
  "purpose": "A hold makes the next admit see less headroom.",
  "steps": [
    {"op": "configure", "scope": "a", "limit": 1.0, "period": null},
    {"op": "admit", "scopes": ["a"], "need": 0.4, "hold": 0.7, "as": "h1",
     "expect": {"rejection": null, "held": true, "scopes": ["a"]}},
    {"op": "admit", "scopes": ["a"], "need": 0.4, "hold": 0.4,
     "expect": {"rejection": {"scope": "a", "kind": "estimate", "committed": 0.7, "limit": 1.0},
                "held": false, "scopes": ["a"]}},
    {"op": "status", "scope": "a", "expect": [1.0, 0.0, 0.7]}
  ]
}
```

  `as` names the hold an `admit` returns; later `resize`/`settle`/`release`/`check` steps refer to it as `"hold": "h1"`. `admit`/`check` accept the optional `charge`, `unpriced` and `exhausted_check` arguments under the same names. Numbers compare with absolute tolerance `1e-9` (Redis `HINCRBYFLOAT` and Python float addition round differently).
- Fixture cases (file name = `name`): `admit_within_limit_holds`, `admit_over_limit_rejects_estimate`, `exhausted_scope_refuses_everything`, `unpriced_rejected_only_where_limited`, `holds_count_as_committed`, `settle_charges_and_releases_atomically`, `resize_grows_hold`, `check_counts_own_hold_as_headroom`, `chain_is_all_or_nothing`, `missing_scopes_are_ignored`, `reset_zeroes_spend_keeps_limits`, `configure_updates_limit_keeps_spend`, `unlimited_scope_only_tracks`. Expected values come from running each case against `BudgetBook`, the reference implementation, and checking them by hand against `_budget.evaluate`'s rules.
- Fixtures avoid time (no period rolls, no hold-lease expiry): Redis reads its clock with `redis.call('TIME')` and can't be faked. Those behaviours stay covered by the existing clock-patched tests. `tests/conformance/README.md` says so.

- [ ] **Step 1: Write the runner and the first fixture**

`tests/test_store_conformance.py` parametrizes over `(backend, fixture)`. Backends: `BudgetBook()`, `SQLiteState(tmp_path / "s.db")`, and `RedisState.from_url(REDIS_URL, prefix=f"{{c{uuid4().hex}}}:")` only when `REDIS_URL` is set. It replays `steps` and asserts each `expect`.

```python
def test_protocol_doc_names_every_script_and_key():
    doc = (ROOT / "docs" / "store-protocol.md").read_text(encoding="utf-8")
    for name in ("admit", "check", "settle", "resize", "configure", "status", "reset", "acquire"):
        assert f"`{name}`" in doc
    for key in ("{p}b:<scope>", "{p}h:<scope>", "{p}x:<scope>", "{p}scopes",
                "{p}protocol", "{p}workers", "{p}r:<key>"):
        assert key in doc
```

- [ ] **Step 2: Run to confirm it fails**

Run: `python -m pytest tests/test_store_conformance.py -q`
Expected: FAIL (no fixtures beyond the first; doc missing).

- [ ] **Step 3: Add the remaining twelve fixtures.** Any case where `SQLiteState` or `RedisState` disagrees with `BudgetBook` is a bug in that backend: stop and report it rather than editing the fixture to match.

- [ ] **Step 4: Write `docs/store-protocol.md`** from the code in `_backends.py`, with these sections:
  - **Versioning:** the `{p}protocol` key and `parry_meta` row. The 1.x rule: new features add keys alongside v1 and activate only when configured, and old workers ignore them and keep v1 semantics. Strict guarantees need every worker upgraded. The heartbeat and its warning.
  - **Redis keys:** one table covering every key pattern in the test above: type, fields, writer, expiry. `{p}` is the configurable prefix, `{parry}:` by default, and its hash tag keeps everything in one cluster slot.
  - **Lua scripts:** for each of the eight, its KEYS layout, ARGV, return value and atomicity guarantee. The shared prelude's `load`/roll logic. The clock is `redis.call('TIME')`.
  - **SQLite tables:** the five tables and the transaction each operation runs in.
  - **Semantics:** admission order from `_budget.evaluate`, hold/settle/resize, hold leases (`hold_ttl`), shared rate limiting (GCRA).
  - **Conformance:** how to run the fixtures against a new implementation.

- [ ] **Step 5: Run to confirm everything passes**

Run: `python -m pytest tests/test_store_conformance.py -q` (and once with `REDIS_URL` set)
Expected: 13 fixtures × available backends pass, plus the doc test.

- [ ] **Step 6: Checkpoint** (no commit).

---

### Task 5: Real-SDK tests for the OpenAI-shaped providers (Groq, Together, Mistral)

**Files:**
- Modify: `tests/conftest.py` (mock server)
- Create: `tests/test_real_sdks.py`

**Interfaces:**
- Produces, in `conftest.py`:
  - `sdk(name: str) -> ModuleType`: `pytest.importorskip(name)`, except that when the env var `PARRY_REQUIRE_SDKS=1` is set a missing SDK fails the test instead (`pytest.fail(f"{name} is not installed")`). Task 8's CI job sets it.
  - `MockState.stream_usage_always: bool = False`. When true, OpenAI-shaped streams end with a usage chunk even without `stream_options.include_usage`, as Mistral's server does. It's reset in `MockState.reset`.
  - `PRICE = 1000.0` and `priced(guard, model)`: prices `model` at $1000/M input and output, so a default mock call (10 prompt + 5 completion tokens) costs exactly `0.015`.
- Every provider in this task and the next two gets the same two tests, `test_<provider>_call_is_metered_and_cached` and `test_<provider>_stream_is_metered`, asserting:

```python
def test_groq_call_is_metered_and_cached(mock):
    groq = sdk("groq")
    guard = priced(parry.install(), MODEL)
    client = groq.Groq(base_url=mock.url, api_key="k", max_retries=0)
    for _ in range(2):
        client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}])
    assert mock.count() == 1
    assert guard.stats.cache_hits == 1
    assert guard.total_cost_usd == pytest.approx(0.015)

def test_groq_stream_is_metered(mock):
    ...  # stream=True, consume every chunk
    assert guard.total_cost_usd == pytest.approx(0.015)
```

- Client construction (starting points; if an SDK posts somewhere else, the mock's 404 body names the path, so route that):
  - Groq: `groq.Groq(base_url=mock.url, …)`, posts `/openai/v1/chat/completions`.
  - Together: `together.Together(base_url=f"{mock.url}/v1", …)`.
  - Mistral: `mistralai.Mistral(api_key="k", server_url=mock.url)`, using `client.chat.complete` / `client.chat.stream`, with `mock.state.stream_usage_always = True` in the stream test.

- [ ] **Step 1: Write the six tests.**
- [ ] **Step 2: Run them with the SDKs installed:** `uv pip install groq together mistralai` then `python -m pytest tests/test_real_sdks.py -q -k "groq or together or mistral"`. Expected: failures that show what the mock lacks (a 404 path, a missing field, the absent Mistral usage chunk).
- [ ] **Step 3: Extend the mock** until they pass. A failure in parry itself (not the mock) is a real finding: fix it test-first in its own behaviour file, or, if it isn't a small fix, mark the test `xfail(strict=True, reason=...)` and list the provider for removal in Task 8.
- [ ] **Step 4: Run the whole suite** (`python -m pytest -q`). Expected: green. Without the SDKs installed, these tests skip.
- [ ] **Step 5: Checkpoint** (no commit).

---

### Task 6: Real-SDK tests for Google Gen AI, Ollama and Cohere

**Files:**
- Modify: `tests/conftest.py`, `tests/test_real_sdks.py`

**Interfaces:**
- Consumes: `sdk`, `priced`, the two-test pattern and its assertions from Task 5.
- Wire formats the mock must add. Each reports 10 prompt and 5 output tokens in the provider's own usage fields, so the same `0.015` assertions hold:
  - Google: `POST /v1beta/models/{model}:generateContent`, and `:streamGenerateContent?alt=sse` (SSE of `GenerateContentResponse` chunks, `usageMetadata` on the last). Client: `genai.Client(api_key="k", http_options=types.HttpOptions(base_url=mock.url))`.
  - Ollama: `POST /api/chat`. Non-stream returns one JSON object; a stream is NDJSON whose final `done: true` line carries `prompt_eval_count`/`eval_count`. Client: `ollama.Client(host=mock.url)`.
  - Cohere v2: `POST /v2/chat`. `chat_stream` is SSE with `message-start`, `content-delta` and `message-end`, with usage under `delta.usage.billed_units` on the last. Client: `cohere.ClientV2(api_key="k", base_url=mock.url)`.
- Route on the path with the query string stripped, as `do_POST` already does.

- [ ] **Step 1: Write the six tests.**
- [ ] **Step 2: Run them** with `uv pip install google-genai ollama cohere` and `python -m pytest tests/test_real_sdks.py -q -k "google or ollama or cohere"`. Expected: failures naming the missing routes.
- [ ] **Step 3: Extend the mock until they pass**, with the same rule as Task 5 Step 3 for real parry bugs.
- [ ] **Step 4: Run the whole suite.** Expected: green.
- [ ] **Step 5: Checkpoint** (no commit).

---

### Task 7: Real-SDK test for AWS Bedrock (Converse)

**Files:**
- Modify: `tests/conftest.py`, `tests/test_real_sdks.py`

**Interfaces:**
- Consumes: `parry.integrations.bedrock.guard(client, guard=None)`, `sdk`, `priced`.
- Client: `boto3.client("bedrock-runtime", region_name="us-east-1", endpoint_url=mock.url, aws_access_key_id="x", aws_secret_access_key="y")`, wrapped with `parry.integrations.bedrock.guard(client)`. It posts `/model/{modelId}/converse`. The mock replies with a Converse body whose `usage` is `{"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}`.
- Only `test_bedrock_call_is_metered_and_cached`. `converse_stream` uses AWS's binary event-stream encoding; the mock doesn't speak it. Say so in the module docstring of `test_real_sdks.py`, and keep Bedrock streaming listed under "covered by unit tests only" in Task 8's docs table.

- [ ] **Step 1: Write the test.**
- [ ] **Step 2: Run it** with `uv pip install boto3` and `python -m pytest tests/test_real_sdks.py -q -k bedrock`. Expected: fails on the missing route.
- [ ] **Step 3: Add the route** and pass.
- [ ] **Step 4: Run the whole suite.** Expected: green.
- [ ] **Step 5: Checkpoint** (no commit).

---

### Task 8: CI jobs for real SDKs and true SDK floors; honest provider list

**Files:**
- Modify: `.github/workflows/ci.yml`, `docs/integrations.md`, `README.md`, possibly `pyproject.toml` (see Step 3)

**Interfaces:**
- Consumes: `PARRY_REQUIRE_SDKS` from Task 5; `tests/test_real_sdks.py`.

- [ ] **Step 1: Add the `sdk-matrix` job** to `ci.yml`. It mirrors the `shared-state` job: ubuntu, Python 3.13, same Rust and uv steps. It runs `uv pip install maturin pytest pytest-asyncio openai anthropic google-genai groq together mistralai cohere ollama boto3`, then `uv pip install -e . --no-deps`, then `PARRY_REQUIRE_SDKS=1 python -m pytest -q tests/test_real_sdks.py`. Print the installed versions to `$GITHUB_STEP_SUMMARY` with `uv pip list | grep -Ei 'genai|groq|together|mistral|cohere|ollama|boto3'`.

- [ ] **Step 2: Fix the floor mismatch.** The `sdk-compat` job's comment says it tests "the oldest SDK releases parry supports", but it pins `openai==1.82.0`/`anthropic==0.52.0` while `pyproject.toml` promises `openai>=1.40` and `anthropic>=0.40`. Change its matrix to `{ openai: "1.40.0", anthropic: "0.40.0" }` and run the same command locally in a fresh venv: `uv venv --python 3.10 .venv-floor`, then the job's install and pytest lines.

- [ ] **Step 3: Act on the result.** If it passes, done. If not, find the oldest versions that pass (bisect on minor releases), set the job and the `openai`/`anthropic` extras floors in `pyproject.toml` to them, and note the raise under **Changed** in Task 11's changelog. Raising an extras floor that never worked is a packaging correction, not an API break *(my call)*.

- [ ] **Step 4: Make the provider list match what CI proves.** In `docs/integrations.md` "More providers", add one sentence saying each row is exercised against the real SDK in the `sdk-matrix` CI job. Remove any provider whose tests are `xfail`ed from Tasks 5–7 and add it to a short "Not yet verified" list below the table. Add a Bedrock row (Converse, streaming unit-tested only). Change README line 5 to name the providers that passed.

- [ ] **Step 5: Validate the workflow:** `uvx zizmor .github/workflows/ci.yml` (no new findings above "low") and `python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/ci.yml'))"`.

- [ ] **Step 6: Checkpoint** (no commit).

---

### Task 9: Signed, attested releases and a tighter Scorecard

**Files:**
- Modify: `.github/workflows/release.yml`, `.github/workflows/ci.yml`, `SECURITY.md`
- Create: `.github/workflows/codeql.yml`

**Interfaces:** none (CI only).

Today Trusted Publishing is already on (`environment: pypi`, `id-token: write`). What's missing is explicit attestations, build provenance, SAST and credential hygiene.

- [ ] **Step 1: Attest the release.** In the `publish` job, add `attestations: write` to `permissions`. Add an `actions/attest-build-provenance` step (SHA-pinned) with `subject-path: dist/*` before the PyPI upload. Set `attestations: true` on `pypa/gh-action-pypi-publish` so PEP 740 attestations are explicit rather than a default.
- [ ] **Step 2: Credential hygiene.** Add `with: persist-credentials: false` to every `actions/checkout` step in `ci.yml` and `release.yml`.
- [ ] **Step 3: Add CodeQL.** Create `codeql.yml` for languages `python` and `actions`, triggered on push to `main`, pull requests and a weekly schedule, with `permissions: security-events: write, contents: read` and SHA-pinned actions.
- [ ] **Step 4: Document verification.** Add a "Verifying a release" section to `SECURITY.md` with `gh attestation verify <wheel-file> --repo IND-Anshuman/parry` and a link to the PyPI file page's provenance panel.
- [ ] **Step 5: Validate:** `uvx zizmor .github/workflows` (no findings above "low" in the touched files) and YAML-parse all three files as in Task 8 Step 5. A real release run is the owner's step; say so in the handover.
- [ ] **Step 6: Checkpoint** (no commit).

---

### Task 10: Governance, compatibility policy and public roadmap

**Files:**
- Create: `GOVERNANCE.md`, `COMPATIBILITY.md`, `ROADMAP.md`
- Modify: `README.md` (links), `CONTRIBUTING.md` (links), `website/` only if it mirrors the README's links (check with `grep -rn CONTRIBUTING website | head`)

**Interfaces:** none.

Content that is decided (copy these values exactly):
- **COMPATIBILITY.md**
  - Python 3.10–3.14.
  - `openai>=1.40` and `anthropic>=0.40`, or the floors Task 8 settled on. Both the floor and the newest release are tested in CI.
  - Each other SDK's version that passed `sdk-matrix`, labelled "tested with".
  - Semantic versioning.
  - Deprecations warn (`DeprecationWarning`) for at least one minor release before removal, and removal happens only in a major release.
  - Store protocol v1 holds for all of 1.x, with the mixed-fleet rule from `docs/store-protocol.md`.
  - Maturity: Beta, matching the classifier.
- **ROADMAP.md:** the phases and release mapping from spec §5.2–§5.8, one short section each, linking the spec.
- **GOVERNANCE.md** *(my call on the specifics; the owner edits freely)*:
  - One maintainer today, named.
  - Decisions are made in public issues and discussions. The maintainer decides, and records significant decisions in `docs/superpowers/specs/`.
  - Path to maintainer: sustained contributions, meaning several merged PRs plus review participation over about three months, then an invitation.
  - Security reports go through `SECURITY.md`.
  - The project is actively looking for a second maintainer.

- [ ] **Step 1: Write the three files.**
- [ ] **Step 2: Link them** from README (a "Project" section near the end) and from CONTRIBUTING.
- [ ] **Step 3: Check links:** `grep -o '([A-Z]*\.md)' README.md CONTRIBUTING.md | sort -u`, and confirm each target exists.
- [ ] **Step 4: Checkpoint** (no commit).

---

### Task 11: Release notes and version 1.1.0

**Files:**
- Modify: `CHANGELOG.md`, `python/parry/_version.py`, `pyproject.toml`, `Cargo.toml`, `Cargo.lock`

**Interfaces:** Consumes `_version.__version__` from Task 3.

- [ ] **Step 1: Write the `[1.1.0]` changelog entry.**
  - **Fixed** (spec §5.1):
    - Calls without `max_tokens` now hold `budget_default_output_tokens` (4096) of output.
    - Quota and spend-limit 429s are no longer retried.
    - Anthropic key rotation replaces the header the client actually sends; before, the client's own key was sent alongside the rotated one. Mark this as security-relevant.
  - **Added:**
    - A warning when an installed SDK can't be hooked.
    - Store protocol v1: version record, worker heartbeat, conformance suite and `docs/store-protocol.md`.
    - Real-SDK CI.
    - Release attestations.
    - `GOVERNANCE.md`, `COMPATIBILITY.md` and `ROADMAP.md`.
  - **Changed:**
    - The classifier is now Beta.
    - The README budget wording now matches the behaviour.
    - Any extras floor raised in Task 8.
- [ ] **Step 2: Bump `1.0.1` → `1.1.0`** in `_version.py`, `pyproject.toml` and `Cargo.toml`, then run `cargo check` to refresh `Cargo.lock`. Confirm with `grep -rn "1\.0\.1" pyproject.toml Cargo.toml python website/src 2>/dev/null` that no stale version string is left.
- [ ] **Step 3: Verify the build:** `maturin develop --uv`, then `python -c "import parry; print(parry.__version__)"` → `1.1.0`, then the full Done check from Global Constraints. With a local Redis, also run the shared-state tests with `REDIS_URL` set.
- [ ] **Step 4: Final checkpoint** (no commit). Tagging and publishing 1.1.0 is the owner's step.
