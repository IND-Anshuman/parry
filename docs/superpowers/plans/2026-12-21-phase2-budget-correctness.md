# Phase 2: Budget correctness (release 1.2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship parry 1.2. Pricing carries max-output, context-window and embedding prices and can be overridden or refreshed at runtime. Every budget scope has a mode: `"reserve"` (today, overshoot bounded by one call's output) or `"strict"` (spend never exceeds the limit, apart from provider token-count error). Budgets nest through static parents and ephemeral runs that work across processes. Failure paths bill correctly. A loop breaker stops runaway agents. A reproducible benchmark measures overshoot.

**Architecture:** Additive layers on the Phase 1 modules. The Rust ledger gains model limits and two extra pricing tiers (runtime "user" rows that beat hand-curated rows, and "refreshed" upstream rows that lose ties to them). The store gains per-scope metadata (mode, parent, run TTL) in new keys and a new table next to the v1 ones, plus optional trailing arguments on the `admit`/`settle` scripts for strict terms and admission windows. Old workers never see either. The guard computes reserve terms and strict terms for every call; the store decides atomically which apply, because only it knows every scope's mode. New logic lives in new modules (`_pricing.py`, `_lua.py`, `_runs.py`, `_exact.py`, `_circuit.py`) so `_guard.py`, `_call.py` and `_backends.py` stay under the 1,200-line cap pinned by `tests/test_module_layout.py`.

**Tech Stack:** Python 3.10–3.14, PyO3/maturin (abi3), Rust 1.99.1, pytest, SQLite, Redis 7 (Lua), GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-12-budget-engine-direction-design.md`. §5.3 is this phase; §3 constraints, §7 decisions and §8 builder freedoms apply. Decisions the spec left open are marked **(builder call)**.

## Global Constraints

- **Never commit, branch, stash or open a PR** (owner rule). Leave every change uncommitted in the working tree. No git command that writes.
- **No network in tests.** HTTP goes to the in-process mock server in `tests/conftest.py` or to an `httpx.MockTransport`. The pricing fetch is always monkeypatched in tests.
- **The live LiteLLM fetch is never run by implementers.** `src/pricing_generated.rs` may only be regenerated from `scripts/testdata/` fixtures or existing data, and the shipped `SYNC` block stays empty (sample data must never ship as real prices). The live sync is an owner/CI step (Task 2's workflow).
- **No breaking changes to the 1.x public API.** Every name in `parry.__all__` keeps its signature; new parameters are keyword-only with defaults that keep 1.1 behaviour. New public names: `parry.UnboundedOutput`, `parry.LoopDetected`, `parry.Run`.
- **Store protocol stays v1-compatible.** `PROTOCOL_VERSION` stays `1`. New state lives in new keys (`{p}m:<scope>`) and a new table (`parry_scope_meta`); new script arguments are optional and trailing; existing return elements keep position and meaning. A 1.1 worker sharing a store with 1.2 workers keeps working with v1 semantics. Third-party `BudgetState` subclasses keep working: the guard uses a new capability only if `"<feature>" in state.features`.
- `dependencies = []` stays empty. Optional competitors in the benchmark are imported only if installed.
- **Tests: write them, don't run them.** Every task writes its tests; no task runs `pytest`. A task that changes Rust may run `cargo check`; a task that adds a module or changes imports may run `.venv/Scripts/python -c "import parry"`. Task 12 rebuilds and runs everything once.
- New modules log through `logging.getLogger("parry")`. No module in `python/parry/` exceeds 1,200 lines.
- GitHub Actions are pinned by the full SHAs already used in `.github/workflows/ci.yml`; add no new third-party action.
- Docs follow the existing voice: plain sentences, short paragraphs, no marketing words.

## Review Focus

1. **Mixed fleets.** A 1.1 worker on a store a 1.2 worker uses: its v1 Lua scripts, its `configure` and its `remove` must keep working, and the 1.2 worker must not break on a store that lacks `{p}m:` keys or the `parry_scope_meta` table. Pinned by `test_v1_admit_args_still_work_on_new_script`, `test_sqlite_1_1_file_gains_meta_table_in_place`, `test_old_style_configure_call_still_works` (Tasks 3, 4).
2. **The strict promise.** Strict must hold under concurrency and across processes; the only allowed excess is prompt-count error. Pinned by `test_chain_admit_is_atomic_under_concurrency` (Task 6) and `test_strict_never_overshoots_small_run` (Task 10).
3. **`max_tokens` injection.** Wrong parameter names break requests (o-series models reject `max_tokens`; Responses uses `max_output_tokens`). Pinned by `test_strict_injects_max_tokens` and `test_responses_injection_uses_max_output_tokens` (Task 5).
4. **Weakening a guarantee.** `set_budget()` without `mode=` must never downgrade a strict scope. Pinned by `test_configure_without_mode_keeps_strict` (Task 3), `test_set_budget_without_mode_keeps_strict` (Task 5).
5. **Extra round trips on shared stores.** Chain metadata is cached for `META_TTL` (5 s); exact counting and clamping read `status()` only when enabled. Look for per-call reads that escape the cache.
6. **Pricing lookup cost.** A synced table has ~7.5k rows and lookups are linear; the ledger memoises per model. Pinned by `memo_is_cleared_on_override` (Task 1, Rust).
7. **Late settles.** A call that settles after its window rolled bills the closed window, not the new one. Pinned by `test_settle_after_window_roll_skips_charge` (Task 4).

---

### Task 1: Pricing data: limits, embeddings, tiers in the Rust ledger

**Files:**
- Create: `python/parry/_pricing.py` (stdlib only; no parry imports at module level)
- Modify: `src/cost.rs`, `src/pricing_generated.rs` (header comment only; the `SYNC` block stays empty), `scripts/sync_pricing.py`, `scripts/testdata/litellm_sample.json`, `python/parry/_parry_native.pyi`
- Test: `tests/test_sync_pricing.py`, `tests/test_cost.py`, Rust unit tests in `src/cost.rs`

**Interfaces:**
- Produces (`_pricing.py`, moved out of `scripts/sync_pricing.py` and extended): `LITELLM_URL`, `MODES = {"chat", "completion", "responses", "embedding"}`, `canonical_name(key) -> str`, `map_entry(key, entry) -> dict | None`, `build_rows(data) -> list[dict]`. A row has the existing keys plus `max_output: int | None` (LiteLLM `max_output_tokens`) and `context_window: int | None` (LiteLLM `max_input_tokens`). LiteLLM's ambiguous `max_tokens` is ignored **(builder call)**. An `embedding` row needs a finite input price; its output price is `0.0`.
- Produces (`scripts/sync_pricing.py`): loads `python/parry/_pricing.py` by path with `importlib.util.spec_from_file_location("parry_pricing_map", ...)`, so the script works without the built extension. It re-exports the mapping names under the same names it has today and keeps `render_row`, `render_block`, `splice`, `load`, `main`, `--check`.
- Produces (Rust): `ModelPricing { provider, model, pricing, max_output: Option<u64>, context_window: Option<u64> }`; `p()` sets both to `None`; `render_row` emits `max_output: Some(N)` / `None` and `context_window: ...`.
- Produces (`Cost`, Python-visible):
  - `set_pricing_full(model, input_per_million, output_per_million, *, long_context_threshold=None, long_input_per_million=None, long_output_per_million=None, cached_input_per_million=None, cache_write_5m_per_million=None, cache_write_1h_per_million=None, batch_multiplier=None, fast_multiplier=None, provider=None) -> None`. This is the user tier, the same tier as `set_pricing`.
  - `set_limits(model, max_output_tokens=None, context_window=None) -> None`, also user tier.
  - `limits(model) -> tuple[int | None, int | None] | None` returns `(max_output_tokens, context_window)`. It is the longest-prefix match among rows that carry any limit, independent of the price match. Ties go user, then hand, then refreshed, then generated.
  - `load_refreshed(rows: list[dict]) -> int` replaces the refreshed tier with rows shaped like `map_entry` output and returns the count.
  - `pricing_table()` rows gain `max_output_tokens` and `context_window`.
- Price lookup order: static best = longest of (hand) vs (generated ∪ refreshed). On equal length, hand beats refreshed and refreshed beats generated. User overrides then compete as today, winning ties. `Ledger` keeps a per-model memo of the resolved `Pricing` and limits, cleared by every `set_pricing*`, `set_limits` and `load_refreshed` **(builder call)**.

- [ ] **Step 1: Tests.**
  - In `scripts/testdata/litellm_sample.json`, add `"max_input_tokens": 128000, "max_output_tokens": 16384` to `gpt-4o`.
  - Update `test_fail_closed_and_mode_filtering`: the set is now `{"gpt-4o", "gemini-3-pro", "text-embedding-3-small"}`.
  - Add `test_embedding_row_has_zero_output_price`: `input == approx(0.02)`, `output == 0.0`.
  - Add `test_limits_are_mapped`: gpt-4o `max_output == 16384`, `context_window == 128000`; gemini both `None`.
  - Add `test_rendered_row_carries_limits`: `"max_output: Some(16384)"`, `"context_window: Some(128000)"` and `"max_output: None"` are in the text.
  - Add `test_script_and_package_share_one_mapping`: `Path(sp._mapping.__file__).name == "_pricing.py"`.
  - In `tests/test_cost.py`, add `test_set_limits_and_lookup` (`Cost().limits("no-such") is None`; after `set_limits("my-ft", 100, 1000)`, `limits("my-ft-2024") == (100, 1000)`), `test_load_refreshed_fills_gaps` (a refreshed row for `zz-model` prices it; `limits` returns its values) and `test_hand_row_wins_tie_over_refreshed` (a refreshed `gpt-4o` row at 99/99 leaves `price("gpt-4o") == (2.5, 10.0)`).
  - Rust: `limits_come_from_longest_row_with_limits`, `refreshed_rows_lose_ties_to_hand_rows`, `user_limits_override_table`, `memo_is_cleared_on_override`.
- [ ] **Step 2: Implement** the Rust fields, tiers, memo and PyO3 methods; move the mapping into `_pricing.py`; extend the renderer; update the `.pyi`.
- [ ] **Step 3:** `cargo check`. Checkpoint (no tests run).

### Task 2: Runtime pricing: `load_pricing`, `PARRY_PRICING`, `pricing_refresh="daily"`, weekly sync workflow

**Files:**
- Modify: `python/parry/_pricing.py`, `python/parry/_guard.py`
- Create: `.github/workflows/sync-pricing.yml`, `tests/test_pricing_runtime.py`

**Interfaces:**
- Consumes: Task 1's `Cost` methods and `build_rows`.
- Produces (`_pricing.py`):
  - `PRICING_ENV = "PARRY_PRICING"`.
  - `parse_rows(data: dict) -> list[dict]` accepts two formats **(builder call)**. A LiteLLM-format mapping goes through `build_rows`. A parry format `{"parry_pricing": 1, "models": {name: {"input_per_million", "output_per_million", optional "max_output_tokens", "context_window", "cached_input_per_million", "cache_write_5m_per_million", "cache_write_1h_per_million", "batch_multiplier", "long_context_threshold", "long_input_per_million", "long_output_per_million", "provider"}}}` is recognised by its `"models"` key. Both normalise to the row shape.
  - `apply_rows(cost, rows, *, tier: Literal["user", "refreshed"]) -> int`.
  - `default_cache_path() -> Path` resolves to `$XDG_CACHE_HOME`, else `%LOCALAPPDATA%` on Windows, else `~/.cache`, then `/parry/litellm_prices.json`.
  - `_fetch(url: str, timeout: float = 30.0) -> bytes` uses `urllib.request`; tests monkeypatch it.
  - `class PricingRefresher(threading.Thread)` is a daemon thread with `__init__(cost, cache_path, *, interval=86400.0)`, `loaded: threading.Event` and `stop()`. On start: if the cache file exists, load it into the refreshed tier at once. If the file is missing or older than `interval`, fetch, write atomically (`tmp` + `os.replace`) and load. Then sleep `interval` on a stop event and repeat. A fetch or parse error logs one WARNING per process and keeps the compiled table. It never fetches while `PARRY_DISABLE` is set.
- Produces (`Parry`):
  - New keyword arguments `pricing_refresh: Literal["daily"] | None = None` and `pricing_cache: str | Path | None = None`. Any other value raises `ValueError`. With the default nothing touches the network.
  - `load_pricing(path: str | Path) -> int` loads the user tier and returns the row count. A missing or invalid file raises `ValueError`.
  - At construction, if `os.environ["PARRY_PRICING"]` is set, the guard calls `load_pricing`; failure logs a WARNING and continues **(builder call)**.
  - `set_pricing(model, input_per_million, output_per_million, *, max_output_tokens: int | None = None, context_window: int | None = None) -> Parry`.
  - `close()` stops the refresher.
- Produces (workflow): cron `"17 6 * * 1"` plus `workflow_dispatch`, with `permissions: contents: write, pull-requests: write`. Steps:
  1. Checkout and setup-python with the SHAs from `ci.yml`.
  2. `python scripts/sync_pricing.py --check` (exit 1 means stale).
  3. If stale: `python scripts/sync_pricing.py`, then `git` and `gh pr create --title "Sync pricing from LiteLLM" --body ...` using `GH_TOKEN: ${{ github.token }}` on branch `pricing-sync`.
  `--check` lives only here, not in per-PR CI, because it reads the live table **(builder call)**.

- [ ] **Step 1: Tests** in `tests/test_pricing_runtime.py`. `monkeypatch.setattr(parry._pricing, "_fetch", ...)` in every test; the sample JSON is the fetched body.
  - `test_refresh_is_off_by_default`: `_fetch` raises `AssertionError`, and `Parry()` constructs.
  - `test_refresh_loads_fresh_cache_without_fetching`: write the sample to `tmp_path/"p.json"`, make `_fetch` raise, `Parry(pricing_refresh="daily", pricing_cache=...)`, `refresher.loaded.wait(5)`, then `_cost.limits("gpt-4o-x")` is not None (refreshed row).
  - `test_refresh_fetches_when_cache_stale_and_writes_atomically`: an old mtime (`os.utime`), then `_fetch` was called once and the file content equals the sample.
  - `test_refresh_failure_keeps_compiled_table`: `_fetch` raises `OSError`; a warning is in `caplog`; `_cost.price("gpt-4o") == (2.5, 10.0)`.
  - `test_invalid_pricing_refresh_value_rejected`: `ValueError` for `"hourly"`.
  - `test_load_pricing_litellm_format` returns 3.
  - `test_load_pricing_parry_format`: `my-ft` is priced 3/12 with limits `(8192, 128000)`.
  - `test_load_pricing_beats_hand_row`: a file pricing `gpt-4o` at 1/2 gives `price("gpt-4o") == (1.0, 2.0)`.
  - `test_env_parry_pricing_loaded_at_construction` uses `monkeypatch.setenv`.
  - `test_env_parry_pricing_bad_file_warns`: construction succeeds and the warning is logged.
  - `test_set_pricing_accepts_limits`.
  - `test_sync_workflow_is_weekly_and_checks`: the workflow text contains `schedule:`, `cron:`, `sync_pricing.py --check` and `gh pr create`.
- [ ] **Step 2: Implement.** Checkpoint (no tests run).

### Task 3: Store layer: per-scope metadata (mode, parent, run TTL)

**Files:**
- Create: `python/parry/_lua.py` (move every `_LUA_*` string out of `_backends.py` verbatim, then extend), `tests/test_scope_meta.py`, `tests/conformance/configure_meta_round_trips.json`, `tests/conformance/remove_drops_meta.json`
- Modify: `python/parry/_budget.py`, `python/parry/_backends.py` (imports `_LUA_*` back from `_lua`), `tests/test_store_conformance.py`, `tests/conformance/README.md`

**Interfaces:**
- Produces (`_budget.py`):
  - `BUDGET_MODES = ("reserve", "strict")`.
  - `@dataclass(frozen=True) ScopeMeta(mode: str = "reserve", parent: str | None = None, ttl: float | None = None)`.
  - `BudgetState.features: frozenset[str] = frozenset()` and `BudgetState.hold_ttl: float | None = None`. `BudgetBook`, `SQLiteState` and `RedisState` set `features = frozenset({"meta", "strict", "windows"})`.
- Produces (every built-in backend):
  - `configure(scope, limit, period, *, mode: str | None = None, parent: str | None = None, ttl: float | None = None)`. `None` keeps the stored value (`"reserve"` / no parent / no TTL for a new scope). `parent=""` clears the parent. An unknown mode raises `ValueError`. The three-argument call is unchanged.
  - `meta(scope) -> ScopeMeta | None`, `None` when the scope is absent. Base `BudgetState.meta` returns `ScopeMeta()` if `has(scope)` else `None`.
  - `remove(scope)` also drops the metadata.
  - **TTL scopes** (runs): a scope with `ttl` is treated as absent, and deleted lazily, once `ttl` seconds pass without `configure`, `admit` or `settle` touching it. Each of those renews it.
- Layout:
  - **SQLite** adds `CREATE TABLE IF NOT EXISTS parry_scope_meta (scope TEXT PRIMARY KEY, mode TEXT, parent TEXT, ttl REAL, touched REAL)` to `_SCHEMA`, so a 1.1 file upgrades in place. `_load` honours TTL expiry.
  - **Redis** adds the hash `{p}m:<scope>` with fields `mode`, `parent`, `ttl`. `configure` KEYS become `b, scopes, m`. ARGV 4 is `mode` (`''` keeps), 5 is `parent_op` (`keep`/`clear`/`set`), 6 is `parent`, 7 is `ttl` (`''` for none). With a TTL the script skips `SADD {p}scopes` and sets `EXPIRE` on `b` and `m` **(builder call)**. New script `meta` (KEYS `b, m`) returns `{}` when `b` is absent, else `{mode, parent, ttl}` as text. `remove` also `DEL`s `{p}m:<scope>`.
  - **In process**, `_Scope` gains `mode`, `parent`, `ttl` and `touched` (monotonic).

- [ ] **Step 1: Tests** in `tests/test_scope_meta.py`, parametrised over `memory`/`sqlite` (and `redis` when `REDIS_URL` is set, as in the conformance test):
  - `test_mode_defaults_to_reserve`
  - `test_configure_without_mode_keeps_strict`
  - `test_invalid_mode_rejected`
  - `test_parent_set_and_clear`
  - `test_ttl_scope_expires_after_inactivity` (memory: patch `_budget.time.monotonic`; sqlite: patch `_backends.time.time`; redis: skip)
  - `test_activity_renews_ttl`
  - `test_remove_drops_meta`
  - `test_sqlite_1_1_file_gains_meta_table_in_place`: build a file with the 1.1 `_SCHEMA` text captured in the test, add a budget, open `SQLiteState`; status is unchanged and `meta` works.
  - `test_old_style_configure_call_still_works`
  - `test_lua_sources_moved_but_reexported`: `_backends._LUA_ADMIT is _lua._LUA_ADMIT`.
- [ ] **Step 2: Conformance.**
  - The README format gains: `configure` takes optional `mode` and `parent`; a new op `meta` with `scope` expects `{"mode", "parent"}` or null.
  - `replay` passes `mode`/`parent` only when the step has them.
  - Add both fixture names to `EXPECTED_CASES`.
  - `configure_meta_round_trips`: configure `org`, then `a` with mode strict and parent org. `meta a` gives strict/org. Configure `a` with no mode and it is still strict. `parent ""` makes the parent null.
- [ ] **Step 3: Implement.** Run `.venv/Scripts/python -c "import parry"`. Checkpoint.

### Task 4: Store layer: strict terms and admission windows in `admit`/`settle`

**Files:**
- Modify: `python/parry/_budget.py`, `python/parry/_backends.py`, `python/parry/_lua.py`, `docs/store-protocol.md`, `tests/test_store_conformance.py`, `tests/conformance/README.md`
- Create: `tests/test_strict_store.py`, `tests/conformance/strict_scope_uses_worst_case.json`, `tests/conformance/strict_unbounded_is_refused.json`, `tests/conformance/strictest_mode_in_chain_applies.json`

**Interfaces:**
- Consumes: Task 3 metadata.
- Produces (`_budget.py`):
  - `@dataclass(frozen=True) StrictTerms(need: float | None, hold: float)`. `need=None` means the call's output is unbounded.
  - `Rejection` gains `strict: bool = False`. `Admission` gains `strict: bool = False` and `windows: tuple[float, ...] = ()` (window start per entry of `scopes`).
  - `evaluate(..., unbounded: bool = False)` with the rule order exhausted → unpriced → **unbounded** (kind `"unbounded"`) → estimate.
- Produces (every built-in backend):
  - `admit(..., strict: StrictTerms | None = None)`. If `strict` is given and **any** found scope has mode `"strict"`, every scope is evaluated with `need = strict.need` (`unbounded=True` when it is `None`) and held at `strict.hold`, and the admission or rejection reports `strict=True`. Otherwise the v1 behaviour is unchanged.
  - `settle(charges, release=None, *, windows: Mapping[str, float] | None = None)`. A scope whose current window start (after rolling) is later than `windows[scope]` gets no charge, because its admitted window has closed. The hold is still released.
- Lua (all optional and trailing; 8-argument v1 calls behave exactly as before):
  - The prelude `load` also returns the window start as its 4th element.
  - `admit`: KEYS are the triples, then `n` meta keys `{p}m:<scope>`. ARGV 9 is the strict flag (`'1'`), 10 is `strict_need` (`''` for unbounded), 11 is `strict_hold`. An admit returns `{0, mask, strict('0'|'1'), start_1..start_n}` (`''` for an absent scope). A rejection returns `{1, mask, kind, index, committed, limit, strict}`. When a scope's meta has a TTL, the script `EXPIRE`s its `b`, `h`, `x`, `m` keys.
  - `settle`: after the `n` amounts come `n` window starts (`''` for none); TTL renewal as in `admit`.
- Docs: `docs/store-protocol.md` gains a section "v1 additions in parry 1.2". It documents `{p}m:<scope>`, `parry_scope_meta`, the `meta` script, the new optional ARGV and return elements, kind `unbounded`, TTL scopes, admission windows, and the mixed-fleet rule: strict and run guarantees need every worker on 1.2. Amend the "never change shape" sentence to "never change the meaning or position of existing arguments, returns, keys or columns". `test_protocol_doc_names_every_script_and_key` also checks `` `meta` `` and `{p}m:<scope>`.

- [ ] **Step 1: Tests** in `tests/test_strict_store.py`, parametrised over the backends as in Task 3:
  - `test_reserve_scope_ignores_strict_terms`
  - `test_strict_scope_admits_on_worst_case`: limit 1.0, need 0.1, strict need 2.0, so it is rejected with `kind == "estimate"` and `strict is True`.
  - `test_strict_unbounded_refused_kind_unbounded`
  - `test_strictest_mode_in_chain_applies`: `a` is reserve with limit 1.0, `b` is strict with no limit; admitting `[a, b]` with strict need 2.0 is rejected at `a`.
  - `test_strict_hold_amount_is_strict_hold`: `status(a)[2] == approx(strict.hold)`.
  - `test_admission_reports_window_starts`: `len(adm.windows) == len(adm.scopes)`.
  - `test_settle_after_window_roll_skips_charge`: memory and sqlite with patched clocks; period 60; admit, advance 61 s, settle 0.5 with windows. Spent in the new window is 0 and held is 0.
  - `test_settle_without_windows_keeps_v1_semantics`
  - `test_v1_admit_args_still_work_on_new_script`: Redis only; call `state._scripts["admit"]` with v1 KEYS/ARGV and expect a 2-element admit reply.
  - Fixtures: README gains optional `"strict": {"need": x|null, "hold": y}` on `admit`, optional `"strict"` in `expect`, and kind `unbounded`. `replay` builds `StrictTerms` from it. Add the names to `EXPECTED_CASES`.
- [ ] **Step 2: Implement** across `BudgetBook`, `SQLiteState` and `RedisState`, then update the doc. Checkpoint.

### Task 5: Guard: budget modes, strict worst case, injection, clamping, renewal, windows

**Files:**
- Modify: `python/parry/_guard.py`, `python/parry/_call.py`, `python/parry/_holds.py`, `python/parry/_adapters.py`, `python/parry/_errors.py`, `python/parry/_stats.py`, `python/parry/__init__.py`
- Create: `tests/test_budget_modes.py`

**Interfaces:**
- Consumes: Task 1 `Cost.limits`, Task 2 `set_pricing(max_output_tokens=)`, Tasks 3–4 store API.
- Produces:
  - `Parry(..., budget_mode: Literal["reserve", "strict"] = "reserve", clamp_max_tokens: bool = False)`. The `budget_mode` property's setter reconfigures `GLOBAL` with `mode=`. `"strict"` on a state without the `"strict"` feature raises `ValueError`.
  - `set_budget(scope, max_cost_usd, *, period=None, mode: Literal["reserve", "strict"] | None = None) -> Parry`. `None` keeps the stored mode. `mode=` on a state without `"meta"` raises `ValueError`.
  - `parry.UnboundedOutput(BudgetExceeded)` with `__init__(model: str, scope: str, spent_usd: float, limit_usd: float)`. The message names the model, says to pass `max_tokens` or `guard.set_pricing(model, ..., max_output_tokens=...)`, and shows `GLOBAL` as `max_cost_usd`. Add it to `__all__`.
  - `Adapter.max_tokens_param: str | None = None`:
    - `OpenAIChat`: `"max_completion_tokens"` when `provider == "openai"`, else `"max_tokens"`. This covers groq, together and mistral through subclasses and `openai_shaped_adapter`.
    - `OpenAIResponses`: `"max_output_tokens"`.
    - `AnthropicMessages`: `"max_tokens"`.
    - Google, Ollama and Cohere: `None` **(builder call)**.
  - `_Call.strict_output_tokens() -> int | None`:
    1. If `_max_tokens()` is set, use it.
    2. Otherwise, with `adapter.max_tokens_param` set and `limits(model)` giving `max_out`, use `max(1, min(max_out, ctx - prompt))` (just `max_out` when `ctx` is `None`).
    3. Otherwise `None` (unbounded).
  - `_Call.reserve_output_tokens() -> int` is today's rule: `max_tokens`, else `budget_default_output_tokens`, else 0 when `budget_reserve_output` is False.
  - `Parry._admit(scope, model, prompt_tokens, max_output, *, strict_output: int | None = None, offer_strict: bool = False, clampable: bool = False) -> _Hold | None`. The positional form is unchanged. With `offer_strict` and the `"strict"` feature, it passes `StrictTerms(need=hold=cost(prompt, strict_output) or None)`.
  - `_Hold` gains `strict: bool`, `windows: dict[str, float]`, `out_tokens: int`, `clamped_to: int | None` and `renew(now: float) -> None`. `renew` calls `state.resize(hold_id, amount)` at most once per `state.hold_ttl / 3` seconds and does nothing when `hold_ttl` is `None`. `_Hold.settle` passes `windows=` when the state has `"windows"`.
  - Counter `"clamped"` maps to `ParryStats.clamped_requests: int = 0`. `CallEvent.clamped_max_tokens: int | None = None`.
- Behaviour:
  1. `_Call.admit()` passes reserve terms and strict terms. If `hold.strict` is set and the request had no `max_tokens`, it injects `kwargs[adapter.max_tokens_param] = strict_output` before sending.
  2. **Clamping** (`clamp_max_tokens=True`, strict applied, rejection kind `"estimate"`, `max_tokens_param` known):
     - `headroom = min(lim - spent - held)` over the chain's limited scopes (from `status()`).
     - `affordable = floor((headroom - cost(prompt, 0)) / per_output_token)`.
     - If `affordable >= _CLAMP_MIN_TOKENS = 16` **(builder call)**, re-admit once with `strict_output=affordable`, set the request's max-tokens key (the one the user set, else `max_tokens_param`) and count `"clamped"`. Otherwise raise the original rejection.
     - Clamping acts only where strict applies **(builder call)**.
  3. `account_unread()` charges `UsageDetail(prompt, hold.out_tokens if hold else reserve_output_tokens())`.
  4. `stream_probe` calls `hold.renew(time.monotonic())` before its sampling early-return. `_stream_on_feed` returns the probe whenever a budget applies; the mid-stream check inside it still obeys `enforce_stream_budget`.
  5. A rejection of kind `"unbounded"` raises `UnboundedOutput`; `_reject` maps it.

- [ ] **Step 1: Tests** in `tests/test_budget_modes.py`, using `priced_guard`/`chat`/`message` from conftest and `set_pricing(..., max_output_tokens=...)`:
  - `test_default_mode_is_reserve`: `Parry().budget_mode == "reserve"`; a call without `max_tokens` holds `budget_default_output_tokens`.
  - `test_strict_refuses_when_worst_case_does_not_fit`: `max_output_tokens=100` at $1000/M is $0.1 worst case; `max_cost_usd=0.05` strict raises `BudgetExceeded` and `mock.count("/chat/completions") == 0`.
  - `test_strict_injects_max_tokens`: `mock.requests[-1]["body"]["max_completion_tokens"] == 50`.
  - `test_responses_injection_uses_max_output_tokens`
  - `test_strict_worst_case_is_min_of_max_output_and_context_left`: monkeypatch `_Call.prompt_tokens` to return 1000; context 1030 and max_out 4096 give 30.
  - `test_strict_unbounded_model_without_max_tokens_is_refused`: raises `parry.UnboundedOutput`, which is an instance of `BudgetExceeded`; count is 0.
  - `test_strict_unbounded_model_with_max_tokens_is_admitted`
  - `test_scope_mode_strict_applies_under_reserve_guard`
  - `test_set_budget_without_mode_keeps_strict`
  - `test_clamp_lowers_max_tokens_to_what_budget_affords`: budget 0.03, $0.001 per output token, input free, max_out 100. The body has `max_completion_tokens == 30` and `stats.clamped_requests == 1`.
  - `test_clamp_off_by_default_refuses`
  - `test_clamp_refuses_below_minimum`
  - `test_account_unread_charges_hold_worst_case_without_max_tokens`: `budget_default_output_tokens=10` charges `0.01`.
  - `test_hold_renew_throttled_to_a_third_of_ttl`: a fake state with `hold_ttl=30` records `resize` calls; renewals at t=0 and t=5 make 1 call, at t=11 make 2.
  - `test_late_settle_bills_admission_window`: `BudgetBook` with patched monotonic; `guard._admit(...)`, advance past the period, `hold.settle({...})`, then `budget_remaining` is the full limit.
  - `test_custom_state_without_strict_feature_rejects_strict_mode`: `ValueError`.
- [ ] **Step 2: Implement.** Run `.venv/Scripts/python -c "import parry"`. Checkpoint.

### Task 6: Nested budgets: static parents, runs, join across processes

**Files:**
- Create: `python/parry/_runs.py`, `tests/test_nested_budgets.py`
- Modify: `python/parry/_guard.py`, `python/parry/__init__.py`

**Interfaces:**
- Consumes: Task 3 `configure(parent=, ttl=)` and `meta()`, Task 5 `set_budget(mode=)`.
- Produces (`_runs.py`):
  - `RUN_PREFIX = "run:"`, `MAX_CHAIN_DEPTH = 8`, `META_TTL = 5.0` **(builder calls)**.
  - `class _ChainCache` with `chain(state, scope) -> tuple[str, ...]` (scope first, then parents; it stops on a repeat or at depth), `is_strict(state, scope) -> bool` and `invalidate()`. Entries live `META_TTL` seconds on shared states and are not cached in process.
  - `class Run`:
    - Attributes `id: str` (uuid4 hex), `scope: str` (`f"run:{id}"`), `budget: float | None`, `parent: str | None`.
    - Properties `spent -> float` and `remaining -> float | None`.
    - `__enter__`/`__exit__`/`__aenter__`/`__aexit__` set and reset the guard's scope `ContextVar`.
- Produces (`Parry`):
  - `set_budget(scope, max_cost_usd, *, period=None, mode=None, parent: str | None = None)`. `parent` must already be configured, must differ from `scope`, and must not create a cycle (walk `meta()` uncached up to `MAX_CHAIN_DEPTH`). The error is `ValueError("parry: budget parent cycle: a -> org -> a")`. `parent=""` clears the link. Setting a parent invalidates the chain cache.
  - `run(budget: float | None = None, *, join: str | None = None, ttl: float | None = None) -> Run`:
    - A new run is configured with `limit=budget`, `period=None`, `parent=` the active scope if it has a budget (else none) and `ttl=ttl or self.run_ttl`.
    - `join=` re-enters `run:<join>` and raises `ValueError` if it is absent or expired. Passing both `budget` and `join` raises `ValueError`.
    - A run is a ceiling: nothing is set aside when it opens.
  - `Parry(..., run_ttl: float = 3600.0)`; a value ≤ 0 raises `ValueError`.
  - `_budget_scopes(scope)` returns `[*chain(scope), GLOBAL?]` with today's GLOBAL rule. With no parents this equals 1.1 output, so nested `guard.scope()` still replaces the outer scope.
  - Export `parry.Run`.
- Atomicity: admit, settle, `check`, `reserve_tool` and `record_tool` already pass `_budget_scopes()` to one backend call, so the whole chain is checked and charged in one transaction or script. No new code is needed beyond the chain; the test proves it.

- [ ] **Step 1: Tests** in `tests/test_nested_budgets.py` (priced mock calls at $0.005 each):
  - `test_scope_without_parent_unchanged`
  - `test_parent_chain_charges_every_level`
  - `test_parent_refuses_when_child_has_room`
  - `test_parent_cycle_rejected`
  - `test_unknown_parent_rejected`
  - `test_parent_depth_capped`
  - `test_parent_link_visible_to_second_guard_on_shared_state`: two guards on one SQLite file, with `META_TTL` monkeypatched to 0.
  - `test_run_is_a_ceiling_not_a_carve_out`: parent 0.01, two runs of 0.008 each; after the first spends 0.005, the second refuses its second call.
  - `test_run_inside_run_nests`
  - `test_run_id_join_from_second_guard`: on shared SQLite, both guards' spend lands in one run.
  - `test_join_unknown_run_raises`
  - `test_join_with_budget_rejected`
  - `test_run_expires_after_ttl`: patched clock.
  - `test_async_run_context_manager`
  - `test_chain_admit_is_atomic_under_concurrency`: 16 threads, strict parent 0.02, `max_tokens=5` so worst = actual; the mock's served count × 0.005 ≤ 0.02.
- [ ] **Step 2: Implement.** Run `.venv/Scripts/python -c "import parry"`. Checkpoint.

### Task 7: Exact token counts near limits (`exact_tokens="near_limit"`)

**Files:**
- Create: `python/parry/_exact.py`, `tests/test_exact_tokens.py`
- Modify: `python/parry/_guard.py`, `python/parry/_call.py`, `python/parry/_stats.py`, `tests/conftest.py`

**Interfaces:**
- Consumes: Task 5 `_Call.admit`, Task 6 `_ChainCache.is_strict` and `chain`.
- Produces (`_exact.py`):
  - `EXACT_MARGIN = 0.2` **(builder call: 20%)**.
  - `wants_exact(kwargs) -> bool` is True when `tools` is present, or when any message content part has `type` in `{"image", "image_url", "input_image", "file", "input_file", "document"}`.
  - `class TokenCounter(max_entries: int = 1024)` is an LRU keyed by `Cache.make_key(f"count:{provider}:{model}", payload_json)`. It has `count(call) -> int | None` and `async count_async(call) -> int | None`.
  - Dispatch, run under `_state.bypassed` so nothing is metered:
    - Anthropic `messages` / `beta.messages`: `client.messages.count_tokens(**subset).input_tokens`, with the subset keys `model, messages, system, tools, tool_choice, thinking`.
    - OpenAI Responses: `client.responses.input_tokens.count(**subset).input_tokens` when the SDK has that resource, else `None`.
    - OpenAI Chat: only when every message content is a string and there are no tools; map to Responses `input=[{"role", "content"}]`.
    - Every other provider: `None`.
  - Any exception gives `None`, logged once per provider at DEBUG.
- Produces (guard and call):
  - `Parry(..., exact_tokens: Literal["near_limit"] | None = None)`; other values raise `ValueError`.
  - The guard counts exactly when (`exact_tokens == "near_limit"` or the call's chain is strict) **and** (`wants_exact(kwargs)` or near-limit).
  - Near-limit means one of:
    - some limited scope in the chain has `spent + held + worst_cost >= limit * (1 - EXACT_MARGIN)`, or
    - the model's `tokens_per_minute` is set and `prompt + max_out >= tpm * (1 - EXACT_MARGIN)` **(builder call)**.
  - A count replaces `call._prompt_tokens` and counts `"exact_counts"`, which maps to `ParryStats.exact_token_counts: int = 0`.
  - `_Call.admit_async()` awaits `count_async`, and `_invoke_async` calls it.
- Mock server: `MockState.count_tokens: int = 7`. Routes `/v1/messages/count_tokens` reply `{"input_tokens": n}` and `/v1/responses/input_tokens` replies `{"object": "response.input_tokens", "input_tokens": n}`, checked before the existing `/messages` and `/responses` routes.

- [ ] **Step 1: Tests** in `tests/test_exact_tokens.py`:
  - `test_off_by_default_never_calls_count_endpoint`
  - `test_near_limit_exact_count_refuses_what_estimate_allowed`: `count_tokens=1_000_000` with a priced input and a small budget raises `BudgetExceeded`; count endpoint 1, messages 0.
  - `test_far_from_limit_skips_counting`
  - `test_tools_trigger_exact_counting_even_far_from_limit`
  - `test_counts_cached_by_payload_hash`: `cache=False`, two identical calls, count endpoint hit once.
  - `test_count_endpoint_failure_falls_back_to_local_estimate`: `failures.append(500)`; the call succeeds.
  - `test_strict_mode_turns_on_near_limit_automatically`
  - `test_openai_responses_uses_input_tokens_endpoint`: skipped when the SDK lacks `responses.input_tokens`.
  - `test_async_anthropic_counts_with_async_client`
  - `test_stats_count_exact_calls`
- [ ] **Step 2: Implement.** Run `.venv/Scripts/python -c "import parry"`. Checkpoint.

### Task 8: Failure paths: tests and fixes

**Files:**
- Create: `tests/test_failure_paths.py`
- Modify: `python/parry/_call.py`, `python/parry/_adapters.py`, `python/parry/_guard.py`, `python/parry/_errors_classify.py`, `tests/conftest.py`

**Interfaces:**
- Consumes: Task 5 `_Hold.out_tokens` and `hold.strict`.
- Produces:
  - `_errors_classify.maybe_billed(exc) -> bool` is True for timeouts: the class name contains `"Timeout"` (`APITimeoutError`, `ReadTimeout`).
  - `_Call.account_attempt(exc) -> None` records an estimated ledger row for a failed attempt the provider may have billed, and charges it without releasing the hold. Reserve mode charges `UsageDetail(prompt, 0)`; strict charges `UsageDetail(prompt, hold.out_tokens)` **(builder call)**. `_send` / `_send_async` call it before deciding to retry or raise.
- Mock server additions to `MockState`:
  - `delays: deque` (per-request delay, popped first).
  - `stream_cut_after: int | None` (close the SSE after N events).
  - `response_status: str = "completed"` (Responses; `"incomplete"` also sets `incomplete_details` and emits `response.incomplete` when streaming).
  - `cache_write_tokens: int = 0` and `cache_read_tokens: int = 0` (Anthropic usage fields in `message_start` and non-stream).
  - `delta_usage_full: bool = False` (the `message_delta` usage also carries `input_tokens` but no cache fields, as newer servers send).
- Fixes (implement them even though the tests won't run until Task 12; each is a confirmed gap from reading the code):
  1. `_Call._on_stream_done`: when `acc.complete` is False, set `output = max(detail.output, count_tokens(acc.output_text(), model))` and `estimated=True`. Today an interrupted Anthropic stream bills the `output_tokens: 1` from `message_start`.
  2. `_AnthropicAccumulator.feed` on `message_delta`: merge usage so cache fields absent from the delta keep their `message_start` values, instead of being zeroed by `usage_detail_from`.
  3. Timed-out attempts are charged via `account_attempt` (above).

- [ ] **Step 1: Tests** in `tests/test_failure_paths.py`:
  - `test_interrupted_openai_stream_bills_output_seen_so_far`: read 2 chunks, `close()`; cost > 0; `budget_remaining` is back to `limit - cost` (hold released).
  - `test_interrupted_anthropic_stream_bills_streamed_text_not_start_usage`: cost > the cost of 1 output token.
  - `test_incomplete_responses_result_is_billed_and_not_cached`: a second identical call reaches the server (count 2).
  - `test_incomplete_responses_stream_is_billed`
  - `test_timed_out_attempt_then_success_charges_both`: `delays=[0.5]` with client `timeout=0.1`; `stats.estimated_requests == 1`; total = prompt estimate + real cost.
  - `test_timed_out_attempt_strict_charges_worst_case`
  - `test_retried_5xx_charges_once`: `failures=[500]`; one charge.
  - `test_anthropic_cache_write_tokens_billed_at_write_rate`: `cache_write_tokens=1000`; cost equals `Cost.compute_tiered(..., cache_write_5m_tokens=1000)`.
  - `test_anthropic_stream_cache_writes_match_non_stream`: with `delta_usage_full=True`, the stream cost equals the non-stream cost.
  - `test_anthropic_1h_cache_write_tier`
- [ ] **Step 2: Implement the fixes.** Checkpoint.

### Task 9: Loop breaker (`guard.set_circuit`, `parry.LoopDetected`)

**Files:**
- Create: `python/parry/_circuit.py`, `tests/test_circuit.py`
- Modify: `python/parry/_guard.py`, `python/parry/_errors.py`, `python/parry/_stats.py`, `python/parry/__init__.py`

**Interfaces:**
- Produces:
  - `parry.LoopDetected(ParryError)` with `__init__(scope: str | None, reason: Literal["identical_calls", "consecutive_errors"], count: int, limit: int)`. It is not a `BudgetExceeded`. Add it to `__all__`.
  - `Parry.set_circuit(scope: str | None = None, *, max_identical_calls: int | None = None, max_consecutive_errors: int | None = None, window: float = 300.0, cooldown: float = 60.0) -> Parry`. `scope=None` sets the default rule for every scope without its own rule. Limits must be ≥ 1, else `ValueError`.
  - `remove_circuit(scope=None) -> bool` and `reset_circuit(scope=None) -> None`.
  - `_circuit.Circuits` with `before(scope, key: str | None)` (raises), `on_error(scope)` and `on_success(scope)`. It is in-process only **(builder call)**, uses `time.monotonic`, and tracks at most 10,000 keys per scope (LRU).
  - Counter `"loops_detected"` maps to `ParryStats.loops_detected: int = 0`.
- Semantics:
  - The identity key is `Cache.make_key(f"loop:{provider}:{endpoint}", payload_json)`; with no payload there is no identity check.
  - The check runs in `_invoke`, `_invoke_async` and `_invoke_stream_helper` after `_count("requests")` and before the cache lookup, so cache hits count.
  - The (max+1)-th identical call inside `window` raises.
  - A provider exception (not a `ParryError`) that ends a call counts as an error; success resets the count. At `max_consecutive_errors` the circuit opens for `cooldown`, then lets one call through (half-open): success closes it, failure reopens it.

- [ ] **Step 1: Tests** in `tests/test_circuit.py`:
  - `test_no_circuit_by_default`
  - `test_identical_calls_trip_after_limit`: max 3, `cache=False`; the 4th raises `LoopDetected` and `mock.count == 3`.
  - `test_identical_window_slides`: patch `_circuit.time.monotonic`.
  - `test_different_payloads_do_not_trip`
  - `test_cache_hits_count_toward_identical_calls`
  - `test_consecutive_errors_trip_and_cooldown_half_opens`
  - `test_success_resets_error_count`
  - `test_per_scope_rule_overrides_default`
  - `test_loop_detected_is_parry_error_not_budget_exceeded`
  - `test_reset_circuit`
  - `test_budget_rejections_are_not_errors`
- [ ] **Step 2: Implement.** Run `.venv/Scripts/python -c "import parry"`. Checkpoint.

### Task 10: Concurrency benchmark (item 15)

**Files:**
- Create: `benches/budget_bench.py`, `tests/test_budget_bench.py`
- Modify: `.github/workflows/ci.yml` (the `bench` job also runs `python benches/budget_bench.py --workers 32 --calls 20 | tee -a "$GITHUB_STEP_SUMMARY"`)

**Interfaces:**
- Produces:
  - `@dataclass BenchResult(name, mode, workers, calls, admitted, refused, billed_usd, limit_usd, overshoot_usd, overshoot_pct)`.
  - `run_parry(*, workers: int, calls: int, limit: float, mode: Literal["reserve", "strict"], state: Literal["sqlite", "redis"] = "sqlite", processes: bool = False, latency: float = 0.02, prompt_error: float = 0.0, seed: int = 1234, tmp: Path | None = None) -> BenchResult`.
  - `run_competitors(...) -> list[BenchResult | str]` returns a skip message string per missing competitor.
  - `main(argv) -> int` with flags `--workers --calls --limit --processes --redis URL --json PATH --update-docs`.
- Harness:
  - The real OpenAI SDK runs over an `httpx.MockTransport` (no network).
  - The mock bills `prompt = estimate_tokens(body) × (1 + prompt_error)` and `completion = rng.randint(100, 2000)` with a per-worker `random.Random(seed + i)`, sleeps `latency`, and keeps its own lock-protected tally. The **provider's tally**, not parry's ledger, measures spend.
  - Model `bench-model` is priced 1.0/10.0 per million with `max_output_tokens=2000` and `context_window=128000`. Requests set no `max_tokens`. One budget is shared through `state=` (a tmp SQLite file, or Redis when `--redis` is given). Threads by default; `--processes` uses `multiprocessing` spawn.
  - The table rows are reserve, strict, and strict with `prompt_error=0.1` (the published residual).
  - **Competitors, measured only if installed:**
    - Pydantic AI runs if `importlib.util.find_spec("pydantic_ai")` finds it and it exposes `SpendLimits`, using its offline `FunctionModel` with the same token draws. Otherwise print `skipped: pydantic-ai not installed` (or `... has no SpendLimits`).
    - LiteLLM runs only if `LITELLM_PROXY_URL` is set; otherwise print `skipped: set LITELLM_PROXY_URL to a local LiteLLM proxy`.
  - `--update-docs` rewrites `<!-- BUDGET-BENCH:START -->…<!-- BUDGET-BENCH:END -->` in `docs/budget-correctness.md`. The output ends with an environment line and the seed.

- [ ] **Step 1: Tests** in `tests/test_budget_bench.py`. Load the module by path; `pytest.importorskip("openai")`.
  - `test_strict_never_overshoots_small_run`: workers 8, calls 10, latency 0; `overshoot_usd <= 1e-9`.
  - `test_reserve_overshoot_bounded_by_one_output_per_worker`: `overshoot_usd <= 8 * 2000 * 10e-6`.
  - `test_competitor_missing_is_skipped_with_message`: monkeypatch `find_spec` to return `None`; `capsys` shows `skipped: pydantic-ai not installed`.
  - `test_same_seed_same_result`
- [ ] **Step 2: Implement.** Checkpoint.

### Task 11: Docs, CHANGELOG, version 1.2.0

**Files:**
- Create: `docs/budget-correctness.md`
- Modify: `docs/configuration.md`, `docs/recipes.md`, `docs/architecture.md`, `docs/integrations.md` (callbacks: modes apply; no injection through callbacks), `README.md`, `COMPATIBILITY.md`, `ROADMAP.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `pyproject.toml`, `Cargo.toml`, `Cargo.lock` (the `parry-native` entry), `python/parry/_version.py`

**Interfaces:**
- `docs/budget-correctness.md` states each bound exactly, names the test that pins it, and holds the bench markers:
  - **reserve**: overshoot ≤ one call's output per concurrent call.
  - **strict**: never over the limit, except prompt-count error. Known exceptions until 1.3: SDK-internal retries, `with_streaming_response` usage, and providers without a count endpoint.
  - Mixed-fleet caveat, window-of-admission, run ceilings, the `META_TTL` propagation delay.
- `docs/configuration.md` gets a row per new option: `budget_mode`, `clamp_max_tokens`, `exact_tokens`, `run_ttl`, `pricing_refresh`, `pricing_cache`, `PARRY_PRICING`. It also documents `set_budget(mode=, parent=)`, `run()`, `set_circuit()`, `load_pricing()`, `set_pricing(max_output_tokens=, context_window=)`, and the new errors and stats fields.
- `docs/recipes.md` adds an agent run budget and a Celery sub-agent with `guard.run(join=run.id)`.
- README: edit only the "Budget limits" bullet and the configuration block (mode, parents, runs); repositioning waits for Phase 4.
- CONTRIBUTING: the release step names `python/parry/_version.py`, the real version file.
- CHANGELOG: move *Unreleased* under `## [1.2.0] - <today>`, with Added / Changed / Fixed:
  - Changed: `account_unread` now charges the default output when `max_tokens` is absent; timed-out attempts are charged.
  - Fixed: interrupted Anthropic streams, cache-write merge.
- Version: `1.2.0` in the four version files.
- [ ] Write it. Checkpoint.

### Task 12: Rebuild, run everything, fix failures

- [ ] **Step 1:** `.venv/Scripts/python -m maturin develop --release`. If the venv lacks maturin: `.venv/Scripts/python -m pip install maturin` first.
- [ ] **Step 2:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.
- [ ] **Step 3:** `.venv/Scripts/python -m pytest -q`. Expected: the 1.1 totals plus every test added above, all passing (Redis cases skip without `REDIS_URL`).
- [ ] **Step 4:** `uvx ruff check python tests benches examples scripts` and `uvx ruff format --check python tests benches examples scripts`.
- [ ] **Step 5:** Fix every failure at its root, without loosening assertions or editing conformance fixtures to fit a backend. Rerun Steps 2–4 until all pass.
- [ ] **Step 6:** `.venv/Scripts/python benches/budget_bench.py --workers 32 --calls 20 --update-docs`, and check that the strict rows show 0 overshoot at `prompt_error=0`.
- [ ] **Step 7:** Checkpoint (no commit). Report the test totals, ruff results and bench table to the owner.
