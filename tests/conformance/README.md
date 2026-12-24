# Store conformance fixtures

Each `*.json` file is one scripted scenario for a parry state store (protocol
v1, see `docs/store-protocol.md`). They are language-neutral: any
implementation of the store, in any language, can replay them. The file name
(without `.json`) equals the `name` field.

## Format

```json
{
  "name": "holds_count_as_committed",
  "purpose": "One sentence on what the case pins down.",
  "steps": [ ... ]
}
```

A fresh, empty store is used for every case. Steps run in order. A step is an
object with an `op` and that op's arguments.

| `op` | Arguments | Expectation |
|---|---|---|
| `configure` | `scope`, `limit` (number or null), `period` (seconds or null), optional `mode` (`reserve` or `strict`), optional `parent` (a scope name, or `""` to clear it) | none |
| `meta` | `scope` | `expect`: `{"mode", "parent"}`, or null if the scope does not exist |
| `remove` | `scope` | `expect`: true if the scope existed |
| `admit` | `scopes`, `need`, optional `hold`, `charge`, `unpriced`, `exhausted_check`, `as`, `strict` (`{"need": number or null, "hold": number}`) | `expect`: `{"rejection", "held", "scopes"}` and optionally `"strict"` (true or false) |
| `check` | `scopes`, `need`, `hold` (a name from `as`, or null) | `expect`: `{"rejection"}` |
| `resize` | `hold` (a name), `amount` | none |
| `settle` | `charges` (scope to amount), optional `hold` (a name to release) | none |
| `release` | `hold` (a name) | none |
| `reset` | none | none |
| `status` | `scope` | `expect`: `[limit, spent, held]`, or null if the scope does not exist |

Defaults: `hold` and `charge` are `0.0`, `unpriced` is false,
`exhausted_check` is true.

A `configure` step passes `mode` and `parent` only when the step has them. A
key left out means "keep the stored value", which is `reserve` and no parent
for a new scope. `meta` reports `parent` as null when there is none.

`as` names the hold an `admit` created. Later steps refer to it as
`"hold": "<name>"`. The real hold id is up to the store and never appears in a
fixture. `held` in an `admit` expectation says whether a hold id was returned.

A `rejection` is null, or `{"scope", "kind", "committed", "limit"}` with
`kind` one of `exhausted`, `unpriced`, `unbounded`, `estimate`. `scopes` in an `admit`
expectation is the list of requested scopes that exist, in request order,
without duplicates. It is reported on a rejection too.

`strict` on an `admit` step gives the strict terms: `need` is the worst-case
cost, or null when the call's output is unbounded, and `hold` is the amount to
hold. They apply only if some existing scope in `scopes` has mode `strict`;
then every scope is checked against `need` and held at `hold`, and `strict` in
the expectation is true. Without a `strict` key the step passes no strict terms.
With an expectation `strict`, the replay also checks that the rejection, if any,
reports the same flag. The rule order is exhausted, unpriced, unbounded,
estimate.

Numbers compare with an absolute tolerance of `1e-9`. Redis adds floats with
`HINCRBYFLOAT` and Python adds them natively, so the last digits can differ.
Fixture amounts at a decision boundary are powers of two (0.25, 0.5, 1.0) so
that no backend rounds across a limit.

## What the fixtures leave out

They avoid time. No period rolls, no hold-lease expiry and no scope TTL expiry, and so no admission-window checks on `settle`, because Redis reads
its clock with `redis.call('TIME')` and a test cannot fake it. Every `period`
is null. Those behaviours stay covered by the clock-patched tests in
`tests/test_budget.py`, `tests/test_scope_meta.py`, `tests/test_strict_store.py`, `tests/test_shared_state.py` and
`tests/test_redis_state.py`. Rate limiting (`acquire`) is not covered either:
the in-process reference does not implement it.

## Running them

`tests/test_store_conformance.py` replays every fixture against each backend:
`BudgetBook`, `SQLiteState`, and `RedisState` when `REDIS_URL` is set (it uses a
random key prefix and deletes its keys afterwards).

```
python -m pytest tests/test_store_conformance.py -q
REDIS_URL=redis://localhost:6379/0 python -m pytest tests/test_store_conformance.py -q
```

Expected values come from running each case against `BudgetBook`, the
reference implementation, and checking them by hand against the three-step
rule in `parry._budget.evaluate`. If a backend disagrees, the backend is wrong,
not the fixture.
