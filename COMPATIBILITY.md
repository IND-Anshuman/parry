# Compatibility policy

This page says what parry supports and how its versions change.

## Python

Python 3.10 to 3.14. Wheels are `abi3`, so one wheel per platform covers every
supported Python version. CI runs the test suite on each of them on Linux,
macOS and Windows.

## Provider SDKs

parry has no required dependencies. It hooks the SDKs you already have
installed.

### OpenAI and Anthropic

| SDK | Minimum | Tested in CI |
|---|---|---|
| `openai` | `>=1.40` | the minimum (1.40.0) and the newest release |
| `anthropic` | `>=0.40` | the minimum (0.40.0) and the newest release |

The `sdk-compat` CI job runs the test suite, except the LangChain and
LlamaIndex tests, against openai 1.40.0 and anthropic 0.40.0. The main test job
runs against the newest releases. A change in either SDK that breaks a hook
makes the next CI run fail.

Two caveats for old versions:

- **openai before 1.55.3 needs `httpx<0.28`.** Those versions pass httpx a
  `proxies` argument that httpx 0.28 removed. openai did not cap httpx for
  those versions. The floor row in CI pins `httpx<0.28`. If you run an old
  openai, pin it yourself.
- **The OpenAI Responses API needs openai 1.66 or later.** It does not exist in
  older versions of the SDK.

### Tested with

The `sdk-matrix` CI job drives each of these through its real SDK against a mock
server. The versions below passed, as of release 1.1. They are the versions
parry was **tested with**, not minimums, and parry does not declare a lower
bound for them. The openai and anthropic floors are covered above.

| SDK | Tested with (as of release 1.1) |
|---|---|
| `openai` | 3.40.0 |
| `anthropic` | 2.3.0 |
| `groq` | 1.7.0 |
| `together` | 3.7.0 |
| `mistralai` | 3.11.0 |
| `google-genai` | 3.9.0 |
| `ollama` | 0.6.5 |
| `cohere` | 7.3.2 |
| `boto3` | 1.44.23 |

AWS Bedrock is supported for `converse`, through
`parry.integrations.bedrock.guard`. `converse_stream` is not guarded in this
release.

LangChain and LlamaIndex work through `install()`, which covers the OpenAI and
Anthropic SDKs they call, and through their callback handlers.

## Versioning

parry follows [semantic versioning](https://semver.org/).

- A **patch** release fixes bugs.
- A **minor** release adds features and fixes bugs without breaking documented
  behaviour. A fix can change behaviour that was wrong. The changelog lists
  every such change.
- A **major** release may make breaking changes.

## Deprecations

A deprecated feature raises a `DeprecationWarning` for at least one minor
release before it is removed. Removal happens only in a major release.

## Store protocol

The format that workers use to share budgets and rate limits through
`Parry(state="sqlite:///..." | "redis://...")` is **store protocol v1**. It is
documented in [docs/store-protocol.md](docs/store-protocol.md) and holds for all
of 1.x.

The mixed-fleet rule, from that document:

> Within parry 1.x, a new feature that needs shared state adds new keys or
> tables next to the v1 ones. It stays inactive until someone configures it. A
> worker that doesn't know the feature ignores the new keys and keeps v1
> behaviour. The v1 keys, scripts and tables below (listed in the store
> protocol) never change shape.

The same document adds the catch: a guarantee that depends on a new feature
holds only when every worker sharing the store has been upgraded, because an
old worker doesn't enforce what it doesn't know about. To make this visible,
each worker writes a heartbeat to the store and logs a warning when it sees a
worker with an older parry `major.minor`. Workers older than 1.1 write no
heartbeat, so they are not detected.

Release 1.2 follows this rule. Scope modes, parents and runs live in new
`{p}m:<scope>` keys and a new `parry_scope_meta` table, and the `admit` and
`settle` scripts take optional trailing arguments, so a 1.1 worker keeps
working on a store that 1.2 workers use. What it can't do is enforce them: it
admits every call as `reserve` and ignores parents. A strict budget therefore
holds only when every worker on the store runs 1.2 or later. The new SQLite
table is created in place when a 1.2 worker opens a 1.1 file. See
[docs/budget-correctness.md](docs/budget-correctness.md).

## Public API in 1.2

Every name in `parry.__all__` keeps its signature. New parameters are
keyword-only and default to the 1.1 behaviour. The new public names are
`parry.UnboundedOutput` (a `BudgetExceeded`), `parry.LoopDetected` and
`parry.Run`. Third-party `BudgetState` subclasses keep working: the guard uses a
new capability only when the state lists it in `features`.

## Maturity

Beta, matching the `Development Status :: 4 - Beta` classifier in
`pyproject.toml`. Beta reflects the project's age and size, and the
compatibility rules on this page still hold. They apply to all 1.x releases.
See [ROADMAP.md](ROADMAP.md) for what is planned.
