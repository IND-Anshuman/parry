# Security policy

## Supported versions

Security fixes go into the latest release. Please upgrade to it before reporting.

| Version | Supported |
| ------- | --------- |
| 1.1.x   | Yes       |
| < 1.1   | No        |

## Reporting a vulnerability

Please don't open a public issue for a security problem.

Report it privately through GitHub instead: open the repository's **Security** tab and choose **Report a vulnerability**. Include:

- the parry version (`python -c "import parry; print(parry.__version__)"`), your Python version, and the provider SDK and its version;
- the `Parry(...)` options and `state=` / cache backend in use;
- the smallest code that shows the problem, and what you expected instead.

I aim to acknowledge a report within 7 days and to agree a disclosure date with you once a fix is ready. Reporters are credited in the release notes unless they'd rather not be.

## What counts as a security issue

parry runs inside your process and sits between your code and the provider SDKs it hooks (OpenAI, Anthropic, Google Gen AI, Mistral, Cohere, Groq, Together and Ollama, plus AWS Bedrock through its integration), so these are in scope:

- The cache returning a stored response for a different request, or across cache partitions or scopes.
- A way around `max_cost_usd`, scoped budgets or rate limits that a caller can trigger without changing parry's configuration, for example through an SDK method or response mode that skips the guard.
- API keys, including rotated keys, ending up in the cache, the ledger, logs, stats or shared state.
- PII redaction letting a matched value into the persistent cache.
- Loading a cached entry into anything other than an allow-listed SDK response class, or other problems in how cached data or shared state is read back from SQLite or Redis.
- Bugs in the Rust core that can crash or corrupt the host process from untrusted input, such as a request or response body.

Out of scope:

- Problems in the provider SDKs, LangChain or LlamaIndex themselves (report those upstream).
- Setups where an attacker already controls your Redis server, the SQLite files parry uses, or your Python process.
- Spend that parry reports as an estimate (for example a response body it can't read, charged at its worst case) being higher than what the provider actually billed.

## Release integrity

Releases are built from this repository by GitHub Actions, only after the full CI suite passes on the released commit, and published to PyPI through Trusted Publishing. Every file on PyPI therefore carries an attestation linking it to the workflow run that built it; you can see it under each file on the project's PyPI page. The workflows pin every third-party action to a full commit SHA.

## Verifying a release

Each release is built by the `Release` workflow, which signs build provenance for every wheel and the sdist with GitHub's artifact attestations. To check that a file you downloaded came from this repository's workflow, install the [GitHub CLI](https://cli.github.com/) and run:

```bash
gh attestation verify <wheel-file> --repo IND-Anshuman/parry
```

Replace `<wheel-file>` with the path to the downloaded `.whl` or `.tar.gz` file. The command fails if the file was not built and signed by a workflow in `IND-Anshuman/parry`.

PyPI also publishes a PEP 740 attestation for each file. You can see it in the provenance panel next to the file on the project's [files page](https://pypi.org/project/llm-parry/#files). The `gh attestation verify` command checks the GitHub build-provenance attestation, while the PyPI provenance panel shows the separate PEP 740 attestation that PyPI stores.
