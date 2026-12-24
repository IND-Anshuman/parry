"""What 1.5 warns about, and how the cache is split between tenants."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings

import pytest
from conftest import chat

import parry
from parry._adapters import (
    ANTHROPIC_MESSAGES,
    COHERE_CHAT,
    GOOGLE_GENAI,
    MISTRAL_CHAT,
    OLLAMA_CHAT,
    OPENAI_CHAT,
    OPENAI_RESPONSES,
)


@pytest.mark.parametrize(
    ("adapter", "kwargs", "sampled"),
    [
        (OPENAI_CHAT, {}, False),
        (OPENAI_CHAT, {"temperature": 0}, False),
        (OPENAI_CHAT, {"temperature": None, "n": None}, False),
        (OPENAI_CHAT, {"temperature": 0.7}, True),
        (OPENAI_CHAT, {"temperature": 0.7, "seed": 0}, False),
        (OPENAI_CHAT, {"temperature": 0, "n": 2}, True),
        (OPENAI_RESPONSES, {"temperature": 1}, True),
        (ANTHROPIC_MESSAGES, {"temperature": 1.0}, True),
        (COHERE_CHAT, {"temperature": 0.3}, True),
        (MISTRAL_CHAT, {"temperature": 0.3, "random_seed": 4}, False),
        (GOOGLE_GENAI, {"config": {"temperature": 0.3}}, True),
        (GOOGLE_GENAI, {"config": {"candidate_count": 2}}, True),
        (GOOGLE_GENAI, {}, False),
        (OLLAMA_CHAT, {"options": {"temperature": 0.3, "seed": 1}}, False),
        (OLLAMA_CHAT, {"options": {"temperature": 0.3}}, True),
    ],
)
def test_which_requests_are_sampled(adapter, kwargs, sampled):
    assert adapter.sampled(kwargs) is sampled


def test_a_sampled_request_warns_once_at_the_callers_line(mock, openai_client):
    parry.install()
    with pytest.warns(DeprecationWarning, match="cache='always'") as seen:
        for i in range(3):
            openai_client.chat.completions.create(
                model="gpt-4o", temperature=0.9, messages=[{"role": "user", "content": str(i)}]
            )
    assert len(seen) == 1
    assert seen[0].filename == __file__


def test_it_is_still_cached_in_1x(mock, openai_client):
    parry.install()
    with pytest.warns(DeprecationWarning):
        chat(openai_client, temperature=0.9)
    chat(openai_client, temperature=0.9)
    assert mock.count() == 1


@pytest.mark.parametrize("cache", ["always", False])
def test_no_warning_when_the_choice_is_made(mock, openai_client, cache):
    guard = parry.install(cache=cache, cache_partition=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with guard.scope("acme"):
            chat(openai_client, temperature=0.9)
            chat(openai_client, temperature=0.9)
    assert mock.count() == (1 if cache else 2)


def test_ordinary_use_does_not_warn(mock, openai_client):
    guard = parry.install()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        chat(openai_client)
        with guard.run(1.0):  # a run is not a tenant
            chat(openai_client)
    assert mock.count() == 1


def test_sharing_between_scopes_warns(mock, openai_client):
    guard = parry.install()
    with guard.scope("acme"), pytest.warns(DeprecationWarning, match="cache_partition"):
        chat(openai_client)
    with guard.scope("globex"):
        chat(openai_client)
    assert mock.count() == 1


def test_python_shows_the_warning_to_a_script(mock):
    pytest.importorskip("openai")
    script = f"""
        import openai, parry
        parry.install()
        c = openai.OpenAI(base_url="{mock.url}/v1", api_key="k")
        c.chat.completions.create(model="gpt-4o", temperature=1, messages=[])
    """
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)], capture_output=True, text=True, timeout=60
    )
    assert "DeprecationWarning: parry 2.0" in out.stderr


def test_bad_options():
    with pytest.raises(ValueError, match="cache must"):
        parry.Parry(cache="sometimes")
    with pytest.raises(ValueError, match="cache_partition"):
        parry.Parry(cache_partition="tenant")


# --- whose entries a run may use ----------------------------------------------------


@pytest.fixture
def split():
    return parry.install(cache_partition="scope")


def test_runs_of_one_tenant_share_and_tenants_do_not(mock, openai_client, split):
    split.set_budget("acme", 1.0)
    for tenant, expected in (("acme", 1), ("acme", 1), ("globex", 2), ("globex", 2)):
        # globex has no budget, so its runs have no parent to look the tenant up by
        with split.scope(tenant), split.run(1.0) as run, run.agent("writer"):
            chat(openai_client)
        assert mock.count() == expected


def test_runs_under_no_tenant_share(mock, openai_client, split):
    chat(openai_client)
    for _ in range(2):
        with split.run(1.0), split.run(1.0):
            chat(openai_client)
    assert mock.count() == 1


def test_a_joined_run_with_an_unknown_tenant_shares_with_nobody(mock, openai_client, split):
    chat(openai_client)
    with split.scope("globex"):
        run = split.run(1.0)
    with split.run(join=run.id):
        chat(openai_client)
    assert mock.count() == 2
    split.set_budget("acme", 1.0)
    with split.scope("acme"):
        chat(openai_client)
        run = split.run(1.0)
    with split.run(join=run.id):  # the budget link names the tenant
        chat(openai_client)
    assert mock.count() == 3
