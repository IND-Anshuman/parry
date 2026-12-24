"""OpenTelemetry GenAI span export (parry.integrations.otel)."""

from __future__ import annotations

import pytest
from conftest import chat, message

import parry
from parry import Parry

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)

from parry.integrations import otel  # noqa: E402


@pytest.fixture
def tracer_and_spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test"), exporter


def _attrs(span):
    return dict(span.attributes)


def test_span_emitted_with_genai_attributes(mock, openai_client, tracer_and_spans):
    tracer, exporter = tracer_and_spans
    guard = parry.install(cache=False)
    handle = otel.instrument(guard, tracer=tracer)
    try:
        chat(openai_client)
    finally:
        handle.uninstrument()

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "chat gpt-4o"
    a = _attrs(span)
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "openai"
    assert a["gen_ai.request.model"] == "gpt-4o"
    assert a["gen_ai.usage.input_tokens"] == 10
    assert a["gen_ai.usage.output_tokens"] == 5
    assert a["parry.pricing.tier"] == "standard"
    assert a["parry.cache.hit"] is False
    assert a["parry.cost.usd"] > 0
    assert span.start_time < span.end_time


def test_cache_hit_emits_a_cached_span(mock, openai_client, tracer_and_spans):
    tracer, exporter = tracer_and_spans
    guard = parry.install()
    handle = otel.instrument(guard, tracer=tracer)
    try:
        chat(openai_client)  # miss → provider call
        chat(openai_client)  # identical → cache hit
    finally:
        handle.uninstrument()

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    hits = [s for s in spans if _attrs(s)["parry.cache.hit"]]
    assert len(hits) == 1
    a = _attrs(hits[0])
    assert a["parry.cost.usd"] == 0.0
    assert a["parry.cost.saved_usd"] > 0


def test_anthropic_cache_tokens_land_on_span(mock, anthropic_client, tracer_and_spans):
    tracer, exporter = tracer_and_spans
    guard = parry.install(cache=False)
    handle = otel.instrument(guard, tracer=tracer)
    try:
        mock.state.prompt_tokens = 100
        message(anthropic_client)
    finally:
        handle.uninstrument()

    a = _attrs(exporter.get_finished_spans()[0])
    assert a["gen_ai.provider.name"] == "anthropic"
    assert a["gen_ai.usage.input_tokens"] == 100


def test_streaming_call_emits_one_span(mock, openai_client, tracer_and_spans):
    tracer, exporter = tracer_and_spans
    guard = parry.install(cache=False)
    handle = otel.instrument(guard, tracer=tracer)
    try:
        list(chat(openai_client, stream=True, stream_options={"include_usage": True}))
    finally:
        handle.uninstrument()

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    a = _attrs(spans[0])
    assert a["gen_ai.usage.input_tokens"] == 10
    assert a["gen_ai.usage.output_tokens"] == 5


def test_uninstrument_stops_spans(mock, openai_client, tracer_and_spans):
    tracer, exporter = tracer_and_spans
    guard = parry.install(cache=False)
    otel.instrument(guard, tracer=tracer).uninstrument()
    chat(openai_client)
    assert exporter.get_finished_spans() == ()


def test_observer_error_never_breaks_the_call(mock, openai_client, caplog):
    guard = parry.install(cache=False)

    def boom(_event):
        raise RuntimeError("observer kaboom")

    guard.add_observer(boom)
    r = chat(openai_client)
    assert r.choices[0].message.content == "echo: hello"
    assert any("observer raised" in rec.getMessage() for rec in caplog.records)


def test_instrument_without_explicit_guard_uses_global(mock, openai_client, tracer_and_spans):
    tracer, exporter = tracer_and_spans
    parry.install(cache=False)
    handle = otel.instrument(tracer=tracer)  # no guard → the installed one
    try:
        chat(openai_client)
    finally:
        handle.uninstrument()
    assert len(exporter.get_finished_spans()) == 1


def test_max_tokens_attribute(mock, openai_client, tracer_and_spans):
    tracer, exporter = tracer_and_spans
    guard = Parry(cache=False)
    handle = otel.instrument(guard, tracer=tracer)
    with guard:
        try:
            chat(openai_client, max_completion_tokens=256)
        finally:
            handle.uninstrument()
    a = _attrs(exporter.get_finished_spans()[0])
    assert a["gen_ai.request.max_tokens"] == 256


# --- runs and metrics ------------------------------------------------------------


@pytest.fixture
def reader_and_meter():
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    reader = InMemoryMetricReader()
    return reader, MeterProvider([reader]).get_meter("test")


def _points(reader):
    out = {}
    data = reader.get_metrics_data()
    for rm in data.resource_metrics if data else ():
        for sm in rm.scope_metrics:
            for m in sm.metrics:
                out[m.name] = [(dict(p.attributes), p) for p in m.data.data_points]
    return out


def test_a_run_is_a_span_around_its_calls(mock, openai_client, tracer_and_spans):
    tracer, exporter = tracer_and_spans
    guard = parry.install(cache=False)
    guard.set_budget("acme", 5.0)
    handle = otel.instrument(guard, tracer=tracer, metrics=False)
    with guard.scope("acme"), guard.run(1.0, max_calls=3) as run, run.agent("writer"):
        chat(openai_client)
    call, outer = exporter.get_finished_spans()
    a = _attrs(outer)
    assert outer.name == "invoke_agent"
    assert call.parent.span_id == outer.context.span_id
    assert a["parry.scope"] == "acme"
    assert a["parry.budget.limit_usd"] == 1.0
    assert a["parry.budget.spent_usd"] == pytest.approx(run.spent)
    assert a["gen_ai.agent.iteration_budget"] == 3
    assert a["gen_ai.agent.iteration_budget.consumed"] == 1
    assert _attrs(call)["gen_ai.agent.name"] == "writer"
    assert _attrs(call)["parry.run.id"] == run.id
    handle.uninstrument()
    with guard.run(1.0):
        pass
    assert len(exporter.get_finished_spans()) == 2


def test_metrics(mock, openai_client, tracer_and_spans, reader_and_meter):
    reader, meter = reader_and_meter
    guard = parry.install(cache=False, max_cost_usd=10)
    guard.set_budget("acme", 5.0)
    otel.instrument(guard, tracer=tracer_and_spans[0], meter=meter)
    with guard.scope("acme"), guard.run(1.0, max_calls=1) as run, run.agent("writer"):
        chat(openai_client)
        with pytest.raises(parry.RunLimitExceeded):
            chat(openai_client)
    points = _points(reader)
    ((labels, cost),) = points["parry.cost.usd"]
    assert cost.value == pytest.approx(run.spent)
    assert (labels["parry.scope"], labels["gen_ai.agent.name"]) == ("acme", "writer")
    assert "run:" not in str(labels)  # one series per run would never stop growing
    spent = {a["parry.scope"]: p.value for a, p in points["parry.budget.spent"]}
    assert spent == pytest.approx({"acme": run.spent, "max_cost_usd": run.spent})
    refused = {a["parry.reason"]: p.value for a, p in points["parry.calls.refused"]}
    assert refused["run_limit"] == 1
    assert {a["gen_ai.token.type"] for a, _ in points["gen_ai.client.token.usage"]} == {
        "input",
        "output",
    }


def test_the_dashboard_only_asks_for_metrics_that_exist(
    mock, openai_client, tracer_and_spans, reader_and_meter
):
    import json
    import re
    from pathlib import Path

    reader, meter = reader_and_meter
    guard = parry.install(max_cost_usd=10)
    otel.instrument(guard, tracer=tracer_and_spans[0], meter=meter)
    chat(openai_client)
    # How the Prometheus exporter spells them.
    known = set()
    for name in _points(reader):
        base = name.replace(".", "_")
        known |= {base, f"{base}_total", f"{base}_seconds_bucket", f"{base}_sum"}
    path = Path(__file__).parent.parent / "examples" / "grafana" / "parry-budgets.json"
    board = json.loads(path.read_text(encoding="utf-8"))
    exprs = [t["expr"] for p in board["panels"] for t in p.get("targets", [])]
    assert exprs
    used = set(re.findall(r"\b(?:parry|gen_ai_client)_\w+", " ".join(exprs)))
    used -= {"parry_scope", "parry_reason", "parry_cache_hit"}
    assert used <= known
