"""Export spans and metrics using the OpenTelemetry GenAI semantic conventions.

parry does not configure OpenTelemetry: you set up your own ``TracerProvider``,
``MeterProvider`` and exporters, and parry only emits. Turn it on once the guard exists::

    import parry
    from parry.integrations import otel

    parry.install()
    otel.instrument()            # spans now flow to your configured provider
    # ... your OpenAI / Anthropic / ... calls ...

Each accounted call (cache hits included) becomes one CLIENT span named
``"{operation} {model}"`` carrying ``gen_ai.*`` usage and request/response
attributes, plus a few ``parry.*`` extensions (cost, pricing tier, cache hit).
Each ``guard.run()`` becomes an ``invoke_agent`` span around its calls, with the
run's budget and what it spent. The spend comes from the budget itself, not from
adding up child spans, so sampling the children away does not change it.

Metrics cover cost, tokens, duration, refused calls and the state of every budget.
``examples/grafana/parry-budgets.json`` is a dashboard for them.

Only ``opentelemetry-api`` is needed to import this module; install
``opentelemetry-sdk`` (the ``parry[otel]`` extra) to actually record spans.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from .. import __version__
from .._budget import GLOBAL
from .._errors import StateUnavailable
from .._runs import RUN_PREFIX, split_scope

if TYPE_CHECKING:
    from .._core import CallEvent, Parry
    from .._runs import Run

log = logging.getLogger("parry")

#: Label of the guard-wide ``max_cost_usd`` budget.
GUARD_WIDE = "max_cost_usd"
#: Most budgets reported per collection, so one scope per user can't flood a backend.
MAX_BUDGETS = 500
#: ``ParryStats`` counters behind ``parry.calls.refused``, and their reason label.
_REFUSALS = {
    "budget_rejections": "budget",
    "rate_limit_rejections": "rate_limit",
    "loops_detected": "loop",
    "run_limit_stops": "run_limit",
}

# GenAI operation-name values for the endpoints parry hooks.
_OPERATION = {
    "chat.completions": "chat",
    "responses": "chat",
    "messages": "chat",
    "beta.messages": "chat",
    "generate_content": "generate_content",
    "chat": "chat",
    "converse": "chat",
}


def _operation_name(endpoint: str) -> str:
    return _OPERATION.get(endpoint, "chat")


def _make_observer(tracer: Any) -> Any:
    from opentelemetry.trace import SpanKind, Status, StatusCode

    def observe(event: CallEvent) -> None:
        span = tracer.start_span(
            f"{_operation_name(event.operation)} {event.request_model}",
            kind=SpanKind.CLIENT,
            start_time=event.start_time_ns,
        )
        try:
            u = event.usage
            attrs: dict[str, Any] = {
                "gen_ai.operation.name": _operation_name(event.operation),
                "gen_ai.provider.name": event.provider,
                "gen_ai.request.model": event.request_model,
                "gen_ai.response.model": event.response_model,
                "gen_ai.usage.input_tokens": u.input,
                "gen_ai.usage.output_tokens": u.output,
                # parry extensions, namespaced so they never clash with GenAI.
                "parry.cost.usd": event.cost_usd,
                "parry.cost.estimated": event.estimated,
                "parry.pricing.tier": event.tier,
                "parry.cache.hit": event.cached,
            }
            if event.response_id:
                attrs["gen_ai.response.id"] = event.response_id
            if event.max_tokens is not None:
                attrs["gen_ai.request.max_tokens"] = event.max_tokens
            if u.cached_input:
                attrs["gen_ai.usage.cache_read.input_tokens"] = u.cached_input
            cache_creation = u.cache_write_5m + u.cache_write_1h
            if cache_creation:
                attrs["gen_ai.usage.cache_creation.input_tokens"] = cache_creation
            if event.saved_usd:
                attrs["parry.cost.saved_usd"] = event.saved_usd
            if u.reasoning:
                attrs["gen_ai.usage.reasoning.output_tokens"] = u.reasoning
            run_id, agent = split_scope(event.scope)
            if event.scope is not None:
                attrs["parry.scope"] = event.scope
            if run_id is not None:
                attrs["parry.run.id"] = run_id
            if agent is not None:
                attrs["gen_ai.agent.name"] = agent
            span.set_attributes(attrs)
            if event.error:
                span.set_status(Status(StatusCode.ERROR, event.error))
        finally:
            span.end(end_time=event.end_time_ns)

    return observe


class _RunSpans:
    """One ``invoke_agent`` span per ``guard.run()`` block, current while it is
    open so the calls inside become its children."""

    def __init__(self, tracer: Any) -> None:
        self._tracer = tracer

    def run_started(self, run: Run) -> None:
        from opentelemetry import context
        from opentelemetry.trace import set_span_in_context

        attrs: dict[str, Any] = {"gen_ai.operation.name": "invoke_agent", "parry.run.id": run.id}
        if run.parent is not None:
            attrs["parry.scope"] = run.parent
        if run.budget is not None:
            attrs["parry.budget.limit_usd"] = run.budget
        if run.max_calls is not None:
            # Names proposed in open-telemetry/semantic-conventions-genai#425.
            attrs["gen_ai.agent.iteration_budget"] = run.max_calls
        span = self._tracer.start_span("invoke_agent", attributes=attrs)
        run._spans.append((self, span, context.attach(set_span_in_context(span))))

    def run_ended(self, run: Run, exc: Any) -> None:
        from opentelemetry import context
        from opentelemetry.trace import Status, StatusCode

        if not run._spans or run._spans[-1][0] is not self:
            return  # instrumented after this run began
        _, span, token = run._spans.pop()
        try:
            span.set_attribute("parry.budget.spent_usd", run.spent)
            if run.max_calls is not None:
                left = run.calls_remaining or 0
                span.set_attribute("gen_ai.agent.iteration_budget.consumed", run.max_calls - left)
            if exc is not None:
                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                span.set_attribute("error.type", type(exc).__name__)
        except StateUnavailable as err:
            log.warning("%s", err)
        finally:
            context.detach(token)
            span.end()


def _tenant(guard: Parry, scope: str | None) -> str | None:
    """The nearest budget scope that isn't a run. Run ids are left out of metric
    labels: there is a new one for every run."""
    if scope is None or not scope.startswith(RUN_PREFIX):
        return scope
    chain = guard._chains.chain(guard._state, scope)
    return next((s for s in chain if not s.startswith(RUN_PREFIX)), None)


def _budgets(guard: Parry) -> list[tuple[str, tuple[float | None, float, float]]]:
    out = []
    for name in sorted({GLOBAL, *guard._state.scope_names()}):
        if name.startswith(RUN_PREFIX) or len(out) >= MAX_BUDGETS:
            continue
        status = guard._state.status(name)
        if status is not None and status[0] is not None:
            out.append((GUARD_WIDE if name == GLOBAL else name, status))
    return out


def _make_metrics(guard: Parry, meter: Any, handle: Instrumentation) -> Any:
    from opentelemetry.metrics import Observation

    cost = meter.create_counter(
        "parry.cost.usd", unit="{USD}", description="Cost of guarded LLM calls"
    )
    tokens = meter.create_histogram(
        "gen_ai.client.token.usage", unit="{token}", description="Tokens per call"
    )
    duration = meter.create_histogram(
        "gen_ai.client.operation.duration", unit="s", description="Time per call"
    )

    def refused(_: Any) -> Iterable[Any]:
        if not handle.active:
            return []
        stats = guard.stats
        return [
            Observation(getattr(stats, field), {"parry.reason": reason})
            for field, reason in _REFUSALS.items()
        ]

    def gauge(pick: Any) -> Any:
        def observe(_: Any) -> Iterable[Any]:
            if not handle.active:
                return []
            try:
                return [
                    Observation(pick(*status), {"parry.scope": name})
                    for name, status in _budgets(guard)
                ]
            except StateUnavailable as exc:
                log.warning("%s", exc)
                return []

        return observe

    meter.create_observable_counter(
        "parry.calls.refused",
        [refused],
        unit="{call}",
        description="Calls stopped before they were sent",
    )
    for name, pick, text in (
        ("parry.budget.limit", lambda lim, spent, held: lim, "Budget limit in USD"),
        ("parry.budget.spent", lambda lim, spent, held: spent, "Spent in this period, in USD"),
        ("parry.budget.held", lambda lim, spent, held: held, "Held for calls in flight, in USD"),
    ):
        meter.create_observable_gauge(name, [gauge(pick)], unit="{USD}", description=text)

    def record(event: CallEvent) -> None:
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": _operation_name(event.operation),
            "gen_ai.provider.name": event.provider,
            "gen_ai.request.model": event.request_model,
        }
        if not event.cached:
            for kind, n in (("input", event.usage.input), ("output", event.usage.output)):
                tokens.record(n, {**attrs, "gen_ai.token.type": kind})
        seconds = (event.end_time_ns - event.start_time_ns) / 1e9
        duration.record(max(seconds, 0.0), {**attrs, "parry.cache.hit": event.cached})
        tenant, agent = _tenant(guard, event.scope), split_scope(event.scope)[1]
        if tenant is not None:
            attrs["parry.scope"] = tenant
        if agent is not None:
            attrs["gen_ai.agent.name"] = agent
        cost.add(event.cost_usd, attrs)

    return record


class Instrumentation:
    """Handle returned by :func:`instrument`; call :meth:`uninstrument` to stop."""

    def __init__(self, guard: Parry) -> None:
        self._guard = guard
        self._observers: list[Any] = []
        self._runs: _RunSpans | None = None
        self.active = True

    def uninstrument(self) -> None:
        self.active = False
        for observer in self._observers:
            self._guard.remove_observer(observer)
        if self._runs in self._guard._run_observers:
            self._guard._run_observers.remove(self._runs)


def instrument(
    guard: Parry | None = None,
    *,
    tracer: Any | None = None,
    meter: Any | None = None,
    metrics: bool = True,
) -> Instrumentation:
    """Emit an OpenTelemetry span per guarded call and per run, and metrics.

    ``guard`` defaults to the process-wide guard (creating one if needed), so it
    pairs with ``parry.install()``. Pass ``tracer`` or ``meter`` to use specific
    ones; otherwise parry asks the globally configured providers. ``metrics=False``
    leaves metrics out. Budget metrics read the budget store on each collection.
    """
    if tracer is None:
        from opentelemetry import trace

        tracer = trace.get_tracer("parry", __version__)
    if guard is None:
        from .. import _ensure_global

        guard = _ensure_global()
    handle = Instrumentation(guard)
    handle._observers.append(guard.add_observer(_make_observer(tracer)))
    handle._runs = _RunSpans(tracer)
    guard._run_observers.append(handle._runs)
    if metrics:
        if meter is None:
            from opentelemetry import metrics as api

            meter = api.get_meter("parry", __version__)
        handle._observers.append(guard.add_observer(_make_metrics(guard, meter, handle)))
    return handle
