"""Process-wide state shared by the guard and the patches."""

from __future__ import annotations

import os
import threading
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._guard import Parry

lock = threading.RLock()

# Guard installed with parry.install(); used when no narrower guard applies.
global_guard: Parry | None = None

# Guard entered with `with Parry(...):` in the current thread / task.
context_guard: ContextVar[Parry | None] = ContextVar("parry_context_guard", default=None)

# `with parry.bypass():` turns parry off for the enclosed calls.
bypassed: ContextVar[bool] = ContextVar("parry_bypassed", default=False)

CLIENT_ATTR = "_parry_guard"

#: True while a hooked SDK method runs, so a hooked method it calls in turn (a
#: helper that delegates to ``create`` in some SDK version) passes straight
#: through instead of being metered twice.
inside: ContextVar[bool] = ContextVar("parry_inside", default=False)

#: The call whose HTTP request is being sent, so parry's transport can tell an
#: attempt of a hooked call from a request no hook saw.
current_call: ContextVar[Any] = ContextVar("parry_current_call", default=None)

DISABLE_ENV = "PARRY_DISABLE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def disabled() -> bool:
    """True when the ``PARRY_DISABLE`` kill switch is set (``1``/``true``/``yes``/``on``).

    Read on every call, so it also works when flipped at runtime. With it set,
    every hook, callback and shim passes straight through to the SDK: no cache,
    no rate limiting, no budget, no retries, no accounting. It exists so an
    operator can take parry out of the request path without a code change.
    """
    value = os.environ.get(DISABLE_ENV)
    return value is not None and value.strip().lower() in _TRUTHY


def transport_of(client: Any) -> Any:
    """parry's transport on an SDK client's HTTP client, or ``None``."""
    transport = getattr(getattr(client, "_client", None), "_transport", None)
    return transport if getattr(transport, "parry_transport", False) is True else None


def active_guard(resource: Any) -> Parry | None:
    """Resolve the guard for a call on an SDK resource.

    Order: kill switch → bypass → client bound with ``parry.wrap`` → guard on the
    client's HTTP transport (``parry.http_client(guard)``, or a
    ``with_options()`` copy of a wrapped client) → ``with Parry():`` → ``install()``.
    """
    if bypassed.get() or disabled():
        return None
    client = getattr(resource, "_client", None)
    bound = getattr(client, CLIENT_ATTR, None) if client is not None else None
    if bound is not None:
        return bound
    transport = transport_of(client) if client is not None else None
    if transport is not None and transport.standalone and transport.guard is not None:
        return transport.guard
    return context_guard.get() or global_guard


# Number of SDK calls the hooks have handled in this context. Framework
# callbacks compare it before/after a run to avoid double counting.
intercepted: ContextVar[int] = ContextVar("parry_intercepted", default=0)


# A list a framework adapter puts here before a model call. Each intercepted call
# appends to it. Unlike the counter above it is seen across child tasks and
# threads, because they share the list object.
watcher: ContextVar[list[int] | None] = ContextVar("parry_watcher", default=None)


def note_intercept() -> None:
    intercepted.set(intercepted.get() + 1)
    seen = watcher.get()
    if seen is not None:
        seen.append(1)
