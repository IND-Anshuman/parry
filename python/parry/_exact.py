"""Exact prompt-token counts from the provider, for calls close to a limit.

parry estimates a prompt's tokens locally. The estimate is good for text and
poor for images, documents and tool definitions. With ``exact_tokens="near_limit"``
(or under a strict budget) the guard asks the provider's token-count endpoint
instead, but only when the answer can change the decision: the request carries
tools or media, or the call is within ``EXACT_MARGIN`` of a budget or a
tokens-per-minute limit. Counting is a request of its own, never metered,
cached or billed by parry, and a failure falls back to the local estimate.
"""

from __future__ import annotations

import inspect
import logging
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from . import _state
from ._adapters import Uncacheable, _get, is_given, request_json
from ._parry_native import Cache

if TYPE_CHECKING:
    from ._call import _Call

log = logging.getLogger("parry")

#: How close to a limit (as a fraction of it) a call must be to be counted
#: exactly: within 20%.
EXACT_MARGIN = 0.2

#: Message content part types that make a prompt hard to estimate locally.
_MEDIA_TYPES = frozenset({"image", "image_url", "input_image", "file", "input_file", "document"})

_ANTHROPIC_KEYS = ("model", "messages", "system", "tools", "tool_choice", "thinking")
_RESPONSES_KEYS = (
    "model",
    "input",
    "instructions",
    "tools",
    "tool_choice",
    "reasoning",
    "text",
    "truncation",
    "parallel_tool_calls",
    "previous_response_id",
)


def _given(kwargs: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in keys:
        v = kwargs.get(k)
        if v is not None and is_given(v):
            out[k] = v
    return out


def wants_exact(kwargs: dict[str, Any]) -> bool:
    """True when the request has tools or media, which local estimates handle badly."""
    tools = kwargs.get("tools")
    if tools is not None and is_given(tools) and tools:
        return True
    for name in ("messages", "input"):
        items = kwargs.get(name)
        if not isinstance(items, (list, tuple)):
            continue
        for item in items:
            content = _get(item, "content")
            if not isinstance(content, (list, tuple)):
                continue
            for part in content:
                if _get(part, "type") in _MEDIA_TYPES:
                    return True
    return False


def should_count(call: _Call) -> bool:
    """Whether this call's prompt should be counted exactly."""
    g = call.guard
    strict = (g._budget_mode == "strict" and g._max_cost_usd is not None) or g._chains.is_strict(
        g._state, call.scope
    )
    if g.exact_tokens != "near_limit" and not strict:
        return False
    if wants_exact(call.kwargs):
        return True
    return _near_limit(call, strict)


def _near_limit(call: _Call, strict: bool) -> bool:
    """True when the call's worst case is within ``EXACT_MARGIN`` of a budget
    limit, or its tokens are within it of the model's tokens-per-minute limit.
    Reads ``status()`` once per limited scope in the chain."""
    g = call.guard
    prompt = call.prompt_tokens()
    tpm = g._limiter.limit_for(call.provider, call.model).get("tokens_per_minute")
    if tpm and prompt + (call._max_tokens() or 0) >= tpm * (1 - EXACT_MARGIN):
        return True
    out = (call.strict_output_tokens() if strict else None) or call.reserve_output_tokens()
    worst = g._cost.compute_tiered(call.model, prompt, out, tier=call.tier) or 0.0
    for name in g._budget_scopes(call.scope):
        st = g._state.status(name)
        if st is None or st[0] is None:
            continue
        limit, spent, held = st[0], st[1], st[2]
        if spent + held + worst >= limit * (1 - EXACT_MARGIN):
            return True
    return False


def _target(call: _Call) -> tuple[Any, dict[str, Any]] | None:
    """The SDK's token-count method for this call and its arguments, or None
    when the provider (or this SDK version) has no way to count."""
    client = getattr(call.resource, "_client", None)
    if client is None:
        return None
    kw = call.kwargs
    endpoint = call.adapter.endpoint
    if call.provider == "anthropic" and endpoint in ("messages", "beta.messages"):
        messages = client.messages
        if not hasattr(messages, "count_tokens"):  # older SDKs have it only in beta
            messages = client.beta.messages
        return messages.count_tokens, _given(kw, _ANTHROPIC_KEYS)
    if call.provider != "openai":
        return None
    counter = getattr(getattr(client, "responses", None), "input_tokens", None)
    method = getattr(counter, "count", None)
    if method is None:
        return None
    if endpoint == "responses":
        return method, _given(kw, _RESPONSES_KEYS)
    if endpoint == "chat.completions":
        messages = kw.get("messages")
        if kw.get("tools") or not isinstance(messages, (list, tuple)) or not messages:
            return None
        plain = []
        for m in messages:
            role, content = _get(m, "role"), _get(m, "content")
            if not isinstance(role, str) or not isinstance(content, str):
                return None
            plain.append({"role": role, "content": content})
        return method, {"model": kw.get("model"), "input": plain}
    return None


class TokenCounter:
    """Asks the provider how many tokens a request has, and remembers answers
    (an LRU keyed by the request's hash)."""

    def __init__(self, max_entries: int = 1024) -> None:
        self._max = max(1, max_entries)
        self._seen: OrderedDict[str, int] = OrderedDict()
        self._lock = threading.Lock()
        self._logged: set[str] = set()

    @staticmethod
    def _key(call: _Call, args: dict[str, Any]) -> str | None:
        try:
            payload = request_json(args)
        except Uncacheable:
            return None
        return Cache.make_key(f"count:{call.provider}:{call.model}", payload)

    def _recall(self, key: str | None) -> int | None:
        if key is None:
            return None
        with self._lock:
            n = self._seen.get(key)
            if n is not None:
                self._seen.move_to_end(key)
            return n

    def _remember(self, key: str | None, n: int) -> None:
        if key is None:
            return
        with self._lock:
            self._seen[key] = n
            self._seen.move_to_end(key)
            while len(self._seen) > self._max:
                self._seen.popitem(last=False)

    def _fail(self, call: _Call, exc: BaseException) -> None:
        with self._lock:
            first = call.provider not in self._logged
            self._logged.add(call.provider)
        if first:
            log.debug(
                "parry: exact token count failed for %s (%s); using the local estimate",
                call.provider,
                exc,
            )

    @staticmethod
    def _number(result: Any) -> int | None:
        n = _get(result, "input_tokens")
        return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None

    def count(self, call: _Call) -> int | None:
        """The provider's token count for ``call``, or None if it cannot say."""
        try:
            target = _target(call)
            if target is None:
                return None
            method, args = target
            key = self._key(call, args)
            known = self._recall(key)
            if known is not None:
                return known
            token = _state.bypassed.set(True)
            try:
                result = method(**args)
            finally:
                _state.bypassed.reset(token)
            if inspect.iscoroutine(result):  # an async client on a sync path
                result.close()
                return None
            n = self._number(result)
            if n is not None:
                self._remember(key, n)
            return n
        except Exception as exc:
            self._fail(call, exc)
            return None

    async def count_async(self, call: _Call) -> int | None:
        """Async version of :meth:`count`."""
        try:
            target = _target(call)
            if target is None:
                return None
            method, args = target
            key = self._key(call, args)
            known = self._recall(key)
            if known is not None:
                return known
            token = _state.bypassed.set(True)
            try:
                result = method(**args)
                if inspect.isawaitable(result):
                    result = await result
            finally:
                _state.bypassed.reset(token)
            n = self._number(result)
            if n is not None:
                self._remember(key, n)
            return n
        except Exception as exc:
            self._fail(call, exc)
            return None
