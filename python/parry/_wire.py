"""Reading LLM requests and responses off the wire.

The method hooks see SDK objects. parry's transport sees HTTP, so this module
turns a request (URL and JSON body) into the adapter and keyword arguments a
hook would have had, and a response body into something that adapter can read.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from ._adapters import (
    ANTHROPIC_MESSAGES,
    COHERE_CHAT,
    OLLAMA_CHAT,
    OPENAI_CHAT,
    OPENAI_RESPONSES,
    Adapter,
    GoogleGenAI,
    OpenAIChat,
    StreamAccumulator,
    UsageDetail,
    _GoogleAccumulator,
)


class Embeddings(OpenAIChat):
    """An embeddings endpoint: input tokens only, so nothing to cap."""

    has_output = False

    def __init__(self, provider: str = "openai") -> None:
        super().__init__(provider=provider, endpoint="embeddings")
        self.max_tokens_param = None


_SNAKE = {
    "promptTokenCount": "prompt_token_count",
    "candidatesTokenCount": "candidates_token_count",
    "cachedContentTokenCount": "cached_content_token_count",
    "thoughtsTokenCount": "thoughts_token_count",
}


def _google_view(obj: Any) -> dict[str, Any]:
    """A Gemini REST body with the names google-genai gives its fields."""
    if not isinstance(obj, dict):
        return {}
    out: dict[str, Any] = {"model": obj.get("modelVersion"), "candidates": []}
    text = []
    for cand in obj.get("candidates") or []:
        content = cand.get("content") or {}
        out["candidates"].append({"content": content, "finish_reason": cand.get("finishReason")})
        text += [
            p["text"] for p in content.get("parts") or [] if p.get("text") and not p.get("thought")
        ]
    out["text"] = "".join(text)
    usage = obj.get("usageMetadata")
    if usage is not None:
        out["usage_metadata"] = {new: usage.get(old) for old, new in _SNAKE.items()}
    return out


class _GoogleWireAccumulator(_GoogleAccumulator):
    def feed(self, chunk: Any) -> None:
        super().feed(_google_view(chunk))


class GoogleWire(GoogleGenAI):
    def usage_detailed(self, response: Any) -> UsageDetail | None:
        return super().usage_detailed(_google_view(response))

    def reasoning_exhausted(self, response: Any, detail: UsageDetail) -> bool:
        return super().reasoning_exhausted(_google_view(response), detail)

    def accumulator(self) -> StreamAccumulator:
        return _GoogleWireAccumulator()


_GOOGLE = GoogleWire()
_EMBEDDINGS = Embeddings()
_HOSTS = {
    "groq.com": "groq",
    "together.xyz": "together",
    "together.ai": "together",
    "mistral.ai": "mistral",
}
_SHAPED = {p: OpenAIChat(provider=p) for p in set(_HOSTS.values())}
_SHAPED_EMBEDDINGS = {p: Embeddings(p) for p in set(_HOSTS.values())}
_GEMINI = re.compile(r"/models/([^/:]+):(?:stream)?[gG]enerateContent$")
_DEPLOYMENT = re.compile(r"/deployments/([^/]+)/")


def _provider(host: str) -> str:
    for suffix, name in _HOSTS.items():
        if host == suffix or host.endswith("." + suffix):
            return name
    return "openai"


def recognise(host: str, path: str, body: Any) -> tuple[Adapter, dict[str, Any]] | None:
    """``(adapter, kwargs)`` for an LLM request, or ``None`` for anything else
    (a file upload, a model list, a token count)."""
    if not isinstance(body, dict):
        return None
    path = path.rstrip("/")
    kwargs = dict(body)
    gemini = _GEMINI.search(path)
    if gemini:
        kwargs["model"] = gemini.group(1)
        cap = (body.get("generationConfig") or {}).get("maxOutputTokens")
        if cap:
            kwargs["max_output_tokens"] = cap
        return _GOOGLE, kwargs
    if not kwargs.get("model"):
        deployment = _DEPLOYMENT.search(path)
        if deployment is None:
            return None
        kwargs["model"] = deployment.group(1)
    provider = _provider(host)
    adapter: Adapter
    if path.endswith("/chat/completions"):
        adapter = _SHAPED.get(provider, OPENAI_CHAT)
    elif path.endswith("/embeddings"):
        adapter = _SHAPED_EMBEDDINGS.get(provider, _EMBEDDINGS)
    elif path.endswith("/responses"):
        adapter = OPENAI_RESPONSES
    elif path.endswith("/v1/messages"):
        adapter = ANTHROPIC_MESSAGES
    elif path.endswith("/api/chat"):
        adapter = OLLAMA_CHAT
    elif path.endswith(("/v2/chat", "/v1/chat")) and "cohere" in host:
        adapter = COHERE_CHAT
    else:
        return None
    return adapter, kwargs


_LAST_EVENTS = frozenset(
    {
        "message_stop",
        "message-end",
        "response.completed",
        "response.incomplete",
        "response.failed",
    }
)


def stream_events(text: str) -> tuple[list[Any], bool]:
    """The JSON events of an SSE or newline-delimited body, and whether the
    stream reached its last one. Clients often stop reading right there."""
    events: list[Any] = []
    finished = False
    for line in text.splitlines():
        data = line[5:].strip() if line.startswith("data:") else line.strip()
        if data == "[DONE]":
            finished = True
            continue
        if not data.startswith("{"):
            continue
        try:
            event = json.loads(data)
        except ValueError:
            continue  # cut off mid-line
        finished = finished or event.get("type") in _LAST_EVENTS or event.get("done") is True
        events.append(event)
    return events, finished


def is_stream(headers: Mapping[str, str]) -> bool:
    kind = headers.get("content-type", "").lower()
    return "event-stream" in kind or "ndjson" in kind
