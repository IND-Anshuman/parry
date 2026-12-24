"""Test fixtures: an in-process mock LLM server speaking the OpenAI and
Anthropic wire formats (JSON and SSE), plus SDK clients pointed at it.

No test talks to a real provider.
"""

from __future__ import annotations

import importlib
import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import ModuleType
from typing import Any

import pytest

# No agent framework may phone home from a test. Read when they are imported.
for _name, _value in {
    "OPENAI_AGENTS_DISABLE_TRACING": "1",
    "CREWAI_DISABLE_TELEMETRY": "true",
    "CREWAI_DISABLE_TRACKING": "true",
    "CREWAI_TRACING_ENABLED": "false",
    "LANGSMITH_TRACING": "false",
}.items():
    os.environ.setdefault(_name, _value)

import parry  # noqa: E402
from parry import _state  # noqa: E402

PROMPT_TOKENS = 10
COMPLETION_TOKENS = 5


@dataclass
class MockState:
    requests: list[dict[str, Any]] = field(default_factory=list)
    # Status codes to return (in order) before succeeding, e.g. [429, 500].
    failures: deque = field(default_factory=deque)
    retry_after: str | None = None
    prompt_tokens: int = PROMPT_TOKENS
    completion_tokens: int = COMPLETION_TOKENS
    reply: str | None = None
    delay: float = 0.0  # seconds to sit on each request, to keep calls in flight
    # Always end OpenAI-shaped streams with a usage chunk, as Mistral's server does.
    stream_usage_always: bool = False
    count_tokens: int = 7  # what the token-count endpoints answer
    # Per-request delays, popped first (the next request after the queue is empty
    # falls back to ``delay``). Lets one request time out and the retry succeed.
    delays: deque = field(default_factory=deque)
    # Close an SSE stream after this many events (None sends them all).
    stream_cut_after: int | None = None
    # Responses API status; "incomplete" also sets incomplete_details and, when
    # streaming, ends with a response.incomplete event.
    response_status: str = "completed"
    # Anthropic usage: tokens written to / read from the prompt cache.
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_1h: bool = False  # report the writes under the 1h TTL breakdown
    # The message_delta usage also carries input_tokens (no cache fields), as
    # newer servers send.
    delta_usage_full: bool = False
    # Extra headers on every JSON answer (rate-limit headers).
    headers: dict[str, str] = field(default_factory=dict)
    error_message: str = "slow down"
    # An answer that ends at the output limit while still reasoning: no text, and
    # this many reasoning tokens in the usage.
    reasoning_only: int = 0
    # Tool calls the next OpenAI chat answers ask for: (name, arguments) each.
    tool_calls: deque = field(default_factory=deque)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reset(self) -> None:
        with self.lock:
            self.requests.clear()
            self.failures.clear()
            self.retry_after = None
            self.prompt_tokens = PROMPT_TOKENS
            self.completion_tokens = COMPLETION_TOKENS
            self.reply = None
            self.delay = 0.0
            self.stream_usage_always = False
            self.count_tokens = 7
            self.delays.clear()
            self.stream_cut_after = None
            self.response_status = "completed"
            self.cache_write_tokens = 0
            self.cache_read_tokens = 0
            self.cache_write_1h = False
            self.delta_usage_full = False
            self.headers = {}
            self.error_message = "slow down"
            self.reasoning_only = 0
            self.tool_calls.clear()

    def count(self, path: str | None = None) -> int:
        with self.lock:
            return sum(1 for r in self.requests if path is None or r["path"].endswith(path))


def _last_user_text(body: dict[str, Any]) -> str:
    if "input" in body and isinstance(body["input"], str):
        return body["input"]
    for msg in reversed(body.get("messages") or body.get("input") or []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


class Handler(BaseHTTPRequestHandler):
    state: MockState
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:  # keep test output clean
        pass

    def _send_json(
        self, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None
    ) -> None:
        data = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            for k, v in {**self.state.headers, **(headers or {})}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionError, OSError):
            self.close_connection = True  # the client gave up (a timeout test)

    def _send_sse(self, events: list[tuple[str | None, Any]]) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.end_headers()
        cut = self.state.stream_cut_after
        if cut is not None:
            events = events[:cut]
        try:
            for name, data in events:
                chunk = ""
                if name:
                    chunk += f"event: {name}\n"
                chunk += f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n"
                self.wfile.write(chunk.encode())
                self.wfile.flush()
        except (ConnectionError, OSError):
            pass  # client hung up mid-stream (e.g. a mid-stream budget abort)
        self.close_connection = True

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        length = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        st = self.state
        with st.lock:
            st.requests.append(
                {"path": self.path.split("?", 1)[0], "body": body, "headers": dict(self.headers)}
            )
            failure = st.failures.popleft() if st.failures else None
            retry_after = st.retry_after
            delay = st.delays.popleft() if st.delays else st.delay
        if delay:
            time.sleep(delay)
        if failure is not None:
            # A failure is a status code, or (status, error_code) for a provider
            # error code such as "insufficient_quota".
            failure, code = failure if isinstance(failure, tuple) else (failure, None)
            headers = {"retry-after": retry_after} if retry_after else {}
            if "messages" in self.path and "chat" not in self.path:
                err = {
                    "type": "error",
                    "error": {"type": "rate_limit_error", "message": st.error_message},
                }
                if code is not None:
                    err["error"]["details"] = {"error_code": code}
            else:
                err = {"error": {"message": st.error_message, "type": "rate_limit", "code": code}}
            self._send_json(failure, err, headers)
            return
        text = st.reply if st.reply is not None else f"echo: {_last_user_text(body)}"
        path = self.path.split("?", 1)[0]
        if path.endswith("/messages/count_tokens"):
            self._send_json(200, {"input_tokens": st.count_tokens})
        elif path.endswith("/responses/input_tokens"):
            self._send_json(
                200, {"object": "response.input_tokens", "input_tokens": st.count_tokens}
            )
        elif path.endswith("/chat/completions"):
            self._chat(body, text)
        elif path.endswith("/responses"):
            self._responses(body, text)
        elif path.endswith("/messages"):
            self._messages(body, text)
        elif path.endswith(":generateContent") or path.endswith(":streamGenerateContent"):
            self._google(path.endswith(":streamGenerateContent"), body, text)
        elif path.endswith("/api/chat"):
            self._ollama(body, text)
        elif path.endswith("/v2/chat"):
            self._cohere(body, text)
        elif path.endswith("/converse"):
            self._bedrock(text)
        elif path.endswith("/embeddings"):
            inputs = body.get("input")
            n = len(inputs) if isinstance(inputs, list) else 1
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {"object": "embedding", "index": i, "embedding": [0.1] * 8}
                        for i in range(n)
                    ],
                    "model": body.get("model"),
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        else:
            self._send_json(404, {"error": {"message": f"no route {self.path}"}})

    # --- OpenAI chat --------------------------------------------------------

    def _chat(self, body: dict[str, Any], text: str) -> None:
        st = self.state
        model = body.get("model")
        usage: dict[str, Any] = {
            "prompt_tokens": st.prompt_tokens,
            "completion_tokens": st.completion_tokens,
            "total_tokens": st.prompt_tokens + st.completion_tokens,
        }
        finish = "stop"
        if st.reasoning_only:
            text, finish = "", "length"
            usage["completion_tokens_details"] = {"reasoning_tokens": st.reasoning_only}
        message: dict[str, Any] = {"role": "assistant", "content": text}
        with st.lock:
            call = st.tool_calls.popleft() if st.tool_calls and body.get("tools") else None
        if call is not None:
            finish = "tool_calls"
            fn = {"name": call[0], "arguments": json.dumps(call[1])}
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": f"call_{len(st.requests)}", "type": "function", "function": fn}
                ],
            }
        if not body.get("stream"):
            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{len(st.requests)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": finish,
                            "logprobs": None,
                        }
                    ],
                    "usage": usage,
                },
            )
            return
        base = {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model,
        }
        events: list[tuple[str | None, Any]] = [
            (
                None,
                {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    ],
                },
            )
        ]
        for word in text.split(" "):
            events.append(
                (
                    None,
                    {
                        **base,
                        "choices": [
                            {"index": 0, "delta": {"content": word + " "}, "finish_reason": None}
                        ],
                    },
                )
            )
        events.append(
            (None, {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        )
        if st.stream_usage_always or (body.get("stream_options") or {}).get("include_usage"):
            events.append((None, {**base, "choices": [], "usage": usage}))
        events.append((None, "[DONE]"))
        self._send_sse(events)

    # --- OpenAI responses ---------------------------------------------------

    def _response_obj(self, body: dict[str, Any], text: str) -> dict[str, Any]:
        st = self.state
        return {
            "id": f"resp_{len(st.requests)}",
            "object": "response",
            "created_at": 1,
            "model": body.get("model"),
            "status": st.response_status,
            "error": None,
            "incomplete_details": (
                {"reason": "max_output_tokens"} if st.response_status == "incomplete" else None
            ),
            "instructions": None,
            "metadata": {},
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "temperature": 1.0,
            "tool_choice": "auto",
            "tools": [],
            "top_p": 1.0,
            "usage": {
                "input_tokens": st.prompt_tokens,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": st.completion_tokens,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": st.prompt_tokens + st.completion_tokens,
            },
        }

    def _responses(self, body: dict[str, Any], text: str) -> None:
        resp = self._response_obj(body, text)
        if not body.get("stream"):
            self._send_json(200, resp)
            return
        created = {**resp, "status": "in_progress", "output": [], "usage": None}
        events: list[tuple[str | None, Any]] = [
            (
                "response.created",
                {"type": "response.created", "response": created, "sequence_number": 0},
            )
        ]
        for i, word in enumerate(text.split(" ")):
            events.append(
                (
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": "msg_1",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": word + " ",
                        "logprobs": [],
                        "sequence_number": i + 1,
                    },
                )
            )
        final = "incomplete" if resp["status"] == "incomplete" else "completed"
        events.append(
            (
                f"response.{final}",
                {"type": f"response.{final}", "response": resp, "sequence_number": 99},
            )
        )
        self._send_sse(events)

    # --- Google Gen AI ------------------------------------------------------

    def _google(self, stream: bool, body: dict[str, Any], text: str) -> None:
        st = self.state

        def chunk(part: str, last: bool) -> dict[str, Any]:
            out: dict[str, Any] = {
                "candidates": [
                    {
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": part}]},
                        **({"finishReason": "STOP"} if last else {}),
                    }
                ],
                "modelVersion": "mock",
            }
            if last:
                out["usageMetadata"] = {
                    "promptTokenCount": st.prompt_tokens,
                    "candidatesTokenCount": st.completion_tokens,
                    "totalTokenCount": st.prompt_tokens + st.completion_tokens,
                }
            return out

        if not stream:
            self._send_json(200, chunk(text, True))
            return
        words = [w + " " for w in text.split(" ")]
        events: list[tuple[str | None, Any]] = [(None, chunk(w, False)) for w in words[:-1]]
        events.append((None, chunk(words[-1], True)))
        self._send_sse(events)

    # --- Ollama -------------------------------------------------------------

    def _ollama(self, body: dict[str, Any], text: str) -> None:
        st = self.state
        base = {"model": body.get("model"), "created_at": "2026-01-01T00:00:00Z"}
        # Ollama streams by default; only an explicit false asks for one object.
        if body.get("stream") is False:
            self._send_json(
                200,
                {
                    **base,
                    "message": {"role": "assistant", "content": text},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": st.prompt_tokens,
                    "eval_count": st.completion_tokens,
                },
            )
            return
        lines = [
            {**base, "message": {"role": "assistant", "content": w + " "}, "done": False}
            for w in text.split(" ")
        ]
        lines.append(
            {
                **base,
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": st.prompt_tokens,
                "eval_count": st.completion_tokens,
            }
        )
        data = "".join(json.dumps(line) + "\n" for line in lines).encode()
        self.send_response(200)
        self.send_header("content-type", "application/x-ndjson")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # --- Cohere v2 ----------------------------------------------------------

    def _bedrock(self, text: str) -> None:
        st = self.state
        self._send_json(
            200,
            {
                "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": st.prompt_tokens,
                    "outputTokens": st.completion_tokens,
                    "totalTokens": st.prompt_tokens + st.completion_tokens,
                },
                "metrics": {"latencyMs": 1},
            },
        )

    def _cohere(self, body: dict[str, Any], text: str) -> None:
        st = self.state
        usage = {
            "billed_units": {
                "input_tokens": st.prompt_tokens,
                "output_tokens": st.completion_tokens,
            },
            "tokens": {"input_tokens": st.prompt_tokens, "output_tokens": st.completion_tokens},
        }
        if not body.get("stream"):
            self._send_json(
                200,
                {
                    "id": f"chat-{len(st.requests)}",
                    "finish_reason": "COMPLETE",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": text}],
                    },
                    "usage": usage,
                },
            )
            return
        events: list[tuple[str | None, Any]] = [
            (
                "message-start",
                {
                    "id": "chat-stream",
                    "type": "message-start",
                    "delta": {"message": {"role": "assistant", "content": []}},
                },
            )
        ]
        for word in text.split(" "):
            events.append(
                (
                    "content-delta",
                    {
                        "type": "content-delta",
                        "index": 0,
                        "delta": {"message": {"content": {"text": word + " "}}},
                    },
                )
            )
        events.append(
            (
                "message-end",
                {
                    "type": "message-end",
                    "id": "chat-stream",
                    "delta": {"finish_reason": "COMPLETE", "usage": usage},
                },
            )
        )
        self._send_sse(events)

    # --- Anthropic messages -------------------------------------------------

    def _anthropic_cache_usage(self) -> dict[str, Any]:
        st = self.state
        usage: dict[str, Any] = {}
        if st.cache_write_tokens or st.cache_read_tokens:
            usage["cache_creation_input_tokens"] = st.cache_write_tokens
            usage["cache_read_input_tokens"] = st.cache_read_tokens
            usage["cache_creation"] = {
                "ephemeral_5m_input_tokens": 0 if st.cache_write_1h else st.cache_write_tokens,
                "ephemeral_1h_input_tokens": st.cache_write_tokens if st.cache_write_1h else 0,
            }
        return usage

    def _messages(self, body: dict[str, Any], text: str) -> None:
        st = self.state
        cache = self._anthropic_cache_usage()
        message = {
            "id": f"msg_{len(st.requests)}",
            "type": "message",
            "role": "assistant",
            "model": body.get("model"),
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": st.prompt_tokens,
                "output_tokens": st.completion_tokens,
                **cache,
            },
        }
        if not body.get("stream"):
            self._send_json(200, message)
            return
        start = {
            **message,
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": st.prompt_tokens, "output_tokens": 1, **cache},
        }
        events: list[tuple[str | None, Any]] = [
            ("message_start", {"type": "message_start", "message": start}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
        ]
        for word in text.split(" "):
            events.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": word + " "},
                    },
                )
            )
        events += [
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {
                        "output_tokens": st.completion_tokens,
                        **({"input_tokens": st.prompt_tokens} if st.delta_usage_full else {}),
                    },
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        self._send_sse(events)


@pytest.fixture(scope="session")
def _server():
    state = MockState()
    handler = type("BoundHandler", (Handler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, state
    server.shutdown()


@dataclass
class Mock:
    url: str
    state: MockState

    def count(self, path: str | None = None) -> int:
        return self.state.count(path)

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self.state.requests


@pytest.fixture
def mock(_server) -> Mock:
    server, state = _server
    state.reset()
    host, port = server.server_address[:2]
    return Mock(url=f"http://{host}:{port}", state=state)


@pytest.fixture(autouse=True)
def _clean_parry():
    parry.uninstall()
    yield
    parry.uninstall()
    assert _state.context_guard.get() is None


@pytest.fixture
def openai_client(mock):
    openai = pytest.importorskip("openai")
    return openai.OpenAI(base_url=f"{mock.url}/v1", api_key="test-key", max_retries=0)


@pytest.fixture
def async_openai_client(mock):
    openai = pytest.importorskip("openai")
    return openai.AsyncOpenAI(base_url=f"{mock.url}/v1", api_key="test-key", max_retries=0)


@pytest.fixture
def anthropic_client(mock):
    anthropic = pytest.importorskip("anthropic")
    return anthropic.Anthropic(base_url=mock.url, api_key="test-key", max_retries=0)


@pytest.fixture
def async_anthropic_client(mock):
    anthropic = pytest.importorskip("anthropic")
    return anthropic.AsyncAnthropic(base_url=mock.url, api_key="test-key", max_retries=0)


def chat(client, content: str = "hello", model: str = "gpt-4o", **kwargs):
    return client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content}], **kwargs
    )


def message(client, content: str = "hello", model: str = "claude-sonnet-5-5", **kwargs):
    return client.messages.create(
        model=model, max_tokens=64, messages=[{"role": "user", "content": content}], **kwargs
    )


def priced_guard(**kwargs) -> parry.Parry:
    """Install parry and price gpt-4o and claude-sonnet-5-5 at $0 input, $1000/M
    output, so one mock call (5 output tokens) costs exactly $0.005."""
    g = parry.install(**kwargs)
    for model in ("gpt-4o", "claude-sonnet-5-5"):
        g.set_pricing(model, input_per_million=0.0, output_per_million=1000.0)
    return g


def answer_model():
    """A pydantic model for the SDKs' parse() helpers (skips without pydantic)."""
    pydantic = pytest.importorskip("pydantic")

    class Answer(pydantic.BaseModel):
        answer: str

    return Answer


PRICE = 1000.0


def sdk(name: str) -> ModuleType:
    """Import a provider SDK, skipping the test when it is absent. With
    PARRY_REQUIRE_SDKS=1 (the CI job that installs every SDK) a missing SDK fails."""
    if os.environ.get("PARRY_REQUIRE_SDKS") == "1":
        try:
            return importlib.import_module(name)
        except ImportError:
            pytest.fail(f"{name} is not installed")
    return pytest.importorskip(name)


def priced(guard: parry.Parry, model: str) -> parry.Parry:
    """Price `model` at $1000/M input and output, so one default mock call
    (10 prompt + 5 completion tokens) costs exactly $0.015."""
    guard.set_pricing(model, input_per_million=PRICE, output_per_million=PRICE)
    return guard
