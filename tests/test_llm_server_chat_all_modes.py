"""
Text generation through llm_server (``voice_agent.llm.service``) for every ``VOICECODE_LLM_BACKEND``.

- **http**: local ``HTTPServer`` stub (no ``unittest.mock``), always runs in CI.
- **openai**: real remote OpenAI-compatible API from ``.env`` (same rules as ``test_llm_providers.py``).
- **cli**: covered in ``tests/test_llm_providers.py`` (``CliCursorProvider``); API key optional like claude-to-im ``CursorProvider``. ``TestClient`` ASGI + subprocess streaming is unreliable for CLI, so there is no duplicate HTTP test here.
- **codex**: ``CodexCliProvider`` (``codex exec --json``); mapping covered in ``tests/test_codex_mapping.py``. No duplicate HTTP test here (subprocess + real ``codex`` binary), optional real run like CLI via env if added later.
- **passthrough** (optional): ``VOICECODE_PASSTHROUGH=1`` bypasses providers; tests raw upstream proxy.

Skip network-heavy modes with ``VOICECODE_TEST_NETWORK=0`` (see ``tests/conftest.py``).
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from voice_agent.llm.service import app


def _network_enabled() -> bool:
    return os.environ.get("VOICECODE_TEST_NETWORK", "1") == "1"


def _openai_remote_configured() -> bool:
    """Real remote OpenAI-compatible API (not localhost)."""
    if not _network_enabled():
        return False
    base = (os.environ.get("VOICECODE_UPSTREAM_BASE_URL") or "").strip().rstrip("/")
    key = (
        (os.environ.get("VOICECODE_UPSTREAM_API_KEY") or "").strip()
        or (os.environ.get("VOLCENGINE_API_KEY") or "").strip()
        or (os.environ.get("ARK_API_KEY") or "").strip()
    )
    if not base or not key:
        return False
    low = base.lower()
    if "127.0.0.1" in low or "localhost" in low:
        return False
    return True


def _model_for_openai_mode() -> str:
    return (
        (os.environ.get("VOICECODE_OPENAI_MODEL") or "").strip()
        or (os.environ.get("DOUBAO_TEXT_MODEL") or "").strip()
        or (os.environ.get("VOICECODE_DEFAULT_MODEL") or "").strip()
        or "gpt-4o-mini"
    )


class _FlexibleUpstreamHandler(BaseHTTPRequestHandler):
    """``/v1/chat/completions``: JSON when ``stream: false``, else OpenAI-style SSE."""

    sse_body: ClassVar[str] = (
        'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n'
        'data: [DONE]\n\n'
    )

    def log_message(self, *_args: object) -> None:
        return

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode())
        except json.JSONDecodeError:
            body = {}
        stream = bool(body.get("stream", False))
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(self.sse_body.encode("utf-8"))
            return
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
        }
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def local_upstream_base_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _FlexibleUpstreamHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_mode_http_chat_completions_non_stream(
    client: TestClient,
    local_upstream_base_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "http")
    monkeypatch.setenv("VOICECODE_UPSTREAM_BASE_URL", local_upstream_base_url)
    monkeypatch.delenv("VOICECODE_PASSTHROUGH", raising=False)

    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "ping"}], "stream": False},
    )
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "hello"


def test_mode_http_chat_completions_stream(
    client: TestClient,
    local_upstream_base_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "http")
    monkeypatch.setenv("VOICECODE_UPSTREAM_BASE_URL", local_upstream_base_url)
    monkeypatch.delenv("VOICECODE_PASSTHROUGH", raising=False)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "ping"}], "stream": True},
    ) as r:
        assert r.status_code == 200
        raw = "".join(r.iter_text())
    assert "hello" in raw
    assert "[DONE]" in raw


def test_mode_http_voicecode_normalized_stream(
    client: TestClient,
    local_upstream_base_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "http")
    monkeypatch.setenv("VOICECODE_UPSTREAM_BASE_URL", local_upstream_base_url)
    monkeypatch.delenv("VOICECODE_PASSTHROUGH", raising=False)

    r = client.post(
        "/v1/voicecode/stream",
        json={"messages": [{"role": "user", "content": "ping"}], "stream": True},
    )
    assert r.status_code == 200
    assert "hello" in r.text or "text" in r.text


def test_mode_passthrough_stream_proxies_upstream_sse(
    client: TestClient,
    local_upstream_base_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw byte passthrough to ``VOICECODE_UPSTREAM_BASE_URL`` (no provider)."""
    monkeypatch.setenv("VOICECODE_PASSTHROUGH", "1")
    monkeypatch.setenv("VOICECODE_UPSTREAM_BASE_URL", local_upstream_base_url)
    monkeypatch.delenv("VOICECODE_LLM_BACKEND", raising=False)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "ping"}], "stream": True},
    ) as r:
        assert r.status_code == 200
        raw = "".join(r.iter_text())
    assert "hello" in raw


def test_mode_passthrough_non_stream_proxies_upstream_json(
    client: TestClient,
    local_upstream_base_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_PASSTHROUGH", "1")
    monkeypatch.setenv("VOICECODE_UPSTREAM_BASE_URL", local_upstream_base_url)
    monkeypatch.delenv("VOICECODE_LLM_BACKEND", raising=False)

    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "ping"}], "stream": False},
    )
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "hello"


@pytest.mark.skipif(
    not _openai_remote_configured(),
    reason="Need VOICECODE_UPSTREAM_BASE_URL + key (non-localhost). See .env.example.",
)
def test_mode_openai_sdk_chat_completions_non_stream(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "openai")
    monkeypatch.delenv("VOICECODE_PASSTHROUGH", raising=False)
    model = _model_for_openai_mode()

    r = client.post(
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
            "stream": False,
        },
    )
    assert r.status_code == 200
    content = str(r.json()["choices"][0]["message"].get("content") or "")
    assert len(content.strip()) > 0


@pytest.mark.skipif(
    not _openai_remote_configured(),
    reason="Same as test_mode_openai_sdk_chat_completions_non_stream",
)
def test_mode_openai_sdk_chat_completions_stream(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "openai")
    monkeypatch.delenv("VOICECODE_PASSTHROUGH", raising=False)
    model = _model_for_openai_mode()

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Say one word: hi"}],
            "stream": True,
        },
    ) as r:
        assert r.status_code == 200
        raw = "".join(r.iter_text())
    assert "data:" in raw
    assert "[DONE]" in raw
