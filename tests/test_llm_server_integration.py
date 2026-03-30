"""
Integration tests for llm_server (no unittest.mock): real local HTTP upstream + real Edge TTS.

By default ``tests/conftest.py`` sets ``VOICECODE_TEST_NETWORK=1`` so network integration runs.
To skip: ``VOICECODE_TEST_NETWORK=0`` in shell or ``.env``.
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


@pytest.fixture(autouse=True)
def force_faster_whisper_for_llm_server_speech_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """macOS defaults to MLX; this file asserts Edge TTS and non-MLX ``/v1/audio/speech`` behavior."""
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "faster")


class _UpstreamHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-style SSE for /v1/chat/completions."""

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
        if length:
            self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(self.sse_body.encode("utf-8"))


@pytest.fixture
def openai_upstream_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _UpstreamHandler)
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


def test_healthz(client: TestClient) -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_chat_completions_non_stream_uses_real_http_upstream(
    client: TestClient,
    openai_upstream_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "http")
    monkeypatch.setenv("VOICECODE_UPSTREAM_BASE_URL", openai_upstream_url)
    monkeypatch.delenv("VOICECODE_PASSTHROUGH", raising=False)

    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "ping"}], "stream": False},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["choices"][0]["message"]["content"] == "hello"


def test_chat_completions_stream_openai_sse(
    client: TestClient,
    openai_upstream_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "http")
    monkeypatch.setenv("VOICECODE_UPSTREAM_BASE_URL", openai_upstream_url)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "ping"}], "stream": True},
    ) as r:
        assert r.status_code == 200
        raw = "".join(r.iter_text())
    assert "data:" in raw
    assert "[DONE]" in raw
    assert "hello" in raw


def test_normalized_stream_endpoint(
    client: TestClient,
    openai_upstream_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "http")
    monkeypatch.setenv("VOICECODE_UPSTREAM_BASE_URL", openai_upstream_url)

    r = client.post(
        "/v1/voicecode/stream",
        json={"messages": [{"role": "user", "content": "ping"}], "stream": True},
    )
    assert r.status_code == 200
    text = r.text
    assert "text" in text or "hello" in text


def test_speech_rejects_non_mp3(client: TestClient) -> None:
    r = client.post("/v1/audio/speech", json={"input": "hi", "response_format": "wav"})
    assert r.status_code == 400
    detail = r.json().get("detail")
    assert isinstance(detail, dict)
    assert "error" in detail


def test_speech_rejects_empty_input(client: TestClient) -> None:
    r = client.post("/v1/audio/speech", json={"input": "   ", "response_format": "mp3"})
    assert r.status_code == 400


@pytest.mark.skipif(
    os.environ.get("VOICECODE_TEST_NETWORK") != "1",
    reason="VOICECODE_TEST_NETWORK!=1 (default is 1 in tests/conftest; set 0 to skip Edge TTS)",
)
def test_speech_real_edge_tts_returns_mp3(client: TestClient) -> None:
    r = client.post(
        "/v1/audio/speech",
        json={
            "input": "Integration test short phrase.",
            "voice": "en-US-AvaMultilingualNeural",
            "response_format": "mp3",
            "speed": 1.0,
        },
    )
    assert r.status_code == 200
    assert r.headers.get("content-type", "").startswith("audio/mpeg")
    data = r.content
    assert len(data) > 500
    assert data[:3] == b"ID3" or data[:2] == b"\xff\xfb" or data[:2] == b"\xff\xf3"


def test_livekit_token_requires_livekit_credentials(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
    r = client.get("/v1/livekit/token")
    assert r.status_code == 503


def test_livekit_token_requires_bridge_api_key_when_set(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVEKIT_API_KEY", "devkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secretsecretsecretsecretsecret12")
    monkeypatch.setenv("VOICECODE_API_KEY", "bridge-secret")
    try:
        assert client.get("/v1/livekit/token").status_code == 401
        r = client.get("/v1/livekit/token", headers={"Authorization": "Bearer bridge-secret"})
        assert r.status_code == 200
        assert "access_token" in r.json()
    finally:
        monkeypatch.delenv("VOICECODE_API_KEY", raising=False)


def test_livekit_token_returns_jwt_and_server_url(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVEKIT_API_KEY", "devkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secretsecretsecretsecretsecret12")
    monkeypatch.setenv("LIVEKIT_URL", "ws://127.0.0.1:7880")
    monkeypatch.delenv("VOICECODE_LIVEKIT_WS_URL", raising=False)
    monkeypatch.delenv("LIVEKIT_CLIENT_URL", raising=False)
    monkeypatch.delenv("VOICECODE_PUBLIC_HOST", raising=False)

    r = client.get("/v1/livekit/token", params={"room": "test-room", "identity": "p1", "ttl": 3600})
    assert r.status_code == 200
    data = r.json()
    assert data["room_name"] == "test-room"
    assert data["participant_identity"] == "p1"
    assert data["expires_in"] == 3600
    assert data["server_url"] == "ws://127.0.0.1:7880"
    assert data["access_token"] == data["token"]
    assert len(data["access_token"]) > 50


def test_auth_required_when_api_key_set(
    client: TestClient,
    openai_upstream_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "http")
    monkeypatch.setenv("VOICECODE_UPSTREAM_BASE_URL", openai_upstream_url)
    monkeypatch.setenv("VOICECODE_API_KEY", "test-secret-key")
    try:
        r = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "x"}], "stream": False},
        )
        assert r.status_code == 401

        r2 = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "x"}], "stream": False},
            headers={"Authorization": "Bearer test-secret-key"},
        )
        assert r2.status_code == 200
        assert "hello" in r2.json()["choices"][0]["message"]["content"]
    finally:
        monkeypatch.delenv("VOICECODE_API_KEY", raising=False)
