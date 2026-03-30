"""
Real Codex through ``llm_server`` HTTP routes (same code path as production).

Uses ``TestClient`` against ``voice_agent.llm.service.app`` with
``VOICECODE_LLM_BACKEND=codex`` — **no** monkeypatch of ``get_llm_provider``; the factory
returns ``CodexCliProvider`` and spawns ``codex exec --json`` like a running bridge.

Requires ``codex`` on PATH and a working ``codex auth`` session (proxy is set in tests to
``http://127.0.0.1:1087``; override via environment if your setup differs).
If ``VOICECODE_API_KEY`` is set in the environment, requests include the same Bearer token.
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

import voice_agent.llm.service as llm_service


def _auth_headers() -> dict[str, str]:
    key = (os.environ.get("VOICECODE_API_KEY") or "").strip()
    if key:
        return {"Authorization": f"Bearer {key}"}
    return {}


# Long-running ``codex exec`` — per-request timeout (Starlette TestClient has no ctor timeout).
_REQUEST_TIMEOUT_S = 300.0


@pytest.fixture
def client() -> TestClient:
    return TestClient(llm_service.app)


def _apply_codex_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_LLM_BACKEND", "codex")
    monkeypatch.setenv("CTI_PROXY", "http://127.0.0.1:1087")
    monkeypatch.setenv("CTI_CODEX_USE_LOGIN", "1")
    monkeypatch.delenv("VOICECODE_PASSTHROUGH", raising=False)
    monkeypatch.delenv("VOICECODE_CODEX_PROXY", raising=False)


def test_chat_completions_non_stream_real_codex(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _apply_codex_env(monkeypatch)
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": "Reply with exactly the single word: OK"},
            ],
            "stream": False,
        },
        headers=_auth_headers(),
        timeout=_REQUEST_TIMEOUT_S,
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["choices"][0]["message"]["role"] == "assistant"
    content = (data["choices"][0]["message"]["content"] or "").strip()
    joined = content.upper()
    assert "OK" in joined or len(content) > 0


def test_chat_completions_stream_real_codex_sse(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _apply_codex_env(monkeypatch)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": "Reply with exactly the single word: OK"},
            ],
            "stream": True,
        },
        headers=_auth_headers(),
        timeout=_REQUEST_TIMEOUT_S,
    ) as resp:
        assert resp.status_code == 200, resp.text
        raw = "".join(resp.iter_text())
    assert "data:" in raw
    assert "[DONE]" in raw
    assert len(raw.strip()) > 0


def test_voicecode_stream_ndjson_real_codex(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _apply_codex_env(monkeypatch)
    hdrs = {**_auth_headers(), "Accept": "application/x-ndjson"}
    r = client.post(
        "/v1/voicecode/stream",
        json={"messages": [{"role": "user", "content": "Say OK in one word."}], "stream": True},
        headers=hdrs,
        timeout=_REQUEST_TIMEOUT_S,
    )
    assert r.status_code == 200, r.text
    assert '"type": "text"' in r.text or '"type":"text"' in r.text
    assert len(r.text.strip()) > 0
