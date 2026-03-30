"""
Optional real ``codex exec`` chat (same env as .env: ``CTI_PROXY`` + ``CTI_CODEX_USE_LOGIN=1``).

Run with network and local Codex CLI:

  CTI_PROXY=http://127.0.0.1:1087 CTI_CODEX_USE_LOGIN=1 VOICECODE_TEST_CODEX=1 uv run pytest tests/test_codex_chat_experiment.py -v

Requires ``codex`` on PATH and a working ``codex auth login`` (and proxy if needed).
"""

from __future__ import annotations

import os
import shutil

import pytest

from voice_agent.llm.providers.base import StreamChatParams
from voice_agent.llm.providers.codex_provider import CodexCliProvider
from voice_agent.llm.events import NormalizedEventType


def _network_enabled() -> bool:
    return os.environ.get("VOICECODE_TEST_NETWORK", "1") == "1"


def _codex_experiment_enabled() -> bool:
    return os.environ.get("VOICECODE_TEST_CODEX", "").strip().lower() in ("1", "true", "yes")


def _codex_on_path() -> bool:
    return shutil.which("codex") is not None


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _network_enabled() or not _codex_experiment_enabled() or not _codex_on_path(),
    reason="Set VOICECODE_TEST_CODEX=1, VOICECODE_TEST_NETWORK=1, and install `codex` on PATH",
)
async def test_codex_real_chat_stream_minimal(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end chat with Codex CLI using the same proxy/login env as llm_server."""
    monkeypatch.setenv("CTI_PROXY", "http://127.0.0.1:1087")
    monkeypatch.setenv("CTI_CODEX_USE_LOGIN", "1")
    monkeypatch.delenv("VOICECODE_CODEX_PROXY", raising=False)

    provider = CodexCliProvider()
    params = StreamChatParams(
        messages=[{"role": "user", "content": "Reply with exactly the single word: OK"}],
        model=None,
        stream=True,
        session_id="pytest-codex",
    )

    texts: list[str] = []
    errors: list[str] = []
    async for ev in provider.stream_chat(params):
        if ev.type == NormalizedEventType.text and isinstance(ev.data, str):
            texts.append(ev.data)
        if ev.type == NormalizedEventType.error and isinstance(ev.data, str):
            errors.append(ev.data)

    assert not errors, f"codex errors: {errors!r}"
    joined = "".join(texts).strip().upper()
    assert "OK" in joined or len(joined) > 0

