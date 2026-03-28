"""``build_tts`` prefers in-process Edge for local OpenAI-style URLs."""

from __future__ import annotations

import sys

import pytest
from livekit.plugins import openai as lk_openai

from voice_agent.tts_edge import EdgeTTS
from voice_agent.tts_factory import build_tts


def test_build_tts_edge_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "faster")
    monkeypatch.setenv("VOICECODE_TTS_BACKEND", "edge")
    t = build_tts()
    assert isinstance(t, EdgeTTS)


def test_build_tts_openai_local_url_uses_in_process_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "faster")
    monkeypatch.setenv("VOICECODE_TTS_BACKEND", "openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8099/v1")
    monkeypatch.delenv("VOICECODE_TTS_USE_REMOTE_OPENAI", raising=False)
    t = build_tts()
    assert isinstance(t, EdgeTTS)


def test_build_tts_openai_api_host_uses_remote_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "faster")
    monkeypatch.setenv("VOICECODE_TTS_BACKEND", "openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    t = build_tts()
    assert isinstance(t, lk_openai.TTS)


def test_build_tts_openai_remote_flag_uses_remote_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "faster")
    monkeypatch.setenv("VOICECODE_TTS_BACKEND", "openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8099/v1")
    monkeypatch.setenv("VOICECODE_TTS_USE_REMOTE_OPENAI", "1")
    t = build_tts()
    assert isinstance(t, lk_openai.TTS)


@pytest.mark.skipif(sys.platform != "darwin", reason="mlx-audio stack only on macOS")
def test_build_tts_mlx_stack_uses_fallback_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mlx_audio")
    from livekit.agents.tts import FallbackAdapter

    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "mlx")
    t = build_tts()
    assert isinstance(t, FallbackAdapter)
