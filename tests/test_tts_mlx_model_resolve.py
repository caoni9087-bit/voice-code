"""``resolve_mlx_tts_model_id`` env precedence (no mlx-audio import required)."""

from __future__ import annotations

import pytest

from voice_agent.tts_mlx_audio import DEFAULT_MLX_TTS_MODEL, resolve_mlx_tts_model_id


def test_resolve_mlx_tts_model_id_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_MLX_TTS_MODEL", raising=False)
    monkeypatch.delenv("VOICECODE_TTS_MODEL", raising=False)
    assert resolve_mlx_tts_model_id() == DEFAULT_MLX_TTS_MODEL


def test_resolve_mlx_tts_model_id_generic_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_MLX_TTS_MODEL", raising=False)
    monkeypatch.setenv("VOICECODE_TTS_MODEL", "org/custom-tts")
    assert resolve_mlx_tts_model_id() == "org/custom-tts"


def test_resolve_mlx_tts_model_id_mlx_env_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_TTS_MODEL", "org/generic")
    monkeypatch.setenv("VOICECODE_MLX_TTS_MODEL", "mlx-community/explicit")
    assert resolve_mlx_tts_model_id() == "mlx-community/explicit"


def test_resolve_mlx_tts_model_id_explicit_arg_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_MLX_TTS_MODEL", "mlx-community/explicit")
    monkeypatch.setenv("VOICECODE_TTS_MODEL", "org/generic")
    assert resolve_mlx_tts_model_id("ctor/model") == "ctor/model"
