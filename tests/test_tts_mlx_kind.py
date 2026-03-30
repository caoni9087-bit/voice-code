"""``resolve_mlx_tts_kind`` / ``lang_code_for_mlx_generate`` (no mlx-audio import)."""

from __future__ import annotations

import pytest

from voice_agent.tts_mlx_kind import (
    MLX_TTS_KIND_KOKORO,
    MLX_TTS_KIND_QWEN3,
    lang_code_for_mlx_generate,
    merge_mlx_generate_kwargs,
    resolve_mlx_tts_kind,
)


def test_resolve_mlx_tts_kind_explicit_qwen3(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_MLX_TTS_MODEL_KIND", raising=False)
    monkeypatch.delenv("VOICECODE_MLX_TTS_BACKEND", raising=False)
    monkeypatch.setenv("VOICECODE_MLX_TTS_MODEL_KIND", "qwen3")
    assert resolve_mlx_tts_kind("mlx-community/Kokoro-82M-bf16") == MLX_TTS_KIND_QWEN3


def test_resolve_mlx_tts_kind_explicit_kokoro(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_MLX_TTS_MODEL_KIND", "kokoro")
    monkeypatch.setenv("VOICECODE_MLX_TTS_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16")
    assert resolve_mlx_tts_kind() == MLX_TTS_KIND_KOKORO


def test_resolve_mlx_tts_kind_infer_from_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_MLX_TTS_MODEL_KIND", raising=False)
    monkeypatch.delenv("VOICECODE_MLX_TTS_BACKEND", raising=False)
    assert resolve_mlx_tts_kind("mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16") == MLX_TTS_KIND_QWEN3
    assert resolve_mlx_tts_kind("mlx-community/Kokoro-82M-bf16") == MLX_TTS_KIND_KOKORO


def test_lang_code_for_mlx_generate_qwen3_maps_kokoro_letters() -> None:
    assert lang_code_for_mlx_generate(MLX_TTS_KIND_QWEN3, "z") == "chinese"
    assert lang_code_for_mlx_generate(MLX_TTS_KIND_QWEN3, "a") == "english"


def test_merge_mlx_generate_kwargs_qwen3_sets_verbose_false() -> None:
    kw = merge_mlx_generate_kwargs(
        kind=MLX_TTS_KIND_QWEN3,
        text="hi",
        voice="Chelsie",
        stored_lang_code="z",
        speed=1.0,
    )
    assert kw["verbose"] is False
    assert kw["lang_code"] == "chinese"
