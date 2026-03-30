"""Resolve mlx-audio TTS backend (Kokoro vs Qwen3-TTS) from env / model id."""

from __future__ import annotations

import os
from typing import Any, Literal

MLX_TTS_KIND_KOKORO = "kokoro"
MLX_TTS_KIND_QWEN3 = "qwen3_tts"

MlxTtsKind = Literal["kokoro", "qwen3_tts"]

# Kokoro pipeline single-letter lang_code → Qwen3 ``generate(lang_code=...)`` strings.
_KOKORO_LANG_TO_QWEN3: dict[str, str] = {
    "a": "english",
    "b": "english",
    "z": "chinese",
    "j": "japanese",
    "e": "spanish",
    "f": "french",
    "h": "hindi",
    "i": "italian",
    "p": "portuguese",
}

_QWEN3_NATIVE_LANG_PREFIXES = (
    "auto",
    "chinese",
    "english",
    "japanese",
    "spanish",
    "french",
    "hindi",
    "italian",
    "portuguese",
    "cantonese",
)


def resolve_mlx_tts_kind(model_id: str | None = None) -> MlxTtsKind:
    """
    Decide which mlx-audio TTS integration to use.

    Precedence:
      1. ``VOICECODE_MLX_TTS_MODEL_KIND`` or ``VOICECODE_MLX_TTS_BACKEND``:
         ``kokoro`` | ``qwen3`` | ``qwen3_tts``
      2. Else infer from model id: substring ``qwen3`` → ``qwen3_tts``, else ``kokoro``.
    """
    raw = (os.environ.get("VOICECODE_MLX_TTS_MODEL_KIND") or os.environ.get("VOICECODE_MLX_TTS_BACKEND") or "").strip().lower()
    if raw in ("qwen3", "qwen3_tts", "qwen"):
        return MLX_TTS_KIND_QWEN3
    if raw in ("kokoro", "kokoro_tts", "kokoro-tts"):
        return MLX_TTS_KIND_KOKORO
    if model_id and str(model_id).strip():
        mid = str(model_id).strip().lower()
    else:
        from voice_agent.tts_mlx_audio import resolve_mlx_tts_model_id

        mid = resolve_mlx_tts_model_id().strip().lower()
    if "qwen3" in mid:
        return MLX_TTS_KIND_QWEN3
    return MLX_TTS_KIND_KOKORO


def lang_code_for_mlx_generate(kind: str, stored_lang_code: str) -> str:
    """
    Map session/env language to the value passed to ``model.generate(..., lang_code=...)``.

    Kokoro uses one-letter codes (``z``, ``a``, …). Qwen3-TTS expects names like ``chinese``, ``english``, ``auto``.
    If ``stored_lang_code`` already looks like a Qwen3 name, it is passed through.
    """
    s = (stored_lang_code or "").strip().lower()
    if not s:
        return "auto" if kind == MLX_TTS_KIND_QWEN3 else "z"
    if kind != MLX_TTS_KIND_QWEN3:
        return s
    if len(s) == 1 and s in _KOKORO_LANG_TO_QWEN3:
        return _KOKORO_LANG_TO_QWEN3[s]
    if s.startswith(_QWEN3_NATIVE_LANG_PREFIXES):
        return s
    return "auto"


def mlx_generate_extra_kwargs(kind: str) -> dict[str, Any]:
    """Extra keyword arguments for ``model.generate`` (e.g. disable tqdm on Qwen3)."""
    if kind == MLX_TTS_KIND_QWEN3:
        return {"verbose": False}
    return {}


def merge_mlx_generate_kwargs(
    *,
    kind: str,
    text: str,
    voice: str,
    stored_lang_code: str,
    speed: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "text": text,
        "voice": voice,
        "lang_code": lang_code_for_mlx_generate(kind, stored_lang_code),
        "speed": speed,
    }
    out.update(mlx_generate_extra_kwargs(kind))
    return out
