"""Detect when the full MLX-Audio stack (ASR + TTS) should be used."""

from __future__ import annotations

import os
import sys


def default_whisper_backend() -> str:
    """When ``VOICECODE_WHISPER_BACKEND`` is unset: ``mlx`` on macOS, ``faster`` elsewhere."""
    return "mlx" if sys.platform == "darwin" else "faster"


def use_mlx_audio_stack() -> bool:
    """True on macOS when the effective backend is MLX (default) or explicitly ``mlx`` / aliases."""
    if sys.platform != "darwin":
        return False
    b = (os.environ.get("VOICECODE_WHISPER_BACKEND") or default_whisper_backend()).lower().strip()
    return b in ("mlx", "mlx-whisper", "mlx_whisper", "mlx-audio", "mlx_audio")


def use_mlx_for_http_tts_bridge() -> bool:
    """
    Whether ``llm_server`` ``POST /v1/audio/speech`` should try mlx-audio (WAV) first.

    Set ``VOICECODE_HTTP_TTS_FORCE_EDGE=1`` to always use Edge MP3 on the bridge (avoids mlx
    optional deps / model download issues while keeping worker STT on MLX).
    """
    if (os.environ.get("VOICECODE_HTTP_TTS_FORCE_EDGE") or "").strip().lower() in ("1", "true", "yes"):
        return False
    return use_mlx_audio_stack()
