"""Select STT implementation via ``VOICECODE_WHISPER_BACKEND``.

Recognition runs **in the LiveKit worker process** (faster-whisper or mlx-audio); there is no ASR on ``llm_server``.
"""

from __future__ import annotations

import os

from livekit.agents import stt

from voice_agent.mlx_audio_config import default_whisper_backend


def build_stt() -> stt.STT:
    """Return ``MlxAudioSTT`` on macOS by default, else ``FasterWhisperSTT``; override with ``VOICECODE_WHISPER_BACKEND``."""
    backend = (os.environ.get("VOICECODE_WHISPER_BACKEND") or default_whisper_backend()).lower().strip()
    if backend in ("mlx", "mlx-whisper", "mlx_whisper", "mlx-audio", "mlx_audio"):
        from voice_agent.stt_mlx_audio import MlxAudioSTT

        return MlxAudioSTT()
    if backend in ("faster", "faster-whisper", "faster_whisper", "ctranslate2", "ct2"):
        from voice_agent.stt_faster_whisper import FasterWhisperSTT

        return FasterWhisperSTT()
    raise ValueError(
        f"Unknown VOICECODE_WHISPER_BACKEND={backend!r}; use 'faster' or 'mlx'"
    )
