"""Select TTS implementation (Edge / OpenAI / mlx-audio).

LiveKit worker uses **in-process** synthesis for the common case: ``edge`` (default) or
``openai`` when the configured base URL points at this project's local LLM bridge — same
Edge TTS as ``POST /v1/audio/speech``, without an extra HTTP hop through ``llm_server``.
Remote OpenAI (or Azure OpenAI) TTS uses ``livekit.plugins.openai.TTS`` when
``VOICECODE_TTS_USE_REMOTE_OPENAI=1`` or the base URL host is OpenAI/Azure.

MLX stack TTS model id: ``VOICECODE_MLX_TTS_MODEL`` or ``VOICECODE_TTS_MODEL`` (see
``voice_agent.tts_mlx_audio.resolve_mlx_tts_model_id``); kind (Kokoro vs Qwen3-TTS) from
``voice_agent.tts_mlx_kind.resolve_mlx_tts_kind``. Remote OpenAI TTS model:
``VOICECODE_OPENAI_TTS_MODEL`` or ``VOICECODE_TTS_MODEL``.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from livekit.agents.tts import FallbackAdapter
from livekit.plugins import openai

from voice_agent.mlx_audio_config import use_mlx_audio_stack
from voice_agent.tts_edge import EdgeTTS

if TYPE_CHECKING:
    from voice_agent.tts_mlx_audio import MlxAudioTTS

logger = logging.getLogger("voice_agent.tts_factory")


def _should_use_remote_openai_tts() -> bool:
    if os.environ.get("VOICECODE_TTS_USE_REMOTE_OPENAI", "").lower() in ("1", "true", "yes"):
        return True
    base = (os.environ.get("VOICECODE_TTS_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "").lower()
    if "api.openai.com" in base:
        return True
    if "openai.azure.com" in base:
        return True
    return False


def build_tts() -> EdgeTTS | openai.TTS | MlxAudioTTS | FallbackAdapter:
    """Return TTS backend; on macOS, mlx-audio when ``use_mlx_audio_stack()`` (default backend is mlx there)."""
    if use_mlx_audio_stack():
        from voice_agent.tts_mlx_audio import MlxAudioTTS

        mlx = MlxAudioTTS()
        edge = EdgeTTS()
        logger.info(
            "TTS: mlx-audio (%s) primary, Edge TTS fallback on error (livekit.agents.tts.FallbackAdapter)",
            mlx.mlx_tts_kind,
        )
        return FallbackAdapter(
            [mlx, edge],
            sample_rate=max(mlx.sample_rate, edge.sample_rate),
        )

    backend = (os.environ.get("VOICECODE_TTS_BACKEND") or "edge").lower().strip()
    if backend == "openai" and _should_use_remote_openai_tts():
        tts_model = (
            os.environ.get("VOICECODE_OPENAI_TTS_MODEL")
            or os.environ.get("VOICECODE_TTS_MODEL")
            or "gpt-4o-mini-tts"
        )
        tts_voice = os.environ.get("VOICECODE_TTS_VOICE", "ash")
        api_key = os.environ.get("OPENAI_API_KEY", "sk-local")
        base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8099/v1")
        tts_base = os.environ.get("VOICECODE_TTS_BASE_URL") or base_url
        return openai.TTS(
            model=tts_model,
            voice=tts_voice,
            api_key=api_key,
            base_url=tts_base,
        )
    if backend == "openai":
        logger.info(
            "VOICECODE_TTS_BACKEND=openai with a non-remote base URL: using in-process Edge TTS in the worker "
            "(same engine as the LLM bridge default). Set VOICECODE_TTS_USE_REMOTE_OPENAI=1 and point "
            "OPENAI_BASE_URL / VOICECODE_TTS_BASE_URL at api.openai.com (or Azure) for HTTP OpenAI TTS."
        )
    return EdgeTTS()
