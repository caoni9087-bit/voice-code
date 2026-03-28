"""
Local STT using faster-whisper (Cursor `livekit-plugins-whisper` is not on PyPI mirrors;
this module is API-compatible with StreamAdapter + Silero VAD).

Env:
  HF_ENDPOINT: optional Hugging Face API mirror, e.g. `https://hf-mirror.com` (must be set before import)
  VOICECODE_WHISPER_MODEL: default ``large-v3-turbo`` (~1.55B INT8, ~1.5GB on disk)
  VOICECODE_WHISPER_COMPUTE_TYPE: default ``int8`` (quantized; ~3–4GB VRAM per stream on GPU)
  VOICECODE_WHISPER_DEVICE: default ``cuda`` (Linux GPU). Apple Silicon: set ``mps`` — mapped to ``cpu`` (CTranslate2 has no MPS; INT8 CPU on M-series is used).
  VOICECODE_WHISPER_LANGUAGE: optional; unset / empty / ``auto`` → auto-detect. Else ISO 639-1 (e.g. ``zh``).
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

import numpy as np
from faster_whisper import WhisperModel

from livekit.agents import LanguageCode, stt, utils
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType, STTCapabilities
from livekit.agents.types import NOT_GIVEN, APIConnectOptions, NotGivenOr
from livekit.agents.utils import is_given

from voice_agent.stt_audio import frames_to_mono_float32
from voice_agent.stt_language import language_code_for_speech_event, parse_whisper_language_env

logger = logging.getLogger("voice_agent.stt.faster_whisper")

# Whisper large-v3-turbo: ~1.55B params, INT8 ~1.5GB; same class as v3, ~2× faster inference.
DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_WHISPER_DEVICE = "cuda"
DEFAULT_WHISPER_COMPUTE_TYPE = "int8"


def resolve_whisper_device_for_ctranslate2(device: str) -> str:
    """Map user-facing device names to values supported by faster-whisper / CTranslate2.

    CTranslate2 only supports ``cpu``, ``cuda``, and ``auto`` — there is no PyTorch-style MPS
    backend. On Apple Silicon, set ``VOICECODE_WHISPER_DEVICE=mps`` in ``.env`` to express
    intent; we run on **CPU** with INT8 (still efficient on M-series).
    """
    d = device.strip().lower()
    if d in ("mps", "metal"):
        if sys.platform == "darwin":
            logger.info(
                "VOICECODE_WHISPER_DEVICE=%s: faster-whisper uses CTranslate2 (no MPS/Metal GPU); "
                "using CPU + INT8 on Apple Silicon.",
                d,
            )
        else:
            logger.warning(
                "VOICECODE_WHISPER_DEVICE=%s is for Apple GPUs; this host is not macOS — using cpu",
                d,
            )
        return "cpu"
    return d


class FasterWhisperSTT(stt.STT):
    def __init__(
        self,
        *,
        model_size: str | None = None,
        compute_type: str | None = None,
        device: str | None = None,
        language: str | None = None,
        whisper_model: WhisperModel | None = None,
    ) -> None:
        super().__init__(
            capabilities=STTCapabilities(
                streaming=False,
                interim_results=False,
            )
        )
        self._model_size = model_size or os.environ.get("VOICECODE_WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
        self._compute_type = compute_type or os.environ.get(
            "VOICECODE_WHISPER_COMPUTE_TYPE",
            DEFAULT_WHISPER_COMPUTE_TYPE,
        )
        raw_device = device or os.environ.get("VOICECODE_WHISPER_DEVICE", DEFAULT_WHISPER_DEVICE)
        self._device = resolve_whisper_device_for_ctranslate2(raw_device)
        self._language = language if language is not None else parse_whisper_language_env()

        if whisper_model is not None:
            self._model = whisper_model
        else:
            logger.info(
                "loading faster-whisper model=%s compute_type=%s device=%s",
                self._model_size,
                self._compute_type,
                self._device,
            )
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )

    @property
    def model(self) -> str:
        return f"faster-whisper-{self._model_size}"

    @property
    def provider(self) -> str:
        return "faster-whisper"

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> SpeechEvent:
        lang = language if is_given(language) else self._language
        audio = frames_to_mono_float32(buffer, target_sr=16000)
        if audio.size == 0:
            logger.info("[voicecode][stt] faster-whisper skip empty buffer")
            tag = language_code_for_speech_event(None, lang)
            return SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[SpeechData(language=LanguageCode(tag), text="")],
            )

        dur_s = float(audio.size) / 16000.0
        logger.info(
            "[voicecode][stt] faster-whisper dispatch samples=%d duration_s=%.3f lang=%s",
            int(audio.size),
            dur_s,
            lang or "auto",
        )

        def _run() -> tuple[str, str | None]:
            segments, info = self._model.transcribe(
                audio,
                language=lang or None,
                beam_size=5,
                vad_filter=True,
            )
            text = "".join(s.text for s in segments).strip()
            detected = getattr(info, "language", None)
            return text, detected if isinstance(detected, str) else None

        text, detected = await asyncio.to_thread(_run)
        tag = language_code_for_speech_event(detected, lang)
        preview = text[:120] + ("…" if len(text) > 120 else "")
        logger.info(
            "[voicecode][stt] faster-whisper done chars=%d language=%s text=%r",
            len(text),
            tag,
            preview,
        )
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[SpeechData(language=LanguageCode(tag), text=text)],
        )

    async def aclose(self) -> None:
        return
