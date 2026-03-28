"""
Speech-to-text via ``mlx-audio`` STT (Whisper and other models on Apple Silicon).

Env:
  VOICECODE_MLX_ASR_MODEL: Hugging Face repo (default ``mlx-community/whisper-large-v3-turbo-asr-fp16``)
  VOICECODE_WHISPER_LANGUAGE: optional; unset / empty / ``auto`` → Whisper auto language detection.
    Set to ``zh``, ``en``, etc. to force decoding language.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import sys
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np
from livekit.agents import LanguageCode, stt, utils
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType, STTCapabilities
from livekit.agents.types import NOT_GIVEN, APIConnectOptions, NotGivenOr
from livekit.agents.utils import is_given

from voice_agent.mlx_inference_lock import MLX_GPU_LOCK
from voice_agent.stt_audio import frames_to_mono_float32
from voice_agent.voicecode_dashboard_events import append_event
from voice_agent.stt_language import language_code_for_speech_event, parse_whisper_language_env

logger = logging.getLogger("voice_agent.stt.mlx_audio")

DEFAULT_MLX_ASR_MODEL = "mlx-community/whisper-large-v3-turbo-asr-fp16"

# Lazy STT model load (disk/HF); keep outside MLX_GPU_LOCK so we do not hold GPU mutex during I/O.
_stt_model_init_lock = threading.Lock()


def _write_float32_mono_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm = (audio * 32767.0).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class MlxAudioSTT(stt.STT):
    def __init__(
        self,
        *,
        model_id: str | None = None,
        language: str | None = None,
    ) -> None:
        if sys.platform != "darwin":
            raise RuntimeError("mlx-audio STT only runs on macOS (Apple Silicon).")
        try:
            import mlx_audio  # noqa: F401
        except ImportError as e:
            raise RuntimeError("mlx-audio is not installed. Run: uv sync --extra mlx") from e

        super().__init__(
            capabilities=STTCapabilities(
                streaming=False,
                interim_results=False,
            )
        )
        self._model_id = model_id or os.environ.get(
            "VOICECODE_MLX_ASR_MODEL",
            DEFAULT_MLX_ASR_MODEL,
        )
        self._language = language if language is not None else parse_whisper_language_env()
        self._model = None
        logger.info(
            "mlx-audio STT model=%s language=%s",
            self._model_id,
            self._language or "auto",
        )

    def _get_model(self):
        if self._model is not None:
            return self._model
        with _stt_model_init_lock:
            if self._model is None:
                from mlx_audio.stt import load

                self._model = load(self._model_id)
        return self._model

    @property
    def model(self) -> str:
        return f"mlx-audio-stt:{self._model_id}"

    @property
    def provider(self) -> str:
        return "mlx-audio"

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> SpeechEvent:
        _ = conn_options
        lang = language if is_given(language) else self._language
        audio = frames_to_mono_float32(buffer, target_sr=16000)
        if audio.size == 0:
            logger.info("[voicecode][stt] mlx-audio whisper skip empty buffer")
            tag = language_code_for_speech_event(None, lang)
            return SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[SpeechData(language=LanguageCode(tag), text="")],
            )

        dur_s = float(audio.size) / 16000.0
        logger.info(
            "[voicecode][stt] mlx-audio dispatch to whisper samples=%d duration_s=%.3f lang=%s",
            int(audio.size),
            dur_s,
            lang or "auto",
        )
        append_event(
            "stt_whisper_dispatch",
            samples=int(audio.size),
            duration_s=round(dur_s, 4),
            lang=lang or "auto",
        )

        def _run() -> tuple[str, str | None]:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = Path(f.name)
            try:
                _write_float32_mono_wav(wav_path, audio, 16000)
                model = self._get_model()
                gen_kw: dict = {"verbose": False}
                if lang:
                    gen_kw["language"] = lang
                sig = inspect.signature(model.generate)
                gen_kw = {k: v for k, v in gen_kw.items() if k in sig.parameters}
                with MLX_GPU_LOCK:
                    out = model.generate(str(wav_path), **gen_kw)
                text = getattr(out, "text", None)
                detected = getattr(out, "language", None)
                if text is None and isinstance(out, str):
                    text = out
                if text is None:
                    text = str(out)
                return str(text).strip(), detected if isinstance(detected, str) else None
            finally:
                wav_path.unlink(missing_ok=True)

        text, detected = await asyncio.to_thread(_run)
        tag = language_code_for_speech_event(detected, lang)
        preview = text[:120] + ("…" if len(text) > 120 else "")
        logger.info(
            "[voicecode][stt] mlx-audio whisper done chars=%d language=%s text=%r",
            len(text),
            tag,
            preview,
        )
        append_event(
            "stt_whisper_result",
            chars=len(text),
            language=tag,
            text_preview=preview[:500],
        )
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[SpeechData(language=LanguageCode(tag), text=text)],
        )

    async def aclose(self) -> None:
        return
