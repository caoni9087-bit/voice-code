"""
Speech-to-text via ``mlx-audio`` STT (Whisper and other models on Apple Silicon).

Env:
  VOICECODE_MLX_ASR_MODEL: Hugging Face repo (default ``mlx-community/whisper-large-v3-turbo-asr-fp16``)
  VOICECODE_WHISPER_LANGUAGE: language code for decoding (e.g. ``zh``, ``en``)
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from livekit.agents import LanguageCode, stt, utils
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType, STTCapabilities
from livekit.agents.types import NOT_GIVEN, APIConnectOptions, NotGivenOr
from livekit.agents.utils import is_given

from voice_agent.stt_audio import frames_to_mono_float32

logger = logging.getLogger("voice_agent.stt.mlx_audio")

DEFAULT_MLX_ASR_MODEL = "mlx-community/whisper-large-v3-turbo-asr-fp16"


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
        self._language = language or os.environ.get("VOICECODE_WHISPER_LANGUAGE", "zh")
        self._model = None
        logger.info("mlx-audio STT model=%s language=%s", self._model_id, self._language)

    def _get_model(self):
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
            return SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[SpeechData(language=LanguageCode(lang), text="")],
            )

        dur_s = float(audio.size) / 16000.0
        logger.info(
            "[voicecode][stt] mlx-audio dispatch to whisper samples=%d duration_s=%.3f lang=%s",
            int(audio.size),
            dur_s,
            lang,
        )

        def _run() -> str:
            model = self._get_model()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = Path(f.name)
            try:
                _write_float32_mono_wav(wav_path, audio, 16000)
                gen_kw: dict = {"verbose": False}
                if lang:
                    gen_kw["language"] = lang
                sig = inspect.signature(model.generate)
                gen_kw = {k: v for k, v in gen_kw.items() if k in sig.parameters}
                out = model.generate(str(wav_path), **gen_kw)
                text = getattr(out, "text", None)
                if text is None and isinstance(out, str):
                    text = out
                if text is None:
                    text = str(out)
                return str(text).strip()
            finally:
                wav_path.unlink(missing_ok=True)

        text = await asyncio.to_thread(_run)
        preview = text[:120] + ("…" if len(text) > 120 else "")
        logger.info(
            "[voicecode][stt] mlx-audio whisper done chars=%d text=%r",
            len(text),
            preview,
        )
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[SpeechData(language=LanguageCode(lang), text=text)],
        )

    async def aclose(self) -> None:
        return
