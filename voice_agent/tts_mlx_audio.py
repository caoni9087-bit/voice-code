"""
Text-to-speech via ``mlx-audio`` (Kokoro or Qwen3-TTS on Apple Silicon).

Env:
  VOICECODE_MLX_TTS_MODEL: Hugging Face repo (default ``mlx-community/Kokoro-82M-bf16``); overrides VOICECODE_TTS_MODEL
  VOICECODE_TTS_MODEL: Hugging Face repo for mlx-audio when VOICECODE_MLX_TTS_MODEL is unset (same default as above)
  VOICECODE_MLX_TTS_MODEL_KIND / VOICECODE_MLX_TTS_BACKEND: optional ``kokoro`` | ``qwen3`` | ``qwen3_tts``; else inferred from model id (``qwen3`` in name → Qwen3-TTS).
  VOICECODE_MLX_TTS_VOICE: primary voice env (Kokoro id or Qwen3 speaker name)
  VOICECODE_QWEN3_TTS_VOICE: default Qwen3 speaker when ``VOICECODE_MLX_TTS_VOICE`` is unset (default ``Chelsie``)
  VOICECODE_MLX_TTS_LANG_CODE: stored language (Kokoro one-letter ``z``/``a``/…; mapped for Qwen3 at ``generate`` time)
  VOICECODE_QWEN3_TTS_LANG_CODE: optional override for Qwen3 stored lang when MLX lang unset
  VOICECODE_MLX_TTS_SPEED: float speed (default ``1.0``)

Concurrency: STT and TTS share :data:`voice_agent.mlx_inference_lock.MLX_GPU_LOCK`
around ``model.generate(...)`` only (not around I/O or model load). A per-instance
lock still guards lazy ``load_model``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading

import numpy as np
from livekit.agents import tts
from livekit.agents._exceptions import APIError
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.utils import shortuuid

from voice_agent.espeak_data_env import apply_espeak_data_path_env
from voice_agent.mlx_inference_lock import MLX_GPU_LOCK
from voice_agent.tts_input_log import log_tts_input
from voice_agent.tts_mlx_kind import (
    MLX_TTS_KIND_QWEN3,
    merge_mlx_generate_kwargs,
    resolve_mlx_tts_kind,
)
from voice_agent.voicecode_dashboard_events import append_event

logger = logging.getLogger("voice_agent.tts.mlx_audio")

DEFAULT_MLX_TTS_MODEL = "mlx-community/Kokoro-82M-bf16"
DEFAULT_MLX_TTS_VOICE = "zf_xiaobei"
DEFAULT_MLX_TTS_LANG_CODE = "z"


def resolve_mlx_tts_model_id(explicit: str | None = None) -> str:
    """HF repo id for mlx-audio TTS (Kokoro, Qwen3-TTS, …). MLX-specific env wins over generic."""
    return (
        explicit
        or os.environ.get("VOICECODE_MLX_TTS_MODEL")
        or os.environ.get("VOICECODE_TTS_MODEL")
        or DEFAULT_MLX_TTS_MODEL
    )


def _patch_misaki_espeak_phonemizer_compat() -> None:
    """misaki 0.9 calls ``EspeakWrapper.set_data_path``; phonemizer 3.x removed it (path comes from the library)."""
    try:
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
    except ImportError:
        return
    if hasattr(EspeakWrapper, "set_data_path"):
        return

    @classmethod
    def set_data_path(cls, path: str) -> None:
        _ = path

    EspeakWrapper.set_data_path = set_data_path  # type: ignore[method-assign]


# Lazy model load (disk/HF); held outside MLX_GPU_LOCK — see mlx_inference_lock module doc.
_mlx_tts_model_init_lock = threading.Lock()


def _audio_samples_to_numpy(audio) -> np.ndarray:
    """Normalize mlx ``mx.array`` or other array-likes to 1-D float32 numpy."""
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        if isinstance(audio, mx.array):
            mx.eval(audio)
            audio = np.array(audio)
    except Exception:
        pass
    return np.asarray(audio, dtype=np.float32).reshape(-1)


class MlxAudioTTS(tts.TTS):
    def __init__(
        self,
        *,
        model_id: str | None = None,
        voice: str | None = None,
        lang_code: str | None = None,
        speed: float | None = None,
    ) -> None:
        if sys.platform != "darwin":
            raise RuntimeError("mlx-audio TTS only runs on macOS (Apple Silicon).")
        apply_espeak_data_path_env()
        _patch_misaki_espeak_phonemizer_compat()
        try:
            import mlx_audio  # noqa: F401
        except ImportError as e:
            raise RuntimeError("mlx-audio is not installed. Run: uv sync --extra mlx") from e

        self._model_id = resolve_mlx_tts_model_id(model_id)
        self._mlx_tts_kind = resolve_mlx_tts_kind(self._model_id)
        if voice is not None:
            self._voice = voice
        else:
            mxv = os.environ.get("VOICECODE_MLX_TTS_VOICE")
            if mxv:
                self._voice = mxv
            elif self._mlx_tts_kind == MLX_TTS_KIND_QWEN3:
                self._voice = os.environ.get("VOICECODE_QWEN3_TTS_VOICE", "Chelsie")
            else:
                self._voice = DEFAULT_MLX_TTS_VOICE
        if lang_code is not None:
            self._lang_code = lang_code
        else:
            lc = os.environ.get("VOICECODE_MLX_TTS_LANG_CODE")
            if lc:
                self._lang_code = lc
            elif self._mlx_tts_kind == MLX_TTS_KIND_QWEN3:
                self._lang_code = os.environ.get("VOICECODE_QWEN3_TTS_LANG_CODE", "z")
            else:
                self._lang_code = DEFAULT_MLX_TTS_LANG_CODE
        self._speed = speed if speed is not None else float(os.environ.get("VOICECODE_MLX_TTS_SPEED", "1.0"))
        self._tts_model = None
        self._sample_rate = 24000

        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False, aligned_transcript=False),
            sample_rate=self._sample_rate,
            num_channels=1,
        )
        logger.info(
            "mlx-audio TTS kind=%s model=%s voice=%s lang_code=%s",
            self._mlx_tts_kind,
            self._model_id,
            self._voice,
            self._lang_code,
        )

    def _get_model(self):
        if self._tts_model is not None:
            return self._tts_model
        with _mlx_tts_model_init_lock:
            if self._tts_model is None:
                _patch_misaki_espeak_phonemizer_compat()
                from mlx_audio.tts.utils import load_model

                self._tts_model = load_model(self._model_id)
                sr = getattr(getattr(self._tts_model, "config", None), "sample_rate", None)
                if isinstance(sr, int) and sr > 0:
                    self._sample_rate = sr
        return self._tts_model

    @property
    def model(self) -> str:
        return f"mlx-audio-tts:{self._model_id}"

    @property
    def provider(self) -> str:
        return "mlx-audio"

    @property
    def mlx_tts_kind(self) -> str:
        return self._mlx_tts_kind

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return _MlxAudioChunkedStream(tts=self, input_text=text, conn_options=conn_options)


# llm_server HTTP bridge: one shared MlxAudioTTS per process (Kokoro pipeline reused).
_http_mlx_tts: MlxAudioTTS | None = None
_http_mlx_tts_lock = threading.Lock()


def _get_http_mlx_tts() -> MlxAudioTTS:
    global _http_mlx_tts
    if _http_mlx_tts is not None:
        return _http_mlx_tts
    with _http_mlx_tts_lock:
        if _http_mlx_tts is None:
            _http_mlx_tts = MlxAudioTTS()
        return _http_mlx_tts


class _MlxAudioChunkedStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        tts_self: MlxAudioTTS = self._tts  # type: ignore[assignment]
        raw = self.input_text.strip()
        log_tts_input(backend="mlx-audio", text=raw)
        if not raw:
            output_emitter.initialize(
                request_id=shortuuid(),
                sample_rate=tts_self.sample_rate,
                num_channels=tts_self.num_channels,
                mime_type="audio/pcm",
                stream=False,
            )
            samples = tts_self.sample_rate // 100
            output_emitter.push(b"\x00\x00" * samples * tts_self.num_channels)
            output_emitter.flush()
            return

        def _synth() -> tuple[bytes, int]:
            model = tts_self._get_model()
            chunks: list[np.ndarray] = []
            sr_out = tts_self._sample_rate
            gen_kw = merge_mlx_generate_kwargs(
                kind=tts_self._mlx_tts_kind,
                text=raw,
                voice=tts_self._voice,
                stored_lang_code=tts_self._lang_code,
                speed=tts_self._speed,
            )
            with MLX_GPU_LOCK:
                for result in model.generate(**gen_kw):
                    audio = result.audio
                    sr_out = int(getattr(result, "sample_rate", sr_out))
                    chunks.append(_audio_samples_to_numpy(audio))
            if not chunks:
                raise RuntimeError("mlx-audio TTS produced no audio")
            wave = np.concatenate(chunks)
            pcm = (wave * 32767.0).clip(-32768, 32767).astype(np.int16)
            pcm_bytes = pcm.tobytes()
            append_event(
                "tts_synth_done",
                backend="mlx-audio",
                pcm_bytes=len(pcm_bytes),
                sample_rate=int(sr_out),
                text_len=len(raw),
            )
            return pcm_bytes, sr_out

        try:
            pcm_bytes, sr = await asyncio.to_thread(_synth)
        except Exception as e:
            logger.exception("mlx-audio TTS failed")
            raise APIError(f"mlx-audio TTS failed: {e}") from e

        tts_self._sample_rate = sr
        output_emitter.initialize(
            request_id=shortuuid(),
            sample_rate=sr,
            num_channels=tts_self.num_channels,
            mime_type="audio/pcm",
            stream=False,
        )
        output_emitter.push(pcm_bytes)
        output_emitter.flush()

    async def aclose(self) -> None:
        await super().aclose()


async def synthesize_mlx_tts_to_wav_bytes(text: str) -> bytes:
    """HTTP bridge: full WAV file bytes (same Kokoro settings as :class:`MlxAudioTTS`)."""
    import io
    import wave

    def _pcm_and_sr() -> tuple[bytes, int]:
        tts = _get_http_mlx_tts()
        log_tts_input(backend="mlx-audio-http", text=text.strip())
        model = tts._get_model()
        chunks: list[np.ndarray] = []
        sr_out = tts._sample_rate
        gen_kw = merge_mlx_generate_kwargs(
            kind=tts._mlx_tts_kind,
            text=text.strip(),
            voice=tts._voice,
            stored_lang_code=tts._lang_code,
            speed=tts._speed,
        )
        with MLX_GPU_LOCK:
            for result in model.generate(**gen_kw):
                sr_out = int(getattr(result, "sample_rate", sr_out))
                chunks.append(_audio_samples_to_numpy(result.audio))
        if not chunks:
            raise RuntimeError("mlx-audio TTS produced no audio")
        wave_np = np.concatenate(chunks)
        pcm = (wave_np * 32767.0).clip(-32768, 32767).astype(np.int16)
        return pcm.tobytes(), sr_out

    pcm_bytes, sr = await asyncio.to_thread(_pcm_and_sr)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()
