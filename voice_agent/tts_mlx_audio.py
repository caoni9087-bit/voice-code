"""
Text-to-speech via ``mlx-audio`` (e.g. Kokoro on Apple Silicon).

Env:
  VOICECODE_MLX_TTS_MODEL: Hugging Face repo (default ``mlx-community/Kokoro-82M-bf16``)
  VOICECODE_MLX_TTS_VOICE: Kokoro voice id (default ``zf_xiaobei``)
  VOICECODE_MLX_TTS_LANG_CODE: Kokoro lang code (default ``z`` = Mandarin)
  VOICECODE_MLX_TTS_SPEED: float speed (default ``1.0``)

Concurrency: MLX/Kokoro ``generate`` and the underlying pipeline are **not** safe for
parallel use from multiple threads. All synthesis runs on a **single daemon thread**
fed by a FIFO :class:`queue.Queue` so only one job runs at a time (FastAPI workers,
LiveKit ``asyncio.to_thread``, etc. all serialize through this queue). A
``threading.Lock`` guards lazy model load on each :class:`MlxAudioTTS` instance as a
secondary safeguard.
"""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import sys
import threading
from collections.abc import Callable
from typing import TypeVar

import numpy as np
from livekit.agents import tts
from livekit.agents._exceptions import APIError
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.utils import shortuuid

logger = logging.getLogger("voice_agent.tts.mlx_audio")

T = TypeVar("T")

DEFAULT_MLX_TTS_MODEL = "mlx-community/Kokoro-82M-bf16"
DEFAULT_MLX_TTS_VOICE = "zf_xiaobei"
DEFAULT_MLX_TTS_LANG_CODE = "z"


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


class _MlxTtsSerialQueue:
    """FIFO queue + single consumer thread: one MLX synthesis at a time per process."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[Callable[[], object], dict[str, object]]] = queue.Queue()
        self._start_lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def _consume(self) -> None:
        while True:
            fn, holder = self._q.get()
            try:
                holder["ok"] = fn()
            except BaseException as e:
                holder["exc"] = e
            finally:
                cast_done = holder.get("done")
                if isinstance(cast_done, threading.Event):
                    cast_done.set()
                self._q.task_done()

    def _ensure_started(self) -> None:
        with self._start_lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(
                target=self._consume,
                daemon=True,
                name="voicecode-mlx-tts-serial",
            )
            self._thread.start()

    def run(self, fn: Callable[[], T]) -> T:
        """Run ``fn`` on the serial MLX worker thread (FIFO order)."""
        self._ensure_started()
        done = threading.Event()
        holder: dict[str, object] = {"done": done}
        self._q.put((fn, holder))
        done.wait()
        if "exc" in holder:
            raise holder["exc"]  # type: ignore[misc]
        return holder["ok"]  # type: ignore[return-value]


# One queue per process: LLM→TTS, HTTP /v1/audio/speech, and LiveKit worker all funnel here.
_mlx_tts_serial = _MlxTtsSerialQueue()

# Lazy load + first-time model init (defensive if _get_model is ever called off-queue).
_mlx_tts_model_init_lock = threading.Lock()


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
        _patch_misaki_espeak_phonemizer_compat()
        try:
            import mlx_audio  # noqa: F401
        except ImportError as e:
            raise RuntimeError("mlx-audio is not installed. Run: uv sync --extra mlx") from e

        self._model_id = model_id or os.environ.get(
            "VOICECODE_MLX_TTS_MODEL",
            DEFAULT_MLX_TTS_MODEL,
        )
        self._voice = voice or os.environ.get("VOICECODE_MLX_TTS_VOICE", DEFAULT_MLX_TTS_VOICE)
        self._lang_code = lang_code or os.environ.get(
            "VOICECODE_MLX_TTS_LANG_CODE",
            DEFAULT_MLX_TTS_LANG_CODE,
        )
        self._speed = speed if speed is not None else float(os.environ.get("VOICECODE_MLX_TTS_SPEED", "1.0"))
        self._tts_model = None
        self._sample_rate = 24000

        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False, aligned_transcript=False),
            sample_rate=self._sample_rate,
            num_channels=1,
        )
        logger.info(
            "mlx-audio TTS model=%s voice=%s lang_code=%s",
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
            def _inner() -> tuple[bytes, int]:
                model = tts_self._get_model()
                chunks: list[np.ndarray] = []
                sr_out = tts_self._sample_rate
                for result in model.generate(
                    text=raw,
                    voice=tts_self._voice,
                    lang_code=tts_self._lang_code,
                    speed=tts_self._speed,
                ):
                    audio = result.audio
                    sr_out = int(getattr(result, "sample_rate", sr_out))
                    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
                    chunks.append(arr)
                if not chunks:
                    raise RuntimeError("mlx-audio TTS produced no audio")
                wave = np.concatenate(chunks)
                pcm = (wave * 32767.0).clip(-32768, 32767).astype(np.int16)
                return pcm.tobytes(), sr_out

            return _mlx_tts_serial.run(_inner)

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
        def _inner() -> tuple[bytes, int]:
            tts = _get_http_mlx_tts()
            model = tts._get_model()
            chunks: list[np.ndarray] = []
            sr_out = tts._sample_rate
            for result in model.generate(
                text=text.strip(),
                voice=tts._voice,
                lang_code=tts._lang_code,
                speed=tts._speed,
            ):
                sr_out = int(getattr(result, "sample_rate", sr_out))
                chunks.append(np.asarray(result.audio, dtype=np.float32).reshape(-1))
            if not chunks:
                raise RuntimeError("mlx-audio TTS produced no audio")
            wave_np = np.concatenate(chunks)
            pcm = (wave_np * 32767.0).clip(-32768, 32767).astype(np.int16)
            return pcm.tobytes(), sr_out

        return _mlx_tts_serial.run(_inner)

    pcm_bytes, sr = await asyncio.to_thread(_pcm_and_sr)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()
