"""
Real Qwen3-TTS (mlx-audio) integration tests: load HF weights, run ``generate``, and
``MlxAudioTTS.synthesize`` → ``collect``.

Requires: macOS + Apple Silicon, ``uv sync --extra mlx``, network/HF cache for first download.
Override model id with ``VOICECODE_TEST_QWEN3_TTS_MODEL`` (default: 1.7B Base bf16).
"""

from __future__ import annotations

import asyncio
import os

import numpy as np
import pytest

from voice_agent.mlx_inference_lock import MLX_GPU_LOCK
from voice_agent.tts_mlx_audio import (
    MlxAudioTTS,
    _audio_samples_to_numpy,
    synthesize_mlx_tts_to_wav_bytes,
)
from voice_agent.tts_mlx_kind import MLX_TTS_KIND_QWEN3, merge_mlx_generate_kwargs

# Default: smaller public MLX checkpoint (adjust via env for CI mirror or other variants).
QWEN3_TEST_MODEL = os.environ.get(
    "VOICECODE_TEST_QWEN3_TTS_MODEL",
    "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
)


@pytest.fixture(scope="session")
def qwen3_tts_loaded_model():
    """Single download / load per test session."""
    from mlx_audio.tts.utils import load_model

    return load_model(QWEN3_TEST_MODEL)


def _assert_non_silent_pcm(pcm: np.ndarray) -> None:
    assert pcm.ndim == 1
    assert pcm.size >= 800, f"expected meaningful PCM length, got {pcm.size}"
    rms = float(np.sqrt(np.mean(np.square(pcm.astype(np.float64)))))
    assert rms > 1e-5, f"audio looks silent (rms={rms})"


def test_qwen3_tts_merge_generate_produces_audio(qwen3_tts_loaded_model) -> None:
    """``load_model`` + ``merge_mlx_generate_kwargs`` + ``model.generate`` yields real audio."""
    model = qwen3_tts_loaded_model
    text = "语音合成测试。"
    kw = merge_mlx_generate_kwargs(
        kind=MLX_TTS_KIND_QWEN3,
        text=text,
        voice="Chelsie",
        stored_lang_code="z",
        speed=1.0,
    )
    chunks: list[np.ndarray] = []
    sr = 24000
    with MLX_GPU_LOCK:
        for result in model.generate(**kw):
            sr = int(getattr(result, "sample_rate", sr))
            chunks.append(_audio_samples_to_numpy(result.audio))
    assert chunks, "generate yielded no segments"
    pcm = np.concatenate(chunks)
    _assert_non_silent_pcm(pcm)
    assert sr > 0


def test_qwen3_mlx_audio_tts_synthesize_collect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production wrapper: ``MlxAudioTTS`` + async ``collect()`` returns a real frame."""
    monkeypatch.setenv("VOICECODE_MLX_TTS_MODEL", QWEN3_TEST_MODEL)
    monkeypatch.setenv("VOICECODE_MLX_TTS_MODEL_KIND", "qwen3_tts")
    monkeypatch.setenv("VOICECODE_QWEN3_TTS_VOICE", "Chelsie")
    monkeypatch.setenv("VOICECODE_QWEN3_TTS_LANG_CODE", "z")

    tts = MlxAudioTTS()
    assert tts.mlx_tts_kind == MLX_TTS_KIND_QWEN3

    async def _run() -> None:
        stream = tts.synthesize("短句测试。")
        frame = await stream.collect()
        assert frame is not None
        data = frame.data
        arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        _assert_non_silent_pcm(arr)

    asyncio.run(_run())


def test_qwen3_synthesize_mlx_tts_to_wav_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTTP bridge path: WAV bytes with RIFF header and non-trivial PCM payload."""
    import voice_agent.tts_mlx_audio as mod

    mod._http_mlx_tts = None
    monkeypatch.setenv("VOICECODE_MLX_TTS_MODEL", QWEN3_TEST_MODEL)
    monkeypatch.setenv("VOICECODE_MLX_TTS_MODEL_KIND", "qwen3_tts")
    monkeypatch.setenv("VOICECODE_QWEN3_TTS_VOICE", "Chelsie")

    async def _run() -> bytes:
        return await synthesize_mlx_tts_to_wav_bytes("HTTP 桥接测试。")

    wav = asyncio.run(_run())
    assert wav[:4] == b"RIFF", wav[:16]
    assert wav[8:12] == b"WAVE"
    pcm = np.frombuffer(wav[44:], dtype=np.int16).astype(np.float32) / 32768.0
    _assert_non_silent_pcm(pcm)
