"""
TTS bridge tests: ``POST /v1/audio/speech`` with text input and byte-level audio checks.

- Default (``VOICECODE_TEST_NETWORK=1`` in conftest): real Edge TTS → valid MP3 payload.
- MLX WAV path: opt-in with ``VOICECODE_TEST_MLX_TTS=1`` on macOS with ``uv sync --extra mlx``.
"""

from __future__ import annotations

import os
import struct
import sys

import pytest
from fastapi.testclient import TestClient

from voice_agent.llm.service import app


def _looks_like_mp3(data: bytes) -> bool:
    """ID3v2 tag or MPEG frame sync (first frame may be ID3-free)."""
    if len(data) < 4:
        return False
    if data[:3] == b"ID3":
        return True
    # MPEG-1/2 Layer III frame sync
    if data[0] == 0xFF and data[1] in (0xE0, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xFA, 0xFB, 0xFC):
        return True
    if data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        return True
    return False


def _looks_like_wav(data: bytes) -> bool:
    if len(data) < 44:
        return False
    if data[:4] != b"RIFF":
        return False
    if data[8:12] != b"WAVE":
        return False
    # fmt chunk exists; sample frames follow
    return True


def _wav_duration_seconds_approx(data: bytes) -> float:
    """Parse WAV header for duration (PCM 16-bit mono)."""
    if not _looks_like_wav(data):
        return 0.0
    sr = struct.unpack_from("<I", data, 24)[0]
    bits = struct.unpack_from("<H", data, 34)[0] if len(data) >= 36 else 16
    ch = struct.unpack_from("<H", data, 22)[0] if len(data) >= 24 else 1
    data_size = struct.unpack_from("<I", data, 40)[0] if len(data) >= 44 else 0
    if sr <= 0 or bits <= 0 or ch <= 0:
        return 0.0
    bytes_per_sec = sr * ch * (bits // 8)
    if bytes_per_sec <= 0:
        return 0.0
    return data_size / bytes_per_sec


@pytest.fixture(autouse=True)
def force_edge_stack_for_tts_http_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-MLX path unless a test overrides (matches llm_server_integration speech tests)."""
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "faster")


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_mp3_magic_helpers() -> None:
    assert _looks_like_mp3(b"ID3\x03" + b"x" * 100)
    assert _looks_like_mp3(b"\xff\xfb" + b"x" * 100)
    assert not _looks_like_mp3(b"RIFF")


def test_wav_magic_helpers() -> None:
    # Minimal fake WAV header (44-byte header, empty data chunk would be invalid length — only test prefix)
    hdr = (
        b"RIFF"
        + struct.pack("<I", 36)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
        + b"data"
        + struct.pack("<I", 0)
    )
    assert _looks_like_wav(hdr + b"\x00" * 200)


@pytest.mark.skipif(
    os.environ.get("VOICECODE_TEST_NETWORK") != "1",
    reason="VOICECODE_TEST_NETWORK!=1 (set 1 for real Edge TTS)",
)
def test_tts_service_returns_non_empty_mp3_from_text(client: TestClient) -> None:
    """End-to-end: Chinese + ASCII text → HTTP 200 and decodable MP3 magic."""
    r = client.post(
        "/v1/audio/speech",
        json={
            "input": "你好，TTS 服务测试。Hello from the bridge.",
            "voice": "zh-CN-XiaoxiaoNeural",
            "response_format": "mp3",
            "speed": 1.0,
        },
    )
    assert r.status_code == 200, r.text
    assert r.headers.get("content-type", "").startswith("audio/mpeg")
    data = r.content
    assert len(data) >= 256, "expected non-trivial MP3 payload"
    assert _looks_like_mp3(data), f"not MP3-like header: {data[:16]!r}"


@pytest.mark.skipif(
    os.environ.get("VOICECODE_TEST_NETWORK") != "1",
    reason="VOICECODE_TEST_NETWORK!=1",
)
def test_tts_service_short_english_phrase_mp3(client: TestClient) -> None:
    r = client.post(
        "/v1/audio/speech",
        json={
            "input": "One two three.",
            "voice": "en-US-AvaMultilingualNeural",
            "response_format": "mp3",
        },
    )
    assert r.status_code == 200
    assert _looks_like_mp3(r.content)
    assert len(r.content) > 400


@pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("VOICECODE_TEST_MLX_TTS") != "1",
    reason="macOS only; set VOICECODE_TEST_MLX_TTS=1 and uv sync --extra mlx",
)
def test_tts_service_mlx_wav_when_enabled(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional: real Kokoro/MLX WAV when mlx-audio and models are installed."""
    pytest.importorskip("mlx_audio")
    monkeypatch.delenv("VOICECODE_HTTP_TTS_FORCE_EDGE", raising=False)
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "mlx")

    r = client.post(
        "/v1/audio/speech",
        json={
            "input": "MLX 语音合成测试。",
            "response_format": "wav",
        },
    )
    assert r.status_code == 200, r.text
    assert r.headers.get("content-type", "").startswith("audio/wav")
    data = r.content
    assert _looks_like_wav(data)
    assert _wav_duration_seconds_approx(data) > 0.05
