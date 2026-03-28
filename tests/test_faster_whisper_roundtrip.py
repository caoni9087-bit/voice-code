"""
Integration: Edge TTS (synthesize MP3) → faster-whisper (transcribe) → compare to expected text.

Uses production STT defaults (``large-v3-turbo``, INT8). Needs outbound network (Edge TTS + HF),
``ffmpeg``, and a working faster-whisper load (GPU or Apple ``mps``→CPU mapping — see STT module).

``tests/conftest.py`` defaults ``VOICECODE_TEST_NETWORK=1``. To skip: ``VOICECODE_TEST_NETWORK=0``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pytest

from livekit import rtc
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

from voice_agent.llm.speech_edge import speed_to_edge_rate, synthesize_speech_mp3
from voice_agent.stt_faster_whisper import (
    DEFAULT_WHISPER_COMPUTE_TYPE,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_MODEL,
    FasterWhisperSTT,
)


def _normalize_for_compare(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", "", text.strip())
    text = re.sub(r"[^\w\u4e00-\u9fff]", "", text, flags=re.UNICODE)
    return text.lower()


def assert_transcript_similar(
    expected: str,
    actual: str,
    *,
    min_ratio: float = 0.78,
) -> None:
    a, b = _normalize_for_compare(expected), _normalize_for_compare(actual)
    ratio = SequenceMatcher(None, a, b).ratio()
    assert ratio >= min_ratio, (
        f"transcript mismatch: expected ~{expected!r}, got {actual!r} "
        f"(normalized ratio={ratio:.3f}, min={min_ratio})"
    )


def _mp3_path_to_pcm_s16le_mono(mp3_path: Path, sample_rate: int = 48000) -> bytes:
    r = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp3_path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return r.stdout


requires_network = pytest.mark.skipif(
    os.environ.get("VOICECODE_TEST_NETWORK") != "1",
    reason="VOICECODE_TEST_NETWORK!=1 (default is 1 in tests/conftest; set 0 to skip)",
)

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not found in PATH (needed to decode MP3 to PCM for FasterWhisperSTT)",
)


@requires_network
@requires_ffmpeg
@pytest.mark.parametrize(
    ("expected", "voice", "lang", "min_ratio"),
    [
        ("Hello, this is a short voice test.", "en-US-AvaMultilingualNeural", "en", 0.70),
    ],
)
@pytest.mark.asyncio
async def test_edge_tts_whisper_file_and_faster_whisper_stt_match(
    whisper_session_model,
    expected: str,
    voice: str,
    lang: str,
    min_ratio: float,
) -> None:
    """
    One Edge TTS clip is checked two ways:
    1) ``WhisperModel.transcribe`` on the MP3 file (batch decode).
    2) ``FasterWhisperSTT.recognize`` on PCM frames (agent STT path), reusing the same ``WhisperModel`` instance.
    """
    mp3_bytes = await synthesize_speech_mp3(
        text=expected,
        voice=voice,
        rate=speed_to_edge_rate(1.0),
    )
    assert len(mp3_bytes) > 100

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(mp3_bytes)
        mp3_path_str = f.name

    try:
        segments, _info = whisper_session_model.transcribe(
            mp3_path_str,
            language=lang,
            beam_size=5,
            vad_filter=True,
        )
        from_file = "".join(s.text for s in segments).strip()
        assert_transcript_similar(expected, from_file, min_ratio=min_ratio)

        pcm = _mp3_path_to_pcm_s16le_mono(Path(mp3_path_str), sample_rate=48000)
    finally:
        Path(mp3_path_str).unlink(missing_ok=True)

    frame = rtc.AudioFrame(
        data=pcm,
        sample_rate=48000,
        num_channels=1,
        samples_per_channel=len(pcm) // 2,
    )

    stt = FasterWhisperSTT(
        model_size=os.environ.get("VOICECODE_WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
        compute_type=os.environ.get("VOICECODE_WHISPER_COMPUTE_TYPE", DEFAULT_WHISPER_COMPUTE_TYPE),
        device=os.environ.get("VOICECODE_WHISPER_DEVICE", DEFAULT_WHISPER_DEVICE),
        language=lang,
        whisper_model=whisper_session_model,
    )
    event = await stt.recognize(frame, language=lang, conn_options=DEFAULT_API_CONNECT_OPTIONS)
    from_stt = event.alternatives[0].text.strip()
    assert_transcript_similar(expected, from_stt, min_ratio=min_ratio)
