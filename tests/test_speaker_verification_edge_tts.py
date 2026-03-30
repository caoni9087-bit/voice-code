"""
Integration: Edge TTS (two different neural voices) → WAV 16 kHz → ECAPA enrollment + verify.

Needs: outbound network (Edge TTS + one-time HF snapshot), ``ffmpeg``, ``uv sync --extra speaker``.

**Hugging Face:** use official Hub for ``snapshot_download`` (mirrors often miss files)::

    HF_ENDPOINT=https://huggingface.co uv run pytest tests/test_speaker_verification_edge_tts.py -v

The test uses ``huggingface_hub.snapshot_download`` (default HF cache dir, not a fresh temp copy)
so repeat runs reuse blobs; first run still needs a full download via ``VOICECODE_HF_PROXY`` if required.

Opt out: ``VOICECODE_TEST_NETWORK=0`` (see ``tests/conftest.py``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Shims (torchaudio + huggingface) must load before SpeechBrain.
import voice_agent.speaker_verifier  # noqa: F401

from voice_agent.llm.speech_edge import speed_to_edge_rate, synthesize_speech_mp3
from voice_agent.speaker_verifier import _load_wav_pcm_mono_float32_16k

requires_network = pytest.mark.skipif(
    os.environ.get("VOICECODE_TEST_NETWORK") != "1",
    reason="VOICECODE_TEST_NETWORK!=1",
)

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not in PATH",
)

requires_official_hf_endpoint = pytest.mark.skipif(
    "mirror" in os.environ.get("HF_ENDPOINT", "").lower(),
    reason="HF_ENDPOINT is a mirror; use HF_ENDPOINT=https://huggingface.co for full ECAPA snapshot",
)


def _mp3_to_wav_16k_mono(mp3_path: Path, wav_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp3_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        check=True,
    )


_TEST_PHRASE = (
    "This is a speaker verification test for the voice agent. "
    "We need enough spoken audio for the embedding model to produce a stable vector."
)

_VOICE_OWNER = "en-US-AvaMultilingualNeural"
_VOICE_OTHER = "en-US-GuyNeural"


@requires_network
@requires_ffmpeg
@pytest.mark.asyncio
async def test_edge_tts_two_voices_produce_wav_files_for_speaker_pipeline() -> None:
    """No SpeechBrain: only checks Edge TTS + ffmpeg produce two distinct 16 kHz WAV clips."""
    rate = speed_to_edge_rate(1.0)
    mp3_a = await synthesize_speech_mp3(text=_TEST_PHRASE, voice=_VOICE_OWNER, rate=rate)
    mp3_b = await synthesize_speech_mp3(text=_TEST_PHRASE, voice=_VOICE_OTHER, rate=rate)
    assert len(mp3_a) > 500 and len(mp3_b) > 500
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        a_mp3, b_mp3 = tdir / "a.mp3", tdir / "b.mp3"
        a_wav, b_wav = tdir / "a.wav", tdir / "b.wav"
        a_mp3.write_bytes(mp3_a)
        b_mp3.write_bytes(mp3_b)
        _mp3_to_wav_16k_mono(a_mp3, a_wav)
        _mp3_to_wav_16k_mono(b_mp3, b_wav)
        wa = _load_wav_pcm_mono_float32_16k(a_wav)
        wb = _load_wav_pcm_mono_float32_16k(b_wav)
    assert wa.size >= 6400 and wb.size >= 6400
    m = min(wa.size, wb.size)
    diff = float(np.mean(np.abs(wa[:m] - wb[:m])))
    assert diff > 0.01, f"two Edge voices should differ in PCM (mean abs diff={diff})"


@requires_network
@requires_ffmpeg
@requires_official_hf_endpoint
@pytest.mark.asyncio
async def test_edge_tts_two_voices_speaker_verifier_accepts_owner_rejects_other() -> None:
    pytest.importorskip("torch")

    from huggingface_hub import snapshot_download

    from voice_agent.speaker_verifier import SpeakerVerifier

    rate = speed_to_edge_rate(1.0)
    mp3_owner = await synthesize_speech_mp3(
        text=_TEST_PHRASE,
        voice=_VOICE_OWNER,
        rate=rate,
    )
    mp3_other = await synthesize_speech_mp3(
        text=_TEST_PHRASE,
        voice=_VOICE_OTHER,
        rate=rate,
    )
    assert len(mp3_owner) > 500 and len(mp3_other) > 500

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        owner_mp3 = tdir / "owner.mp3"
        other_mp3 = tdir / "other.mp3"
        owner_wav = tdir / "owner.wav"
        other_wav = tdir / "other.wav"
        owner_npy = tdir / "owner.npy"

        owner_mp3.write_bytes(mp3_owner)
        other_mp3.write_bytes(mp3_other)
        _mp3_to_wav_16k_mono(owner_mp3, owner_wav)
        _mp3_to_wav_16k_mono(other_mp3, other_wav)

        # Use hub default cache (no ``local_dir`` under tmp) so repeat runs are fast.
        try:
            local_model = snapshot_download("speechbrain/spkrec-ecapa-voxceleb")
        except Exception as e:
            pytest.skip(f"ECAPA snapshot download failed (network/HF): {e}")

        model_dir = tdir / "spkrec_work"
        SpeakerVerifier.compute_embedding_file(
            owner_wav,
            out_npy=owner_npy,
            savedir=model_dir,
            model_source=str(local_model),
        )

        verifier = SpeakerVerifier(
            owner_embedding_path=owner_npy,
            savedir=model_dir,
            model_source=str(local_model),
        )

        same_audio = _load_wav_pcm_mono_float32_16k(owner_wav)
        other_audio = _load_wav_pcm_mono_float32_16k(other_wav)

        score_same = verifier.verify_mono_16k(same_audio)
        score_other = verifier.verify_mono_16k(other_audio)

        threshold = float(os.environ.get("VOICECODE_SPEAKER_VERIFY_THRESHOLD", "0.75"))

    assert score_same >= threshold, (
        f"owner clip vs enrolled embedding should pass (got {score_same:.4f}, need >={threshold})"
    )
    assert score_other < threshold, (
        f"other voice should fail gate (got {score_other:.4f}, need <{threshold}); "
        f"same-voice score was {score_same:.4f}"
    )
    assert score_same > score_other + 0.05, (
        f"expect margin between same-voice and other-voice scores "
        f"({score_same:.4f} vs {score_other:.4f})"
    )
