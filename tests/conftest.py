"""Shared pytest fixtures (session-scoped faster-whisper model for integration tests)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# huggingface_hub reads HF_ENDPOINT when first imported; load .env before faster_whisper.
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

from voice_agent.espeak_data_env import apply_espeak_data_path_env
from voice_agent.hf_env import apply_hf_download_env

apply_espeak_data_path_env()
apply_hf_download_env()

# Default: run full integration tests (Edge TTS, HF, etc.). Opt out: VOICECODE_TEST_NETWORK=0 in shell or .env
os.environ.setdefault("VOICECODE_TEST_NETWORK", "1")
# Default: run Cursor ``agent`` CLI integration tests when ``agent`` is on PATH. Opt out: VOICECODE_TEST_CURSOR=0
os.environ.setdefault("VOICECODE_TEST_CURSOR", "1")

import pytest
from faster_whisper import WhisperModel


def pytest_configure(config: pytest.Config) -> None:
    """
    Align log levels with ``LOG_LEVEL`` so pytest ``log_cli`` (``pyproject.toml``) prints ``voice_agent.llm.*`` INFO
    the same way as a running ``llm_server`` (line format is set by ``log_cli_format`` there).
    """
    level_name = (os.environ.get("LOG_LEVEL") or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.getLogger().setLevel(level)
    for name in ("voice_agent", "voice_agent.llm", "voice_agent.llm.service", "voice_agent.llm.codex"):
        logging.getLogger(name).setLevel(level)

from voice_agent.stt_faster_whisper import (
    DEFAULT_WHISPER_COMPUTE_TYPE,
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_MODEL,
    resolve_whisper_device_for_ctranslate2,
)


@pytest.fixture(scope="session")
def whisper_session_model():
    """Same defaults as production STT (large-v3-turbo INT8). Needs a loadable faster-whisper model."""
    model = os.environ.get("VOICECODE_WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
    device = resolve_whisper_device_for_ctranslate2(
        os.environ.get("VOICECODE_WHISPER_DEVICE", DEFAULT_WHISPER_DEVICE),
    )
    compute_type = os.environ.get("VOICECODE_WHISPER_COMPUTE_TYPE", DEFAULT_WHISPER_COMPUTE_TYPE)
    try:
        return WhisperModel(model, device=device, compute_type=compute_type)
    except Exception as e:
        pytest.skip(
            f"Could not load faster-whisper ({model!r}, device={device!r}, compute_type={compute_type!r}): {e}"
        )
