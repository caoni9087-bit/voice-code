"""``stt_language`` env parsing and SpeechData tag helpers."""

from __future__ import annotations

import pytest

from voice_agent.stt_language import language_code_for_speech_event, parse_whisper_language_env


def test_parse_whisper_language_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_WHISPER_LANGUAGE", raising=False)
    assert parse_whisper_language_env() is None
    monkeypatch.setenv("VOICECODE_WHISPER_LANGUAGE", "")
    assert parse_whisper_language_env() is None
    monkeypatch.setenv("VOICECODE_WHISPER_LANGUAGE", "auto")
    assert parse_whisper_language_env() is None
    monkeypatch.setenv("VOICECODE_WHISPER_LANGUAGE", "  EN  ")
    assert parse_whisper_language_env() == "en"


def test_language_code_for_speech_event_prefers_detected() -> None:
    assert language_code_for_speech_event("en", "zh") == "en"
    assert language_code_for_speech_event(None, "zh") == "zh"
    assert language_code_for_speech_event(None, None) == "multi"
