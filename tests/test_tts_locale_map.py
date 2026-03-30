"""``tts_locale_map``: ISO (Whisper) → TTS backend parameters."""

from __future__ import annotations

import pytest

from voice_agent.tts_locale_map import edge_voice_for_iso, kokoro_voice_and_letter, qwen3_voice_and_stored_lang


def test_kokoro_follows_iso_es_fr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_KOKORO_VOICE_ZH", raising=False)
    v, letter = kokoro_voice_and_letter("es")
    assert letter == "e"
    assert v == "ef_dora"
    v2, letter2 = kokoro_voice_and_letter("fr")
    assert letter2 == "f"
    assert v2 == "ff_siwis"


def test_kokoro_unknown_iso_falls_back_to_english_letter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_KOKORO_VOICE_FALLBACK", raising=False)
    monkeypatch.delenv("VOICECODE_KOKORO_LANG_FALLBACK", raising=False)
    v, letter = kokoro_voice_and_letter("ko")
    assert letter == "a"
    assert v == "af_bella"


def test_qwen3_unknown_uses_auto_lang(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_QWEN3_TTS_VOICE", "Chelsie")
    voice, stored = qwen3_voice_and_stored_lang("xx")
    assert voice == "Chelsie"
    assert stored == "auto"


def test_edge_multilingual_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_EDGE_VOICE_FALLBACK", raising=False)
    assert "Multilingual" in edge_voice_for_iso("eo")
