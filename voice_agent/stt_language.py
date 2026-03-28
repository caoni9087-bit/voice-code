"""Helpers for Whisper language mode: fixed ISO 639-1 vs auto-detect."""

from __future__ import annotations

import os


def parse_whisper_language_env() -> str | None:
    """Return a Whisper language code, or ``None`` for automatic language detection.

    * Unset / empty / ``auto`` / ``detect`` / ``multi`` → ``None`` (auto).
    * Otherwise → lowercase ISO 639-1 code (e.g. ``zh``, ``en``).
    """
    raw = (os.environ.get("VOICECODE_WHISPER_LANGUAGE") or "").strip().lower()
    if raw in ("", "auto", "detect", "multi"):
        return None
    return raw


def language_code_for_speech_event(detected: str | None, configured: str | None) -> str:
    """Pick a BCP-47 / ISO tag for :class:`livekit.agents.stt.SpeechData`."""
    if detected:
        return detected.strip().lower()
    if configured:
        return configured.strip().lower()
    return "multi"
