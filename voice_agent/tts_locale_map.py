"""Map Whisper / STT ISO 639-1 primary tags to per-backend TTS parameters.

STT sets ``SpeechData.language`` from model output (``language_code_for_speech_event``);
``main.py`` stores the tag on ``VoicecodeSessionUserdata.last_user_language``. This module
turns that into Kokoro letters, Qwen3 ``lang_code`` strings, and Edge voice ids so synthesis
tracks the **detected** language instead of a single hardcoded locale.
"""

from __future__ import annotations

import os

# Kokoro (mlx-audio): one-letter lang_code — see mlx_audio Kokoro pipeline aliases.
_KOKORO_BY_ISO: dict[str, tuple[str, str]] = {
    "zh": ("zf_xiaobei", "z"),
    "cmn": ("zf_xiaobei", "z"),
    "yue": ("zf_xiaobei", "z"),
    "en": ("af_bella", "a"),
    "ja": ("jf_nezumi", "j"),
    "es": ("ef_dora", "e"),
    "fr": ("ff_siwis", "f"),
    "hi": ("hf_alpha", "h"),
    "it": ("if_sara", "i"),
    "pt": ("pf_dora", "p"),
    # No dedicated Kokoro letter: use English pipeline (common multilingual fallback).
    "de": ("af_bella", "a"),
    "nl": ("af_bella", "a"),
    "pl": ("af_bella", "a"),
    "ru": ("af_bella", "a"),
    "ko": ("af_bella", "a"),
    "ar": ("af_bella", "a"),
    "tr": ("af_bella", "a"),
    "vi": ("af_bella", "a"),
    "id": ("af_bella", "a"),
    "th": ("af_bella", "a"),
    "uk": ("af_bella", "a"),
    "cs": ("af_bella", "a"),
    "sv": ("af_bella", "a"),
    "da": ("af_bella", "a"),
    "fi": ("af_bella", "a"),
    "no": ("af_bella", "a"),
    "nb": ("af_bella", "a"),
    "nn": ("af_bella", "a"),
    "ro": ("af_bella", "a"),
    "el": ("af_bella", "a"),
    "he": ("af_bella", "a"),
    "ms": ("af_bella", "a"),
    "tl": ("af_bella", "a"),
    "fil": ("af_bella", "a"),
}


def kokoro_voice_and_letter(iso_base: str | None) -> tuple[str, str]:
    """Kokoro voice id + single-letter ``lang_code`` for ``model.generate``."""
    if not iso_base:
        z = _KOKORO_BY_ISO["zh"]
        return (
            os.environ.get("VOICECODE_KOKORO_VOICE_ZH", z[0]),
            os.environ.get("VOICECODE_KOKORO_LANG_ZH", z[1]),
        )
    b = iso_base.strip().lower()
    if b in _KOKORO_BY_ISO:
        voice, letter = _KOKORO_BY_ISO[b]
        if b in ("zh", "cmn", "yue"):
            return (
                os.environ.get("VOICECODE_KOKORO_VOICE_ZH", voice),
                os.environ.get("VOICECODE_KOKORO_LANG_ZH", letter),
            )
        if b == "en":
            return (
                os.environ.get("VOICECODE_KOKORO_VOICE_EN", voice),
                os.environ.get("VOICECODE_KOKORO_LANG_EN", letter),
            )
        if b == "ja":
            return (
                os.environ.get("VOICECODE_KOKORO_VOICE_JA", voice),
                os.environ.get("VOICECODE_KOKORO_LANG_JA", letter),
            )
        return voice, letter
    # Unknown ISO: English letter + voice (avoid silently using Chinese).
    fb_v = os.environ.get("VOICECODE_KOKORO_VOICE_FALLBACK", "af_bella")
    fb_l = os.environ.get("VOICECODE_KOKORO_LANG_FALLBACK", "a")
    return fb_v, fb_l


def qwen3_voice_and_stored_lang(iso_base: str | None) -> tuple[str, str]:
    """Qwen3 speaker name + stored lang (one Kokoro letter or Qwen3 native name for generate)."""
    default_voice = os.environ.get("VOICECODE_QWEN3_TTS_VOICE", "Chelsie")
    if not iso_base:
        z = (
            os.environ.get("VOICECODE_QWEN3_VOICE_ZH")
            or default_voice
        )
        return z, os.environ.get("VOICECODE_QWEN3_LANG_ZH", "z")
    b = iso_base.strip().lower()
    if b in ("zh", "cmn", "yue"):
        z = os.environ.get("VOICECODE_QWEN3_VOICE_ZH") or default_voice
        return z, os.environ.get("VOICECODE_QWEN3_LANG_ZH", "z")
    if b == "en":
        e = os.environ.get("VOICECODE_QWEN3_VOICE_EN") or os.environ.get(
            "VOICECODE_QWEN3_TTS_VOICE", "Ethan"
        )
        return e, os.environ.get("VOICECODE_QWEN3_LANG_EN", "a")
    if b == "ja":
        j = os.environ.get("VOICECODE_QWEN3_VOICE_JA") or default_voice
        return j, os.environ.get("VOICECODE_QWEN3_LANG_JA", "j")
    if b == "es":
        v = os.environ.get("VOICECODE_QWEN3_VOICE_ES") or default_voice
        return v, os.environ.get("VOICECODE_QWEN3_LANG_ES", "e")
    if b == "fr":
        v = os.environ.get("VOICECODE_QWEN3_VOICE_FR") or default_voice
        return v, os.environ.get("VOICECODE_QWEN3_LANG_FR", "f")
    if b == "hi":
        v = os.environ.get("VOICECODE_QWEN3_VOICE_HI") or default_voice
        return v, os.environ.get("VOICECODE_QWEN3_LANG_HI", "h")
    if b == "it":
        v = os.environ.get("VOICECODE_QWEN3_VOICE_IT") or default_voice
        return v, os.environ.get("VOICECODE_QWEN3_LANG_IT", "i")
    if b == "pt":
        v = os.environ.get("VOICECODE_QWEN3_VOICE_PT") or default_voice
        return v, os.environ.get("VOICECODE_QWEN3_LANG_PT", "p")
    # Qwen3: let the model pick language from text when Whisper reports something we did not map.
    return default_voice, "auto"


_EDGE_BY_ISO: dict[str, str] = {
    "zh": "zh-CN-XiaoxiaoNeural",
    "cmn": "zh-CN-XiaoxiaoNeural",
    "yue": "zh-HK-HiuMaanNeural",
    "en": "en-US-AvaMultilingualNeural",
    "ja": "ja-JP-NanamiNeural",
    "es": "es-ES-ElviraNeural",
    "fr": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural",
    "it": "it-IT-ElsaNeural",
    "pt": "pt-BR-FranciscaNeural",
    "hi": "hi-IN-SwaraNeural",
    "ko": "ko-KR-SunHiNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "pl": "pl-PL-AgnieszkaNeural",
    "nl": "nl-NL-ColetteNeural",
    "sv": "sv-SE-SofieNeural",
    "da": "da-DK-ChristelNeural",
    "fi": "fi-FI-NooraNeural",
    "nb": "nb-NO-PernilleNeural",
    "tr": "tr-TR-EmelNeural",
    "ar": "ar-SA-ZariyahNeural",
    "vi": "vi-VN-HoaiMyNeural",
    "th": "th-TH-PremwadeeNeural",
    "id": "id-ID-GadisNeural",
}


def edge_voice_for_iso(iso_base: str | None) -> str:
    """Edge neural voice id from ISO primary subtag."""
    default_zh = os.environ.get("VOICECODE_EDGE_VOICE_ZH") or os.environ.get(
        "VOICECODE_EDGE_VOICE", "zh-CN-XiaoxiaoNeural"
    )
    if not iso_base:
        return default_zh
    b = iso_base.strip().lower()
    if b in ("zh", "cmn", "yue"):
        return default_zh
    if b == "en":
        return os.environ.get("VOICECODE_EDGE_VOICE_EN", "en-US-AvaMultilingualNeural")
    if b == "ja":
        return os.environ.get("VOICECODE_EDGE_VOICE_JA", "ja-JP-NanamiNeural")
    if b in _EDGE_BY_ISO:
        return _EDGE_BY_ISO[b]
    return os.environ.get(
        "VOICECODE_EDGE_VOICE_FALLBACK",
        "en-US-AvaMultilingualNeural",
    )
