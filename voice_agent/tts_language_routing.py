"""Route TTS voice / Kokoro lang_code by session user language (``VoicecodeSessionUserdata``).

By default ``main.py`` sets ``last_user_language`` from the **first** final STT that includes a
language tag, then keeps it for the room session (sticky), so one language → one voice and
Whisper per-turn language jitter does not swap voices. Set ``VOICECODE_TTS_DYNAMIC_USER_LANGUAGE=1``
to update the tag on every final utterance (legacy behavior).
"""

from __future__ import annotations

import logging
import os
import threading

from livekit.agents import tts
from livekit.agents.tts import FallbackAdapter
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS

from voice_agent.session_userdata import VoicecodeSessionUserdata
from voice_agent.tts_edge import EdgeTTS
from voice_agent.tts_mlx_audio import MlxAudioTTS
from voice_agent.tts_mlx_kind import MLX_TTS_KIND_QWEN3

logger = logging.getLogger("voice_agent.tts.language_routing")

# Kokoro (mlx-audio): lang_code per pipeline ALIASES in mlx_audio KokoroPipeline
_DEFAULT_KOKORO = {
    "zh": ("zf_xiaobei", "z"),
    "cmn": ("zf_xiaobei", "z"),
    "en": ("af_bella", "a"),
    "ja": ("jf_nezumi", "j"),
}


def _base_lang(code: str | None) -> str | None:
    if not code:
        return None
    s = str(code).strip().lower().replace("_", "-")
    if s in ("multi", "und"):
        return None
    if s.startswith("zh"):
        return "zh"
    if s.startswith("cmn"):
        return "zh"
    return s.split("-", 1)[0]


def _qwen3_voice_lang(iso_base: str | None) -> tuple[str, str]:
    """Qwen3-TTS speaker + Kokoro-style stored lang (mapped at ``generate``)."""
    if not iso_base or iso_base in ("zh", "cmn", "yue"):
        z = (
            os.environ.get("VOICECODE_QWEN3_VOICE_ZH")
            or os.environ.get("VOICECODE_QWEN3_TTS_VOICE", "Chelsie")
        )
        return z, os.environ.get("VOICECODE_QWEN3_LANG_ZH", "z")
    if iso_base == "en":
        e = (
            os.environ.get("VOICECODE_QWEN3_VOICE_EN")
            or os.environ.get("VOICECODE_QWEN3_TTS_VOICE", "Ethan")
        )
        return e, os.environ.get("VOICECODE_QWEN3_LANG_EN", "a")
    if iso_base == "ja":
        j = (
            os.environ.get("VOICECODE_QWEN3_VOICE_JA")
            or os.environ.get("VOICECODE_QWEN3_TTS_VOICE", "Chelsie")
        )
        return j, os.environ.get("VOICECODE_QWEN3_LANG_JA", "j")
    z = (
        os.environ.get("VOICECODE_QWEN3_VOICE_ZH")
        or os.environ.get("VOICECODE_QWEN3_TTS_VOICE", "Chelsie")
    )
    return z, os.environ.get("VOICECODE_QWEN3_LANG_ZH", "z")


def _kokoro_voice_lang(iso_base: str | None) -> tuple[str, str]:
    if not iso_base:
        z = _DEFAULT_KOKORO["zh"]
        return (
            os.environ.get("VOICECODE_KOKORO_VOICE_ZH", z[0]),
            os.environ.get("VOICECODE_KOKORO_LANG_ZH", z[1]),
        )
    if iso_base in ("zh", "cmn", "yue"):
        z = _DEFAULT_KOKORO["zh"]
        return (
            os.environ.get("VOICECODE_KOKORO_VOICE_ZH", z[0]),
            os.environ.get("VOICECODE_KOKORO_LANG_ZH", z[1]),
        )
    if iso_base == "en":
        e = _DEFAULT_KOKORO["en"]
        return (
            os.environ.get("VOICECODE_KOKORO_VOICE_EN", e[0]),
            os.environ.get("VOICECODE_KOKORO_LANG_EN", e[1]),
        )
    if iso_base == "ja":
        j = _DEFAULT_KOKORO["ja"]
        return (
            os.environ.get("VOICECODE_KOKORO_VOICE_JA", j[0]),
            os.environ.get("VOICECODE_KOKORO_LANG_JA", j[1]),
        )
    z = _DEFAULT_KOKORO["zh"]
    return (
        os.environ.get("VOICECODE_KOKORO_VOICE_ZH", z[0]),
        os.environ.get("VOICECODE_KOKORO_LANG_ZH", z[1]),
    )


def _edge_voice_for_iso(iso_base: str | None) -> str:
    if not iso_base or iso_base in ("zh", "cmn", "yue"):
        return os.environ.get("VOICECODE_EDGE_VOICE_ZH") or os.environ.get(
            "VOICECODE_EDGE_VOICE", "zh-CN-XiaoxiaoNeural"
        )
    if iso_base == "en":
        return os.environ.get("VOICECODE_EDGE_VOICE_EN", "en-US-AvaMultilingualNeural")
    if iso_base == "ja":
        return os.environ.get("VOICECODE_EDGE_VOICE_JA", "ja-JP-NanamiNeural")
    return os.environ.get("VOICECODE_EDGE_VOICE", "zh-CN-XiaoxiaoNeural")


def _mlx_voice_and_lang(tts_inst: MlxAudioTTS, iso_base: str | None) -> tuple[str, str]:
    if tts_inst.mlx_tts_kind == MLX_TTS_KIND_QWEN3:
        return _qwen3_voice_lang(iso_base)
    return _kokoro_voice_lang(iso_base)


def _apply_voices(inner: tts.TTS, userdata: VoicecodeSessionUserdata) -> None:
    base = _base_lang(userdata.last_user_language)
    if isinstance(inner, FallbackAdapter):
        for t in inner._tts_instances:
            if isinstance(t, MlxAudioTTS):
                v, lc = _mlx_voice_and_lang(t, base)
                t._voice = v
                t._lang_code = lc
                logger.debug(
                    "MLX TTS (%s) voice=%s lang_code=%s (user_lang=%s)",
                    t.mlx_tts_kind,
                    v,
                    lc,
                    userdata.last_user_language,
                )
            elif isinstance(t, EdgeTTS):
                ev = _edge_voice_for_iso(base)
                t._voice = ev
                logger.debug("Edge TTS voice=%s (user_lang=%s)", ev, userdata.last_user_language)
    elif isinstance(inner, MlxAudioTTS):
        v, lc = _mlx_voice_and_lang(inner, base)
        inner._voice = v
        inner._lang_code = lc
    elif isinstance(inner, EdgeTTS):
        inner._voice = _edge_voice_for_iso(base)


class LanguageAwareTTS(tts.TTS):
    """Wraps inner TTS; before each synthesis, updates MLX/Edge voices from ``userdata``."""

    def __init__(self, inner: tts.TTS, userdata: VoicecodeSessionUserdata) -> None:
        self._inner = inner
        self._userdata = userdata
        self._lock = threading.Lock()
        super().__init__(
            capabilities=inner.capabilities,
            sample_rate=inner.sample_rate,
            num_channels=inner.num_channels,
        )

    @property
    def model(self) -> str:
        return f"language-aware:{self._inner.model}"

    @property
    def provider(self) -> str:
        return self._inner.provider

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        with self._lock:
            _apply_voices(self._inner, self._userdata)
            return self._inner.synthesize(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        with self._lock:
            _apply_voices(self._inner, self._userdata)
            return self._inner.stream(conn_options=conn_options)

    def prewarm(self) -> None:
        self._inner.prewarm()
