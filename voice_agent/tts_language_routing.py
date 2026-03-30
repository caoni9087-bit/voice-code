"""Route TTS voice / Kokoro ``lang_code`` from Whisper STT language (``VoicecodeSessionUserdata``).

``main.py`` updates ``last_user_language`` from each final STT event when Whisper reports a
language tag (see ``VOICECODE_TTS_STICKY_SESSION_LANGUAGE`` for optional session-wide lock).

Mappings live in :mod:`voice_agent.tts_locale_map` so Kokoro / Qwen3 / Edge track the detected
locale instead of a single hardcoded voice.
"""

from __future__ import annotations

import logging
import threading

from livekit.agents import tts
from livekit.agents.tts import FallbackAdapter
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS

from voice_agent.session_userdata import VoicecodeSessionUserdata
from voice_agent.tts_edge import EdgeTTS
from voice_agent.tts_locale_map import edge_voice_for_iso, kokoro_voice_and_letter, qwen3_voice_and_stored_lang
from voice_agent.tts_mlx_audio import MlxAudioTTS
from voice_agent.tts_mlx_kind import MLX_TTS_KIND_QWEN3

logger = logging.getLogger("voice_agent.tts.language_routing")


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


def _mlx_voice_and_lang(tts_inst: MlxAudioTTS, iso_base: str | None) -> tuple[str, str]:
    if tts_inst.mlx_tts_kind == MLX_TTS_KIND_QWEN3:
        return qwen3_voice_and_stored_lang(iso_base)
    return kokoro_voice_and_letter(iso_base)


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
                ev = edge_voice_for_iso(base)
                t._voice = ev
                logger.debug("Edge TTS voice=%s (user_lang=%s)", ev, userdata.last_user_language)
    elif isinstance(inner, MlxAudioTTS):
        v, lc = _mlx_voice_and_lang(inner, base)
        inner._voice = v
        inner._lang_code = lc
    elif isinstance(inner, EdgeTTS):
        inner._voice = edge_voice_for_iso(base)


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
