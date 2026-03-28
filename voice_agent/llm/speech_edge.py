"""
OpenAI-compatible `/v1/audio/speech` synthesis via Microsoft Edge TTS (`edge-tts`).

Only ``response_format=mp3`` is implemented (Edge stream is MP3). Other formats return 400.
"""

from __future__ import annotations

import os
import edge_tts

# OpenAI voice names -> Edge neural voices (best-effort; unknown names pass-through if they look like Edge IDs)
_OPENAI_VOICE_TO_EDGE: dict[str, str] = {
    "alloy": "en-US-AvaMultilingualNeural",
    "echo": "en-US-AndrewMultilingualNeural",
    "fable": "en-GB-SoniaNeural",
    "onyx": "en-US-EricNeural",
    "nova": "en-US-JennyNeural",
    "shimmer": "en-US-AriaNeural",
    "ash": "zh-CN-XiaoxiaoNeural",
    "ballad": "en-US-JennyNeural",
    "coral": "en-US-AvaNeural",
    "sage": "en-US-JennyNeural",
    "verse": "en-US-GuyNeural",
}


def resolve_edge_voice(requested: str | None) -> str:
    if not requested:
        return os.environ.get("VOICECODE_EDGE_VOICE", "zh-CN-XiaoxiaoNeural")
    key = requested.strip()
    if key in _OPENAI_VOICE_TO_EDGE:
        return _OPENAI_VOICE_TO_EDGE[key]
    if "Neural" in key and "-" in key:
        return key
    return os.environ.get("VOICECODE_EDGE_VOICE", "zh-CN-XiaoxiaoNeural")


def speed_to_edge_rate(speed: float | None) -> str:
    """Map OpenAI speed (0.25–4.0) to Edge ``rate`` like ``+10%``."""
    if speed is None:
        return os.environ.get("VOICECODE_EDGE_RATE", "+0%")
    s = max(0.25, min(4.0, float(speed)))
    pct = int(round((s - 1.0) * 100))
    return f"{pct:+d}%"


async def synthesize_speech_mp3(*, text: str, voice: str, rate: str) -> bytes:
    if not text.strip():
        return b""
    buf = bytearray()
    comm = edge_tts.Communicate(text, voice, rate=rate)
    async for chunk in comm.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            buf.extend(chunk["data"])
    return bytes(buf)
