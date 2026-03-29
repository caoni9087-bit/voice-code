"""
Streaming TTS text transforms for :class:`livekit.agents.voice.AgentSession`.

Pipeline: fenced code blocks → LiveKit ``filter_markdown`` → ``filter_emoji``.

Fenced blocks are replaced with a short spoken placeholder so Kokoro/Edge never read
backticks, braces, or spell out code.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterable, Sequence

from livekit.agents.voice.transcription.filters import filter_emoji, filter_markdown
from livekit.agents.voice.transcription.text_transforms import TextTransforms

logger = logging.getLogger("voice_agent.tts_text_stream")


def _placeholder() -> str:
    return os.environ.get(
        "VOICECODE_TTS_CODE_PLACEHOLDER",
        "（此处包含一段代码示例，请在屏幕上查看）",
    )


def _max_code_bytes() -> int:
    raw = os.environ.get("VOICECODE_TTS_FENCE_MAX_CODE_BYTES", "50000")
    try:
        return max(1024, int(raw))
    except ValueError:
        return 50000


async def voicecode_stream_replace_fenced_code(text: AsyncIterable[str]) -> AsyncIterable[str]:
    """Replace Markdown ``` fenced blocks with a spoken placeholder; streaming-safe."""
    placeholder = _placeholder()
    max_code = _max_code_bytes()
    buf = ""
    state: str = "OUT"  # OUT | SKIP | CODE

    async for chunk in text:
        buf += chunk
        while buf:
            if state == "OUT":
                i = buf.find("```")
                if i == -1:
                    if len(buf) > 2:
                        yield buf[:-2]
                        buf = buf[-2:]
                    break
                yield buf[:i]
                buf = buf[i + 3 :]
                state = "SKIP"
            elif state == "SKIP":
                nl = buf.find("\n")
                if nl != -1:
                    buf = buf[nl + 1 :]
                    state = "CODE"
                    continue
                # Same-line empty fence: ``` ``` without a newline after the opener
                j = buf.find("```")
                if j != -1:
                    buf = buf[j + 3 :]
                    yield placeholder
                    state = "OUT"
                    continue
                if len(buf) > 128:
                    state = "CODE"
                break
            else:  # CODE
                j = buf.find("```")
                if j == -1:
                    if len(buf) > max_code:
                        yield placeholder
                        buf = ""
                        state = "OUT"
                    break
                buf = buf[j + 3 :]
                yield placeholder
                state = "OUT"

    if state == "OUT" and buf:
        yield buf
    elif state == "CODE":
        yield placeholder
    elif state == "SKIP":
        pass


def build_agent_session_tts_text_transforms() -> Sequence[TextTransforms] | None:
    """Return transforms for ``AgentSession(tts_text_transforms=...)`` or ``None`` to disable."""
    flag = os.environ.get("VOICECODE_TTS_TEXT_TRANSFORMS", "1").strip().lower()
    if flag in ("0", "false", "no", "off", "none"):
        logger.info("TTS text transforms disabled (VOICECODE_TTS_TEXT_TRANSFORMS=%s)", flag)
        return None
    return [
        voicecode_stream_replace_fenced_code,
        filter_markdown,
        filter_emoji,
    ]
