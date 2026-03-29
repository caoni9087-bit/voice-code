"""
Sync text normalization for TTS (HTTP ``/v1/audio/speech`` and full-string cleanup).

Strips fenced Markdown code blocks (replaced with a spoken placeholder), then applies the
same inline/line patterns as LiveKit's ``filter_markdown`` (imported regex lists).
"""

from __future__ import annotations

import os
import re

from livekit.agents.voice.transcription.filters import INLINE_PATTERNS, LINE_PATTERNS

# Multiline fenced blocks: optional info string, body, closing fence
_FENCED_BLOCK_RE = re.compile(
    r"```[^\n`]*\n([\s\S]*?)```",
    re.MULTILINE,
)
# Single-line empty or short: ``` ``` or ```text```
_FENCED_INLINE_RE = re.compile(r"```[^\n`]*```")


def tts_code_placeholder() -> str:
    return os.environ.get(
        "VOICECODE_TTS_CODE_PLACEHOLDER",
        "（此处包含一段代码示例，请在屏幕上查看）",
    )


def sync_normalize_for_tts(text: str) -> str:
    """Remove fenced code blocks and Markdown noise for spoken output (full string)."""
    if not text:
        return text
    ph = tts_code_placeholder()
    out = _FENCED_BLOCK_RE.sub(ph, text)
    out = _FENCED_INLINE_RE.sub(ph, out)
    for pattern, replacement in LINE_PATTERNS:
        out = pattern.sub(replacement, out)
    for pattern, replacement in INLINE_PATTERNS:
        out = pattern.sub(replacement, out)
    return out.strip()
