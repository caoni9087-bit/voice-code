"""Log text passed into TTS (``[voicecode][tts]``) for debugging."""

from __future__ import annotations

import logging

logger = logging.getLogger("voice_agent.tts")

_MAX_CHARS = 8000


def log_tts_input(*, backend: str, text: str) -> None:
    """INFO: full text (truncated if extremely long)."""
    n = len(text)
    if n == 0:
        logger.info("[voicecode][tts] backend=%s chars=0 (empty, silence)", backend)
        return
    if n > _MAX_CHARS:
        logger.info(
            "[voicecode][tts] backend=%s chars=%d text=%r... [truncated, total %d]",
            backend,
            n,
            text[:_MAX_CHARS],
            n,
        )
        return
    logger.info("[voicecode][tts] backend=%s chars=%d text=%r", backend, n, text)
