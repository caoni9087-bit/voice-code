"""Per-session state for voice pipeline (e.g. last detected user language)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VoicecodeSessionUserdata:
    """Shared with :class:`livekit.agents.voice.AgentSession` and TTS routing."""

    last_user_language: str | None = None
    """BCP-47-ish tag from STT (e.g. ``en``, ``zh``, ``en-US``)."""
