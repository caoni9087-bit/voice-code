from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from voice_agent.llm.events import NormalizedEvent


@dataclass
class StreamChatParams:
    """RORO-style input for LLM providers."""

    messages: list[dict[str, Any]]
    model: str | None = None
    session_id: str = "default"
    resume: str | None = None
    working_directory: str | None = None
    stream: bool = True
    temperature: float | None = None
    permission_mode: str | None = None
    abort_event: Any | None = None


class LLMProvider(ABC):
    """Yields normalized events (never raw upstream unless passthrough mode elsewhere)."""

    @abstractmethod
    def stream_chat(self, params: StreamChatParams) -> AsyncIterator[NormalizedEvent]:
        raise NotImplementedError
