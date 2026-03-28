from __future__ import annotations

import os

from voice_agent.llm.providers.base import LLMProvider
from voice_agent.llm.providers.cli_provider import CliCursorProvider
from voice_agent.llm.providers.http_upstream import HttpUpstreamProvider


def get_llm_provider() -> LLMProvider:
    backend = (os.environ.get("VOICECODE_LLM_BACKEND") or "http").lower().strip()
    if backend == "cli":
        return CliCursorProvider()
    return HttpUpstreamProvider()
