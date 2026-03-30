from __future__ import annotations

import os

from voice_agent.llm.providers.base import LLMProvider
from voice_agent.llm.providers.cli_provider import CliCursorProvider
from voice_agent.llm.providers.codex_provider import CodexCliProvider
from voice_agent.llm.providers.http_upstream import HttpUpstreamProvider
from voice_agent.llm.providers.openai_sdk_provider import OpenAISdkProvider


def get_llm_provider() -> LLMProvider:
    backend = (os.environ.get("VOICECODE_LLM_BACKEND") or "openai").lower().strip()
    if backend == "cli":
        return CliCursorProvider()
    if backend == "codex":
        return CodexCliProvider()
    if backend == "http":
        return HttpUpstreamProvider()
    return OpenAISdkProvider()
