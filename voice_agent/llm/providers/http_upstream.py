"""Upstream OpenAI-compatible HTTP API → normalized events."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from voice_agent.llm.events import NormalizedEvent, NormalizedEventType
from voice_agent.llm.mapping import map_openai_chat_chunk
from voice_agent.llm.providers.base import LLMProvider, StreamChatParams

logger = logging.getLogger("voice_agent.llm.http_upstream")


class HttpUpstreamProvider(LLMProvider):
    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._base_url = (base_url or os.environ.get("VOICECODE_UPSTREAM_BASE_URL") or "").rstrip("/")
        self._api_key = api_key or os.environ.get("VOICECODE_UPSTREAM_API_KEY") or os.environ.get(
            "OPENAI_API_KEY"
        )
        self._timeout = timeout_s

    async def stream_chat(self, params: StreamChatParams) -> AsyncIterator[NormalizedEvent]:
        if not self._base_url:
            yield NormalizedEvent(NormalizedEventType.error, "VOICECODE_UPSTREAM_BASE_URL is not set")
            yield NormalizedEvent(NormalizedEventType.done, None)
            return

        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        body: dict[str, Any] = {
            "model": params.model or "gpt-4o-mini",
            "messages": params.messages,
            "stream": True,
        }
        if params.working_directory:
            body["metadata"] = {"working_directory": params.working_directory}

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream("POST", url, headers=headers, json=body) as resp:
                    if resp.status_code >= 400:
                        text = await resp.aread()
                        yield NormalizedEvent(
                            NormalizedEventType.error,
                            f"upstream {resp.status_code}: {text.decode(errors='replace')[:2000]}",
                        )
                        return
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            return
                        try:
                            obj = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        for ev in map_openai_chat_chunk(obj):
                            yield ev
        except httpx.HTTPError as e:
            logger.exception("upstream http error")
            yield NormalizedEvent(NormalizedEventType.error, str(e))
