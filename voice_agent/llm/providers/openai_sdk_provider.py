"""Upstream OpenAI-compatible API via the official ``openai`` AsyncOpenAI client (e.g. 火山方舟 Ark)."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from typing import Any

from openai import APIError, AsyncOpenAI, OpenAIError

from voice_agent.llm.events import NormalizedEvent, NormalizedEventType
from voice_agent.llm.mapping import map_openai_chat_chunk
from voice_agent.llm.providers.base import LLMProvider, StreamChatParams

logger = logging.getLogger("voice_agent.llm.openai_sdk")


def _abort_is_set(abort_event: Any) -> bool:
    if abort_event is None:
        return False
    is_set = getattr(abort_event, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    return False


def _upstream_base_url() -> str:
    explicit = (os.environ.get("VOICECODE_UPSTREAM_BASE_URL") or "").strip().rstrip("/")
    if explicit:
        return explicit
    # Optional single-env setups: external Ark URL in OPENAI_BASE_URL (not localhost bridge)
    fallback = (os.environ.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    if fallback and "127.0.0.1" not in fallback and "localhost" not in fallback.lower():
        return fallback
    return ""


def _upstream_api_key() -> str:
    return (
        (os.environ.get("VOICECODE_UPSTREAM_API_KEY") or "").strip()
        or (os.environ.get("VOLCENGINE_API_KEY") or "").strip()
        or (os.environ.get("ARK_API_KEY") or "").strip()
    )


def _default_upstream_model() -> str:
    return (
        (os.environ.get("VOICECODE_DEFAULT_MODEL") or "").strip()
        or (os.environ.get("DOUBAO_TEXT_MODEL") or "").strip()
        or "gpt-4o-mini"
    )


# OpenAI-style names sent by LiveKit / clients; 火山方舟需使用 ep-… 推理端点 ID
_PLACEHOLDER_OPENAI_MODELS = frozenset(
    {
        "gpt-4o-mini",
        "gpt-4o",
        "gpt-4-turbo",
        "gpt-3.5-turbo",
        "gpt-4",
        "gpt-4o-mini-2024-07-18",
    }
)


def _resolve_model_for_volcengine_ark(model: str) -> str:
    """When upstream is Ark, replace placeholder ``gpt-*`` ids with ``DOUBAO_TEXT_MODEL`` / default."""
    base = _upstream_base_url().lower()
    if "volces.com" not in base and "ark.cn-beijing" not in base:
        return model
    ep = (os.environ.get("DOUBAO_TEXT_MODEL") or os.environ.get("VOICECODE_DEFAULT_MODEL") or "").strip()
    if not ep:
        return model
    m = model.strip()
    if not m or m in _PLACEHOLDER_OPENAI_MODELS or m.startswith("gpt-"):
        return ep
    return m


def _chunk_to_dict(chunk: object) -> dict[str, Any]:
    if hasattr(chunk, "model_dump"):
        return chunk.model_dump()
    if hasattr(chunk, "dict"):
        return chunk.dict()  # type: ignore[no-any-return]
    return {}


class OpenAISdkProvider(LLMProvider):
    """``AsyncOpenAI`` streaming / non-streaming chat → :class:`NormalizedEvent`."""

    def __init__(self, *, timeout_s: float = 120.0) -> None:
        self._timeout = timeout_s

    async def stream_chat(self, params: StreamChatParams) -> AsyncIterator[NormalizedEvent]:
        base_url = _upstream_base_url()
        api_key = _upstream_api_key()
        if not base_url:
            yield NormalizedEvent(
                NormalizedEventType.error,
                "Set VOICECODE_UPSTREAM_BASE_URL (e.g. https://ark.cn-beijing.volces.com/api/v3)",
            )
            yield NormalizedEvent(NormalizedEventType.done, None)
            return
        if not api_key:
            yield NormalizedEvent(
                NormalizedEventType.error,
                "Set VOICECODE_UPSTREAM_API_KEY (or VOLCENGINE_API_KEY / ARK_API_KEY)",
            )
            yield NormalizedEvent(NormalizedEventType.done, None)
            return

        model = _resolve_model_for_volcengine_ark((params.model or "").strip() or _default_upstream_model())
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=self._timeout)

        create_kw: dict[str, Any] = {
            "model": model,
            "messages": params.messages,
        }
        if params.temperature is not None:
            create_kw["temperature"] = params.temperature

        try:
            if not params.stream:
                completion = await client.chat.completions.create(stream=False, **create_kw)
                if not completion.choices:
                    yield NormalizedEvent(NormalizedEventType.error, "empty completion.choices from upstream")
                    yield NormalizedEvent(NormalizedEventType.done, None)
                    return
                choice0 = completion.choices[0].message
                content = (choice0.content or "") if choice0 else ""
                if content:
                    yield NormalizedEvent(NormalizedEventType.text, content)
                yield NormalizedEvent(NormalizedEventType.done, None)
                return

            stream = await client.chat.completions.create(stream=True, **create_kw)
            async for chunk in stream:
                if _abort_is_set(params.abort_event):
                    break
                obj = _chunk_to_dict(chunk)
                for ev in map_openai_chat_chunk(obj):
                    yield ev
        except (APIError, OpenAIError) as e:
            logger.exception("OpenAI SDK upstream error")
            yield NormalizedEvent(NormalizedEventType.error, str(e))
        except Exception as e:
            logger.exception("OpenAI SDK unexpected error")
            yield NormalizedEvent(NormalizedEventType.error, str(e))

        yield NormalizedEvent(NormalizedEventType.done, None)
