"""Map normalized events → OpenAI chat.completion (+ stream chunks)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator

from voice_agent.llm.events import NormalizedEvent, NormalizedEventType


def _chunk(
    *,
    chunk_id: str,
    model: str,
    delta: dict[str, object],
    finish_reason: str | None = None,
) -> str:
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def normalized_to_openai_sse(
    events: AsyncIterator[NormalizedEvent],
    *,
    model: str,
) -> AsyncIterator[str]:
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    async for ev in events:
        if ev.type == NormalizedEventType.text and isinstance(ev.data, str):
            yield _chunk(chunk_id=chunk_id, model=model, delta={"content": ev.data}, finish_reason=None)
        elif ev.type == NormalizedEventType.error:
            msg = ev.data if isinstance(ev.data, str) else json.dumps(ev.data)
            yield _chunk(
                chunk_id=chunk_id,
                model=model,
                delta={"content": f"\n[error] {msg}"},
                finish_reason=None,
            )
        elif ev.type == NormalizedEventType.tool_use:
            # Represent tools as plain text for simple TTS/LLM clients
            yield _chunk(
                chunk_id=chunk_id,
                model=model,
                delta={"content": f"\n[tool] {ev.data!s}"},
                finish_reason=None,
            )
        elif ev.type == NormalizedEventType.done:
            break
    yield _chunk(chunk_id=chunk_id, model=model, delta={}, finish_reason="stop")
    yield "data: [DONE]\n\n"


async def normalized_to_openai_json(
    events: AsyncIterator[NormalizedEvent],
    *,
    model: str,
) -> dict[str, object]:
    parts: list[str] = []
    async for ev in events:
        if ev.type == NormalizedEventType.text and isinstance(ev.data, str):
            parts.append(ev.data)
        elif ev.type == NormalizedEventType.error:
            msg = ev.data if isinstance(ev.data, str) else "error"
            parts.append(f"\n[error] {msg}")
    content = "".join(parts)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
