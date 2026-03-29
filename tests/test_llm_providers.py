"""
Integration tests for LLM providers using **real** configuration from ``.env`` (loaded in ``tests/conftest.py`` via ``dotenv``).

- **OpenAI SDK** (``OpenAISdkProvider``): requires ``VOICECODE_UPSTREAM_BASE_URL`` and ``VOICECODE_UPSTREAM_API_KEY`` (or ``VOLCENGINE_API_KEY`` / ``ARK_API_KEY``), and **not** a localhost bridge URL.
- **Cursor CLI** (``CliCursorProvider``): enabled by default via ``tests/conftest.py`` (``VOICECODE_TEST_CURSOR=1``); set ``VOICECODE_TEST_CURSOR=0`` to skip. Requires a runnable ``agent`` binary (same as claude-to-im ``CursorProvider``). API keys are optional; if unset, the subprocess env clears ``CURSOR_API_KEY`` / ``OPENAI_API_KEY`` so local ``agent`` auth applies.

Respect ``VOICECODE_TEST_NETWORK=0`` to skip (same convention as other integration tests).
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from voice_agent.llm.events import NormalizedEvent, NormalizedEventType
from voice_agent.llm.openai_bridge import normalized_to_openai_json, normalized_to_openai_sse
from voice_agent.llm.providers.base import StreamChatParams
from voice_agent.llm.providers.cli_provider import CliCursorProvider
from voice_agent.llm.providers.openai_sdk_provider import OpenAISdkProvider


def _network_enabled() -> bool:
    return os.environ.get("VOICECODE_TEST_NETWORK", "1") == "1"


def _openai_upstream_configured() -> bool:
    """Real remote OpenAI-compatible API (not the local 8099 bridge)."""
    if not _network_enabled():
        return False
    base = (os.environ.get("VOICECODE_UPSTREAM_BASE_URL") or "").strip().rstrip("/")
    key = (
        (os.environ.get("VOICECODE_UPSTREAM_API_KEY") or "").strip()
        or (os.environ.get("VOLCENGINE_API_KEY") or "").strip()
        or (os.environ.get("ARK_API_KEY") or "").strip()
    )
    if not base or not key:
        return False
    low = base.lower()
    if "127.0.0.1" in low or "localhost" in low:
        return False
    return True


def _cursor_agent_executable() -> str | None:
    raw = (os.environ.get("VOICECODE_CURSOR_EXECUTABLE") or os.environ.get("CTI_CURSOR_EXECUTABLE") or "agent").strip()
    if "/" in raw or raw.startswith("."):
        p = Path(raw).expanduser()
        return str(p) if p.is_file() else None
    return shutil.which(raw)


def _cursor_configured() -> bool:
    """Match claude-to-im ``CursorProvider``: ``agent`` on PATH is enough; API key optional."""
    if os.environ.get("VOICECODE_TEST_CURSOR", "").strip().lower() not in ("1", "true", "yes"):
        return False
    if not _network_enabled():
        return False
    return bool(_cursor_agent_executable())


def _sse_text_deltas(sse: str) -> str:
    parts: list[str] = []
    for line in sse.splitlines():
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        payload = json.loads(line[6:])
        ch0 = payload["choices"][0]
        c = ch0.get("delta", {}).get("content")
        if isinstance(c, str) and c:
            parts.append(c)
    return "".join(parts)


def _model_for_params() -> str:
    return (
        (os.environ.get("VOICECODE_OPENAI_MODEL") or "").strip()
        or (os.environ.get("DOUBAO_TEXT_MODEL") or "").strip()
        or (os.environ.get("VOICECODE_DEFAULT_MODEL") or "").strip()
        or "gpt-4o-mini"
    )


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _openai_upstream_configured(),
    reason=(
        "Need VOICECODE_UPSTREAM_BASE_URL + API key (not localhost); "
        "VOICECODE_TEST_NETWORK=1 (default). See tests/test_llm_providers.py docstring."
    ),
)
async def test_openai_sdk_provider_stream_uses_real_upstream() -> None:
    provider = OpenAISdkProvider(timeout_s=120.0)
    params = StreamChatParams(
        messages=[{"role": "user", "content": "Say only: ok"}],
        model=_model_for_params(),
        stream=True,
    )
    texts: list[str] = []
    events: list[NormalizedEvent] = []
    async for ev in provider.stream_chat(params):
        events.append(ev)
        if ev.type == NormalizedEventType.text and isinstance(ev.data, str):
            texts.append(ev.data)
    assert events[-1].type == NormalizedEventType.done
    errs = [e for e in events if e.type == NormalizedEventType.error]
    assert not errs, f"upstream errors: {errs!r}"
    assert any(t.strip() for t in texts), "expected non-empty streamed text from upstream"


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _openai_upstream_configured(),
    reason="Same as test_openai_sdk_provider_stream_uses_real_upstream",
)
async def test_openai_sdk_stream_normalized_to_openai_sse_shape() -> None:
    provider = OpenAISdkProvider(timeout_s=120.0)
    params = StreamChatParams(
        messages=[{"role": "user", "content": "Reply with one word: pong"}],
        model=_model_for_params(),
        stream=True,
    )

    async def gen() -> AsyncIterator[NormalizedEvent]:
        async for ev in provider.stream_chat(params):
            yield ev

    sse = "".join([x async for x in normalized_to_openai_sse(gen(), model=_model_for_params())])
    assert "chat.completion.chunk" in sse
    assert sse.rstrip().endswith("data: [DONE]")
    assert len(_sse_text_deltas(sse)) > 0


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _openai_upstream_configured(),
    reason="Same as test_openai_sdk_provider_stream_uses_real_upstream",
)
async def test_openai_sdk_non_stream_normalized_to_openai_json_shape() -> None:
    provider = OpenAISdkProvider(timeout_s=120.0)
    params = StreamChatParams(
        messages=[{"role": "user", "content": "Say only: hi"}],
        model=_model_for_params(),
        stream=False,
    )

    async def gen() -> AsyncIterator[NormalizedEvent]:
        async for ev in provider.stream_chat(params):
            yield ev

    out = await normalized_to_openai_json(gen(), model=_model_for_params())
    assert out["object"] == "chat.completion"
    assert out["choices"][0]["message"]["role"] == "assistant"
    content = str(out["choices"][0]["message"].get("content") or "")
    assert len(content.strip()) > 0
    assert out["choices"][0].get("finish_reason") == "stop"


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _cursor_configured(),
    reason=(
        "Set VOICECODE_TEST_CURSOR=1 and Cursor `agent` on PATH (or VOICECODE_CURSOR_EXECUTABLE). "
        "VOICECODE_TEST_NETWORK=1. API key optional (see claude-to-im CursorProvider)."
    ),
)
async def test_cli_cursor_provider_stream_real_agent() -> None:
    exe = _cursor_agent_executable()
    assert exe
    provider = CliCursorProvider(agent_path=exe)
    params = StreamChatParams(
        messages=[{"role": "user", "content": "Reply with exactly the word: pong"}],
        model=_model_for_params(),
        stream=True,
    )
    texts: list[str] = []
    async for ev in provider.stream_chat(params):
        if ev.type == NormalizedEventType.text and isinstance(ev.data, str):
            texts.append(ev.data)
    joined = "".join(texts).strip().lower()
    assert "pong" in joined or len(joined) > 0


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _cursor_configured(),
    reason="Same as test_cli_cursor_provider_stream_real_agent",
)
async def test_cli_cursor_stream_matches_openai_sse_text_layer() -> None:
    """After ``normalized_to_openai_sse``, Cursor output uses the same chunk/delta shape as OpenAI client."""
    exe = _cursor_agent_executable()
    assert exe
    provider = CliCursorProvider(agent_path=exe)
    params = StreamChatParams(
        messages=[{"role": "user", "content": "One word only: test"}],
        model=_model_for_params(),
        stream=True,
    )

    async def gen() -> AsyncIterator[NormalizedEvent]:
        async for ev in provider.stream_chat(params):
            yield ev

    sse = "".join([x async for x in normalized_to_openai_sse(gen(), model="gpt-4o-mini")])
    assert "chat.completion.chunk" in sse
    assert sse.rstrip().endswith("data: [DONE]")
    assert len(_sse_text_deltas(sse)) > 0


@pytest.mark.asyncio
@pytest.mark.skipif(
    not _cursor_configured(),
    reason="Same as test_cli_cursor_provider_stream_real_agent",
)
async def test_cli_cursor_user_request_create_desktop_txt() -> None:
    """Real ``agent`` CLI; same final text shape as ``POST /v1/chat/completions`` with ``stream: false``.

    User prompt: create a ``.txt`` on Desktop with fixed Chinese content. Prints the aggregated
    assistant ``content`` (use ``pytest -s`` to see stdout).
    """
    exe = _cursor_agent_executable()
    assert exe
    provider = CliCursorProvider(agent_path=exe)
    user_text = "去桌面新建一个txt文件，里面内容是笨蛋，睡觉了。"
    model = _model_for_params()
    params = StreamChatParams(
        messages=[{"role": "user", "content": user_text}],
        model=model,
        stream=False,
    )

    async def gen() -> AsyncIterator[NormalizedEvent]:
        async for ev in provider.stream_chat(params):
            yield ev

    out = await normalized_to_openai_json(gen(), model=model)
    content = str(out["choices"][0]["message"].get("content") or "")
    # Same field clients get from the HTTP bridge (non-streaming).
    print("\n--- api final text (choices[0].message.content) ---\n", content, "\n--- end ---\n", flush=True)
    assert out["object"] == "chat.completion"
    assert out["choices"][0]["message"]["role"] == "assistant"
    assert len(content.strip()) > 0
