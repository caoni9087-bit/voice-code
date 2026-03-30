"""
HTTP LLM service: OpenAI-compatible `/v1/chat/completions`, `/v1/audio/speech` (Edge TTS or mlx-audio WAV on macOS), plus normalized streams.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from voice_agent.llm.events import NormalizedEvent, NormalizedEventType
from voice_agent.llm.openai_bridge import normalized_to_openai_json, normalized_to_openai_sse
from voice_agent.llm.providers.base import LLMProvider, StreamChatParams
from voice_agent.llm.providers.factory import get_llm_provider
from voice_agent.lan_config import livekit_ws_url_for_clients
from voice_agent.llm.speech_edge import (
    resolve_edge_voice,
    speed_to_edge_rate,
    synthesize_speech_mp3,
)
from voice_agent.mlx_audio_config import use_mlx_for_http_tts_bridge
from voice_agent.tts_text_normalize import sync_normalize_for_tts
from voice_agent.voicecode_dashboard_events import append_event

logger = logging.getLogger("voice_agent.llm.service")

# One id per llm_server process unless VOICECODE_LLM_BRIDGE_SESSION_ID is set (restarts get a new id).
_LLM_BRIDGE_INSTANCE_SESSION: str = (
    os.environ.get("VOICECODE_LLM_BRIDGE_SESSION_ID") or f"bridge-{uuid.uuid4().hex[:16]}"
)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    logger.info(
        "llm bridge process start: instance_session_id=%s backend=%s pid=%s",
        _LLM_BRIDGE_INSTANCE_SESSION,
        (os.environ.get("VOICECODE_LLM_BACKEND") or "openai").strip(),
        os.getpid(),
    )
    yield
    logger.info("llm bridge process shutdown")


app = FastAPI(title="Voicecode LLM bridge", version="0.1.0", lifespan=_lifespan)
# 允许局域网其它机器上的前端或脚本调用 OpenAI 兼容 API（逗号分隔源，或 *）
_cors = (os.environ.get("VOICECODE_CORS_ALLOW_ORIGINS") or "*").strip()
_cors_origins = [x.strip() for x in _cors.split(",") if x.strip()] if _cors != "*" else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]]


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), extra="allow")

    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = False
    session_id: str | None = Field(None, description="Bridge session id")
    resume: str | None = Field(None, description="Resume id for Cursor agent --resume")
    working_directory: str | None = None
    temperature: float | None = None


class LiveKitTokenResponse(BaseModel):
    """JWT and metadata for browser / agents-playground to connect to LiveKit over WebSocket."""

    access_token: str = Field(..., description="LiveKit room JWT (Authorization bearer for RTC connect)")
    token: str = Field(..., description="Same as access_token (alias for clients expecting `token`)")
    server_url: str = Field(..., description="WebSocket URL clients should use (from lan_config / env)")
    room_name: str
    participant_identity: str
    expires_in: int = Field(..., description="Token TTL in seconds")


class SpeechRequest(BaseModel):
    """Subset of OpenAI `Create speech` request; synthesis uses Edge TTS."""

    model_config = ConfigDict(protected_namespaces=(), extra="allow")

    model: str | None = Field(None, description="Ignored; Edge TTS does not use OpenAI model ids")
    input: str = Field(..., description="Text to synthesize")
    voice: str | None = Field(None, description="OpenAI voice id or full Edge neural voice id")
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: float | None = Field(1.0, description="OpenAI speed 0.25–4.0, mapped to Edge rate")


def _messages_to_payload(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        c: Any = m.content
        if isinstance(c, list):
            c = " ".join(
                str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in c
            )
        out.append({"role": m.role, "content": c})
    return out


def _check_auth(request: Request) -> None:
    expected = os.environ.get("VOICECODE_API_KEY")
    if not expected:
        return
    auth = request.headers.get("authorization") or ""
    if auth != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _mint_livekit_room_token(*, room_name: str, identity: str, ttl_seconds: int) -> str:
    api_key = (os.environ.get("LIVEKIT_API_KEY") or "").strip()
    api_secret = (os.environ.get("LIVEKIT_API_SECRET") or "").strip()
    if not api_key or not api_secret:
        raise HTTPException(
            status_code=503,
            detail="LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set to issue LiveKit tokens",
        )
    from livekit.api import AccessToken, VideoGrants

    grant = VideoGrants(
        room_join=True,
        room=room_name,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=True,
    )
    return (
        AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_grants(grant)
        .with_ttl(timedelta(seconds=ttl_seconds))
        .to_jwt()
    )


async def _disconnect_watcher(request: Request, abort: asyncio.Event) -> None:
    while True:
        if await request.is_disconnected():
            abort.set()
            return
        await asyncio.sleep(0.2)


async def _passthrough_stream(request: ChatCompletionRequest) -> AsyncIterator[bytes]:
    base = (os.environ.get("VOICECODE_UPSTREAM_BASE_URL") or "").rstrip("/")
    if not base:
        err = json.dumps({"error": "VOICECODE_UPSTREAM_BASE_URL required for passthrough"}).encode()
        yield err + b"\n"
        return
    key = os.environ.get("VOICECODE_UPSTREAM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    body = request.model_dump(exclude_none=True)
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", f"{base}/chat/completions", headers=headers, json=body) as resp:
            async for chunk in resp.aiter_bytes():
                yield chunk


def _preview_for_log(data: Any, max_len: int = 320) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        s = data
    else:
        try:
            s = json.dumps(data, ensure_ascii=False)
        except Exception:
            s = str(data)
    return s if len(s) <= max_len else s[:max_len] + "…"


def _messages_payload_preview(messages: list[dict[str, Any]], max_len: int = 600) -> str:
    try:
        s = json.dumps(messages, ensure_ascii=False)
    except Exception:
        s = str(messages)
    return s if len(s) <= max_len else s[:max_len] + "…"


async def _stream_with_llm_logs(
    provider: LLMProvider,
    params: StreamChatParams,
    *,
    bridge_session: str,
    route: str,
) -> AsyncIterator[NormalizedEvent]:
    """INFO/DEBUG logs for each provider (Codex/OpenAI/CLI) — see ``voice_agent.llm.codex`` for subprocess detail."""
    backend = (os.environ.get("VOICECODE_LLM_BACKEND") or "openai").lower().strip()
    logger.info(
        "%s: provider stream start backend=%s bridge_session=%s model=%s resume=%s cwd=%s "
        "msg_count=%d stream_param=%s",
        route,
        backend,
        bridge_session,
        params.model,
        params.resume,
        params.working_directory,
        len(params.messages),
        params.stream,
    )
    logger.debug("%s: messages_json_preview=%s", route, _messages_payload_preview(params.messages))
    n = 0
    text_chars = 0
    try:
        async for ev in provider.stream_chat(params):
            n += 1
            if ev.type == NormalizedEventType.text and isinstance(ev.data, str):
                text_chars += len(ev.data)
                logger.debug("%s: event n=%d type=text chunk_len=%d preview=%r", route, n, len(ev.data), ev.data[:120])
            elif ev.type == NormalizedEventType.error:
                logger.warning("%s: event n=%d type=error data=%s", route, n, ev.data)
            elif ev.type == NormalizedEventType.done:
                logger.info(
                    "%s: stream done backend=%s events=%d assistant_text_chars=%d",
                    route,
                    backend,
                    n,
                    text_chars,
                )
            else:
                logger.info(
                    "%s: event n=%d type=%s data=%s",
                    route,
                    n,
                    ev.type.value,
                    _preview_for_log(ev.data),
                )
            yield ev
    except Exception:
        logger.exception("%s: provider.stream_chat failed backend=%s bridge_session=%s", route, backend, bridge_session)
        raise


def _last_user_message_preview(messages: list[ChatMessage]) -> str:
    for m in reversed(messages):
        if m.role != "user":
            continue
        c = m.content
        if isinstance(c, str):
            return c[:500]
        return str(c)[:500]
    return ""


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request, body: ChatCompletionRequest) -> StreamingResponse | JSONResponse:
    _check_auth(request)

    bridge_model = (
        body.model
        or os.environ.get("VOICECODE_DEFAULT_MODEL")
        or os.environ.get("DOUBAO_TEXT_MODEL")
        or "gpt-4o-mini"
    )
    _sess = body.session_id or _LLM_BRIDGE_INSTANCE_SESSION
    append_event(
        "llm_bridge_request",
        model=str(bridge_model),
        stream=bool(body.stream),
        user_preview=_last_user_message_preview(body.messages),
        session_id=_sess,
    )

    if os.environ.get("VOICECODE_PASSTHROUGH", "").lower() in ("1", "true", "yes"):
        if body.stream:
            return StreamingResponse(
                _passthrough_stream(body),
                media_type="text/event-stream",
            )
        base = (os.environ.get("VOICECODE_UPSTREAM_BASE_URL") or "").rstrip("/")
        key = os.environ.get("VOICECODE_UPSTREAM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        async with httpx.AsyncClient(timeout=120.0) as client:
            r = await client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body.model_dump(exclude_none=True),
            )
        return JSONResponse(content=r.json(), status_code=r.status_code)

    provider = get_llm_provider()
    model = bridge_model
    abort = asyncio.Event()
    asyncio.create_task(_disconnect_watcher(request, abort))

    params = StreamChatParams(
        messages=_messages_to_payload(body.messages),
        model=body.model,
        session_id=_sess,
        resume=body.resume,
        working_directory=body.working_directory,
        stream=body.stream,
        temperature=body.temperature,
        abort_event=abort,
    )
    logger.info(
        "POST /v1/chat/completions: client=%s backend=%s session_id=%s stream=%s model=%s resume=%s cwd=%s",
        request.client.host if request.client else "?",
        (os.environ.get("VOICECODE_LLM_BACKEND") or "openai").lower().strip(),
        _sess,
        body.stream,
        bridge_model,
        body.resume,
        body.working_directory,
    )

    async def gen_norm() -> AsyncIterator[NormalizedEvent]:
        async for ev in _stream_with_llm_logs(
            provider, params, bridge_session=_sess, route="chat_completions"
        ):
            yield ev

    if body.stream:

        async def openai_bytes() -> AsyncIterator[bytes]:
            async for line in normalized_to_openai_sse(gen_norm(), model=model):
                yield line.encode()

        return StreamingResponse(openai_bytes(), media_type="text/event-stream")

    result = await normalized_to_openai_json(gen_norm(), model=model)
    return JSONResponse(content=result)


@app.post("/v1/voicecode/stream")
async def normalized_stream(request: Request, body: ChatCompletionRequest) -> StreamingResponse:
    """Normalized events: default SSE; use `Accept: application/x-ndjson` for NDJSON lines."""
    _check_auth(request)

    provider = get_llm_provider()
    abort = asyncio.Event()
    asyncio.create_task(_disconnect_watcher(request, abort))

    _vsess = body.session_id or _LLM_BRIDGE_INSTANCE_SESSION
    params = StreamChatParams(
        messages=_messages_to_payload(body.messages),
        model=body.model,
        session_id=_vsess,
        resume=body.resume,
        working_directory=body.working_directory,
        stream=True,
        temperature=body.temperature,
        abort_event=abort,
    )
    logger.info(
        "POST /v1/voicecode/stream: client=%s backend=%s session_id=%s model=%s resume=%s cwd=%s",
        request.client.host if request.client else "?",
        (os.environ.get("VOICECODE_LLM_BACKEND") or "openai").lower().strip(),
        _vsess,
        body.model,
        body.resume,
        body.working_directory,
    )
    accept = request.headers.get("accept", "")
    ndjson = "ndjson" in accept.lower()

    async def sse_body() -> AsyncIterator[bytes]:
        async for ev in _stream_with_llm_logs(
            provider, params, bridge_session=_vsess, route="voicecode_stream"
        ):
            if ndjson:
                yield (ev.to_ndjson_line()).encode()
            else:
                yield ev.to_sse_line().encode()

    media = "application/x-ndjson" if ndjson else "text/event-stream"
    return StreamingResponse(sse_body(), media_type=media)


@app.post("/v1/audio/speech", response_model=None)
async def create_speech(request: Request, body: SpeechRequest) -> Response:
    """OpenAI-compatible TTS: Edge MP3 by default; mlx-audio stack returns WAV on macOS."""
    _check_auth(request)

    text = body.input.strip()
    if os.environ.get("VOICECODE_TTS_HTTP_NORMALIZE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ):
        text = sync_normalize_for_tts(text)
    if not text:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": "input must be non-empty",
                    "type": "invalid_request_error",
                }
            },
        )

    if use_mlx_for_http_tts_bridge():
        if body.response_format not in ("wav", "mp3"):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            f"response_format {body.response_format!r} is not supported with mlx-audio; "
                            "use wav (recommended) or mp3 (same as wav for this bridge)."
                        ),
                        "type": "invalid_request_error",
                    }
                },
            )
        try:
            from voice_agent.tts_mlx_audio import synthesize_mlx_tts_to_wav_bytes

            wav = await synthesize_mlx_tts_to_wav_bytes(text)
        except Exception as e:
            logger.exception("mlx-audio TTS failed")
            raise HTTPException(
                status_code=502,
                detail={"error": {"message": str(e), "type": "tts_error"}},
            ) from e
        return Response(
            content=wav,
            media_type="audio/wav",
            headers={"Content-Disposition": 'attachment; filename="speech.wav"'},
        )

    if body.response_format != "mp3":
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": (
                        f"response_format {body.response_format!r} is not supported; "
                        "this bridge returns MP3 from Edge TTS (use mp3), "
                        "or on macOS with mlx-audio use wav/mp3 (uv sync --extra mlx)."
                    ),
                    "type": "invalid_request_error",
                }
            },
        )

    voice = resolve_edge_voice(body.voice)
    rate = speed_to_edge_rate(body.speed)

    try:
        audio = await synthesize_speech_mp3(text=text, voice=voice, rate=rate)
    except Exception as e:
        logger.exception("edge-tts failed")
        raise HTTPException(
            status_code=502,
            detail={"error": {"message": str(e), "type": "tts_error"}},
        ) from e

    if len(audio) < 64:
        raise HTTPException(
            status_code=502,
            detail={
                "error": {
                    "message": "TTS produced empty or truncated audio",
                    "type": "tts_error",
                }
            },
        )

    return Response(
        content=audio,
        media_type="audio/mpeg",
        headers={"Content-Disposition": 'attachment; filename="speech.mp3"'},
    )


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/livekit/token", response_model=LiveKitTokenResponse)
async def livekit_token(
    request: Request,
    room: str | None = Query(
        None,
        description="LiveKit room name; default VOICECODE_LIVEKIT_DEFAULT_ROOM or voicecode",
    ),
    identity: str | None = Query(
        None,
        description="Participant identity; random client-… if omitted",
    ),
    ttl: int | None = Query(
        None,
        ge=60,
        le=86400,
        description="JWT lifetime in seconds (60–86400); default from VOICECODE_LIVEKIT_TOKEN_TTL_SECONDS or 21600",
    ),
) -> LiveKitTokenResponse:
    """Return a LiveKit access JWT plus the client WebSocket URL so UIs only need the HTTP base + WS URL discovery."""
    _check_auth(request)

    room_name = (room or os.environ.get("VOICECODE_LIVEKIT_DEFAULT_ROOM") or "voicecode").strip()
    if not room_name:
        raise HTTPException(status_code=400, detail="room name must be non-empty")

    ident = (identity or "").strip() or f"client-{uuid.uuid4().hex[:12]}"
    try:
        default_ttl = int(os.environ.get("VOICECODE_LIVEKIT_TOKEN_TTL_SECONDS") or "21600")
    except ValueError:
        default_ttl = 21600
    default_ttl = max(60, min(86400, default_ttl))
    ttl_seconds = ttl if ttl is not None else default_ttl
    ttl_seconds = max(60, min(86400, ttl_seconds))

    jwt_str = _mint_livekit_room_token(room_name=room_name, identity=ident, ttl_seconds=ttl_seconds)
    ws_url = livekit_ws_url_for_clients()
    return LiveKitTokenResponse(
        access_token=jwt_str,
        token=jwt_str,
        server_url=ws_url,
        room_name=room_name,
        participant_identity=ident,
        expires_in=ttl_seconds,
    )
