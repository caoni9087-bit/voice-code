"""
LiveKit voice agent worker (STT/TTS: **macOS 默认 mlx-audio**；其它平台默认 faster-whisper+Edge；可用 ``VOICECODE_WHISPER_BACKEND`` 覆盖；Silero VAD；OpenAI-compatible LLM)。

## LiveKit credentials (required)

- ``LIVEKIT_URL`` — Worker 连接 LiveKit，本机可用 ``ws://127.0.0.1:7880``
- ``LIVEKIT_API_KEY`` / ``LIVEKIT_API_SECRET`` — dev 常用 ``devkey`` / ``secret``
- **局域网 WebRTC**：其它设备上的客户端需能连到本机 LiveKit；设置 ``VOICECODE_PUBLIC_HOST``（本机局域网 IP）或 ``VOICECODE_LIVEKIT_WS_URL=ws://<IP>:7880``，见 ``.env.example``。

## LLM（本机桥 + Cursor CLI / Codex）

- ``OPENAI_BASE_URL`` — e.g. ``http://127.0.0.1:8099/v1``
- ``OPENAI_API_KEY`` — e.g. ``sk-local``
- ``VOICECODE_LLM_HTTP_READ_TIMEOUT`` — optional seconds for **streaming read** to ``llm_server`` (default **600** when base URL is localhost, else **120**). LiveKit’s OpenAI plugin defaults to a **5s** read, which breaks **Codex** / **Cursor ``agent`` (cli)** / long CLI turns; set explicitly (e.g. **1800**) for Codex or ``cli`` backend.
- ``VOICECODE_LLM_BRIDGE_SESSION_ID`` — optional；未设时 **每次启动 llm_server** 生成新的 ``bridge-<hex>``，作为默认 ``session_id``（写入 CLI 子进程环境 ``VOICECODE_LLM_BRIDGE_SESSION_ID``，便于日志对齐）；请求体仍可传 ``session_id`` 覆盖。

## TTS

- **Worker 进程内**合成：非 mlx 时默认 **Edge TTS**（``edge-tts``），见 ``VOICECODE_EDGE_VOICE``；不向 ``llm_server`` 发 HTTP 做播报。
- ``VOICECODE_TTS_BACKEND=openai`` 且 ``OPENAI_BASE_URL`` 指向本机桥（8099）时，仍使用 **进程内 Edge**（与 ``/v1/audio/speech`` 同源逻辑）；仅当 ``VOICECODE_TTS_USE_REMOTE_OPENAI=1`` 或 base 为 ``api.openai.com`` / Azure OpenAI 时，Worker 才用 **HTTP OpenAI TTS**。
- **macOS 默认**整栈 ``mlx-audio`` STT+TTS：HF 模型用 ``VOICECODE_MLX_TTS_MODEL`` 或通用 ``VOICECODE_TTS_MODEL``（默认 ``mlx-community/Kokoro-82M-bf16``）；设 ``VOICECODE_WHISPER_BACKEND=faster`` 可退回 faster-whisper + Edge/远程 TTS 策略。
- **LLM→TTS 文本**：``AgentSession`` 使用 ``tts_text_transforms``：先替换 Markdown 代码块为占位口语，再 ``filter_markdown`` / ``filter_emoji``（见 ``voice_agent/tts_text_stream.py``）；HTTP ``/v1/audio/speech`` 用 ``sync_normalize_for_tts``（可关 ``VOICECODE_TTS_HTTP_NORMALIZE=0``）。
- **TTS 语种**：默认按 **每句** Whisper 的 ``language`` 选 Kokoro / Qwen3 / Edge 的语音与 ``lang_code``（``voice_agent/tts_locale_map.py``）；若需整段会话锁一种音色，设 ``VOICECODE_TTS_STICKY_SESSION_LANGUAGE=1``。

## 声纹门禁（可选）

- **开关**：``VOICECODE_SPEAKER_VERIFY=1`` / ``true`` / ``yes`` 开启；未设置、``0``、``false``、``no`` 关闭。
- **登记文件**：开启时必须设置 ``VOICECODE_OWNER_EMBEDDING_PATH``（登记向量 ``.npy``，见 ``scripts/enroll_owner_embedding.py``）；启动时会 **INFO** 打印该路径。
- **依赖**：``uv sync --extra speaker``。
- **回退**：开启但 **未设置** ``VOICECODE_OWNER_EMBEDDING_PATH``、**路径不是已存在文件**，或 **未安装 speaker 依赖** 时打 **WARNING**，并 **不启用声纹**（普通 VAD→STT）。
- 从官方 Hub 拉 ECAPA 等模型时可设 ``VOICECODE_HF_PROXY``（见 ``.env.example``）。
- 流程：VAD 切段 → ECAPA 与主人向量比对 → 失败则跳过 STT/LLM，仅播报 ``VOICECODE_SPEAKER_UNAUTHORIZED_TEXT`` 并经 DataChannel ``topic=auth_status`` 推送 ``{"code":403,...}``；成功且在会话头 ``VOICECODE_SPEAKER_TRUST_LOCK_SECONDS`` 秒内则进入 ``VOICECODE_SPEAKER_TRUST_SECONDS`` 秒免比对。

## STT 识别

- **Worker 进程内**识别：未设置时 **macOS 默认 ``mlx``**（需 ``uv sync --extra mlx``），其它系统默认 ``faster``（faster-whisper）。``llm_server`` 不提供 ASR。
- MLX ASR 模型：``VOICECODE_MLX_ASR_MODEL``（默认 ``mlx-community/whisper-large-v3-turbo-asr-fp16``）。
- 诊断日志（``INFO``）：``[voicecode][room]`` / ``[voicecode][media]``（进房、远端发轨、订阅用户音频进 STT）；``[voicecode][stt]``（送入 Whisper 前后）； finalized 句仍见 ``[voicecode][STT]``。

## STT 识别结果输出

- 日志：每句 finalized 会打 ``[voicecode][STT] ...``
- 可选 ``VOICECODE_STT_TRANSCRIPT_FILE`` 追加写入文件
- 可选 ``VOICECODE_STT_WEBHOOK_URL`` POST JSON ``{"text": "...", "is_final": true}``

## Run

```bash
uv sync
uv run python main.py dev
uv run python llm_server.py   # 另开终端：OpenAI 兼容 LLM/TTS 桥
# 或一键（LiveKit Docker + llm_server + agent；不含 dashboard）：
#   bash scripts/start_voicecode_stack.sh
#   bash scripts/stop_voicecode_stack.sh
# dashboard 独立：bash scripts/start_dashboard.sh  → http://127.0.0.1:3090
```
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Load repo-root .env before faster_whisper / huggingface_hub (HF_ENDPOINT mirror for China).
# Explicit path avoids silent miss when the worker's cwd is not the repo root.
_ENV_FILE = Path(__file__).resolve().parent / ".env"
# override=True: repo `.env` is the source of truth over pre-existing process env (shell exports).
# Return value: False = missing/unreadable file; True = file read (may apply zero keys if empty).
_DOTENV_LOADED = load_dotenv(_ENV_FILE, override=True)

from voice_agent.espeak_data_env import apply_espeak_data_path_env
from voice_agent.hf_env import apply_hf_download_env

apply_espeak_data_path_env()
apply_hf_download_env()


def _ensure_no_proxy_for_local_llm_bridge() -> None:
    """
    LiveKit's OpenAI plugin builds ``httpx.AsyncClient(trust_env=True)``. If the shell sets
    ``HTTP_PROXY`` / ``HTTPS_PROXY`` (e.g. for HF or Clash), httpx may send **local** bridge
    traffic to ``http://127.0.0.1:8099`` through the proxy → ``ConnectError`` (not an HTTP 4xx).
    ``llm_server`` / Codex subprocess proxy vars are unrelated; they do not clear the worker's
    process-level proxy. Bypass loopback for the worker's OpenAI client via ``NO_PROXY``.
    """
    base = (os.environ.get("OPENAI_BASE_URL") or "").strip().lower()
    if not base.startswith(("http://127.0.0.1", "http://localhost")):
        return
    loopback = "127.0.0.1,localhost"
    for key in ("NO_PROXY", "no_proxy"):
        cur = (os.environ.get(key) or "").strip()
        if not cur:
            os.environ[key] = loopback
        elif "127.0.0.1" not in cur:
            os.environ[key] = f"{cur},{loopback}"


_ensure_no_proxy_for_local_llm_bridge()

from livekit import rtc
from livekit.agents import APIConnectOptions, Agent, AgentSession, JobContext, WorkerOptions, cli, stt
from livekit.agents.job import AutoSubscribe
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.agents.vad import VAD
from livekit.agents.voice.events import UserInputTranscribedEvent
from livekit.plugins import openai, silero
from livekit.rtc import TrackKind, TrackSource

from livekit.agents.llm import ChatMessage
from livekit.agents.voice.events import AgentStateChangedEvent, ConversationItemAddedEvent

from voice_agent.session_userdata import VoicecodeSessionUserdata
from voice_agent.speaker_unauthorized_bridge import UnauthorizedBridge
from voice_agent.stt_factory import build_stt
from voice_agent.tts_factory import build_tts
from voice_agent.tts_language_routing import LanguageAwareTTS
from voice_agent.tts_text_stream import build_agent_session_tts_text_transforms
from voice_agent.voicecode_dashboard_events import append_event

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("voicecode.main")


def _llm_read_timeout_seconds_for_bridge_url(base_url: str) -> float:
    """
    Stream read budget for ``llm_server`` (Codex / CLI gaps between SSE chunks).

    LiveKit's ``AgentSession`` defaults ``llm_conn_options.timeout`` to **10s**; each
    ``chat.completions.create`` call passes ``timeout=httpx.Timeout(that)``, which **overrides**
    the httpx client's longer defaults — so this value must be passed via
    :class:`SessionConnectOptions` as well as the OpenAI plugin client timeout.
    """
    raw = (os.environ.get("VOICECODE_LLM_HTTP_READ_TIMEOUT") or "").strip()
    if raw:
        return float(raw)
    low = base_url.lower()
    if "127.0.0.1" in low or "localhost" in low:
        return 600.0
    return 120.0


def _llm_http_timeout_for_base_url(base_url: str) -> httpx.Timeout:
    read_s = _llm_read_timeout_seconds_for_bridge_url(base_url)
    return httpx.Timeout(connect=30.0, read=read_s, write=120.0, pool=60.0)


SYSTEM_INSTRUCTIONS = (
    "你是一个居住在北京家里的智能助手，正在通过语音与远在上海的主人交谈。"
    "语气要自然、亲切、简洁，不要说废话。"
    "请始终使用用户当前说话所使用的语言来回答（例如用户说英语则用英语回复，说中文则用中文回复）；"
    "若用户混用多种语言，以用户最后一句的主要语言为准。"
)


async def _post_stt_webhook(url: str, text: str, *, source: str = "stt") -> None:
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(
                url,
                json={"text": text, "is_final": True, "source": source},
            )
    except Exception as e:
        logger.warning("VOICECODE_STT_WEBHOOK_URL post failed: %s", e)


def _enum_name(enum_cls: type, value: int) -> str:
    try:
        return enum_cls.Name(value)
    except (ValueError, AttributeError):
        return str(value)


def _track_source_name(value: int) -> str:
    try:
        return TrackSource.Name(value)
    except ValueError:
        return str(value)


def _register_room_pipeline_logging(ctx: JobContext) -> None:
    """Log room join, remote publish, and when the agent subscribes to user audio (STT input path)."""

    room = ctx.room

    @room.on("participant_connected")
    def _on_participant_connected(participant: rtc.RemoteParticipant) -> None:
        logger.info(
            "[voicecode][room] participant_connected identity=%s sid=%s",
            participant.identity,
            participant.sid,
        )
        append_event(
            "participant_connected",
            identity=str(participant.identity),
            sid=str(participant.sid),
        )

    @room.on("participant_disconnected")
    def _on_participant_disconnected(participant: rtc.RemoteParticipant) -> None:
        reason = getattr(participant, "disconnect_reason", None)
        logger.info(
            "[voicecode][room] participant_disconnected identity=%s reason=%s",
            participant.identity,
            reason,
        )
        append_event(
            "participant_disconnected",
            identity=str(participant.identity),
            reason=str(reason) if reason is not None else None,
        )

    @room.on("track_published")
    def _on_track_published(
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        logger.info(
            "[voicecode][media] remote track_published identity=%s kind=%s source=%s pub_sid=%s",
            participant.identity,
            _enum_name(TrackKind, publication.kind),
            _track_source_name(publication.source),
            publication.sid,
        )

    @room.on("track_subscribed")
    def _on_track_subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        if track.kind == TrackKind.KIND_AUDIO:
            logger.info(
                "[voicecode][media] remote audio subscribed → STT pipeline "
                "identity=%s track_sid=%s pub_sid=%s muted=%s",
                participant.identity,
                track.sid,
                publication.sid,
                publication.muted,
            )
            append_event(
                "audio_subscribed_stt",
                identity=str(participant.identity),
                track_sid=str(track.sid),
                pub_sid=str(publication.sid),
                muted=bool(publication.muted),
            )
        else:
            logger.info(
                "[voicecode][media] remote track_subscribed identity=%s kind=%s pub_sid=%s",
                participant.identity,
                _enum_name(TrackKind, track.kind),
                publication.sid,
            )


def _tts_sticky_session_language() -> bool:
    """If True, keep the first Whisper language tag for the whole room session (legacy).

    Default is False: each final STT updates ``last_user_language`` from Whisper so TTS tracks
    the detected locale. Set ``VOICECODE_TTS_STICKY_SESSION_LANGUAGE=1`` to lock one language.
    ``VOICECODE_TTS_DYNAMIC_USER_LANGUAGE=0`` is treated as sticky (backward compatible).
    """
    if os.environ.get("VOICECODE_TTS_STICKY_SESSION_LANGUAGE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return True
    dyn = os.environ.get("VOICECODE_TTS_DYNAMIC_USER_LANGUAGE", "").strip().lower()
    if dyn in ("0", "false", "no", "off"):
        return True
    return False


def _make_stt_handler(
    userdata: VoicecodeSessionUserdata,
) -> Callable[[UserInputTranscribedEvent], None]:
    transcript_path = os.environ.get("VOICECODE_STT_TRANSCRIPT_FILE")
    webhook = os.environ.get("VOICECODE_STT_WEBHOOK_URL")

    def _on_user_input_transcribed(ev: UserInputTranscribedEvent) -> None:
        if not ev.is_final:
            return
        if ev.language is not None:
            sticky = _tts_sticky_session_language()
            if (not sticky) or userdata.last_user_language is None:
                userdata.last_user_language = str(ev.language)
                logger.info("[voicecode][lang] TTS locale from STT=%s", userdata.last_user_language)
            else:
                logger.debug(
                    "[voicecode][lang] sticky session language=%s (STT reported %s; ignored for TTS routing)",
                    userdata.last_user_language,
                    ev.language,
                )
        text = ev.transcript
        logger.info("[voicecode][STT] %s", text)
        append_event(
            "stt_final",
            text=text[:8000],
            language=str(ev.language) if ev.language is not None else None,
        )
        if transcript_path:
            try:
                with open(transcript_path, "a", encoding="utf-8") as f:
                    f.write(text + "\n")
            except OSError as err:
                logger.warning("append STT transcript file failed: %s", err)
        if webhook:
            from voice_agent.mlx_audio_config import use_mlx_audio_stack

            src = "mlx-audio" if use_mlx_audio_stack() else "faster-whisper"
            asyncio.create_task(_post_stt_webhook(webhook, text, source=src))

    return _on_user_input_transcribed


def _on_conversation_item_dashboard(ev: ConversationItemAddedEvent) -> None:
    item = ev.item
    if isinstance(item, ChatMessage):
        text = item.text_content or ""
        append_event(
            "conversation_item",
            role=str(item.role),
            text=text[:8000],
        )


def _on_agent_state_dashboard(ev: AgentStateChangedEvent) -> None:
    append_event("agent_state", old_state=ev.old_state, new_state=ev.new_state)


def _parse_dotenv_value_for_key(env_path: Path, key: str) -> str | None:
    """Read ``KEY=value`` from a dotenv file (no interpolation). Returns None if missing/unreadable."""
    if not env_path.is_file():
        return None
    try:
        text = env_path.read_text(encoding="utf-8")
    except OSError:
        return None
    prefix = f"{key}="
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith(prefix):
            val = s[len(prefix) :].strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                val = val[1:-1]
            return val
    return None


def _speaker_verify_enabled() -> bool:
    """True when env explicitly turns speaker gate on (``1`` / ``true`` / ``yes``)."""
    v = os.environ.get("VOICECODE_SPEAKER_VERIFY", "").strip().lower()
    return v in ("1", "true", "yes")


def _log_speaker_verify_env_diagnostic() -> None:
    """
    Log why speaker gate is on/off: compare ``.env`` file text vs process ``os.environ``.

    We load with ``override=True`` so file values win; if file and process still differ, the key
    may be missing from ``.env`` or something mutated ``os.environ`` after ``load_dotenv``.
    """
    key = "VOICECODE_SPEAKER_VERIFY"
    proc_raw = os.environ.get(key)
    proc_repr = repr(proc_raw) if proc_raw is not None else "(unset in process)"
    file_raw = _parse_dotenv_value_for_key(_ENV_FILE, key)
    file_repr = repr(file_raw) if file_raw is not None else f"(no {key}= line or file missing)"
    enabled = _speaker_verify_enabled()
    logger.info(
        "[voicecode][speaker] env diagnostic: %s=%s | from_dotenv_file %s=%s | "
        "load_dotenv(%s)=%s | effective_speaker_gate=%s",
        key,
        proc_repr,
        _ENV_FILE,
        file_repr,
        _ENV_FILE,
        _DOTENV_LOADED,
        enabled,
    )
    if file_raw is not None and proc_raw is not None:
        if file_raw.strip() != proc_raw.strip():
            logger.warning(
                "[voicecode][speaker] env diagnostic: process %s differs from value in %s — "
                "unexpected after load_dotenv(override=True); check for code mutating os.environ.",
                key,
                _ENV_FILE,
            )


def _log_speaker_verify_gate_path(*, using_gate: bool, note: str | None = None) -> None:
    """Per-room STT build: confirm which path is taken and raw env."""
    raw = os.environ.get("VOICECODE_SPEAKER_VERIFY")
    if using_gate:
        logger.info(
            "[voicecode][speaker] STT path: SpeakerGatedStreamAdapter (gate ON; %s=%r)",
            "VOICECODE_SPEAKER_VERIFY",
            raw,
        )
        return
    if note:
        logger.info(
            "[voicecode][speaker] STT path: StreamAdapter (gate not active; %s=%r; %s)",
            "VOICECODE_SPEAKER_VERIFY",
            raw,
            note,
        )
    else:
        logger.info(
            "[voicecode][speaker] STT path: StreamAdapter (gate OFF; %s=%r)",
            "VOICECODE_SPEAKER_VERIFY",
            raw,
        )


def _build_stt_adapted(
    vad: VAD,
    ctx: JobContext,
) -> tuple[stt.STT, UnauthorizedBridge | None]:
    """Silero VAD + inner STT; optional ECAPA speaker gate before ``recognize``."""
    stt_engine = build_stt()
    if not _speaker_verify_enabled():
        _log_speaker_verify_gate_path(using_gate=False)
        return stt.StreamAdapter(stt=stt_engine, vad=vad), None

    raw_path = os.environ.get("VOICECODE_OWNER_EMBEDDING_PATH")
    path = (raw_path or "").strip()
    if not path:
        logger.warning(
            "[voicecode][speaker] VOICECODE_SPEAKER_VERIFY=1 but VOICECODE_OWNER_EMBEDDING_PATH "
            "is not set (empty or unset); falling back to STT without speaker verification. "
            "Set VOICECODE_OWNER_EMBEDDING_PATH to the enrolled owner embedding (.npy). "
            "See scripts/enroll_owner_embedding.py",
        )
        _log_speaker_verify_gate_path(using_gate=False, note="gate requested but no embedding path")
        return stt.StreamAdapter(stt=stt_engine, vad=vad), None
    if not os.path.isfile(path):
        logger.warning(
            "[voicecode][speaker] VOICECODE_SPEAKER_VERIFY=1 but VOICECODE_OWNER_EMBEDDING_PATH=%r "
            "is not an existing regular file; falling back to STT without speaker verification.",
            path,
        )
        _log_speaker_verify_gate_path(using_gate=False, note="gate requested but embedding path not a file")
        return stt.StreamAdapter(stt=stt_engine, vad=vad), None

    try:
        import torch  # noqa: F401
    except ImportError:
        logger.warning(
            "[voicecode][speaker] VOICECODE_SPEAKER_VERIFY is enabled but PyTorch/SpeechBrain "
            "are not available (uv sync --extra speaker); "
            "falling back to STT without speaker verification.",
        )
        _log_speaker_verify_gate_path(using_gate=False, note="gate requested but torch/speaker extra missing")
        return stt.StreamAdapter(stt=stt_engine, vad=vad), None

    logger.info(
        "[voicecode][speaker] verification enabled: VOICECODE_OWNER_EMBEDDING_PATH=%s",
        path,
    )

    from voice_agent.speaker_trust import SpeakerTrustState
    from voice_agent.speaker_verifier import SpeakerVerifier
    from voice_agent.stt_speaker_gate import SpeakerGatedStreamAdapter

    threshold = float(os.environ.get("VOICECODE_SPEAKER_VERIFY_THRESHOLD", "0.75"))
    lock_s = float(os.environ.get("VOICECODE_SPEAKER_TRUST_LOCK_SECONDS", "2"))
    trust_s = float(os.environ.get("VOICECODE_SPEAKER_TRUST_SECONDS", "300"))
    msg = os.environ.get("VOICECODE_SPEAKER_UNAUTHORIZED_TEXT", "您无权使用本应用")

    verifier = SpeakerVerifier(owner_embedding_path=path)
    trust = SpeakerTrustState()
    bridge = UnauthorizedBridge(message=msg)
    bridge.room = ctx.room

    adapted = SpeakerGatedStreamAdapter(
        stt=stt_engine,
        vad=vad,
        verifier=verifier,
        trust_state=trust,
        on_unauthorized=bridge,
        threshold=threshold,
        trust_lock_seconds=lock_s,
        trust_seconds=trust_s,
    )
    _log_speaker_verify_gate_path(using_gate=True)
    return adapted, bridge


async def entrypoint(ctx: JobContext) -> None:
    logger.info(
        "[voicecode][room] job starting job_id=%s room=%s room_sid=%s",
        ctx.job.id,
        ctx.job.room.name,
        ctx.job.room.sid,
    )
    append_event(
        "room_job_start",
        job_id=str(ctx.job.id),
        room=str(ctx.job.room.name),
        room_sid=str(ctx.job.room.sid),
    )
    _register_room_pipeline_logging(ctx)
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
    logger.info(
        "[voicecode][room] ctx.connect done local_identity=%s remote_participants=%d",
        ctx.room.local_participant.identity,
        len(ctx.room.remote_participants),
    )
    append_event(
        "agent_connected",
        local_identity=str(ctx.room.local_participant.identity),
        remote_participants=len(ctx.room.remote_participants),
    )
    # ``participant_connected`` only fires for joins *after* handlers are registered; if the user
    # entered before the agent, enumerate existing remotes so logs still show who is in the room.
    for _ident, rp in ctx.room.remote_participants.items():
        logger.info(
            "[voicecode][room] remote already in room identity=%s sid=%s",
            rp.identity,
            rp.sid,
        )
        append_event(
            "user_in_room",
            identity=str(rp.identity),
            sid=str(rp.sid),
        )

    vad = silero.VAD.load()
    stt_adapted, unauthorized_bridge = _build_stt_adapted(vad, ctx)

    llm_model = (
        os.environ.get("VOICECODE_OPENAI_MODEL")
        or os.environ.get("DOUBAO_TEXT_MODEL")
        or os.environ.get("VOICECODE_DEFAULT_MODEL")
        or "gpt-4o-mini"
    )
    api_key = os.environ.get("OPENAI_API_KEY", "sk-local")
    base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8099/v1")
    _read_s = _llm_read_timeout_seconds_for_bridge_url(base_url)
    logger.info(
        "[voicecode][llm] bridge OPENAI_BASE_URL=%s HTTP_PROXY=%s HTTPS_PROXY=%s NO_PROXY=%s "
        "livekit_llm_stream_timeout_s=%s (VOICECODE_LLM_HTTP_READ_TIMEOUT / local bridge default)",
        base_url,
        (os.environ.get("HTTP_PROXY") or "-").strip() or "-",
        (os.environ.get("HTTPS_PROXY") or "-").strip() or "-",
        (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "-").strip() or "-",
        _read_s,
    )

    llm = openai.LLM(
        model=llm_model,
        api_key=api_key,
        base_url=base_url,
        timeout=_llm_http_timeout_for_base_url(base_url),
    )
    userdata = VoicecodeSessionUserdata()
    tts = LanguageAwareTTS(build_tts(), userdata)

    agent = Agent(
        instructions=SYSTEM_INSTRUCTIONS,
        stt=stt_adapted,
        vad=vad,
        llm=llm,
        tts=tts,
        turn_handling={
            "turn_detection": "vad",
            "interruption": {"enabled": True, "mode": "vad"},
        },
    )

    session = AgentSession(
        preemptive_generation=True,
        userdata=userdata,
        tts_text_transforms=build_agent_session_tts_text_transforms(),
        conn_options=SessionConnectOptions(
            llm_conn_options=APIConnectOptions(timeout=_read_s),
        ),
    )
    if unauthorized_bridge is not None:
        unauthorized_bridge.session = session
    session.on("user_input_transcribed", _make_stt_handler(userdata))
    session.on("conversation_item_added", _on_conversation_item_dashboard)
    session.on("agent_state_changed", _on_agent_state_dashboard)
    pipe = (
        "VAD → speaker → STT → LLM → TTS"
        if unauthorized_bridge is not None
        else "VAD → STT → LLM → TTS"
    )
    append_event("pipeline_start", message=pipe)
    logger.info("[voicecode][room] starting AgentSession (%s)", pipe)
    await session.start(agent, room=ctx.room)


_log_speaker_verify_env_diagnostic()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, max_retry=16))
