"""
LiveKit voice agent worker (STT/TTS: **macOS 默认 mlx-audio**；其它平台默认 faster-whisper+Edge；可用 ``VOICECODE_WHISPER_BACKEND`` 覆盖；Silero VAD；OpenAI-compatible LLM)。

## LiveKit credentials (required)

- ``LIVEKIT_URL`` — e.g. ``ws://192.168.1.127:7880``
- ``LIVEKIT_API_KEY`` / ``LIVEKIT_API_SECRET`` — dev 常用 ``devkey`` / ``secret``

## LLM（本机桥 + Cursor CLI）

- ``OPENAI_BASE_URL`` — e.g. ``http://127.0.0.1:8090/v1``
- ``OPENAI_API_KEY`` — e.g. ``sk-local``

## TTS

- **Worker 进程内**合成：非 mlx 时默认 **Edge TTS**（``edge-tts``），见 ``VOICECODE_EDGE_VOICE``；不向 ``llm_server`` 发 HTTP 做播报。
- ``VOICECODE_TTS_BACKEND=openai`` 且 ``OPENAI_BASE_URL`` 指向本机桥（8090）时，仍使用 **进程内 Edge**（与 ``/v1/audio/speech`` 同源逻辑）；仅当 ``VOICECODE_TTS_USE_REMOTE_OPENAI=1`` 或 base 为 ``api.openai.com`` / Azure OpenAI 时，Worker 才用 **HTTP OpenAI TTS**。
- **macOS 默认**整栈 ``mlx-audio`` STT+TTS（见 ``VOICECODE_MLX_*``）；设 ``VOICECODE_WHISPER_BACKEND=faster`` 可退回 faster-whisper + Edge/远程 TTS 策略。

## STT 识别

- **Worker 进程内**识别：未设置时 **macOS 默认 ``mlx``**（需 ``uv sync --extra mlx``），其它系统默认 ``faster``（faster-whisper）。``llm_server`` 不提供 ASR。
- MLX ASR 模型：``VOICECODE_MLX_ASR_MODEL``（默认 ``mlx-community/whisper-large-v3-turbo-asr-fp16``）。

## STT 识别结果输出

- 日志：每句 finalized 会打 ``[voicecode][STT] ...``
- 可选 ``VOICECODE_STT_TRANSCRIPT_FILE`` 追加写入文件
- 可选 ``VOICECODE_STT_WEBHOOK_URL`` POST JSON ``{"text": "...", "is_final": true}``

## Run

```bash
uv sync
uv run python main.py dev
uv run python llm_server.py   # 另开终端，若用 Cursor CLI 上游
```
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable

import httpx
from dotenv import load_dotenv

# Load .env before faster_whisper / huggingface_hub (HF_ENDPOINT mirror for China).
load_dotenv()

from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli, stt
from livekit.agents.job import AutoSubscribe
from livekit.agents.voice.events import UserInputTranscribedEvent
from livekit.plugins import openai, silero

from voice_agent.stt_factory import build_stt
from voice_agent.tts_factory import build_tts

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("voicecode.main")

SYSTEM_INSTRUCTIONS = (
    "你是一个居住在北京家里的智能助手，正在通过语音与远在上海的主人交谈。"
    "语气要自然、亲切、简洁，不要说废话。"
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


def _make_stt_handler() -> Callable[[UserInputTranscribedEvent], None]:
    transcript_path = os.environ.get("VOICECODE_STT_TRANSCRIPT_FILE")
    webhook = os.environ.get("VOICECODE_STT_WEBHOOK_URL")

    def _on_user_input_transcribed(ev: UserInputTranscribedEvent) -> None:
        if not ev.is_final:
            return
        text = ev.transcript
        logger.info("[voicecode][STT] %s", text)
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


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    vad = silero.VAD.load()
    stt_engine = build_stt()
    stt_adapted = stt.StreamAdapter(stt=stt_engine, vad=vad)

    llm_model = os.environ.get("VOICECODE_OPENAI_MODEL", "gpt-4o-mini")
    api_key = os.environ.get("OPENAI_API_KEY", "sk-local")
    base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8090/v1")

    llm = openai.LLM(
        model=llm_model,
        api_key=api_key,
        base_url=base_url,
    )
    tts = build_tts()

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
    )
    session.on("user_input_transcribed", _make_stt_handler())
    await session.start(agent, room=ctx.room)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, max_retry=16))
