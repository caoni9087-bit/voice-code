"""
Microsoft Edge online TTS via `edge-tts` (same service as Edge browser read-aloud).

Env:
  VOICECODE_EDGE_VOICE — e.g. zh-CN-XiaoxiaoNeural, zh-CN-YunxiNeural
  VOICECODE_EDGE_RATE — e.g. +0%, +10%, -10%
"""

from __future__ import annotations

import logging
import os

import edge_tts

from livekit.agents import tts
from livekit.agents._exceptions import APIError
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.utils import shortuuid

from voice_agent.tts_input_log import log_tts_input

logger = logging.getLogger("voice_agent.tts.edge")

DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"


class EdgeTTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: str | None = None,
        rate: str | None = None,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False, aligned_transcript=False),
            sample_rate=24000,
            num_channels=1,
        )
        self._voice = voice or os.environ.get("VOICECODE_EDGE_VOICE", DEFAULT_VOICE)
        self._rate = rate or os.environ.get("VOICECODE_EDGE_RATE", "+0%")

    @property
    def model(self) -> str:
        return f"edge-tts:{self._voice}"

    @property
    def provider(self) -> str:
        return "microsoft-edge-tts"

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return _EdgeChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class _EdgeChunkedStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        tts_self: EdgeTTS = self._tts  # type: ignore[assignment]
        text = self.input_text.strip()
        log_tts_input(backend="edge-tts", text=text)
        if not text:
            output_emitter.initialize(
                request_id=shortuuid(),
                sample_rate=tts_self.sample_rate,
                num_channels=tts_self.num_channels,
                mime_type="audio/pcm",
                stream=False,
            )
            # one 10ms silent frame (int16) so metrics/decode succeed
            samples = tts_self.sample_rate // 100
            output_emitter.push(b"\x00\x00" * samples * tts_self.num_channels)
            output_emitter.flush()
            return

        output_emitter.initialize(
            request_id=shortuuid(),
            sample_rate=tts_self.sample_rate,
            num_channels=tts_self.num_channels,
            mime_type="audio/mpeg",
            stream=False,
        )
        comm = edge_tts.Communicate(text, tts_self._voice, rate=tts_self._rate)
        try:
            async for chunk in comm.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    output_emitter.push(chunk["data"])
        except Exception as e:
            logger.exception("edge-tts stream failed")
            raise APIError(f"edge-tts failed: {e}") from e

        output_emitter.flush()

    async def aclose(self) -> None:
        await super().aclose()
