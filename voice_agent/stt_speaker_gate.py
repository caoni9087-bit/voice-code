"""
STT stream adapter: Silero VAD segments → optional ECAPA speaker gate → inner STT ``recognize``.

If verification fails, no ``FINAL_TRANSCRIPT`` is emitted (LLM is not triggered); caller must
play TTS / publish data via ``on_unauthorized``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from livekit.agents import stt, utils
from livekit.agents.stt import STT, RecognizeStream, SpeechEvent, SpeechEventType, STTCapabilities
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, NotGivenOr
from livekit.agents.vad import VAD, VADEventType

from voice_agent.speaker_trust import SpeakerTrustState
from voice_agent.speaker_verifier import SpeakerVerifier
from voice_agent.stt_audio import frames_to_mono_float32

logger = logging.getLogger("voice_agent.stt_speaker_gate")

DEFAULT_STREAM_ADAPTER_API_CONNECT_OPTIONS = APIConnectOptions(
    max_retry=0, timeout=DEFAULT_API_CONNECT_OPTIONS.timeout
)

OnUnauthorized = Callable[[], Awaitable[None]]


class SpeakerGatedStreamAdapter(STT):
    """Like :class:`livekit.agents.stt.StreamAdapter`, with optional speaker verification before ``recognize``."""

    def __init__(
        self,
        *,
        stt: STT,
        vad: VAD,
        verifier: SpeakerVerifier,
        trust_state: SpeakerTrustState,
        on_unauthorized: OnUnauthorized,
        threshold: float,
        trust_lock_seconds: float,
        trust_seconds: float,
    ) -> None:
        super().__init__(
            capabilities=STTCapabilities(
                streaming=True,
                interim_results=False,
                diarization=False,
            )
        )
        self._vad = vad
        self._stt = stt
        self._verifier = verifier
        self._trust_state = trust_state
        self._on_unauthorized = on_unauthorized
        self._threshold = threshold
        self._trust_lock_seconds = trust_lock_seconds
        self._trust_seconds = trust_seconds

        self._stt.on("metrics_collected", self._on_metrics_collected)

    @property
    def wrapped_stt(self) -> STT:
        return self._stt

    @property
    def model(self) -> str:
        return self._stt.model

    @property
    def provider(self) -> str:
        return self._stt.provider

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechEvent:
        return await self._stt.recognize(
            buffer=buffer, language=language, conn_options=conn_options
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> RecognizeStream:
        return _SpeakerGatedStreamAdapterWrapper(
            self,
            vad=self._vad,
            wrapped_stt=self._stt,
            verifier=self._verifier,
            trust_state=self._trust_state,
            on_unauthorized=self._on_unauthorized,
            threshold=self._threshold,
            trust_lock_seconds=self._trust_lock_seconds,
            trust_seconds=self._trust_seconds,
            language=language,
            conn_options=conn_options,
        )

    def _on_metrics_collected(self, *args: Any, **kwargs: Any) -> None:
        self.emit("metrics_collected", *args, **kwargs)

    async def aclose(self) -> None:
        self._stt.off("metrics_collected", self._on_metrics_collected)


class _SpeakerGatedStreamAdapterWrapper(RecognizeStream):
    def __init__(
        self,
        stt: STT,
        *,
        vad: VAD,
        wrapped_stt: STT,
        verifier: SpeakerVerifier,
        trust_state: SpeakerTrustState,
        on_unauthorized: OnUnauthorized,
        threshold: float,
        trust_lock_seconds: float,
        trust_seconds: float,
        language: NotGivenOr[str],
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(stt=stt, conn_options=DEFAULT_STREAM_ADAPTER_API_CONNECT_OPTIONS)
        self._vad = vad
        self._wrapped_stt = wrapped_stt
        self._wrapped_stt_conn_options = conn_options
        self._language = language
        self._verifier = verifier
        self._trust_state = trust_state
        self._on_unauthorized = on_unauthorized
        self._threshold = threshold
        self._trust_lock_seconds = trust_lock_seconds
        self._trust_seconds = trust_seconds

    async def _metrics_monitor_task(self, event_aiter: Any) -> None:
        async for _ in event_aiter:
            pass

    async def _run(self) -> None:
        vad_stream = self._vad.stream()

        async def _forward_input() -> None:
            async for input in self._input_ch:
                if isinstance(input, self._FlushSentinel):
                    vad_stream.flush()
                    continue
                vad_stream.push_frame(input)

            vad_stream.end_input()

        async def _recognize() -> None:
            async for event in vad_stream:
                if event.type == VADEventType.START_OF_SPEECH:
                    self._event_ch.send_nowait(SpeechEvent(SpeechEventType.START_OF_SPEECH))
                elif event.type == VADEventType.END_OF_SPEECH:
                    self._event_ch.send_nowait(
                        SpeechEvent(
                            type=SpeechEventType.END_OF_SPEECH,
                        )
                    )

                    merged_frames = utils.merge_frames(event.frames)
                    now = time.monotonic()
                    if self._trust_state.is_trusted(now=now):
                        t_event = await self._wrapped_stt.recognize(
                            buffer=merged_frames,
                            language=self._language,
                            conn_options=self._wrapped_stt_conn_options,
                        )
                        self._emit_final_if_non_empty(t_event)
                        continue

                    audio_f32 = frames_to_mono_float32(merged_frames, target_sr=16000)
                    score = await asyncio.to_thread(self._verifier.verify_mono_16k, audio_f32)
                    logger.info("[voicecode][speaker] similarity=%.4f threshold=%.4f", score, self._threshold)

                    if score >= self._threshold:
                        self._trust_state.record_success_within_lock(
                            now=now,
                            lock_seconds=self._trust_lock_seconds,
                            trust_seconds=self._trust_seconds,
                        )
                        t_event = await self._wrapped_stt.recognize(
                            buffer=merged_frames,
                            language=self._language,
                            conn_options=self._wrapped_stt_conn_options,
                        )
                        self._emit_final_if_non_empty(t_event)
                    else:
                        logger.warning(
                            "[voicecode][speaker] rejected (score=%.4f); skipping STT/LLM",
                            score,
                        )
                        try:
                            await self._on_unauthorized()
                        except Exception as e:
                            logger.exception("on_unauthorized failed: %s", e)

        tasks = [
            asyncio.create_task(_forward_input(), name="forward_input"),
            asyncio.create_task(_recognize(), name="recognize"),
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            await utils.aio.cancel_and_wait(*tasks)
            await vad_stream.aclose()

    def _emit_final_if_non_empty(self, t_event: SpeechEvent) -> None:
        if len(t_event.alternatives) == 0:
            return
        if not t_event.alternatives[0].text:
            return
        self._event_ch.send_nowait(
            SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[t_event.alternatives[0]],
            )
        )
