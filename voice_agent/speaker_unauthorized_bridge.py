"""Wires LiveKit :class:`AgentSession` + room for speaker-rejection TTS and DataChannel notice."""

from __future__ import annotations

import json
import logging

from livekit import rtc
from livekit.agents import AgentSession

logger = logging.getLogger("voice_agent.speaker_unauthorized_bridge")


class UnauthorizedBridge:
    """Set ``session`` and ``room`` before or after ``AgentSession.start``; callback runs only once STT gate rejects."""

    def __init__(self, *, message: str, topic: str = "auth_status") -> None:
        self.session: AgentSession | None = None
        self.room: rtc.Room | None = None
        self.message = message
        self.topic = topic

    async def __call__(self) -> None:
        sess = self.session
        room = self.room
        if sess is None:
            logger.warning("unauthorized: AgentSession not wired")
            return
        try:
            await sess.interrupt()
        except RuntimeError as e:
            logger.debug("interrupt: %s", e)
        sess.say(
            self.message,
            allow_interruptions=True,
            add_to_chat_ctx=False,
        )
        if room is not None:
            try:
                await room.local_participant.publish_data(
                    json.dumps({"code": 403, "reason": "unauthorized_voice"}),
                    topic=self.topic,
                )
            except Exception as e:
                logger.warning("publish_data auth_status failed: %s", e)
