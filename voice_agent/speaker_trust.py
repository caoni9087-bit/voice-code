"""Session trust window for speaker verification (reduce latency after first success)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class SpeakerTrustState:
    """If verification succeeds within ``lock_seconds`` of session start, grant ``trust_seconds`` of skip-verify."""

    session_start: float = field(default_factory=time.monotonic)
    trusted_until: float | None = None

    def is_trusted(self, *, now: float | None = None) -> bool:
        if self.trusted_until is None:
            return False
        t = time.monotonic() if now is None else now
        return t < self.trusted_until

    def record_success_within_lock(
        self,
        *,
        now: float,
        lock_seconds: float,
        trust_seconds: float,
    ) -> None:
        if self.trusted_until is not None:
            return
        if now - self.session_start <= lock_seconds:
            self.trusted_until = now + trust_seconds
