"""Unit tests for session trust window (no model load)."""

from __future__ import annotations

from voice_agent.speaker_trust import SpeakerTrustState


def test_trust_after_success_within_lock() -> None:
    s = SpeakerTrustState()
    t0 = s.session_start
    assert s.is_trusted(now=t0 + 0.5) is False
    s.record_success_within_lock(now=t0 + 1.0, lock_seconds=2.0, trust_seconds=60.0)
    assert s.is_trusted(now=t0 + 30.0) is True
    assert s.is_trusted(now=t0 + 61.0) is False


def test_no_trust_if_success_after_lock() -> None:
    s = SpeakerTrustState()
    t0 = s.session_start
    s.record_success_within_lock(now=t0 + 3.0, lock_seconds=2.0, trust_seconds=60.0)
    assert s.trusted_until is None
    assert s.is_trusted(now=t0 + 10.0) is False


def test_trust_only_set_once() -> None:
    s = SpeakerTrustState()
    t0 = s.session_start
    s.record_success_within_lock(now=t0 + 0.5, lock_seconds=2.0, trust_seconds=10.0)
    first_until = s.trusted_until
    s.record_success_within_lock(now=t0 + 1.0, lock_seconds=2.0, trust_seconds=999.0)
    assert s.trusted_until == first_until
