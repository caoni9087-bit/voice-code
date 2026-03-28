"""``livekit_ws_url_for_clients`` LAN / explicit URL resolution."""

from __future__ import annotations

import pytest

from voice_agent.lan_config import livekit_ws_url_for_clients


def test_explicit_livekit_ws_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_LIVEKIT_WS_URL", "ws://10.0.0.2:7880")
    monkeypatch.delenv("LIVEKIT_CLIENT_URL", raising=False)
    monkeypatch.delenv("VOICECODE_PUBLIC_HOST", raising=False)
    monkeypatch.setenv("LIVEKIT_URL", "ws://127.0.0.1:7880")
    assert livekit_ws_url_for_clients() == "ws://10.0.0.2:7880"


def test_public_host_rewrites_netloc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_LIVEKIT_WS_URL", raising=False)
    monkeypatch.delenv("LIVEKIT_CLIENT_URL", raising=False)
    monkeypatch.setenv("LIVEKIT_URL", "ws://127.0.0.1:7880")
    monkeypatch.setenv("VOICECODE_PUBLIC_HOST", "192.168.1.100")
    assert livekit_ws_url_for_clients() == "ws://192.168.1.100:7880"


def test_fallback_to_livekit_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_LIVEKIT_WS_URL", raising=False)
    monkeypatch.delenv("LIVEKIT_CLIENT_URL", raising=False)
    monkeypatch.delenv("VOICECODE_PUBLIC_HOST", raising=False)
    monkeypatch.setenv("LIVEKIT_URL", "ws://127.0.0.1:7880")
    assert livekit_ws_url_for_clients() == "ws://127.0.0.1:7880"
