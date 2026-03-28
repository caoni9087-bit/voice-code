"""``build_stt`` backend selection (no mlx import when using faster)."""

from __future__ import annotations

import sys

import pytest

from voice_agent.stt_factory import build_stt


def test_build_stt_explicit_faster(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "faster")
    monkeypatch.setenv("VOICECODE_WHISPER_DEVICE", "cpu")
    st = build_stt()
    assert st.provider == "faster-whisper"


def test_build_stt_defaults_follow_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_WHISPER_BACKEND", raising=False)
    if sys.platform == "darwin":
        try:
            import mlx_audio  # noqa: F401
        except ImportError:
            pytest.skip("mlx-audio not installed (uv sync --extra mlx)")
        st = build_stt()
        assert st.provider == "mlx-audio"
    else:
        st = build_stt()
        assert st.provider == "faster-whisper"


def test_build_stt_faster_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "ctranslate2")
    monkeypatch.setenv("VOICECODE_WHISPER_DEVICE", "cpu")
    st = build_stt()
    assert st.provider == "faster-whisper"


def test_build_stt_unknown_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "not-a-backend")
    with pytest.raises(ValueError, match="Unknown VOICECODE_WHISPER_BACKEND"):
        build_stt()


@pytest.mark.skipif(sys.platform != "darwin", reason="mlx backend only on macOS")
def test_build_stt_mlx_on_apple(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_WHISPER_BACKEND", "mlx")
    try:
        import mlx_audio  # noqa: F401
    except ImportError:
        pytest.skip("mlx-audio not installed (uv sync --extra mlx)")
    st = build_stt()
    assert st.provider == "mlx-audio"
