"""Tests for Codex child env: ``CTI_CODEX_USE_LOGIN=1``, proxy chain (``CTI_PROXY`` / default 1087)."""

from __future__ import annotations

import pytest

from voice_agent.llm.providers.codex_provider import (
    DEFAULT_CODEX_PROXY,
    build_codex_child_env,
    require_codex_login_env,
    resolve_codex_proxy,
)


def test_resolve_codex_proxy_voicecode_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICECODE_CODEX_PROXY", "http://proxy.example:8080")
    monkeypatch.setenv("CTI_PROXY", "http://127.0.0.1:1087")
    assert resolve_codex_proxy() == "http://proxy.example:8080"


def test_resolve_codex_proxy_cti_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_CODEX_PROXY", raising=False)
    monkeypatch.setenv("CTI_PROXY", "http://127.0.0.1:1087")
    assert resolve_codex_proxy() == "http://127.0.0.1:1087"


def test_resolve_codex_proxy_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICECODE_CODEX_PROXY", raising=False)
    monkeypatch.delenv("CTI_PROXY", raising=False)
    assert resolve_codex_proxy() == DEFAULT_CODEX_PROXY


def test_require_codex_login_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CTI_CODEX_USE_LOGIN", raising=False)
    monkeypatch.delenv("VOICECODE_CODEX_USE_LOGIN", raising=False)
    with pytest.raises(RuntimeError, match="CTI_CODEX_USE_LOGIN"):
        require_codex_login_env()


def test_build_codex_child_env_same_as_dotenv_example(monkeypatch: pytest.MonkeyPatch) -> None:
    """Match recommended .env: ``CTI_PROXY=http://127.0.0.1:1087`` + ``CTI_CODEX_USE_LOGIN=1``."""
    monkeypatch.setenv("CTI_PROXY", "http://127.0.0.1:1087")
    monkeypatch.setenv("CTI_CODEX_USE_LOGIN", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "should-be-cleared")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8099/v1")
    env = build_codex_child_env()
    assert env.get("HTTP_PROXY") == "http://127.0.0.1:1087"
    assert env.get("HTTPS_PROXY") == "http://127.0.0.1:1087"
    assert env.get("ALL_PROXY") == "http://127.0.0.1:1087"
    assert "OPENAI_API_KEY" not in env
    assert "OPENAI_BASE_URL" not in env


def test_build_codex_child_env_sets_openai_base_when_cti_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CTI_CODEX_USE_LOGIN", "1")
    monkeypatch.setenv("CTI_PROXY", "http://127.0.0.1:1087")
    monkeypatch.setenv("CTI_CODEX_BASE_URL", "https://api.openai.com/v1")
    env = build_codex_child_env()
    assert env.get("OPENAI_BASE_URL") == "https://api.openai.com/v1"


def test_build_codex_child_env_accepts_voicode_use_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CTI_CODEX_USE_LOGIN", raising=False)
    monkeypatch.setenv("VOICECODE_CODEX_USE_LOGIN", "true")
    monkeypatch.setenv("CTI_PROXY", "http://127.0.0.1:1087")
    env = build_codex_child_env()
    assert env["HTTP_PROXY"] == "http://127.0.0.1:1087"
    assert "OPENAI_API_KEY" not in env
