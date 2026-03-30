"""
OpenAI **Codex** CLI — ``codex exec --json`` aligned with claude-to-im ``codex-provider.ts`` (``@openai/codex-sdk`` event shapes).

Messages come from callers (e.g. ``llm_server`` ``POST /v1/chat/completions``). Requires a global ``codex`` binary
(``npm install -g @openai/codex``).

**Auth (enforced):** ``CTI_CODEX_USE_LOGIN=1`` — child env clears ``OPENAI_API_KEY``; use ``codex auth login``.

**Proxy:** ``VOICECODE_CODEX_PROXY`` or ``CTI_PROXY``, default ``http://127.0.0.1:1087``, applied to all
``HTTP_PROXY`` / ``HTTPS_PROXY`` / ``ALL_PROXY`` (and lowercase) for the subprocess.

Optional API base: ``CTI_CODEX_BASE_URL`` → sets ``OPENAI_BASE_URL`` on the child. If unset, ``OPENAI_BASE_URL`` is
removed so the child does not inherit the voice worker's ``http://127.0.0.1:8099/v1`` bridge URL.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shlex
import signal
import time
from collections.abc import AsyncIterator
from typing import Any

from voice_agent.llm.events import NormalizedEvent, NormalizedEventType
from voice_agent.llm.mapping import map_codex_jsonl_line
from voice_agent.llm.providers.base import LLMProvider, StreamChatParams

logger = logging.getLogger("voice_agent.llm.codex")

# Subprocess HTTP(S) proxy when ``VOICECODE_LLM_BACKEND=codex`` (claude-to-im ``CTI_PROXY`` parity).
DEFAULT_CODEX_PROXY = "http://127.0.0.1:1087"


def _resolve_codex_path() -> str:
    return os.environ.get("VOICECODE_CODEX_EXECUTABLE") or os.environ.get("CTI_CODEX_EXECUTABLE") or "codex"


def _messages_to_prompt(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in content
            )
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def _use_bypass_sandbox() -> bool:
    return os.environ.get("VOICECODE_CODEX_USE_BYPASS", "1").strip().lower() not in ("0", "false", "no")


def _codex_use_login_enabled() -> bool:
    v = (os.environ.get("CTI_CODEX_USE_LOGIN") or os.environ.get("VOICECODE_CODEX_USE_LOGIN") or "").strip().lower()
    return v in ("1", "true", "yes")


def require_codex_login_env() -> None:
    """Codex backend requires login mode so the child uses ``codex auth login`` (see claude-to-im)."""
    if not _codex_use_login_enabled():
        raise RuntimeError(
            "Codex backend requires CTI_CODEX_USE_LOGIN=1 (or VOICECODE_CODEX_USE_LOGIN=1). "
            "Run `codex auth login`, set CTI_PROXY (e.g. http://127.0.0.1:1087) in .env, and restart llm_server."
        )


def resolve_codex_proxy() -> str:
    """``VOICECODE_CODEX_PROXY`` → ``CTI_PROXY`` → :data:`DEFAULT_CODEX_PROXY`."""
    for k in ("VOICECODE_CODEX_PROXY", "CTI_PROXY"):
        raw = (os.environ.get(k) or "").strip()
        if raw:
            return raw
    return DEFAULT_CODEX_PROXY


_CODEX_PARENT_ENV_KEYS: tuple[str, ...] = (
    "CTI_PROXY",
    "VOICECODE_CODEX_PROXY",
    "CTI_CODEX_USE_LOGIN",
    "VOICECODE_CODEX_USE_LOGIN",
    "CTI_CODEX_BASE_URL",
    "VOICECODE_CODEX_BASE_URL",
    "CTI_CODEX_PASS_MODEL",
    "VOICECODE_CODEX_PASS_MODEL",
    "CTI_CODEX_MODEL",
    "VOICECODE_CODEX_MODEL",
    "VOICECODE_CODEX_USE_BYPASS",
    "VOICECODE_CODEX_EXECUTABLE",
    "CTI_CODEX_EXECUTABLE",
)


def log_codex_parent_env() -> None:
    """Log process env vars that influence Codex (llm_server / shell before subprocess)."""
    seen: set[str] = set()
    parts: list[str] = []
    for k in _CODEX_PARENT_ENV_KEYS:
        if k in seen:
            continue
        seen.add(k)
        if k not in os.environ:
            continue
        v = os.environ[k]
        if any(x in k for x in ("KEY", "SECRET", "TOKEN", "PASSWORD")):
            parts.append(f"{k}=(set,len={len(v)})")
        else:
            parts.append(f"{k}={v!r}")
    logger.info(
        "codex: parent process env (relevant): %s",
        " | ".join(parts) if parts else "(no matching keys in os.environ)",
    )


def log_codex_child_env_effective(env: dict[str, str]) -> None:
    """Log effective env passed to ``codex exec`` (proxy, API base, bridge id; keys masked)."""
    proxy = resolve_codex_proxy()
    logger.info("codex: effective proxy chain → subprocess HTTP(S)_PROXY=%r (VOICECODE_CODEX_PROXY / CTI_PROXY / default)", proxy)
    keys_order = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "VOICECODE_LLM_BRIDGE_SESSION_ID",
    ]
    parts: list[str] = []
    for k in keys_order:
        if k not in env:
            continue
        if k in ("OPENAI_API_KEY", "CODEX_API_KEY"):
            v = env.get(k)
            parts.append(f"{k}={'(unset)' if not v else '(set, hidden)'}")
        else:
            parts.append(f"{k}={env[k]!r}")
    logger.info("codex: subprocess env (effective overrides): %s", " | ".join(parts))


def build_codex_child_env() -> dict[str, str]:
    """
    Environment for the ``codex exec`` subprocess: login-only auth, optional base URL, and HTTP(S) proxy.

    Always sets proxy vars on the child so the CLI uses the same proxy as llm_server (see .env ``CTI_PROXY``).
    """
    require_codex_login_env()  # must be set before spawning codex

    log_codex_parent_env()
    env = os.environ.copy()
    logger.info("codex: CTI_CODEX_USE_LOGIN / VOICECODE_CODEX_USE_LOGIN — using CLI login token (OPENAI_API_KEY cleared)")
    env.pop("OPENAI_API_KEY", None)

    base = (os.environ.get("CTI_CODEX_BASE_URL") or os.environ.get("VOICECODE_CODEX_BASE_URL") or "").strip()
    if base:
        env["OPENAI_BASE_URL"] = base
    else:
        # Worker / shell often sets OPENAI_BASE_URL to the local llm_server bridge (8099); Codex CLI must not inherit that.
        env.pop("OPENAI_BASE_URL", None)

    proxy = resolve_codex_proxy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env[k] = proxy

    log_codex_child_env_effective(env)
    return env




def _pass_model_flag() -> bool:
    v = os.environ.get("CTI_CODEX_PASS_MODEL") or os.environ.get("VOICECODE_CODEX_PASS_MODEL") or ""
    return str(v).strip().lower() in ("1", "true", "yes")


def _resolve_model(params: StreamChatParams) -> str | None:
    if not _pass_model_flag():
        return None
    m = (
        (os.environ.get("VOICECODE_CODEX_MODEL") or "").strip()
        or (os.environ.get("CTI_CODEX_MODEL") or "").strip()
        or (params.model or "")
    )
    return m or None


class CodexCliProvider(LLMProvider):
    """Subprocess ``codex exec --json`` / ``codex exec resume --json`` → normalized events."""

    def __init__(self, *, codex_path: str | None = None) -> None:
        self._codex_path = codex_path or _resolve_codex_path()

    async def stream_chat(self, params: StreamChatParams) -> AsyncIterator[NormalizedEvent]:
        prompt = _messages_to_prompt(params.messages)
        cwd = params.working_directory or os.getcwd()
        model = _resolve_model(params)

        args: list[str] = [self._codex_path, "exec", "--json", "--skip-git-repo-check"]
        if _use_bypass_sandbox():
            args.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            args.append("--full-auto")
        args.extend(["-C", cwd])

        use_stdin = False
        if params.resume:
            args.append("resume")
            if model:
                args.extend(["-m", str(model)])
            args.append(str(params.resume))
            args.append(prompt)
        else:
            if model:
                args.extend(["-m", str(model)])
            if len(prompt.encode("utf-8")) > 120_000:
                args.append("-")
                use_stdin = True
            else:
                args.append(prompt if prompt else "-")
                if not prompt:
                    use_stdin = True

        env = build_codex_child_env()
        env["VOICECODE_LLM_BRIDGE_SESSION_ID"] = params.session_id
        logger.info("codex: appended VOICECODE_LLM_BRIDGE_SESSION_ID=%r for subprocess", params.session_id)

        # Log argv without embedding the full prompt (last arg may be huge).
        argv_for_log: list[str] = []
        for i, a in enumerate(args):
            if i == len(args) - 1 and not use_stdin and len(a) > 120:
                argv_for_log.append(f"<prompt {len(prompt)} chars>")
            else:
                argv_for_log.append(a)
        logger.info(
            "codex: subprocess %s",
            " ".join(shlex.quote(x) for x in argv_for_log),
        )
        logger.debug("codex: prompt preview (first 500 chars): %s", prompt[:500].replace("\n", "\\n"))

        t0 = time.perf_counter()

        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE if use_stdin else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        logger.info(
            "codex: spawn pid=%s session_id=%s resume=%s model=%s prompt_len=%d cwd=%s codex=%s stdin=%s",
            proc.pid,
            params.session_id,
            bool(params.resume),
            model,
            len(prompt),
            cwd,
            self._codex_path,
            use_stdin,
        )

        if use_stdin and proc.stdin:
            proc.stdin.write(prompt.encode())
            await proc.stdin.drain()
            proc.stdin.close()

        abort_event = params.abort_event if isinstance(params.abort_event, asyncio.Event) else None

        async def _abort_watcher() -> None:
            if abort_event is None:
                return
            while proc.returncode is None:
                if abort_event.is_set():
                    logger.info(
                        "codex: abort_event set, SIGTERM pid=%s session_id=%s",
                        proc.pid,
                        params.session_id,
                    )
                    proc.send_signal(signal.SIGTERM)
                    return
                await asyncio.sleep(0.05)

        abort_task = asyncio.create_task(_abort_watcher())

        stderr_chunks: list[str] = []
        thread_state: dict[str, str] = {}
        session_established = False

        async def _read_stderr() -> None:
            if proc.stderr:
                while True:
                    chunk = await proc.stderr.read(4096)
                    if not chunk:
                        break
                    stderr_chunks.append(chunk.decode(errors="replace"))

        err_task = asyncio.create_task(_read_stderr())

        try:
            assert proc.stdout is not None
            while True:
                line_b = await proc.stdout.readline()
                if not line_b:
                    break
                line = line_b.decode(errors="replace")
                ls = line.strip()
                if ls:
                    logger.debug("codex: stdout jsonl: %s", ls[:1200])
                for ev in map_codex_jsonl_line(line, thread_state=thread_state):
                    if ev.type == NormalizedEventType.status and isinstance(ev.data, dict):
                        if ev.data.get("session_id"):
                            session_established = True
                            logger.info(
                                "codex: thread/session from codex session_id=%s bridge_session=%s",
                                ev.data.get("session_id"),
                                params.session_id,
                            )
                    elif ev.type == NormalizedEventType.text and isinstance(ev.data, str):
                        logger.debug(
                            "codex: assistant text chunk len=%d preview=%r",
                            len(ev.data),
                            ev.data[:160],
                        )
                    elif ev.type == NormalizedEventType.result:
                        logger.info("codex: turn result event data=%s", ev.data)
                    elif ev.type == NormalizedEventType.error:
                        logger.warning("codex: error event data=%s", ev.data)
                    yield ev
        finally:
            err_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await err_task
            abort_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await abort_task
            if proc.returncode is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except TimeoutError:
                    proc.kill()

        elapsed = time.perf_counter() - t0
        code = proc.returncode or 0
        err_text = "".join(stderr_chunks)[:2000]
        if code != 0 and not session_established:
            logger.error(
                "codex: process failed before session/thread events code=%s session_id=%s elapsed=%.2fs stderr=%s",
                code,
                params.session_id,
                elapsed,
                err_text[:500] if err_text else "(empty)",
            )
            yield NormalizedEvent(
                NormalizedEventType.error,
                f"codex exited with code {code}" + (f"\n{err_text}" if err_text else ""),
            )
        elif code != 0:
            logger.warning(
                "codex: non-zero exit after stream code=%s session_id=%s elapsed=%.2fs stderr=%s",
                code,
                params.session_id,
                elapsed,
                err_text[:500] if err_text else "(empty)",
            )

        logger.info("codex: done session_id=%s exit=%s elapsed=%.2fs", params.session_id, code, elapsed)
        yield NormalizedEvent(NormalizedEventType.done, None)
