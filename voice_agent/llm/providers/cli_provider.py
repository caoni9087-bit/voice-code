"""
Cursor ``agent`` CLI — flags aligned with claude-to-im ``cursor-provider.ts`` / ``CursorProvider``.

Messages are supplied by callers (e.g. ``llm_server`` ``POST /v1/chat/completions``), not an IM bot.
If ``CURSOR_API_KEY`` / ``CTI_CURSOR_API_KEY`` is unset, inherited ``CURSOR_API_KEY`` and ``OPENAI_API_KEY``
are stripped from the subprocess env so local ``agent`` session auth applies (same as TypeScript
``buildSubprocessEnv`` + optional key block).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import time
from collections.abc import AsyncIterator
from typing import Any

from voice_agent.llm.events import NormalizedEvent, NormalizedEventType
from voice_agent.llm.mapping import map_cursor_ndjson_line
from voice_agent.llm.providers.base import LLMProvider, StreamChatParams

logger = logging.getLogger("voice_agent.llm.cli")


def _resolve_agent_path() -> str:
    return os.environ.get("VOICECODE_CURSOR_EXECUTABLE", os.environ.get("CTI_CURSOR_EXECUTABLE", "agent"))


def _to_agent_mode(permission_mode: str | None) -> str | None:
    if permission_mode == "plan":
        return "plan"
    if permission_mode == "default":
        return "ask"
    return None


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


class CliCursorProvider(LLMProvider):
    def __init__(self, *, agent_path: str | None = None) -> None:
        self._agent_path = agent_path or _resolve_agent_path()

    async def stream_chat(self, params: StreamChatParams) -> AsyncIterator[NormalizedEvent]:
        prompt = _messages_to_prompt(params.messages)
        args: list[str] = [
            "--print",
            "--output-format",
            "stream-json",
            "--stream-partial-output",
            "--yolo",
            "--trust",
        ]
        if params.working_directory:
            args.extend(["--workspace", params.working_directory])

        model = os.environ.get("CTI_CURSOR_MODEL") or os.environ.get("VOICECODE_CURSOR_MODEL") or params.model
        if model and not str(model).lower().startswith("claude"):
            args.extend(["--model", str(model)])

        if params.resume:
            args.extend(["--resume", params.resume])

        mode = _to_agent_mode(params.permission_mode)
        if mode:
            args.extend(["--mode", mode])

        args.append("--")
        args.append(prompt)

        env = os.environ.copy()
        api_key = os.environ.get("CTI_CURSOR_API_KEY") or os.environ.get("CURSOR_API_KEY")
        if api_key:
            env["CURSOR_API_KEY"] = api_key
        else:
            env.pop("CURSOR_API_KEY", None)
            env.pop("OPENAI_API_KEY", None)

        cwd = params.working_directory or os.getcwd()

        t0 = time.perf_counter()
        # Let operators correlate subprocess logs with HTTP bridge session (new id each llm_server process).
        env["VOICECODE_LLM_BRIDGE_SESSION_ID"] = params.session_id

        proc = await asyncio.create_subprocess_exec(
            self._agent_path,
            *args,
            cwd=cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        logger.info(
            "cli_cursor: spawn pid=%s session_id=%s stream=%s model=%s prompt_len=%d cwd=%s agent=%s",
            proc.pid,
            params.session_id,
            params.stream,
            (os.environ.get("CTI_CURSOR_MODEL") or os.environ.get("VOICECODE_CURSOR_MODEL") or params.model),
            len(prompt),
            cwd,
            self._agent_path,
        )

        abort_event = params.abort_event if isinstance(params.abort_event, asyncio.Event) else None

        async def _abort_watcher() -> None:
            if abort_event is None:
                return
            while proc.returncode is None:
                if abort_event.is_set():
                    logger.info(
                        "cli_cursor: abort_event set, SIGTERM pid=%s session_id=%s (client disconnect?)",
                        proc.pid,
                        params.session_id,
                    )
                    proc.send_signal(signal.SIGTERM)
                    return
                await asyncio.sleep(0.05)

        abort_task = asyncio.create_task(_abort_watcher())

        turn_state: dict[str, str] = {"turn_text": ""}
        stderr_chunks: list[str] = []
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
                for ev in map_cursor_ndjson_line(line, turn_state=turn_state):
                    if ev.type == NormalizedEventType.status and isinstance(ev.data, dict):
                        if ev.data.get("session_id"):
                            session_established = True
                            logger.debug(
                                "cli_cursor: cursor session_id=%s (bridge session_id=%s)",
                                ev.data.get("session_id"),
                                params.session_id,
                            )
                    yield ev
        finally:
            err_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await err_task
            abort_task.cancel()
            # CancelledError is BaseException in 3.11+; must not propagate or non-stream chat returns 500.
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
                "cli_cursor: agent failed before session established code=%s session_id=%s elapsed=%.2fs stderr=%s",
                code,
                params.session_id,
                elapsed,
                err_text[:500] if err_text else "(empty)",
            )
            yield NormalizedEvent(
                NormalizedEventType.error,
                f"agent exited with code {code}" + (f"\n{err_text}" if err_text else ""),
            )
        elif code != 0:
            logger.warning(
                "cli_cursor: agent non-zero exit after session code=%s session_id=%s elapsed=%.2fs stderr=%s",
                code,
                params.session_id,
                elapsed,
                err_text[:500] if err_text else "(empty)",
            )

        logger.info(
            "cli_cursor: done session_id=%s exit=%s elapsed=%.2fs text_preview=%r",
            params.session_id,
            code,
            elapsed,
            (turn_state.get("turn_text", "") or "")[:120],
        )
        yield NormalizedEvent(NormalizedEventType.done, None)
