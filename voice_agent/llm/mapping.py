"""
Map upstream shapes → NormalizedEvent.

Table-driven pieces + explicit branches for Cursor `agent --output-format stream-json` NDJSON.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

from voice_agent.llm.events import NormalizedEvent, NormalizedEventType


def _extract_tool_name(tool_call: dict[str, Any]) -> str:
    if tool_call.get("shellToolCall"):
        return "Bash"
    if tool_call.get("fileEditToolCall"):
        return "Edit"
    if tool_call.get("readToolCall"):
        return "Read"
    if tool_call.get("listToolCall"):
        return "List"
    if tool_call.get("searchToolCall"):
        return "Search"
    if tool_call.get("mcpToolCall"):
        mcp = tool_call["mcpToolCall"]
        if isinstance(mcp, dict):
            server = str(mcp.get("serverName") or "")
            tool = str(mcp.get("toolName") or "")
            return f"mcp__{server}__{tool}"
    keys = [k for k in tool_call.keys() if k != "description"]
    if keys:
        return keys[0].replace("ToolCall", "") or "Unknown"
    return "Unknown"


def _extract_tool_input(tool_call: dict[str, Any]) -> dict[str, Any]:
    if sc := tool_call.get("shellToolCall"):
        if isinstance(sc, dict):
            args = sc.get("args") or {}
            return {"command": args.get("command", "")}
    if fe := tool_call.get("fileEditToolCall"):
        if isinstance(fe, dict):
            args = fe.get("args") or {}
            return {"file": args.get("filePath") or args.get("path") or ""}
    if rd := tool_call.get("readToolCall"):
        if isinstance(rd, dict):
            args = rd.get("args") or {}
            return {"file": args.get("filePath") or args.get("path") or ""}
    if mcp := tool_call.get("mcpToolCall"):
        if isinstance(mcp, dict) and isinstance(mcp.get("arguments"), dict):
            return mcp["arguments"]
    return {}


def _extract_tool_result(tool_call: dict[str, Any]) -> tuple[str, bool]:
    for val in tool_call.values():
        if not val or not isinstance(val, dict):
            continue
        res = val.get("result")
        if not isinstance(res, dict):
            continue
        if res.get("success") and isinstance(res["success"], dict):
            su = res["success"]
            stdout = str(su.get("stdout") or "")
            stderr = str(su.get("stderr") or "")
            content = str(su.get("content") or "")
            exit_code = su.get("exitCode")
            is_error = exit_code is not None and exit_code != 0
            text = content or stdout or stderr or (f"Exit code: {exit_code}" if is_error else "Done")
            return text, is_error
        if res.get("error") and isinstance(res["error"], dict):
            return str(res["error"].get("message") or "Tool error"), True
        if isinstance(res.get("content"), str):
            return res["content"], False
    return "Done", False


def map_cursor_ndjson_line(
    line: str,
    *,
    turn_state: dict[str, str],
) -> Iterator[NormalizedEvent]:
    """
    Map one NDJSON line from Cursor `agent --output-format stream-json`.

    `turn_state` holds `turn_text`: cumulative assistant text for dedup (claude-to-im parity).
    """
    line = line.strip()
    if not line:
        return
    try:
        event: dict[str, Any] = json.loads(line)
    except json.JSONDecodeError:
        return

    et = event.get("type")
    sub = event.get("subtype")

    if et == "system" and sub == "init":
        turn_state["turn_text"] = ""
        yield NormalizedEvent(
            NormalizedEventType.status,
            {
                "session_id": event.get("session_id"),
                "model": event.get("model"),
            },
        )
        return

    if et == "assistant":
        msg = event.get("message")
        if not isinstance(msg, dict):
            return
        content = msg.get("content")
        if not isinstance(content, list):
            return
        acc = turn_state.get("turn_text", "")
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            text = block.get("text")
            if not isinstance(text, str) or not text:
                continue
            if acc and acc == text:
                turn_state["turn_text"] = ""
                acc = ""
                continue
            yield NormalizedEvent(NormalizedEventType.text, text)
            acc += text
            turn_state["turn_text"] = acc
        return

    if et == "tool_call":
        call_id = str(event.get("call_id") or f"tool-{id(event)}")
        tool_call = event.get("tool_call")
        if not isinstance(tool_call, dict):
            tool_call = {}
        if sub == "started":
            yield NormalizedEvent(
                NormalizedEventType.tool_use,
                {"id": call_id, "name": _extract_tool_name(tool_call), "input": _extract_tool_input(tool_call)},
            )
        elif sub == "completed":
            content, is_error = _extract_tool_result(tool_call)
            yield NormalizedEvent(
                NormalizedEventType.tool_result,
                {"tool_use_id": call_id, "content": content, "is_error": is_error},
            )
        return

    if et == "result":
        usage = event.get("usage")
        u_out: dict[str, Any] | None = None
        if isinstance(usage, dict):
            u_out = {
                "input_tokens": usage.get("inputTokens", 0),
                "output_tokens": usage.get("outputTokens", 0),
                "cache_read_input_tokens": usage.get("cacheReadTokens", 0),
            }
        payload: dict[str, Any] = {"usage": u_out}
        if event.get("session_id"):
            payload["session_id"] = event["session_id"]
        yield NormalizedEvent(NormalizedEventType.result, payload)
        if sub == "error" or event.get("is_error"):
            yield NormalizedEvent(
                NormalizedEventType.error,
                str(event.get("result") or "Agent error"),
            )
        return


def map_codex_jsonl_line(
    line: str,
    *,
    thread_state: dict[str, str],
) -> Iterator[NormalizedEvent]:
    """
    Map one JSONL line from ``codex exec --json`` / ``codex exec resume --json``.

    Shapes follow ``@openai/codex-sdk`` ``ThreadEvent`` (see claude-to-im ``codex-provider.ts``).
    ``thread_state`` stores ``thread_id`` after ``thread.started`` for ``turn.completed`` / ``result``.
    """
    line = line.strip()
    if not line:
        return
    try:
        event: dict[str, Any] = json.loads(line)
    except json.JSONDecodeError:
        return

    et = event.get("type")
    if et == "thread.started":
        tid = str(event.get("thread_id") or "")
        if tid:
            thread_state["thread_id"] = tid
            yield NormalizedEvent(NormalizedEventType.status, {"session_id": tid})
        return

    if et == "turn.completed":
        usage = event.get("usage")
        u_out: dict[str, Any] | None = None
        if isinstance(usage, dict):
            u_out = {
                "input_tokens": int(usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
                "cache_read_input_tokens": int(usage.get("cached_input_tokens") or 0),
            }
        payload: dict[str, Any] = {"usage": u_out}
        tid = thread_state.get("thread_id")
        if tid:
            payload["session_id"] = tid
        yield NormalizedEvent(NormalizedEventType.result, payload)
        return

    if et == "turn.failed":
        err = event.get("error")
        msg = "Turn failed"
        if isinstance(err, dict):
            msg = str(err.get("message") or msg)
        elif isinstance(err, str):
            msg = err
        else:
            msg = str(event.get("message") or msg)
        yield NormalizedEvent(NormalizedEventType.error, msg)
        return

    if et == "error":
        msg = str(event.get("message") or "Thread error")
        yield NormalizedEvent(NormalizedEventType.error, msg)
        return

    if et == "item.completed":
        item = event.get("item")
        if not isinstance(item, dict):
            return
        yield from _map_codex_completed_item(item)
        return


def _map_codex_completed_item(item: dict[str, Any]) -> Iterator[NormalizedEvent]:
    item_type = str(item.get("type") or "")

    if item_type == "agent_message":
        text = str(item.get("text") or "")
        if text:
            yield NormalizedEvent(NormalizedEventType.text, text)
        return

    if item_type == "command_execution":
        tool_id = str(item.get("id") or f"tool-{id(item)}")
        command = str(item.get("command") or "")
        output = str(item.get("aggregated_output") or "")
        exit_code = item.get("exit_code")
        is_error = exit_code is not None and exit_code != 0
        yield NormalizedEvent(
            NormalizedEventType.tool_use,
            {"id": tool_id, "name": "Bash", "input": {"command": command}},
        )
        result_content = output or (f"Exit code: {exit_code}" if is_error else "Done")
        yield NormalizedEvent(
            NormalizedEventType.tool_result,
            {"tool_use_id": tool_id, "content": result_content, "is_error": is_error},
        )
        return

    if item_type == "file_change":
        tool_id = str(item.get("id") or f"tool-{id(item)}")
        changes = item.get("changes")
        rows: list[dict[str, Any]] = []
        if isinstance(changes, list):
            for c in changes:
                if isinstance(c, dict):
                    rows.append({"path": str(c.get("path") or ""), "kind": str(c.get("kind") or "")})
        summary = "\n".join(f"{c.get('kind')}: {c.get('path')}" for c in rows) if rows else ""
        yield NormalizedEvent(
            NormalizedEventType.tool_use,
            {"id": tool_id, "name": "Edit", "input": {"files": rows}},
        )
        yield NormalizedEvent(
            NormalizedEventType.tool_result,
            {"tool_use_id": tool_id, "content": summary or "File changes applied", "is_error": False},
        )
        return

    if item_type == "mcp_tool_call":
        tool_id = str(item.get("id") or f"tool-{id(item)}")
        server = str(item.get("server") or "")
        tool = str(item.get("tool") or "")
        args = item.get("arguments")
        err = item.get("error")
        result = item.get("result")
        result_text: str | None = None
        if isinstance(result, dict):
            rc = result.get("content")
            if isinstance(rc, str):
                result_text = rc
            elif rc is not None:
                result_text = json.dumps(rc, ensure_ascii=False)
            if result_text is None and result.get("structured_content") is not None:
                result_text = json.dumps(result["structured_content"], ensure_ascii=False)
        name = f"mcp__{server}__{tool}"
        tool_input: Any
        if isinstance(args, dict):
            tool_input = args
        else:
            tool_input = {"args": args}
        yield NormalizedEvent(
            NormalizedEventType.tool_use,
            {"id": tool_id, "name": name, "input": tool_input},
        )
        if isinstance(err, dict) and err.get("message"):
            yield NormalizedEvent(
                NormalizedEventType.tool_result,
                {"tool_use_id": tool_id, "content": str(err.get("message")), "is_error": True},
            )
        else:
            yield NormalizedEvent(
                NormalizedEventType.tool_result,
                {"tool_use_id": tool_id, "content": result_text or "Done", "is_error": False},
            )
        return

    if item_type == "reasoning":
        text = str(item.get("text") or "")
        if text:
            yield NormalizedEvent(NormalizedEventType.status, {"reasoning": text})
        return


def map_openai_chat_chunk(obj: dict[str, Any]) -> Iterator[NormalizedEvent]:
    """Map one OpenAI-compatible streaming JSON object."""
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return
    ch0 = choices[0]
    if not isinstance(ch0, dict):
        return
    delta = ch0.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        if isinstance(content, str) and content:
            yield NormalizedEvent(NormalizedEventType.text, content)
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if isinstance(fn, dict):
                    name = fn.get("name") or "tool"
                    args = fn.get("arguments") or ""
                    tid = str(tc.get("id") or f"tool-{id(tc)}")
                    yield NormalizedEvent(
                        NormalizedEventType.tool_use,
                        {"id": tid, "name": name, "input": {"raw": args}},
                    )
    finish = ch0.get("finish_reason")
    if finish:
        yield NormalizedEvent(NormalizedEventType.result, {"finish_reason": finish})
