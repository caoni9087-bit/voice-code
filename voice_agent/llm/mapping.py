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
