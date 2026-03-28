"""Unit tests for Cursor NDJSON → normalized events (no real agent)."""

from __future__ import annotations

import json

from voice_agent.llm.mapping import map_cursor_ndjson_line, map_openai_chat_chunk


def test_system_init_status() -> None:
    ts: dict[str, str] = {}
    line = json.dumps(
        {"type": "system", "subtype": "init", "session_id": "abc", "model": "gpt-5"}
    )
    events = list(map_cursor_ndjson_line(line, turn_state=ts))
    assert len(events) == 1
    assert events[0].type.value == "status"
    assert events[0].data["session_id"] == "abc"


def test_assistant_text_dedup() -> None:
    ts: dict[str, str] = {}
    lines = [
        {"type": "system", "subtype": "init", "session_id": "abc"},
        {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
        },
        {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
        },
    ]
    out: list = []
    for row in lines:
        out.extend(map_cursor_ndjson_line(json.dumps(row), turn_state=ts))
    texts = [e for e in out if e.type.value == "text"]
    assert len(texts) == 1
    assert texts[0].data == "Hi"


def test_openai_delta_chunk() -> None:
    obj = {
        "choices": [
            {"index": 0, "delta": {"content": "x"}, "finish_reason": None},
        ]
    }
    evs = list(map_openai_chat_chunk(obj))
    assert evs[0].type.value == "text"
    assert evs[0].data == "x"
