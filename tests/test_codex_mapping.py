"""Unit tests for ``map_codex_jsonl_line`` (Codex CLI ``--json`` JSONL)."""

from __future__ import annotations

import json

from voice_agent.llm.events import NormalizedEventType
from voice_agent.llm.mapping import map_codex_jsonl_line


def _collect(line: str, state: dict[str, str]) -> list[tuple[str, object]]:
    return [(e.type.value, e.data) for e in map_codex_jsonl_line(line, thread_state=state)]


def test_thread_started_sets_state_and_status() -> None:
    st: dict[str, str] = {}
    out = _collect(
        json.dumps({"type": "thread.started", "thread_id": "tid-1"}),
        st,
    )
    assert st.get("thread_id") == "tid-1"
    assert out == [("status", {"session_id": "tid-1"})]


def test_turn_completed_emits_result_with_usage_and_session() -> None:
    st = {"thread_id": "tid-1"}
    out = _collect(
        json.dumps(
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "cached_input_tokens": 5,
                },
            }
        ),
        st,
    )
    assert len(out) == 1
    assert out[0][0] == "result"
    payload = out[0][1]
    assert isinstance(payload, dict)
    assert payload.get("session_id") == "tid-1"
    u = payload.get("usage")
    assert u == {
        "input_tokens": 10,
        "output_tokens": 20,
        "cache_read_input_tokens": 5,
    }


def test_item_completed_agent_message() -> None:
    st: dict[str, str] = {}
    out = _collect(
        json.dumps(
            {
                "type": "item.completed",
                "item": {"id": "m1", "type": "agent_message", "text": "Hello"},
            }
        ),
        st,
    )
    assert out == [("text", "Hello")]


def test_turn_failed_error_message() -> None:
    st: dict[str, str] = {}
    out = _collect(
        json.dumps({"type": "turn.failed", "error": {"message": "boom"}}),
        st,
    )
    assert out == [("error", "boom")]


def test_top_level_error_event() -> None:
    st: dict[str, str] = {}
    out = _collect(json.dumps({"type": "error", "message": "fatal"}), st)
    assert out == [("error", "fatal")]


def test_invalid_json_yields_nothing() -> None:
    st: dict[str, str] = {}
    assert _collect("not-json", st) == []
