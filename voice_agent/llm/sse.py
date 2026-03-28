"""SSE helpers aligned with claude-to-im `sseEvent` (type + JSON data)."""

from __future__ import annotations

import json
from typing import Any


def sse_event(event_type: str, data: Any) -> str:
    """Match bridge format: outer JSON has string `data` (stringified inner object)."""
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f'data: {json.dumps({"type": event_type, "data": payload}, ensure_ascii=False)}\n'


def parse_sse_data_line(line: str) -> tuple[str, Any] | None:
    """Parse one `data: ...` line; returns (type, parsed_data) or None."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    raw = line[5:].strip()
    if raw == "[DONE]":
        return ("done", None)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    t = obj.get("type")
    if not isinstance(t, str):
        return None
    d = obj.get("data")
    if isinstance(d, str):
        try:
            d = json.loads(d)
        except (json.JSONDecodeError, TypeError):
            pass
    return (t, d)
