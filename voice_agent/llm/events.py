from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NormalizedEventType(str, Enum):
    """Wire format for normalized streams (SSE / NDJSON)."""

    text = "text"
    tool_use = "tool_use"
    tool_result = "tool_result"
    status = "status"
    result = "result"
    error = "error"
    done = "done"


@dataclass
class NormalizedEvent:
    type: NormalizedEventType
    data: Any = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_sse_line(self) -> str:
        import json

        payload = {"type": self.type.value, "data": self.data}
        if self.meta:
            payload["meta"] = self.meta
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def to_ndjson_line(self) -> str:
        import json

        payload = {"type": self.type.value, "data": self.data}
        if self.meta:
            payload["meta"] = self.meta
        return json.dumps(payload, ensure_ascii=False) + "\n"
