"""Append structured JSON lines for the local dashboard (``dashboard/`` Next.js app).

Disable with ``VOICECODE_DASHBOARD_EVENTS=0`` or ``false``. Override path with
``VOICECODE_DASHBOARD_EVENTS=/path/to/events.jsonl``.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def _events_path() -> Path | None:
    raw = (os.environ.get("VOICECODE_DASHBOARD_EVENTS") or "").strip()
    if raw.lower() in ("0", "false", "no", "off"):
        return None
    if raw:
        return Path(raw).expanduser()
    root = Path(__file__).resolve().parents[1]
    return root / ".logs" / "voicecode_events.jsonl"


def append_event(kind: str, **fields: Any) -> None:
    path = _events_path()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"ts": time.time(), "kind": kind, **fields}, ensure_ascii=False) + "\n"
        with _lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line)
    except OSError:
        pass
