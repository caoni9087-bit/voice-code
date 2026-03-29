"""Sync + streaming TTS text normalization."""

from __future__ import annotations

import pytest

from voice_agent.tts_text_normalize import sync_normalize_for_tts, tts_code_placeholder
from voice_agent.tts_text_stream import voicecode_stream_replace_fenced_code


def test_sync_removes_fenced_block_and_inline_markdown() -> None:
    text = """Intro **bold** and `inline`.

```python
print(1)
```

End."""
    out = sync_normalize_for_tts(text)
    assert "```" not in out
    assert "print(1)" not in out
    assert tts_code_placeholder() in out
    assert "**" not in out
    assert "`" not in out
    assert "bold" in out
    assert "inline" in out


@pytest.mark.asyncio
async def test_stream_fenced_code_split_chunks() -> None:
    async def chunks() -> str:
        yield "Before "
        yield "```"
        yield "rust\nlet x = 1;\n"
        yield "```"
        yield " After"

    parts: list[str] = []
    async for p in voicecode_stream_replace_fenced_code(chunks()):
        parts.append(p)
    joined = "".join(parts)
    assert "let x" not in joined
    assert tts_code_placeholder() in joined
    assert "Before" in joined
    assert "After" in joined
