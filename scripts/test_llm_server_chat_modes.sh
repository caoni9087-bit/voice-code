#!/usr/bin/env bash
# Run text-generation tests for llm_server (all backends + passthrough).
# Prereq: from repo root, ``uv sync`` done.
#
# Optional env:
#   VOICECODE_TEST_NETWORK=0   — skip remote OpenAI/CLI-related tests
#   VOICECODE_TEST_CURSOR=1    — enable Cursor CLI stream test (slow)
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
exec uv run pytest tests/test_llm_server_chat_all_modes.py -v "$@"
