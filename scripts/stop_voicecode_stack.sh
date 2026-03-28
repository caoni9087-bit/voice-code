#!/usr/bin/env bash
# 停止 voicecode 语音栈（不含 dashboard）
#
# 默认停止：
#   - LLM 桥 llm_server
#   - Agent worker（main.py dev 及残留子进程）
#   - Docker 容器 livekit-server
#
# 若需保留 LiveKit 容器（仅停 Python 进程）：
#   KEEP_LIVEKIT=1 bash scripts/stop_voicecode_stack.sh
#
# 用法：bash scripts/stop_voicecode_stack.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== voicecode stack stop (no dashboard) ==="

for name in llm_server agent; do
  f=".logs/${name}.pid"
  if [[ -f "$f" ]]; then
    pid="$(cat "$f")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" && echo "stopped $name (PID $pid)" || true
    else
      echo "stale pid file for $name, removing"
    fi
    rm -f "$f"
  fi
done

if pgrep -f "main.py dev" >/dev/null 2>&1; then
  pkill -f "main.py dev" 2>/dev/null && echo "stopped stray main.py dev worker(s)" || true
fi

if [[ "${KEEP_LIVEKIT:-}" == "1" ]]; then
  echo "KEEP_LIVEKIT=1: 保留 Docker 容器 livekit-server"
elif command -v docker >/dev/null 2>&1; then
  if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx 'livekit-server'; then
    docker rm -f livekit-server >/dev/null && echo "stopped LiveKit container livekit-server" || true
  else
    echo "LiveKit: 无 livekit-server 容器"
  fi
else
  echo "warn: 未找到 docker，跳过移除 LiveKit 容器" >&2
fi

echo "done."
