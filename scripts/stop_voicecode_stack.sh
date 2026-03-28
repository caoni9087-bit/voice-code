#!/usr/bin/env bash
# 停止 voicecode 栈：LLM 桥、Agent worker；并清理残留的 main.py dev 子进程；可选停止 LiveKit 容器。
# 用法：bash scripts/stop_voicecode_stack.sh           # 保留 LiveKit
#       STOP_LIVEKIT=1 bash scripts/stop_voicecode_stack.sh   # 同时移除 livekit-server 容器
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
for name in agent llm_server; do
  f=".logs/${name}.pid"
  if [[ -f "$f" ]]; then
    pid="$(cat "$f")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" && echo "stopped $name (PID $pid)" || true
    fi
    rm -f "$f"
  fi
done

# dev 模式下 watch/worker 可能留下未记录在 .pid 的 python 进程
if pgrep -f "main.py dev" >/dev/null 2>&1; then
  pkill -f "main.py dev" 2>/dev/null && echo "stopped stray main.py dev worker(s)" || true
fi

if [[ "${STOP_LIVEKIT:-}" == "1" ]] && command -v docker >/dev/null 2>&1; then
  if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx 'livekit-server'; then
    docker rm -f livekit-server >/dev/null && echo "stopped LiveKit container livekit-server" || true
  fi
fi
