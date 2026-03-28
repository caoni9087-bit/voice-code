#!/usr/bin/env bash
# 健康检查：LLM 桥 /healthz + Docker livekit-server 容器 + llm_server/agent 进程 PID
# 用法：在仓库根目录 bash scripts/check_voicecode_stack.sh
# 退出码 0 = 栈就绪；非 0 = 异常
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -f .env ]]; then
  set -a
  # shellcheck source=/dev/null
  source .env
  set +a
fi
HTTP_PORT="${VOICECODE_HTTP_PORT:-8099}"

curl -sf "http://127.0.0.1:${HTTP_PORT}/healthz" >/dev/null

if command -v docker >/dev/null 2>&1; then
  docker info >/dev/null 2>&1 || {
    echo "docker not running" >&2
    exit 1
  }
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'livekit-server' || {
    echo "livekit-server container not running" >&2
    exit 1
  }
else
  echo "warn: docker not found, skip LiveKit check" >&2
  exit 1
fi

for name in llm_server agent; do
  f=".logs/${name}.pid"
  if [[ ! -f "$f" ]]; then
    echo "missing $f" >&2
    exit 1
  fi
  pid="$(cat "$f")"
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "process $name (PID $pid) not running" >&2
    exit 1
  fi
done

exit 0
