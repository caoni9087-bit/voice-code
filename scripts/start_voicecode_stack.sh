#!/usr/bin/env bash
# 启动：LiveKit（Docker）+ LLM 桥（8099）+ 语音 Agent（main.py dev）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p .logs

if [[ -f .env ]]; then
  set -a
  # shellcheck source=/dev/null
  source .env
  set +a
fi

if command -v docker >/dev/null 2>&1; then
  if ! docker info >/dev/null 2>&1; then
    echo "warn: Docker 未运行，跳过 LiveKit 容器；请先启动 Docker Desktop 后执行 scripts/start_livekit_docker.sh" >&2
  elif ! docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'livekit-server'; then
    echo "starting LiveKit docker..."
    bash scripts/start_livekit_docker.sh
    sleep 2
  else
    echo "LiveKit 容器 livekit-server 已在运行"
  fi
else
  echo "warn: 未找到 docker 命令，跳过 LiveKit" >&2
fi

if [[ -f .logs/llm_server.pid ]] && kill -0 "$(cat .logs/llm_server.pid)" 2>/dev/null; then
  echo "llm_server 已在运行 PID $(cat .logs/llm_server.pid)"
else
  nohup uv run python llm_server.py >>.logs/llm_server.log 2>&1 &
  echo $! >.logs/llm_server.pid
  echo "llm_server PID $(cat .logs/llm_server.pid) -> http://127.0.0.1:${VOICECODE_HTTP_PORT:-8099}"
fi

if [[ -f .logs/agent.pid ]] && kill -0 "$(cat .logs/agent.pid)" 2>/dev/null; then
  echo "voice agent 已在运行 PID $(cat .logs/agent.pid)"
else
  nohup uv run python main.py dev >>.logs/agent.log 2>&1 &
  echo $! >.logs/agent.pid
  echo "voice agent PID $(cat .logs/agent.pid) (main.py dev)"
fi

echo ""
echo "日志: $ROOT/.logs/*.log"
echo "若其它设备连不上 LiveKit，在 .env 设置 VOICECODE_PUBLIC_HOST=<本机局域网IP> 或 VOICECODE_LIVEKIT_WS_URL"
echo "停止: bash scripts/stop_voicecode_stack.sh"
