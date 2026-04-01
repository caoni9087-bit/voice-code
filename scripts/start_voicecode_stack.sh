#!/usr/bin/env bash
# 启动 voicecode 语音栈（不含 dashboard；dashboard 见 scripts/start_dashboard.sh）
#
# 依次拉起：
#   1) LiveKit（Docker 容器 livekit-server）
#   2) LLM 桥 llm_server.py（默认 8099）
#   3) Agent worker：main.py dev（连接 LiveKit，跑 STT/LLM/TTS）
#
# 用法：bash scripts/start_voicecode_stack.sh
#
# 环境变量：首次运行会用 env -i 清空父 shell 继承的所有变量，仅保留 HOME/PATH 等运行
# bash、docker、uv 所需的最小集合，再 source .env。这样交互里误 export 的配置不会压过
# 仓库 .env；需要自定义的代理、DOCKER_HOST 等请写进 .env。
set -euo pipefail

if [[ -z "${VOICECODE_STACK_CLEAN_ENV:-}" ]]; then
  export VOICECODE_STACK_CLEAN_ENV=1
  exec env -i \
    HOME="${HOME}" \
    USER="${USER:-$(id -un)}" \
    LOGNAME="${LOGNAME:-${USER:-$(id -un)}}" \
    SHELL="${SHELL:-/bin/bash}" \
    PATH="${PATH:-/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin}" \
    LANG="${LANG:-}" \
    LC_ALL="${LC_ALL:-}" \
    LC_CTYPE="${LC_CTYPE:-}" \
    TERM="${TERM:-dumb}" \
    TMPDIR="${TMPDIR:-/tmp}" \
    VOICECODE_STACK_CLEAN_ENV=1 \
    bash "$0" "$@"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p .logs

if [[ -f .env ]]; then
  set -a
  # shellcheck source=/dev/null
  source .env
  set +a
fi

HTTP_PORT="${VOICECODE_HTTP_PORT:-8099}"

echo "=== voicecode stack start (no dashboard) ==="

# --- 1) LiveKit ---
if command -v docker >/dev/null 2>&1; then
  if ! docker info >/dev/null 2>&1; then
    echo "warn: Docker 未运行，无法启动 LiveKit 容器；请先启动 Docker Desktop 后重试" >&2
  elif docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'livekit-server'; then
    echo "[1/3] LiveKit: 容器 livekit-server 已在运行"
  else
    echo "[1/3] LiveKit: 启动 Docker 容器..."
    bash scripts/start_livekit_docker.sh
    sleep 2
    echo "[1/3] LiveKit: ws 默认 ws://127.0.0.1:7880"
  fi
else
  echo "warn: 未找到 docker，跳过 LiveKit（worker 将无法连接房间）" >&2
fi

# --- 2) LLM server ---
if [[ -f .logs/llm_server.pid ]] && kill -0 "$(cat .logs/llm_server.pid)" 2>/dev/null; then
  echo "[2/3] llm_server: 已在运行 PID $(cat .logs/llm_server.pid)"
else
  nohup uv run python llm_server.py >>.logs/llm_server.log 2>&1 &
  echo $! >.logs/llm_server.pid
  echo "[2/3] llm_server: PID $(cat .logs/llm_server.pid) -> http://127.0.0.1:${HTTP_PORT}"
fi

# --- 3) Agent worker ---
if [[ -f .logs/agent.pid ]] && kill -0 "$(cat .logs/agent.pid)" 2>/dev/null; then
  echo "[3/3] agent worker: 已在运行 PID $(cat .logs/agent.pid)"
else
  nohup uv run python main.py dev >>.logs/agent.log 2>&1 &
  echo $! >.logs/agent.pid
  echo "[3/3] agent worker: PID $(cat .logs/agent.pid) (uv run python main.py dev)"
fi

echo ""
echo "日志目录: $ROOT/.logs/"
echo "局域网客户端: 在 .env 设置 VOICECODE_PUBLIC_HOST 或 VOICECODE_LIVEKIT_WS_URL"
echo "停止本栈: bash scripts/stop_voicecode_stack.sh"
echo "（dashboard 独立服务）启动 UI: bash scripts/start_dashboard.sh"
