#!/usr/bin/env bash
# LiveKit in Docker: must use --bind 0.0.0.0 or host cannot reach the HTTP/WS port through -p mapping.
set -euo pipefail
NODE_IP="${NODE_IP:-$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo "127.0.0.1")}"
docker rm -f livekit-server 2>/dev/null || true
exec docker run --rm -d --name livekit-server \
  -p 7880:7880 -p 7881:7881 -p 7882:7882/udp \
  livekit/livekit-server \
  --dev \
  --node-ip "$NODE_IP" \
  --bind 0.0.0.0
