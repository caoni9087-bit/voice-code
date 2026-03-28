#!/usr/bin/env bash
# Production UI: build then serve on http://127.0.0.1:3090
# Development (hot reload): cd dashboard && npm run dev
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/dashboard"
if [[ ! -d node_modules ]]; then
  npm install
fi
npm run build
exec npm run start
