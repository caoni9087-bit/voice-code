# voicecode

Private LiveKit voice agent and OpenAI-compatible LLM bridge for hands-free coding workflows. It runs a LiveKit worker that listens to microphone audio, transcribes speech, sends text to an LLM backend, and speaks responses back with local or remote TTS.

## Features

- **LiveKit voice worker**: `main.py` joins LiveKit rooms and wires VAD → STT → LLM → TTS.
- **OpenAI-compatible bridge**: `llm_server.py` exposes `/v1/chat/completions`, `/v1/voicecode/stream`, `/v1/audio/speech`, `/v1/livekit/token`, and `/healthz`.
- **Multiple LLM backends**: OpenAI-compatible upstreams, Cursor CLI `agent`, and Codex CLI provider paths.
- **Local-first speech stack**: macOS defaults to `mlx-audio`; other platforms default to `faster-whisper` + Edge TTS.
- **Optional speaker verification**: ECAPA voiceprint gate with owner enrollment and unauthorized-user feedback.
- **Dashboard**: Next.js app under `dashboard/` for logs and runtime events.
- **Safe local config**: `.env`, logs, audio exports, voice embeddings, virtualenvs, and generated dashboard artifacts are ignored.

## Repository Layout

```text
.
├── main.py                         # LiveKit voice agent worker
├── llm_server.py                   # FastAPI launcher for the LLM/TTS/token bridge
├── voice_agent/                    # STT, TTS, LLM providers, routing, speaker verification
├── dashboard/                      # Next.js dashboard, default port 3090
├── scripts/                        # Start/stop/check helpers and voice enrollment
├── tests/                          # Unit/integration tests
├── .env.example                    # Documented local configuration template
└── pyproject.toml                  # Python project metadata and optional extras
```

## Prerequisites

- Python `3.11` to `<3.15`
- [`uv`](https://docs.astral.sh/uv/) for Python dependency management
- Docker Desktop if you want the helper script to run LiveKit locally
- Node.js + npm for `dashboard/`
- Optional: Cursor CLI `agent` or Codex CLI if using those LLM backends

## Setup

```bash
uv sync
cp .env.example .env
```

For macOS local MLX STT/TTS:

```bash
uv sync --extra mlx
```

For speaker verification:

```bash
uv sync --extra speaker
```

Edit `.env` for your local ports, LiveKit credentials, LLM backend, proxy, STT/TTS models, and optional speaker-verification settings. Do not commit `.env`.

## Quick Start

Start the voice stack, excluding the dashboard:

```bash
bash scripts/start_voicecode_stack.sh
```

This script starts:

1. LiveKit Docker container `livekit-server`
2. LLM bridge at `http://127.0.0.1:${VOICECODE_HTTP_PORT:-8099}`
3. LiveKit agent worker via `uv run python main.py dev`

Check health:

```bash
bash scripts/check_voicecode_stack.sh
```

Stop the stack:

```bash
bash scripts/stop_voicecode_stack.sh
```

Keep LiveKit running while stopping Python services:

```bash
KEEP_LIVEKIT=1 bash scripts/stop_voicecode_stack.sh
```

## Dashboard

```bash
bash scripts/start_dashboard.sh
```

Or run it manually:

```bash
cd dashboard
npm install
npm run dev
```

The dashboard uses port `3090` by default.

## LLM Bridge API

Start only the bridge:

```bash
uv run python llm_server.py
```

Default base URL:

```text
http://127.0.0.1:8099
```

Useful endpoints:

- `GET /healthz` — health check
- `POST /v1/chat/completions` — OpenAI-compatible chat completions, streaming or JSON
- `POST /v1/voicecode/stream` — normalized SSE or NDJSON events
- `POST /v1/audio/speech` — OpenAI-compatible TTS; Edge MP3 by default, MLX WAV on macOS when enabled
- `GET /v1/livekit/token` — LiveKit room token helper

If `VOICECODE_API_KEY` is set, bridge requests must include `Authorization: Bearer <token>`.

## Configuration Highlights

Common variables are documented in `.env.example`. Important groups:

- **LiveKit**: `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `VOICECODE_PUBLIC_HOST`, `VOICECODE_LIVEKIT_WS_URL`
- **Bridge**: `VOICECODE_HTTP_HOST`, `VOICECODE_HTTP_PORT`, `VOICECODE_API_KEY`
- **LLM**: `VOICECODE_LLM_BACKEND`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `VOICECODE_UPSTREAM_BASE_URL`, `VOICECODE_UPSTREAM_API_KEY`
- **STT**: `VOICECODE_WHISPER_BACKEND`, `VOICECODE_WHISPER_MODEL`, `VOICECODE_MLX_ASR_MODEL`, `VOICECODE_WHISPER_LANGUAGE`
- **TTS**: `VOICECODE_TTS_BACKEND`, `VOICECODE_EDGE_VOICE`, `VOICECODE_TTS_MODEL`, `VOICECODE_MLX_TTS_MODEL`, `VOICECODE_TTS_TEXT_TRANSFORMS`
- **Speaker gate**: `VOICECODE_SPEAKER_VERIFY`, `VOICECODE_OWNER_EMBEDDING_PATH`, `VOICECODE_SPEAKER_VERIFY_THRESHOLD`

## Speaker Verification

Create an owner voice embedding from a local audio sample:

```bash
uv run python scripts/enroll_owner_embedding.py ./me.wav ./owner.npy
```

Then set in `.env`:

```bash
VOICECODE_SPEAKER_VERIFY=1
VOICECODE_OWNER_EMBEDDING_PATH=/absolute/path/to/owner.npy
```

`owner.npy` and other `.npy` embeddings are ignored by git.

## Testing

```bash
uv run pytest
```

The test suite includes provider mapping, bridge flows, STT/TTS factories, text normalization, speaker trust, and optional network/model integration tests. See `tests/conftest.py` and environment variables in `.env.example` for opt-out toggles.

## Security Notes

- `.env`, `.env.*`, logs, generated audio, exports, voice embeddings, local credentials, and virtual environments are ignored.
- `.env.example` is committed as a template only; keep real API keys and tokens in `.env` or your shell secret manager.
- Before publishing, verify with:

```bash
git status --short --ignored
git ls-files | rg -i '(^|/)(\.env|owner\.npy|.*\.wav|.*\.npy|.*secret.*|.*token.*|.*key.*)(/|$)'
```

The second command should only show intentional templates or source code references, not real secrets.
