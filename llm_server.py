"""Run the HTTP LLM bridge (FastAPI). Default: http://0.0.0.0:8099"""

from __future__ import annotations

import os

import uvicorn
from dotenv import load_dotenv

load_dotenv()

from voice_agent.hf_env import apply_hf_download_env

apply_hf_download_env()

if __name__ == "__main__":
    host = os.environ.get("VOICECODE_HTTP_HOST", "0.0.0.0")
    port = int(os.environ.get("VOICECODE_HTTP_PORT", "8099"))
    uvicorn.run(
        "voice_agent.llm.service:app",
        host=host,
        port=port,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
    )
