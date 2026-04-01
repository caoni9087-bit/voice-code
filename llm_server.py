"""Run the HTTP LLM bridge (FastAPI). Default: http://0.0.0.0:8099"""

from __future__ import annotations

import copy
import logging
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from uvicorn.config import LOGGING_CONFIG

_ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_FILE, override=True)

from voice_agent.espeak_data_env import apply_espeak_data_path_env
from voice_agent.hf_env import apply_hf_download_env

apply_espeak_data_path_env()
apply_hf_download_env()


def _llm_server_log_path() -> Path:
    return Path(__file__).resolve().parent / ".logs" / "llm_server.log"


def build_llm_server_log_config() -> dict[str, object]:
    """
    Uvicorn default stderr logging + append ``voice_agent.llm.*`` (service, codex, …) to ``.logs/llm_server.log``.

    Used as ``uvicorn.run(..., log_config=...)`` so application loggers are not dropped when Uvicorn configures logging.
    """
    cfg = copy.deepcopy(LOGGING_CONFIG)
    log_path = _llm_server_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cfg.setdefault("formatters", {})
    cfg["formatters"]["app_file"] = {
        "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        "datefmt": "%Y-%m-%d %H:%M:%S",
    }
    cfg.setdefault("handlers", {})
    cfg["handlers"]["app_file"] = {
        "formatter": "app_file",
        "class": "logging.FileHandler",
        "filename": str(log_path),
        "encoding": "utf-8",
    }
    lvl = (os.environ.get("LOG_LEVEL") or "INFO").upper()
    if lvl not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        lvl = "INFO"
    cfg.setdefault("loggers", {})
    # Covers voice_agent.llm.service, voice_agent.llm.codex, mapping, openai_bridge, etc.
    cfg["loggers"]["voice_agent.llm"] = {
        "handlers": ["default", "app_file"],
        "level": lvl,
        "propagate": False,
    }
    return cfg


if __name__ == "__main__":
    host = os.environ.get("VOICECODE_HTTP_HOST", "0.0.0.0")
    port = int(os.environ.get("VOICECODE_HTTP_PORT", "8099"))
    uvicorn.run(
        "voice_agent.llm.service:app",
        host=host,
        port=port,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
        log_config=build_llm_server_log_config(),
    )
