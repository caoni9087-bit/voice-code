"""Hugging Face 下载相关环境：在导入 ``huggingface_hub`` 之前应用代理等变量。"""

from __future__ import annotations

import os


def apply_hf_download_env() -> None:
    """将 ``VOICECODE_HF_PROXY`` 写入标准代理环境变量，供 httpx / huggingface_hub 使用。

    仅在对应变量尚未设置时写入，避免覆盖用户在 shell 里已导出的 ``HTTPS_PROXY`` 等。

    示例：``VOICECODE_HF_PROXY=http://127.0.0.1:1087``（本地 Clash / V2 等 HTTP 代理端口）。
    """
    proxy = (os.environ.get("VOICECODE_HF_PROXY") or "").strip()
    if not proxy:
        return
    if not (os.environ.get("HTTP_PROXY") or "").strip():
        os.environ["HTTP_PROXY"] = proxy
    if not (os.environ.get("HTTPS_PROXY") or "").strip():
        os.environ["HTTPS_PROXY"] = proxy
    if not (os.environ.get("ALL_PROXY") or "").strip():
        os.environ["ALL_PROXY"] = proxy
