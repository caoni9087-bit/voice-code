"""局域网 / 公网访问：浏览器使用的 LiveKit WebSocket 地址可与 Worker 的 ``LIVEKIT_URL`` 分离。"""

from __future__ import annotations

import os
from urllib.parse import urlparse, urlunparse


def livekit_ws_url_for_clients() -> str:
    """返回浏览器 / WebRTC 客户端应连接的 LiveKit WebSocket URL。

    优先级：

    1. ``VOICECODE_LIVEKIT_WS_URL`` 或 ``LIVEKIT_CLIENT_URL``（完整 ``ws://`` / ``wss://``）
    2. 若设置了 ``VOICECODE_PUBLIC_HOST``（仅主机名或 IP，无端口）：用 ``LIVEKIT_URL`` 的端口拼成 ``ws://<public_host>:<port>``
    3. 否则使用 ``LIVEKIT_URL``（与 Worker 相同）
    """
    explicit = (
        os.environ.get("VOICECODE_LIVEKIT_WS_URL") or os.environ.get("LIVEKIT_CLIENT_URL") or ""
    ).strip()
    if explicit:
        return explicit

    base = (os.environ.get("LIVEKIT_URL") or "ws://127.0.0.1:7880").strip()
    pub = (os.environ.get("VOICECODE_PUBLIC_HOST") or "").strip()
    if not pub:
        return base

    parsed = urlparse(base)
    port = parsed.port or 7880
    scheme = parsed.scheme or "ws"
    # 支持 IPv6：若 pub 已带 [] 则保持
    host = pub if pub.startswith("[") or ":" not in pub else pub
    netloc = f"{host}:{port}"
    return urlunparse((scheme, netloc, parsed.path or "", "", "", ""))
