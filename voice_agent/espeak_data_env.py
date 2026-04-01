"""``ESPEAK_DATA_PATH``：在加载 ``libespeak-ng``（Kokoro / misaki 音素）之前指向数据目录。

``espeakng-loader`` 自带的 ``libespeak-ng`` 可能内嵌 CI 默认路径；若进程未设置
``ESPEAK_DATA_PATH``，库会去找不存在的目录。此处在未设置时写入当前 Python 环境里
``site-packages/espeakng_loader/espeak-ng-data``。

若已在 shell 或 ``.env`` 中设置 ``ESPEAK_DATA_PATH``，则不再覆盖。
"""

from __future__ import annotations

import os


def apply_espeak_data_path_env() -> None:
    if (os.environ.get("ESPEAK_DATA_PATH") or "").strip():
        return
    try:
        from espeakng_loader import get_data_path

        os.environ["ESPEAK_DATA_PATH"] = get_data_path()
    except Exception:
        pass
