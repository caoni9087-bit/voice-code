"""Serialize MLX **GPU** work across STT and TTS in one process.

Use :data:`MLX_GPU_LOCK` only around ``model.generate(...)`` (and similar compute), **not**
around audio file read/write, network, or ``time.sleep`` — holding this lock during I/O
would serialize unrelated work and hurt latency.

``asyncio.to_thread`` runs STT in a worker thread; TTS synthesis also runs off the event
loop. A plain :class:`threading.Lock` blocks those worker threads only, not the asyncio
event loop.

Alias ``MLX_INFERENCE_LOCK`` is kept for backward compatibility.
"""

from __future__ import annotations

import threading

MLX_GPU_LOCK = threading.Lock()

MLX_INFERENCE_LOCK = MLX_GPU_LOCK
