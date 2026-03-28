"""LiveKit ``AudioBuffer`` → mono float32 PCM (e.g. 16 kHz for Whisper backends)."""

from __future__ import annotations

import numpy as np
from livekit.agents import utils


def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    duration = len(audio) / orig_sr
    n_out = max(1, int(duration * target_sr))
    x_old = np.linspace(0.0, float(len(audio)), num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, float(len(audio)), num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio.astype(np.float64)).astype(np.float32)


def frames_to_mono_float32(buffer: utils.AudioBuffer, target_sr: int = 16000) -> np.ndarray:
    frame = utils.merge_frames(buffer)
    raw = np.frombuffer(frame.data, dtype=np.int16)
    if frame.num_channels > 1:
        raw = raw.reshape(-1, frame.num_channels).mean(axis=1).astype(np.int16)
    f32 = raw.astype(np.float32) / 32768.0
    return _resample_linear(f32, frame.sample_rate, target_sr)
