#!/usr/bin/env python3
"""
临时脚本：仅用 mlx-audio 加载 Qwen3-TTS，合成一句中文并写出 WAV。

用法（在 voicecode 目录）:
  uv run python scripts/temp_verify_qwen3_tts.py

依赖: macOS Apple Silicon, uv sync --extra mlx
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
DEFAULT_TEXT = "今天回家了"


def _pcm_chunks_to_wav(path: Path, chunks: list[np.ndarray], sample_rate: int) -> None:
    pcm_f = np.concatenate(chunks)
    pcm_i16 = (pcm_f * 32767.0).clip(-32768, 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen3-TTS (mlx-audio) smoke test → WAV")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF repo id")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="synthesis text")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "qwen3_tts_verify.wav",
        help="output WAV path",
    )
    parser.add_argument("--voice", default="Chelsie", help="Qwen3 speaker name")
    parser.add_argument("--lang-code", default="chinese", dest="lang_code")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    if sys.platform != "darwin":
        print("需要 macOS（Apple Silicon）与 mlx-audio。", file=sys.stderr)
        return 1

    from mlx_audio.tts.utils import load_model

    print(f"加载模型: {args.model}")
    model = load_model(args.model)

    gen_kw = {
        "text": args.text,
        "voice": args.voice,
        "lang_code": args.lang_code,
        "speed": args.speed,
        "verbose": False,
    }
    print(f"合成文本: {args.text!r}")
    chunks: list[np.ndarray] = []
    sr = 24000
    for result in model.generate(**gen_kw):
        sr = int(getattr(result, "sample_rate", sr))
        audio = result.audio
        try:
            import mlx.core as mx

            if isinstance(audio, mx.array):
                mx.eval(audio)
                audio = np.array(audio)
        except Exception:
            pass
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        chunks.append(arr)

    if not chunks:
        print("未生成任何音频片段。", file=sys.stderr)
        return 2

    _pcm_chunks_to_wav(args.out, chunks, sr)
    size = args.out.stat().st_size
    print(f"已写入: {args.out} ({size} bytes), sample_rate={sr} Hz")
    return 0 if size >= 256 else 3


if __name__ == "__main__":
    raise SystemExit(main())
