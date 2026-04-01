#!/usr/bin/env python3
"""Enroll a 16 kHz+ WAV speaker sample into ``owner.npy`` for ``VOICECODE_OWNER_EMBEDDING_PATH``.

Requires: ``uv sync --extra speaker``

Example::

    uv run python scripts/enroll_owner_embedding.py ./my_voice.wav ./owner.npy
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)


def main() -> int:
    p = argparse.ArgumentParser(description="ECAPA owner embedding → .npy")
    p.add_argument("wav", type=Path, help="Input WAV (any rate; resampled to 16 kHz)")
    p.add_argument("out_npy", type=Path, help="Output path, e.g. ./owner.npy")
    args = p.parse_args()
    if not args.wav.is_file():
        print(f"not a file: {args.wav}", file=sys.stderr)
        return 1
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
    from voice_agent.hf_env import apply_hf_download_env

    apply_hf_download_env()
    try:
        from voice_agent.speaker_verifier import SpeakerVerifier
    except ImportError as e:
        print("Install optional deps: uv sync --extra speaker", file=sys.stderr)
        raise SystemExit(1) from e

    SpeakerVerifier.compute_embedding_file(args.wav, out_npy=args.out_npy)
    print(f"OK: {args.out_npy.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
