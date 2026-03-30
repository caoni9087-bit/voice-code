"""SpeechBrain ECAPA-TDNN speaker embedding + cosine score vs enrolled owner (PyTorch; MPS on Apple Silicon)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger("voice_agent.speaker_verifier")

_MIN_SAMPLES_16K = 6400  # 0.4s


def resolve_speaker_torch_device() -> str:
    """Prefer ``VOICECODE_SPEAKER_DEVICE``; else MPS / CUDA / CPU."""
    raw = (os.environ.get("VOICECODE_SPEAKER_DEVICE") or "").strip().lower()
    if raw in ("mps", "cpu", "cuda"):
        return raw
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class SpeakerVerifier:
    """Compares live 16 kHz mono float32 audio to a precomputed owner embedding (``.npy``)."""

    def __init__(
        self,
        *,
        owner_embedding_path: str | Path,
        device: str | None = None,
        model_source: str | None = None,
        savedir: str | Path | None = None,
    ) -> None:
        self._owner_path = Path(owner_embedding_path)
        self._device = device or resolve_speaker_torch_device()
        self._model_source = model_source or os.environ.get(
            "VOICECODE_SPEAKER_MODEL",
            "speechbrain/spkrec-ecapa-voxceleb",
        )
        default_dir = Path(
            os.environ.get(
                "VOICECODE_SPEAKER_MODEL_DIR",
                str(Path.home() / ".cache" / "voicecode" / "spkrec-ecapa-voxceleb"),
            )
        )
        self._savedir = Path(savedir) if savedir is not None else default_dir

        own = np.load(self._owner_path)
        self._owner_emb = np.asarray(own, dtype=np.float32).reshape(-1)

        self._model = None  # lazy

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from speechbrain.inference.speaker import SpeakerRecognition

        self._savedir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "loading SpeakerRecognition source=%s device=%s savedir=%s",
            self._model_source,
            self._device,
            self._savedir,
        )
        try:
            self._model = SpeakerRecognition.from_hparams(
                source=self._model_source,
                savedir=str(self._savedir),
                run_opts={"device": self._device},
            )
        except Exception as e:
            if self._device == "mps":
                logger.warning(
                    "SpeakerRecognition failed on MPS (%s); retrying on CPU",
                    e,
                )
                self._device = "cpu"
                self._model = SpeakerRecognition.from_hparams(
                    source=self._model_source,
                    savedir=str(self._savedir),
                    run_opts={"device": "cpu"},
                )
            else:
                raise

    def verify_mono_16k(self, wav_f32: np.ndarray) -> float:
        """Return cosine similarity score in ``[0, 1]`` (typical range for same speaker)."""
        import torch

        self._ensure_model()
        assert self._model is not None
        if wav_f32.size < _MIN_SAMPLES_16K:
            logger.warning(
                "speaker verify: audio too short (%d samples < %d), returning 0.0",
                wav_f32.size,
                _MIN_SAMPLES_16K,
            )
            return 0.0

        wav = torch.from_numpy(wav_f32.astype(np.float32, copy=False))
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        with torch.no_grad():
            emb = self._model.encode_batch(wav)
            own = torch.from_numpy(self._owner_emb).to(emb.device).unsqueeze(0)
            score = self._model.similarity(emb, own)
        return float(score.squeeze().item())

    @staticmethod
    def compute_embedding_file(
        wav_path: str | Path,
        *,
        out_npy: str | Path,
        device: str | None = None,
        model_source: str | None = None,
        savedir: str | Path | None = None,
    ) -> None:
        """Load ``wav_path`` (16 kHz mono preferred), save owner embedding to ``out_npy``."""
        import torch
        import torchaudio

        d = device or resolve_speaker_torch_device()
        src = model_source or os.environ.get(
            "VOICECODE_SPEAKER_MODEL",
            "speechbrain/spkrec-ecapa-voxceleb",
        )
        default_dir = Path(
            os.environ.get(
                "VOICECODE_SPEAKER_MODEL_DIR",
                str(Path.home() / ".cache" / "voicecode" / "spkrec-ecapa-voxceleb"),
            )
        )
        sd = Path(savedir) if savedir is not None else default_dir
        sd.mkdir(parents=True, exist_ok=True)

        from speechbrain.inference.speaker import SpeakerRecognition

        try:
            model = SpeakerRecognition.from_hparams(
                source=src,
                savedir=str(sd),
                run_opts={"device": d},
            )
        except Exception:
            model = SpeakerRecognition.from_hparams(
                source=src,
                savedir=str(sd),
                run_opts={"device": "cpu"},
            )

        wav, sr = torchaudio.load(str(wav_path))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav.squeeze(0)
        with torch.no_grad():
            emb = model.encode_batch(wav.unsqueeze(0))
        vec = emb.squeeze().cpu().numpy()
        out = Path(out_npy)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, vec)
        logger.info("wrote owner embedding shape=%s → %s", vec.shape, out)
