"""Audio file -> segments -> spectrogram images -> processed images.

Training, evaluation, analysis and the application all go through these
functions, so the representation cannot drift between them.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from config import AudioConfig, ProcessingConfig, SpectrogramConfig
from src.audio_processing import preprocess_file
from src.image_processing import apply_chain_batch
from src.spectrogram import compute_spectrograms


def config_key(audio_cfg: AudioConfig, spec_cfg: SpectrogramConfig) -> str:
    blob = json.dumps({"audio": asdict(audio_cfg), "spec": asdict(spec_cfg)}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


class SpectrogramCache:
    """Optional on-disk cache of unprocessed spectrograms (float16), one .npy per recording.

    Image processing is applied after loading, so all processing chains share one cache.
    """

    def __init__(self, root: str | Path | None, audio_cfg: AudioConfig, spec_cfg: SpectrogramConfig):
        self.dir = None
        if root is not None:
            self.dir = Path(root) / f"{spec_cfg.representation}_{config_key(audio_cfg, spec_cfg)}"
            self.dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str):
        if self.dir is None:
            return None
        path = self.dir / f"{key}.npy"
        if path.exists():
            try:
                return np.load(path).astype(np.float32)
            except (OSError, ValueError):
                path.unlink(missing_ok=True)
        return None

    def put(self, key: str, images: np.ndarray):
        if self.dir is not None:
            tmp = self.dir / f"{key}.tmp.npy"
            np.save(tmp, images.astype(np.float16))
            tmp.replace(self.dir / f"{key}.npy")


def segments_to_images(segments: np.ndarray, audio_cfg: AudioConfig, spec_cfg: SpectrogramConfig) -> np.ndarray:
    return compute_spectrograms(segments, spec_cfg, audio_cfg.sample_rate)


def file_to_raw_images(path, audio_cfg: AudioConfig, spec_cfg: SpectrogramConfig,
                       cache: SpectrogramCache | None = None, key: str | None = None) -> np.ndarray:
    key = key or Path(path).stem
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached
    segments, _ = preprocess_file(path, audio_cfg)
    images = segments_to_images(segments, audio_cfg, spec_cfg)
    if cache is not None:
        cache.put(key, images)
    return images


def file_to_images(path, audio_cfg: AudioConfig, spec_cfg: SpectrogramConfig, proc_cfg: ProcessingConfig,
                   cache: SpectrogramCache | None = None, key: str | None = None) -> np.ndarray:
    """Processed spectrogram images for every segment of a recording: (n_segments, bins, frames)."""
    return apply_chain_batch(file_to_raw_images(path, audio_cfg, spec_cfg, cache, key), proc_cfg)
