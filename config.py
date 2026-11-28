"""Shared configuration for preprocessing, spectrograms, image processing and training.

The same dataclasses are stored inside every saved model, so inference always
rebuilds the exact input representation the model was trained on.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
ANALYSIS_DIR = RESULTS_DIR / "analysis"
CACHE_DIR = PROJECT_ROOT / "cache"

# Override with --data-root on the command line or the ASVSPOOF_ROOT environment variable.
DEFAULT_DATA_ROOT = Path(os.environ.get("ASVSPOOF_ROOT", PROJECT_ROOT / "data" / "ASVspoof2019"))

REAL = 0
FAKE = 1
CLASS_NAMES = {REAL: "REAL", FAKE: "AI-GENERATED"}

SEED = 42


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    segment_seconds: float = 4.0
    # A trailing piece shorter than this is dropped, unless it is the whole recording.
    min_last_segment_seconds: float = 1.0
    trim_top_db: float = 40.0
    trim_frame_length: int = 400
    trim_hop_length: int = 160
    min_duration_seconds: float = 0.25
    max_segments: int | None = None

    @property
    def segment_samples(self) -> int:
        return int(round(self.segment_seconds * self.sample_rate))


@dataclass
class SpectrogramConfig:
    representation: str = "mel"  # "mel" or "linear"
    n_fft: int = 512
    win_length: int = 400  # 25 ms at 16 kHz
    hop_length: int = 160  # 10 ms at 16 kHz
    n_mels: int = 128
    fmin: float = 0.0
    fmax: float | None = None  # None means Nyquist
    top_db: float = 80.0

    def __post_init__(self):
        if self.representation not in ("mel", "linear"):
            raise ValueError(f"Unknown representation: {self.representation}")

    @property
    def n_bins(self) -> int:
        return self.n_mels if self.representation == "mel" else self.n_fft // 2 + 1


@dataclass
class ProcessingConfig:
    chain: str = "original"
    clahe_clip_limit: float = 0.01
    clahe_kernel_size: tuple[int, int] | None = None  # None uses 1/8 of the image size
    gaussian_sigma: float = 1.0
    median_size: int = 3
    glcm_levels: int = 32


@dataclass
class TrainConfig:
    arch: str = "cnn"  # "cnn" or "resnet18"
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    patience: int = 5
    balance: str = "weights"  # "weights" or "sampler"
    time_mask: int = 40
    freq_mask: int = 16
    num_masks: int = 2
    num_workers: int = 2
    max_train_per_class: int | None = None
    max_dev_per_class: int | None = None
    seed: int = SEED
    pretrained: bool = False


def to_dict(cfg) -> dict:
    return asdict(cfg)


def from_dict(cls, data: dict | None):
    """Build a config, ignoring unknown keys so older checkpoints still load."""
    data = data or {}
    names = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in data.items() if k in names}
    if "clahe_kernel_size" in kwargs and kwargs["clahe_kernel_size"] is not None:
        kwargs["clahe_kernel_size"] = tuple(kwargs["clahe_kernel_size"])
    return cls(**kwargs)
