"""Synthetic speech-like signals in the ASVspoof 2019 LA folder layout, for technical tests only.

"Real" signals are harmonic sources with pitch jitter, formant-shaped spectra
and broadband aspiration noise. "Fake" signals use the same generator without
jitter, with the spectrum low-passed at 4.5-6 kHz and a faint 100 Hz frame
modulation, loosely imitating vocoder artefacts. These are not speech; results
on them say nothing about deepfake detection and only show the pipeline runs.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 16000
TRAIN_ATTACKS = ["A01", "A02", "A03", "A04", "A05", "A06"]
EVAL_ATTACKS = ["A07", "A08", "A09", "A10", "A11", "A12", "A13", "A14", "A15", "A16", "A17", "A18", "A19"]


def speech_like(rng: np.random.Generator, duration: float, fake: bool, sr: int = SR) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n) / sr
    f0_base = rng.uniform(95, 230)
    f0 = f0_base * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(0.3, 1.0) * t))
    if not fake:
        f0 *= 1 + 0.3 * np.convolve(rng.normal(0, 1, n), np.ones(400) / 400, mode="same")
    phase = 2 * np.pi * np.cumsum(f0) / sr
    formants = np.sort(rng.uniform([400, 1100, 2300, 3300], [900, 2000, 3000, 4200]))
    y = np.zeros(n)
    for k in range(1, int(7900 / f0_base)):
        fk = k * f0_base
        gain = sum(np.exp(-((fk - f) / 180.0) ** 2) for f in formants) + 0.05 / k
        y += gain * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    y += 0.05 * rng.normal(size=n) * (1.0 if not fake else 0.3)
    syllables = 0.5 * (1 + np.sin(2 * np.pi * rng.uniform(3, 5) * t - np.pi / 2))
    y *= syllables ** 1.5
    if fake:
        y = sosfilt(butter(8, rng.uniform(4500, 6000), fs=sr, output="sos"), y)
        y *= 1 + 0.05 * np.sin(2 * np.pi * 100 * t)
    pad = int(rng.uniform(0.2, 0.5) * sr)
    y = np.concatenate([rng.normal(0, 1e-3, pad), y / np.max(np.abs(y)) * 0.6, rng.normal(0, 1e-3, pad)])
    return y.astype(np.float32)


def _write(path: Path, y: np.ndarray, sr: int, flac: bool):
    wav = path.with_suffix(".wav")
    wavfile.write(wav, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
    if flac:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), str(path.with_suffix(".flac"))], check=True)
        wav.unlink()


def make_synthetic_asvspoof(root: str | Path, counts: dict[str, tuple[int, int]] | None = None, seed: int = 0,
                            min_dur: float = 1.5, max_dur: float = 6.0) -> Path:
    """Create root/LA/... with protocol files. counts maps split -> (n_real, n_fake)."""
    counts = counts or {"train": (30, 60), "dev": (20, 40), "eval": (20, 40)}
    root = Path(root)
    la = root / "LA"
    proto_dir = la / "ASVspoof2019_LA_cm_protocols"
    proto_dir.mkdir(parents=True, exist_ok=True)
    flac = shutil.which("ffmpeg") is not None
    rng = np.random.default_rng(seed)
    names = {"train": ("T", "ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt", 0),
             "dev": ("D", "ASVspoof2019_LA_dev", "ASVspoof2019.LA.cm.dev.trl.txt", 100),
             "eval": ("E", "ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt", 200)}
    for split, (n_real, n_fake) in counts.items():
        letter, folder, proto, spk_offset = names[split]
        audio_dir = la / folder / "flac"
        audio_dir.mkdir(parents=True, exist_ok=True)
        attacks = EVAL_ATTACKS if split == "eval" else TRAIN_ATTACKS
        lines = []
        labels = [0] * n_real + [1] * n_fake
        for i, label in enumerate(labels):
            utt = f"LA_{letter}_{1000000 + i}"
            speaker = f"LA_{spk_offset + i % 5:04d}"
            attack = "-" if label == 0 else attacks[i % len(attacks)]
            y = speech_like(rng, rng.uniform(min_dur, max_dur), fake=bool(label))
            _write(audio_dir / f"{utt}.flac", y, SR, flac)
            lines.append(f"{speaker} {utt} - {attack} {'bonafide' if label == 0 else 'spoof'}")
        (proto_dir / proto).write_text("\n".join(lines) + "\n")
    return root
