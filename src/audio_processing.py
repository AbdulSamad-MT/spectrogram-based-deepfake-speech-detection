"""Audio loading and preprocessing: mono, 16 kHz, peak normalisation, silence trimming, 4 s segments."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from config import AudioConfig

try:
    import soundfile as sf
except (ImportError, OSError):  # OSError: libsndfile missing
    sf = None

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus", ".webm"}
MIN_SAMPLE_RATE = 4000
# Peak below this (on a -1..1 scale) is treated as a silent recording.
SILENCE_PEAK = 1e-4


class AudioError(ValueError):
    """Raised when a recording cannot be used (unreadable, empty, silent, bad sample rate)."""


def _int_to_float(y: np.ndarray) -> np.ndarray:
    if y.dtype == np.uint8:
        return (y.astype(np.float32) - 128.0) / 128.0
    if np.issubdtype(y.dtype, np.integer):
        return y.astype(np.float32) / float(np.iinfo(y.dtype).max)
    return y.astype(np.float32)


def _load_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    if shutil.which("ffmpeg") is None:
        raise AudioError(f"Cannot decode {path.suffix} files: install the 'soundfile' package or ffmpeg.")
    # Decode at the native rate; resampling is done later with the same filter for every file.
    # Written to a file rather than a pipe, because piped WAV output has no valid length header.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "decoded.wav"
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-acodec", "pcm_s16le", str(out)],
            capture_output=True,
        )
        if proc.returncode != 0 or not out.exists():
            raise AudioError(f"Could not decode {path.name}: {proc.stderr.decode(errors='ignore').strip()[:200]}")
        sr, y = wavfile.read(out)
    return _int_to_float(y), int(sr)


def read_audio(path: str | os.PathLike) -> tuple[np.ndarray, int]:
    """Read a file and return (samples, sample_rate). Samples are float32, shape (n,) or (n, channels)."""
    path = Path(path)
    if not path.exists():
        raise AudioError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioError(f"Unsupported format '{path.suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    if path.stat().st_size == 0:
        raise AudioError(f"{path.name} is empty.")

    try:
        if sf is not None and path.suffix.lower() in {".wav", ".flac", ".ogg"}:
            y, sr = sf.read(str(path), dtype="float32", always_2d=False)
        elif path.suffix.lower() == ".wav":
            sr, y = wavfile.read(str(path))
            y = _int_to_float(y)
        else:
            y, sr = _load_with_ffmpeg(path)
    except AudioError:
        raise
    except Exception as exc:  # corrupted headers, truncated files, etc.
        raise AudioError(f"Could not read {path.name}: {exc}") from exc
    return np.asarray(y, dtype=np.float32), int(sr)


def read_audio_bytes(data: bytes, filename: str) -> tuple[np.ndarray, int]:
    """Read an uploaded file. The bytes are written to a temporary file so every decoder can be used."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise AudioError(f"Unsupported format '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    if not data:
        raise AudioError("The uploaded file is empty.")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / f"upload{suffix}"
        tmp_path.write_bytes(data)
        return read_audio(tmp_path)


def to_mono(y: np.ndarray) -> np.ndarray:
    if y.ndim == 1:
        return y
    if y.ndim != 2:
        raise AudioError(f"Unexpected audio array shape {y.shape}")
    # soundfile and scipy both return (samples, channels).
    return y.mean(axis=1).astype(np.float32)


def resample(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr < MIN_SAMPLE_RATE:
        raise AudioError(f"Invalid sample rate {orig_sr} Hz (minimum {MIN_SAMPLE_RATE} Hz).")
    if orig_sr == target_sr:
        return y.astype(np.float32)
    g = gcd(orig_sr, target_sr)
    return resample_poly(y, target_sr // g, orig_sr // g).astype(np.float32)


def normalize(y: np.ndarray, peak: float = 0.95) -> np.ndarray:
    max_abs = float(np.max(np.abs(y))) if y.size else 0.0
    if max_abs < SILENCE_PEAK:
        raise AudioError("The recording is silent.")
    return (y * (peak / max_abs)).astype(np.float32)


def trim_silence(y: np.ndarray, top_db: float, frame_length: int, hop_length: int) -> np.ndarray:
    """Remove leading and trailing frames quieter than `top_db` below the loudest frame."""
    if y.size < frame_length:
        return y
    n_frames = 1 + (y.size - frame_length) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(y, frame_length)[::hop_length][:n_frames]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-10) / max(rms.max(), 1e-10))
    voiced = np.flatnonzero((db > -top_db) & (rms > SILENCE_PEAK / 10))
    if voiced.size == 0:
        return y[:0]
    start = voiced[0] * hop_length
    end = min(y.size, voiced[-1] * hop_length + frame_length)
    return y[start:end]


def _repeat_pad(y: np.ndarray, length: int) -> np.ndarray:
    # Repeating the signal avoids adding artificial silence, which ASVspoof models are known to exploit.
    reps = int(np.ceil(length / y.size))
    return np.tile(y, reps)[:length]


def segment(y: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Split into non-overlapping fixed-length segments. Returns shape (n_segments, segment_samples)."""
    seg_len = cfg.segment_samples
    if y.size == 0:
        raise AudioError("No audio left to segment.")
    if y.size <= seg_len:
        return _repeat_pad(y, seg_len)[None, :]

    segments = [y[i:i + seg_len] for i in range(0, y.size - seg_len + 1, seg_len)]
    remainder = y[len(segments) * seg_len:]
    if remainder.size >= cfg.min_last_segment_seconds * cfg.sample_rate:
        segments.append(_repeat_pad(remainder, seg_len))
    if cfg.max_segments:
        segments = segments[:cfg.max_segments]
    return np.stack(segments).astype(np.float32)


def preprocess_signal(y: np.ndarray, sr: int, cfg: AudioConfig) -> tuple[np.ndarray, dict]:
    """Full pipeline from a raw signal to fixed-length segments, plus a summary for display."""
    if y.size == 0:
        raise AudioError("The recording contains no samples.")
    if not np.all(np.isfinite(y)):
        raise AudioError("The recording contains invalid (NaN or infinite) samples.")
    channels = 1 if y.ndim == 1 else y.shape[1]
    raw_duration = y.shape[0] / sr if sr > 0 else 0.0

    y = to_mono(y)
    y = resample(y, sr, cfg.sample_rate)
    y = normalize(y)
    trimmed = trim_silence(y, cfg.trim_top_db, cfg.trim_frame_length, cfg.trim_hop_length)
    if trimmed.size < cfg.min_duration_seconds * cfg.sample_rate:
        raise AudioError(
            f"Less than {cfg.min_duration_seconds:.2f} s of non-silent audio remains after trimming."
        )
    segments = segment(trimmed, cfg)
    info = {
        "original_sample_rate": int(sr),
        "channels": int(channels),
        "original_duration_s": float(raw_duration),
        "trimmed_duration_s": float(trimmed.size / cfg.sample_rate),
        "n_segments": int(segments.shape[0]),
    }
    return segments, info


def preprocess_file(path: str | os.PathLike, cfg: AudioConfig) -> tuple[np.ndarray, dict]:
    y, sr = read_audio(path)
    return preprocess_signal(y, sr, cfg)


def preprocess_bytes(data: bytes, filename: str, cfg: AudioConfig) -> tuple[np.ndarray, dict, np.ndarray, int]:
    """For uploads: also return the raw mono signal and rate so the app can show the waveform."""
    y, sr = read_audio_bytes(data, filename)
    segments, info = preprocess_signal(y, sr, cfg)
    return segments, info, to_mono(y), sr
