"""STFT-based log-mel and linear-frequency spectrogram images.

Images are float32 in [0, 1] with shape (frequency bins, time frames); row 0 is the
lowest frequency, so plots should use origin="lower".
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from config import AudioConfig, SpectrogramConfig


def hz_to_mel(f):
    # Slaney mel scale (linear below 1 kHz, logarithmic above), matching librosa's default.
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    freqs = f_sp * m
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)


@lru_cache(maxsize=8)
def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Triangular mel filters with area normalisation, shape (n_mels, n_fft // 2 + 1)."""
    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_points = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_points)
    ramps = mel_points[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_points[2:n_mels + 2] - mel_points[:n_mels]))[:, None]
    return weights.astype(np.float32)


@lru_cache(maxsize=8)
def _window(n_fft: int, win_length: int) -> np.ndarray:
    # Periodic Hann window, zero-padded and centred inside the FFT frame.
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win_length) / win_length)
    pad = (n_fft - win_length) // 2
    return np.pad(win, (pad, n_fft - win_length - pad)).astype(np.float32)


def stft_power(y: np.ndarray, n_fft: int, hop_length: int, win_length: int) -> np.ndarray:
    """Power spectrogram |STFT|^2 with centred, reflect-padded frames. Shape (n_fft//2 + 1, frames)."""
    if win_length > n_fft:
        raise ValueError("win_length must not exceed n_fft")
    y = np.pad(y.astype(np.float32), n_fft // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop_length]
    spec = np.fft.rfft(frames * _window(n_fft, win_length), axis=1)
    return (spec.real ** 2 + spec.imag ** 2).T.astype(np.float32)


def power_to_unit_db(power: np.ndarray, top_db: float) -> np.ndarray:
    """Convert power to dB relative to the image maximum, clip at -top_db and scale to [0, 1]."""
    db = 10.0 * np.log10(np.maximum(power, 1e-10))
    db -= db.max()
    db = np.maximum(db, -top_db)
    return ((db + top_db) / top_db).astype(np.float32)


def compute_spectrogram(segment: np.ndarray, spec_cfg: SpectrogramConfig, sample_rate: int) -> np.ndarray:
    power = stft_power(segment, spec_cfg.n_fft, spec_cfg.hop_length, spec_cfg.win_length)
    if spec_cfg.representation == "mel":
        fmax = spec_cfg.fmax or sample_rate / 2
        power = mel_filterbank(sample_rate, spec_cfg.n_fft, spec_cfg.n_mels, float(spec_cfg.fmin), float(fmax)) @ power
    return power_to_unit_db(power, spec_cfg.top_db)


def compute_spectrograms(segments: np.ndarray, spec_cfg: SpectrogramConfig, sample_rate: int) -> np.ndarray:
    """Spectrogram for each row of `segments`. Returns (n_segments, n_bins, n_frames)."""
    return np.stack([compute_spectrogram(s, spec_cfg, sample_rate) for s in segments])


def spectrogram_shape(spec_cfg: SpectrogramConfig, audio_cfg: AudioConfig) -> tuple[int, int]:
    return spec_cfg.n_bins, 1 + audio_cfg.segment_samples // spec_cfg.hop_length


def frequency_axis(spec_cfg: SpectrogramConfig, sample_rate: int) -> np.ndarray:
    """Centre frequency in Hz of every image row, for axis labels and band analysis."""
    if spec_cfg.representation == "linear":
        return np.linspace(0, sample_rate / 2, spec_cfg.n_fft // 2 + 1)
    fmax = spec_cfg.fmax or sample_rate / 2
    return mel_to_hz(np.linspace(hz_to_mel(spec_cfg.fmin), hz_to_mel(fmax), spec_cfg.n_mels + 2))[1:-1]
