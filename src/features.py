"""Hand-crafted spectrogram features for the SVM baseline.

Per image: GLCM texture (contrast, correlation, energy, homogeneity), mean and
standard deviation of energy in frequency bands, and a few global statistics
(spectral centroid, high/low band ratio, temporal flux, Sobel gradient energy).
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from skimage.feature import graycomatrix, graycoprops

from src.image_processing import sobel_components, to_unit_range

GLCM_PROPS = ("contrast", "correlation", "energy", "homogeneity")
# Angle 0 compares neighbours along time, pi/2 along frequency.
GLCM_ANGLES = {"time": 0.0, "freq": np.pi / 2}
GLCM_DISTANCES = (1, 2)
N_BANDS = 32


def quantize(img: np.ndarray, levels: int) -> np.ndarray:
    unit = to_unit_range(img)
    return np.minimum((unit * levels).astype(np.uint8), levels - 1)


def glcm_features(img: np.ndarray, levels: int = 32) -> dict[str, float]:
    q = quantize(img, levels)
    glcm = graycomatrix(q, distances=list(GLCM_DISTANCES), angles=list(GLCM_ANGLES.values()),
                        levels=levels, symmetric=True, normed=True)
    out = {}
    for prop in GLCM_PROPS:
        values = graycoprops(glcm, prop)  # (distances, angles)
        for di, d in enumerate(GLCM_DISTANCES):
            for ai, name in enumerate(GLCM_ANGLES):
                v = float(values[di, ai])
                # A constant image has undefined correlation; skimage returns 1 or NaN depending on version.
                out[f"glcm_{prop}_{name}_d{d}"] = 0.0 if not np.isfinite(v) else v
    return out


def band_energies(img: np.ndarray, n_bands: int = N_BANDS) -> tuple[np.ndarray, np.ndarray]:
    """Mean and temporal std of intensity in `n_bands` equal groups of image rows (low to high)."""
    groups = np.array_split(np.arange(img.shape[0]), n_bands)
    band_tracks = np.stack([img[g].mean(axis=0) for g in groups])  # (bands, time)
    return band_tracks.mean(axis=1), band_tracks.std(axis=1)


def global_statistics(img: np.ndarray) -> dict[str, float]:
    unit = to_unit_range(img)
    rows = np.arange(img.shape[0], dtype=np.float32)[:, None]
    weight = unit.sum(axis=0) + 1e-8
    centroid = (unit * rows).sum(axis=0) / weight / max(img.shape[0] - 1, 1)
    quarter = max(img.shape[0] // 4, 1)
    low, high = unit[:quarter].mean(), unit[-quarter:].mean()
    flux = np.abs(np.diff(unit, axis=1)).mean() if img.shape[1] > 1 else 0.0
    g_time, g_freq = sobel_components(unit)
    flat = unit.ravel()
    return {
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "skew": float(np.nan_to_num(stats.skew(flat))),
        "kurtosis": float(np.nan_to_num(stats.kurtosis(flat))),
        "centroid_mean": float(centroid.mean()),
        "centroid_std": float(centroid.std()),
        "high_low_ratio": float(high / (low + 1e-6)),
        "temporal_flux": float(flux),
        "sobel_time_energy": float(np.abs(g_time).mean()),
        "sobel_freq_energy": float(np.abs(g_freq).mean()),
    }


def feature_names(n_bands: int = N_BANDS) -> list[str]:
    names = [f"glcm_{p}_{a}_d{d}" for p in GLCM_PROPS for d in GLCM_DISTANCES for a in GLCM_ANGLES]
    names += [f"band{i:02d}_mean" for i in range(n_bands)]
    names += [f"band{i:02d}_std" for i in range(n_bands)]
    names += list(global_statistics(np.zeros((8, 8), dtype=np.float32)).keys())
    return names


def extract_features(img: np.ndarray, levels: int = 32, n_bands: int = N_BANDS) -> np.ndarray:
    glcm = glcm_features(img, levels)
    band_mean, band_std = band_energies(img, n_bands)
    stats_ = global_statistics(img)
    vec = [glcm[k] for k in feature_names(n_bands)[:len(glcm)]]
    vec += list(band_mean) + list(band_std) + list(stats_.values())
    return np.asarray(vec, dtype=np.float32)


def extract_features_batch(images: np.ndarray, levels: int = 32) -> np.ndarray:
    return np.stack([extract_features(img, levels) for img in images])
