"""Image-processing operations applied to spectrogram images.

All inputs are float images in [0, 1] (see spectrogram.py). Every operation except
`standardize` returns an image in [0, 1]; `standardize` returns a zero-mean,
unit-variance image, so it is always the last step of a chain.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import exposure

from config import ProcessingConfig


def to_unit_range(img: np.ndarray) -> np.ndarray:
    lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-12:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - lo) / (hi - lo)).astype(np.float32)


def standardize(img: np.ndarray) -> np.ndarray:
    """Per-image standardisation: removes differences in overall loudness and contrast between recordings."""
    std = float(img.std())
    return ((img - img.mean()) / (std if std > 1e-8 else 1.0)).astype(np.float32)


def histogram_equalization(img: np.ndarray, nbins: int = 256) -> np.ndarray:
    return exposure.equalize_hist(np.clip(img, 0, 1), nbins=nbins).astype(np.float32)


def clahe(img: np.ndarray, clip_limit: float = 0.01, kernel_size=None) -> np.ndarray:
    return exposure.equalize_adapthist(
        np.clip(img, 0, 1), kernel_size=kernel_size, clip_limit=clip_limit
    ).astype(np.float32)


def gaussian_filter(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return ndimage.gaussian_filter(img, sigma=sigma, mode="nearest").astype(np.float32)


def median_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    return ndimage.median_filter(img, size=size, mode="nearest").astype(np.float32)


def sobel_components(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradients along time (axis 1) and frequency (axis 0).

    Horizontal harmonics produce strong frequency gradients; onsets and
    frame-level discontinuities produce strong time gradients.
    """
    g_time = ndimage.sobel(img, axis=1, mode="nearest")
    g_freq = ndimage.sobel(img, axis=0, mode="nearest")
    return g_time.astype(np.float32), g_freq.astype(np.float32)


def sobel_magnitude(img: np.ndarray) -> np.ndarray:
    g_time, g_freq = sobel_components(img)
    # The largest possible Sobel response on a [0, 1] image is 4 per axis.
    return np.clip(np.hypot(g_time, g_freq) / (4 * np.sqrt(2)), 0, 1).astype(np.float32)


OPERATIONS = {
    "standardize": lambda img, c: standardize(img),
    "histeq": lambda img, c: histogram_equalization(img),
    "clahe": lambda img, c: clahe(img, c.clahe_clip_limit, c.clahe_kernel_size),
    "gaussian": lambda img, c: gaussian_filter(img, c.gaussian_sigma),
    "median": lambda img, c: median_filter(img, c.median_size),
    "sobel": lambda img, c: sobel_magnitude(img),
}

# Named chains used in experiments. "enhanced" is the processed variant of Experiment 2:
# median filtering removes isolated noise pixels, CLAHE evens out local contrast between
# quiet and loud regions, and standardisation removes the remaining per-recording offset.
CHAINS: dict[str, list[str]] = {
    "original": [],
    "standardized": ["standardize"],
    "histeq": ["histeq"],
    "clahe": ["clahe"],
    "gaussian": ["gaussian"],
    "median": ["median"],
    "sobel": ["sobel"],
    "enhanced": ["median", "clahe", "standardize"],
}


def chain_steps(chain: str) -> list[str]:
    if chain in CHAINS:
        return CHAINS[chain]
    steps = [s for s in chain.split("+") if s]
    unknown = [s for s in steps if s not in OPERATIONS]
    if unknown:
        raise ValueError(f"Unknown processing step(s) {unknown}. Known chains: {list(CHAINS)}; steps: {list(OPERATIONS)}")
    if "standardize" in steps[:-1]:
        raise ValueError("'standardize' must be the last step of a chain.")
    return steps


def apply_chain(img: np.ndarray, cfg: ProcessingConfig) -> np.ndarray:
    """Apply a named chain (e.g. "enhanced") or a "+"-joined list of steps (e.g. "median+clahe")."""
    out = img.astype(np.float32)
    for step in chain_steps(cfg.chain):
        out = OPERATIONS[step](out, cfg)
    return out


def apply_chain_batch(images: np.ndarray, cfg: ProcessingConfig) -> np.ndarray:
    if not chain_steps(cfg.chain):
        return images.astype(np.float32)
    return np.stack([apply_chain(img, cfg) for img in images])


def demo_variants(img: np.ndarray, cfg: ProcessingConfig | None = None) -> dict[str, np.ndarray]:
    """Every individual operation applied to the same image, for side-by-side display."""
    cfg = cfg or ProcessingConfig()
    return {
        "Original": img,
        "Standardised": standardize(img),
        "Histogram equalisation": histogram_equalization(img),
        "CLAHE": clahe(img, cfg.clahe_clip_limit, cfg.clahe_kernel_size),
        f"Gaussian filter (sigma={cfg.gaussian_sigma:g})": gaussian_filter(img, cfg.gaussian_sigma),
        f"Median filter ({cfg.median_size}x{cfg.median_size})": median_filter(img, cfg.median_size),
        "Sobel edge magnitude": sobel_magnitude(img),
        "Enhanced chain (median, CLAHE, standardise)": apply_chain(img, ProcessingConfig(chain="enhanced")),
    }


def spec_augment(img: np.ndarray, rng: np.random.Generator, time_mask: int, freq_mask: int,
                 num_masks: int = 2) -> np.ndarray:
    """Random time and frequency masking (SpecAugment). Masked areas take the image mean."""
    out = img.copy()
    n_freq, n_time = out.shape
    fill = float(out.mean())
    for _ in range(num_masks):
        if freq_mask > 0:
            w = int(rng.integers(0, min(freq_mask, n_freq) + 1))
            f0 = int(rng.integers(0, n_freq - w + 1))
            out[f0:f0 + w, :] = fill
        if time_mask > 0:
            w = int(rng.integers(0, min(time_mask, n_time) + 1))
            t0 = int(rng.integers(0, n_time - w + 1))
            out[:, t0:t0 + w] = fill
    return out
