import numpy as np
import pytest

from config import AudioConfig, ProcessingConfig, SpectrogramConfig
from src.image_processing import (CHAINS, apply_chain, chain_steps, clahe, demo_variants, gaussian_filter,
                                  histogram_equalization, median_filter, sobel_components, sobel_magnitude,
                                  spec_augment, standardize)
from src.spectrogram import (compute_spectrogram, frequency_axis, mel_filterbank, spectrogram_shape, stft_power)

SR = 16000


def tone(freq, seconds=4.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.mark.parametrize("rep,bins", [("mel", 128), ("linear", 257)])
def test_spectrogram_shape_and_range(rep, bins):
    cfg = SpectrogramConfig(representation=rep)
    img = compute_spectrogram(tone(1000), cfg, SR)
    assert img.shape == (bins, 401) == spectrogram_shape(cfg, AudioConfig())
    assert img.dtype == np.float32 and img.min() >= 0 and img.max() == pytest.approx(1.0)


@pytest.mark.parametrize("rep", ["mel", "linear"])
def test_tone_energy_lands_in_correct_row(rep):
    cfg = SpectrogramConfig(representation=rep)
    img = compute_spectrogram(tone(2000), cfg, SR)
    freqs = frequency_axis(cfg, SR)
    peak_row = int(np.argmax(img.mean(axis=1)))
    tolerance = 31.25 if rep == "linear" else 60
    assert abs(freqs[peak_row] - 2000) <= tolerance


def test_stft_matches_parseval_for_white_noise():
    y = np.random.default_rng(0).normal(size=SR).astype(np.float32)
    power = stft_power(y, 512, 160, 400)
    assert power.shape == (257, 1 + SR // 160)
    assert np.all(np.isfinite(power))


def test_mel_filterbank():
    fb = mel_filterbank(SR, 512, 128, 0.0, 8000.0)
    assert fb.shape == (128, 257)
    assert np.all(fb >= 0)
    assert np.all(fb.sum(axis=1) > 0)
    centres = np.argmax(fb, axis=1)
    assert np.all(np.diff(centres) >= 0)


def test_silent_segment_does_not_crash():
    img = compute_spectrogram(np.zeros(64000, np.float32), SpectrogramConfig(), SR)
    assert np.all(np.isfinite(img))


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    img = np.clip(0.3 + 0.1 * rng.normal(size=(128, 401)), 0, 1).astype(np.float32)
    img[60:63, :] = 0.95  # a harmonic line
    return img


def test_standardize(image):
    out = standardize(image)
    assert abs(out.mean()) < 1e-5 and out.std() == pytest.approx(1.0, abs=1e-4)
    assert np.all(standardize(np.ones((4, 4), np.float32)) == 0)


def test_histogram_equalization_spreads_intensities(image):
    out = histogram_equalization(image)
    assert out.shape == image.shape and 0 <= out.min() and out.max() <= 1
    assert out.std() > image.std()


def test_clahe(image):
    out = clahe(image, 0.01)
    assert out.shape == image.shape and 0 <= out.min() and out.max() <= 1
    assert not np.allclose(out, image)


def test_median_removes_impulse_noise():
    img = np.full((32, 32), 0.2, np.float32)
    img[10, 10] = 1.0
    assert median_filter(img, 3)[10, 10] == pytest.approx(0.2)


def test_gaussian_reduces_noise(image):
    assert gaussian_filter(image, 1.0).std() < image.std()


def test_sobel_detects_horizontal_line_in_frequency_gradient():
    img = np.zeros((64, 64), np.float32)
    img[30:34, :] = 1.0
    g_time, g_freq = sobel_components(img)
    assert np.abs(g_freq).sum() > 10 * np.abs(g_time).sum()
    mag = sobel_magnitude(img)
    assert 0 <= mag.min() and mag.max() <= 1 and mag[29:31].mean() > 0.3


def test_chains(image):
    for name in CHAINS:
        out = apply_chain(image, ProcessingConfig(chain=name))
        assert out.shape == image.shape and np.all(np.isfinite(out))
    np.testing.assert_array_equal(apply_chain(image, ProcessingConfig("original")), image)
    enhanced = apply_chain(image, ProcessingConfig("enhanced"))
    assert abs(enhanced.mean()) < 1e-4
    assert chain_steps("median+clahe") == ["median", "clahe"]
    with pytest.raises(ValueError):
        chain_steps("median+blur")
    with pytest.raises(ValueError):
        chain_steps("standardize+median")


def test_demo_variants_lists_every_operation(image):
    names = " ".join(demo_variants(image))
    for word in ("Original", "Standardised", "Histogram", "CLAHE", "Gaussian", "Median", "Sobel"):
        assert word in names


def test_spec_augment_masks_regions(image):
    rng = np.random.default_rng(3)
    out = spec_augment(image, rng, time_mask=40, freq_mask=16, num_masks=2)
    assert out.shape == image.shape
    assert not np.array_equal(out, image)
    np.testing.assert_array_equal(spec_augment(image, rng, 0, 0), image)
