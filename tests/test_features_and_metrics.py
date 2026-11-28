import numpy as np
import pytest

from src.evaluation import aggregate_by_recording, classification_metrics, compute_eer, per_attack_eer
from src.features import band_energies, extract_features, feature_names, glcm_features


def test_glcm_known_patterns():
    constant = np.full((32, 32), 0.5, np.float32)
    g = glcm_features(constant)
    assert g["glcm_energy_time_d1"] == pytest.approx(1.0)
    assert g["glcm_contrast_time_d1"] == pytest.approx(0.0)
    assert g["glcm_homogeneity_freq_d1"] == pytest.approx(1.0)

    stripes = np.tile([0.0, 1.0], (32, 16)).astype(np.float32)  # alternates along time (columns)
    g = glcm_features(stripes)
    assert g["glcm_contrast_time_d1"] > 100
    assert g["glcm_contrast_freq_d1"] == pytest.approx(0.0)
    assert g["glcm_contrast_time_d2"] == pytest.approx(0.0)
    assert g["glcm_correlation_time_d1"] == pytest.approx(-1.0)


def test_band_energies():
    img = np.zeros((128, 10), np.float32)
    img[:4] = 1.0
    mean, std = band_energies(img, 32)
    assert mean.shape == (32,) and mean[0] == pytest.approx(1.0) and mean[1:].sum() == 0
    assert np.all(std == 0)


def test_feature_vector():
    img = np.random.default_rng(0).random((128, 401)).astype(np.float32)
    vec = extract_features(img)
    assert vec.shape == (len(feature_names()),) == (90,)
    assert np.all(np.isfinite(vec))
    assert np.all(np.isfinite(extract_features(np.zeros((128, 401), np.float32))))


def test_eer_extremes_and_known_value():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert compute_eer(labels, [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])[0] == 0.0
    assert compute_eer(labels, [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1])[0] == 1.0
    # One real scores above one fake: at threshold 0.5 one of four on each side is wrong.
    eer, thr = compute_eer(labels, [0.1, 0.2, 0.3, 0.55, 0.45, 0.7, 0.8, 0.9])
    assert eer == pytest.approx(0.25)
    assert 0.45 <= thr <= 0.55


def test_eer_random_scores_near_half():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 20000)
    assert compute_eer(labels, rng.random(20000))[0] == pytest.approx(0.5, abs=0.02)


def test_eer_matches_roc_crossing():
    from sklearn.metrics import roc_curve
    rng = np.random.default_rng(1)
    labels = np.r_[np.zeros(500), np.ones(4500)].astype(int)
    scores = np.r_[rng.normal(0, 1, 500), rng.normal(1.5, 1, 4500)]
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    assert compute_eer(labels, scores)[0] == pytest.approx((fpr[i] + 1 - tpr[i]) / 2, abs=2e-3)


def test_eer_requires_both_classes():
    with pytest.raises(ValueError):
        compute_eer([1, 1], [0.2, 0.3])


def test_aggregate_by_recording_keeps_order():
    ids, scores = aggregate_by_recording([0.2, 0.4, 0.9, 0.1, 0.3], ["b", "b", "a", "c", "c"])
    assert ids.tolist() == ["b", "a", "c"]
    np.testing.assert_allclose(scores, [0.3, 0.9, 0.2])


def test_classification_metrics():
    m = classification_metrics([0, 0, 1, 1, 1], [0.2, 0.7, 0.9, 0.6, 0.4])
    assert m["confusion_matrix"] == [[1, 1], [1, 2]]
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx((0.5 + 2 / 3) / 2)


def test_per_attack_eer():
    labels = np.array([0, 0, 1, 1, 1, 1])
    attacks = np.array(["-", "-", "A07", "A07", "A08", "A08"])
    out = per_attack_eer(labels, [0.1, 0.2, 0.9, 0.8, 0.05, 0.02], attacks)
    assert out["A07"] == 0.0 and out["A08"] == 1.0
