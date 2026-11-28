"""Metrics for real (0) vs AI-generated (1) classification.

Scores are always P(fake): higher means more likely AI-generated. Precision,
recall and F1 treat the fake class as positive, as in the proposal.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_curve)

from config import FAKE, REAL


def compute_eer(labels, scores) -> tuple[float, float]:
    """Equal error rate and the threshold where it occurs.

    False acceptance: fake recording with score below the threshold (passes as real).
    False rejection: real recording with score at or above the threshold (flagged as fake).
    Follows the ASVspoof reference implementation: sweep every observed score as a
    threshold and take the point where the two error rates are closest, averaging them.
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    real, fake = scores[labels == REAL], scores[labels == FAKE]
    if real.size == 0 or fake.size == 0:
        raise ValueError("EER needs at least one real and one fake score.")

    thresholds = np.concatenate([np.unique(scores), [np.inf]])
    real_sorted, fake_sorted = np.sort(real), np.sort(fake)
    frr = 1.0 - np.searchsorted(real_sorted, thresholds, side="left") / real.size
    far = np.searchsorted(fake_sorted, thresholds, side="left") / fake.size
    i = int(np.argmin(np.abs(frr - far)))
    eer = float((frr[i] + far[i]) / 2)
    threshold = float(thresholds[i]) if np.isfinite(thresholds[i]) else float(scores.max())
    return eer, threshold


def aggregate_by_recording(segment_scores, group_ids) -> tuple[np.ndarray, np.ndarray]:
    """Average segment scores of the same recording. Returns (unique ids in first-seen order, scores)."""
    group_ids = np.asarray(group_ids)
    segment_scores = np.asarray(segment_scores, dtype=np.float64)
    _, first, inverse = np.unique(group_ids, return_index=True, return_inverse=True)
    sums = np.bincount(inverse, weights=segment_scores)
    counts = np.bincount(inverse)
    order = np.argsort(first)
    return group_ids[first[order]], (sums / counts)[order]


def classification_metrics(labels, scores, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= threshold).astype(int)
    eer, eer_threshold = compute_eer(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=FAKE)
    return {
        "n": int(labels.size),
        "n_real": int((labels == REAL).sum()),
        "n_fake": int((labels == FAKE).sum()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "precision": float(precision_score(labels, pred, pos_label=FAKE, zero_division=0)),
        "recall": float(recall_score(labels, pred, pos_label=FAKE, zero_division=0)),
        "f1": float(f1_score(labels, pred, pos_label=FAKE, zero_division=0)),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "roc_auc": float(auc(fpr, tpr)),
        "confusion_matrix": confusion_matrix(labels, pred, labels=[REAL, FAKE]).tolist(),
        "classification_report": classification_report(
            labels, pred, labels=[REAL, FAKE], target_names=["real", "fake"], output_dict=True, zero_division=0),
    }


def per_attack_eer(labels, scores, attacks) -> dict[str, float]:
    """EER of all real recordings against each attack system separately (A01-A19 in ASVspoof)."""
    labels, scores, attacks = np.asarray(labels), np.asarray(scores), np.asarray(attacks)
    real = labels == REAL
    out = {}
    for attack in sorted(set(attacks[labels == FAKE])):
        mask = real | ((labels == FAKE) & (attacks == attack))
        out[str(attack)] = compute_eer(labels[mask], scores[mask])[0]
    return out


def roc_points(labels, scores) -> dict:
    fpr, tpr, _ = roc_curve(np.asarray(labels).astype(int), np.asarray(scores), pos_label=FAKE)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(auc(fpr, tpr))}
