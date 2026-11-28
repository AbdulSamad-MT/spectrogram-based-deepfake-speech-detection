"""SVM baseline on hand-crafted spectrogram features.

Hyperparameters are chosen by recording-level EER on the development set. The
SVM decision values are then mapped to probabilities with Platt scaling fitted
on the same development scores, so the evaluation set is never touched.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import SEED, AudioConfig, ProcessingConfig, SpectrogramConfig
from src.audio_processing import AudioError
from src.evaluation import aggregate_by_recording, compute_eer
from src.features import extract_features_batch
from src.pipeline import SpectrogramCache, file_to_images

DEFAULT_GRID = {"C": [0.1, 1.0, 10.0], "gamma": ["scale"]}


class SVMDetector:
    def __init__(self, C: float = 1.0, gamma="scale", kernel: str = "rbf"):
        self.params = {"C": C, "gamma": gamma, "kernel": kernel}
        self.pipeline = None
        self.calibrator = None
        self.search_results: list[dict] = []

    def _build(self, C, gamma, kernel):
        return make_pipeline(StandardScaler(),
                             SVC(C=C, gamma=gamma, kernel=kernel, class_weight="balanced", random_state=SEED))

    def fit(self, X_train, y_train, X_dev, y_dev, dev_groups, grid: dict | None = None, log=print):
        grid = grid or DEFAULT_GRID
        dev_groups = np.asarray(dev_groups)
        best = None
        for C, gamma in itertools.product(grid["C"], grid["gamma"]):
            t0 = time.time()
            model = self._build(C, gamma, self.params["kernel"]).fit(X_train, y_train)
            dev_scores = model.decision_function(X_dev)
            ids, rec_scores = aggregate_by_recording(dev_scores, dev_groups)
            rec_labels = _labels_by_recording(y_dev, dev_groups, ids)
            eer, _ = compute_eer(rec_labels, rec_scores)
            self.search_results.append({"C": C, "gamma": gamma, "dev_eer": eer, "seconds": time.time() - t0})
            log(f"  SVM C={C} gamma={gamma}: dev EER {eer:.2%} ({time.time() - t0:.1f}s)")
            if best is None or eer < best[0]:
                best = (eer, C, gamma, model, dev_scores)
        _, C, gamma, model, dev_scores = best
        self.params.update(C=C, gamma=gamma)
        self.pipeline = model
        # Platt scaling on segment-level dev decision values.
        self.calibrator = LogisticRegression(class_weight="balanced").fit(dev_scores.reshape(-1, 1), y_dev)
        return self

    def decision_function(self, X) -> np.ndarray:
        return self.pipeline.decision_function(X)

    def predict_proba(self, X) -> np.ndarray:
        """P(fake) for each row."""
        if self.pipeline is None:
            raise RuntimeError("SVMDetector has not been trained.")
        d = self.decision_function(np.atleast_2d(X)).reshape(-1, 1)
        return self.calibrator.predict_proba(d)[:, 1]


def _labels_by_recording(segment_labels, groups, ids):
    lookup = dict(zip(np.asarray(groups), np.asarray(segment_labels)))
    return np.array([lookup[i] for i in ids])


def _features_for(utt, audio_cfg, spec_cfg, proc_cfg, cache_root):
    cache = SpectrogramCache(cache_root, audio_cfg, spec_cfg) if cache_root else None
    try:
        images = file_to_images(utt.path, audio_cfg, spec_cfg, proc_cfg, cache, utt.utt_id)
    except AudioError as exc:
        return utt.utt_id, None, str(exc)
    return utt.utt_id, extract_features_batch(images, proc_cfg.glcm_levels), None


def extract_dataset_features(utts, audio_cfg: AudioConfig, spec_cfg: SpectrogramConfig, proc_cfg: ProcessingConfig,
                             cache_root=None, n_jobs: int = -1, log=print):
    """Segment-level feature matrix for a list of utterances.

    Returns X, y, groups (utterance id per row), attacks (per row) and a list of
    (utt_id, reason) for recordings that could not be processed.
    """
    results = Parallel(n_jobs=n_jobs, batch_size=16)(
        delayed(_features_for)(u, audio_cfg, spec_cfg, proc_cfg, cache_root) for u in utts)
    X, y, groups, attacks, failed = [], [], [], [], []
    for u, (utt_id, feats, err) in zip(utts, results):
        if feats is None:
            failed.append((utt_id, err))
            continue
        X.append(feats)
        y.extend([u.label] * len(feats))
        groups.extend([utt_id] * len(feats))
        attacks.extend([u.attack] * len(feats))
    if failed:
        log(f"  skipped {len(failed)} unreadable/silent recordings, e.g. {failed[0]}")
    if not X:
        raise RuntimeError("No usable recordings.")
    return np.concatenate(X), np.asarray(y), np.asarray(groups), np.asarray(attacks), failed
