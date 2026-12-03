"""SVM and CNN training, saving, loading, evaluation and inference on synthetic data.

These are technical tests of the pipeline, not measurements of detection performance.
"""
import json

import pytest

from src.dataset import load_protocol
from src.experiment import evaluate, summarize_results
from src.inference import Detector, list_models


def test_svm_save_load_and_predict(trained_svm, synthetic_root):
    assert trained_svm.exists() and trained_svm.with_suffix(".json").exists()
    detector = Detector.load(trained_svm)
    assert detector.model_type == "svm"
    ev = load_protocol(synthetic_root, "eval")
    result = detector.predict_file(ev[0].path)
    assert set(result) >= {"label", "label_name", "confidence", "p_real", "p_fake", "segment_probs"}
    assert result["p_real"] + result["p_fake"] == pytest.approx(1.0)
    assert result["confidence"] == pytest.approx(max(result["p_real"], result["p_fake"]))
    assert result["label_name"] in ("REAL", "AI-GENERATED")
    assert len(result["segment_probs"]) == result["info"]["n_segments"]
    again = Detector.load(trained_svm).predict_file(ev[0].path)
    assert again["p_fake"] == pytest.approx(result["p_fake"])


def test_list_models(trained_svm):
    models = list_models(trained_svm.parent)
    assert [m.name for m in models] == ["svm_mel_original"]
    assert models[0].model_type == "svm" and models[0].representation == "mel"


def test_evaluate_writes_results(trained_svm, synthetic_root, tmp_path):
    ev = load_protocol(synthetic_root, "eval")
    metrics = evaluate(trained_svm, ev, "eval", results_dir=tmp_path, log=lambda *a: None)
    out = tmp_path / "svm_mel_original" / "eval"
    for name in ("metrics.json", "scores.csv", "confusion_matrix.png", "roc.png"):
        assert (out / name).exists()
    rec = metrics["recording_level"]
    assert rec["n"] == len(ev)
    assert metrics["segment_level"]["n"] >= rec["n"]
    assert 0 <= rec["eer"] <= 1
    assert sum(map(sum, rec["confusion_matrix"])) == len(ev)
    assert set(metrics["per_attack_eer"]) <= {f"A{i:02d}" for i in range(7, 20)}
    rows = summarize_results(tmp_path, "eval", log=lambda *a: None)
    assert rows[0]["name"] == "svm_mel_original"
    assert (tmp_path / "summary_eval.md").exists() and (tmp_path / "summary_eval.csv").exists()
    assert json.loads((out / "metrics.json").read_text())["model"] == "svm_mel_original"
