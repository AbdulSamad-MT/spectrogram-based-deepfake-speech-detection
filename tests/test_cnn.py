"""CNN tests. Skipped when PyTorch is not installed. Synthetic data: technical checks only."""
import numpy as np
import pytest

from src.dataset import load_protocol
from src.experiment import evaluate
from src.inference import Detector

torch = pytest.importorskip("torch", reason="PyTorch not installed; CNN tests skipped")


@pytest.mark.parametrize("bins", [128, 257])
def test_cnn_forward_shapes(bins):
    from src.cnn_model import build_model
    model = build_model("cnn").eval()
    out = model(torch.zeros(3, 1, bins, 401))
    assert out.shape == (3,)


def test_cnn_train_save_load_predict(synthetic_root, tmp_path):
    from config import AudioConfig, ProcessingConfig, SpectrogramConfig, TrainConfig
    from src.experiment import train_cnn_model

    cfg = TrainConfig(epochs=2, batch_size=8, num_workers=0, patience=5)
    path = train_cnn_model(synthetic_root, "cnn_test", AudioConfig(), SpectrogramConfig(),
                           ProcessingConfig("enhanced"), cfg, models_dir=tmp_path, results_dir=tmp_path,
                           log=lambda *a: None)
    assert path.exists() and (tmp_path / "cnn_test" / "training_history.png").exists()
    detector = Detector.load(path)
    ev = load_protocol(synthetic_root, "eval")
    result = detector.predict_file(ev[0].path)
    assert 0 <= result["p_fake"] <= 1
    metrics = evaluate(path, ev, "eval", results_dir=tmp_path, log=lambda *a: None)
    assert np.isfinite(metrics["recording_level"]["eer"])
