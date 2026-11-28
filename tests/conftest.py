import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.synthetic_data import make_synthetic_asvspoof, speech_like  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("asvspoof")
    return make_synthetic_asvspoof(root, {"train": (16, 32), "dev": (10, 20), "eval": (10, 20)}, seed=1)


@pytest.fixture(scope="session")
def trained_svm(synthetic_root, tmp_path_factory):
    from config import AudioConfig, ProcessingConfig, SpectrogramConfig
    from src.experiment import train_svm

    models = tmp_path_factory.mktemp("models")
    path = train_svm(synthetic_root, "svm_mel_original", AudioConfig(), SpectrogramConfig(), ProcessingConfig(),
                     grid={"C": [1.0], "gamma": ["scale"]}, n_jobs=1, models_dir=models, log=lambda *a: None)
    return path


@pytest.fixture
def speech_wav(tmp_path):
    rng = np.random.default_rng(0)
    y = speech_like(rng, 3.0, fake=False)
    path = tmp_path / "speech.wav"
    wavfile.write(path, 16000, (y * 32767).astype(np.int16))
    return path
