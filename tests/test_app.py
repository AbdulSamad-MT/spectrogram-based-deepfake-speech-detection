"""Runs every page of app.py against a Streamlit stub, with and without models and results."""
import runpy
import shutil
import sys

import numpy as np
import pytest
from scipy.io import wavfile

import config  # noqa: E402
ROOT = config.PROJECT_ROOT
from tests.streamlit_stub import StreamlitStub, Upload

PAGES = ["Home", "Audio detection", "Image processing", "Spectrogram analysis", "Model performance", "About"]


@pytest.fixture
def run_app(tmp_path, monkeypatch):
    dirs = {"MODELS_DIR": tmp_path / "models", "RESULTS_DIR": tmp_path / "results",
            "ANALYSIS_DIR": tmp_path / "results" / "analysis"}
    for k, v in dirs.items():
        monkeypatch.setattr(config, k, v)

    def run(page, upload=None, choices=None):
        st = StreamlitStub()
        st.choices = {"Page": page, **(choices or {})}
        st.upload = Upload(upload) if upload else None
        monkeypatch.setitem(sys.modules, "streamlit", st)
        runpy.run_path(str(ROOT / "app.py"), run_name="app")
        return st

    run.dirs = dirs
    return run


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_without_models_or_results(run_app, page):
    st = run_app(page)
    assert st.count("error") == 0


def test_detection_without_model_shows_no_prediction(run_app, speech_wav):
    st = run_app("Audio detection", upload=speech_wav)
    assert st.count("pyplot") == 3  # waveform, original and processed spectrogram
    assert "No trained model" in st.texts("warning")
    assert "Prediction" not in st.texts("success", "error")


def test_detection_with_svm_model(run_app, trained_svm, speech_wav):
    models = run_app.dirs["MODELS_DIR"]
    models.mkdir()
    for f in trained_svm.parent.iterdir():
        shutil.copy(f, models)
    st = run_app("Audio detection", upload=speech_wav)
    result_text = st.texts("success", "error")
    assert "Prediction" in result_text and "Confidence" in result_text
    assert any(lbl in result_text for lbl in ("REAL", "AI-GENERATED"))
    assert "P(real)" in st.texts("metric") and "P(AI-generated)" in st.texts("metric")


def test_silent_upload_is_rejected(run_app, tmp_path):
    path = tmp_path / "silence.wav"
    wavfile.write(path, 16000, np.zeros(32000, np.int16))
    st = run_app("Audio detection", upload=path)
    assert "silent" in st.texts("error")


def test_image_processing_page(run_app, speech_wav):
    st = run_app("Image processing", upload=speech_wav, choices={"Representation": "linear"})
    assert st.count("pyplot") == 1 and st.count("dataframe") == 1
    assert st.count("error") == 0


def test_performance_and_analysis_pages_with_results(run_app, trained_svm, synthetic_root):
    from src.dataset import load_protocol
    from src.experiment import evaluate, summarize_results
    import analyze

    results = run_app.dirs["RESULTS_DIR"]
    evaluate(trained_svm, load_protocol(synthetic_root, "eval"), "eval", results_dir=results, log=lambda *a: None)
    summarize_results(results, "eval", log=lambda *a: None)
    st = run_app("Model performance")
    assert st.count("error") == 0 and st.count("image") >= 3 and st.count("dataframe") >= 2

    analyze.main(["--data-root", str(synthetic_root), "--per-class", "8", "--out-dir", str(run_app.dirs["ANALYSIS_DIR"])])
    for rep in ("mel", "linear"):
        st = run_app("Spectrogram analysis", choices={"Representation": rep})
        assert st.count("error") == 0 and st.count("image") >= 8
