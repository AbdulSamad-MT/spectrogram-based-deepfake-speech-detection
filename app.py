"""Streamlit interface: streamlit run app.py"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config import (ANALYSIS_DIR, MODELS_DIR, RESULTS_DIR, AudioConfig, ProcessingConfig, SpectrogramConfig,
                    from_dict)
from src import plots
from src.audio_processing import AudioError, SUPPORTED_EXTENSIONS, preprocess_bytes
from src.features import glcm_features
from src.image_processing import apply_chain, demo_variants
from src.inference import Detector, ModelUnavailable, list_models
from src.pipeline import segments_to_images
from src.spectrogram import frequency_axis

TITLE = "Deepfake Voice Detection Using Spectrogram Image Processing and Convolutional Neural Networks"
TEAM = [
    ("Abdulsamad Mousa Tuhaishi", "2240001093"),
    ("Mohammed Omar Halawani", "2240001174"),
    ("Abdulmuhsen Mohammed Qasem", "2240007709"),
    ("Mohammed Naif Alhadi", "2240007563"),
    ("Omar Fawzi Hawsawi", "2240007072"),
    ("Nasser Asaad Alyousef", "2240002150"),
]
OBJECTIVES = [
    "Convert speech recordings into spectrogram images after resampling, normalising and segmenting the audio.",
    "Apply image-processing techniques (contrast normalisation, denoising, edge and texture analysis) to enhance "
    "the spectrograms and study how real and synthetic speech differ in them.",
    "Develop a CNN classifier that labels a recording as real or AI-generated, and compare it with a traditional "
    "machine-learning baseline (SVM).",
    "Evaluate the system with standard classification metrics and measure whether the image-processing stage "
    "improves detection.",
]
UPLOAD_TYPES = sorted(e.lstrip(".") for e in SUPPORTED_EXTENSIONS)
PAGES = ["Home", "Audio detection", "Image processing", "Spectrogram analysis", "Model performance", "About"]


@st.cache_resource(show_spinner=False)
def load_detector(path: str, mtime: float) -> Detector:
    return Detector.load(path)


@st.cache_data(show_spinner=False, max_entries=8)
def preprocess_upload(data: bytes, filename: str):
    segments, info, raw, sr = preprocess_bytes(data, filename, AudioConfig())
    return segments, info, raw, sr


def show_fig(fig):
    st.pyplot(fig, clear_figure=True)
    plots.plt.close(fig)


def upload_widget(key: str):
    """Shared uploader; the last upload is kept in session state so other pages can reuse it."""
    uploaded = st.file_uploader("Upload a recording", type=UPLOAD_TYPES, key=key)
    if uploaded is not None:
        st.session_state["upload"] = (uploaded.name, uploaded.getvalue())
    return st.session_state.get("upload")


def spectrogram_kwargs(spec_cfg: SpectrogramConfig, audio_cfg: AudioConfig):
    return {"freq_axis": frequency_axis(spec_cfg, audio_cfg.sample_rate), "sample_rate": audio_cfg.sample_rate,
            "hop_length": spec_cfg.hop_length}


def page_home():
    st.title(TITLE)
    st.caption("ARTI 403 Image Processing, Group 1")
    st.markdown(
        "This prototype classifies a speech recording as **real** or **AI-generated**. The recording is converted "
        "into a spectrogram, a time-frequency image of the signal, which is enhanced with image-processing "
        "operations and classified by a convolutional neural network. A support vector machine on hand-crafted "
        "texture and frequency-band features serves as the baseline."
    )
    st.subheader("Problem statement")
    st.markdown(
        "Text-to-speech and voice-conversion systems can produce voices close to real people, which makes "
        "impersonation in phone calls, attacks on voice-based authentication and fabricated statements possible. "
        "The traces these systems leave are small, such as unusual energy in some frequency bands, overly smooth "
        "harmonics or vocoder artefacts. They are hard to hear but can appear as visible patterns in a "
        "spectrogram, which turns detection into an image-analysis problem."
    )
    st.subheader("Objectives")
    for i, obj in enumerate(OBJECTIVES, 1):
        st.markdown(f"{i}. {obj}")
    st.subheader("Detection process")
    st.markdown(
        "1. **Audio preprocessing**: convert to mono, resample to 16 kHz, peak-normalise, trim leading and trailing "
        "silence, and cut into 4-second segments (shorter recordings are repeat-padded).\n"
        "2. **Spectrogram**: short-time Fourier transform (25 ms Hann window, 10 ms hop) giving a 128-band log-mel "
        "or 257-bin linear-frequency image of 401 frames, in dB relative to the image maximum.\n"
        "3. **Image processing**: the selected chain, e.g. median filter, CLAHE and per-image standardisation.\n"
        "4. **Classification**: each segment gets a probability of being AI-generated; the recording score is "
        "the mean over its segments, and scores of 0.5 or more are labelled AI-generated."
    )
    st.subheader("Methodology")
    st.markdown(
        "Models are trained on the ASVspoof 2019 Logical Access training set, selected on the development set and "
        "tested once on the evaluation set, whose speakers and most attack systems are absent from training. "
        "Three comparisons are made: CNN against SVM, CNN with and without image processing, and log-mel against "
        "linear-frequency spectrograms. Results are reported with accuracy, precision, recall, F1-score, the "
        "confusion matrix and the equal error rate (EER)."
    )


def page_detection():
    st.header("Audio detection")
    upload = upload_widget("detect_upload")
    if upload is None:
        st.info(f"Upload a recording ({', '.join(UPLOAD_TYPES)}) to begin.")
        return
    name, data = upload
    st.audio(data)

    try:
        segments, info, raw, sr = preprocess_upload(data, name)
    except AudioError as exc:
        st.error(f"This recording cannot be analysed: {exc}")
        return

    st.subheader("Audio information")
    c = st.columns(5)
    c[0].metric("File", name)
    c[1].metric("Original sample rate", f"{info['original_sample_rate']} Hz")
    c[2].metric("Channels", info["channels"])
    c[3].metric("Duration", f"{info['original_duration_s']:.2f} s")
    c[4].metric("After silence trimming", f"{info['trimmed_duration_s']:.2f} s")
    st.caption(f"The trimmed signal gives {info['n_segments']} segment(s) of 4 s at 16 kHz.")
    show_fig(plots.waveform_figure(raw, sr, "Uploaded waveform (before preprocessing)"))

    models = list_models(MODELS_DIR)
    usable = [m for m in models if m.available]
    st.subheader("Model")
    if not models:
        st.warning(f"No trained model found in `{MODELS_DIR}`. Train one first, for example "
                   "`python train.py --model cnn --representation mel --processing original`. "
                   "The spectrograms below use the default log-mel settings.")
    for m in models:
        if not m.available:
            st.warning(f"{m.name} cannot be used: {m.note}.")
    selected = None
    if usable:
        selected = st.selectbox("Trained model", usable, format_func=lambda m: m.label)
        st.caption(f"Model file: `{selected.path.name}`. Its spectrogram and processing settings are applied below.")

    if selected is not None:
        meta = selected.meta
        audio_cfg = from_dict(AudioConfig, meta["audio_cfg"])
        spec_cfg = from_dict(SpectrogramConfig, meta["spec_cfg"])
        proc_cfg = from_dict(ProcessingConfig, meta["proc_cfg"])
    else:
        audio_cfg, spec_cfg, proc_cfg = AudioConfig(), SpectrogramConfig(), ProcessingConfig(chain="enhanced")

    raw_images = segments_to_images(segments, audio_cfg, spec_cfg)
    seg = 0
    if len(raw_images) > 1:
        seg = st.slider("Segment to display", 1, len(raw_images), 1) - 1
    kw = spectrogram_kwargs(spec_cfg, audio_cfg)
    col1, col2 = st.columns(2)
    with col1:
        show_fig(plots.spectrogram_figure(raw_images[seg], f"Original {spec_cfg.representation} spectrogram", **kw))
    with col2:
        processed = apply_chain(raw_images[seg], proc_cfg)
        show_fig(plots.spectrogram_figure(processed, f"Processed ({proc_cfg.chain})", **kw))
    if proc_cfg.chain == "original":
        st.caption("The selected model uses unprocessed spectrograms, so both images are the same.")

    st.subheader("Classification")
    if selected is None:
        st.info("Classification needs a trained model. No prediction is shown without one.")
        return
    if st.button("Run classification", type="primary"):
        try:
            detector = load_detector(str(selected.path), selected.path.stat().st_mtime)
            with st.spinner("Classifying..."):
                result = detector.predict_bytes(data, name)
        except (ModelUnavailable, AudioError) as exc:
            st.error(str(exc))
            return
        st.session_state["last_result"] = (name, selected.name, result)

    last = st.session_state.get("last_result")
    if last and last[0] == name and last[1] == selected.name:
        show_result(last[2])


def show_result(result: dict):
    fake = result["label"] == 1
    box = st.error if fake else st.success
    box(f"Prediction: **{result['label_name']}**  |  Confidence: **{result['confidence']:.1%}**")
    c = st.columns(4)
    c[0].metric("P(real)", f"{result['p_real']:.1%}")
    c[1].metric("P(AI-generated)", f"{result['p_fake']:.1%}")
    c[2].metric("Segments", len(result["segment_probs"]))
    c[3].metric("Processing time", f"{result['total_seconds']:.2f} s")
    if len(result["segment_probs"]) > 1:
        st.bar_chart(pd.DataFrame({"P(AI-generated)": result["segment_probs"]},
                                  index=[f"segment {i + 1}" for i in range(len(result["segment_probs"]))]))
    st.caption(
        "Confidence is the probability the model assigns to its predicted class, averaged over segments. It "
        "reflects the model's certainty on this input, not the chance that the prediction is correct, and it can "
        "be high for recordings unlike the training data (other languages, microphones or generators)."
    )


def page_image_processing():
    st.header("Image processing")
    st.markdown(
        "Each operation below is applied to the same spectrogram segment. All of them are implemented in "
        "`src/image_processing.py` and can be used as preprocessing for the classifiers."
    )
    upload = upload_widget("ip_upload")
    if upload is None:
        st.info("Upload a recording to see the operations applied to its spectrogram.")
        return
    name, data = upload
    try:
        segments, _, _, _ = preprocess_upload(data, name)
    except AudioError as exc:
        st.error(f"This recording cannot be analysed: {exc}")
        return

    c = st.columns(4)
    rep = c[0].selectbox("Representation", ["mel", "linear"])
    clip = c[1].slider("CLAHE clip limit", 0.002, 0.05, 0.01, step=0.002)
    sigma = c[2].slider("Gaussian sigma", 0.5, 3.0, 1.0, step=0.25)
    msize = c[3].selectbox("Median filter size", [3, 5, 7])
    audio_cfg, spec_cfg = AudioConfig(), SpectrogramConfig(representation=rep)
    img = segments_to_images(segments[:1], audio_cfg, spec_cfg)[0]
    variants = demo_variants(img, ProcessingConfig(clahe_clip_limit=clip, gaussian_sigma=sigma, median_size=msize))
    show_fig(plots.grid_figure(variants, ncols=2, **spectrogram_kwargs(spec_cfg, audio_cfg)))

    with st.expander("What each operation does", expanded=True):
        st.markdown(
            "- **Standardisation** subtracts the image mean and divides by its standard deviation, so loud and "
            "quiet recordings have comparable intensity ranges.\n"
            "- **Histogram equalisation** spreads the intensity histogram over the full range, raising contrast in "
            "the low-energy background where many synthesis artefacts lie, but also amplifying noise.\n"
            "- **CLAHE** equalises small tiles separately with a limit on contrast gain, so local detail improves "
            "without the noise boost of global equalisation.\n"
            "- **Gaussian filtering** smooths the image; it suppresses noise but blurs fine harmonics.\n"
            "- **Median filtering** removes isolated outlier pixels while keeping edges such as harmonic lines.\n"
            "- **Sobel edge detection** shows intensity gradients: horizontal harmonics and onsets stand out, and "
            "overly smooth synthetic harmonics give weaker or more regular edges.\n"
            "- **Enhanced chain** (median, CLAHE, standardisation) is the processed input used in Experiment 2."
        )

    st.subheader("GLCM texture features")
    rows = {"Original": glcm_features(img), "Enhanced chain": glcm_features(apply_chain(img, ProcessingConfig("enhanced")))}
    df = pd.DataFrame(rows)
    df = df[df.index.str.endswith("_d1")]
    df.index = [i.replace("glcm_", "").replace("_d1", "").replace("_", " ") for i in df.index]
    st.dataframe(df.round(4))
    st.caption("Computed on 32 grey levels at distance 1, along time (angle 0) and frequency (angle 90 degrees).")


ANALYSIS_FIGURES = [
    ("examples_{rep}.png", "Example spectrograms from the training split, real (left) and AI-generated (right)."),
    ("average_{rep}.png", "Average spectrogram of each class."),
    ("difference_{rep}.png", "Average AI-generated minus average real. Red: more energy in fake speech."),
    ("band_profile_{rep}.png", "Mean intensity per frequency row (shaded: one standard deviation across recordings)."),
    ("attack_profiles_{rep}.png", "Frequency profile of each attack system compared with real speech."),
    ("edges_{rep}.png", "Average Sobel edge magnitude per class."),
    ("average_enhanced_{rep}.png", "Class averages after the enhanced processing chain."),
    ("glcm_{rep}.png", "Distribution of GLCM texture features per class."),
    ("processing_{rep}_real.png", "Image-processing operations on a real example."),
    ("processing_{rep}_fake.png", "Image-processing operations on an AI-generated example."),
]


def page_analysis():
    st.header("Spectrogram analysis")
    summary_path = ANALYSIS_DIR / "analysis_summary.json"
    if not summary_path.exists():
        st.info("No analysis results yet. With the dataset in place, run `python analyze.py` to generate the "
                f"figures in `{ANALYSIS_DIR}`.")
        return
    summary = json.loads(summary_path.read_text())
    st.caption(f"Source: {summary['source']}, up to {summary['per_class']} recordings per class, first segment of each.")
    reps = [r["representation"] for r in summary["representations"]]
    rep = st.radio("Representation", reps, horizontal=True)
    rep_summary = next(r for r in summary["representations"] if r["representation"] == rep)

    st.subheader("Frequency rows that differ most")
    st.dataframe(pd.DataFrame(rep_summary["largest_band_differences"]).round(
        {"frequency_hz": 0, "cohens_d": 2, "fake_minus_real": 4}))
    st.caption("Cohen's d is the difference in class means divided by the pooled standard deviation; "
               "positive values mean more energy in AI-generated speech.")
    for pattern, caption in ANALYSIS_FIGURES:
        path = ANALYSIS_DIR / pattern.format(rep=rep)
        if path.exists():
            st.image(str(path), caption=caption)
    band_csv = ANALYSIS_DIR / f"glcm_summary_{rep}.csv"
    if band_csv.exists():
        st.subheader("GLCM features: class comparison")
        st.dataframe(pd.read_csv(band_csv))


def page_performance():
    st.header("Model performance")
    summaries = sorted(RESULTS_DIR.glob("summary_*.csv"))
    if not summaries:
        st.info("No experiment results yet. Results appear here after running `python experiments.py run` "
                "(or `train.py` followed by `evaluate.py` and `python experiments.py summarize`). "
                "Only results produced by those scripts are shown.")
        return
    split = st.selectbox("Result set", [p.stem.replace("summary_", "") for p in summaries])
    df = pd.read_csv(RESULTS_DIR / f"summary_{split}.csv")
    pct_cols = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "eer", "segment_eer"]
    shown = df[["name", "n_recordings"] + pct_cols + ["eer_threshold", "roc_auc"]].copy()
    for col in pct_cols:
        shown[col] = shown[col] * 100
    st.subheader("Recording-level results (threshold 0.5)")
    st.dataframe(shown.round({**{c: 2 for c in pct_cols}, "eer_threshold": 3, "roc_auc": 3}))
    st.caption("Percentages. Precision, recall and F1 treat AI-generated speech as the positive class. EER is computed "
               "from recording scores (mean of segment probabilities); segment_eer treats each 4 s segment separately.")

    md = RESULTS_DIR / f"summary_{split}.md"
    if md.exists():
        with st.expander("Experiment comparison tables", expanded=True):
            text = md.read_text()
            st.markdown(text[text.find("## Experiment"):] if "## Experiment" in text else text)

    comparison = sorted((RESULTS_DIR / "comparison").glob(f"*_{split}.png"))
    for path in comparison:
        st.image(str(path))

    st.subheader("Individual models")
    name = st.selectbox("Model", df["name"].tolist())
    model_dir = RESULTS_DIR / name
    metrics = json.loads((model_dir / split / "metrics.json").read_text())
    col1, col2 = st.columns(2)
    for col, fname in ((col1, "confusion_matrix.png"), (col2, "roc.png")):
        if (model_dir / split / fname).exists():
            col.image(str(model_dir / split / fname))
    if (model_dir / "training_history.png").exists():
        st.image(str(model_dir / "training_history.png"), caption="Training and validation curves")
    report = pd.DataFrame(metrics["recording_level"]["classification_report"]).T
    st.dataframe(report.round(3))
    if metrics["per_attack_eer"]:
        st.caption("EER (%) per attack system")
        st.dataframe(pd.DataFrame({"EER (%)": {k: v * 100 for k, v in metrics["per_attack_eer"].items()}}).T.round(2))


def page_about():
    st.header("About")
    st.subheader("Objectives")
    for i, obj in enumerate(OBJECTIVES, 1):
        st.markdown(f"{i}. {obj}")
    st.subheader("Methodology")
    st.markdown(
        "Audio is converted to mono, resampled to 16 kHz, peak-normalised, trimmed of leading and trailing silence "
        "and split into 4 s segments. Each segment becomes a log-mel (128 bands) or linear-frequency (257 bins) "
        "spectrogram. Image processing (standardisation, histogram equalisation, CLAHE, Gaussian and median "
        "filtering, Sobel edges, GLCM texture) is applied for enhancement and analysis. A four-layer CNN with batch "
        "normalisation, dropout, SpecAugment-style time and frequency masking, class-weighted loss, early stopping "
        "on development EER and learning-rate reduction is compared with an RBF-kernel SVM trained on GLCM and "
        "frequency-band features."
    )
    st.subheader("Dataset")
    st.markdown(
        "ASVspoof 2019 Logical Access, built from the VCTK corpus, with bona fide speech and speech from 19 "
        "text-to-speech and voice-conversion systems. Official speaker-disjoint partitions: training 25,380 "
        "recordings (2,580 real), development 24,844 (2,548 real) and evaluation 71,237 (7,355 real). The "
        "evaluation set contains attack systems A07-A19, most of which do not appear in training. "
        "Source: https://datashare.ed.ac.uk/handle/10283/3336. WaveFake (https://zenodo.org/record/5642694) "
        "can be used as an additional external test set."
    )
    st.subheader("Technologies")
    st.markdown("Python, NumPy, SciPy, scikit-image, scikit-learn, PyTorch, Matplotlib, pandas, Streamlit.")
    st.subheader("Team (Group 1)")
    st.table(pd.DataFrame(TEAM, columns=["Student name", "Student ID"], index=range(1, len(TEAM) + 1)))
    st.subheader("References")
    st.markdown(
        "1. M. Todisco et al., \"ASVspoof 2019: Future horizons in spoofed and fake audio detection,\" Proc. "
        "Interspeech 2019, pp. 1008-1012.\n"
        "2. X. Wang et al., \"ASVspoof 2019: A large-scale public database of synthesized, converted and replayed "
        "speech,\" Computer Speech & Language, vol. 64, 101114, 2020.\n"
        "3. G. Lavrentyeva et al., \"STC antispoofing systems for the ASVspoof2019 challenge,\" Proc. Interspeech "
        "2019, pp. 1033-1037.\n"
        "4. J. Frank and L. Schönherr, \"WaveFake: A data set to facilitate audio deepfake detection,\" NeurIPS "
        "Datasets and Benchmarks Track, 2021.\n"
        "5. K. Zuiderveld, \"Contrast limited adaptive histogram equalization,\" in Graphics Gems IV, Academic "
        "Press, 1994, pp. 474-485."
    )


def main():
    st.set_page_config(page_title="Deepfake Voice Detection", layout="wide")
    st.sidebar.title("Deepfake Voice Detection")
    st.sidebar.caption("ARTI 403 Image Processing, Group 1")
    page = st.sidebar.radio("Page", PAGES)
    {
        "Home": page_home,
        "Audio detection": page_detection,
        "Image processing": page_image_processing,
        "Spectrogram analysis": page_analysis,
        "Model performance": page_performance,
        "About": page_about,
    }[page]()


main()
