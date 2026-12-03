# Deepfake Voice Detection with Spectrograms and CNNs

Course project for ARTI 403 (Image Processing), Group 1.

We turn speech recordings into spectrograms and treat them as images. A small CNN classifies each one as real or AI-generated, and an SVM on hand-crafted features (GLCM texture, frequency-band energy) is the baseline. We also wanted to know whether image processing on the spectrograms (median filter, CLAHE, standardization) helps detection or not.

Dataset: [ASVspoof 2019 Logical Access](https://datashare.ed.ac.uk/handle/10283/3336). The final report is in `docs/report/` (LaTeX source and PDF).

## Results

Every model was trained on the full training set (25,380 recordings), picked by its development-set EER, and tested once on the evaluation set (71,237 recordings). EER is per recording; lower is better.

| Model | Input | Processing | EER (%) |
|---|---|---|---|
| SVM | log-mel | none | 30.77 |
| SVM | log-mel | enhanced | 34.00 |
| CNN | log-mel | none | 23.92 |
| CNN | log-mel | enhanced | 26.28 |
| CNN | linear | none | 20.45 |
| CNN | linear | enhanced | **19.43** |

In short:

- The CNN beat the SVM by about 7 points in both comparisons.
- The enhanced processing made log-mel results worse and only slightly improved linear ones. With one training run per model, we can't say it helps.
- Linear spectrograms worked better than log-mel. The clearest difference between real and fake speech is above 7.5 kHz, and the mel scale squeezes that region together.
- Most errors come from three evaluation attacks the models never saw in training (A10, A12, A13). That is why the development EER (below 0.4%) is so much lower than the evaluation EER.

Full tables, per-attack EER and figures are in `results/summary_eval.md`, `results/<model>/eval/` and `results/analysis/`.

## Setup

Python 3.10+.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The code uses CUDA or Apple's MPS if available, otherwise the CPU. MP3/M4A uploads in the app need ffmpeg.

### Dataset

Download `LA.zip` (7 GB) from the [DataShare page](https://datashare.ed.ac.uk/handle/10283/3336) and put it in `data/ASVspoof2019/`. On a Mac, don't use the built-in `unzip`: it stopped partway through this archive for us. `run.sh` extracts it with Python instead. You should end up with:

```
data/ASVspoof2019/LA/ASVspoof2019_LA_cm_protocols/
data/ASVspoof2019/LA/ASVspoof2019_LA_train/flac/
data/ASVspoof2019/LA/ASVspoof2019_LA_dev/flac/
data/ASVspoof2019/LA/ASVspoof2019_LA_eval/flac/
```

To keep the data somewhere else, pass `--data-root PATH` or set `ASVSPOOF_ROOT`.

## Running it

The simplest way on macOS/Linux:

```
bash run.sh
```

It sets up `.venv`, installs the requirements, downloads and extracts the dataset if needed, runs the tests, trains and evaluates all six models, and makes the analysis figures. If it gets interrupted, run it again: finished models are kept.

The full run took about five and a half hours on a MacBook Pro using its GPU. The slowest model, the linear CNN with enhanced processing, took just over two hours.

Individual steps:

```
python train.py --model cnn --representation linear --processing enhanced
python train.py --model svm --representation mel --processing original
python evaluate.py --model models/cnn_linear_enhanced.pt
python experiments.py run --cache-dir cache        # all six models
python experiments.py summarize                    # rebuild the summary tables
python analyze.py --per-class 500                  # spectrogram analysis figures
```

`--cache-dir cache` saves the spectrograms to disk so later epochs don't decode the audio again (about 5 to 6 GB for log-mel). For a quick run on a laptop, `--max-train-per-class N` trains on a random subset.

## App

```
streamlit run app.py
```

Upload a recording, look at its spectrogram before and after processing, and classify it with any model in `models/`. Other pages show each image-processing step, the analysis figures and our results.

## Project layout

```
app.py              Streamlit app
train.py            train one model
evaluate.py         evaluate saved models
experiments.py      run all six models and build the comparison tables
analyze.py          real vs fake spectrogram analysis
config.py           paths and settings
run.sh              one-step setup and full run
src/                audio processing, spectrograms, image processing, features,
                    CNN and SVM models, evaluation, plotting
tests/              pytest suite
models/             trained models (each with a .json of its settings)
results/            metrics, scores and figures
docs/report/        final report (IEEE LaTeX source, figures, PDF)
```

## Report

The report is `docs/report/main.tex` (IEEEtran). Build it with any LaTeX setup, for example:

```
cd docs/report
latexmk -pdf main.tex      # or: tectonic main.tex
```

It also compiles as-is on Overleaf.

## Tests

```
python -m pytest
```

The tests run on synthetic signals in the ASVspoof folder layout, so they check that the code works, not how well it detects deepfakes. To try the whole pipeline without downloading the dataset:

```
python scripts/make_synthetic_dataset.py --out data/synthetic
python experiments.py run --data-root data/synthetic --models-dir models/synthetic --results-dir results/synthetic --epochs 2
```

## Limitations

- ASVspoof 2019 is clean, read English speech. Phone audio, other languages or newer voice generators will probably be harder, and the model can be confident and still wrong on them.
- The 0.5 decision threshold isn't tuned, so accuracy and F1 look worse than the EER suggests.
- The models look at 4-second segments and average them per recording.
- We trimmed silence from every recording, because silence length gives the label away in this dataset (Müller et al., 2021). Our numbers aren't directly comparable with papers that kept it.

## References

- M. Todisco et al., "ASVspoof 2019: Future horizons in spoofed and fake audio detection," Interspeech 2019.
- X. Wang et al., "ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech," Computer Speech & Language, 2020.
- N. M. Müller et al., "Speech is silver, silence is golden: What do ASVspoof-trained models really learn?" ASVspoof 2021 Workshop. https://arxiv.org/abs/2106.12914
- D. S. Park et al., "SpecAugment: A simple data augmentation method for automatic speech recognition," Interspeech 2019.
- J. Frank and L. Schönherr, "WaveFake: A data set to facilitate audio deepfake detection," NeurIPS 2021 Datasets and Benchmarks.

## Team

Abdulsamad Mousa Tuhaishi, Mohammed Omar Halawani, Abdulmuhsen Mohammed Qasem, Mohammed Naif Alhadi, Omar Fawzi Hawsawi, Nasser Asaad Alyousef.
