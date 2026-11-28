"""Visual and statistical comparison of real and AI-generated spectrograms.

    python analyze.py                       # 200 real + 200 fake recordings from the training split
    python analyze.py --per-class 500 --split dev
    python analyze.py --real-dir REAL --fake-dir FAKE

Writes figures and CSV tables to results/analysis/. Uses the first 4 s segment
of each recording. The training split is the default so the evaluation data
stays unseen.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from config import ANALYSIS_DIR, FAKE, REAL, SEED, AudioConfig, ProcessingConfig, SpectrogramConfig
from src import plots
from src.audio_processing import AudioError
from src.cli import add_data_args, setup_logging
from src.dataset import DatasetError, load_folder_pair, load_protocol, subsample, summarize
from src.features import glcm_features
from src.image_processing import apply_chain, demo_variants, sobel_magnitude
from src.pipeline import SpectrogramCache, file_to_raw_images
from src.spectrogram import frequency_axis


def cohens_d(a, b):
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((b.mean() - a.mean()) / pooled) if pooled > 0 else 0.0


def load_images(utts, audio_cfg, spec_cfg, cache_root, log):
    cache = SpectrogramCache(cache_root, audio_cfg, spec_cfg) if cache_root else None
    images, kept = [], []
    for u in utts:
        try:
            images.append(file_to_raw_images(u.path, audio_cfg, spec_cfg, cache, u.utt_id)[0])
            kept.append(u)
        except AudioError as exc:
            log(f"  skipped {u.utt_id}: {exc}")
    return np.stack(images), kept


def analyze_representation(utts, rep, out_dir: Path, cache_root, log) -> dict:
    audio_cfg, spec_cfg = AudioConfig(), SpectrogramConfig(representation=rep)
    sr, hop = audio_cfg.sample_rate, spec_cfg.hop_length
    freqs = frequency_axis(spec_cfg, sr)
    images, kept = load_images(utts, audio_cfg, spec_cfg, cache_root, log)
    labels = np.array([u.label for u in kept])
    attacks = np.array([u.attack for u in kept])
    real, fake = images[labels == REAL], images[labels == FAKE]
    log(f"[{rep}] {len(real)} real and {len(fake)} fake spectrograms of shape {images.shape[1:]}")
    kw = dict(freq_axis=freqs, sample_rate=sr, hop_length=hop)

    rng = np.random.default_rng(SEED)
    ex_r = rng.choice(len(real), size=min(3, len(real)), replace=False)
    ex_f = rng.choice(len(fake), size=min(3, len(fake)), replace=False)
    real_ids = [u.utt_id for u in kept if u.label == REAL]
    fake_ids = [(u.utt_id, u.attack) for u in kept if u.label == FAKE]
    examples = {}
    for i, j in zip(ex_r, ex_f):
        examples[f"Real: {real_ids[i]}"] = real[i]
        examples[f"Fake: {fake_ids[j][0]} ({fake_ids[j][1]})"] = fake[j]
    plots.save(plots.grid_figure(examples, ncols=2, **kw), out_dir / f"examples_{rep}.png")

    plots.save(plots.grid_figure(demo_variants(real[ex_r[0]]), ncols=2, **kw), out_dir / f"processing_{rep}_real.png")
    plots.save(plots.grid_figure(demo_variants(fake[ex_f[0]]), ncols=2, **kw), out_dir / f"processing_{rep}_fake.png")

    avg_real, avg_fake = real.mean(axis=0), fake.mean(axis=0)
    plots.save(plots.grid_figure({"Average real spectrogram": avg_real, "Average AI-generated spectrogram": avg_fake},
                                 ncols=2, **kw), out_dir / f"average_{rep}.png")
    plots.save(plots.difference_figure(avg_fake - avg_real, **kw), out_dir / f"difference_{rep}.png")

    enhanced = ProcessingConfig(chain="enhanced")
    avg_real_enh = np.mean([apply_chain(x, enhanced) for x in real], axis=0)
    avg_fake_enh = np.mean([apply_chain(x, enhanced) for x in fake], axis=0)
    plots.save(plots.grid_figure({"Average real (enhanced chain)": avg_real_enh,
                                  "Average AI-generated (enhanced chain)": avg_fake_enh}, ncols=2, **kw),
               out_dir / f"average_enhanced_{rep}.png")

    edge_real = np.mean([sobel_magnitude(x) for x in real], axis=0)
    edge_fake = np.mean([sobel_magnitude(x) for x in fake], axis=0)
    plots.save(plots.grid_figure({"Average Sobel edge magnitude, real": edge_real,
                                  "Average Sobel edge magnitude, AI-generated": edge_fake}, ncols=2, **kw),
               out_dir / f"edges_{rep}.png")

    # Per-row (frequency) energy: average over time first, then compare recordings.
    row_real, row_fake = real.mean(axis=2), fake.mean(axis=2)
    plots.save(plots.band_profile_figure(freqs, row_real.mean(0), row_real.std(0), row_fake.mean(0), row_fake.std(0),
                                         f"Mean intensity per frequency row ({rep})"), out_dir / f"band_profile_{rep}.png")
    d_rows = np.array([cohens_d(row_real[:, k], row_fake[:, k]) for k in range(row_real.shape[1])])
    with open(out_dir / f"band_stats_{rep}.csv", "w") as fh:
        fh.write("row,frequency_hz,real_mean,fake_mean,difference,cohens_d\n")
        for k in range(len(freqs)):
            fh.write(f"{k},{freqs[k]:.1f},{row_real[:, k].mean():.5f},{row_fake[:, k].mean():.5f},"
                     f"{row_fake[:, k].mean() - row_real[:, k].mean():+.5f},{d_rows[k]:+.4f}\n")

    attack_profiles = {}
    for a in sorted(set(attacks[labels == FAKE])):
        sel = images[(labels == FAKE) & (attacks == a)]
        if len(sel) >= 5:
            attack_profiles[a] = sel.mean(axis=(0, 2))
    if attack_profiles:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.plot(freqs / 1000, row_real.mean(0), color="black", linewidth=2, label="Real")
        for a, prof in attack_profiles.items():
            ax.plot(freqs / 1000, prof, linewidth=0.9, label=a)
        ax.set_xlabel("Frequency (kHz)")
        ax.set_ylabel("Mean normalised intensity")
        ax.set_title(f"Mean intensity per frequency row by attack system ({rep})", fontsize=10)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        plots.save(fig, out_dir / f"attack_profiles_{rep}.png")

    glcm_real = [glcm_features(x) for x in real]
    glcm_fake = [glcm_features(x) for x in fake]
    glcm_rows, box_real, box_fake = [], {}, {}
    for key in glcm_real[0]:
        a = np.array([g[key] for g in glcm_real])
        b = np.array([g[key] for g in glcm_fake])
        p = float(stats.mannwhitneyu(a, b).pvalue) if a.std() + b.std() > 0 else 1.0
        glcm_rows.append((key, a.mean(), a.std(), b.mean(), b.std(), cohens_d(a, b), p))
        if key.endswith("_time_d1"):
            label = key.replace("glcm_", "").replace("_time_d1", "")
            box_real[label], box_fake[label] = a, b
    with open(out_dir / f"glcm_summary_{rep}.csv", "w") as fh:
        fh.write("feature,real_mean,real_std,fake_mean,fake_std,cohens_d,mann_whitney_p\n")
        for r in glcm_rows:
            fh.write(f"{r[0]},{r[1]:.5f},{r[2]:.5f},{r[3]:.5f},{r[4]:.5f},{r[5]:+.4f},{r[6]:.3g}\n")
    plots.save(plots.feature_boxplot_figure(box_real, box_fake, f"GLCM features along time, distance 1 ({rep})"),
               out_dir / f"glcm_{rep}.png")

    top = np.argsort(-np.abs(d_rows))[:5]
    return {
        "representation": rep,
        "n_real": int(len(real)),
        "n_fake": int(len(fake)),
        "largest_band_differences": [{"frequency_hz": float(freqs[k]), "cohens_d": float(d_rows[k]),
                                      "fake_minus_real": float(row_fake[:, k].mean() - row_real[:, k].mean())}
                                     for k in top],
        "glcm": {r[0]: {"cohens_d": r[5], "mann_whitney_p": r[6]} for r in glcm_rows if r[0].endswith("_d1")},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["train", "dev"], default="train")
    p.add_argument("--per-class", type=int, default=200)
    p.add_argument("--real-dir", type=Path)
    p.add_argument("--fake-dir", type=Path)
    p.add_argument("--representations", nargs="+", default=["mel", "linear"], choices=["mel", "linear"])
    p.add_argument("--out-dir", type=Path, default=ANALYSIS_DIR)
    add_data_args(p)
    args = p.parse_args(argv)
    log = setup_logging()

    try:
        if args.real_dir or args.fake_dir:
            utts, source = load_folder_pair(args.real_dir, args.fake_dir), f"{args.real_dir} / {args.fake_dir}"
        else:
            utts, source = load_protocol(args.data_root, args.split), f"ASVspoof 2019 LA {args.split}"
    except DatasetError as exc:
        sys.exit(f"Dataset error: {exc}")
    utts = subsample(utts, args.per_class)
    log(f"Analysing {summarize(utts)} from {source}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"source": source, "per_class": args.per_class, "representations": []}
    for rep in args.representations:
        summary["representations"].append(analyze_representation(utts, rep, args.out_dir, args.cache_dir, log))
    (args.out_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Figures and tables written to {args.out_dir}")


if __name__ == "__main__":
    main()
