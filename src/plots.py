"""Matplotlib figures for results and spectrogram analysis. All functions return a Figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REAL_COLOR = "#2b6cb0"
FAKE_COLOR = "#c05621"


def save(fig, path: str | Path, dpi: int = 130):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def show_spectrogram(ax, img, title=None, sample_rate=16000, hop_length=160, freq_axis=None, cmap="magma",
                     colorbar=False):
    extent = None
    if freq_axis is not None:
        extent = [0, img.shape[1] * hop_length / sample_rate, 0, img.shape[0]]
    im = ax.imshow(img, origin="lower", aspect="auto", cmap=cmap, extent=extent, interpolation="nearest")
    if freq_axis is not None:
        ticks = np.linspace(0, img.shape[0] - 1, 5).astype(int)
        ax.set_yticks(ticks + 0.5)
        ax.set_yticklabels([f"{freq_axis[t] / 1000:.1f}" for t in ticks])
        ax.set_ylabel("Frequency (kHz)")
        ax.set_xlabel("Time (s)")
    if title:
        ax.set_title(title, fontsize=10)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, fraction=0.04)
    return im


def spectrogram_figure(img, title, freq_axis=None, sample_rate=16000, hop_length=160, figsize=(7, 3)):
    fig, ax = plt.subplots(figsize=figsize)
    show_spectrogram(ax, img, title, sample_rate, hop_length, freq_axis, colorbar=True)
    fig.tight_layout()
    return fig


def grid_figure(images: dict[str, np.ndarray], ncols=2, freq_axis=None, sample_rate=16000, hop_length=160,
                cell=(4.2, 2.4)):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell[0] * ncols, cell[1] * nrows), squeeze=False)
    for ax, (title, img) in zip(axes.ravel(), images.items()):
        cmap = "gray" if "Sobel" in title or "edge" in title.lower() else "magma"
        show_spectrogram(ax, img, title, sample_rate, hop_length, freq_axis, cmap=cmap, colorbar=True)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def waveform_figure(y, sr, title="Waveform", figsize=(7, 2)):
    fig, ax = plt.subplots(figsize=figsize)
    t = np.arange(y.size) / sr
    ax.plot(t, y, linewidth=0.5, color="#444")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, max(t[-1] if t.size else 0, 1e-3))
    fig.tight_layout()
    return fig


def confusion_matrix_figure(cm, title="Confusion matrix", labels=("Real", "AI-generated")):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    row_totals = cm.sum(axis=1, keepdims=True).clip(min=1)
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / row_totals[i, 0]:.1%})", ha="center", va="center",
                    color=color, fontsize=10)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def roc_figure(curves: dict[str, dict], title="ROC curve"):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for name, c in curves.items():
        ax.plot(c["fpr"], c["tpr"], label=f"{name} (AUC {c['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999", linewidth=0.8)
    ax.set_xlabel("False positive rate (real flagged as fake)")
    ax.set_ylabel("True positive rate (fake detected)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def history_figure(history: list[dict]):
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.2))
    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], marker="o", label="validation (dev)")
    ax1.set_title("Loss", fontsize=10)
    ax2.plot(epochs, [h["train_acc"] for h in history], marker="o", label="train")
    ax2.plot(epochs, [h["val_acc"] for h in history], marker="o", label="validation (dev)")
    ax2.set_title("Accuracy", fontsize=10)
    ax3.plot(epochs, [h["val_eer"] * 100 for h in history], marker="o", color=FAKE_COLOR)
    ax3.set_title("Validation EER (%)", fontsize=10)
    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def comparison_figure(rows: list[dict], metrics=("accuracy", "precision", "recall", "f1", "eer"),
                      title="Model comparison (evaluation set, recording level)"):
    names = [r["name"] for r in rows]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(rows), 1)
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(metrics) + 0.6 * len(rows)), 3.6))
    for i, r in enumerate(rows):
        vals = [r[m] * 100 for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=names[i])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=1)
    ax.set_xticks(x, [m.upper() if m == "eer" else m.capitalize() for m in metrics])
    ax.set_ylabel("%")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    return fig


def band_profile_figure(freqs_hz, real_mean, real_std, fake_mean, fake_std, title="Mean energy per frequency band"):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    f = np.asarray(freqs_hz) / 1000
    ax.plot(f, real_mean, color=REAL_COLOR, label="Real")
    ax.fill_between(f, real_mean - real_std, real_mean + real_std, color=REAL_COLOR, alpha=0.15)
    ax.plot(f, fake_mean, color=FAKE_COLOR, label="AI-generated")
    ax.fill_between(f, fake_mean - fake_std, fake_mean + fake_std, color=FAKE_COLOR, alpha=0.15)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Mean normalised intensity")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def difference_figure(diff, freq_axis=None, sample_rate=16000, hop_length=160,
                      title="Average fake minus average real"):
    fig, ax = plt.subplots(figsize=(7, 3))
    lim = float(np.abs(diff).max()) or 1.0
    extent = [0, diff.shape[1] * hop_length / sample_rate, 0, diff.shape[0]]
    im = ax.imshow(diff, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=extent)
    if freq_axis is not None:
        ticks = np.linspace(0, diff.shape[0] - 1, 5).astype(int)
        ax.set_yticks(ticks + 0.5)
        ax.set_yticklabels([f"{freq_axis[t] / 1000:.1f}" for t in ticks])
        ax.set_ylabel("Frequency (kHz)")
    ax.set_xlabel("Time (s)")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    return fig


def feature_boxplot_figure(real: dict[str, np.ndarray], fake: dict[str, np.ndarray], title="GLCM features"):
    names = list(real)
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 3), squeeze=False)
    for ax, name in zip(axes[0], names):
        bp = ax.boxplot([real[name], fake[name]], showfliers=False, patch_artist=True)
        for patch, color in zip(bp["boxes"], (REAL_COLOR, FAKE_COLOR)):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
        ax.set_xticks([1, 2], ["Real", "Fake"])
        ax.set_title(name, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
