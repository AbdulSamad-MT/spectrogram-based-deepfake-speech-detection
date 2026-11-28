"""Training, evaluation and result summaries shared by train.py, evaluate.py and experiments.py."""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np

from config import (MODELS_DIR, RESULTS_DIR, TrainConfig)
from src import plots
from src.dataset import load_protocol, speaker_overlap, subsample, summarize
from src.evaluation import aggregate_by_recording, classification_metrics, per_attack_eer, roc_points
from src.inference import Detector, write_metadata
from src.svm_model import SVMDetector, extract_dataset_features

# The three comparisons from the proposal. Each pair is (baseline, comparison).
EXPERIMENTS = {
    "Experiment 1: CNN vs SVM": [("svm_mel_original", "cnn_mel_original"), ("svm_mel_enhanced", "cnn_mel_enhanced")],
    "Experiment 2: effect of image processing": [("cnn_mel_original", "cnn_mel_enhanced"),
                                                  ("svm_mel_original", "svm_mel_enhanced"),
                                                  ("cnn_linear_original", "cnn_linear_enhanced")],
    "Experiment 3: log-mel vs linear spectrogram": [("cnn_mel_original", "cnn_linear_original"),
                                                    ("cnn_mel_enhanced", "cnn_linear_enhanced")],
}

STANDARD_RUNS = [
    ("svm", "mel", "original"),
    ("svm", "mel", "enhanced"),
    ("cnn", "mel", "original"),
    ("cnn", "mel", "enhanced"),
    ("cnn", "linear", "original"),
    ("cnn", "linear", "enhanced"),
]


def run_name(model: str, representation: str, chain: str, arch: str = "cnn") -> str:
    prefix = arch if model == "cnn" and arch != "cnn" else model
    return f"{prefix}_{representation}_{chain}"


def load_splits(data_root, max_train_per_class=None, max_dev_per_class=None, seed=42, log=print):
    train = load_protocol(data_root, "train")
    dev = load_protocol(data_root, "dev")
    overlap = speaker_overlap(train, dev)
    if overlap:
        log(f"WARNING: {len(overlap)} speakers appear in both train and dev: {sorted(overlap)[:5]}")
    train = subsample(train, max_train_per_class, seed)
    dev = subsample(dev, max_dev_per_class, seed)
    log(f"Train: {summarize(train)}")
    log(f"Dev:   {summarize(dev)}")
    return train, dev


def train_svm(data_root, name, audio_cfg, spec_cfg, proc_cfg, max_train_per_class=None, max_dev_per_class=None,
              cache_root=None, grid=None, n_jobs=-1, models_dir=MODELS_DIR, log=print) -> Path:
    train, dev = load_splits(data_root, max_train_per_class, max_dev_per_class, log=log)
    t0 = time.time()
    log("Extracting training features...")
    Xtr, ytr, _, _, _ = extract_dataset_features(train, audio_cfg, spec_cfg, proc_cfg, cache_root, n_jobs, log)
    log("Extracting development features...")
    Xdv, ydv, gdv, _, _ = extract_dataset_features(dev, audio_cfg, spec_cfg, proc_cfg, cache_root, n_jobs, log)
    log(f"Features: train {Xtr.shape}, dev {Xdv.shape} ({time.time() - t0:.0f}s)")

    svm = SVMDetector().fit(Xtr, ytr, Xdv, ydv, gdv, grid, log)
    best = min(svm.search_results, key=lambda r: r["dev_eer"])
    path = Path(models_dir) / f"{name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": svm, "audio_cfg": asdict(audio_cfg), "spec_cfg": asdict(spec_cfg),
                 "proc_cfg": asdict(proc_cfg)}, path)
    write_metadata(path, "svm", audio_cfg, spec_cfg, proc_cfg, arch="svm", dev_eer=best["dev_eer"],
                   params=svm.params, grid_search=svm.search_results, trained_on=str(data_root),
                   n_train_recordings=len(train), n_dev_recordings=len(dev))
    log(f"Saved {path} (best C={svm.params['C']}, gamma={svm.params['gamma']}, dev EER {best['dev_eer']:.2%})")
    return path


def train_cnn_model(data_root, name, audio_cfg, spec_cfg, proc_cfg, train_cfg: TrainConfig, cache_root=None,
                    models_dir=MODELS_DIR, results_dir=RESULTS_DIR, log=print) -> Path:
    from src.cnn_training import train_cnn

    train, dev = load_splits(data_root, train_cfg.max_train_per_class, train_cfg.max_dev_per_class,
                             train_cfg.seed, log)
    path = Path(models_dir) / f"{name}.pt"
    out = train_cnn(train, dev, audio_cfg, spec_cfg, proc_cfg, train_cfg, path, cache_root, log)
    write_metadata(path, "cnn", audio_cfg, spec_cfg, proc_cfg, arch=train_cfg.arch, dev_eer=out["dev_eer"],
                   best_epoch=out["best_epoch"], train_cfg=asdict(train_cfg), trained_on=str(data_root),
                   n_train_recordings=len(train), n_dev_recordings=len(dev))
    save_history(out["history"], Path(results_dir) / name)
    log(f"Saved {path} (best epoch {out['best_epoch']}, dev EER {out['dev_eer']:.2%})")
    return path


def save_history(history, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "training_history.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plots.save(plots.history_figure(history), out_dir / "training_history.png")


def score_utterances(model_path, utts, cache_root=None, batch_size=32, num_workers=0, log=print) -> dict:
    """Segment- and recording-level P(fake) scores for a list of utterances."""
    detector = Detector.load(model_path)
    if detector.model_type == "svm":
        X, y, groups, attacks, failed = extract_dataset_features(
            utts, detector.audio_cfg, detector.spec_cfg, detector.proc_cfg, cache_root, log=log)
        seg_scores = detector.model.predict_proba(X)
        ids, rec_scores = aggregate_by_recording(seg_scores, groups)
        by_id = {u.utt_id: u for u in utts}
        return {
            "segment_scores": seg_scores, "segment_labels": y, "segment_groups": groups,
            "recording_ids": ids, "recording_scores": rec_scores,
            "recording_labels": np.array([by_id[i].label for i in ids]),
            "recording_attacks": np.array([by_id[i].attack for i in ids]),
            "skipped": [f[0] for f in failed],
        }
    from src.cnn_training import make_eval_loader, predict_loader
    loader = make_eval_loader(utts, detector.audio_cfg, detector.spec_cfg, detector.proc_cfg, batch_size,
                              num_workers, cache_root)
    return predict_loader(detector.model, loader, detector.device, utts)


def evaluate(model_path, utts, tag: str, results_dir=RESULTS_DIR, cache_root=None, batch_size=32, num_workers=0,
             log=print) -> dict:
    """Score `utts`, compute metrics and save metrics.json, scores.csv and figures under results/<model>/<tag>/."""
    model_path = Path(model_path)
    out_dir = Path(results_dir) / model_path.stem / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s = score_utterances(model_path, utts, cache_root, batch_size, num_workers, log)
    meta = json.loads(model_path.with_suffix(".json").read_text())

    rec = classification_metrics(s["recording_labels"], s["recording_scores"])
    seg = classification_metrics(s["segment_labels"], s["segment_scores"])
    attacks = per_attack_eer(s["recording_labels"], s["recording_scores"], s["recording_attacks"])
    metrics = {
        "model": model_path.stem,
        "model_type": meta["model_type"],
        "arch": meta.get("arch"),
        "representation": meta["spec_cfg"]["representation"],
        "processing": meta["proc_cfg"]["chain"],
        "split": tag,
        "recording_level": rec,
        "segment_level": seg,
        "per_attack_eer": attacks,
        "skipped_recordings": len(s["skipped"]),
        "seconds": time.time() - t0,
        "roc": roc_points(s["recording_labels"], s["recording_scores"]),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out_dir / "scores.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["utterance", "label", "attack", "p_fake"])
        for row in zip(s["recording_ids"], s["recording_labels"], s["recording_attacks"], s["recording_scores"]):
            writer.writerow([row[0], int(row[1]), row[2], f"{row[3]:.6f}"])

    title = f"{model_path.stem} ({tag}, recording level)"
    plots.save(plots.confusion_matrix_figure(rec["confusion_matrix"], title), out_dir / "confusion_matrix.png")
    plots.save(plots.roc_figure({model_path.stem: metrics["roc"]}, f"ROC: {title}"), out_dir / "roc.png")
    log(f"{model_path.stem} on {tag}: recording EER {rec['eer']:.2%} (threshold {rec['eer_threshold']:.3f}), "
        f"accuracy {rec['accuracy']:.2%}, F1 {rec['f1']:.3f}; segment EER {seg['eer']:.2%}")
    return metrics


def _row(m: dict) -> dict:
    r, s = m["recording_level"], m["segment_level"]
    return {
        "name": m["model"], "model": m["model_type"], "arch": m.get("arch"), "representation": m["representation"],
        "processing": m["processing"], "split": m["split"], "n_recordings": r["n"],
        "accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"], "precision": r["precision"],
        "recall": r["recall"], "f1": r["f1"], "eer": r["eer"], "eer_threshold": r["eer_threshold"],
        "roc_auc": r["roc_auc"], "segment_eer": s["eer"], "n_segments": s["n"],
    }


def collect_results(results_dir=RESULTS_DIR, split="eval") -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(results_dir).glob(f"*/{split}/metrics.json"))]


def summarize_results(results_dir=RESULTS_DIR, split="eval", log=print) -> list[dict]:
    """Write summary.csv, summary.md and comparison charts for all evaluated models."""
    results_dir = Path(results_dir)
    metrics = collect_results(results_dir, split)
    if not metrics:
        log(f"No results found under {results_dir}/*/{split}/metrics.json")
        return []
    rows = [_row(m) for m in metrics]
    by_name = {r["name"]: r for r in rows}

    with open(results_dir / f"summary_{split}.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    pct = lambda v: f"{v * 100:.2f}"  # noqa: E731
    lines = [f"# Results on the {split} split (recording level, threshold 0.5)", "",
             "| Model | Accuracy | Balanced acc. | Precision | Recall | F1 | EER | EER threshold | AUC |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {pct(r['accuracy'])} | {pct(r['balanced_accuracy'])} | {pct(r['precision'])} | "
                     f"{pct(r['recall'])} | {pct(r['f1'])} | {pct(r['eer'])} | {r['eer_threshold']:.3f} | "
                     f"{r['roc_auc']:.3f} |")
    lines.append("")
    lines.append("All values except threshold and AUC are percentages. Precision, recall and F1 treat "
                 "AI-generated speech as the positive class.")

    for title, pairs in EXPERIMENTS.items():
        present = [(a, b) for a, b in pairs if a in by_name and b in by_name]
        lines += ["", f"## {title}", ""]
        if not present:
            lines.append("Not run yet: the required models have not been evaluated.")
            continue
        lines += ["| Baseline | Compared with | EER (baseline) | EER (compared) | Change in EER (points) |",
                  "|---|---|---|---|---|"]
        chart_rows = []
        for a, b in present:
            ea, eb = by_name[a]["eer"], by_name[b]["eer"]
            lines.append(f"| {a} | {b} | {pct(ea)} | {pct(eb)} | {(eb - ea) * 100:+.2f} |")
            for n in (a, b):
                if by_name[n] not in chart_rows:
                    chart_rows.append(by_name[n])
        slug = title.split(":")[0].lower().replace(" ", "_")
        plots.save(plots.comparison_figure(chart_rows, title=f"{title} ({split}, recording level)"),
                   results_dir / "comparison" / f"{slug}_{split}.png")

    curves = {m["model"]: m["roc"] for m in metrics}
    plots.save(plots.roc_figure(curves, f"ROC curves ({split}, recording level)"),
               results_dir / "comparison" / f"roc_all_{split}.png")
    plots.save(plots.comparison_figure(rows, title=f"All models ({split}, recording level)"),
               results_dir / "comparison" / f"all_models_{split}.png")
    attack_lines = _attack_table(metrics)
    if attack_lines:
        lines += ["", "## EER per attack system (%)", ""] + attack_lines
    (results_dir / f"summary_{split}.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return rows


def _attack_table(metrics):
    attacks = sorted({a for m in metrics for a in m["per_attack_eer"]})
    if not attacks or attacks == ["-"]:
        return []
    lines = ["| Model | " + " | ".join(attacks) + " |", "|---|" + "---|" * len(attacks)]
    for m in metrics:
        vals = [f"{m['per_attack_eer'][a] * 100:.2f}" if a in m["per_attack_eer"] else "-" for a in attacks]
        lines.append(f"| {m['model']} | " + " | ".join(vals) + " |")
    return lines
