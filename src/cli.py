"""Command-line options shared by the scripts."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from config import CACHE_DIR, DEFAULT_DATA_ROOT, AudioConfig, ProcessingConfig, SpectrogramConfig, TrainConfig
from src.image_processing import CHAINS


def add_data_args(p: argparse.ArgumentParser):
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                   help="Folder containing LA/ from ASVspoof 2019 (default: $ASVSPOOF_ROOT or data/ASVspoof2019)")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help=f"Cache spectrograms on disk (e.g. {CACHE_DIR}); speeds up repeated runs")


def add_representation_args(p: argparse.ArgumentParser):
    p.add_argument("--representation", choices=["mel", "linear"], default="mel")
    p.add_argument("--processing", default="original",
                   help=f"Image-processing chain: one of {list(CHAINS)} or steps joined by '+', e.g. median+clahe")


def add_train_args(p: argparse.ArgumentParser):
    d = TrainConfig()
    p.add_argument("--arch", choices=["cnn", "resnet18"], default=d.arch)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.learning_rate)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--balance", choices=["weights", "sampler"], default=d.balance,
                   help="Class-imbalance handling: weighted loss or balanced sampling")
    p.add_argument("--num-workers", type=int, default=d.num_workers)
    p.add_argument("--pretrained", action="store_true", help="ImageNet weights for ResNet-18 (downloads once)")
    p.add_argument("--max-train-per-class", type=int, default=None,
                   help="Random per-class subset of the training set, for quicker runs")
    p.add_argument("--max-dev-per-class", type=int, default=None,
                   help="Random per-class subset of the development set, for quicker validation")
    p.add_argument("--seed", type=int, default=d.seed)


def configs_from_args(args) -> tuple[AudioConfig, SpectrogramConfig, ProcessingConfig]:
    return AudioConfig(), SpectrogramConfig(representation=args.representation), ProcessingConfig(chain=args.processing)


def train_config_from_args(args) -> TrainConfig:
    return TrainConfig(arch=args.arch, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr,
                       weight_decay=args.weight_decay, dropout=args.dropout, patience=args.patience,
                       balance=args.balance, num_workers=args.num_workers, pretrained=args.pretrained,
                       max_train_per_class=args.max_train_per_class, max_dev_per_class=args.max_dev_per_class,
                       seed=args.seed)


def setup_logging(log_file: Path | None = None):
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=handlers, force=True)
    return logging.getLogger("dvd").info
