"""Train one model on the ASVspoof 2019 LA training set, selecting it on the development set.

Examples:
    python train.py --model svm --representation mel --processing original
    python train.py --model cnn --representation mel --processing enhanced --epochs 30
    python train.py --model cnn --arch resnet18 --representation mel --processing original
"""
import argparse
import sys
from pathlib import Path

from config import MODELS_DIR, RESULTS_DIR
from src.cli import (add_data_args, add_representation_args, add_train_args, configs_from_args, setup_logging,
                     train_config_from_args)
from src.dataset import DatasetError
from src.experiment import run_name, train_cnn_model, train_svm


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["cnn", "svm"], required=True)
    p.add_argument("--name", help="Output name (default: <model>_<representation>_<processing>)")
    p.add_argument("--svm-C", type=float, nargs="+", default=[0.1, 1.0, 10.0], help="C values to try on dev")
    p.add_argument("--n-jobs", type=int, default=-1, help="Parallel feature-extraction jobs for the SVM")
    p.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    add_data_args(p)
    add_representation_args(p)
    add_train_args(p)
    args = p.parse_args(argv)

    audio_cfg, spec_cfg, proc_cfg = configs_from_args(args)
    name = args.name or run_name(args.model, args.representation, args.processing, args.arch)
    log = setup_logging(args.results_dir / name / "train.log")
    try:
        if args.model == "svm":
            train_svm(args.data_root, name, audio_cfg, spec_cfg, proc_cfg, args.max_train_per_class,
                      args.max_dev_per_class, args.cache_dir, {"C": args.svm_C, "gamma": ["scale"]}, args.n_jobs,
                      args.models_dir, log)
        else:
            try:
                import torch  # noqa: F401
            except ImportError:
                sys.exit("PyTorch is required for CNN training: pip install torch torchvision")
            train_cnn_model(args.data_root, name, audio_cfg, spec_cfg, proc_cfg, train_config_from_args(args),
                            args.cache_dir, args.models_dir, args.results_dir, log)
    except DatasetError as exc:
        sys.exit(f"Dataset error: {exc}")


if __name__ == "__main__":
    main()
