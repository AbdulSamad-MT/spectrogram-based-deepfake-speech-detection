"""Evaluate a trained model on an ASVspoof split, or on two folders of real and fake audio.

Examples:
    python evaluate.py --model models/cnn_mel_original.pt                 # official eval split
    python evaluate.py --model models/svm_mel_original.joblib --split dev
    python evaluate.py --model models/cnn_mel_original.pt --real-dir data/LJSpeech-1.1/wavs \\
        --fake-dir data/wavefake --tag wavefake                            # external generalisation test
"""
import argparse
import sys
from pathlib import Path

from config import RESULTS_DIR
from src.cli import add_data_args, setup_logging
from src.dataset import DatasetError, load_folder_pair, load_protocol, subsample, summarize
from src.experiment import evaluate
from src.inference import ModelUnavailable


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, nargs="+", required=True, help="One or more .pt / .joblib model files")
    p.add_argument("--split", choices=["dev", "eval"], default="eval")
    p.add_argument("--real-dir", type=Path, help="Folder of real recordings (instead of an ASVspoof split)")
    p.add_argument("--fake-dir", type=Path, help="Folder of generated recordings (instead of an ASVspoof split)")
    p.add_argument("--tag", help="Name of the result folder (default: the split name, or 'external')")
    p.add_argument("--max-per-class", type=int, default=None, help="Evaluate on a random per-class subset")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    add_data_args(p)
    args = p.parse_args(argv)
    log = setup_logging()

    try:
        if args.real_dir or args.fake_dir:
            if not (args.real_dir and args.fake_dir):
                sys.exit("--real-dir and --fake-dir must be given together.")
            utts, tag = load_folder_pair(args.real_dir, args.fake_dir), args.tag or "external"
        else:
            utts, tag = load_protocol(args.data_root, args.split), args.tag or args.split
    except DatasetError as exc:
        sys.exit(f"Dataset error: {exc}")
    utts = subsample(utts, args.max_per_class)
    if args.max_per_class:
        tag = f"{tag}_subset{args.max_per_class}"
    log(f"Evaluating on {tag}: {summarize(utts)}")

    for model_path in args.model:
        try:
            evaluate(model_path, utts, tag, args.results_dir, args.cache_dir, args.batch_size, args.num_workers, log)
        except ModelUnavailable as exc:
            log(f"Skipping {model_path}: {exc}")


if __name__ == "__main__":
    main()
