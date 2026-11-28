"""Run the three comparisons from the proposal and build the result tables.

    python experiments.py run                  # train + evaluate all six standard models
    python experiments.py run --only svm       # just the SVM baselines (no PyTorch needed)
    python experiments.py run --skip-existing  # resume, reusing models already in models/
    python experiments.py summarize            # rebuild results/summary_eval.{csv,md} and charts

Standard models: SVM and CNN on log-mel spectrograms with and without the
"enhanced" image-processing chain, and the CNN on linear-frequency spectrograms.
Every model is selected on the development set and scored once on the
evaluation set.
"""
import argparse
import sys
from pathlib import Path

from config import MODELS_DIR, RESULTS_DIR, AudioConfig, ProcessingConfig, SpectrogramConfig
from src.cli import add_data_args, add_train_args, setup_logging, train_config_from_args
from src.dataset import DatasetError, load_protocol, subsample
from src.experiment import STANDARD_RUNS, evaluate, run_name, summarize_results, train_cnn_model, train_svm
from src.inference import torch_available


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--only", choices=["svm", "cnn"], help="Run only one model family")
    run.add_argument("--skip-existing", action="store_true", help="Reuse trained models already in --models-dir")
    run.add_argument("--max-eval-per-class", type=int, default=None,
                     help="Evaluate on a per-class subset of the eval split (reported under eval_subsetN)")
    run.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    run.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    add_data_args(run)
    add_train_args(run)
    summ = sub.add_parser("summarize")
    summ.add_argument("--split", default="eval", help="Result folder name, e.g. eval, dev, eval_subset500")
    summ.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = p.parse_args(argv)

    if args.command == "summarize":
        log = setup_logging()
        summarize_results(args.results_dir, args.split, log)
        return

    log = setup_logging(args.results_dir / "experiments.log")
    runs = [r for r in STANDARD_RUNS if args.only in (None, r[0])]
    if any(r[0] == "cnn" for r in runs) and not torch_available():
        log("PyTorch is not installed: CNN runs will be skipped. Install it with: pip install torch torchvision")
        runs = [r for r in runs if r[0] != "cnn"]
    train_cfg = train_config_from_args(args)

    try:
        eval_utts = subsample(load_protocol(args.data_root, "eval"), args.max_eval_per_class)
        tag = f"eval_subset{args.max_eval_per_class}" if args.max_eval_per_class else "eval"
        for model, rep, chain in runs:
            name = run_name(model, rep, chain, train_cfg.arch)
            suffix = ".joblib" if model == "svm" else ".pt"
            path = args.models_dir / f"{name}{suffix}"
            audio_cfg, spec_cfg, proc_cfg = AudioConfig(), SpectrogramConfig(representation=rep), ProcessingConfig(chain)
            log(f"===== {name} =====")
            # The .json sidecar is written only after training finishes, so a checkpoint
            # left by an interrupted run is retrained rather than reused.
            finished = path.exists() and path.with_suffix(".json").exists()
            if not (args.skip_existing and finished):
                if model == "svm":
                    path = train_svm(args.data_root, name, audio_cfg, spec_cfg, proc_cfg, train_cfg.max_train_per_class,
                                     train_cfg.max_dev_per_class, args.cache_dir, models_dir=args.models_dir, log=log)
                else:
                    path = train_cnn_model(args.data_root, name, audio_cfg, spec_cfg, proc_cfg, train_cfg,
                                           args.cache_dir, args.models_dir, args.results_dir, log)
            if args.skip_existing and finished and (args.results_dir / name / tag / "metrics.json").exists():
                log(f"{name}: already trained and evaluated, skipping")
                continue
            evaluate(path, eval_utts, tag, args.results_dir, args.cache_dir, train_cfg.batch_size,
                     train_cfg.num_workers, log)
    except DatasetError as exc:
        sys.exit(f"Dataset error: {exc}")
    summarize_results(args.results_dir, tag, log)


if __name__ == "__main__":
    main()
