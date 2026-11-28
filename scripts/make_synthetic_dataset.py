"""Create a small synthetic dataset in the ASVspoof 2019 LA layout for a pipeline smoke test.

    python scripts/make_synthetic_dataset.py --out data/synthetic
    python experiments.py run --only svm --data-root data/synthetic --models-dir models/synthetic \\
        --results-dir results/synthetic

The signals are not speech. Anything trained on them is a technical check only.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.synthetic_data import make_synthetic_asvspoof  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/synthetic"))
    p.add_argument("--real", type=int, default=30, help="Real recordings per split")
    p.add_argument("--fake", type=int, default=60, help="Fake recordings per split")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    counts = {s: (args.real, args.fake) for s in ("train", "dev", "eval")}
    root = make_synthetic_asvspoof(args.out, counts, args.seed)
    print(f"Synthetic dataset written to {root}")


if __name__ == "__main__":
    main()
