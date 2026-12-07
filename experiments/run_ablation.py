"""CNN ablation study: change one component from the same baseline at a time."""

import argparse
import csv
from pathlib import Path

from experiments.runner import PROJECT_ROOT, run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "ablation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    baseline = {"model_type": "cnn", "learning_rate": 1e-3, "kernel_size": 3,
                "augmentation": True, "dropout": True, "third_conv": True,
                "pooling_head": "flatten"}
    cases = [
        ("full_model", dict(baseline)),
        ("without_augmentation", {**baseline, "augmentation": False}),
        ("without_dropout", {**baseline, "dropout": False}),
        ("without_third_conv", {**baseline, "third_conv": False}),
        ("global_average_pooling", {**baseline, "pooling_head": "global_average"}),
    ]
    rows = []
    for name, config in cases:
        metrics = run_experiment(name, config, args.output_dir, args.seed, args.epochs)
        rows.append({"experiment": name, **config, **metrics})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "ablation_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print(f"Ablation table saved to: {csv_path}")


if __name__ == "__main__":
    main()
