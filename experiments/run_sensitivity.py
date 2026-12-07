"""One-factor-at-a-time CNN hyperparameter sensitivity experiments."""

import argparse
import csv
from pathlib import Path

from experiments.runner import PROJECT_ROOT, run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "sensitivity")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    baseline = {"model_type": "cnn", "learning_rate": 1e-3, "kernel_size": 3,
                "augmentation": True, "dropout": True, "third_conv": True,
                "pooling_head": "flatten"}
    experiments = [("baseline", dict(baseline))]
    for value in (1e-4, 3e-4, 3e-3):
        cfg = dict(baseline); cfg["learning_rate"] = value
        experiments.append((f"learning_rate_{value:g}", cfg))
    for value in (5,):
        cfg = dict(baseline); cfg["kernel_size"] = value
        experiments.append((f"kernel_size_{value}", cfg))

    rows = []
    for name, config in experiments:
        metrics = run_experiment(name, config, args.output_dir, args.seed, args.epochs)
        rows.append({"experiment": name, **config, **metrics})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "sensitivity_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print(f"Sensitivity table saved to: {csv_path}")


if __name__ == "__main__":
    main()
