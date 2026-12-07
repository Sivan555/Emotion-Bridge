"""Train CNN and MobileNetV2 with their selected configurations for comparison."""

import argparse
from pathlib import Path

from experiments.runner import PROJECT_ROOT, run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10, help="Total approximate epochs per algorithm")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "algorithm_comparison")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cnn_config = {
        "model_type": "cnn", "learning_rate": 1e-3, "kernel_size": 3,
        "augmentation": True, "dropout": True, "third_conv": True,
        "pooling_head": "flatten",
    }
    mobilenet_config = {
        "model_type": "mobilenet", "learning_rate": 1e-4,
        "fine_tune_learning_rate": 1e-5, "unfreeze_layers": 20,
        "augmentation": True, "classifier_dropout": True,
        "fine_tune": True,
        "head_epochs": max(1, args.epochs // 2),
        "fine_tune_epochs": max(1, args.epochs - args.epochs // 2),
    }
    run_experiment("baseline_cnn", cnn_config, args.output_dir, args.seed, args.epochs)
    run_experiment("mobilenetv2", mobilenet_config, args.output_dir, args.seed, args.epochs)
    print("Both algorithms were evaluated on the validation split. See compare_results.py for the table.")


if __name__ == "__main__":
    main()
