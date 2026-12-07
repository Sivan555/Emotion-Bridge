
"""Plot training/validation loss and accuracy from saved history JSON files."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_history(history_path):
    """Load a history file and combine MobileNetV2 training stages."""

    history_path = Path(history_path)
    history = json.loads(history_path.read_text(encoding="utf-8"))

    # Handle the experiment runner's nested MobileNetV2 history.
    if "head" in history and isinstance(history["head"], dict):
        combined = {}

        for stage in ("head", "fine_tune"):
            if stage not in history:
                continue

            for key, values in history[stage].items():
                combined.setdefault(key, []).extend(values)

        return combined

    # Handle standalone MobileNetV2 stage histories.
    if history_path.name in {"head_history.json", "finetune_history.json"}:
        head_path = history_path.parent / "head_history.json"
        fine_path = history_path.parent / "finetune_history.json"

        combined = {}

        for stage_path in (head_path, fine_path):
            if not stage_path.exists():
                continue

            stage_history = json.loads(
                stage_path.read_text(encoding="utf-8")
            )

            for key, values in stage_history.items():
                combined.setdefault(key, []).extend(values)

        return combined

    return history


def plot_one(history_path):
    history_path = Path(history_path)
    history = load_history(history_path)
    output_dir = history_path.parent

    metrics = [
        ("accuracy", "val_accuracy", "accuracy"),
        ("loss", "val_loss", "loss"),
    ]

    for train_key, val_key, metric_name in metrics:
        if train_key not in history:
            continue

        plt.figure(figsize=(8, 5))

        plt.plot(
            range(1, len(history[train_key]) + 1),
            history[train_key],
            label=f"Training {metric_name}",
        )

        if val_key in history:
            plt.plot(
                range(1, len(history[val_key]) + 1),
                history[val_key],
                label=f"Validation {metric_name}",
            )

        plt.xlabel("Epoch")
        plt.ylabel(metric_name.capitalize())
        plt.title(
            f"{metric_name.capitalize()} vs. epoch — {output_dir.name}"
        )
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        destination = output_dir / f"{metric_name}_curve.png"
        plt.savefig(destination, dpi=150)
        plt.close()

        print(f"Saved: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "history",
        nargs="*",
        type=Path,
        help="Specific history JSON files to plot.",
    )

    args = parser.parse_args()

    if args.history:
        histories = args.history
    else:
        search_dirs = [
            PROJECT_ROOT / "results",
            PROJECT_ROOT / "models",
        ]

        histories = []

        for search_dir in search_dirs:
            if not search_dir.exists():
                continue

            histories.extend(search_dir.rglob("history.json"))

            for head_path in search_dir.rglob("head_history.json"):
                if not (head_path.parent / "history.json").exists():
                    histories.append(head_path)

        histories = sorted(set(histories))

        # Include combined experiment histories.
        histories = list(search_dir.rglob("history.json"))

        # Include standalone MobileNetV2 histories.
        for head_path in search_dir.rglob("head_history.json"):
            if not (head_path.parent / "history.json").exists():
                histories.append(head_path)

        histories = sorted(set(histories))

    if not histories:
        raise SystemExit(
            "No training history files found. Run training first."
        )

    for path in histories:
        plot_one(path)


if __name__ == "__main__":
    main()
