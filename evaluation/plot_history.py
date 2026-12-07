"""Plot training/validation loss and accuracy from saved history JSON files."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def plot_one(history_path):
    history_path = Path(history_path)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    output_dir = history_path.parent
    metrics = [("accuracy", "val_accuracy", "accuracy"), ("loss", "val_loss", "loss")]

    # MobileNet experiment runner stores head/fine-tuning histories by stage.
    if "head" in history and isinstance(history["head"], dict):
        combined = {}
        offset = 0
        for stage in ("head", "fine_tune"):
            if stage not in history:
                continue
            stage_history = history[stage]
            for key, values in stage_history.items():
                combined.setdefault(key, []).extend(values)
            offset += len(next(iter(stage_history.values()), []))
        history = combined

    for train_key, val_key, metric_name in metrics:
        if train_key not in history:
            continue
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(history[train_key]) + 1), history[train_key], label=f"Training {metric_name}")
        if val_key in history:
            plt.plot(range(1, len(history[val_key]) + 1), history[val_key], label=f"Validation {metric_name}")
        plt.xlabel("Epoch")
        plt.ylabel(metric_name.capitalize())
        plt.title(f"{metric_name.capitalize()} vs. epoch — {output_dir.name}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        destination = output_dir / f"{metric_name}_curve.png"
        plt.savefig(destination, dpi=150)
        plt.close()
        print(f"Saved: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", nargs="*", type=Path, help="History JSON files. Defaults to results/**/history.json")
    args = parser.parse_args()
    histories = args.history or sorted((PROJECT_ROOT / "results").rglob("history.json"))
    if not histories:
        raise SystemExit("No history.json files found. Run a training experiment first.")
    for path in histories:
        plot_one(path)


if __name__ == "__main__":
    main()
