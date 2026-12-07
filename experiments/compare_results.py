"""Collect experiment metrics JSON files into a comparison CSV."""

import argparse
import csv
import json
from pathlib import Path

from tensorflow.keras.models import load_model

from experiments.runner import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "comparison_table.csv")
    args = parser.parse_args()

    rows = []
    for metrics_path in sorted(args.results_dir.rglob("metrics.json")):
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"Skipping {metrics_path}: {error}")
            continue
        config_path = metrics_path.with_name("config.json")
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        model_path = metrics_path.parent / "model.keras"
        parameter_count = load_model(model_path).count_params() if model_path.exists() else ""
        rows.append({
            "experiment": config.get("name", metrics_path.parent.name),
            "model_type": config.get("model_type", "unknown"),
            "model_path": str(model_path.resolve()) if model_path.exists() else "",
            "parameter_count": parameter_count,
            **metrics
        })

    if not rows:
        raise SystemExit(f"No metrics.json files found under {args.results_dir}. Run experiments first.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print(f"Comparison table saved to: {args.output}")


if __name__ == "__main__":
    main()
