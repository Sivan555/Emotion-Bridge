"""
Select the best Emotion-Bridge model using validation results.

The script reads the project's comparison, ablation, and sensitivity CSV files,
combines their rows, and selects the row with the highest validation macro F1
(or another explicitly selected validation metric).

IMPORTANT:
- Prefer a validation-specific column such as val_macro_f1.
- If your CSV uses unprefixed columns such as macro_f1, only use them when
  you have confirmed those values were calculated on the validation set.
  In that case, pass --metrics-are-validation.
- This script does NOT evaluate models on the test set.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_FILES = [
    Path("results/comparison_table.csv"),
    Path("results/ablation/ablation_results.csv"),
    Path("results/sensitivity/sensitivity_results.csv"),
]

METRIC_ALIASES = {
    "macro_f1": ["val_macro_f1", "validation_macro_f1", "macro_f1"],
    "accuracy": ["val_accuracy", "validation_accuracy", "accuracy"],
    "weighted_f1": ["val_weighted_f1", "validation_weighted_f1", "weighted_f1"],
}

MODEL_PATH_COLUMNS = [
    "model_path",
    "saved_model_path",
    "model_file",
    "checkpoint_path",
]


def normalize(value: object) -> str:
    """Normalize a value for matching a folder or filename."""
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def read_result_files(files: Iterable[Path]) -> pd.DataFrame:
    """Read available result CSVs and retain the source filename."""
    frames: list[pd.DataFrame] = []

    for file_path in files:
        if not file_path.is_file():
            print(f"Skipping missing file: {file_path}")
            continue

        try:
            frame = pd.read_csv(file_path)
        except Exception as exc:
            print(f"Could not read {file_path}: {exc}", file=sys.stderr)
            continue

        if frame.empty:
            print(f"Skipping empty file: {file_path}")
            continue

        frame["source_file"] = str(file_path)
        frames.append(frame)
        print(f"Read {len(frame)} rows from {file_path}")

    if not frames:
        raise FileNotFoundError(
            "No experiment result CSV files were found. "
            "Check the paths supplied with --files."
        )

    return pd.concat(frames, ignore_index=True, sort=False)


def find_metric_column(
    columns: Iterable[str],
    metric: str,
    metrics_are_validation: bool,
) -> str:
    """Find a suitable validation metric column without silently using test data."""
    available = set(columns)
    aliases = METRIC_ALIASES[metric]

    # Always prefer explicitly validation-labelled columns.
    for name in aliases:
        if name.startswith(("val_", "validation_")) and name in available:
            return name

    # Unprefixed metrics are ambiguous, so require an explicit confirmation.
    unprefixed = aliases[-1]
    if unprefixed in available and metrics_are_validation:
        return unprefixed

    if unprefixed in available:
        raise ValueError(
            f"Found '{unprefixed}', but that column does not identify which "
            "dataset it evaluates. If you have verified that it contains "
            "VALIDATION results (not test results), rerun with "
            "--metrics-are-validation."
        )

    raise ValueError(
        f"No validation column found for metric '{metric}'. "
        f"Looked for: {', '.join(aliases)}. "
        f"Available columns: {', '.join(map(str, columns))}"
    )



def find_model_path(row: pd.Series, model_root: Path):
    """Identify a saved model using its experiment name and source CSV."""

    experiment = row.get("experiment")
    source_file = row.get("source_file")

    if pd.isna(experiment):
        return None, "Experiment name is missing"

    experiment = str(experiment).strip()

    # Use the source CSV's parent folder to identify the study.
    if pd.notna(source_file):
        source_parent = Path(str(source_file)).parent

        candidate = (
            model_root
            / source_parent.name
            / experiment
            / "model.keras"
        )

        if candidate.is_file():
            return str(candidate.resolve()), "Matched source study and experiment"

    # Try a direct match under the model root.
    candidate = model_root / experiment / "model.keras"

    if candidate.is_file():
        return str(candidate.resolve()), "Matched experiment folder"

    return None, "Could not uniquely identify the saved model"



def main() -> int:
    parser = argparse.ArgumentParser(
        description="Select the best model using validation experiment results."
    )
    parser.add_argument(
        "--metric",
        choices=sorted(METRIC_ALIASES),
        default="macro_f1",
        help="Validation metric used to rank configurations (default: macro_f1).",
    )
    parser.add_argument(
        "--metrics-are-validation",
        action="store_true",
        help=(
            "Confirm that unprefixed columns such as macro_f1 contain validation "
            "metrics. Do not use this if those columns contain test-set results."
        ),
    )
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        default=DEFAULT_FILES,
        help="Result CSV files to compare.",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path("results"),
        help="Root directory searched for saved .keras models.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/best_model_selection.csv"),
        help="Where to save the selected row.",
    )
    args = parser.parse_args()

    try:
        results = read_result_files(args.files)
        metric_column = find_metric_column(
            results.columns,
            args.metric,
            args.metrics_are_validation,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nSelection stopped: {exc}", file=sys.stderr)
        return 1

    results[metric_column] = pd.to_numeric(
        results[metric_column], errors="coerce"
    )
    valid_results = results.dropna(subset=[metric_column]).copy()

    if valid_results.empty:
        print(
            f"No numeric values were found in '{metric_column}'.",
            file=sys.stderr,
        )
        return 1

    # If multiple rows refer to the same experiment/configuration, each row
    # remains a candidate. The highest validation metric wins.
    best = valid_results.loc[valid_results[metric_column].idxmax()]
    model_path, model_path_note = find_model_path(best, args.model_root)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected = best.to_frame().T
    selected["selected_metric"] = metric_column
    selected["selected_model_path"] = model_path or ""
    selected["model_path_note"] = model_path_note
    selected.to_csv(args.output, index=False)

    print("\nBEST VALIDATION CONFIGURATION")
    print("=" * 36)
    for column in [
        "experiment",
        "model_type",
        metric_column,
        "accuracy",
        "macro_f1",
        "source_file",
    ]:
        if column in best.index and pd.notna(best[column]):
            print(f"{column}: {best[column]}")

    print(f"\nModel path: {model_path or 'NOT IDENTIFIED'}")
    print(f"Model path note: {model_path_note}")
    print(f"Selection record saved to: {args.output}")

    if model_path:
        print("\nNext step:")
        print(
            "Pass this exact model path to evaluation.evaluate for the "
            "final test-set evaluation."
        )
    else:
        print(
            "\nBefore final evaluation, identify the correct saved .keras "
            "file. Do not guess which checkpoint belongs to this configuration."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
