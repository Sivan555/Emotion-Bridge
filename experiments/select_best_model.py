"""Select the best Emotion-Bridge model using validation experiment results.

The script combines the model-comparison, ablation, and sensitivity CSV files,
selects the row with the highest requested validation metric, and identifies
the saved Keras model for that experiment.

Unprefixed metrics (for example, ``macro_f1``) are accepted only when the user
explicitly confirms that they were calculated on the validation split by using
``--metrics-are-validation``. This script never evaluates the test set.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_FILES = [
    PROJECT_ROOT / "results" / "comparison_table.csv",
    PROJECT_ROOT / "results" / "ablation" / "ablation_results.csv",
    PROJECT_ROOT / "results" / "sensitivity" / "sensitivity_results.csv",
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
    """Read available result CSVs and record which file supplied each row."""
    frames: list[pd.DataFrame] = []

    for file_path in files:
        file_path = Path(file_path)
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

        # Keep the source path so the model can be located when a CSV does not
        # contain its own model_path column (as with ablation/sensitivity CSVs).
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
    """Find a validation metric without silently accepting ambiguous metrics."""
    available = set(columns)
    aliases = METRIC_ALIASES[metric]

    # Prefer explicitly validation-labelled columns.
    for name in aliases:
        if name.startswith(("val_", "validation_")) and name in available:
            return name

    # The current project CSVs use unprefixed names, so require confirmation.
    unprefixed = aliases[-1]
    if unprefixed in available and metrics_are_validation:
        return unprefixed

    if unprefixed in available:
        raise ValueError(
            f"Found '{unprefixed}', but that column does not identify which "
            "dataset it evaluates. If you verified that it contains VALIDATION "
            "results (not test results), rerun with --metrics-are-validation."
        )

    raise ValueError(
        f"No validation column found for metric '{metric}'. Looked for: "
        f"{', '.join(aliases)}. Available columns: "
        f"{', '.join(map(str, columns))}"
    )


def _existing_path(path_value: object) -> Path | None:
    """Resolve a CSV-provided path against the current and project directories."""
    if pd.isna(path_value) or not str(path_value).strip():
        return None

    raw_path = Path(str(path_value).strip()).expanduser()
    candidates = [raw_path] if raw_path.is_absolute() else [
        Path.cwd() / raw_path,
        PROJECT_ROOT / raw_path,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def find_model_path(row: pd.Series, model_root: Path) -> tuple[str | None, str]:
    """Find the saved model, preferring the explicit path stored in its CSV."""
    # 1. Prefer the exact path recorded by compare_results.py.
    for column in MODEL_PATH_COLUMNS:
        if column not in row.index:
            continue
        candidate = _existing_path(row.get(column))
        if candidate is not None:
            return str(candidate), f"Matched saved path in CSV column '{column}'"

    experiment_value = row.get("experiment")
    if pd.isna(experiment_value) or not str(experiment_value).strip():
        return None, "Experiment name is missing and no valid model path was provided"

    experiment = str(experiment_value).strip()
    model_root = Path(model_root)
    if not model_root.is_absolute():
        model_root = PROJECT_ROOT / model_root

    # 2. Use the source CSV to identify the experiment-study folder.
    source_value = row.get("source_file")
    if pd.notna(source_value):
        source_path = Path(str(source_value))
        source_folder = source_path.parent.name.lower()

        if source_folder in {"ablation", "sensitivity", "algorithm_comparison"}:
            candidate = model_root / source_folder / experiment / "model.keras"
            if candidate.is_file():
                return str(candidate.resolve()), "Matched source study and experiment"

        # comparison_table.csv is stored in results/, while its model files are
        # stored in results/algorithm_comparison/.
        if source_path.name.lower() == "comparison_table.csv":
            candidate = model_root / "algorithm_comparison" / experiment / "model.keras"
            if candidate.is_file():
                return str(candidate.resolve()), "Matched model-comparison experiment"

    # 3. Last fallback: direct experiment folder under model_root.
    candidate = model_root / experiment / "model.keras"
    if candidate.is_file():
        return str(candidate.resolve()), "Matched experiment folder under model root"

    return None, "No existing model file matched the selected experiment"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Select the best saved model using validation experiment results."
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
            "Confirm that unprefixed metric columns such as macro_f1 contain "
            "validation metrics, not test metrics."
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
        default=PROJECT_ROOT / "results",
        help="Root directory containing experiment model folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "best_model_selection.csv",
        help="Where to save the selected result row.",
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

    results[metric_column] = pd.to_numeric(results[metric_column], errors="coerce")
    valid_results = results.dropna(subset=[metric_column]).copy()

    if valid_results.empty:
        print(f"No numeric values were found in '{metric_column}'.", file=sys.stderr)
        return 1

    # A higher F1 or accuracy is better. Every candidate row is considered.
    best = valid_results.loc[valid_results[metric_column].idxmax()]
    model_path, model_path_note = find_model_path(best, args.model_root)

    output_path = args.output
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected = best.to_frame().T
    selected["selected_metric"] = metric_column
    selected["selected_model_path"] = model_path or ""
    selected["model_path_note"] = model_path_note
    selected.to_csv(output_path, index=False)

    print("\nBEST VALIDATION CONFIGURATION")
    print("=" * 36)
    for column in ["experiment", "model_type", metric_column, "accuracy", "macro_f1", "source_file"]:
        if column in best.index and pd.notna(best[column]):
            print(f"{column}: {best[column]}")

    print(f"\nModel path: {model_path or 'NOT IDENTIFIED'}")
    print(f"Model path note: {model_path_note}")
    print(f"Selection record saved to: {output_path.resolve()}")

    if model_path:
        print("\nNext step:")
        print("Use this exact model path with evaluation.evaluate for final test-set evaluation.")
        return 0

    print(
        "\nSelection was saved, but no existing model file was found. "
        "Do not run final evaluation until the correct model path is identified."
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
