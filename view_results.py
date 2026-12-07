
"""Display model comparison, ablation, and sensitivity results separately."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

RESULT_FILES = {
    "MODEL COMPARISON": RESULTS_DIR / "comparison_table.csv",
    "ABLATION STUDY": RESULTS_DIR / "ablation" / "ablation_results.csv",
    "SENSITIVITY STUDY": RESULTS_DIR / "sensitivity" / "sensitivity_results.csv",
}


def load_results(file_path):
    """Load a CSV file and return its DataFrame."""
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return None

    try:
        results = pd.read_csv(file_path)
    except (OSError, pd.errors.ParserError) as error:
        print(f"Could not read {file_path}: {error}")
        return None

    if results.empty:
        print(f"The file is empty: {file_path}")
        return None

    return results


def display_best_results(results):
    """Display the best accuracy and macro F1 within one study."""
    for metric in ["accuracy", "macro_f1"]:
        if metric not in results.columns:
            continue

        values = pd.to_numeric(results[metric], errors="coerce")
        valid = results.loc[values.notna()].copy()
        valid[metric] = values.loc[values.notna()]

        if valid.empty:
            continue

        best = valid.loc[valid[metric].idxmax()]

        print(f"\nBest {metric.replace('_', ' ')}: {best[metric]:.4f}")

        # Identify the experiment or model.
        if "experiment" in results.columns:
            print(f"Experiment: {best['experiment']}")

        if "model_type" in results.columns:
            print(f"Model type: {best['model_type']}")


def display_study(title, file_path, required_experiments=None):
    """Display and analyze one study independently."""
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    results = load_results(file_path)

    if results is None:
        return None

    print(f"\nSource: {file_path}")
    print("\nCSV columns:")
    print(results.columns.tolist())

    # Restrict model comparison to the two actual algorithms.
    if required_experiments is not None:
        if "experiment" not in results.columns:
            print("Cannot filter model comparison: missing experiment column.")
            return None

        results = results[
            results["experiment"].isin(required_experiments)
        ].copy()

        if results.empty:
            print("No matching model comparison experiments were found.")
            return results

    print("\nResults:")
    print(results.to_string(index=False))

    print("\n" + "-" * 75)
    print(f"{title} - BEST RESULTS")
    print("-" * 75)

    display_best_results(results)

    # Rank configurations within this study only.
    if "macro_f1" in results.columns:
        metric = "macro_f1"
    elif "accuracy" in results.columns:
        metric = "accuracy"
    else:
        metric = None

    if metric:
        ranked = results.copy()
        ranked[metric] = pd.to_numeric(ranked[metric], errors="coerce")
        ranked = ranked.sort_values(
            by=metric,
            ascending=False,
            na_position="last",
        )

        print(f"\nRanked by {metric.replace('_', ' ')}:")
        print(ranked.to_string(index=False))

    return results


def main():
    # Each study is loaded from its own CSV.
    model_results = display_study(
        "MODEL COMPARISON: BASELINE CNN VS. MOBILENETV2",
        RESULT_FILES["MODEL COMPARISON"],
        required_experiments=["baseline_cnn", "mobilenetv2"],
    )

    ablation_results = display_study(
        "ABLATION STUDY",
        RESULT_FILES["ABLATION STUDY"],
    )

    sensitivity_results = display_study(
        "SENSITIVITY STUDY",
        RESULT_FILES["SENSITIVITY STUDY"],
    )

    # Final summary keeps all study counts independent.
    print("\n" + "=" * 75)
    print("STUDY SUMMARY")
    print("=" * 75)

    studies = {
        "Model comparison": model_results,
        "Ablation study": ablation_results,
        "Sensitivity study": sensitivity_results,
    }

    for name, results in studies.items():
        if results is None:
            print(f"{name}: unavailable")
        else:
            print(f"{name}: {len(results)} experiment(s)")

    print("\nFinished displaying all studies separately.")


if __name__ == "__main__":
    main()
