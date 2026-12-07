"""Evaluate a trained CNN or MobileNetV2 model on the held-out test set."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from tensorflow.keras.models import load_model

from evaluation.metrics import evaluate_dataset
from preprocessing.preprocess import prepare_cnn_dataset, prepare_mobilenet_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def evaluate(model_path, test_dataset, results_path, confusion_matrix_path, metrics_json_path=None):
    model = load_model(model_path)
    true_labels, predicted_labels = [], []
    for images, labels in test_dataset:
        predictions = model.predict(images, verbose=0)
        true_labels.extend(labels.numpy().astype(int).tolist())
        predicted_labels.extend(np.argmax(predictions, axis=1).astype(int).tolist())

    report = classification_report(true_labels, predicted_labels, target_names=CLASS_NAMES, zero_division=0)
    matrix = confusion_matrix(true_labels, predicted_labels)
    results_path = Path(results_path)
    confusion_matrix_path = Path(confusion_matrix_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(f"Classification Report:\n{report}\n", encoding="utf-8")

    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CLASS_NAMES)
    display.plot(xticks_rotation=45, cmap="Blues")
    plt.tight_layout()
    plt.savefig(confusion_matrix_path, dpi=150)
    plt.close()

    # Evaluate the same held-out set to produce structured metrics for tables.
    metrics = evaluate_dataset(model, test_dataset, metrics_json_path)
    print(json.dumps(metrics, indent=2))
    print(f"Classification report: {results_path}")
    print(f"Confusion matrix: {confusion_matrix_path}")
    if metrics_json_path:
        print(f"Machine-readable metrics: {metrics_json_path}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "baseline_cnn.keras")
    parser.add_argument("--model-type", choices=["cnn", "mobilenet"], default=None)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--confusion-matrix", type=Path, default=None)
    parser.add_argument("--metrics-json", type=Path, default=None)
    args = parser.parse_args()

    model_type = args.model_type or ("mobilenet" if "mobilenet" in args.model.name.lower() else "cnn")
    if model_type == "mobilenet":
        test_ds = prepare_mobilenet_dataset("test", shuffle=False)
        default_name = "mobilenet"
    else:
        test_ds = prepare_cnn_dataset("test", shuffle=False)
        default_name = "cnn"
    output_dir = PROJECT_ROOT / "results" / "final_test" / default_name
    evaluate(
        args.model, test_ds,
        args.results or output_dir / "classification_report.txt",
        args.confusion_matrix or output_dir / "confusion_matrix.png",
        args.metrics_json or output_dir / "metrics.json",
    )


if __name__ == "__main__":
    main()
