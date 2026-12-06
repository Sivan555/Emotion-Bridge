"""Model evaluation entrypoint for CNN and MobileNetV2."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from tensorflow.keras.models import load_model

from preprocessing.preprocess import (
    prepare_cnn_dataset,
    prepare_mobilenet_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]


def evaluate(
    model_path,
    test_dataset,
    results_path,
    confusion_matrix_path,
):
    """Evaluate a saved model using the project's metrics."""

    model = load_model(model_path)

    true_labels = []
    predicted_labels = []

    for images, labels in test_dataset:
        predictions = model.predict(
            images,
            verbose=0,
        )

        predicted_classes = np.argmax(
            predictions,
            axis=1,
        )

        true_labels.extend(
            labels.numpy()
        )

        predicted_labels.extend(
            predicted_classes
        )

    accuracy = accuracy_score(
        true_labels,
        predicted_labels,
    )

    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        "Classification Report:"
    )

    print(report)

    with open(results_path, "w") as file:
        file.write(
            f"Accuracy: {accuracy:.4f}\n"
        )

        file.write(
            "Classification Report:\n"
        )

        file.write(report)

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
    )

    confusion_display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )

    confusion_display.plot(
        xticks_rotation=45
    )

    plt.tight_layout()

    plt.savefig(
        confusion_matrix_path
    )

    plt.close()

    print(
        f"Confusion matrix saved to "
        f"{confusion_matrix_path}"
    )

    print(
        f"Results saved to {results_path}"
    )

    print(
        "Evaluation completed."
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        default=(
            PROJECT_ROOT
            / "models"
            / "baseline_cnn.keras"
        ),
    )

    parser.add_argument(
        "--mobilenet",
        action="store_true",
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--confusion-matrix",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    is_mobilenet = (
        args.mobilenet
        or "mobilenet" in args.model.name.lower()
    )

    if is_mobilenet:
        test_dataset = prepare_mobilenet_dataset(
            "test",
            shuffle=False,
        )
    else:
        test_dataset = prepare_cnn_dataset(
            "test",
            shuffle=False,
        )

    if args.results is not None:
        results_path = args.results
    elif is_mobilenet:
        results_path = (
            PROJECT_ROOT
            / "evaluation"
            / "mobilenet_results.txt"
        )
    else:
        results_path = (
            PROJECT_ROOT
            / "evaluation"
            / "results.txt"
        )

    if args.confusion_matrix is not None:
        confusion_matrix_path = args.confusion_matrix
    elif is_mobilenet:
        confusion_matrix_path = (
            PROJECT_ROOT
            / "evaluation"
            / "mobilenet_confusion_matrix.png"
        )
    else:
        confusion_matrix_path = (
            PROJECT_ROOT
            / "evaluation"
            / "confusion_matrix.png"
        )

    evaluate(
        args.model,
        test_dataset,
        results_path,
        confusion_matrix_path,
    )


if __name__ == "__main__":
    main()