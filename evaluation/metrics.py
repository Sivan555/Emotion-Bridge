"""Shared classification metrics for experiment runs."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def evaluate_dataset(model, dataset, output_path=None):
    """Return accuracy and macro/weighted precision, recall, and F1."""
    actual, predicted = [], []
    for images, labels in dataset:
        probabilities = model.predict(images, verbose=0)
        actual.extend(labels.numpy().astype(int).tolist())
        predicted.extend(np.argmax(probabilities, axis=1).astype(int).tolist())

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        actual, predicted, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        actual, predicted, average="weighted", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "sample_count": len(actual),
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
