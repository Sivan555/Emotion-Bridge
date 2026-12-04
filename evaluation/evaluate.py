"""Model evaluation entrypoint."""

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

from preprocessing.preprocess import prepare_cnn_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "baseline_cnn.keras"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results.txt"
CONFUSION_MATRIX_PATH = (
    PROJECT_ROOT / "evaluation" / "confusion_matrix.png"
)

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]


test_dataset = prepare_cnn_dataset("test", shuffle=False)
model = load_model(MODEL_PATH)

true_labels = []
predicted_labels = []

for images, labels in test_dataset:
    predictions = model.predict(images, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)

    true_labels.extend(labels.numpy())
    predicted_labels.extend(predicted_classes)

accuracy = accuracy_score(true_labels, predicted_labels)

report = classification_report(
    true_labels,
    predicted_labels,
    target_names=CLASS_NAMES,
    zero_division=0,
)

print(f"Accuracy: {accuracy:.4f}")
print("Classification Report:")
print(report)

with open(RESULTS_PATH, "w") as file:
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write("Classification Report:\n")
    file.write(report)

matrix = confusion_matrix(true_labels, predicted_labels)

confusion_display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=CLASS_NAMES,
)

confusion_display.plot(xticks_rotation=45)
plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_PATH)
plt.close()

print(f"Confusion matrix saved to {CONFUSION_MATRIX_PATH}")
print(f"Results saved to {RESULTS_PATH}")
print("Evaluation completed.")