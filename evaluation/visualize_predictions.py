"""Create a CSV and contact sheet of actual test-set successes and failures."""

import argparse
import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-type", choices=["cnn", "mobilenet"], default=None)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "qualitative")
    args = parser.parse_args()

    model_type = args.model_type or ("mobilenet" if "mobilenet" in args.model.name.lower() else "cnn")
    image_size = (224, 224) if model_type == "mobilenet" else (48, 48)
    color_mode = "rgb" if model_type == "mobilenet" else "grayscale"
    candidates = []
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = DATA_DIR / "test" / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing test class directory: {class_dir}")
        for path in class_dir.iterdir():
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                candidates.append((path, label))
    if not candidates:
        raise SystemExit("No test images found under data/test/<class>/.")
    random.Random(args.seed).shuffle(candidates)
    selected = candidates[:min(args.samples, len(candidates))]

    model = load_model(args.model)
    rows, visuals = [], []
    for path, actual_id in selected:
        image = tf.keras.utils.load_img(path, target_size=image_size, color_mode=color_mode)
        array = tf.keras.utils.img_to_array(image)
        if model_type == "mobilenet":
            batch = preprocess_input(np.expand_dims(array.astype("float32"), axis=0))
            display_image = np.clip(array / 255.0, 0, 1)
        else:
            batch = np.expand_dims(array.astype("float32") / 255.0, axis=0)
            display_image = np.squeeze(array).astype("uint8")
        probabilities = model.predict(batch, verbose=0)[0]
        predicted_id = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_id])
        correct = predicted_id == actual_id
        rows.append({"image_path": str(path.relative_to(PROJECT_ROOT)),
                     "actual": CLASS_NAMES[actual_id], "predicted": CLASS_NAMES[predicted_id],
                     "confidence": confidence, "correct": correct})
        visuals.append((display_image, CLASS_NAMES[actual_id], CLASS_NAMES[predicted_id], confidence, correct))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "prediction_examples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)

    columns = 4
    rows_count = (len(visuals) + columns - 1) // columns
    fig, axes = plt.subplots(rows_count, columns, figsize=(12, 3 * rows_count))
    axes = np.array(axes).reshape(-1)
    for axis, (image, actual, predicted, confidence, correct) in zip(axes, visuals):
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
        status = "CORRECT" if correct else "INCORRECT"
        axis.set_title(f"{status}\nActual: {actual}\nPred: {predicted} ({confidence:.2f})", fontsize=8)
        axis.axis("off")
    for axis in axes[len(visuals):]:
        axis.axis("off")
    fig.tight_layout()
    image_path = args.output_dir / "prediction_examples.png"
    fig.savefig(image_path, dpi=160)
    plt.close(fig)
    print(f"CSV saved to: {csv_path}")
    print(f"Contact sheet saved to: {image_path}")
    print("These are real predictions on the selected test images; inspect incorrect examples before proposing causes.")


if __name__ == "__main__":
    main()
