"""Train MobileNetV2 using a classifier-head stage and optional fine-tuning."""

import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from models.mobilenet_model import create_mobilenetv2_model, compile_mobilenet, unfreeze_top_layers
from preprocessing.preprocess import create_augmentation, prepare_mobilenet_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models"


def _save_history(history, path):
    data = {key: [float(value) for value in values] for key, values in history.history.items()}
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def train(
    output_dir=None,
    head_epochs=5,
    fine_tune_epochs=10,
    learning_rate=1e-4,
    fine_tune_learning_rate=1e-5,
    unfreeze_layers=20,
    use_augmentation=True,
    use_classifier_dropout=True,
    fine_tune=True,
    seed=42,
):
    """Train MobileNetV2 and save model, config, and separate stage histories."""
    tf.keras.utils.set_random_seed(seed)
    run_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model.keras"
    train_dataset = prepare_mobilenet_dataset("train", shuffle=True)
    validation_dataset = prepare_mobilenet_dataset("val", shuffle=False)

    model = create_mobilenetv2_model(
        augmentation=create_augmentation() if use_augmentation else None,
        learning_rate=learning_rate,
        use_classifier_dropout=use_classifier_dropout,
    )
    callbacks = [
        ModelCheckpoint(model_path, monitor="val_accuracy", save_best_only=True, mode="max"),
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]
    head_history = model.fit(
        train_dataset, validation_data=validation_dataset,
        epochs=head_epochs, callbacks=callbacks,
    )
    _save_history(head_history, run_dir / "head_history.json")

    if fine_tune and fine_tune_epochs > 0:
        unfreeze_top_layers(model, number_of_layers=unfreeze_layers)
        compile_mobilenet(model, learning_rate=fine_tune_learning_rate)
        fine_history = model.fit(
            train_dataset, validation_data=validation_dataset,
            epochs=fine_tune_epochs, callbacks=callbacks,
        )
        _save_history(fine_history, run_dir / "finetune_history.json")

    model.save(model_path)
    config = {
        "model_type": "mobilenet", "head_epochs": head_epochs,
        "fine_tune_epochs": fine_tune_epochs if fine_tune else 0,
        "learning_rate": learning_rate,
        "fine_tune_learning_rate": fine_tune_learning_rate,
        "unfreeze_layers": unfreeze_layers,
        "augmentation": use_augmentation,
        "classifier_dropout": use_classifier_dropout,
        "fine_tune": fine_tune, "seed": seed,
    }
    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    print(f"Saved MobileNetV2 model and histories in: {run_dir}")
    return model_path


def main():
    parser = argparse.ArgumentParser(description="Train MobileNetV2")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--unfreeze-layers", type=int, default=20)
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--no-classifier-dropout", action="store_true")
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(
        output_dir=args.output_dir, head_epochs=args.head_epochs,
        fine_tune_epochs=args.fine_tune_epochs, unfreeze_layers=args.unfreeze_layers,
        use_augmentation=not args.no_augmentation,
        use_classifier_dropout=not args.no_classifier_dropout,
        fine_tune=not args.head_only, seed=args.seed,
    )


if __name__ == "__main__":
    main()
