
"""Train MobileNetV2 using a classifier-head stage and optional fine-tuning."""

import argparse
import json
import shutil
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from models.mobilenet_model import (
    create_mobilenetv2_model,
    compile_mobilenet,
    unfreeze_top_layers,
)
from preprocessing.preprocess import (
    create_augmentation,
    prepare_mobilenet_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "mobilenetv2.keras"

def _save_history(history, path):
    data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def _make_callbacks(checkpoint_path):
    """Use validation loss consistently for checkpointing and early stopping."""
    return [
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
    ]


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
    """Train MobileNetV2 and save the best validation-loss checkpoint."""

    tf.keras.utils.set_random_seed(seed)

    model_path = (
        Path(output_dir)
        if output_dir
        else DEFAULT_OUTPUT_DIR
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    run_dir = model_path.parent

    head_checkpoint = run_dir / "head_best.keras"
    fine_checkpoint = run_dir / "finetune_best.keras"

    train_dataset = prepare_mobilenet_dataset("train", shuffle=True)
    validation_dataset = prepare_mobilenet_dataset("val", shuffle=False)

    augmentation = (
        create_augmentation(value_range=(-1, 1))
        if use_augmentation
        else None
    )

    model = create_mobilenetv2_model(
        augmentation=augmentation,
        learning_rate=learning_rate,
        use_classifier_dropout=use_classifier_dropout,
    )

    # Stage 1: Train the classifier head with the backbone frozen.
    head_history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=head_epochs,
        callbacks=_make_callbacks(head_checkpoint),
    )

    _save_history(head_history, run_dir / "head_history.json")

    best_checkpoint = head_checkpoint
    best_val_loss = min(head_history.history["val_loss"])

    # Stage 2: Fine-tune selected backbone layers.
    fine_history = None

    if fine_tune and fine_tune_epochs > 0:
        unfreeze_top_layers(
            model,
            number_of_layers=unfreeze_layers,
        )

        compile_mobilenet(
            model,
            learning_rate=fine_tune_learning_rate,
        )

        fine_history = model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=fine_tune_epochs,
            callbacks=_make_callbacks(fine_checkpoint),
        )

        _save_history(
            fine_history,
            run_dir / "finetune_history.json",
        )

        fine_best_val_loss = min(fine_history.history["val_loss"])

        # Keep fine-tuning only if it improved validation loss.
        if fine_best_val_loss < best_val_loss:
            best_checkpoint = fine_checkpoint
            best_val_loss = fine_best_val_loss

    # Copy the best stage's saved model to the final model path.
    shutil.copy2(best_checkpoint, model_path)

    # Remove temporary stage checkpoints.
    for checkpoint in (head_checkpoint, fine_checkpoint):
        if checkpoint.exists():
            checkpoint.unlink()

    config = {
        "model_type": "mobilenet",
        "head_epochs": head_epochs,
        "fine_tune_epochs": (
            fine_tune_epochs if fine_tune and fine_history is not None else 0
        ),
        "learning_rate": learning_rate,
        "fine_tune_learning_rate": fine_tune_learning_rate,
        "unfreeze_layers": unfreeze_layers,
        "augmentation": use_augmentation,
        "classifier_dropout": use_classifier_dropout,
        "fine_tune": fine_tune,
        "seed": seed,
        "checkpoint_metric": "val_loss",
        "best_validation_loss": float(best_val_loss),
        "selected_stage": (
            "fine_tuning"
            if best_checkpoint == fine_checkpoint
            else "classifier_head"
        ),
    }

    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    print(f"Saved MobileNetV2 model and histories in: {run_dir}")
    print(f"Selected stage: {config['selected_stage']}")
    print(f"Best validation loss: {best_val_loss:.4f}")

    return model_path


def main():
    parser = argparse.ArgumentParser(description="Train MobileNetV2")

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--unfreeze-layers", type=int, default=20)
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--no-classifier-dropout", action="store_true")
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    train(
        output_dir=args.output_dir,
        head_epochs=args.head_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        unfreeze_layers=args.unfreeze_layers,
        use_augmentation=not args.no_augmentation,
        use_classifier_dropout=not args.no_classifier_dropout,
        fine_tune=not args.head_only,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
