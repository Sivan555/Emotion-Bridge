
"""Train the baseline CNN. Safe to import from experiment scripts."""

import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from models.baseline_cnn import create_baseline_cnn
from preprocessing.preprocess import (
    create_augmentation,
    prepare_cnn_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "baseline_cnn.keras"


def train(
    output_dir=None,
    epochs=20,
    learning_rate=1e-3,
    kernel_size=3,
    use_augmentation=True,
    use_dropout=True,
    use_third_conv=True,
    pooling_head="flatten",
    seed=42,
):
    """Train one CNN configuration and save model plus epoch history."""

    tf.keras.utils.set_random_seed(seed)

    model_path = (
        Path(output_dir)
        if output_dir
        else DEFAULT_OUTPUT_DIR
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    run_dir = model_path.parent

    train_dataset = prepare_cnn_dataset("train", shuffle=True)
    validation_dataset = prepare_cnn_dataset("val", shuffle=False)

    augmentation = (
        create_augmentation(value_range=(0, 1))
        if use_augmentation
        else None
    )

    model = create_baseline_cnn(
        augmentation=augmentation,
        learning_rate=learning_rate,
        kernel_size=kernel_size,
        use_dropout=use_dropout,
        use_third_conv=use_third_conv,
        pooling_head=pooling_head,
    )

    callbacks = [
        ModelCheckpoint(
            model_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        callbacks=callbacks,
    )

    # Save the weights restored by EarlyStopping.
    model.save(model_path)

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with (run_dir / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history_data, file, indent=2)

    config = {
        "model_type": "cnn",
        "epochs": epochs,
        "learning_rate": learning_rate,
        "kernel_size": kernel_size,
        "augmentation": use_augmentation,
        "dropout": use_dropout,
        "third_conv": use_third_conv,
        "pooling_head": pooling_head,
        "seed": seed,
        "checkpoint_metric": "val_loss",
    }

    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    print(f"Saved CNN model and history in: {run_dir}")

    return model_path


def main():
    parser = argparse.ArgumentParser(description="Train the baseline CNN")

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--no-dropout", action="store_true")
    parser.add_argument("--no-third-conv", action="store_true")
    parser.add_argument(
        "--pooling-head",
        choices=["flatten", "global_average"],
        default="flatten",
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    train(
        output_dir=args.output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        kernel_size=args.kernel_size,
        use_augmentation=not args.no_augmentation,
        use_dropout=not args.no_dropout,
        use_third_conv=not args.no_third_conv,
        pooling_head=args.pooling_head,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
