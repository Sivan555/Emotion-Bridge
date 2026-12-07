"""Shared experiment training and validation-evaluation functions."""

import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from evaluation.metrics import evaluate_dataset
from models.baseline_cnn import create_baseline_cnn
from models.mobilenet_model import create_mobilenetv2_model, compile_mobilenet, unfreeze_top_layers
from preprocessing.preprocess import (
    create_augmentation,
    prepare_cnn_dataset,
    prepare_mobilenet_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_experiment(name, config, output_root, seed=42, epochs=8):
    """Train one CNN or MobileNet configuration and score it on validation."""
    tf.keras.utils.set_random_seed(seed)
    run_dir = Path(output_root) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_type = config.get("model_type", "cnn")

    if model_type == "cnn":
        train_ds = prepare_cnn_dataset("train", shuffle=True)
        val_ds = prepare_cnn_dataset("val", shuffle=False)
        model = create_baseline_cnn(
            augmentation=create_augmentation(value_range=(0, 1)) if config.get("augmentation", True) else None,
            learning_rate=config.get("learning_rate", 1e-3),
            kernel_size=config.get("kernel_size", 3),
            use_dropout=config.get("dropout", True),
            use_third_conv=config.get("third_conv", True),
            pooling_head=config.get("pooling_head", "flatten"),
        )
        fit_history = model.fit(
            train_ds, validation_data=val_ds, epochs=epochs,
            callbacks=[
                ModelCheckpoint(
                    run_dir / "model.keras",
                    monitor="val_loss",
                    save_best_only=True,
                    mode="min",
                ),
                EarlyStopping(
                    monitor="val_loss",
                    patience=3,
                    restore_best_weights=True,
                ),
            ],
        )
    elif model_type == "mobilenet":
        train_ds = prepare_mobilenet_dataset("train", shuffle=True)
        val_ds = prepare_mobilenet_dataset("val", shuffle=False)
        model = create_mobilenetv2_model(
            augmentation=create_augmentation(value_range=(-1, 1)) if config.get("augmentation", True) else None,
            learning_rate=config.get("learning_rate", 1e-4),
            use_classifier_dropout=config.get("classifier_dropout", True),
        )
        head_epochs = int(config.get("head_epochs", max(1, epochs // 2)))
        head_history = model.fit(
            train_ds, validation_data=val_ds, epochs=head_epochs,
            callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
        )
        histories = {"head": head_history.history}
        if config.get("fine_tune", True):
            unfreeze_top_layers(model, config.get("unfreeze_layers", 20))
            compile_mobilenet(model, config.get("fine_tune_learning_rate", 1e-5))
            ft_history = model.fit(
                train_ds, validation_data=val_ds,
                epochs=int(config.get("fine_tune_epochs", max(1, epochs // 2))),
                callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
            )
            histories["fine_tune"] = ft_history.history
        fit_history = None
        with (run_dir / "history.json").open("w", encoding="utf-8") as file:
            json.dump({stage: {k: [float(v) for v in values] for k, values in hist.items()} for stage, hist in histories.items()}, file, indent=2)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    if fit_history is not None:
        history_data = {key: [float(value) for value in values] for key, values in fit_history.history.items()}
        (run_dir / "history.json").write_text(json.dumps(history_data, indent=2), encoding="utf-8")

    model.save(run_dir / "model.keras")
    metrics = evaluate_dataset(model, val_ds, run_dir / "metrics.json")
    complete_config = dict(config)
    complete_config.update({"name": name, "seed": seed, "epochs": epochs})
    (run_dir / "config.json").write_text(json.dumps(complete_config, indent=2), encoding="utf-8")
    print(f"{name}: validation accuracy={metrics['accuracy']:.4f}, macro F1={metrics['macro_f1']:.4f}")
    return metrics
