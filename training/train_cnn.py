"""Training script for the baseline CNN."""

from pathlib import Path

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from models.baseline_cnn import create_baseline_cnn
from preprocessing.preprocess import (
    create_augmentation,
    prepare_cnn_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "baseline_cnn.keras"


train_dataset = prepare_cnn_dataset("train", shuffle=True)
validation_dataset = prepare_cnn_dataset("val", shuffle=False)

model = create_baseline_cnn(
    augmentation=create_augmentation()
)

model.summary()

callbacks = [
    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    ),
]

model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=20,
    callbacks=callbacks,
)

print(f"Model saved to: {MODEL_PATH}")