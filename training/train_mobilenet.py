"""Training entrypoint for MobileNet."""

from pathlib import Path

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
)

from models.mobilenet_model import (
    create_mobilenetv2_model,
    compile_mobilenet,
    unfreeze_top_layers
)

from preprocessing.preprocess import(
    create_augmentation,
    prepare_mobilenet_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2.keras"

HEAD_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "mobilenetv2_head.keras"
)

def train():
    """Train the model """
    train_dataset = prepare_mobilenet_dataset(
        "train",
        shuffle=True,
    )

    validation_dataset = prepare_mobilenet_dataset(
        "val",
        shuffle=False,
    )

    model = create_mobilenetv2_model(
        augmentation=create_augmentation(),
    )

    model.summary()

    head_callbacks = [
        ModelCheckpoint(
            HEAD_MODEL_PATH,
            monitor = "val_accuracy",
            save_best_only = True,
            mode = "max",
        ),

        EarlyStopping(
            monitor = "val_loss",
            patience = 3,
            restore_best_weights = True,
        ),
    ]

    print("Training the head of the model...")
    model.fit(
        train_dataset,
        validation_data = validation_dataset,
        epochs = 5,
        callbacks = head_callbacks,
    )

    print("fine-tuning the top layers of the model...")
    unfreeze_top_layers(model, number_of_layers=20)

    compile_mobilenet(
        model,
        learning_rate = 1e-5,
    )

    fine_tune_callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            monitor = "val_accuracy",
            save_best_only = True,
            mode = "max",
        ),

        EarlyStopping(
            monitor = "val_loss",
            patience = 3,
            restore_best_weights = True,
        ),
    ]

    model.fit(
        train_dataset,
        validation_data = validation_dataset,
        epochs = 10,
        callbacks = fine_tune_callbacks,
    )

    model.save(MODEL_PATH)

    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()