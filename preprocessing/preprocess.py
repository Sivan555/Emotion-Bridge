"""Dataset preprocessing utilities."""

from pathlib import Path

import tensorflow as tf

from tensorflow.keras import layers

from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

IMAGE_SIZE_CNN = (48, 48)
IMAGE_SIZE_MOBILENET = (224, 224)

BATCH_SIZE = 32
SEED = 42


def load_dataset(
    folder_name,
    image_size,
    color_mode,
    shuffle=True,
):
    """Load images from a dataset folder."""

    dataset_path = DATA_DIR / folder_name

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Folder '{dataset_path}' does not exist."
        )

    return tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        image_size=image_size,
        color_mode=color_mode,
        batch_size=BATCH_SIZE,
        label_mode="int",
        seed=SEED,
        shuffle=shuffle,
    )


from tensorflow.keras import layers


def create_augmentation(value_range=(0, 1)):
    """Create data augmentation for the selected image input range."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(
                0.1,
                value_range=value_range
            ),
        ],
        name="data_augmentation",
    )


def normalize_cnn_images(images, labels):
    """Normalize CNN images to the range [0, 1]."""

    images = tf.cast(
        images,
        tf.float32,
    ) / 255.0

    return images, labels


def normalize_mobilenet_images(images, labels):
    """Preprocess images for MobileNetV2."""

    images = tf.cast(
        images,
        tf.float32,
    )

    images = preprocess_input(images)

    return images, labels


def prepare_cnn_dataset(
    folder_name,
    shuffle=True,
):
    """Prepare a dataset for the baseline CNN."""

    dataset = load_dataset(
        folder_name,
        IMAGE_SIZE_CNN,
        color_mode="grayscale",
        shuffle=shuffle,
    )

    dataset = dataset.map(
        normalize_cnn_images,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    return dataset.prefetch(
        tf.data.AUTOTUNE
    )


def prepare_mobilenet_dataset(
    folder_name,
    shuffle=True,
):
    """Prepare a dataset for MobileNetV2."""

    dataset = load_dataset(
        folder_name,
        IMAGE_SIZE_MOBILENET,
        color_mode="rgb",
        shuffle=shuffle,
    )

    dataset = dataset.map(
        normalize_mobilenet_images,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    return dataset.prefetch(
        tf.data.AUTOTUNE
    )