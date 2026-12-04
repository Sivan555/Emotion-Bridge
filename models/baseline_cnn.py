"""Baseline CNN model definition."""

from tensorflow.keras import layers, models


def create_baseline_cnn(
    input_shape=(48, 48, 1),
    num_classes=7,
    augmentation=None,
):
    model = models.Sequential()
    #input layer
    model.add(layers.Input(shape=input_shape))

    if augmentation is not None:
        model.add(augmentation)
    #first convolutional block
    model.add(layers.Conv2D(32, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    #second convolutional block
    model.add(layers.Conv2D(64, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    #third convolutional block
    model.add(layers.Conv2D(64, (3, 3), activation="relu"))
    #fully connected layers
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))
    #compile the model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model