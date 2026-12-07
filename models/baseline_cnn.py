"""Configurable baseline CNN for FER2013 experiments."""

from tensorflow.keras import layers, models, optimizers


def create_baseline_cnn(
    input_shape=(48, 48, 1),
    num_classes=7,
    augmentation=None,
    learning_rate=1e-3,
    kernel_size=3,
    filters=(32, 64, 64),
    dropout_rates=(0.25, 0.25, 0.5),
    use_dropout=True,
    use_third_conv=True,
    pooling_head="flatten",
):
    """Build and compile the CNN.

    Arguments expose the components needed for sensitivity and ablation runs.
    ``pooling_head`` may be ``"flatten"`` or ``"global_average"``.
    """
    if len(filters) != 3:
        raise ValueError("filters must contain exactly three filter counts")
    if len(dropout_rates) != 3:
        raise ValueError("dropout_rates must contain exactly three values")
    if pooling_head not in {"flatten", "global_average"}:
        raise ValueError("pooling_head must be 'flatten' or 'global_average'")

    model = models.Sequential(name="baseline_cnn")
    model.add(layers.Input(shape=input_shape))
    if augmentation is not None:
        model.add(augmentation)

    model.add(layers.Conv2D(filters[0], kernel_size, activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    if use_dropout:
        model.add(layers.Dropout(dropout_rates[0]))

    model.add(layers.Conv2D(filters[1], kernel_size, activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    if use_dropout:
        model.add(layers.Dropout(dropout_rates[1]))

    if use_third_conv:
        model.add(layers.Conv2D(filters[2], kernel_size, activation="relu"))

    if pooling_head == "global_average":
        model.add(layers.GlobalAveragePooling2D())
    else:
        model.add(layers.Flatten())

    model.add(layers.Dense(64, activation="relu"))
    if use_dropout:
        model.add(layers.Dropout(dropout_rates[2]))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
