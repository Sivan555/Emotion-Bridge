"""MobileNet model definition."""

from tensorflow.keras import Model, layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

def create_mobilenetv2_model(
        input_shape = (224, 224, 3),
        num_classes = 7,
        weights = "imagenet",
        include_top = False,
        augmentation = None,
):

    """Create a MobbilenetV2 classifier with a frozen pretrained backbone"""
    
    backbone = MobileNetV2(
        input_shape = input_shape,
        weights = weights,
        include_top = include_top,
    )

    backbone = MobileNetV2(
        input_shape = input_shape,
        weights = weights,
        include_top = include_top,
    )

    backbone.name = "mobilenetv2_backbone"
    backbone.trainable = False

    inputs = layers.Input(shape = input_shape, name = "image")
    x = inputs

    if augmentation is not None:
        x = augmentation(x)

    x = backbone(x, training = False)
    x = layers.GlobalAveragePooling2D(name = "global_average_pooling")(x)
    x = layers.Dropout(0.2, name = "classifier_dropout")(x)

    outputs = layers.Dense(
        num_classes,
        activation = "softmax",
        name = "emotion_classifier",
    )(x)

    model = Model(
        inputs,
        outputs,
        name = "emotion_mobilenetv2",
    )

    compile_mobilenet(
        model,
        learning_rate = 1e-4,
    )

    return model

def compile_mobilenet(model, learning_rate):
    """Compiling MobileNetV2 with the specified learning rate"""
    model.compile(
        optimizer = Adam(
            learning_rate = learning_rate,
        ),
        loss = "sparse_categorical_crossentropy",
        metrics = ["accuracy"],
        )

def unfreeze_top_layers(model, number_of_layers=20):
    """Unfreeze the top layers of the MobileNetV2 model for fine-tuning."""
    backbone = model.get_layer(
        "mobilenetv2_backbone"
    )
    backbone.trainable = True
    split_index = max(
        0, len(backbone.layers) - number_of_layers
    )
    for layer in backbone.layers[:split_index]:
        layer.trainable = False

    for layer in backbone.layers[split_index:]:
        layer.trainable = not isinstance(layer, layers.BatchNormalization)

    return model