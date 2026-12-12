
import tensorflow as tf

from .config import (
    IMAGE_SIZE,
    CHANNELS,
    LEARNING_RATE,
    SEED
)


def build_model():

    tf.keras.utils.set_random_seed(SEED)

    model = tf.keras.Sequential([

        # Input layer
        tf.keras.Input(
            shape=(*IMAGE_SIZE, CHANNELS)
        ),

        # Pixel normalization
        tf.keras.layers.Rescaling(
            1.0 / 255
        ),

        # Convolution block 1
        tf.keras.layers.Conv2D(
            filters=16,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            name="conv1"
        ),

        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2),
            name="pool1"
        ),

        # Convolution block 2
        tf.keras.layers.Conv2D(
            filters=32,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            name="conv2"
        ),

        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2),
            name="pool2"
        ),

        # Convolution block 3
        tf.keras.layers.Conv2D(
            filters=64,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            name="conv3"
        ),

        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2),
            name="pool3"
        ),

        # Feature aggregation
        tf.keras.layers.GlobalAveragePooling2D(
            name="global_pooling"
        ),

        # Hidden layer
        tf.keras.layers.Dense(
            units=32,
            activation="relu",
            name="hidden"
        ),

        # Reduce overfitting
        tf.keras.layers.Dropout(
            rate=0.3,
            name="dropout"
        ),

        # Output layer
        tf.keras.layers.Dense(
            units=1,
            activation="sigmoid",
            name="output"
        )

    ], name="xray_cnn")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_model()

    model.summary()

    print("\nInput shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total parameters:", model.count_params())
