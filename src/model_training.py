
import json

import tensorflow as tf

from .config import (
    ARTIFACTS,
    MODEL_PATH,
    HISTORY_PATH,
    BATCH_SIZE,
    EPOCHS,
    PATIENCE
)

from .data_split import split_data
from .model import build_model


def train_model():

    # Load datasets
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_data()

    # Build CNN from scratch
    model = build_model()

    model.summary()

    # Early stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True
    )

    # Train the model
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=[early_stopping],
        shuffle=True,
        verbose=1
    )

    # Create artifacts directory
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # Save trained model
    model.save(MODEL_PATH)

    # Save training history
    with open(HISTORY_PATH, "w") as file:
        json.dump(history.history, file, indent=4)

    print("\nModel saved to:", MODEL_PATH)
    print("History saved to:", HISTORY_PATH)

    return model, history


if __name__ == "__main__":

    train_model()
