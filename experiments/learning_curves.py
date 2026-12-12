
import json

import numpy as np
import matplotlib.pyplot as plt

from src.config import HISTORY_PATH


def analyze_history():

    with open(HISTORY_PATH, "r") as file:
        history = json.load(file)

    train_loss = history["loss"]
    val_loss = history["val_loss"]

    train_accuracy = history["accuracy"]
    val_accuracy = history["val_accuracy"]

    best_index = np.argmin(val_loss)

    print("\nTraining History Analysis")
    print("-" * 45)

    print("Total epochs:", len(train_loss))
    print("Best epoch:", best_index + 1)

    print(f"Training loss: {train_loss[best_index]:.4f}")
    print(f"Validation loss: {val_loss[best_index]:.4f}")

    print(f"Training accuracy: {train_accuracy[best_index]:.4f}")
    print(f"Validation accuracy: {val_accuracy[best_index]:.4f}")

    gap = train_accuracy[best_index] - val_accuracy[best_index]

    print(f"Accuracy gap: {gap * 100:.2f}%")

    epochs = range(1, len(train_loss) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(epochs, train_loss, label="Training Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")

    plt.axvline(
        best_index + 1,
        linestyle="--",
        label="Best Epoch"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))

    plt.plot(epochs, train_accuracy, label="Training Accuracy")
    plt.plot(epochs, val_accuracy, label="Validation Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    analyze_history()
