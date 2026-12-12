
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from src.config import MODEL_PATH, CLASS_NAMES, THRESHOLD
from src.data_split import split_data


def analyze_errors():

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_data()

    model = tf.keras.models.load_model(MODEL_PATH)

    probabilities = model.predict(
        X_val, verbose=0
    ).ravel()

    y_pred = (probabilities >= THRESHOLD).astype(int)

    incorrect_indices = np.where(y_pred != y_val)[0]

    print("\nError Analysis")
    print("-" * 45)

    print("Total images:", len(y_val))
    print("Correct predictions:", np.sum(y_pred == y_val))
    print("Incorrect predictions:", len(incorrect_indices))

    for index in incorrect_indices:

        print(f"\nImage index: {index}")
        print("Actual:", CLASS_NAMES[y_val[index]])
        print("Predicted:", CLASS_NAMES[y_pred[index]])

        print(f"Normal score: {1 - probabilities[index]:.4f}")
        print(f"Pneumonia score: {probabilities[index]:.4f}")

        plt.figure(figsize=(5, 5))

        plt.imshow(
            X_val[index, :, :, 0],
            cmap="gray"
        )

        plt.title(
            f"Actual: {CLASS_NAMES[y_val[index]]}\n"
            f"Predicted: {CLASS_NAMES[y_pred[index]]}\n"
            f"Score: {probabilities[index]:.4f}"
        )

        plt.axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":

    analyze_errors()
