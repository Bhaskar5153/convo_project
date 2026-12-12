
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    log_loss
)

from .config import MODEL_PATH, CLASS_NAMES, THRESHOLD
from .data_split import split_data


def calculate_metrics(y_actual, probabilities):

    probabilities = probabilities.ravel()

    # Convert probabilities into class labels
    y_pred = (probabilities >= THRESHOLD).astype(int)

    # Confusion matrix
    cm = confusion_matrix(
        y_actual, y_pred, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if tn + fp else 0

    metrics = {
        "accuracy": accuracy_score(y_actual, y_pred),

        "precision": precision_score(
            y_actual, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_actual, y_pred, zero_division=0
        ),

        "specificity": specificity,

        "f1_score": f1_score(
            y_actual, y_pred, zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_actual, probabilities
        ),

        "log_loss": log_loss(
            y_actual, probabilities, labels=[0, 1]
        )
    }

    return metrics, cm, y_pred


# def evaluate_model():

#     (
#         X_train, X_val, X_test,
#         y_train, y_val, y_test
#     ) = split_data()

#     # Load trained CNN
#     model = tf.keras.models.load_model(MODEL_PATH)

#     # Generate validation predictions
#     probabilities = model.predict(
#         X_val, verbose=0
#     ).ravel()

#     metrics, cm, y_pred = calculate_metrics(
#         y_val, probabilities
#     )

#     print("\nValidation Metrics")
#     print("-" * 40)

#     for name, value in metrics.items():
#         print(f"{name:15s}: {value:.4f}")

#     print("\nConfusion Matrix:")
#     print(cm)

#     print("\nClassification Report:")
#     print(classification_report(
#         y_val,
#         y_pred,
#         labels=[0, 1],
#         target_names=CLASS_NAMES,
#         zero_division=0
#     ))

#     print("\nSample Predictions:")
#     print("-" * 50)

#     for i in range(10):

#         print(
#             f"Actual: {CLASS_NAMES[y_val[i]]:10s} | "
#             f"Predicted: {CLASS_NAMES[y_pred[i]]:10s} | "
#             f"Score: {probabilities[i]:.4f}"
#         )

#     return metrics




def evaluate_model():

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_data()

    model = tf.keras.models.load_model(MODEL_PATH)

    datasets = {
        "Training": (X_train, y_train),
        "Validation": (X_val, y_val),
        "Testing": (X_test, y_test)
    }

    results = []

    for name, (X, y) in datasets.items():

        probabilities = model.predict(
            X, verbose=0
        ).ravel()

        metrics, cm, y_pred = calculate_metrics(
            y, probabilities
        )

        results.append({
            "dataset": name,
            **metrics
        })

        print(f"\n{name} Confusion Matrix:")
        print(cm)

        print(f"\n{name} Classification Report:")

        print(classification_report(
            y,
            y_pred,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0
        ))

    results_df = pd.DataFrame(results)

    print("\nFinal Model Performance")
    print("-" * 100)

    print("Classification threshold:", THRESHOLD)

    print(
        results_df.round(4).to_string(index=False)
    )

    return results_df



if __name__ == "__main__":

    evaluate_model()
