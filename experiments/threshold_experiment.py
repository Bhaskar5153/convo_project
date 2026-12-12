
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.config import MODEL_PATH
from src.data_split import split_data


def threshold_experiment():

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_data()

    model = tf.keras.models.load_model(MODEL_PATH)

    probabilities = model.predict(
        X_val, verbose=0
    ).ravel()

    records = []

    for threshold in np.arange(0.1, 1.0, 0.1):

        threshold = round(float(threshold), 2)

        y_pred = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, y_pred, labels=[0, 1]
        ).ravel()

        records.append({
            "threshold": threshold,

            "accuracy": accuracy_score(y_val, y_pred),

            "precision": precision_score(
                y_val, y_pred, zero_division=0
            ),

            "recall": recall_score(
                y_val, y_pred, zero_division=0
            ),

            "specificity": tn / (tn + fp),

            "f1_score": f1_score(
                y_val, y_pred, zero_division=0
            ),

            "FP": fp,
            "FN": fn
        })

    df = pd.DataFrame(records)

    print("\nThreshold Experiment")
    print("-" * 90)

    print(df.round(4).to_string(index=False))

    best = df.loc[df["f1_score"].idxmax()]

    print("\nBest threshold by validation F1-score:")
    print(best)

    return df


if __name__ == "__main__":

    threshold_experiment()
