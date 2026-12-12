
import numpy as np

from sklearn.model_selection import train_test_split

from .config import SEED, VALIDATION_SIZE
from .data_ingestion import ingest_data
from .data_preprocessing import preprocess_data


def split_data():

    df = ingest_data()

    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    # Split original training data
    train_df, val_df = train_test_split(
        train_df,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=train_df["label"]
    )

    # Preprocess each dataset
    X_train, y_train = preprocess_data(train_df)

    X_val, y_val = preprocess_data(val_df)

    X_test, y_test = preprocess_data(test_df)

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


if __name__ == "__main__":

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_data()

    print("\nDataset Shapes")
    print("-" * 40)

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    print("\nClass Distribution")
    print("-" * 40)

    print("Training:", np.bincount(y_train))
    print("Validation:", np.bincount(y_val))
    print("Testing:", np.bincount(y_test))
