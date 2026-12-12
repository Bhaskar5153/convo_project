
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

from .config import IMAGE_SIZE
from .data_ingestion import ingest_data


def preprocess_image(image):

    # Correct image orientation
    image = ImageOps.exif_transpose(image)

    # Convert to grayscale
    image = image.convert("L")

    # Resize the image
    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    # Convert image into numerical array
    image = np.asarray(image, dtype=np.float32)

    # Add channel dimension
    image = np.expand_dims(image, axis=-1)

    return image


def preprocess_data(df):

    images = []
    labels = []

    for _, record in df.iterrows():

        with Image.open(record["image_path"]) as image:

            processed_image = preprocess_image(image)

        images.append(processed_image)

        labels.append(record["label"])

    X = np.stack(images)

    y = np.asarray(labels, dtype=np.int32)

    return X, y


if __name__ == "__main__":

    df = ingest_data()

    train_df = df[df["split"] == "train"]

    test_df = df[df["split"] == "test"]

    X_train, y_train = preprocess_data(train_df)

    X_test, y_test = preprocess_data(test_df)

    print("\nTraining images:", X_train.shape)
    print("Training labels:", y_train.shape)

    print("\nTesting images:", X_test.shape)
    print("Testing labels:", y_test.shape)

    print("\nImage data type:", X_train.dtype)
    print("Minimum pixel value:", X_train.min())
    print("Maximum pixel value:", X_train.max())

    print("\nSingle image shape:")
    print(X_train[0].shape)

    print("\nFirst 5x5 pixel values:")
    print(X_train[0, :5, :5, 0])

    print("\nFirst 10 labels:")
    print(y_train[:10])
