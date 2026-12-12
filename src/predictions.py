
import numpy as np
import tensorflow as tf

from PIL import Image

from .config import (
    MODEL_PATH,
    CLASS_NAMES,
    THRESHOLD
)

from .data_preprocessing import preprocess_image


def load_model():

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


def predict_image(model, image):

    # Preprocess the image
    processed_image = preprocess_image(image)

    # Add batch dimension
    X = np.expand_dims(processed_image, axis=0)

    # Generate prediction
    probability = float(
        model.predict(X, verbose=0)[0][0]
    )

    # Apply classification threshold
    label = int(probability >= THRESHOLD)

    predicted_class = CLASS_NAMES[label]

    return {
        "predicted_class": predicted_class,
        "predicted_label": label,
        "normal_score": round(1 - probability, 4),
        "pneumonia_score": round(probability, 4),
        "threshold": THRESHOLD,
        "notice": "Educational model, not for medical diagnosis."
    }


if __name__ == "__main__":

    from .config import DATA

    model = load_model()

    prediction_dir = DATA / "single prediction"

    for image_path in sorted(prediction_dir.iterdir()):

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        with Image.open(image_path) as image:

            result = predict_image(model, image)

        print("\nImage:", image_path.name)

        for key, value in result.items():

            print(f"{key:20s}: {value}")
