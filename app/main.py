
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from PIL import Image, UnidentifiedImageError

from src.predictions import load_model, predict_image


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.model = load_model()

    print("CNN model loaded successfully.")

    yield


app = FastAPI(
    title="Chest X-Ray Classification API",
    description="Image classification using CNN from scratch",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):

    # Read uploaded image (maximum 10 MB)
    max_size = 10 * 1024 * 1024

    contents = file.file.read(max_size + 1)

    if len(contents) > max_size:

        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    try:

        with Image.open(BytesIO(contents)) as image:

            if image.format not in ["JPEG", "PNG"]:

                raise HTTPException(
                    status_code=415,
                    detail="Only JPEG and PNG images are supported."
                )

            if image.width * image.height > 25_000_000:

                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions are too large."
                )

            image.load()

            result = predict_image(
                app.state.model,
                image
            )

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    return {
        "filename": file.filename,
        **result
    }
