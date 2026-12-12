import zipfile

from .config import ROOT, DATA, CLASS_NAMES
import pandas as pd

from PIL import Image

from .config import DATA, CLASS_NAMES


def extract_data():

    zip_path = ROOT / "data" / "x_ray.zip"

    if DATA.exists():
        print("Dataset already extracted.")
        return

    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    with zipfile.ZipFile(zip_path, "r") as zip_file:

        zip_file.extractall(ROOT / "data")

    print("Dataset extracted successfully.")


def ingest_data():

    extract_data()

    records = []

    for split in ["train", "test"]:

        for label, class_name in enumerate(CLASS_NAMES):

            folder = DATA / split / class_name

            if not folder.exists():
                raise FileNotFoundError(folder)

            # Keep your remaining code unchanged

            for path in sorted(folder.iterdir()):

                if path.suffix.lower() not in [
                    ".jpg", ".jpeg", ".png"
                ]:
                    continue

                try:

                    with Image.open(path) as image:

                        width, height = image.size
                        mode = image.mode

                        image.load()

                    records.append({
                        "image_path": str(path),
                        "image_name": path.name,
                        "split": split,
                        "class_name": class_name,
                        "label": label,
                        "width": width,
                        "height": height,
                        "mode": mode
                    })

                except Exception as error:

                    print(f"Invalid image: {path}")
                    print(f"Error: {error}")

    return pd.DataFrame(records)


if __name__ == "__main__":

    df = ingest_data()

    print("\nFirst 5 records:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nClass distribution:")
    print(pd.crosstab(df["split"], df["class_name"]))

    print("\nImage modes:")
    print(df["mode"].value_counts())

    print("\nImage dimensions:")
    print(df[["width", "height"]].describe())

    print("\nMissing values:")
    print(df.isnull().sum())
