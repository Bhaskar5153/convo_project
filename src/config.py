from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "xray_dataset_covid19"

ARTIFACTS = ROOT / "artifacts"

MODEL_PATH = ARTIFACTS / "cnn.keras"

HISTORY_PATH = ARTIFACTS / "history.json"

IMAGE_SIZE = (128, 128)

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

BATCH_SIZE = 16

VALIDATION_SIZE = 0.2

EPOCHS = 30

SEED = 42

PATIENCE = 5

THRESHOLD = 0.5
# change threshold to 0.3 later 



# IMAGE_SIZE = (128, 128)

CHANNELS = 1

LEARNING_RATE = 0.001

# BATCH_SIZE = 16

# EPOCHS = 30

# THRESHOLD = 0.5