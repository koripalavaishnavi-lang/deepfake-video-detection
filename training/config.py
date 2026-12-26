from pathlib import Path
import torch

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "preprocessed_dataset_source_split"

TRAIN_PATH = DATASET_PATH / "train"
VAL_PATH = DATASET_PATH / "validation"
TEST_PATH = DATASET_PATH / "test"

MODELS_PATH = PROJECT_ROOT / "models_source_aware"
RESULTS_PATH = PROJECT_ROOT / "results_source_aware"

MODELS_PATH.mkdir(exist_ok=True)
RESULTS_PATH.mkdir(exist_ok=True)

# ==========================================================
# Image Settings
# ==========================================================

IMAGE_SIZE = 224

# Number of frames sampled from each video
FRAMES_PER_VIDEO = 20

# ==========================================================
# Training Parameters
# ==========================================================

BATCH_SIZE = 8

NUM_WORKERS = 0

EPOCHS = 20

LEARNING_RATE = 1e-4

RANDOM_SEED = 42

# ==========================================================
# Model
# ==========================================================

NUM_CLASSES = 2

CLASS_NAMES = ["fake", "real"]

# ==========================================================
# Device
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if __name__ == "__main__":

    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("TRAIN_PATH:", TRAIN_PATH)
    print("TRAIN EXISTS:", TRAIN_PATH.exists())
