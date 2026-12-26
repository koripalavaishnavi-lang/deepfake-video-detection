import os
import random
import shutil
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

# Root folder containing cropped faces
DATASET_ROOT = Path("preprocessed_dataset")

REAL_DIR = DATASET_ROOT / "real"
FAKE_DIR = DATASET_ROOT / "fake"

TRAIN_DIR = DATASET_ROOT / "train"
VAL_DIR = DATASET_ROOT / "validation"
TEST_DIR = DATASET_ROOT / "test"

# Split ratio
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# Reproducibility
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

def create_output_dirs():

    for split in ["train", "validation", "test"]:
        for cls in ["real", "fake"]:

            os.makedirs(
                DATASET_ROOT / split / cls,
                exist_ok=True
            )


# ============================================================
# GET VIDEO FOLDERS
# ============================================================

def get_video_folders(folder):

    return sorted([
        f for f in folder.iterdir()
        if f.is_dir()
    ])


# ============================================================
# SPLIT VIDEO LIST
# ============================================================

def split_list(video_list):

    random.shuffle(video_list)

    total = len(video_list)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train = video_list[:train_end]
    val = video_list[train_end:val_end]
    test = video_list[val_end:]

    return train, val, test


# ============================================================
# COPY FOLDERS
# ============================================================

def copy_split(video_list, destination):

    copied = 0

    for folder in video_list:

        dst = destination / folder.name

        if dst.exists():
            shutil.rmtree(dst)

        shutil.copytree(folder, dst)

        copied += 1

    return copied


# ============================================================
# PROCESS ONE CLASS
# ============================================================

def process_class(class_name, source):

    print("=" * 60)
    print(f"Processing {class_name.upper()} videos...")
    print("=" * 60)

    videos = get_video_folders(source)

    print(f"Found {len(videos)} videos")

    train, val, test = split_list(videos)

    print(f"Train : {len(train)} videos")
    print(f"Val   : {len(val)} videos")
    print(f"Test  : {len(test)} videos")

    copy_split(
        train,
        TRAIN_DIR / class_name
    )

    copy_split(
        val,
        VAL_DIR / class_name
    )

    copy_split(
        test,
        TEST_DIR / class_name
    )

    print("Done.\n")


# ============================================================
# MAIN
# ============================================================

def main():

    create_output_dirs()

    process_class(
        "real",
        REAL_DIR
    )

    process_class(
        "fake",
        FAKE_DIR
    )

    print("=" * 60)
    print("Dataset splitting completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()