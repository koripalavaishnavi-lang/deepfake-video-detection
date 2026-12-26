from pathlib import Path
from collections import defaultdict
import random
import shutil

SOURCE_ROOT = Path("preprocessed_dataset")
OUTPUT_ROOT = Path("preprocessed_dataset_source_split")

REAL_DIR = SOURCE_ROOT / "real"
FAKE_DIR = SOURCE_ROOT / "fake"

if OUTPUT_ROOT.exists():
    raise FileExistsError(f"{OUTPUT_ROOT} already exists. Stopping safely.")

real_ids = {p.name for p in REAL_DIR.iterdir() if p.is_dir()}
fake_ids = {p.name for p in FAKE_DIR.iterdir() if p.is_dir()}

parent = {}

def find(x):
    parent.setdefault(x, x)
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

for fake_id in fake_ids:
    parts = fake_id.split("_")
    if len(parts) != 2:
        raise ValueError(f"Invalid fake folder: {fake_id}")
    union(parts[0], parts[1])

for video_id in real_ids:
    find(video_id)

groups = defaultdict(lambda: {"real": [], "fake": []})

for video_id in real_ids:
    groups[find(video_id)]["real"].append(video_id)

for fake_id in fake_ids:
    groups[find(fake_id.split("_")[0])]["fake"].append(fake_id)

group_list = list(groups.values())
random.Random(42).shuffle(group_list)

total = len(group_list)
train_end = int(total * 0.80)
val_end = int(total * 0.90)

splits = {
    "train": group_list[:train_end],
    "validation": group_list[train_end:val_end],
    "test": group_list[val_end:]
}

for split_name, split_groups in splits.items():
    for class_name in ("real", "fake"):
        (OUTPUT_ROOT / split_name / class_name).mkdir(parents=True, exist_ok=True)

    for group in split_groups:
        for video_id in group["real"]:
            shutil.copytree(REAL_DIR / video_id, OUTPUT_ROOT / split_name / "real" / video_id)

        for fake_id in group["fake"]:
            shutil.copytree(FAKE_DIR / fake_id, OUTPUT_ROOT / split_name / "fake" / fake_id)

    real_count = sum(len(g["real"]) for g in split_groups)
    fake_count = sum(len(g["fake"]) for g in split_groups)

    print(f"{split_name.upper()}: {len(split_groups)} groups, {real_count} real, {fake_count} fake")

print("\nSource-aware dataset created:", OUTPUT_ROOT.resolve())
