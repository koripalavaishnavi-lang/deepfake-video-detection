from pathlib import Path

ROOT = Path("preprocessed_dataset_source_split")
splits = ["train", "validation", "test"]
source_ids_by_split = {}

for split in splits:
    real_dir = ROOT / split / "real"
    fake_dir = ROOT / split / "fake"

    real_ids = {p.name for p in real_dir.iterdir() if p.is_dir()}
    fake_ids = {p.name for p in fake_dir.iterdir() if p.is_dir()}

    source_ids = set(real_ids)

    for fake_id in fake_ids:
        parts = fake_id.split("_")
        if len(parts) != 2:
            raise ValueError(f"Invalid fake ID: {fake_id}")
        source_ids.update(parts)

        if not set(parts).issubset(real_ids):
            raise ValueError(f"Source missing from {split}: {fake_id}")

    source_ids_by_split[split] = source_ids
    print(f"{split.upper()}: {len(real_ids)} real, {len(fake_ids)} fake")

print("\nSOURCE OVERLAP CHECK")
leakage = False

for i, first in enumerate(splits):
    for second in splits[i + 1:]:
        overlap = source_ids_by_split[first] & source_ids_by_split[second]
        print(f"{first} vs {second}: {len(overlap)} shared source IDs")
        if overlap:
            leakage = True
            print("Examples:", sorted(overlap)[:10])

print("\nRESULT:", "LEAKAGE FOUND" if leakage else "NO SOURCE OVERLAP")
