
from pathlib import Path
from collections import defaultdict

ROOT = Path("preprocessed_dataset")
REAL_DIR = ROOT / "real"
FAKE_DIR = ROOT / "fake"

real_ids = {folder.name for folder in REAL_DIR.iterdir() if folder.is_dir()}
fake_ids = {folder.name for folder in FAKE_DIR.iterdir() if folder.is_dir()}

# Union-Find: connect original videos used in the same fake video.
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

invalid = []

for fake_id in sorted(fake_ids):
    parts = fake_id.split("_")

    if len(parts) != 2:
        invalid.append(fake_id)
        continue

    union(parts[0], parts[1])

# Include original videos that have no fake pair.
for video_id in real_ids:
    find(video_id)

components = defaultdict(lambda: {"sources": set(), "fake_pairs": []})

for video_id in parent:
    components[find(video_id)]["sources"].add(video_id)

for fake_id in sorted(fake_ids):
    parts = fake_id.split("_")
    if len(parts) == 2:
        components[find(parts[0])]["fake_pairs"].append(fake_id)

groups = sorted(
    components.values(),
    key=lambda g: len(g["sources"]),
    reverse=True
)

missing_sources = set(parent) - real_ids

print("\nSOURCE GROUP AUDIT")
print("------------------")
print("Original video folders:", len(real_ids))
print("Fake video folders:", len(fake_ids))
print("Connected source groups:", len(groups))
print("Invalid fake folder names:", invalid)
print("Source IDs missing from real folders:", sorted(missing_sources))

print("\nLargest connected groups:")
for i, group in enumerate(groups[:15], start=1):
    print(
        f"{i}. Source videos: {len(group['sources'])}, "
        f"Fake videos: {len(group['fake_pairs'])}"
    )

if groups:
    print("\nLargest group contains:")
    print("Source videos:", len(groups[0]["sources"]))
    print("Fake videos:", len(groups[0]["fake_pairs"]))
