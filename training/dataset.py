from pathlib import Path

import cv2
import albumentations as A

from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from config import FRAMES_PER_VIDEO


class DeepfakeDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []

        classes = {
            "fake": 0,
            "real": 1
        }

        print("\nLoading dataset from:")
        print(self.root_dir)

        for class_name, label in classes.items():

            class_folder = self.root_dir / class_name

            if not class_folder.exists():
                continue

            print(f"\nScanning {class_name}...")

            video_folders = sorted(class_folder.iterdir())

            for video_folder in video_folders:

                if not video_folder.is_dir():
                    continue

                images = []

                images.extend(sorted(video_folder.glob("*.jpg")))
                images.extend(sorted(video_folder.glob("*.jpeg")))
                images.extend(sorted(video_folder.glob("*.png")))

                if len(images) == 0:
                    continue

                # =====================================================
                # Sample fixed number of frames from each video
                # =====================================================

                if len(images) > FRAMES_PER_VIDEO:

                    step = len(images) / FRAMES_PER_VIDEO

                    sampled = []

                    for i in range(FRAMES_PER_VIDEO):

                        index = int(i * step)

                        sampled.append(images[index])

                    images = sampled

                for img in images:

                    self.samples.append((img, label))

        print("\n=====================================")
        print(f"Total images loaded : {len(self.samples)}")
        print("=====================================\n")

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = cv2.imread(str(image_path))

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:

            image = self.transform(image=image)["image"]

        return image, label


# ==========================================================
# Training Transform
# ==========================================================

train_transform = A.Compose([

    A.Resize(224, 224),

    A.HorizontalFlip(p=0.5),

    A.RandomBrightnessContrast(
        brightness_limit=0.2,
        contrast_limit=0.2,
        p=0.5
    ),

    A.Normalize(),

    ToTensorV2()

])

# ==========================================================
# Validation/Test Transform
# ==========================================================

val_transform = A.Compose([

    A.Resize(224, 224),

    A.Normalize(),

    ToTensorV2()

])

# ==========================================================
# Testing
# ==========================================================

if __name__ == "__main__":

    from config import TRAIN_PATH

    dataset = DeepfakeDataset(
        TRAIN_PATH,
        transform=train_transform
    )

    print("----------------------------------")
    print("Dataset Size :", len(dataset))
    print("----------------------------------")

    image, label = dataset[0]

    print("Image Shape :", image.shape)
    print("Label :", label)