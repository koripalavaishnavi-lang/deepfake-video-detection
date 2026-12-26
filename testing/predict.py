import sys
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ==========================================
# PROJECT PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root so we can import from training/
sys.path.insert(0, str(PROJECT_ROOT))

from training.model import DeepfakeDetector


# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"

IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# IMAGE TRANSFORM
# ==========================================

transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(),
    ToTensorV2()
])


# ==========================================
# LOAD MODEL
# ==========================================

print("\n====================================")
print("     DEEPFAKE DETECTION SYSTEM")
print("====================================")

print("\nDevice:", DEVICE)
print("Loading model...")

model = DeepfakeDetector()

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(state_dict)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# ==========================================
# PREDICT IMAGE
# ==========================================

def predict_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        print("\nERROR: Image not found!")
        print("Path:", image_path)
        return

    image = cv2.imread(str(image_path))

    if image is None:
        print("\nERROR: Could not read image!")
        return

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    transformed = transform(
        image=image
    )

    image_tensor = transformed["image"]

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)


    # ======================================
    # MODEL PREDICTION
    # ======================================

    with torch.no_grad():

        output = model(image_tensor)

        probabilities = F.softmax(
            output,
            dim=1
        )

        fake_probability = probabilities[0][0].item()
        real_probability = probabilities[0][1].item()


    # ======================================
    # RESULT
    # ======================================

    if fake_probability > real_probability:

        prediction = "FAKE"
        confidence = fake_probability * 100

    else:

        prediction = "REAL"
        confidence = real_probability * 100


    print("\n====================================")
    print("           RESULT")
    print("====================================")

    print("\nImage:", image_path.name)

    print("\nPrediction :", prediction)

    print(
        "Confidence : {:.2f}%".format(confidence)
    )

    print(
        "\nFake Probability : {:.2f}%".format(
            fake_probability * 100
        )
    )

    print(
        "Real Probability : {:.2f}%".format(
            real_probability * 100
        )
    )

    print("\n====================================")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("\nEnter the path of an image to test.")

    image_path = input(
        "\nImage path: "
    ).strip().strip('"')

    predict_image(image_path)