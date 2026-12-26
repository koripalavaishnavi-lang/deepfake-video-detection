import sys
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ==========================================
# PROJECT SETUP
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

from training.model import DeepfakeDetector


# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"

IMAGE_SIZE = 224

# Number of frames to analyze
NUM_FRAMES = 20

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# TRANSFORM
# ==========================================

transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(),
    ToTensorV2()
])


# ==========================================
# LOAD MODEL
# ==========================================

print("\n==========================================")
print("       DEEPFAKE VIDEO DETECTION")
print("==========================================")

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
# FACE DETECTOR
# ==========================================

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


# ==========================================
# FIND FACE
# ==========================================

def get_face(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        return None

    # Select the largest detected face
    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    face = frame[
        y:y + h,
        x:x + w
    ]

    return face


# ==========================================
# PREDICT VIDEO
# ==========================================

def predict_video(video_path):

    video_path = Path(video_path)

    if not video_path.exists():
        print("\nERROR: Video not found!")
        print("Path:", video_path)
        return

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        print("\nERROR: Could not open video!")
        return

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    duration = (
        total_frames / fps
        if fps > 0
        else 0
    )

    print("\nVideo:", video_path.name)
    print("Total frames:", total_frames)
    print("FPS:", round(fps, 2))
    print("Duration:", round(duration, 2), "seconds")

    if total_frames == 0:
        print("\nERROR: Video contains no frames.")
        cap.release()
        return


    # ======================================
    # SELECT FRAMES
    # ======================================

    frame_indices = torch.linspace(
        0,
        total_frames - 1,
        steps=min(NUM_FRAMES, total_frames)
    ).long().tolist()


    fake_probabilities = []
    real_probabilities = []

    analyzed_frames = 0
    detected_faces = 0


    print("\nAnalyzing frames...")


    # ======================================
    # PROCESS SELECTED FRAMES
    # ======================================

    for count, frame_index in enumerate(
        frame_indices,
        start=1
    ):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame = cap.read()

        if not success:
            continue

        analyzed_frames += 1

        face = get_face(frame)

        if face is None:
            print(
                f"Frame {count}: No face detected"
            )
            continue

        detected_faces += 1

        face = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2RGB
        )

        transformed = transform(
            image=face
        )

        image_tensor = transformed["image"]

        image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(DEVICE)


        # ==================================
        # MODEL PREDICTION
        # ==================================

        with torch.no_grad():

            output = model(
                image_tensor
            )

            probabilities = F.softmax(
                output,
                dim=1
            )

            fake_probability = (
                probabilities[0][0].item()
            )

            real_probability = (
                probabilities[0][1].item()
            )


        fake_probabilities.append(
            fake_probability
        )

        real_probabilities.append(
            real_probability
        )

        frame_prediction = (
            "FAKE"
            if fake_probability > real_probability
            else "REAL"
        )

        print(
            f"Frame {count:02d}: "
            f"{frame_prediction} | "
            f"Fake: {fake_probability * 100:.2f}% | "
            f"Real: {real_probability * 100:.2f}%"
        )


    cap.release()


    # ======================================
    # FINAL RESULT
    # ======================================

    if len(fake_probabilities) == 0:

        print("\n==========================================")
        print("RESULT")
        print("==========================================")
        print("No faces were detected in the video.")
        print("Please use a video with a clear visible face.")
        print("==========================================")

        return


    average_fake = sum(
        fake_probabilities
    ) / len(fake_probabilities)

    average_real = sum(
        real_probabilities
    ) / len(real_probabilities)


    # Final decision based on average probability
    if average_fake > average_real:

        final_prediction = "FAKE"
        confidence = average_fake * 100

    else:

        final_prediction = "REAL"
        confidence = average_real * 100


    # ======================================
    # DISPLAY FINAL RESULT
    # ======================================

    print("\n")
    print("==========================================")
    print("           FINAL VIDEO RESULT")
    print("==========================================")

    print(
        "\nVideo:",
        video_path.name
    )

    print(
        "Frames analyzed:",
        analyzed_frames
    )

    print(
        "Faces detected:",
        detected_faces
    )

    print(
        "\nPrediction:",
        final_prediction
    )

    print(
        "Confidence:",
        f"{confidence:.2f}%"
    )

    print(
        "\nAverage Fake Probability:",
        f"{average_fake * 100:.2f}%"
    )

    print(
        "Average Real Probability:",
        f"{average_real * 100:.2f}%"
    )

    print("\n==========================================")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print(
        "\nEnter the path of a video to test."
    )

    video_path = input(
        "\nVideo path: "
    ).strip().strip('"')

    predict_video(video_path)