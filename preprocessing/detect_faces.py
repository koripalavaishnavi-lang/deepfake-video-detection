import os
import cv2

# ==========================
# Paths
# ==========================

INPUT_REAL = "frames/real"
INPUT_FAKE = "frames/fake"

OUTPUT_REAL = "preprocessed_dataset/real"
OUTPUT_FAKE = "preprocessed_dataset/fake"

MODEL = "models/face_detector/res10_300x300_ssd_iter_140000.caffemodel"
PROTO = "models/face_detector/deploy.prototxt"

CONFIDENCE = 0.6

net = cv2.dnn.readNetFromCaffe(PROTO, MODEL)


def detect_faces(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    total = 0

    for video_folder in os.listdir(input_folder):

        video_path = os.path.join(input_folder, video_folder)

        if not os.path.isdir(video_path):
            continue

        save_folder = os.path.join(output_folder, video_folder)
        os.makedirs(save_folder, exist_ok=True)

        for image_name in os.listdir(video_path):

            image_path = os.path.join(video_path, image_name)

            image = cv2.imread(image_path)

            if image is None:
                continue

            h, w = image.shape[:2]

            blob = cv2.dnn.blobFromImage(
                cv2.resize(image, (300, 300)),
                1.0,
                (300, 300),
                (104.0, 177.0, 123.0)
            )

            net.setInput(blob)
            detections = net.forward()

            if detections.shape[2] == 0:
                continue

            best = detections[0, 0, 0]

            confidence = best[2]

            if confidence < CONFIDENCE:
                continue

            box = best[3:7] * [w, h, w, h]

            x1, y1, x2, y2 = box.astype(int)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            face = image[y1:y2, x1:x2]

            if face.size == 0:
                continue

            face = cv2.resize(face, (224, 224))

            cv2.imwrite(
                os.path.join(save_folder, image_name),
                face
            )

            total += 1

    print(f"Saved {total} faces.")


print("Processing REAL...")
detect_faces(INPUT_REAL, OUTPUT_REAL)

print("Processing FAKE...")
detect_faces(INPUT_FAKE, OUTPUT_FAKE)

print("Done!")
