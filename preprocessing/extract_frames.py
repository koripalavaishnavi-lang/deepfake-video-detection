import os
import cv2

# ==========================
# CONFIGURATION
# ==========================

REAL_VIDEO_PATH = r"C:\Users\Admin\Deepfakee\datasets\original_sequences\youtube\c40\videos"
FAKE_VIDEO_PATH = r"C:\Users\Admin\Deepfakee\datasets\manipulated_sequences\Deepfakes\c40\videos"

REAL_OUTPUT = r"C:\Users\Admin\Deepfakee\frames\real"
FAKE_OUTPUT = r"C:\Users\Admin\Deepfakee\frames\fake"

FRAME_INTERVAL = 10   # Save every 10th frame


# ==========================
# FRAME EXTRACTION FUNCTION
# ==========================

def extract_frames(video_folder, output_folder):

    os.makedirs(output_folder, exist_ok=True)

    video_files = [f for f in os.listdir(video_folder) if f.endswith(".mp4")]

    print(f"\nFound {len(video_files)} videos in:")
    print(video_folder)

    for video in video_files:

        video_path = os.path.join(video_folder, video)

        cap = cv2.VideoCapture(video_path)

        frame_number = 0
        saved_frames = 0

        video_name = os.path.splitext(video)[0]

        save_folder = os.path.join(output_folder, video_name)

        os.makedirs(save_folder, exist_ok=True)

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_number % FRAME_INTERVAL == 0:

                frame_name = os.path.join(
                    save_folder,
                    f"frame_{saved_frames:04d}.jpg"
                )

                cv2.imwrite(frame_name, frame)

                saved_frames += 1

            frame_number += 1

        cap.release()

        print(f"{video_name}  -->  {saved_frames} frames")


# ==========================
# MAIN
# ==========================

print("=" * 60)
print("Extracting REAL frames...")
print("=" * 60)

extract_frames(REAL_VIDEO_PATH, REAL_OUTPUT)

print("\n")

print("=" * 60)
print("Extracting FAKE frames...")
print("=" * 60)

extract_frames(FAKE_VIDEO_PATH, FAKE_OUTPUT)

print("\nFinished extracting frames.")
