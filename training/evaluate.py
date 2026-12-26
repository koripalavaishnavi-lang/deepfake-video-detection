
import torch
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from config import (
    TEST_PATH,
    MODELS_PATH,
    RESULTS_PATH,
    DEVICE,
    BATCH_SIZE,
    NUM_WORKERS,
    CLASS_NAMES
)

from dataset import DeepfakeDataset, val_transform
from model import DeepfakeDetector


# ==========================================================
# 1. LOAD TEST DATASET
# ==========================================================

print("\nLoading test dataset...")

test_dataset = DeepfakeDataset(
    root_dir=TEST_PATH,
    transform=val_transform
)

if len(test_dataset) == 0:
    raise RuntimeError("No test images found.")

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

print("Test images:", len(test_dataset))


# ==========================================================
# 2. LOAD TRAINED MODEL
# ==========================================================

print("\nLoading trained model...")

model = DeepfakeDetector().to(DEVICE)

model_path = MODELS_PATH / "best_model.pth"

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

checkpoint = torch.load(
    model_path,
    map_location=DEVICE,
    weights_only=True
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully!")
print("Device:", DEVICE)


# ==========================================================
# 3. FRAME-LEVEL EVALUATION
# ==========================================================

print("\nStarting frame-level evaluation...")

all_labels = []
all_predictions = []
all_probabilities = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        predictions = torch.argmax(probabilities, dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(predictions.cpu().numpy().tolist())

        # Probability of fake (class 0)
        all_probabilities.extend(
            probabilities[:, 0].cpu().numpy().tolist()
        )

all_paths = [
    str(path) for path, label in test_dataset.samples
]

# Verify alignment
if not (
    len(all_labels)
    == len(all_predictions)
    == len(all_probabilities)
    == len(all_paths)
):
    raise RuntimeError("Prediction and image path counts do not match.")


# ==========================================================
# 4. FRAME-LEVEL METRICS
# ==========================================================

frame_accuracy = accuracy_score(all_labels, all_predictions)

frame_precision = precision_score(
    all_labels, all_predictions,
    pos_label=0, zero_division=0
)

frame_recall = recall_score(
    all_labels, all_predictions,
    pos_label=0, zero_division=0
)

frame_f1 = f1_score(
    all_labels, all_predictions,
    pos_label=0, zero_division=0
)

frame_binary_labels = [
    1 if label == 0 else 0 for label in all_labels
]

frame_auc = roc_auc_score(
    frame_binary_labels,
    all_probabilities
)

print("\n======================================")
print("       FRAME-LEVEL RESULTS")
print("======================================")

print(f"Accuracy  : {frame_accuracy * 100:.2f}%")
print(f"Precision : {frame_precision * 100:.2f}%")
print(f"Recall    : {frame_recall * 100:.2f}%")
print(f"F1 Score  : {frame_f1 * 100:.2f}%")
print(f"ROC-AUC   : {frame_auc:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

frame_cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)

print("Frame-level Confusion Matrix:")
print(frame_cm)


# ==========================================================
# 5. SAVE FRAME-LEVEL CONFUSION MATRIX
# ==========================================================

def save_confusion_matrix(cm, title, filename):

    plt.figure(figsize=(7, 6))

    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    plt.xticks([0, 1], CLASS_NAMES)
    plt.yticks([0, 1], CLASS_NAMES)

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center"
            )

    plt.tight_layout()

    plt.savefig(
        RESULTS_PATH / filename,
        dpi=300
    )

    plt.close()


save_confusion_matrix(
    frame_cm,
    "Frame-Level Confusion Matrix",
    "confusion_matrix.png"
)


# ==========================================================
# 6. SAVE FRAME-LEVEL ROC CURVE
# ==========================================================

def save_roc_curve(binary_labels, probabilities, auc, title, filename):

    fpr, tpr, thresholds = roc_curve(
        binary_labels,
        probabilities
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {auc:.4f}"
    )

    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)

    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig(
        RESULTS_PATH / filename,
        dpi=300
    )

    plt.close()


save_roc_curve(
    frame_binary_labels,
    all_probabilities,
    frame_auc,
    "Frame-Level ROC Curve",
    "roc_curve.png"
)


# ==========================================================
# 7. SAVE FRAME-LEVEL PREDICTIONS
# ==========================================================

frame_df = pd.DataFrame({

    "image_path": all_paths,

    "actual_label": [
        CLASS_NAMES[label] for label in all_labels
    ],

    "predicted_label": [
        CLASS_NAMES[prediction]
        for prediction in all_predictions
    ],

    "fake_probability": all_probabilities

})

frame_df.to_csv(
    RESULTS_PATH / "test_predictions.csv",
    index=False
)


# ==========================================================
# 8. VIDEO-LEVEL EVALUATION
# ==========================================================

print("\nStarting video-level evaluation...")

# Group frames using their class folder and video folder.
video_data = []

for i, image_path in enumerate(all_paths):

    path = pd.io.common.stringify_path(image_path)

    from pathlib import Path
    image_path_obj = Path(path)

    video_name = image_path_obj.parent.name
    video_class = image_path_obj.parent.parent.name

    video_data.append({

        "video_class": video_class,
        "video_name": video_name,
        "actual_label": all_labels[i],
        "fake_probability": all_probabilities[i]

    })


video_df = pd.DataFrame(video_data)

# Every video must have only one actual class label.
label_counts = video_df.groupby(
    ["video_class", "video_name"]
)["actual_label"].nunique()

if (label_counts > 1).any():
    raise RuntimeError("A video contains inconsistent actual labels.")

# Average fake probability across all sampled frames.
video_results = video_df.groupby(
    ["video_class", "video_name"],
    as_index=False
).agg(
    actual_label=("actual_label", "first"),
    average_fake_probability=("fake_probability", "mean"),
    frames_evaluated=("fake_probability", "count")
)

# Threshold: probability >= 0.5 means FAKE (class 0).
video_results["predicted_label"] = (
    video_results["average_fake_probability"]
    .apply(lambda probability: 0 if probability >= 0.5 else 1)
)

video_labels = video_results["actual_label"].tolist()

video_predictions = video_results["predicted_label"].tolist()

video_probabilities = (
    video_results["average_fake_probability"].tolist()
)

video_binary_labels = [
    1 if label == 0 else 0
    for label in video_labels
]


# ==========================================================
# 9. VIDEO-LEVEL METRICS
# ==========================================================

video_accuracy = accuracy_score(
    video_labels,
    video_predictions
)

video_precision = precision_score(
    video_labels,
    video_predictions,
    pos_label=0,
    zero_division=0
)

video_recall = recall_score(
    video_labels,
    video_predictions,
    pos_label=0,
    zero_division=0
)

video_f1 = f1_score(
    video_labels,
    video_predictions,
    pos_label=0,
    zero_division=0
)

video_auc = roc_auc_score(
    video_binary_labels,
    video_probabilities
)

print("\n======================================")
print("       VIDEO-LEVEL RESULTS")
print("======================================")

print("Videos evaluated:", len(video_results))

print(f"Accuracy  : {video_accuracy * 100:.2f}%")
print(f"Precision : {video_precision * 100:.2f}%")
print(f"Recall    : {video_recall * 100:.2f}%")
print(f"F1 Score  : {video_f1 * 100:.2f}%")
print(f"ROC-AUC   : {video_auc:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        video_labels,
        video_predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

video_cm = confusion_matrix(
    video_labels,
    video_predictions,
    labels=[0, 1]
)

print("Video-level Confusion Matrix:")
print(video_cm)


# ==========================================================
# 10. SAVE VIDEO-LEVEL RESULTS
# ==========================================================

video_results["actual_label"] = video_results[
    "actual_label"
].map(lambda label: CLASS_NAMES[label])

video_results["predicted_label"] = video_results[
    "predicted_label"
].map(lambda label: CLASS_NAMES[label])

video_results.to_csv(
    RESULTS_PATH / "video_predictions.csv",
    index=False
)

video_metrics = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],

    "Value": [
        video_accuracy,
        video_precision,
        video_recall,
        video_f1,
        video_auc
    ]

})

video_metrics.to_csv(
    RESULTS_PATH / "video_metrics.csv",
    index=False
)

save_confusion_matrix(
    video_cm,
    "Video-Level Confusion Matrix",
    "video_confusion_matrix.png"
)

save_roc_curve(
    video_binary_labels,
    video_probabilities,
    video_auc,
    "Video-Level ROC Curve",
    "video_roc_curve.png"
)


# ==========================================================
# 11. SAVE COMBINED METRICS
# ==========================================================

combined_metrics = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],

    "Frame_Level": [
        frame_accuracy,
        frame_precision,
        frame_recall,
        frame_f1,
        frame_auc
    ],

    "Video_Level": [
        video_accuracy,
        video_precision,
        video_recall,
        video_f1,
        video_auc
    ]

})

combined_metrics.to_csv(
    RESULTS_PATH / "combined_test_metrics.csv",
    index=False
)


# ==========================================================
# 12. COMPLETED
# ==========================================================

print("\n======================================")
print("       EVALUATION COMPLETED")
print("======================================")

print("\nTotal test videos:", len(video_results))
print("Total test frames:", len(test_dataset))

print("\nGenerated files:")
print("1. test_metrics.csv")
print("2. test_predictions.csv")
print("3. confusion_matrix.png")
print("4. roc_curve.png")
print("5. video_metrics.csv")
print("6. video_predictions.csv")
print("7. video_confusion_matrix.png")
print("8. video_roc_curve.png")
print("9. combined_test_metrics.csv")

print("\nResults saved in:", RESULTS_PATH)
