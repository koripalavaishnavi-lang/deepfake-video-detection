import csv
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path

from tqdm import tqdm

from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import (
    DeepfakeDataset,
    train_transform,
    val_transform
)

from model import DeepfakeDetector

from config import (
    TRAIN_PATH,
    VAL_PATH,
    DEVICE,
    BATCH_SIZE,
    NUM_WORKERS,
    LEARNING_RATE,
    EPOCHS,
    RANDOM_SEED,
    MODELS_PATH,
    RESULTS_PATH
)


# =====================================================
# RANDOM SEED
# =====================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================
# SAVE CHECKPOINT
# =====================================================

def save_checkpoint(
    epoch,
    model,
    optimizer,
    scheduler,
    best_accuracy,
    checkpoint_path
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "best_accuracy": best_accuracy

    }

    torch.save(checkpoint, checkpoint_path)

    print("\nCheckpoint saved.")


# =====================================================
# LOAD CHECKPOINT
# =====================================================

def load_checkpoint(
    model,
    optimizer,
    scheduler,
    checkpoint_path
):

    start_epoch = 0
    best_accuracy = 0.0

    if checkpoint_path.exists():

        print("\nLoading checkpoint...\n")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_accuracy = checkpoint["best_accuracy"]

        print(f"Resuming from Epoch {start_epoch}")

    return start_epoch, best_accuracy


# =====================================================
# CSV LOGGER
# =====================================================

CSV_FILE = RESULTS_PATH / "training_history.csv"

if not CSV_FILE.exists():

    with open(CSV_FILE, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([

            "Epoch",

            "Train Loss",

            "Train Accuracy",

            "Validation Loss",

            "Validation Accuracy"

        ])
        # =====================================================
# MAIN FUNCTION
# =====================================================

def main():

    set_seed(RANDOM_SEED)

    print("\n==========================================")
    print("Loading Dataset...")
    print("==========================================")

    train_dataset = DeepfakeDataset(
        TRAIN_PATH,
        transform=train_transform
    )

    val_dataset = DeepfakeDataset(
        VAL_PATH,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    print(f"\nTraining Images   : {len(train_dataset)}")
    print(f"Validation Images : {len(val_dataset)}")

    # =====================================================
    # MODEL
    # =====================================================

    print("\n==========================================")
    print("Loading EfficientNet-B0...")
    print("==========================================")

    model = DeepfakeDetector().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    BEST_MODEL = MODELS_PATH / "best_model.pth"

    CHECKPOINT = MODELS_PATH / "checkpoint.pth"

    start_epoch, best_accuracy = load_checkpoint(
        model,
        optimizer,
        scheduler,
        CHECKPOINT
    )

    patience = 5
    patience_counter = 0

    interrupted = False

    print("\n==========================================")
    print("Training Started")
    print("==========================================")

    try:
                # =====================================================
        # TRAINING LOOP
        # =====================================================

        for epoch in range(start_epoch, EPOCHS):

            print("\n" + "=" * 60)
            print(f"Epoch {epoch + 1}/{EPOCHS}")
            print("=" * 60)

            # -------------------------
            # TRAIN
            # -------------------------

            model.train()

            train_loss = 0.0
            train_correct = 0
            train_total = 0

            train_bar = tqdm(
                train_loader,
                desc="Training",
                leave=True
            )

            for images, labels in train_bar:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                outputs = model(images)

                loss = criterion(outputs, labels)

                loss.backward()

                optimizer.step()

                train_loss += loss.item()

                _, predicted = torch.max(outputs, 1)

                train_correct += (predicted == labels).sum().item()

                train_total += labels.size(0)

                train_bar.set_postfix(
                    loss=f"{loss.item():.4f}"
                )

            train_loss /= len(train_loader)

            train_accuracy = (
                train_correct / train_total
            ) * 100

            # -------------------------
            # VALIDATION
            # -------------------------

            model.eval()

            val_loss = 0.0
            val_correct = 0
            val_total = 0

            val_bar = tqdm(
                val_loader,
                desc="Validation",
                leave=True
            )

            with torch.no_grad():

                for images, labels in val_bar:

                    images = images.to(DEVICE)
                    labels = labels.to(DEVICE)

                    outputs = model(images)

                    loss = criterion(outputs, labels)

                    val_loss += loss.item()

                    _, predicted = torch.max(outputs, 1)

                    val_correct += (
                        predicted == labels
                    ).sum().item()

                    val_total += labels.size(0)

            val_loss /= len(val_loader)

            val_accuracy = (
                val_correct / val_total
            ) * 100

            scheduler.step(val_loss)

            print()

            print(f"Train Loss : {train_loss:.4f}")
            print(f"Train Acc  : {train_accuracy:.2f}%")

            print()

            print(f"Val Loss   : {val_loss:.4f}")
            print(f"Val Acc    : {val_accuracy:.2f}%")
                        # =====================================================
            # SAVE BEST MODEL
            # =====================================================

            if val_accuracy > best_accuracy:

                best_accuracy = val_accuracy

                torch.save(
                    model.state_dict(),
                    BEST_MODEL
                )

                print("\n✅ Best model saved.")

                patience_counter = 0

            else:

                patience_counter += 1

                print(
                    f"Early Stopping Counter : "
                    f"{patience_counter}/{patience}"
                )

            # =====================================================
            # SAVE CHECKPOINT
            # =====================================================

            save_checkpoint(
                epoch,
                model,
                optimizer,
                scheduler,
                best_accuracy,
                CHECKPOINT
            )

            # =====================================================
            # SAVE TRAINING HISTORY
            # =====================================================

            with open(
                CSV_FILE,
                "a",
                newline=""
            ) as f:

                writer = csv.writer(f)

                writer.writerow([
                    epoch + 1,
                    round(train_loss, 4),
                    round(train_accuracy, 2),
                    round(val_loss, 4),
                    round(val_accuracy, 2)
                ])

            # =====================================================
            # EARLY STOPPING
            # =====================================================

            if patience_counter >= patience:

                print("\nEarly stopping triggered.")

                break

    except KeyboardInterrupt:

        print("\n\nTraining interrupted by user.")

        save_checkpoint(
            epoch,
            model,
            optimizer,
            scheduler,
            best_accuracy,
            CHECKPOINT
        )

        print("\nCheckpoint saved successfully.")
        print("Run the script again to resume training.")

        interrupted = True

    finally:

        if not interrupted:

            print("\n" + "=" * 60)
            print("Training Finished Successfully")
            print("=" * 60)

            print(
                f"\nBest Validation Accuracy : "
                f"{best_accuracy:.2f}%"
            )

            print(f"Best Model : {BEST_MODEL}")
            print(f"Checkpoint : {CHECKPOINT}")
            print(f"History CSV: {CSV_FILE}")


# =====================================================
# WINDOWS ENTRY POINT
# =====================================================

if __name__ == "__main__":

    torch.multiprocessing.freeze_support()

    main()


    