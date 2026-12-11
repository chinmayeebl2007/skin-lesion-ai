"""
Train the HAM10000 Baseline CNN.

This script:

1. Loads the leakage-safe train/validation splits.
2. Creates PyTorch DataLoaders.
3. Builds the baseline CNN.
4. Trains using CrossEntropyLoss.
5. Tracks training and validation loss.
6. Tracks training and validation accuracy.
7. Calculates validation precision, recall and F1.
8. Saves the best model based on validation loss.
9. Saves training history.
10. Generates training curves.

IMPORTANT:

The TEST dataset is deliberately NOT loaded here.

The test set must remain untouched until final evaluation.
"""

from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from ml.datasets.ham10000_dataset import (
    HAM10000Dataset,
    load_split_dataframe,
)

from ml.preprocessing.transforms import (
    get_train_transforms,
    get_validation_transforms,
)

from ml.models.baseline_cnn import (
    BaselineCNN,
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

IMAGE_SIZE = 224

BATCH_SIZE = 32

NUM_EPOCHS = 15

LEARNING_RATE = 0.001

WEIGHT_DECAY = 1e-4

NUM_CLASSES = 7

NUM_WORKERS = 0

MODEL_NAME = "baseline_cnn"


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

ARTIFACTS_DIR = (
    PROJECT_ROOT
    / "artifacts"
)

MODEL_DIR = (
    ARTIFACTS_DIR
    / "models"
)

REPORT_DIR = (
    ARTIFACTS_DIR
    / "reports"
)

PLOT_DIR = (
    ARTIFACTS_DIR
    / "plots"
)


MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PLOT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# RANDOM SEED
# ============================================================

def set_seed(seed):
    """
    Set random seeds for reproducibility.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if torch.cuda.is_available():

        return torch.device(
            "cuda"
        )

    return torch.device(
        "cpu"
    )


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
):

    model.train()

    running_loss = 0.0

    all_predictions = []

    all_labels = []

    total_samples = 0

    for batch_index, (
        images,
        labels,
    ) in enumerate(dataloader):

        images = images.to(
            device
        )

        labels = labels.to(
            device
        )

        # ----------------------------------------------------
        # Clear gradients
        # ----------------------------------------------------

        optimizer.zero_grad()

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        outputs = model(
            images
        )

        loss = criterion(
            outputs,
            labels
        )

        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        loss.backward()

        optimizer.step()

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        batch_size = (
            images.size(0)
        )

        running_loss += (
            loss.item()
            * batch_size
        )

        total_samples += (
            batch_size
        )

        predictions = (
            torch.argmax(
                outputs,
                dim=1
            )
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
            .tolist()
        )

        all_labels.extend(
            labels.detach()
            .cpu()
            .numpy()
            .tolist()
        )

    epoch_loss = (
        running_loss
        / total_samples
    )

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    epoch_precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    epoch_recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    epoch_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    return {
        "loss": epoch_loss,
        "accuracy": epoch_accuracy,
        "precision": epoch_precision,
        "recall": epoch_recall,
        "f1": epoch_f1,
    }


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate_one_epoch(
    model,
    dataloader,
    criterion,
    device,
):

    model.eval()

    running_loss = 0.0

    all_predictions = []

    all_labels = []

    total_samples = 0

    with torch.no_grad():

        for images, labels in dataloader:

            images = images.to(
                device
            )

            labels = labels.to(
                device
            )

            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )

            # ------------------------------------------------
            # Statistics
            # ------------------------------------------------

            batch_size = (
                images.size(0)
            )

            running_loss += (
                loss.item()
                * batch_size
            )

            total_samples += (
                batch_size
            )

            predictions = (
                torch.argmax(
                    outputs,
                    dim=1
                )
            )

            all_predictions.extend(
                predictions.cpu()
                .numpy()
                .tolist()
            )

            all_labels.extend(
                labels.cpu()
                .numpy()
                .tolist()
            )

    epoch_loss = (
        running_loss
        / total_samples
    )

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    epoch_precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    epoch_recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    epoch_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    return {
        "loss": epoch_loss,
        "accuracy": epoch_accuracy,
        "precision": epoch_precision,
        "recall": epoch_recall,
        "f1": epoch_f1,
    }


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    validation_loss,
    validation_metrics,
):

    checkpoint_path = (
        MODEL_DIR
        / f"{MODEL_NAME}_best.pth"
    )

    checkpoint = {
        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "validation_loss":
            validation_loss,

        "validation_metrics":
            validation_metrics,

        "num_classes":
            NUM_CLASSES,

        "image_size":
            IMAGE_SIZE,

        "class_names": [
            "akiec",
            "bcc",
            "bkl",
            "df",
            "mel",
            "nv",
            "vasc",
        ],
    }

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    return checkpoint_path


# ============================================================
# PLOT TRAINING CURVES
# ============================================================

def plot_training_curves(
    history
):

    epochs = range(
        1,
        len(history["train_loss"]) + 1
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        epochs,
        history["train_loss"],
        label="Training Loss",
    )

    plt.plot(
        epochs,
        history["validation_loss"],
        label="Validation Loss",
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss"
    )

    plt.title(
        "Baseline CNN - Training and Validation Loss"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR
        / "baseline_training_validation_loss.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        epochs,
        history["train_accuracy"],
        label="Training Accuracy",
    )

    plt.plot(
        epochs,
        history["validation_accuracy"],
        label="Validation Accuracy",
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.title(
        "Baseline CNN - Training and Validation Accuracy"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR
        / "baseline_training_validation_accuracy.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("HAM10000 BASELINE CNN TRAINING")
    print("=" * 70)

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    set_seed(
        SEED
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print(
        f"\nDevice: {device}"
    )

    if device.type == "cuda":

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    else:

        print(
            "\nGPU not available."
        )

        print(
            "Training will use the CPU."
        )

    # --------------------------------------------------------
    # Load split metadata
    # --------------------------------------------------------

    print(
        "\nLoading training and validation metadata..."
    )

    train_df = load_split_dataframe(
        "train"
    )

    validation_df = load_split_dataframe(
        "validation"
    )

    print(
        f"Training images: "
        f"{len(train_df):,}"
    )

    print(
        f"Validation images: "
        f"{len(validation_df):,}"
    )

    # --------------------------------------------------------
    # Create datasets
    # --------------------------------------------------------

    print(
        "\nCreating PyTorch datasets..."
    )

    train_dataset = HAM10000Dataset(
        dataframe=train_df,
        transform=get_train_transforms(),
    )

    validation_dataset = HAM10000Dataset(
        dataframe=validation_df,
        transform=get_validation_transforms(),
    )

    # --------------------------------------------------------
    # Create DataLoaders
    # --------------------------------------------------------

    print(
        "Creating DataLoaders..."
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    print(
        f"\nTraining batches: "
        f"{len(train_loader):,}"
    )

    print(
        f"Validation batches: "
        f"{len(validation_loader):,}"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print(
        "\nCreating Baseline CNN..."
    )

    model = BaselineCNN(
        num_classes=NUM_CLASSES
    )

    model = model.to(
        device
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    # IMPORTANT:
    #
    # This is the unweighted baseline.
    #
    # We deliberately do not use class weights yet.
    # Class imbalance handling will be a separate experiment.

    criterion = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # Learning-rate scheduler
    # --------------------------------------------------------

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    # --------------------------------------------------------
    # History
    # --------------------------------------------------------

    history = {
        "train_loss": [],
        "validation_loss": [],

        "train_accuracy": [],
        "validation_accuracy": [],

        "train_precision": [],
        "validation_precision": [],

        "train_recall": [],
        "validation_recall": [],

        "train_f1": [],
        "validation_f1": [],
    }

    # --------------------------------------------------------
    # Best model tracking
    # --------------------------------------------------------

    best_validation_loss = float(
        "inf"
    )

    best_epoch = 0

    best_validation_metrics = None

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)

    for epoch in range(
        NUM_EPOCHS
    ):

        print(
            f"\nEpoch "
            f"{epoch + 1}/{NUM_EPOCHS}"
        )

        print(
            "-" * 70
        )

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        validation_metrics = validate_one_epoch(
            model=model,
            dataloader=validation_loader,
            criterion=criterion,
            device=device,
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step(
            validation_metrics["loss"]
        )

        # ----------------------------------------------------
        # Store history
        # ----------------------------------------------------

        history["train_loss"].append(
            train_metrics["loss"]
        )

        history["validation_loss"].append(
            validation_metrics["loss"]
        )

        history["train_accuracy"].append(
            train_metrics["accuracy"]
        )

        history["validation_accuracy"].append(
            validation_metrics["accuracy"]
        )

        history["train_precision"].append(
            train_metrics["precision"]
        )

        history["validation_precision"].append(
            validation_metrics["precision"]
        )

        history["train_recall"].append(
            train_metrics["recall"]
        )

        history["validation_recall"].append(
            validation_metrics["recall"]
        )

        history["train_f1"].append(
            train_metrics["f1"]
        )

        history["validation_f1"].append(
            validation_metrics["f1"]
        )

        # ----------------------------------------------------
        # Print metrics
        # ----------------------------------------------------

        print(
            f"Train Loss: "
            f"{train_metrics['loss']:.4f}"
        )

        print(
            f"Train Accuracy: "
            f"{train_metrics['accuracy']:.4f}"
        )

        print(
            f"Train Macro Precision: "
            f"{train_metrics['precision']:.4f}"
        )

        print(
            f"Train Macro Recall: "
            f"{train_metrics['recall']:.4f}"
        )

        print(
            f"Train Macro F1: "
            f"{train_metrics['f1']:.4f}"
        )

        print()

        print(
            f"Validation Loss: "
            f"{validation_metrics['loss']:.4f}"
        )

        print(
            f"Validation Accuracy: "
            f"{validation_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation Macro Precision: "
            f"{validation_metrics['precision']:.4f}"
        )

        print(
            f"Validation Macro Recall: "
            f"{validation_metrics['recall']:.4f}"
        )

        print(
            f"Validation Macro F1: "
            f"{validation_metrics['f1']:.4f}"
        )

        # ----------------------------------------------------
        # Current learning rate
        # ----------------------------------------------------

        current_learning_rate = (
            optimizer.param_groups[0]["lr"]
        )

        print(
            f"\nLearning Rate: "
            f"{current_learning_rate:.6f}"
        )

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if (
            validation_metrics["loss"]
            < best_validation_loss
        ):

            best_validation_loss = (
                validation_metrics["loss"]
            )

            best_epoch = (
                epoch + 1
            )

            best_validation_metrics = (
                validation_metrics.copy()
            )

            checkpoint_path = save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch + 1,
                validation_loss=(
                    validation_metrics["loss"]
                ),
                validation_metrics=(
                    validation_metrics
                ),
            )

            print(
                "\n✓ New best model saved:"
            )

            print(
                checkpoint_path
            )

    # ========================================================
    # SAVE TRAINING HISTORY
    # ========================================================

    history_path = (
        REPORT_DIR
        / "baseline_training_history.json"
    )

    with open(
        history_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            history,
            file,
            indent=4,
        )

    # ========================================================
    # SAVE CONFIGURATION
    # ========================================================

    configuration = {
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "num_classes": NUM_CLASSES,
        "num_workers": NUM_WORKERS,
        "model": MODEL_NAME,
        "loss": "CrossEntropyLoss",
        "class_weights": False,
        "test_set_used": False,
    }

    configuration_path = (
        REPORT_DIR
        / "baseline_training_config.json"
    )

    with open(
        configuration_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
        )

    # ========================================================
    # PLOT CURVES
    # ========================================================

    print(
        "\nGenerating training curves..."
    )

    plot_training_curves(
        history
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("BASELINE CNN TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"\nBest epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_validation_loss:.4f}"
    )

    if best_validation_metrics:

        print(
            f"Best validation accuracy: "
            f"{best_validation_metrics['accuracy']:.4f}"
        )

        print(
            f"Best validation macro precision: "
            f"{best_validation_metrics['precision']:.4f}"
        )

        print(
            f"Best validation macro recall: "
            f"{best_validation_metrics['recall']:.4f}"
        )

        print(
            f"Best validation macro F1: "
            f"{best_validation_metrics['f1']:.4f}"
        )

    print(
        "\nSaved artifacts:"
    )

    print(
        f"  Model: "
        f"{MODEL_DIR}"
    )

    print(
        f"  Reports: "
        f"{REPORT_DIR}"
    )

    print(
        f"  Plots: "
        f"{PLOT_DIR}"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "The test set was NOT used during baseline training."
    )

    print(
        "The test set will be used only during final evaluation."
    )

    print("\n" + "=" * 70)


if __name__ == "__main__":

    main()