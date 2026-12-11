"""
HAM10000 Class-Weighted CNN Training

This is Experiment 2.

Baseline:
    CrossEntropyLoss()

This experiment:
    CrossEntropyLoss(weight=class_weights)

Everything else remains consistent with the baseline:

    - Same leakage-safe train/validation split
    - Same preprocessing
    - Same CNN architecture
    - Same optimizer
    - Same learning rate
    - Same number of epochs

The TEST set is NOT used.

Class weights are calculated ONLY from the training split.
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
    CLASS_NAMES,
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

MODEL_NAME = (
    "baseline_cnn_class_weighted"
)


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

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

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
# CALCULATE CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    dataframe
):
    """
    Calculate balanced class weights using
    ONLY the training dataframe.

    Weight formula:

        total_samples
        ----------------
        number_of_classes * class_count

    This gives larger weights to minority classes.
    """

    class_counts = (
        dataframe["dx"]
        .value_counts()
        .reindex(
            CLASS_NAMES,
            fill_value=0
        )
    )

    total_samples = (
        len(dataframe)
    )

    weights = (
        total_samples
        / (
            NUM_CLASSES
            * class_counts
        )
    )

    return (
        class_counts,
        weights
    )


# ============================================================
# TRAIN ONE EPOCH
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

    for images, labels in dataloader:

        images = images.to(
            device
        )

        labels = labels.to(
            device
        )

        optimizer.zero_grad()

        outputs = model(
            images
        )

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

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

        predictions = torch.argmax(
            outputs,
            dim=1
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
# VALIDATION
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

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )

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

            predictions = torch.argmax(
                outputs,
                dim=1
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
    class_weights,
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

        "class_weights":
            class_weights.tolist(),

        "num_classes":
            NUM_CLASSES,

        "image_size":
            IMAGE_SIZE,

        "class_names":
            CLASS_NAMES,

    }

    torch.save(
        checkpoint,
        checkpoint_path
    )

    return checkpoint_path


# ============================================================
# PLOT CURVES
# ============================================================

def plot_training_curves(
    history
):

    epochs = range(
        1,
        len(
            history[
                "train_loss"
            ]
        ) + 1
    )

    # --------------------------------------------------------
    # LOSS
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
        "Class-Weighted CNN - Training and Validation Loss"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR
        / "class_weighted_training_validation_loss.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # MACRO F1
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        epochs,
        history["train_f1"],
        label="Training Macro F1",
    )

    plt.plot(
        epochs,
        history["validation_f1"],
        label="Validation Macro F1",
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Macro F1"
    )

    plt.title(
        "Class-Weighted CNN - Macro F1"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR
        / "class_weighted_training_validation_f1.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("HAM10000 CLASS-WEIGHTED CNN TRAINING")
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
    # Load metadata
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
    # Calculate weights
    # --------------------------------------------------------

    print(
        "\nCalculating class weights from training data..."
    )

    class_counts, class_weights = (
        calculate_class_weights(
            train_df
        )
    )

    print(
        "\nTraining class counts:"
    )

    for class_name in CLASS_NAMES:

        print(
            f"  {class_name}: "
            f"{int(class_counts[class_name]):,}"
        )

    print(
        "\nClass weights:"
    )

    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        print(
            f"  {class_name}: "
            f"{class_weights.iloc[index]:.6f}"
        )

    # --------------------------------------------------------
    # Convert weights to tensor
    # --------------------------------------------------------

    class_weights_tensor = torch.tensor(
        class_weights.values,
        dtype=torch.float32,
        device=device,
    )

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    print(
        "\nCreating datasets..."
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
    # DataLoaders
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
    # CLASS-WEIGHTED LOSS
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # Scheduler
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
    # Best model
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
    print("STARTING CLASS-WEIGHTED TRAINING")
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

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        validation_metrics = validate_one_epoch(
            model=model,
            dataloader=validation_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step(
            validation_metrics["loss"]
        )

        # ----------------------------------------------------
        # Store history
        # ----------------------------------------------------

        for metric_name in [
            "loss",
            "accuracy",
            "precision",
            "recall",
            "f1",
        ]:

            history[
                f"train_{metric_name}"
            ].append(
                train_metrics[
                    metric_name
                ]
            )

            history[
                f"validation_{metric_name}"
            ].append(
                validation_metrics[
                    metric_name
                ]
            )

        # ----------------------------------------------------
        # Print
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

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        print(
            f"\nLearning Rate: "
            f"{current_lr:.6f}"
        )

        # ----------------------------------------------------
        # Save best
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
                class_weights=(
                    class_weights_tensor
                    .detach()
                    .cpu()
                ),
            )

            print(
                "\n✓ New best model saved:"
            )

            print(
                checkpoint_path
            )

    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history_path = (
        REPORT_DIR
        / "class_weighted_training_history.json"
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
    # SAVE CONFIG
    # ========================================================

    configuration = {

        "experiment":
            "class_weighted_loss",

        "seed":
            SEED,

        "image_size":
            IMAGE_SIZE,

        "batch_size":
            BATCH_SIZE,

        "epochs":
            NUM_EPOCHS,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "num_classes":
            NUM_CLASSES,

        "loss":
            "CrossEntropyLoss",

        "class_weights":
            True,

        "test_set_used":
            False,

        "class_weight_values":
            class_weights.tolist(),
    }

    configuration_path = (
        REPORT_DIR
        / "class_weighted_training_config.json"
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
    # PLOTS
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
    print("CLASS-WEIGHTED TRAINING COMPLETE")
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
        f"  Models: "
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
        "The test set was NOT used."
    )

    print(
        "This experiment changes only the loss weighting."
    )

    print("\n" + "=" * 70)


if __name__ == "__main__":

    main()