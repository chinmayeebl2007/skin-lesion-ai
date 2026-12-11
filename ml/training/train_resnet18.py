"""
Train ResNet-18 using ImageNet pretrained weights.

Phase 9: Transfer Learning

Important:
- Uses the leakage-safe train/validation split.
- Does NOT use the test set.
- Uses ImageNet pretrained ResNet-18.
- Uses the same preprocessing pipeline as previous experiments.
- Does NOT use class weighting in this experiment.
- Tracks loss, accuracy, macro precision, macro recall and macro F1.
- Saves the best model using validation loss.
"""

from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

from ml.datasets.ham10000_dataset import (
    HAM10000Dataset,
    load_split_dataframe,
)

from ml.models.resnet18_transfer import (
    ResNet18Transfer,
)

from ml.preprocessing.transforms import (
    get_train_transforms,
    get_validation_transforms,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


MODEL_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "reports"
)

PLOT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "plots"
)


MODEL_PATH = (
    MODEL_DIR
    / "resnet18_transfer_best.pth"
)

HISTORY_PATH = (
    REPORT_DIR
    / "resnet18_transfer_training_history.json"
)

CONFIG_PATH = (
    REPORT_DIR
    / "resnet18_transfer_training_config.json"
)

CURVES_PATH = (
    PLOT_DIR
    / "resnet18_transfer_training_curves.png"
)


# ============================================================
# TRAINING SETTINGS
# ============================================================

SEED = 42

IMAGE_SIZE = 224

BATCH_SIZE = 32

EPOCHS = 15

LEARNING_RATE = 0.0001

WEIGHT_DECAY = 0.0001

NUM_CLASSES = 7

NUM_WORKERS = 0


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# ============================================================
# CREATE DIRECTORIES
# ============================================================

def create_directories():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# LOAD DATA
# ============================================================

def create_dataloaders():

    print("=" * 70)
    print("LOADING DATA")
    print("=" * 70)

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

    train_dataset = HAM10000Dataset(
        dataframe=train_df,
        transform=get_train_transforms(),
    )

    validation_dataset = HAM10000Dataset(
        dataframe=validation_df,
        transform=get_validation_transforms(),
    )

    # --------------------------------------------------------
    # Create loaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    print(
        f"\nTraining batches: "
        f"{len(train_loader)}"
    )

    print(
        f"Validation batches: "
        f"{len(validation_loader)}"
    )

    return (
        train_loader,
        validation_loader,
    )


# ============================================================
# CALCULATE CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(
    labels,
    predictions,
):

    accuracy = accuracy_score(
        labels,
        predictions,
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )

    return (
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
):

    model.train()

    running_loss = 0.0

    all_labels = []

    all_predictions = []

    for images, labels in loader:

        images = images.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )

        optimizer.zero_grad()

        outputs = model(
            images
        )

        loss = criterion(
            outputs,
            labels,
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

        predictions = torch.argmax(
            outputs,
            dim=1,
        )

        all_labels.extend(
            labels.detach()
            .cpu()
            .numpy()
            .tolist()
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
            .tolist()
        )

    epoch_loss = (
        running_loss
        / len(loader.dataset)
    )

    (
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
    ) = calculate_metrics(
        all_labels,
        all_predictions,
    )

    return (
        epoch_loss,
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
    )


# ============================================================
# VALIDATE ONE EPOCH
# ============================================================

def validate_one_epoch(
    model,
    loader,
    criterion,
):

    model.eval()

    running_loss = 0.0

    all_labels = []

    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels,
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1,
            )

            all_labels.extend(
                labels.cpu()
                .numpy()
                .tolist()
            )

            all_predictions.extend(
                predictions.cpu()
                .numpy()
                .tolist()
            )

    epoch_loss = (
        running_loss
        / len(loader.dataset)
    )

    (
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
    ) = calculate_metrics(
        all_labels,
        all_predictions,
    )

    return (
        epoch_loss,
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
    )


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    validation_loss,
    validation_accuracy,
    validation_macro_precision,
    validation_macro_recall,
    validation_macro_f1,
):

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

        "validation_accuracy":
            validation_accuracy,

        "validation_macro_precision":
            validation_macro_precision,

        "validation_macro_recall":
            validation_macro_recall,

        "validation_macro_f1":
            validation_macro_f1,

        "num_classes":
            NUM_CLASSES,

        "model_name":
            "ResNet18Transfer",

        "pretrained":
            True,
    }

    torch.save(
        checkpoint,
        MODEL_PATH,
    )


# ============================================================
# SAVE TRAINING CURVES
# ============================================================

def save_training_curves(
    history
):

    epochs = range(
        1,
        len(
            history["train_loss"]
        ) + 1,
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
        label="Train Loss",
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
        "ResNet-18 Transfer Learning - Loss"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR
        / "resnet18_transfer_loss.png",
        dpi=300,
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
        label="Train Accuracy",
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
        "ResNet-18 Transfer Learning - Accuracy"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR
        / "resnet18_transfer_accuracy.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Macro F1
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        epochs,
        history["train_macro_f1"],
        label="Train Macro F1",
    )

    plt.plot(
        epochs,
        history["validation_macro_f1"],
        label="Validation Macro F1",
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Macro F1"
    )

    plt.title(
        "ResNet-18 Transfer Learning - Macro F1"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR
        / "resnet18_transfer_macro_f1.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# SAVE HISTORY
# ============================================================

def save_history(
    history
):

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            history,
            file,
            indent=4,
        )


# ============================================================
# SAVE CONFIGURATION
# ============================================================

def save_config():

    config = {

        "experiment":
            "ResNet-18 Transfer Learning",

        "model":
            "ResNet18Transfer",

        "pretrained":
            True,

        "num_classes":
            NUM_CLASSES,

        "image_size":
            IMAGE_SIZE,

        "batch_size":
            BATCH_SIZE,

        "epochs":
            EPOCHS,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "optimizer":
            "Adam",

        "scheduler":
            "ReduceLROnPlateau",

        "loss":
            "CrossEntropyLoss",

        "seed":
            SEED,

        "device":
            str(DEVICE),

        "test_set_used":
            False,

        "class_weighting":
            False,
    }

    with open(
        CONFIG_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config,
            file,
            indent=4,
        )


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print("\n" + "=" * 70)

    print(
        "PHASE 9 - RESNET-18 TRANSFER LEARNING"
    )

    print("=" * 70)

    print(
        "\nImportant:"
    )

    print(
        "- ImageNet pretrained weights"
    )

    print(
        "- Same leakage-safe train/validation split"
    )

    print(
        "- No class weighting"
    )

    print(
        "- Test set NOT used"
    )

    print(
        f"- Device: {DEVICE}"
    )

    # --------------------------------------------------------
    # Setup
    # --------------------------------------------------------

    set_seed(
        SEED
    )

    create_directories()

    save_config()

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    (
        train_loader,
        validation_loader,
    ) = create_dataloaders()

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CREATING RESNET-18 MODEL")
    print("=" * 70)

    model = ResNet18Transfer(
        num_classes=NUM_CLASSES
    )

    model = model.to(
        DEVICE
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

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

        "train_macro_precision": [],

        "validation_macro_precision": [],

        "train_macro_recall": [],

        "validation_macro_recall": [],

        "train_macro_f1": [],

        "validation_macro_f1": [],

        "learning_rate": [],
    }

    # --------------------------------------------------------
    # Best model tracking
    # --------------------------------------------------------

    best_validation_loss = float(
        "inf"
    )

    best_epoch = 0

    best_accuracy = 0.0

    best_macro_precision = 0.0

    best_macro_recall = 0.0

    best_macro_f1 = 0.0

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        print(
            "\n" + "=" * 70
        )

        print(
            f"Epoch {epoch}/{EPOCHS}"
        )

        print(
            "=" * 70
        )

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        (
            train_loss,
            train_accuracy,
            train_macro_precision,
            train_macro_recall,
            train_macro_f1,
        ) = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        (
            validation_loss,
            validation_accuracy,
            validation_macro_precision,
            validation_macro_recall,
            validation_macro_f1,
        ) = validate_one_epoch(
            model,
            validation_loader,
            criterion,
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step(
            validation_loss
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        # ----------------------------------------------------
        # Store history
        # ----------------------------------------------------

        history[
            "train_loss"
        ].append(
            train_loss
        )

        history[
            "validation_loss"
        ].append(
            validation_loss
        )

        history[
            "train_accuracy"
        ].append(
            train_accuracy
        )

        history[
            "validation_accuracy"
        ].append(
            validation_accuracy
        )

        history[
            "train_macro_precision"
        ].append(
            train_macro_precision
        )

        history[
            "validation_macro_precision"
        ].append(
            validation_macro_precision
        )

        history[
            "train_macro_recall"
        ].append(
            train_macro_recall
        )

        history[
            "validation_macro_recall"
        ].append(
            validation_macro_recall
        )

        history[
            "train_macro_f1"
        ].append(
            train_macro_f1
        )

        history[
            "validation_macro_f1"
        ].append(
            validation_macro_f1
        )

        history[
            "learning_rate"
        ].append(
            current_lr
        )

        # ----------------------------------------------------
        # Print results
        # ----------------------------------------------------

        print(
            f"\nTrain Loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"Train Accuracy: "
            f"{train_accuracy:.4f}"
        )

        print(
            f"Train Macro Precision: "
            f"{train_macro_precision:.4f}"
        )

        print(
            f"Train Macro Recall: "
            f"{train_macro_recall:.4f}"
        )

        print(
            f"Train Macro F1: "
            f"{train_macro_f1:.4f}"
        )

        print(
            f"\nValidation Loss: "
            f"{validation_loss:.4f}"
        )

        print(
            f"Validation Accuracy: "
            f"{validation_accuracy:.4f}"
        )

        print(
            f"Validation Macro Precision: "
            f"{validation_macro_precision:.4f}"
        )

        print(
            f"Validation Macro Recall: "
            f"{validation_macro_recall:.4f}"
        )

        print(
            f"Validation Macro F1: "
            f"{validation_macro_f1:.4f}"
        )

        print(
            f"\nLearning Rate: "
            f"{current_lr:.6f}"
        )

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if (
            validation_loss
            < best_validation_loss
        ):

            best_validation_loss = (
                validation_loss
            )

            best_epoch = epoch

            best_accuracy = (
                validation_accuracy
            )

            best_macro_precision = (
                validation_macro_precision
            )

            best_macro_recall = (
                validation_macro_recall
            )

            best_macro_f1 = (
                validation_macro_f1
            )

            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                validation_loss,
                validation_accuracy,
                validation_macro_precision,
                validation_macro_recall,
                validation_macro_f1,
            )

            print(
                "\n✓ New best model saved:"
            )

            print(
                MODEL_PATH
            )

    # --------------------------------------------------------
    # Save final history
    # --------------------------------------------------------

    print(
        "\nGenerating training curves..."
    )

    save_history(
        history
    )

    save_training_curves(
        history
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "RESNET-18 TRANSFER LEARNING COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"\nBest epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_validation_loss:.4f}"
    )

    print(
        f"Best validation accuracy: "
        f"{best_accuracy:.4f}"
    )

    print(
        f"Best validation macro precision: "
        f"{best_macro_precision:.4f}"
    )

    print(
        f"Best validation macro recall: "
        f"{best_macro_recall:.4f}"
    )

    print(
        f"Best validation macro F1: "
        f"{best_macro_f1:.4f}"
    )

    print(
        "\nSaved artifacts:"
    )

    print(
        f"  Model: {MODEL_PATH}"
    )

    print(
        f"  History: {HISTORY_PATH}"
    )

    print(
        f"  Config: {CONFIG_PATH}"
    )

    print(
        f"  Plots: {PLOT_DIR}"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "The test set was NOT used."
    )

    print(
        "This experiment uses pretrained ResNet-18 "
        "without class weighting."
    )

    print(
        "\n" + "=" * 70
    )


if __name__ == "__main__":

    main()