"""
Phase 11: Final Test Evaluation for ResNet-18

Evaluates the validation-selected ResNet-18 checkpoint
on the untouched HAM10000 test split.

Important:
- No training is performed.
- No hyperparameters are changed.
- The test set is used only for final evaluation.
- The validation-selected checkpoint is evaluated exactly as saved.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from ml.datasets.ham10000_dataset import (
    HAM10000Dataset,
    load_split_dataframe,
    CLASS_NAMES,
)

from ml.models.resnet18_transfer import (
    ResNet18Transfer,
)

from ml.preprocessing.transforms import (
    get_test_transforms,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "resnet18_transfer_best.pth"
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


# ============================================================
# OUTPUT FILES
# ============================================================

PREDICTIONS_PATH = (
    REPORT_DIR
    / "resnet18_test_predictions.csv"
)

EVALUATION_PATH = (
    REPORT_DIR
    / "resnet18_test_evaluation.json"
)

PER_CLASS_PATH = (
    REPORT_DIR
    / "resnet18_test_per_class_metrics.csv"
)

CONFUSION_MATRIX_CSV = (
    REPORT_DIR
    / "resnet18_test_confusion_matrix.csv"
)

CONFUSION_MATRIX_PLOT = (
    PLOT_DIR
    / "resnet18_test_confusion_matrix.png"
)


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 32

NUM_WORKERS = 0

NUM_CLASSES = len(
    CLASS_NAMES
)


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

def set_seed(seed=42):

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found:\n"
            f"{MODEL_PATH}"
        )

    # --------------------------------------------------------
    # Create the exact same model architecture used during
    # training.
    # --------------------------------------------------------

    model = ResNet18Transfer(
        num_classes=NUM_CLASSES
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    # --------------------------------------------------------
    # Support both:
    #
    # 1. Plain state_dict
    # 2. Dictionary containing model_state_dict
    # --------------------------------------------------------

    if (
        isinstance(
            checkpoint,
            dict,
        )
        and
        "model_state_dict"
        in checkpoint
    ):

        state_dict = (
            checkpoint[
                "model_state_dict"
            ]
        )

        checkpoint_epoch = (
            checkpoint.get(
                "epoch"
            )
        )

        checkpoint_val_loss = (
            checkpoint.get(
                "val_loss"
            )
        )

        checkpoint_val_accuracy = (
            checkpoint.get(
                "val_accuracy"
            )
        )

    else:

        state_dict = checkpoint

        checkpoint_epoch = None

        checkpoint_val_loss = None

        checkpoint_val_accuracy = None

    model.load_state_dict(
        state_dict
    )

    model.to(
        DEVICE
    )

    model.eval()

    return (
        model,
        checkpoint_epoch,
        checkpoint_val_loss,
        checkpoint_val_accuracy,
    )


# ============================================================
# CALCULATE SPECIFICITY
# ============================================================

def calculate_specificity(
    confusion,
):

    specificities = []

    total = confusion.sum()

    for class_index in range(
        confusion.shape[0]
    ):

        true_positive = (
            confusion[
                class_index,
                class_index,
            ]
        )

        false_positive = (
            confusion[
                :,
                class_index,
            ].sum()
            - true_positive
        )

        false_negative = (
            confusion[
                class_index,
                :
            ].sum()
            - true_positive
        )

        true_negative = (
            total
            - true_positive
            - false_positive
            - false_negative
        )

        denominator = (
            true_negative
            + false_positive
        )

        if denominator == 0:

            specificity = 0.0

        else:

            specificity = (
                true_negative
                / denominator
            )

        specificities.append(
            specificity
        )

    return specificities


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate(
    model,
    dataset,
):

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            DEVICE.type == "cuda"
        ),
    )

    all_predictions = []

    all_targets = []

    all_probabilities = []

    total_loss = 0.0

    total_samples = 0

    criterion = (
        torch.nn.CrossEntropyLoss()
    )

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True,
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True,
            )

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels,
            )

            probabilities = (
                torch.softmax(
                    outputs,
                    dim=1,
                )
            )

            predictions = (
                torch.argmax(
                    outputs,
                    dim=1,
                )
            )

            batch_size = (
                labels.size(0)
            )

            total_loss += (
                loss.item()
                * batch_size
            )

            total_samples += (
                batch_size
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_targets.extend(
                labels.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    average_loss = (
        total_loss
        / total_samples
    )

    return (
        average_loss,
        np.array(
            all_targets
        ),
        np.array(
            all_predictions
        ),
        np.array(
            all_probabilities
        ),
    )


# ============================================================
# CREATE PER-CLASS METRICS
# ============================================================

def create_per_class_metrics(
    targets,
    predictions,
    confusion,
):

    precision = precision_score(
        targets,
        predictions,
        labels=list(
            range(NUM_CLASSES)
        ),
        average=None,
        zero_division=0,
    )

    recall = recall_score(
        targets,
        predictions,
        labels=list(
            range(NUM_CLASSES)
        ),
        average=None,
        zero_division=0,
    )

    f1 = f1_score(
        targets,
        predictions,
        labels=list(
            range(NUM_CLASSES)
        ),
        average=None,
        zero_division=0,
    )

    specificity = (
        calculate_specificity(
            confusion
        )
    )

    support = np.bincount(
        targets,
        minlength=NUM_CLASSES,
    )

    rows = []

    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        rows.append(
            {
                "class": class_name,

                "precision": float(
                    precision[index]
                ),

                "recall_sensitivity": float(
                    recall[index]
                ),

                "f1_score": float(
                    f1[index]
                ),

                "specificity": float(
                    specificity[index]
                ),

                "support": int(
                    support[index]
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# CREATE CONFUSION MATRIX PLOT
# ============================================================

def plot_confusion_matrix(
    confusion,
):

    plt.figure(
        figsize=(9, 8)
    )

    plt.imshow(
        confusion,
        interpolation="nearest",
    )

    plt.title(
        "ResNet-18 Test Confusion Matrix"
    )

    plt.colorbar()

    tick_marks = np.arange(
        NUM_CLASSES
    )

    plt.xticks(
        tick_marks,
        CLASS_NAMES,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        tick_marks,
        CLASS_NAMES,
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "True Class"
    )

    threshold = (
        confusion.max()
        / 2.0
    )

    for row in range(
        confusion.shape[0]
    ):

        for column in range(
            confusion.shape[1]
        ):

            value = confusion[
                row,
                column
            ]

            plt.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
            )

    plt.tight_layout()

    plt.savefig(
        CONFUSION_MATRIX_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    dataframe,
    targets,
    predictions,
    probabilities,
):

    output = dataframe.copy()

    output[
        "true_class"
    ] = [
        CLASS_NAMES[index]
        for index in targets
    ]

    output[
        "predicted_class"
    ] = [
        CLASS_NAMES[index]
        for index in predictions
    ]

    output[
        "correct"
    ] = (
        targets
        == predictions
    )

    output[
        "confidence"
    ] = probabilities.max(
        axis=1
    )

    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        output[
            f"prob_{class_name}"
        ] = probabilities[
            :,
            index
        ]

    output.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n"
        + "=" * 100
    )

    print(
        "PHASE 11 - FINAL RESNET-18 TEST EVALUATION"
    )

    print(
        "=" * 100
    )

    print(
        f"\nDevice: {DEVICE}"
    )

    print(
        f"Checkpoint: {MODEL_PATH}"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "This evaluation uses the untouched test split."
    )

    print(
        "No training or parameter tuning is performed."
    )

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    set_seed(42)

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    (
        model,
        checkpoint_epoch,
        checkpoint_val_loss,
        checkpoint_val_accuracy,
    ) = load_model()

    print(
        "\nCheckpoint information:"
    )

    print(
        f"  Epoch: {checkpoint_epoch}"
    )

    print(
        f"  Validation loss: "
        f"{checkpoint_val_loss}"
    )

    print(
        f"  Validation accuracy: "
        f"{checkpoint_val_accuracy}"
    )

    # --------------------------------------------------------
    # Load test dataframe
    # --------------------------------------------------------

    test_dataframe = (
        load_split_dataframe(
            "test"
        )
    )

    print(
        "\nTest split:"
    )

    print(
        f"  Images: "
        f"{len(test_dataframe)}"
    )

    print(
        f"  Unique lesions: "
        f"{test_dataframe['lesion_id'].nunique()}"
    )

    # --------------------------------------------------------
    # Create test dataset
    # --------------------------------------------------------

    test_dataset = (
        HAM10000Dataset(
            dataframe=test_dataframe,
            transform=get_test_transforms(),
        )
    )

    print(
        f"  Classes: "
        f"{NUM_CLASSES}"
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    (
        test_loss,
        targets,
        predictions,
        probabilities,
    ) = evaluate(
        model,
        test_dataset,
    )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        targets,
        predictions,
    )

    macro_precision = (
        precision_score(
            targets,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    macro_recall = (
        recall_score(
            targets,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    macro_f1 = (
        f1_score(
            targets,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    weighted_precision = (
        precision_score(
            targets,
            predictions,
            average="weighted",
            zero_division=0,
        )
    )

    weighted_recall = (
        recall_score(
            targets,
            predictions,
            average="weighted",
            zero_division=0,
        )
    )

    weighted_f1 = (
        f1_score(
            targets,
            predictions,
            average="weighted",
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    confusion = confusion_matrix(
        targets,
        predictions,
        labels=list(
            range(NUM_CLASSES)
        ),
    )

    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    per_class = (
        create_per_class_metrics(
            targets,
            predictions,
            confusion,
        )
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    save_predictions(
        test_dataframe,
        targets,
        predictions,
        probabilities,
    )

    # --------------------------------------------------------
    # Save per-class metrics
    # --------------------------------------------------------

    per_class.to_csv(
        PER_CLASS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

    confusion_dataframe = (
        pd.DataFrame(
            confusion,
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        )
    )

    confusion_dataframe.to_csv(
        CONFUSION_MATRIX_CSV
    )

    # --------------------------------------------------------
    # Plot confusion matrix
    # --------------------------------------------------------

    plot_confusion_matrix(
        confusion
    )

    # --------------------------------------------------------
    # Overall evaluation report
    # --------------------------------------------------------

    evaluation = {
        "model": "ResNet-18",

        "split": "test",

        "num_test_images": int(
            len(test_dataframe)
        ),

        "num_test_lesions": int(
            test_dataframe[
                "lesion_id"
            ].nunique()
        ),

        "checkpoint": str(
            MODEL_PATH
        ),

        "checkpoint_epoch": (
            int(checkpoint_epoch)
            if checkpoint_epoch is not None
            else None
        ),

        "checkpoint_validation_loss": (
            float(checkpoint_val_loss)
            if checkpoint_val_loss is not None
            else None
        ),

        "checkpoint_validation_accuracy": (
            float(checkpoint_val_accuracy)
            if checkpoint_val_accuracy is not None
            else None
        ),

        "test_loss": float(
            test_loss
        ),

        "accuracy": float(
            accuracy
        ),

        "macro_precision": float(
            macro_precision
        ),

        "macro_recall_sensitivity": float(
            macro_recall
        ),

        "macro_f1": float(
            macro_f1
        ),

        "weighted_precision": float(
            weighted_precision
        ),

        "weighted_recall": float(
            weighted_recall
        ),

        "weighted_f1": float(
            weighted_f1
        ),
    }

    with open(
        EVALUATION_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 100
    )

    print(
        "FINAL TEST RESULTS"
    )

    print(
        "=" * 100
    )

    print(
        f"\nTest Loss: "
        f"{test_loss:.4f}"
    )

    print(
        f"Accuracy: "
        f"{accuracy:.4f} "
        f"({accuracy * 100:.2f}%)"
    )

    print(
        f"Macro Precision: "
        f"{macro_precision:.4f} "
        f"({macro_precision * 100:.2f}%)"
    )

    print(
        f"Macro Recall / Sensitivity: "
        f"{macro_recall:.4f} "
        f"({macro_recall * 100:.2f}%)"
    )

    print(
        f"Macro F1: "
        f"{macro_f1:.4f} "
        f"({macro_f1 * 100:.2f}%)"
    )

    print(
        f"Weighted Precision: "
        f"{weighted_precision:.4f} "
        f"({weighted_precision * 100:.2f}%)"
    )

    print(
        f"Weighted Recall: "
        f"{weighted_recall:.4f} "
        f"({weighted_recall * 100:.2f}%)"
    )

    print(
        f"Weighted F1: "
        f"{weighted_f1:.4f} "
        f"({weighted_f1 * 100:.2f}%)"
    )

    # --------------------------------------------------------
    # Per-class results
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 100
    )

    print(
        "PER-CLASS TEST METRICS"
    )

    print(
        "=" * 100
    )

    display = per_class.copy()

    for column in [
        "precision",
        "recall_sensitivity",
        "f1_score",
        "specificity",
    ]:

        display[column] = (
            display[column]
            * 100
        ).map(
            lambda value:
            f"{value:.2f}%"
        )

    print(
        "\n"
        + display.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 100
    )

    print(
        "TEST CONFUSION MATRIX"
    )

    print(
        "=" * 100
    )

    print(
        "\nRows = True class"
    )

    print(
        "Columns = Predicted class"
    )

    print(
        "\n"
        + confusion_dataframe.to_string()
    )

    # --------------------------------------------------------
    # Output summary
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 100
    )

    print(
        "PHASE 11 COMPLETE"
    )

    print(
        "=" * 100
    )

    print(
        "\nGenerated files:"
    )

    print(
        f"  {PREDICTIONS_PATH}"
    )

    print(
        f"  {EVALUATION_PATH}"
    )

    print(
        f"  {PER_CLASS_PATH}"
    )

    print(
        f"  {CONFUSION_MATRIX_CSV}"
    )

    print(
        f"  {CONFUSION_MATRIX_PLOT}"
    )

    print(
        "\nThe test set was used only for final evaluation."
    )

    print(
        "No training or tuning was performed."
    )


if __name__ == "__main__":

    main()