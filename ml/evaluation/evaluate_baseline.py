"""
Baseline CNN Evaluation

This script evaluates the saved baseline CNN on the
VALIDATION dataset.

The TEST dataset is deliberately NOT used here.

Metrics:
    - Accuracy
    - Precision
    - Recall
    - F1-score
    - Sensitivity
    - Specificity

Also generates:
    - Confusion matrix
    - Per-class metrics CSV
    - Validation predictions CSV
    - Evaluation JSON report

Run from project root:

    python -m ml.evaluation.evaluate_baseline
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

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
    INDEX_TO_CLASS,
)

from ml.preprocessing.transforms import (
    get_validation_transforms,
)

from ml.models.baseline_cnn import (
    BaselineCNN,
)


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 32

NUM_CLASSES = 7

NUM_WORKERS = 0

MODEL_FILENAME = (
    "baseline_cnn_best.pth"
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / MODEL_FILENAME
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


REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PLOT_DIR.mkdir(
    parents=True,
    exist_ok=True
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
# LOAD MODEL
# ============================================================

def load_model(
    device
):

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found:\n"
            f"{MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
    )

    model = BaselineCNN(
        num_classes=NUM_CLASSES
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model = model.to(
        device
    )

    model.eval()

    return model, checkpoint


# ============================================================
# CALCULATE SPECIFICITY
# ============================================================

def calculate_specificity(
    confusion
):
    """
    Calculate one-vs-rest specificity for each class.

    Specificity = TN / (TN + FP)
    """

    specificities = []

    total = confusion.sum()

    for class_index in range(
        len(confusion)
    ):

        true_positive = (
            confusion[
                class_index,
                class_index
            ]
        )

        false_positive = (
            confusion[
                :,
                class_index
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

    return np.array(
        specificities
    )


# ============================================================
# CREATE CONFUSION MATRIX PLOT
# ============================================================

def plot_confusion_matrix(
    confusion,
    class_names,
):

    plt.figure(
        figsize=(10, 8)
    )

    plt.imshow(
        confusion,
        interpolation="nearest"
    )

    plt.title(
        "Baseline CNN - Validation Confusion Matrix"
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "True Class"
    )

    plt.xticks(
        range(len(class_names)),
        class_names,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        range(len(class_names)),
        class_names,
    )

    # --------------------------------------------------------
    # Write counts inside cells
    # --------------------------------------------------------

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

    plt.colorbar()

    plt.tight_layout()

    output_path = (
        PLOT_DIR
        / "baseline_validation_confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("BASELINE CNN VALIDATION EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print(
        f"\nDevice: {device}"
    )

    # --------------------------------------------------------
    # Load validation dataframe
    # --------------------------------------------------------

    print(
        "\nLoading validation metadata..."
    )

    validation_df = load_split_dataframe(
        "validation"
    )

    print(
        f"Validation images: "
        f"{len(validation_df):,}"
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    validation_dataset = HAM10000Dataset(
        dataframe=validation_df,
        transform=get_validation_transforms(),
    )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print(
        "\nLoading saved baseline model..."
    )

    model, checkpoint = load_model(
        device
    )

    print(
        f"Checkpoint epoch: "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    print(
        f"Checkpoint validation loss: "
        f"{checkpoint.get('validation_loss', 'unknown')}"
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print(
        "\nGenerating validation predictions..."
    )

    all_predictions = []

    all_labels = []

    all_probabilities = []

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(
                device
            )

            outputs = model(
                images
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu()
                .numpy()
                .tolist()
            )

            all_labels.extend(
                labels.numpy()
                .tolist()
            )

            all_probabilities.extend(
                probabilities.cpu()
                .numpy()
                .tolist()
            )

    y_true = np.array(
        all_labels
    )

    y_pred = np.array(
        all_predictions
    )

    probabilities = np.array(
        all_probabilities
    )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    weighted_precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    weighted_recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    confusion = confusion_matrix(
        y_true,
        y_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
    )

    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    per_class_precision = precision_score(
        y_true,
        y_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
        average=None,
        zero_division=0,
    )

    per_class_recall = recall_score(
        y_true,
        y_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
        average=None,
        zero_division=0,
    )

    per_class_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
        average=None,
        zero_division=0,
    )

    per_class_specificity = (
        calculate_specificity(
            confusion
        )
    )

    # --------------------------------------------------------
    # Per-class support
    # --------------------------------------------------------

    support = np.bincount(
        y_true,
        minlength=NUM_CLASSES
    )

    per_class_metrics = pd.DataFrame({

        "class": [
            INDEX_TO_CLASS[index]
            for index in range(
                NUM_CLASSES
            )
        ],

        "precision":
            per_class_precision,

        "recall_sensitivity":
            per_class_recall,

        "f1_score":
            per_class_f1,

        "specificity":
            per_class_specificity,

        "support":
            support,
    })

    # --------------------------------------------------------
    # Print overall metrics
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("OVERALL VALIDATION METRICS")
    print("=" * 70)

    print(
        f"\nAccuracy: "
        f"{accuracy:.4f}"
    )

    print(
        f"Macro Precision: "
        f"{macro_precision:.4f}"
    )

    print(
        f"Macro Recall / Sensitivity: "
        f"{macro_recall:.4f}"
    )

    print(
        f"Macro F1: "
        f"{macro_f1:.4f}"
    )

    print(
        f"\nWeighted Precision: "
        f"{weighted_precision:.4f}"
    )

    print(
        f"Weighted Recall: "
        f"{weighted_recall:.4f}"
    )

    print(
        f"Weighted F1: "
        f"{weighted_f1:.4f}"
    )

    # --------------------------------------------------------
    # Print per-class metrics
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PER-CLASS VALIDATION METRICS")
    print("=" * 70)

    display_metrics = (
        per_class_metrics.copy()
    )

    numeric_columns = [
        "precision",
        "recall_sensitivity",
        "f1_score",
        "specificity",
    ]

    for column in numeric_columns:

        display_metrics[
            column
        ] = display_metrics[
            column
        ].round(4)

    print(
        display_metrics.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)

    confusion_df = pd.DataFrame(
        confusion,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    print(
        confusion_df
        .to_string()
    )

    # --------------------------------------------------------
    # Save per-class metrics
    # --------------------------------------------------------

    per_class_path = (
        REPORT_DIR
        / "baseline_validation_per_class_metrics.csv"
    )

    per_class_metrics.to_csv(
        per_class_path,
        index=False,
    )

    # --------------------------------------------------------
    # Save confusion matrix CSV
    # --------------------------------------------------------

    confusion_path = (
        REPORT_DIR
        / "baseline_validation_confusion_matrix.csv"
    )

    confusion_df.to_csv(
        confusion_path
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    predictions_df = validation_df.copy()

    predictions_df[
        "true_class"
    ] = [
        INDEX_TO_CLASS[index]
        for index in y_true
    ]

    predictions_df[
        "predicted_class"
    ] = [
        INDEX_TO_CLASS[index]
        for index in y_pred
    ]

    predictions_df[
        "prediction_correct"
    ] = (
        y_true == y_pred
    )

    predictions_df[
        "prediction_confidence"
    ] = probabilities.max(
        axis=1
    )

    predictions_path = (
        REPORT_DIR
        / "baseline_validation_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------------
    # Plot confusion matrix
    # --------------------------------------------------------

    confusion_plot_path = (
        plot_confusion_matrix(
            confusion,
            CLASS_NAMES,
        )
    )

    # --------------------------------------------------------
    # Save JSON report
    # --------------------------------------------------------

    evaluation_report = {

        "dataset": "HAM10000",

        "split": "validation",

        "test_set_used": False,

        "model": "baseline_cnn",

        "checkpoint_epoch": int(
            checkpoint.get(
                "epoch",
                0
            )
        ),

        "accuracy": float(
            accuracy
        ),

        "macro_precision": float(
            macro_precision
        ),

        "macro_recall": float(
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

        "per_class": {},

    }

    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        evaluation_report[
            "per_class"
        ][class_name] = {

            "precision": float(
                per_class_precision[
                    index
                ]
            ),

            "recall_sensitivity": float(
                per_class_recall[
                    index
                ]
            ),

            "f1_score": float(
                per_class_f1[
                    index
                ]
            ),

            "specificity": float(
                per_class_specificity[
                    index
                ]
            ),

            "support": int(
                support[index]
            ),
        }

    evaluation_json_path = (
        REPORT_DIR
        / "baseline_validation_evaluation.json"
    )

    with open(
        evaluation_json_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            evaluation_report,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("BASELINE VALIDATION EVALUATION COMPLETE")
    print("=" * 70)

    print(
        "\nSaved files:"
    )

    print(
        f"\nPer-class metrics:\n"
        f"{per_class_path}"
    )

    print(
        f"\nConfusion matrix:\n"
        f"{confusion_path}"
    )

    print(
        f"\nPredictions:\n"
        f"{predictions_path}"
    )

    print(
        f"\nEvaluation report:\n"
        f"{evaluation_json_path}"
    )

    print(
        f"\nConfusion matrix plot:\n"
        f"{confusion_plot_path}"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "The test set was NOT used."
    )

    print(
        "These are validation results only."
    )

    print("\n" + "=" * 70)


if __name__ == "__main__":

    main()