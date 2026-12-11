"""
Evaluate the ResNet-18 transfer-learning model
on the HAM10000 validation set.

Important:
- Uses the leakage-safe validation split.
- Does NOT use the test set.
- Evaluates the best ResNet-18 checkpoint.
- Reports overall and per-class metrics.
- Generates predictions and a confusion matrix.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from ml.datasets.ham10000_dataset import (
    HAM10000Dataset,
    load_split_dataframe,
)

from ml.models.resnet18_transfer import (
    ResNet18Transfer,
)

from ml.preprocessing.transforms import (
    get_validation_transforms,
)


# ============================================================
# CONFIGURATION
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

PREDICTIONS_PATH = (
    REPORT_DIR
    / "resnet18_validation_predictions.csv"
)

METRICS_PATH = (
    REPORT_DIR
    / "resnet18_validation_evaluation.json"
)

PER_CLASS_PATH = (
    REPORT_DIR
    / "resnet18_validation_per_class_metrics.csv"
)

CONFUSION_MATRIX_PATH = (
    REPORT_DIR
    / "resnet18_validation_confusion_matrix.csv"
)

CONFUSION_MATRIX_PLOT = (
    PLOT_DIR
    / "resnet18_validation_confusion_matrix.png"
)

NUM_CLASSES = 7

BATCH_SIZE = 32

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# LOAD VALIDATION DATASET
# ============================================================

def load_validation_dataset():

    print("=" * 70)
    print(
        "LOADING VALIDATION DATASET"
    )
    print("=" * 70)

    validation_df = load_split_dataframe(
        "validation"
    )

    print(
        f"Validation samples: "
        f"{len(validation_df)}"
    )

    print(
        f"Classes: {CLASS_NAMES}"
    )

    dataset = HAM10000Dataset(
        dataframe=validation_df,
        transform=get_validation_transforms(),
    )

    print(
        f"Validation dataset length: "
        f"{len(dataset)}"
    )

    return dataset


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("\n" + "=" * 70)
    print(
        "LOADING RESNET-18 MODEL"
    )
    print("=" * 70)

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found:\n"
            f"{MODEL_PATH}"
        )

    model = ResNet18Transfer(
        num_classes=NUM_CLASSES
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        if "epoch" in checkpoint:

            print(
                f"Checkpoint epoch: "
                f"{checkpoint['epoch']}"
            )

        if "validation_loss" in checkpoint:

            print(
                f"Checkpoint validation loss: "
                f"{checkpoint['validation_loss']:.4f}"
            )

        if "validation_accuracy" in checkpoint:

            print(
                f"Checkpoint validation accuracy: "
                f"{checkpoint['validation_accuracy']:.4f}"
            )

        if "validation_macro_f1" in checkpoint:

            print(
                f"Checkpoint validation macro F1: "
                f"{checkpoint['validation_macro_f1']:.4f}"
            )

    else:

        model.load_state_dict(
            checkpoint
        )

    model = model.to(
        DEVICE
    )

    model.eval()

    print(
        "\nModel loaded from:"
    )

    print(
        MODEL_PATH
    )

    print(
        f"Device: {DEVICE}"
    )

    return model


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model,
    dataset,
):

    print("\n" + "=" * 70)
    print(
        "EVALUATING RESNET-18"
    )
    print("=" * 70)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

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

    y_true = np.array(
        all_labels
    )

    y_pred = np.array(
        all_predictions
    )

    return (
        y_true,
        y_pred,
    )


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
):

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    (
        precision,
        recall,
        f1,
        support,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
        zero_division=0,
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(
            range(NUM_CLASSES)
        ),
    )

    # --------------------------------------------------------
    # Specificity
    # --------------------------------------------------------

    specificities = []

    total_samples = cm.sum()

    for class_index in range(
        NUM_CLASSES
    ):

        true_positive = (
            cm[
                class_index,
                class_index,
            ]
        )

        false_negative = (
            cm[
                class_index,
                :
            ].sum()
            - true_positive
        )

        false_positive = (
            cm[
                :,
                class_index,
            ].sum()
            - true_positive
        )

        true_negative = (
            total_samples
            - true_positive
            - false_negative
            - false_positive
        )

        if (
            true_negative
            + false_positive
            == 0
        ):

            specificity = 0.0

        else:

            specificity = (
                true_negative
                / (
                    true_negative
                    + false_positive
                )
            )

        specificities.append(
            specificity
        )

    # --------------------------------------------------------
    # Per-class dataframe
    # --------------------------------------------------------

    per_class_df = pd.DataFrame(
        {
            "class": CLASS_NAMES,
            "precision": precision,
            "recall_sensitivity": recall,
            "f1_score": f1,
            "specificity": specificities,
            "support": support,
        }
    )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    metrics = {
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

    return (
        metrics,
        per_class_df,
        cm,
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    dataset,
    y_true,
    y_pred,
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions = pd.DataFrame(
        {
            "image_id":
                dataset.dataframe[
                    "image_id"
                ].values,

            "true_label_index":
                y_true,

            "true_label":
                [
                    CLASS_NAMES[index]
                    for index in y_true
                ],

            "predicted_label_index":
                y_pred,

            "predicted_label":
                [
                    CLASS_NAMES[index]
                    for index in y_pred
                ],
        }
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    print(
        "\nPredictions saved:"
    )

    print(
        PREDICTIONS_PATH
    )


# ============================================================
# SAVE METRICS
# ============================================================

def save_metrics(
    metrics,
    per_class_df,
    cm,
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
        )

    per_class_df.to_csv(
        PER_CLASS_PATH,
        index=False,
    )

    confusion_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    confusion_df.to_csv(
        CONFUSION_MATRIX_PATH
    )

    print(
        "\nReports saved:"
    )

    print(
        METRICS_PATH
    )

    print(
        PER_CLASS_PATH
    )

    print(
        CONFUSION_MATRIX_PATH
    )


# ============================================================
# PLOT CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    cm
):

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.figure(
        figsize=(9, 7)
    )

    plt.imshow(
        cm,
        interpolation="nearest",
    )

    plt.title(
        "ResNet-18 - Validation Confusion Matrix"
    )

    plt.colorbar()

    tick_marks = np.arange(
        len(CLASS_NAMES)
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

    threshold = (
        cm.max() / 2.0
    )

    for i in range(
        cm.shape[0]
    ):

        for j in range(
            cm.shape[1]
        ):

            plt.text(
                j,
                i,
                str(
                    cm[i, j]
                ),
                horizontalalignment="center",
                verticalalignment="center",
                color=(
                    "white"
                    if cm[i, j]
                    > threshold
                    else "black"
                ),
                fontsize=10,
            )

    plt.ylabel(
        "True Label"
    )

    plt.xlabel(
        "Predicted Label"
    )

    plt.tight_layout()

    plt.savefig(
        CONFUSION_MATRIX_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "\nConfusion matrix plot saved:"
    )

    print(
        CONFUSION_MATRIX_PLOT
    )


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(
    metrics,
    per_class_df,
):

    print("\n" + "=" * 70)

    print(
        "RESNET-18 VALIDATION RESULTS"
    )

    print("=" * 70)

    print(
        f"\nAccuracy: "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Macro Precision: "
        f"{metrics['macro_precision']:.4f}"
    )

    print(
        f"Macro Recall/Sensitivity: "
        f"{metrics['macro_recall_sensitivity']:.4f}"
    )

    print(
        f"Macro F1: "
        f"{metrics['macro_f1']:.4f}"
    )

    print(
        f"Weighted Precision: "
        f"{metrics['weighted_precision']:.4f}"
    )

    print(
        f"Weighted Recall: "
        f"{metrics['weighted_recall']:.4f}"
    )

    print(
        f"Weighted F1: "
        f"{metrics['weighted_f1']:.4f}"
    )

    print(
        "\n" + "-" * 70
    )

    print(
        "PER-CLASS METRICS"
    )

    print(
        "-" * 70
    )

    display_df = (
        per_class_df.copy()
    )

    display_df[
        "precision"
    ] = display_df[
        "precision"
    ].map(
        lambda x: f"{x:.4f}"
    )

    display_df[
        "recall_sensitivity"
    ] = display_df[
        "recall_sensitivity"
    ].map(
        lambda x: f"{x:.4f}"
    )

    display_df[
        "f1_score"
    ] = display_df[
        "f1_score"
    ].map(
        lambda x: f"{x:.4f}"
    )

    display_df[
        "specificity"
    ] = display_df[
        "specificity"
    ].map(
        lambda x: f"{x:.4f}"
    )

    print(
        display_df.to_string(
            index=False
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n" + "=" * 70
    )

    print(
        "RESNET-18 VALIDATION EVALUATION"
    )

    print(
        "=" * 70
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "- Validation set only"
    )

    print(
        "- Test set is NOT used"
    )

    print(
        "- Using saved best ResNet-18 checkpoint"
    )

    # --------------------------------------------------------
    # Load validation dataset
    # --------------------------------------------------------

    dataset = (
        load_validation_dataset()
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    (
        y_true,
        y_pred,
    ) = evaluate(
        model,
        dataset,
    )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    (
        metrics,
        per_class_df,
        cm,
    ) = calculate_metrics(
        y_true,
        y_pred,
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    save_predictions(
        dataset,
        y_true,
        y_pred,
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    save_metrics(
        metrics,
        per_class_df,
        cm,
    )

    # --------------------------------------------------------
    # Plot confusion matrix
    # --------------------------------------------------------

    plot_confusion_matrix(
        cm
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print_results(
        metrics,
        per_class_df,
    )

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "RESNET-18 EVALUATION COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        "\nGenerated artifacts:"
    )

    print(
        f"  Predictions: "
        f"{PREDICTIONS_PATH}"
    )

    print(
        f"  Overall metrics: "
        f"{METRICS_PATH}"
    )

    print(
        f"  Per-class metrics: "
        f"{PER_CLASS_PATH}"
    )

    print(
        f"  Confusion matrix: "
        f"{CONFUSION_MATRIX_PATH}"
    )

    print(
        f"  Confusion plot: "
        f"{CONFUSION_MATRIX_PLOT}"
    )

    print(
        "\nTest set was NOT used."
    )


if __name__ == "__main__":

    main()