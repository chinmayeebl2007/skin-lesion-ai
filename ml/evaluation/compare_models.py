"""
Phase 10: Controlled Model Comparison

Compares validation results for:

1. Baseline CNN
2. Class-Weighted CNN
3. ResNet-18 Transfer Learning

Important:
- Uses existing validation evaluation reports.
- Does NOT retrain any model.
- Does NOT use the test set.
- Compares overall and per-class metrics.
- Generates comparison CSV files and plots.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "artifacts" / "reports"
PLOT_DIR = PROJECT_ROOT / "artifacts" / "plots"


# ============================================================
# INPUT FILES
# ============================================================

BASELINE_JSON = (
    REPORT_DIR / "baseline_validation_evaluation.json"
)

CLASS_WEIGHTED_JSON = (
    REPORT_DIR / "class_weighted_validation_evaluation.json"
)

RESNET_JSON = (
    REPORT_DIR / "resnet18_validation_evaluation.json"
)

BASELINE_PER_CLASS = (
    REPORT_DIR / "baseline_validation_per_class_metrics.csv"
)

CLASS_WEIGHTED_PER_CLASS = (
    REPORT_DIR / "class_weighted_validation_per_class_metrics.csv"
)

RESNET_PER_CLASS = (
    REPORT_DIR / "resnet18_validation_per_class_metrics.csv"
)


# ============================================================
# OUTPUT FILES
# ============================================================

OVERALL_COMPARISON_PATH = (
    REPORT_DIR / "model_comparison_overall.csv"
)

PER_CLASS_COMPARISON_PATH = (
    REPORT_DIR / "model_comparison_per_class.csv"
)

OVERALL_PLOT_PATH = (
    PLOT_DIR / "model_comparison_overall_metrics.png"
)

MACRO_F1_PLOT_PATH = (
    PLOT_DIR / "model_comparison_macro_f1.png"
)

RECALL_PLOT_PATH = (
    PLOT_DIR / "model_comparison_macro_recall.png"
)


# ============================================================
# MODEL NAMES
# ============================================================

MODEL_NAMES = [
    "Baseline CNN",
    "Class-Weighted CNN",
    "ResNet-18",
]


# ============================================================
# LOAD JSON
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found:\n{path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# ============================================================
# LOAD CSV
# ============================================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found:\n{path}"
        )

    return pd.read_csv(path)


# ============================================================
# GET METRIC SAFELY
# ============================================================

def get_metric(metrics, possible_keys, metric_name):

    for key in possible_keys:

        if key in metrics:
            return metrics[key]

    available_keys = ", ".join(
        metrics.keys()
    )

    raise KeyError(
        f"\nCould not find metric '{metric_name}'.\n"
        f"Tried keys: {possible_keys}\n"
        f"Available keys: {available_keys}"
    )


# ============================================================
# CREATE OVERALL COMPARISON
# ============================================================

def create_overall_comparison():

    baseline = load_json(
        BASELINE_JSON
    )

    class_weighted = load_json(
        CLASS_WEIGHTED_JSON
    )

    resnet = load_json(
        RESNET_JSON
    )

    model_reports = [
        (
            "Baseline CNN",
            baseline,
        ),
        (
            "Class-Weighted CNN",
            class_weighted,
        ),
        (
            "ResNet-18",
            resnet,
        ),
    ]

    rows = []

    for model_name, metrics in model_reports:

        accuracy = get_metric(
            metrics,
            [
                "accuracy",
            ],
            "accuracy",
        )

        macro_precision = get_metric(
            metrics,
            [
                "macro_precision",
            ],
            "macro_precision",
        )

        macro_recall = get_metric(
            metrics,
            [
                "macro_recall_sensitivity",
                "macro_recall",
                "macro_recall_score",
            ],
            "macro recall",
        )

        macro_f1 = get_metric(
            metrics,
            [
                "macro_f1",
                "macro_f1_score",
            ],
            "macro F1",
        )

        weighted_precision = get_metric(
            metrics,
            [
                "weighted_precision",
            ],
            "weighted precision",
        )

        weighted_recall = get_metric(
            metrics,
            [
                "weighted_recall",
            ],
            "weighted recall",
        )

        weighted_f1 = get_metric(
            metrics,
            [
                "weighted_f1",
                "weighted_f1_score",
            ],
            "weighted F1",
        )

        rows.append(
            {
                "model": model_name,
                "accuracy": accuracy,
                "macro_precision": macro_precision,
                "macro_recall_sensitivity": macro_recall,
                "macro_f1": macro_f1,
                "weighted_precision": weighted_precision,
                "weighted_recall": weighted_recall,
                "weighted_f1": weighted_f1,
            }
        )

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OVERALL_COMPARISON_PATH,
        index=False,
    )

    return comparison


# ============================================================
# GET COLUMN SAFELY
# ============================================================

def get_column(
    dataframe,
    possible_columns,
    column_name,
):

    for column in possible_columns:

        if column in dataframe.columns:
            return column

    available_columns = ", ".join(
        dataframe.columns
    )

    raise KeyError(
        f"\nCould not find column '{column_name}'.\n"
        f"Tried columns: {possible_columns}\n"
        f"Available columns: {available_columns}"
    )


# ============================================================
# CREATE PER-CLASS COMPARISON
# ============================================================

def create_per_class_comparison():

    baseline = load_csv(
        BASELINE_PER_CLASS
    )

    class_weighted = load_csv(
        CLASS_WEIGHTED_PER_CLASS
    )

    resnet = load_csv(
        RESNET_PER_CLASS
    )

    # --------------------------------------------------------
    # Identify actual column names
    # --------------------------------------------------------

    baseline_class_col = get_column(
        baseline,
        ["class", "class_name", "dx"],
        "class",
    )

    weighted_class_col = get_column(
        class_weighted,
        ["class", "class_name", "dx"],
        "class",
    )

    resnet_class_col = get_column(
        resnet,
        ["class", "class_name", "dx"],
        "class",
    )

    baseline_precision_col = get_column(
        baseline,
        ["precision"],
        "precision",
    )

    weighted_precision_col = get_column(
        class_weighted,
        ["precision"],
        "precision",
    )

    resnet_precision_col = get_column(
        resnet,
        ["precision"],
        "precision",
    )

    baseline_recall_col = get_column(
        baseline,
        [
            "recall_sensitivity",
            "recall",
            "sensitivity",
        ],
        "recall",
    )

    weighted_recall_col = get_column(
        class_weighted,
        [
            "recall_sensitivity",
            "recall",
            "sensitivity",
        ],
        "recall",
    )

    resnet_recall_col = get_column(
        resnet,
        [
            "recall_sensitivity",
            "recall",
            "sensitivity",
        ],
        "recall",
    )

    baseline_f1_col = get_column(
        baseline,
        [
            "f1_score",
            "f1",
        ],
        "F1",
    )

    weighted_f1_col = get_column(
        class_weighted,
        [
            "f1_score",
            "f1",
        ],
        "F1",
    )

    resnet_f1_col = get_column(
        resnet,
        [
            "f1_score",
            "f1",
        ],
        "F1",
    )

    baseline_specificity_col = get_column(
        baseline,
        ["specificity"],
        "specificity",
    )

    weighted_specificity_col = get_column(
        class_weighted,
        ["specificity"],
        "specificity",
    )

    resnet_specificity_col = get_column(
        resnet,
        ["specificity"],
        "specificity",
    )

    support_col = get_column(
        resnet,
        ["support"],
        "support",
    )

    # --------------------------------------------------------
    # Class names
    # --------------------------------------------------------

    class_names = baseline[
        baseline_class_col
    ].tolist()

    rows = []

    for class_name in class_names:

        baseline_row = baseline[
            baseline[baseline_class_col]
            == class_name
        ].iloc[0]

        weighted_row = class_weighted[
            class_weighted[weighted_class_col]
            == class_name
        ].iloc[0]

        resnet_row = resnet[
            resnet[resnet_class_col]
            == class_name
        ].iloc[0]

        rows.append(
            {
                "class": class_name,

                "baseline_precision":
                    baseline_row[
                        baseline_precision_col
                    ],

                "baseline_recall":
                    baseline_row[
                        baseline_recall_col
                    ],

                "baseline_f1":
                    baseline_row[
                        baseline_f1_col
                    ],

                "baseline_specificity":
                    baseline_row[
                        baseline_specificity_col
                    ],

                "class_weighted_precision":
                    weighted_row[
                        weighted_precision_col
                    ],

                "class_weighted_recall":
                    weighted_row[
                        weighted_recall_col
                    ],

                "class_weighted_f1":
                    weighted_row[
                        weighted_f1_col
                    ],

                "class_weighted_specificity":
                    weighted_row[
                        weighted_specificity_col
                    ],

                "resnet18_precision":
                    resnet_row[
                        resnet_precision_col
                    ],

                "resnet18_recall":
                    resnet_row[
                        resnet_recall_col
                    ],

                "resnet18_f1":
                    resnet_row[
                        resnet_f1_col
                    ],

                "resnet18_specificity":
                    resnet_row[
                        resnet_specificity_col
                    ],

                "support":
                    resnet_row[
                        support_col
                    ],
            }
        )

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        PER_CLASS_COMPARISON_PATH,
        index=False,
    )

    return comparison


# ============================================================
# PLOT OVERALL METRICS
# ============================================================

def plot_overall_metrics(
    comparison
):

    metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall_sensitivity",
        "macro_f1",
    ]

    labels = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
    ]

    x = range(
        len(MODEL_NAMES)
    )

    width = 0.18

    plt.figure(
        figsize=(12, 7)
    )

    for index, (
        metric,
        label,
    ) in enumerate(
        zip(
            metrics,
            labels,
        )
    ):

        values = (
            comparison[metric].values
            * 100
        )

        positions = [
            position
            + (
                index - 1.5
            ) * width
            for position in x
        ]

        plt.bar(
            positions,
            values,
            width=width,
            label=label,
        )

    plt.xticks(
        list(x),
        MODEL_NAMES,
    )

    plt.ylabel(
        "Percentage"
    )

    plt.title(
        "Validation Performance Comparison"
    )

    plt.ylim(
        0,
        100,
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    plt.tight_layout()

    plt.savefig(
        OVERALL_PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# PLOT MACRO F1
# ============================================================

def plot_macro_f1(
    comparison
):

    values = (
        comparison[
            "macro_f1"
        ].values
        * 100
    )

    plt.figure(
        figsize=(9, 6)
    )

    bars = plt.bar(
        MODEL_NAMES,
        values,
    )

    plt.ylabel(
        "Macro F1 (%)"
    )

    plt.title(
        "Validation Macro F1 Comparison"
    )

    plt.ylim(
        0,
        100,
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    for bar, value in zip(
        bars,
        values,
    ):

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    plt.savefig(
        MACRO_F1_PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# PLOT MACRO RECALL
# ============================================================

def plot_macro_recall(
    comparison
):

    values = (
        comparison[
            "macro_recall_sensitivity"
        ].values
        * 100
    )

    plt.figure(
        figsize=(9, 6)
    )

    bars = plt.bar(
        MODEL_NAMES,
        values,
    )

    plt.ylabel(
        "Macro Recall / Sensitivity (%)"
    )

    plt.title(
        "Validation Macro Recall Comparison"
    )

    plt.ylim(
        0,
        100,
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    for bar, value in zip(
        bars,
        values,
    ):

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    plt.savefig(
        RECALL_PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# PRINT OVERALL RESULTS
# ============================================================

def print_overall_results(
    comparison
):

    print(
        "\n" + "=" * 100
    )

    print(
        "OVERALL VALIDATION COMPARISON"
    )

    print(
        "=" * 100
    )

    display_df = comparison.copy()

    metric_columns = [
        "accuracy",
        "macro_precision",
        "macro_recall_sensitivity",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]

    for column in metric_columns:

        display_df[column] = (
            display_df[column]
            * 100
        ).map(
            lambda value:
            f"{value:.2f}%"
        )

    print(
        "\n"
        + display_df.to_string(
            index=False
        )
    )


# ============================================================
# PRINT PER-CLASS RESULTS
# ============================================================

def print_per_class_results(
    comparison
):

    print(
        "\n" + "=" * 100
    )

    print(
        "PER-CLASS RECALL / SENSITIVITY"
    )

    print(
        "=" * 100
    )

    display_df = comparison[
        [
            "class",
            "baseline_recall",
            "class_weighted_recall",
            "resnet18_recall",
            "support",
        ]
    ].copy()

    for column in [
        "baseline_recall",
        "class_weighted_recall",
        "resnet18_recall",
    ]:

        display_df[column] = (
            display_df[column]
            * 100
        ).map(
            lambda value:
            f"{value:.2f}%"
        )

    print(
        "\n"
        + display_df.to_string(
            index=False
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n" + "=" * 100
    )

    print(
        "PHASE 10 - CONTROLLED MODEL COMPARISON"
    )

    print(
        "=" * 100
    )

    print(
        "\nUsing existing validation reports."
    )

    print(
        "No model will be retrained."
    )

    print(
        "Test set is NOT used."
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Overall comparison
    # --------------------------------------------------------

    overall_comparison = (
        create_overall_comparison()
    )

    # --------------------------------------------------------
    # Per-class comparison
    # --------------------------------------------------------

    per_class_comparison = (
        create_per_class_comparison()
    )

    # --------------------------------------------------------
    # Generate plots
    # --------------------------------------------------------

    plot_overall_metrics(
        overall_comparison
    )

    plot_macro_f1(
        overall_comparison
    )

    plot_macro_recall(
        overall_comparison
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print_overall_results(
        overall_comparison
    )

    print_per_class_results(
        per_class_comparison
    )

    # --------------------------------------------------------
    # Artifact summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 100
    )

    print(
        "MODEL COMPARISON COMPLETE"
    )

    print(
        "=" * 100
    )

    print(
        "\nGenerated reports:"
    )

    print(
        f"  {OVERALL_COMPARISON_PATH}"
    )

    print(
        f"  {PER_CLASS_COMPARISON_PATH}"
    )

    print(
        "\nGenerated plots:"
    )

    print(
        f"  {OVERALL_PLOT_PATH}"
    )

    print(
        f"  {MACRO_F1_PLOT_PATH}"
    )

    print(
        f"  {RECALL_PLOT_PATH}"
    )

    print(
        "\nTest set was NOT used." 
    )


if __name__ == "__main__":
    main()