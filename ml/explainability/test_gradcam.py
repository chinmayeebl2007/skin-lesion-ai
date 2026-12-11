"""
Test Grad-CAM on a HAM10000 image.

This script:
- Loads the final ResNet-18 checkpoint.
- Selects one image from the test split.
- Generates a prediction.
- Generates a Grad-CAM heatmap.
- Saves the original image, heatmap, and overlay.

No training is performed.
"""

from pathlib import Path

from ml.datasets.ham10000_dataset import (
    load_split_dataframe,
)

from ml.explainability.gradcam import (
    predict_image,
)


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "explainability"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n"
        + "=" * 80
    )

    print(
        "GRAD-CAM TEST"
    )

    print(
        "=" * 80
    )

    # --------------------------------------------------------
    # Load test split
    # --------------------------------------------------------

    test_dataframe = (
        load_split_dataframe(
            "test"
        )
    )

    # --------------------------------------------------------
    # Select first test image
    #
    # This is only for testing the explainability pipeline.
    # --------------------------------------------------------

    row = test_dataframe.iloc[0]

    image_id = row[
        "image_id"
    ]

    true_class = row[
        "dx"
    ]

    image_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "ham10000"
        / "images"
        / f"{image_id}.jpg"
    )

    print(
        f"\nImage ID: {image_id}"
    )

    print(
        f"True class: {true_class}"
    )

    print(
        f"Image path: {image_path}"
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found:\n"
            f"{image_path}"
        )

    # --------------------------------------------------------
    # Generate Grad-CAM
    # --------------------------------------------------------

    result = predict_image(
        image_path,
        OUTPUT_DIR,
    )

    # --------------------------------------------------------
    # Print result
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 80
    )

    print(
        "GRAD-CAM RESULT"
    )

    print(
        "=" * 80
    )

    print(
        f"\nTrue class:"
        f" {true_class}"
    )

    print(
        f"Predicted class:"
        f" {result['predicted_class']}"
    )

    print(
        f"Confidence:"
        f" {result['confidence'] * 100:.2f}%"
    )

    print(
        "\nClass probabilities:"
    )

    for (
        class_name,
        probability,
    ) in result[
        "probabilities"
    ].items():

        print(
            f"  {class_name}: "
            f"{probability * 100:.2f}%"
        )

    # --------------------------------------------------------
    # Output files
    # --------------------------------------------------------

    print(
        "\nGenerated files:"
    )

    print(
        f"  Original:"
        f" {result['original_path']}"
    )

    print(
        f"  Heatmap:"
        f" {result['heatmap_path']}"
    )

    print(
        f"  Grad-CAM:"
        f" {result['gradcam_path']}"
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "GRAD-CAM TEST COMPLETE"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":

    main()