"""
HAM10000 PyTorch Dataset

This module:

1. Loads train/validation/test CSV files.
2. Locates the corresponding image.
3. Converts images to RGB.
4. Applies the appropriate preprocessing pipeline.
5. Converts class labels into integer labels.
6. Returns image tensors and labels.

The same class mapping is shared across
training, validation and testing.
"""

from pathlib import Path

from PIL import Image, UnidentifiedImageError

import pandas as pd

import torch
from torch.utils.data import Dataset


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ham10000"
    / "images"
)


# ============================================================
# CLASS CONFIGURATION
# ============================================================

# HAM10000 diagnostic classes.
#
# We use the original dataset labels here.
# The user-facing application will later translate these
# technical labels into understandable descriptions.

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]


CLASS_TO_INDEX = {
    class_name: index
    for index, class_name
    in enumerate(CLASS_NAMES)
}


INDEX_TO_CLASS = {
    index: class_name
    for class_name, index
    in CLASS_TO_INDEX.items()
}


# ============================================================
# DATASET CLASS
# ============================================================

class HAM10000Dataset(Dataset):
    """
    PyTorch Dataset for HAM10000.

    Expected dataframe columns:

        image_id
        dx

    Optional columns such as lesion_id, age, sex,
    localization and dx_type are preserved in the
    dataframe but are not used as model inputs in this
    image-classification pipeline.
    """

    def __init__(
        self,
        dataframe,
        transform=None,
        image_dir=IMAGE_DIR,
    ):

        self.dataframe = (
            dataframe
            .reset_index(drop=True)
            .copy()
        )

        self.transform = transform

        self.image_dir = Path(
            image_dir
        )

        # ----------------------------------------------------
        # Validate required columns
        # ----------------------------------------------------

        required_columns = [
            "image_id",
            "dx",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in self.dataframe.columns
        ]

        if missing_columns:

            raise ValueError(
                "Missing required columns: "
                + ", ".join(
                    missing_columns
                )
            )

        # ----------------------------------------------------
        # Validate labels
        # ----------------------------------------------------

        unknown_labels = sorted(
            set(
                self.dataframe["dx"].astype(str)
            )
            - set(CLASS_TO_INDEX.keys())
        )

        if unknown_labels:

            raise ValueError(
                "Unknown diagnostic labels found: "
                + ", ".join(
                    unknown_labels
                )
            )

    # ========================================================
    # LENGTH
    # ========================================================

    def __len__(self):

        return len(
            self.dataframe
        )

    # ========================================================
    # IMAGE PATH
    # ========================================================

    def _find_image_path(
        self,
        image_id,
    ):
        """
        Locate an image using its image_id.

        HAM10000 images are expected to use .jpg.
        The method also checks common image extensions.
        """

        image_id = str(
            image_id
        )

        possible_extensions = [
            ".jpg",
            ".jpeg",
            ".png",
            ".JPG",
            ".JPEG",
            ".PNG",
        ]

        for extension in possible_extensions:

            image_path = (
                self.image_dir
                / f"{image_id}{extension}"
            )

            if image_path.exists():

                return image_path

        raise FileNotFoundError(
            f"Image not found for image_id: "
            f"{image_id}"
        )

    # ========================================================
    # GET ITEM
    # ========================================================

    def __getitem__(
        self,
        index,
    ):

        row = self.dataframe.iloc[
            index
        ]

        image_id = str(
            row["image_id"]
        )

        label_name = str(
            row["dx"]
        )

        # ----------------------------------------------------
        # Find image
        # ----------------------------------------------------

        image_path = (
            self._find_image_path(
                image_id
            )
        )

        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        try:

            image = Image.open(
                image_path
            )

            # Always convert to RGB so every image
            # has exactly three channels.
            image = image.convert(
                "RGB"
            )

        except (
            UnidentifiedImageError,
            OSError,
        ) as error:

            raise RuntimeError(
                f"Unable to load image "
                f"{image_id}: {error}"
            ) from error

        # ----------------------------------------------------
        # Apply transformation
        # ----------------------------------------------------

        if self.transform is not None:

            image = self.transform(
                image
            )

        # ----------------------------------------------------
        # Convert label to integer
        # ----------------------------------------------------

        label = CLASS_TO_INDEX[
            label_name
        ]

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        # ----------------------------------------------------
        # Return
        # ----------------------------------------------------

        return image, label


# ============================================================
# LOAD SPLIT CSV
# ============================================================

def load_split_dataframe(
    split_name,
):
    """
    Load a split CSV.

    Valid split names:

        train
        validation
        test
    """

    valid_splits = {
        "train",
        "validation",
        "test",
    }

    if split_name not in valid_splits:

        raise ValueError(
            "Invalid split name. "
            "Choose one of: "
            "train, validation, test."
        )

    split_file = (
        PROJECT_ROOT
        / "data"
        / "splits"
        / f"{split_name}.csv"
    )

    if not split_file.exists():

        raise FileNotFoundError(
            f"Split file not found: "
            f"{split_file}"
        )

    return pd.read_csv(
        split_file
    )


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":

    from ml.preprocessing.transforms import (
        get_train_transforms,
        get_validation_transforms,
        get_test_transforms,
    )

    print("=" * 70)
    print("HAM10000 PYTORCH DATASET TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # Load split data
    # --------------------------------------------------------

    train_df = load_split_dataframe(
        "train"
    )

    validation_df = load_split_dataframe(
        "validation"
    )

    test_df = load_split_dataframe(
        "test"
    )

    print(
        f"\nTraining rows: "
        f"{len(train_df):,}"
    )

    print(
        f"Validation rows: "
        f"{len(validation_df):,}"
    )

    print(
        f"Test rows: "
        f"{len(test_df):,}"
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

    test_dataset = HAM10000Dataset(
        dataframe=test_df,
        transform=get_test_transforms(),
    )

    print(
        f"\nTrain dataset length: "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation dataset length: "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Test dataset length: "
        f"{len(test_dataset):,}"
    )

    # --------------------------------------------------------
    # Test one item from each dataset
    # --------------------------------------------------------

    print("\nTesting one image from each split...")

    train_image, train_label = (
        train_dataset[0]
    )

    validation_image, validation_label = (
        validation_dataset[0]
    )

    test_image, test_label = (
        test_dataset[0]
    )

    print("\nTrain sample:")
    print(
        f"  Tensor shape: "
        f"{tuple(train_image.shape)}"
    )

    print(
        f"  Label index: "
        f"{train_label.item()}"
    )

    print(
        f"  Label name: "
        f"{INDEX_TO_CLASS[train_label.item()]}"
    )

    print("\nValidation sample:")
    print(
        f"  Tensor shape: "
        f"{tuple(validation_image.shape)}"
    )

    print(
        f"  Label index: "
        f"{validation_label.item()}"
    )

    print(
        f"  Label name: "
        f"{INDEX_TO_CLASS[validation_label.item()]}"
    )

    print("\nTest sample:")
    print(
        f"  Tensor shape: "
        f"{tuple(test_image.shape)}"
    )

    print(
        f"  Label index: "
        f"{test_label.item()}"
    )

    print(
        f"  Label name: "
        f"{INDEX_TO_CLASS[test_label.item()]}"
    )

    # --------------------------------------------------------
    # Class mapping
    # --------------------------------------------------------

    print("\nClass mapping:")

    for index, class_name in (
        INDEX_TO_CLASS.items()
    ):

        print(
            f"  {index} → {class_name}"
        )

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PYTORCH DATASET TEST COMPLETE")
    print("=" * 70)

    print(
        "\n✓ CSV files loaded"
    )

    print(
        "✓ Images loaded"
    )

    print(
        "✓ Images converted to RGB"
    )

    print(
        "✓ Transformations applied"
    )

    print(
        "✓ Images converted to 224 × 224 tensors"
    )

    print(
        "✓ Labels converted to integer indices"
    )

    print(
        "\nThe preprocessing pipeline is ready."
    )

    print("=" * 70)