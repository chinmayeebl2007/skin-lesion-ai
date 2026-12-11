"""
HAM10000 Leakage-Safe Train / Validation / Test Split

This script creates approximately:

    70% Training
    15% Validation
    15% Testing

The split is performed at the LESION level rather than the
individual image level.

This prevents images belonging to the same lesion from being
distributed across different datasets.

Run from the project root:

    python ml/datasets/create_splits.py
"""

from pathlib import Path
import json
import sys

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ham10000"
)

METADATA_FILE = (
    DATASET_DIR
    / "HAM10000_metadata.csv"
)

SPLIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "splits"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "reports"
)


# ============================================================
# 2. CREATE OUTPUT DIRECTORIES
# ============================================================

SPLIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. HEADER
# ============================================================

print("=" * 70)
print("HAM10000 LEAKAGE-SAFE DATASET SPLITTING")
print("=" * 70)


# ============================================================
# 4. VALIDATE METADATA FILE
# ============================================================

if not METADATA_FILE.exists():

    print("\nERROR: Metadata file was not found.")

    print(
        f"\nExpected location:\n"
        f"{METADATA_FILE}"
    )

    sys.exit(1)


# ============================================================
# 5. LOAD METADATA
# ============================================================

print("\nLoading metadata...")

try:

    metadata = pd.read_csv(
        METADATA_FILE
    )

except Exception as error:

    print(
        f"\nERROR while loading metadata:\n"
        f"{error}"
    )

    sys.exit(1)


print(
    f"Metadata rows: "
    f"{len(metadata):,}"
)


# ============================================================
# 6. REQUIRED COLUMN VALIDATION
# ============================================================

required_columns = [
    "lesion_id",
    "image_id",
    "dx",
]

missing_columns = [
    column
    for column in required_columns
    if column not in metadata.columns
]

if missing_columns:

    print(
        "\nERROR: Required columns are missing:"
    )

    for column in missing_columns:
        print(f"  - {column}")

    sys.exit(1)


# ============================================================
# 7. REMOVE ROWS WITH INVALID GROUP/LABEL INFORMATION
# ============================================================

initial_rows = len(metadata)

metadata = metadata.dropna(
    subset=[
        "lesion_id",
        "image_id",
        "dx",
    ]
).copy()

removed_rows = (
    initial_rows
    - len(metadata)
)

if removed_rows > 0:

    print(
        f"\nWarning: Removed "
        f"{removed_rows} rows with missing "
        f"lesion_id, image_id, or dx."
    )


# ============================================================
# 8. CREATE LESION-LEVEL DATASET
# ============================================================

print("\nCreating lesion-level grouping...")

lesion_groups = (
    metadata
    .groupby(
        "lesion_id",
        as_index=False
    )
    .agg(
        dx=("dx", "first"),
        image_count=("image_id", "count"),
    )
)


print(
    f"Unique lesions: "
    f"{len(lesion_groups):,}"
)


# ============================================================
# 9. CHECK THAT EACH LESION HAS ONE CLASS
# ============================================================

class_counts_per_lesion = (
    metadata
    .groupby("lesion_id")["dx"]
    .nunique()
)

lesions_with_multiple_classes = (
    class_counts_per_lesion[
        class_counts_per_lesion > 1
    ]
)

print(
    "\nLesions associated with multiple "
    "diagnostic classes:"
)

print(
    len(lesions_with_multiple_classes)
)

if len(lesions_with_multiple_classes) > 0:

    print(
        "\nWARNING:"
    )

    print(
        "Some lesion IDs are associated with "
        "more than one class."
    )

    print(
        "The first class will not be silently "
        "used for those groups."
    )

    print(
        "The script will stop so this can be "
        "investigated before training."
    )

    sys.exit(1)


# ============================================================
# 10. DISPLAY LESION-LEVEL CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("LESION-LEVEL CLASS DISTRIBUTION")
print("=" * 70)

lesion_class_distribution = (
    lesion_groups["dx"]
    .value_counts()
)

print(
    lesion_class_distribution
    .to_string()
)


# ============================================================
# 11. FIRST SPLIT
#
# 70% TRAIN
# 30% TEMPORARY
#
# The temporary group will later become:
# 15% VALIDATION
# 15% TEST
# ============================================================

print("\n" + "=" * 70)
print("CREATING FIRST SPLIT")
print("=" * 70)

try:

    train_lesions, temp_lesions = train_test_split(
        lesion_groups,
        test_size=0.30,
        random_state=42,
        stratify=lesion_groups["dx"],
    )

except ValueError as error:

    print(
        "\nERROR during first stratified split:"
    )

    print(error)

    print(
        "\nThis usually means one of the "
        "classes does not contain enough "
        "lesion groups for stratification."
    )

    sys.exit(1)


print(
    f"\nTraining lesions: "
    f"{len(train_lesions):,}"
)

print(
    f"Temporary lesions: "
    f"{len(temp_lesions):,}"
)


# ============================================================
# 12. SECOND SPLIT
#
# Split the 30% temporary group into:
#
# 15% VALIDATION
# 15% TEST
#
# Therefore:
#
# validation = 50% of temporary
# test       = 50% of temporary
# ============================================================

print("\n" + "=" * 70)
print("CREATING VALIDATION / TEST SPLIT")
print("=" * 70)

try:

    validation_lesions, test_lesions = train_test_split(
        temp_lesions,
        test_size=0.50,
        random_state=42,
        stratify=temp_lesions["dx"],
    )

except ValueError as error:

    print(
        "\nERROR during second stratified split:"
    )

    print(error)

    print(
        "\nThe temporary lesion groups may "
        "not contain enough samples for "
        "stratification."
    )

    sys.exit(1)


print(
    f"\nValidation lesions: "
    f"{len(validation_lesions):,}"
)

print(
    f"Test lesions: "
    f"{len(test_lesions):,}"
)


# ============================================================
# 13. GET LESION IDS
# ============================================================

train_lesion_ids = set(
    train_lesions["lesion_id"]
)

validation_lesion_ids = set(
    validation_lesions["lesion_id"]
)

test_lesion_ids = set(
    test_lesions["lesion_id"]
)


# ============================================================
# 14. CHECK FOR OVERLAPPING LESION IDS
# ============================================================

print("\n" + "=" * 70)
print("LEAKAGE CHECK")
print("=" * 70)

train_validation_overlap = (
    train_lesion_ids
    & validation_lesion_ids
)

train_test_overlap = (
    train_lesion_ids
    & test_lesion_ids
)

validation_test_overlap = (
    validation_lesion_ids
    & test_lesion_ids
)


print(
    f"\nTrain ∩ Validation: "
    f"{len(train_validation_overlap)}"
)

print(
    f"Train ∩ Test: "
    f"{len(train_test_overlap)}"
)

print(
    f"Validation ∩ Test: "
    f"{len(validation_test_overlap)}"
)


if (
    train_validation_overlap
    or train_test_overlap
    or validation_test_overlap
):

    print(
        "\nERROR: Lesion leakage detected!"
    )

    sys.exit(1)


print(
    "\n✓ No lesion IDs overlap between splits."
)


# ============================================================
# 15. CREATE IMAGE-LEVEL DATAFRAMES
#
# The grouping decision has already been made at lesion level.
# Now retrieve all images belonging to each lesion group.
# ============================================================

train_df = metadata[
    metadata["lesion_id"].isin(
        train_lesion_ids
    )
].copy()

validation_df = metadata[
    metadata["lesion_id"].isin(
        validation_lesion_ids
    )
].copy()

test_df = metadata[
    metadata["lesion_id"].isin(
        test_lesion_ids
    )
].copy()


# ============================================================
# 16. ADD SPLIT COLUMN
# ============================================================

train_df["split"] = "train"

validation_df["split"] = "validation"

test_df["split"] = "test"


# ============================================================
# 17. SORT DATA
# ============================================================

train_df = train_df.sort_values(
    ["lesion_id", "image_id"]
).reset_index(drop=True)

validation_df = validation_df.sort_values(
    ["lesion_id", "image_id"]
).reset_index(drop=True)

test_df = test_df.sort_values(
    ["lesion_id", "image_id"]
).reset_index(drop=True)


# ============================================================
# 18. SAVE SPLITS
# ============================================================

train_path = (
    SPLIT_DIR
    / "train.csv"
)

validation_path = (
    SPLIT_DIR
    / "validation.csv"
)

test_path = (
    SPLIT_DIR
    / "test.csv"
)


train_df.to_csv(
    train_path,
    index=False
)

validation_df.to_csv(
    validation_path,
    index=False
)

test_df.to_csv(
    test_path,
    index=False
)


print("\n" + "=" * 70)
print("SPLIT FILES CREATED")
print("=" * 70)

print(
    f"\nTrain:\n{train_path}"
)

print(
    f"\nValidation:\n{validation_path}"
)

print(
    f"\nTest:\n{test_path}"
)


# ============================================================
# 19. SPLIT SUMMARY
# ============================================================

total_images = len(metadata)

split_summary = pd.DataFrame({
    "split": [
        "train",
        "validation",
        "test",
    ],

    "images": [
        len(train_df),
        len(validation_df),
        len(test_df),
    ],

    "lesions": [
        len(train_lesion_ids),
        len(validation_lesion_ids),
        len(test_lesion_ids),
    ],
})


split_summary["image_percentage"] = (
    split_summary["images"]
    / total_images
    * 100
).round(2)


split_summary["lesion_percentage"] = (
    split_summary["lesions"]
    / len(lesion_groups)
    * 100
).round(2)


print("\n" + "=" * 70)
print("SPLIT SUMMARY")
print("=" * 70)

print(
    split_summary
    .to_string(index=False)
)


# ============================================================
# 20. SAVE SPLIT SUMMARY
# ============================================================

split_summary_path = (
    REPORT_DIR
    / "split_summary.csv"
)

split_summary.to_csv(
    split_summary_path,
    index=False
)


# ============================================================
# 21. CLASS DISTRIBUTION BY SPLIT
# ============================================================

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION BY SPLIT")
print("=" * 70)


def create_class_summary(
    dataframe,
    split_name
):

    counts = (
        dataframe["dx"]
        .value_counts()
        .sort_index()
    )

    percentages = (
        dataframe["dx"]
        .value_counts(
            normalize=True
        )
        .sort_index()
        * 100
    )

    result = pd.DataFrame({
        "class": counts.index,
        "image_count": counts.values,
        "percentage": percentages.values.round(2),
    })

    result.insert(
        0,
        "split",
        split_name
    )

    return result


train_class_summary = create_class_summary(
    train_df,
    "train"
)

validation_class_summary = create_class_summary(
    validation_df,
    "validation"
)

test_class_summary = create_class_summary(
    test_df,
    "test"
)


class_summary = pd.concat(
    [
        train_class_summary,
        validation_class_summary,
        test_class_summary,
    ],
    ignore_index=True
)


print(
    class_summary
    .to_string(index=False)
)


class_summary_path = (
    REPORT_DIR
    / "class_distribution_by_split.csv"
)

class_summary.to_csv(
    class_summary_path,
    index=False
)


# ============================================================
# 22. CHECK ALL IMAGES ARE ACCOUNTED FOR
# ============================================================

print("\n" + "=" * 70)
print("FINAL CONSISTENCY CHECK")
print("=" * 70)

combined_image_ids = (
    set(train_df["image_id"])
    | set(validation_df["image_id"])
    | set(test_df["image_id"])
)


combined_lesion_ids = (
    train_lesion_ids
    | validation_lesion_ids
    | test_lesion_ids
)


missing_from_splits = (
    set(metadata["image_id"])
    - combined_image_ids
)

duplicate_across_splits = (
    len(train_df)
    + len(validation_df)
    + len(test_df)
    - len(combined_image_ids)
)


print(
    f"\nOriginal metadata images: "
    f"{len(metadata):,}"
)

print(
    f"Images in all splits: "
    f"{len(combined_image_ids):,}"
)

print(
    f"Images missing from splits: "
    f"{len(missing_from_splits):,}"
)

print(
    f"Duplicate images across splits: "
    f"{duplicate_across_splits:,}"
)

print(
    f"Original lesion groups: "
    f"{len(lesion_groups):,}"
)

print(
    f"Lesion groups in all splits: "
    f"{len(combined_lesion_ids):,}"
)


if (
    len(missing_from_splits) == 0
    and duplicate_across_splits == 0
    and len(combined_lesion_ids)
    == len(lesion_groups)
):

    print(
        "\n✓ All images are accounted for."
    )

    print(
        "✓ All lesion groups are accounted for."
    )

    print(
        "✓ No image duplication across splits."
    )

    print(
        "✓ No lesion leakage across splits."
    )

else:

    print(
        "\nWARNING: Consistency check failed."
    )

    sys.exit(1)


# ============================================================
# 23. SAVE JSON SUMMARY
# ============================================================

summary = {
    "total_images": int(total_images),

    "total_lesions": int(
        len(lesion_groups)
    ),

    "train_images": int(
        len(train_df)
    ),

    "validation_images": int(
        len(validation_df)
    ),

    "test_images": int(
        len(test_df)
    ),

    "train_lesions": int(
        len(train_lesion_ids)
    ),

    "validation_lesions": int(
        len(validation_lesion_ids)
    ),

    "test_lesions": int(
        len(test_lesion_ids)
    ),

    "train_image_percentage": float(
        len(train_df)
        / total_images
        * 100
    ),

    "validation_image_percentage": float(
        len(validation_df)
        / total_images
        * 100
    ),

    "test_image_percentage": float(
        len(test_df)
        / total_images
        * 100
    ),

    "lesion_overlap_train_validation": int(
        len(train_validation_overlap)
    ),

    "lesion_overlap_train_test": int(
        len(train_test_overlap)
    ),

    "lesion_overlap_validation_test": int(
        len(validation_test_overlap)
    ),
}


summary_path = (
    REPORT_DIR
    / "split_summary.json"
)


with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 24. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("LEAKAGE-SAFE SPLITTING COMPLETE")
print("=" * 70)

print(
    "\nTrain / validation / test metadata files "
    "are ready."
)

print(
    "\nIMPORTANT:"
)

print(
    "The test set must remain untouched until "
    "final model evaluation."
)

print(
    "\nNext phase:"
)

print(
    "Data preprocessing and PyTorch Dataset creation."
)

print("\n" + "=" * 70)