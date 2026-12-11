"""
HAM10000 Dataset Inspection and Exploratory Data Analysis

This script:
1. Loads HAM10000 metadata
2. Checks dataset structure
3. Counts images
4. Analyzes classes
5. Calculates class percentages
6. Checks missing metadata
7. Checks duplicate/related lesion IDs
8. Checks image files against metadata
9. Checks corrupted images
10. Analyzes image dimensions
11. Creates class distribution plots
12. Creates image dimension plots
13. Creates sample image grids
14. Saves reports and visualizations

Run from the project root:

    python ml/datasets/inspect_dataset.py
"""

from pathlib import Path
import json
import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Project root:
# skin-lesion-ai/
#     ml/
#         datasets/
#             inspect_dataset.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "ham10000"
IMAGE_DIR = DATASET_DIR / "images"
METADATA_FILE = DATASET_DIR / "HAM10000_metadata.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

REPORT_DIR = ARTIFACTS_DIR / "reports"
PLOT_DIR = ARTIFACTS_DIR / "plots"
SAMPLE_DIR = ARTIFACTS_DIR / "samples"


# ============================================================
# 2. CREATE OUTPUT DIRECTORIES
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. BASIC VALIDATION
# ============================================================

print("=" * 70)
print("HAM10000 DATASET INSPECTION")
print("=" * 70)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nDataset directory:")
print(DATASET_DIR)

print("\nImage directory:")
print(IMAGE_DIR)

print("\nMetadata file:")
print(METADATA_FILE)


if not DATASET_DIR.exists():
    print("\nERROR: Dataset directory does not exist.")
    print(f"Expected: {DATASET_DIR}")
    sys.exit(1)


if not IMAGE_DIR.exists():
    print("\nERROR: Images directory does not exist.")
    print(f"Expected: {IMAGE_DIR}")
    sys.exit(1)


if not METADATA_FILE.exists():
    print("\nERROR: Metadata CSV does not exist.")
    print(f"Expected: {METADATA_FILE}")
    sys.exit(1)


# ============================================================
# 4. LOAD METADATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING METADATA")
print("=" * 70)

try:
    metadata = pd.read_csv(METADATA_FILE)
except Exception as error:
    print(f"\nERROR while reading metadata: {error}")
    sys.exit(1)


print(f"\nMetadata rows: {len(metadata):,}")
print(f"Metadata columns: {len(metadata.columns)}")

print("\nColumns:")
for column in metadata.columns:
    print(f"  - {column}")


# ============================================================
# 5. DISPLAY BASIC METADATA INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("FIRST 5 METADATA ROWS")
print("=" * 70)

print(metadata.head())


print("\n" + "=" * 70)
print("DATA TYPES")
print("=" * 70)

print(metadata.dtypes)


# ============================================================
# 6. REQUIRED COLUMN CHECK
# ============================================================

required_columns = [
    "lesion_id",
    "image_id",
    "dx",
    "dx_type",
    "age",
    "sex",
    "localization",
]

missing_required_columns = [
    column for column in required_columns
    if column not in metadata.columns
]

if missing_required_columns:
    print("\nWARNING:")
    print("The following expected columns are missing:")

    for column in missing_required_columns:
        print(f"  - {column}")
else:
    print("\nAll expected HAM10000 metadata columns are present.")


# ============================================================
# 7. TOTAL IMAGE FILES
# ============================================================

print("\n" + "=" * 70)
print("IMAGE FILE ANALYSIS")
print("=" * 70)

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG",
}

image_files = [
    path
    for path in IMAGE_DIR.iterdir()
    if path.is_file() and path.suffix in image_extensions
]

print(f"\nImage files found: {len(image_files):,}")


# ============================================================
# 8. METADATA IMAGE IDS
# ============================================================

metadata_image_ids = set(
    metadata["image_id"]
    .astype(str)
    .str.strip()
)

actual_image_ids = set(
    path.stem
    for path in image_files
)


# Images present in metadata but missing from folder
missing_image_files = sorted(
    metadata_image_ids - actual_image_ids
)

# Images present in folder but absent from metadata
extra_image_files = sorted(
    actual_image_ids - metadata_image_ids
)

print(f"\nMetadata image IDs: {len(metadata_image_ids):,}")
print(f"Actual image IDs: {len(actual_image_ids):,}")

print(
    f"\nImages referenced in metadata but missing from folder: "
    f"{len(missing_image_files):,}"
)

print(
    f"Images present in folder but missing from metadata: "
    f"{len(extra_image_files):,}"
)


# Save missing image information
missing_images_report = pd.DataFrame(
    {"image_id": missing_image_files}
)

missing_images_report.to_csv(
    REPORT_DIR / "missing_images.csv",
    index=False
)

extra_images_report = pd.DataFrame(
    {"image_id": extra_image_files}
)

extra_images_report.to_csv(
    REPORT_DIR / "extra_images.csv",
    index=False
)


# ============================================================
# 9. CLASS ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("CLASS ANALYSIS")
print("=" * 70)

if "dx" in metadata.columns:

    class_counts = metadata["dx"].value_counts()

    class_percentages = (
        metadata["dx"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    class_distribution = pd.DataFrame({
        "class": class_counts.index,
        "image_count": class_counts.values,
        "percentage": class_percentages.loc[class_counts.index].values,
    })

    print("\nNumber of classes:")
    print(f"{len(class_counts)}")

    print("\nClass distribution:")
    print(class_distribution.to_string(index=False))

    class_distribution.to_csv(
        REPORT_DIR / "class_distribution.csv",
        index=False
    )

else:
    print("\nWARNING: 'dx' column not available.")


# ============================================================
# 10. CLASS DISTRIBUTION PLOT
# ============================================================

if "dx" in metadata.columns:

    plt.figure(figsize=(12, 7))

    class_counts.sort_values(ascending=False).plot(
        kind="bar"
    )

    plt.title("HAM10000 Class Distribution")
    plt.xlabel("Skin Lesion Category")
    plt.ylabel("Number of Images")

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    class_plot_path = PLOT_DIR / "class_distribution.png"

    plt.savefig(
        class_plot_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"\nClass distribution plot saved to:\n"
        f"{class_plot_path}"
    )


# ============================================================
# 11. MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUE ANALYSIS")
print("=" * 70)

missing_values = metadata.isnull().sum()

missing_percentage = (
    metadata.isnull()
    .mean()
    .mul(100)
    .round(2)
)

missing_report = pd.DataFrame({
    "column": missing_values.index,
    "missing_count": missing_values.values,
    "missing_percentage": missing_percentage.values,
})

print("\nMissing values:")
print(missing_report.to_string(index=False))

missing_report.to_csv(
    REPORT_DIR / "missing_values.csv",
    index=False
)


# ============================================================
# 12. DUPLICATE ROW ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("DUPLICATE ANALYSIS")
print("=" * 70)

duplicate_rows = metadata.duplicated().sum()

print(f"\nCompletely duplicated metadata rows: {duplicate_rows:,}")


# Duplicate image IDs
if "image_id" in metadata.columns:

    duplicate_image_ids = (
        metadata["image_id"]
        .duplicated(keep=False)
        .sum()
    )

    print(
        f"Rows belonging to duplicated image IDs: "
        f"{duplicate_image_ids:,}"
    )


# ============================================================
# 13. LESION ID ANALYSIS
# ============================================================

if "lesion_id" in metadata.columns:

    lesion_counts = metadata["lesion_id"].value_counts()

    repeated_lesions = lesion_counts[
        lesion_counts > 1
    ]

    print(
        f"\nUnique lesion IDs: "
        f"{metadata['lesion_id'].nunique():,}"
    )

    print(
        f"Lesion IDs associated with multiple images: "
        f"{len(repeated_lesions):,}"
    )

    print("\nTop repeated lesion IDs:")

    print(
        repeated_lesions
        .head(20)
        .to_string()
    )

    repeated_lesions_df = (
        repeated_lesions
        .reset_index()
    )

    repeated_lesions_df.columns = [
        "lesion_id",
        "image_count"
    ]

    repeated_lesions_df.to_csv(
        REPORT_DIR / "repeated_lesion_ids.csv",
        index=False
    )


# ============================================================
# 14. METADATA CATEGORY ANALYSIS
# ============================================================

categorical_columns = [
    "dx",
    "dx_type",
    "sex",
    "localization",
]

for column in categorical_columns:

    if column not in metadata.columns:
        continue

    print("\n" + "-" * 60)
    print(f"{column.upper()} DISTRIBUTION")
    print("-" * 60)

    counts = metadata[column].value_counts(
        dropna=False
    )

    print(counts.to_string())

    output_name = (
        f"{column.lower()}_distribution.csv"
    )

    category_df = (
        counts
        .reset_index()
    )

    category_df.columns = [
        column,
        "count"
    ]

    category_df.to_csv(
        REPORT_DIR / output_name,
        index=False
    )


# ============================================================
# 15. AGE ANALYSIS
# ============================================================

if "age" in metadata.columns:

    print("\n" + "=" * 70)
    print("AGE ANALYSIS")
    print("=" * 70)

    age_series = pd.to_numeric(
        metadata["age"],
        errors="coerce"
    )

    print(
        f"\nValid age values: "
        f"{age_series.notna().sum():,}"
    )

    print(
        f"Missing age values: "
        f"{age_series.isna().sum():,}"
    )

    print(
        f"Minimum age: "
        f"{age_series.min()}"
    )

    print(
        f"Maximum age: "
        f"{age_series.max()}"
    )

    print(
        f"Average age: "
        f"{age_series.mean():.2f}"
    )

    age_series.describe().to_csv(
        REPORT_DIR / "age_statistics.csv"
    )


# ============================================================
# 16. IMAGE DIMENSION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("IMAGE DIMENSION ANALYSIS")
print("=" * 70)

dimension_records = []
corrupted_images = []

print("\nChecking image dimensions and corrupted files...")
print("This may take some time because all images are inspected.\n")

for index, image_path in enumerate(image_files, start=1):

    try:

        with Image.open(image_path) as image:

            width, height = image.size
            image_mode = image.mode

            dimension_records.append({
                "image_id": image_path.stem,
                "width": width,
                "height": height,
                "mode": image_mode,
                "format": image.format,
            })

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ) as error:

        corrupted_images.append({
            "image_id": image_path.stem,
            "file": str(image_path),
            "error": str(error),
        })

    if index % 500 == 0:
        print(
            f"Checked {index:,} / "
            f"{len(image_files):,} images..."
        )


dimension_df = pd.DataFrame(
    dimension_records
)

corrupted_df = pd.DataFrame(
    corrupted_images
)


print("\nImage dimension analysis complete.")

print(
    f"\nValid images inspected: "
    f"{len(dimension_df):,}"
)

print(
    f"Corrupted/unreadable images: "
    f"{len(corrupted_df):,}"
)


# Save dimension report
dimension_df.to_csv(
    REPORT_DIR / "image_dimensions.csv",
    index=False
)


# Save corrupted image report
corrupted_df.to_csv(
    REPORT_DIR / "corrupted_images.csv",
    index=False
)


# ============================================================
# 17. DIMENSION STATISTICS
# ============================================================

if not dimension_df.empty:

    print("\n" + "=" * 70)
    print("IMAGE SIZE STATISTICS")
    print("=" * 70)

    print("\nWidth statistics:")

    print(
        dimension_df["width"]
        .describe()
        .to_string()
    )

    print("\nHeight statistics:")

    print(
        dimension_df["height"]
        .describe()
        .to_string()
    )

    unique_dimensions = (
        dimension_df[
            ["width", "height"]
        ]
        .value_counts()
        .reset_index()
    )

    unique_dimensions.columns = [
        "width",
        "height",
        "count",
    ]

    print("\nMost common image dimensions:")

    print(
        unique_dimensions
        .head(20)
        .to_string(index=False)
    )

    unique_dimensions.to_csv(
        REPORT_DIR / "dimension_distribution.csv",
        index=False
    )


# ============================================================
# 18. IMAGE DIMENSION HISTOGRAMS
# ============================================================

if not dimension_df.empty:

    plt.figure(figsize=(10, 6))

    plt.hist(
        dimension_df["width"],
        bins=30
    )

    plt.title("Distribution of Image Widths")
    plt.xlabel("Width (pixels)")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "image_width_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


    plt.figure(figsize=(10, 6))

    plt.hist(
        dimension_df["height"],
        bins=30
    )

    plt.title("Distribution of Image Heights")
    plt.xlabel("Height (pixels)")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "image_height_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 19. SAMPLE IMAGES FROM EACH CLASS
# ============================================================

print("\n" + "=" * 70)
print("CREATING SAMPLE IMAGE GRID")
print("=" * 70)

if "dx" in metadata.columns:

    number_of_classes = metadata["dx"].nunique()

    columns = 4
    rows = int(
        np.ceil(number_of_classes / columns)
    )

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 4 * rows)
    )

    axes = np.array(axes).reshape(-1)

    class_names = sorted(
        metadata["dx"]
        .dropna()
        .unique()
    )

    for axis_index, class_name in enumerate(
        class_names
    ):

        class_rows = metadata[
            metadata["dx"] == class_name
        ]

        sample_row = class_rows.sample(
            n=1,
            random_state=42
        ).iloc[0]

        image_id = str(
            sample_row["image_id"]
        )

        possible_files = list(
            IMAGE_DIR.glob(
                f"{image_id}.*"
            )
        )

        axis = axes[axis_index]

        if not possible_files:

            axis.text(
                0.5,
                0.5,
                "Image not found",
                ha="center",
                va="center"
            )

            axis.set_title(
                str(class_name)
            )

            axis.axis("off")

            continue

        image_path = possible_files[0]

        try:

            with Image.open(image_path) as image:

                axis.imshow(image)

            axis.set_title(
                f"Class: {class_name}\n"
                f"Image: {image_id}"
            )

        except Exception:

            axis.text(
                0.5,
                0.5,
                "Unable to load image",
                ha="center",
                va="center"
            )

        axis.axis("off")


    # Hide unused axes
    for axis_index in range(
        len(class_names),
        len(axes)
    ):
        axes[axis_index].axis("off")


    plt.suptitle(
        "HAM10000 Sample Image From Each Class",
        fontsize=16
    )

    plt.tight_layout()

    sample_grid_path = (
        SAMPLE_DIR /
        "class_sample_grid.png"
    )

    plt.savefig(
        sample_grid_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"\nSample image grid saved to:\n"
        f"{sample_grid_path}"
    )


# ============================================================
# 20. DATASET SUMMARY
# ============================================================

summary = {
    "metadata_rows": int(len(metadata)),
    "metadata_columns": int(len(metadata.columns)),
    "image_files_found": int(len(image_files)),
    "unique_metadata_image_ids": int(
        len(metadata_image_ids)
    ),
    "unique_actual_image_ids": int(
        len(actual_image_ids)
    ),
    "missing_image_files": int(
        len(missing_image_files)
    ),
    "extra_image_files": int(
        len(extra_image_files)
    ),
    "number_of_classes": int(
        metadata["dx"].nunique()
    ) if "dx" in metadata.columns else None,
    "duplicate_metadata_rows": int(
        duplicate_rows
    ),
    "unique_lesion_ids": int(
        metadata["lesion_id"].nunique()
    ) if "lesion_id" in metadata.columns else None,
    "repeated_lesion_ids": int(
        len(repeated_lesions)
    ) if "lesion_id" in metadata.columns else None,
    "valid_images_inspected": int(
        len(dimension_df)
    ),
    "corrupted_images": int(
        len(corrupted_df)
    ),
}


summary_path = REPORT_DIR / "dataset_summary.json"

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
# 21. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("DATASET INSPECTION COMPLETE")
print("=" * 70)

print("\nDataset Summary:")

for key, value in summary.items():

    formatted_key = key.replace(
        "_",
        " "
    ).title()

    print(
        f"{formatted_key}: {value}"
    )


print("\nGenerated reports:")
print(f"  {REPORT_DIR}")

print("\nGenerated plots:")
print(f"  {PLOT_DIR}")

print("\nGenerated sample images:")
print(f"  {SAMPLE_DIR}")

print("\nImportant:")
print(
    "Do not create train/validation/test folders manually yet."
)

print(
    "The leakage-safe split will be implemented in the next phase."
)

print("\n" + "=" * 70)