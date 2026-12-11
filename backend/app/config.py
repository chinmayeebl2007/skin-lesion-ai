from pathlib import Path


# Project root:
# skin-lesion-ai/
# ├── backend/
# ├── artifacts/
# ├── data/
# └── ml/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_PATH = (
    ARTIFACTS_DIR
    / "models"
    / "resnet18_transfer_best.pth"
)

EXPLAINABILITY_DIR = (
    ARTIFACTS_DIR
    / "explainability"
)

NUM_CLASSES = 7

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

MAX_UPLOAD_SIZE_MB = 10
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/jpg",
    "image/webp",
}

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


def ensure_directories() -> None:
    """
    Create directories required by the backend.
    """
    EXPLAINABILITY_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

CLASS_DISPLAY_NAMES = dict(zip(CLASS_NAMES, (
    "Actinic keratoses / intraepithelial carcinoma",
    "Basal cell carcinoma",
    "Benign keratosis-like lesions",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic nevi",
    "Vascular lesions",
)))

