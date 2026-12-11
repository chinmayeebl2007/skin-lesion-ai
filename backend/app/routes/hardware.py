from fastapi import APIRouter

from ml.benchmarking.hardware import hardware_info
from ml.models.checkpoints import MODEL_DIR, MODEL_FILES

router = APIRouter(prefix="/api")


@router.get("/hardware")
def hardware():
    return {
        **hardware_info(),
        "models": [{"id": key, "available": (MODEL_DIR / name).is_file()}
                   for key, name in MODEL_FILES.items()],
    }

